#ifndef __SD_MODEL_UPSCALER_DACLIP_HPP__
#define __SD_MODEL_UPSCALER_DACLIP_HPP__

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "core/util.h"
#include "model/common/block.hpp"
#include "model/common/ggml_block.hpp"

/*
    ===============================   DA-CLIP + IR-SDE   ===============================
    References:
    https://github.com/Algolzw/daclip-uir
    https://arxiv.org/abs/2310.01018

    Universal image restoration: one model for noise, blur, JPEG, haze, rain, raindrops,
    low light, shadows, snow and inpainting.

    1. DA-CLIP (open_clip ViT-B/32 plus a "controller" copy of the image tower) reads a
       224x224 view of the whole image and produces two 512-d vectors: an image content
       embedding and a degradation embedding. The controller's per-layer outputs pass
       through zero-initialised linears and are added to the CLIP tower's residual
       stream, in reverse layer order (the reference pops from the end of the list).
    2. A conditional U-Net predicts noise. The degradation embedding becomes a soft
       prompt added to the time embedding; the content embedding is the cross-attention
       context of the two innermost levels.
    3. IR-SDE (mean-reverting SDE, cosine schedule, T = 100) starts from the degraded
       image plus Gaussian noise of sigma 50/255 and runs 100 posterior steps.

    The embeddings are computed once for the whole image (encode()) before tiling;
    compute() then runs the sampler on one tile. The sampler is stochastic: the noise
    comes from a std::mt19937 seeded with `seed` plus a per-call counter, so a run is
    reproducible but does not match PyTorch's noise bit for bit.

    Tensors use the ggml image layout [W, H, C, N].
*/

namespace daclip {

    constexpr int kWidth   = 768;
    constexpr int kLayers  = 12;
    constexpr int kHeads   = 12;
    constexpr int kPatch   = 32;
    constexpr int kImage   = 224;
    constexpr int kTokens  = (kImage / kPatch) * (kImage / kPatch) + 1;
    constexpr int kEmbed   = 512;
    constexpr int kNF      = 64;
    constexpr int kTimeDim = kNF * 4;

    // ---------------------------------------------------------------- CLIP ViT-B/32

    class ResidualAttentionBlock : public GGMLBlock {
    public:
        ResidualAttentionBlock() {
            blocks["ln_1"]          = std::make_shared<LayerNorm>(kWidth);
            blocks["ln_2"]          = std::make_shared<LayerNorm>(kWidth);
            blocks["attn.in_proj"]  = std::make_shared<Linear>(kWidth, 3 * kWidth, true, false, true);
            blocks["attn.out_proj"] = std::make_shared<Linear>(kWidth, kWidth, true, false, true);
            blocks["mlp.c_fc"]      = std::make_shared<Linear>(kWidth, 4 * kWidth, true, false, true);
            blocks["mlp.c_proj"]    = std::make_shared<Linear>(4 * kWidth, kWidth, true, false, true);
        }

        // x: [768, L, N]
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto g   = ctx->ggml_ctx;
            auto ln  = [&](const char* n, ggml_tensor* t) { return std::dynamic_pointer_cast<LayerNorm>(blocks[n])->forward(ctx, t); };
            auto lin = [&](const char* n, ggml_tensor* t) { return std::dynamic_pointer_cast<Linear>(blocks[n])->forward(ctx, t); };

            auto h        = lin("attn.in_proj", ln("ln_1", x));  // [3*768, L, N]
            const auto es = ggml_element_size(h);
            auto part     = [&](int i) {
                return ggml_cont(g, ggml_view_3d(g, h, kWidth, h->ne[1], h->ne[2], h->nb[1], h->nb[2], i * kWidth * es));
            };
            auto a = ggml_ext_attention_ext(ctx, part(0), part(1), part(2), kHeads, nullptr, false, ctx->flash_attn_enabled);
            x      = ggml_add(g, x, lin("attn.out_proj", a));
            auto m = lin("mlp.c_proj", ggml_gelu_erf(g, lin("mlp.c_fc", ln("ln_2", x))));
            return ggml_add(g, x, m);
        }
    };

    class VisionTower : public GGMLBlock {
    protected:
        bool control;
        void init_params(ggml_context* ctx, const String2TensorStorage& = {}, const std::string = "") override {
            params["class_embedding"]      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kWidth);
            params["positional_embedding"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kWidth, kTokens);
        }

    public:
        explicit VisionTower(bool control)
            : control(control) {
            blocks["conv1"]    = std::make_shared<Conv2d>(3, kWidth, std::pair{kPatch, kPatch}, std::pair{kPatch, kPatch},
                                                          std::pair{0, 0}, std::pair{1, 1}, false);
            blocks["ln_pre"]   = std::make_shared<LayerNorm>(kWidth);
            blocks["ln_post"]  = std::make_shared<LayerNorm>(kWidth);
            blocks["proj"]     = std::make_shared<Linear>(kWidth, kEmbed, false);
            for (int i = 0; i < kLayers; i++) {
                blocks["transformer.resblocks." + std::to_string(i)] = std::make_shared<ResidualAttentionBlock>();
                if (control)
                    blocks["transformer.zero_modules." + std::to_string(i)] = std::make_shared<Linear>(kWidth, kWidth, true, false, true);
            }
        }

        // image: [224, 224, 3, 1] normalized. For the controller, `hiddens` receives the
        // zero-module outputs; for the CLIP tower, `hiddens` is added in reverse order.
        // Returns the pooled, projected embedding [512, 1].
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* image, std::vector<ggml_tensor*>& hiddens) {
            auto g = ctx->ggml_ctx;
            auto x = std::dynamic_pointer_cast<Conv2d>(blocks["conv1"])->forward(ctx, image);  // [7, 7, 768, 1]
            x      = ggml_reshape_2d(g, x, x->ne[0] * x->ne[1], kWidth);                      // [49, 768]
            x      = ggml_cont(g, ggml_transpose(g, x));                                       // [768, 49]
            x      = ggml_concat(g, ggml_reshape_2d(g, params["class_embedding"], kWidth, 1), x, 1);
            x      = ggml_add(g, x, params["positional_embedding"]);
            x      = std::dynamic_pointer_cast<LayerNorm>(blocks["ln_pre"])->forward(ctx, x);
            x      = ggml_reshape_3d(g, x, kWidth, kTokens, 1);
            for (int i = 0; i < kLayers; i++) {
                auto block = std::dynamic_pointer_cast<ResidualAttentionBlock>(blocks["transformer.resblocks." + std::to_string(i)]);
                x          = block->forward(ctx, x);
                if (control) {
                    auto z = std::dynamic_pointer_cast<Linear>(blocks["transformer.zero_modules." + std::to_string(i)]);
                    hiddens.push_back(z->forward(ctx, x));
                } else if (!hiddens.empty()) {
                    x = ggml_add(g, x, hiddens.back());
                    hiddens.pop_back();
                }
            }
            auto pooled = ggml_view_2d(g, x, kWidth, 1, x->nb[1], 0);  // class token
            pooled      = std::dynamic_pointer_cast<LayerNorm>(blocks["ln_post"])->forward(ctx, ggml_cont(g, pooled));
            return std::dynamic_pointer_cast<Linear>(blocks["proj"])->forward(ctx, pooled);
        }
    };

    // ---------------------------------------------------------------- U-Net blocks

    // Conv2d with float32 weights (the reference runs in float32 and the SDE amplifies
    // early-step errors by up to exp(thetas_cumsum * dt)).
    class Conv : public Conv2d {
    protected:
        void init_params(ggml_context* ctx, const String2TensorStorage& = {}, const std::string prefix = "") override {
            this->prefix     = prefix;
            params["weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kernel_size.second, kernel_size.first, in_channels, out_channels);
            if (bias)
                params["bias"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_channels);
        }

    public:
        Conv(int64_t in, int64_t out, int k, bool bias, int stride = 1, int pad = -1)
            : Conv2d(in, out, {k, k}, {stride, stride}, {pad < 0 ? k / 2 : pad, pad < 0 ? k / 2 : pad}, {1, 1}, bias) {}
    };

    // Channel LayerNorm with a gain and no bias: (x - mean) / sqrt(var + 1e-5) * g.
    class ChannelNorm : public UnaryBlock {
    protected:
        int64_t channels;
        void init_params(ggml_context* ctx, const String2TensorStorage& = {}, const std::string = "") override {
            params["g"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
        }

    public:
        explicit ChannelNorm(int64_t channels)
            : channels(channels) {}

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
            auto g  = ctx->ggml_ctx;
            x       = ggml_cont(g, ggml_permute(g, x, 1, 2, 0, 3));  // [C, W, H, N]
            auto xc = ggml_sub(g, x, ggml_mean(g, x));
            auto sd = ggml_sqrt(g, ggml_scale_bias(g, ggml_mean(g, ggml_sqr(g, xc)), 1.f, 1e-5f));
            x       = ggml_mul(g, ggml_div(g, xc, sd), params["g"]);
            return ggml_cont(g, ggml_permute(g, x, 2, 0, 1, 3));
        }
    };

    class ResBlock : public GGMLBlock {
    protected:
        int64_t dim_in, dim_out;

    public:
        ResBlock(int64_t dim_in, int64_t dim_out)
            : dim_in(dim_in), dim_out(dim_out) {
            blocks["mlp.1"]      = std::make_shared<Linear>(kTimeDim, dim_out * 2);
            blocks["block1.proj"] = std::make_shared<Conv>(dim_in, dim_out, 3, false);
            blocks["block2.proj"] = std::make_shared<Conv>(dim_out, dim_out, 3, false);
            if (dim_in != dim_out)
                blocks["res_conv"] = std::make_shared<Conv>(dim_in, dim_out, 1, false);
        }

        // t: [256, 1]
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* t) {
            auto g     = ctx->ggml_ctx;
            auto conv  = [&](const char* n, ggml_tensor* v) { return std::dynamic_pointer_cast<Conv>(blocks[n])->forward(ctx, v); };
            auto ss    = std::dynamic_pointer_cast<Linear>(blocks["mlp.1"])->forward(ctx, ggml_silu(g, t));  // [2*C, 1]
            auto scale = ggml_reshape_4d(g, ggml_cont(g, ggml_view_1d(g, ss, dim_out, 0)), 1, 1, dim_out, 1);
            auto shift = ggml_reshape_4d(g, ggml_cont(g, ggml_view_1d(g, ss, dim_out, dim_out * ggml_element_size(ss))), 1, 1, dim_out, 1);
            auto h     = conv("block1.proj", x);
            h          = ggml_add(g, ggml_add(g, ggml_mul(g, h, scale), h), shift);
            h          = ggml_silu(g, h);
            h          = ggml_silu(g, conv("block2.proj", h));
            return ggml_add(g, h, dim_in != dim_out ? conv("res_conv", x) : x);
        }
    };

    // Linear attention (module_util.LinearAttention): 4 heads of 32, softmax over the
    // head dimension for q and over positions for k.
    class LinearAttention : public GGMLBlock {
    protected:
        static constexpr int kHeadsLA = 4, kDimHead = 32;

    public:
        explicit LinearAttention(int64_t dim) {
            blocks["to_qkv"]   = std::make_shared<Conv>(dim, kHeadsLA * kDimHead * 3, 1, false);
            blocks["to_out.0"] = std::make_shared<Conv>(kHeadsLA * kDimHead, dim, 1, true);
            blocks["to_out.1"] = std::make_shared<ChannelNorm>(dim);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto g         = ctx->ggml_ctx;
            const auto w   = x->ne[0], h = x->ne[1], n = w * h;
            auto qkv       = std::dynamic_pointer_cast<Conv>(blocks["to_qkv"])->forward(ctx, x);  // [W, H, 384, 1]
            qkv            = ggml_reshape_4d(g, qkv, n, kDimHead, kHeadsLA, 3);                 // [n, d, head, qkv]
            auto part      = [&](int i) {
                return ggml_view_3d(g, qkv, n, kDimHead, kHeadsLA, qkv->nb[1], qkv->nb[2], i * qkv->nb[3]);
            };
            auto q = ggml_cont(g, ggml_permute(g, part(0), 1, 0, 2, 3));  // [d, n, head]
            q      = ggml_scale(g, ggml_soft_max(g, q), 1.f / std::sqrt((float)kDimHead));
            auto k = ggml_soft_max(g, ggml_cont(g, part(1)));             // [n, d, head]
            auto v = ggml_scale(g, ggml_cont(g, part(2)), 1.f / (float)n); // [n, e, head]
            auto c = ggml_mul_mat(g, k, v);                               // [d, e, head]
            auto o = ggml_mul_mat(g, q, c);                               // [n, e, head]
            o      = ggml_reshape_4d(g, o, w, h, kHeadsLA * kDimHead, 1);
            o      = std::dynamic_pointer_cast<Conv>(blocks["to_out.0"])->forward(ctx, o);
            return std::dynamic_pointer_cast<ChannelNorm>(blocks["to_out.1"])->forward(ctx, o);
        }
    };

    // Residual(PreNorm(attn)): x + attn(norm(x)). Linear attention at the outer levels,
    // an LDM SpatialTransformer with the image context at the inner ones.
    class AttnBlock : public GGMLBlock {
    protected:
        bool spatial;

    public:
        AttnBlock(int64_t dim, bool spatial)
            : spatial(spatial) {
            blocks["norm"] = std::make_shared<ChannelNorm>(dim);
            if (spatial)
                blocks["attn"] = std::make_shared<SpatialTransformer>(dim, dim / 32, 32, 1, kEmbed, false);
            else
                blocks["attn"] = std::make_shared<LinearAttention>(dim);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* context) {
            auto h = std::dynamic_pointer_cast<ChannelNorm>(blocks["norm"])->forward(ctx, x);
            if (spatial)
                h = std::dynamic_pointer_cast<SpatialTransformer>(blocks["attn"])->forward(ctx, h, context);
            else
                h = std::dynamic_pointer_cast<LinearAttention>(blocks["attn"])->forward(ctx, h);
            return ggml_add(ctx->ggml_ctx, h, x);
        }
    };

    class ConditionalUNet : public GGMLBlock {
    protected:
        static constexpr int kDepth   = 4;
        static constexpr int kMult[5] = {1, 1, 2, 4, 8};

        void init_params(ggml_context* ctx, const String2TensorStorage& = {}, const std::string = "") override {
            params["prompt"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kTimeDim);
        }

    public:
        ConditionalUNet() {
            blocks["init_conv"]  = std::make_shared<Conv>(6, kNF, 7, false);
            blocks["time_mlp.1"] = std::make_shared<Linear>(kNF, kTimeDim);
            blocks["time_mlp.3"] = std::make_shared<Linear>(kTimeDim, kTimeDim);
            blocks["text_mlp.0"] = std::make_shared<Linear>(kEmbed, kTimeDim);
            blocks["text_mlp.2"] = std::make_shared<Linear>(kTimeDim, kTimeDim);
            blocks["prompt_mlp"] = std::make_shared<Linear>(kTimeDim, kTimeDim);
            for (int i = 0; i < kDepth; i++) {
                const int64_t din = kNF * kMult[i], dout = kNF * kMult[i + 1];
                const std::string d = "downs." + std::to_string(i) + ".";
                blocks[d + "0"]     = std::make_shared<ResBlock>(din, din);
                blocks[d + "1"]     = std::make_shared<ResBlock>(din, din);
                blocks[d + "2"]     = std::make_shared<AttnBlock>(din, i == kDepth - 1);
                blocks[d + "3"]     = i != kDepth - 1 ? std::make_shared<Conv>(din, dout, 4, true, 2, 1)
                                                      : std::make_shared<Conv>(din, dout, 3, false);
                const std::string u = "ups." + std::to_string(kDepth - 1 - i) + ".";
                blocks[u + "0"]     = std::make_shared<ResBlock>(dout + din, dout);
                blocks[u + "1"]     = std::make_shared<ResBlock>(dout + din, dout);
                blocks[u + "2"]     = std::make_shared<AttnBlock>(dout, i == kDepth - 1);
                if (i != 0)
                    blocks[u + "3.1"] = std::make_shared<Conv>(dout, din, 3, true);
                else
                    blocks[u + "3"] = std::make_shared<Conv>(dout, din, 3, false);
            }
            const int64_t mid         = kNF * kMult[kDepth];
            blocks["mid_block1"]      = std::make_shared<ResBlock>(mid, mid);
            blocks["mid_attn"]        = std::make_shared<AttnBlock>(mid, true);
            blocks["mid_block2"]      = std::make_shared<ResBlock>(mid, mid);
            blocks["final_res_block"] = std::make_shared<ResBlock>(kNF * 2, kNF);
            blocks["final_conv"]      = std::make_shared<Conv>(kNF, 3, 3, true);
        }

        // xt, mu: [W, H, 3, 1] with W, H multiples of 16; temb: sinusoidal [64, 1];
        // degra: [512, 1]; image_ctx: [512, 1, 1]. Returns predicted noise [W, H, 3, 1].
        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* xt, ggml_tensor* mu, ggml_tensor* temb,
                             ggml_tensor* degra, ggml_tensor* image_ctx) {
            auto g    = ctx->ggml_ctx;
            auto lin  = [&](const std::string& n, ggml_tensor* v) { return std::dynamic_pointer_cast<Linear>(blocks[n])->forward(ctx, v); };
            auto conv = [&](const std::string& n, ggml_tensor* v) { return std::dynamic_pointer_cast<Conv>(blocks[n])->forward(ctx, v); };
            auto res  = [&](const std::string& n, ggml_tensor* v, ggml_tensor* t) { return std::dynamic_pointer_cast<ResBlock>(blocks[n])->forward(ctx, v, t); };
            auto attn = [&](const std::string& n, ggml_tensor* v) { return std::dynamic_pointer_cast<AttnBlock>(blocks[n])->forward(ctx, v, image_ctx); };

            auto x  = ggml_concat(g, ggml_sub(g, xt, mu), mu, 2);
            x       = conv("init_conv", x);
            auto x_ = x;

            auto t      = lin("time_mlp.3", ggml_gelu_erf(g, lin("time_mlp.1", temb)));
            auto prompt = lin("text_mlp.2", ggml_silu(g, lin("text_mlp.0", degra)));
            prompt      = ggml_mul(g, ggml_soft_max(g, prompt), params["prompt"]);
            t           = ggml_add(g, t, lin("prompt_mlp", prompt));

            std::vector<ggml_tensor*> h;
            for (int i = 0; i < kDepth; i++) {
                const std::string d = "downs." + std::to_string(i) + ".";
                x                   = res(d + "0", x, t);
                h.push_back(x);
                x = res(d + "1", x, t);
                x = attn(d + "2", x);
                h.push_back(x);
                x = conv(d + "3", x);
            }
            x = res("mid_block1", x, t);
            x = attn("mid_attn", x);
            x = res("mid_block2", x, t);
            for (int i = 0; i < kDepth; i++) {
                const std::string u = "ups." + std::to_string(i) + ".";
                x                   = ggml_concat(g, x, h.back(), 2);
                h.pop_back();
                x = res(u + "0", x, t);
                x = ggml_concat(g, x, h.back(), 2);
                h.pop_back();
                x = res(u + "1", x, t);
                x = attn(u + "2", x);
                if (i != kDepth - 1) {
                    x = ggml_upscale(g, x, 2, GGML_SCALE_MODE_NEAREST);
                    x = conv(u + "3.1", x);
                } else {
                    x = conv(u + "3", x);
                }
            }
            x = ggml_concat(g, x, x_, 2);
            x = res("final_res_block", x, t);
            return conv("final_conv", x);
        }
    };

    // ---------------------------------------------------------------- IR-SDE schedule

    struct IRSDESchedule {
        int T            = 100;
        float max_sigma  = 50.f / 255.f;
        float dt         = 0.f;
        std::vector<float> thetas, thetas_cumsum, sigma_bars;

        IRSDESchedule() {
            // cosine_theta_schedule, computed in float32 like the reference
            const int timesteps = T + 2, steps = timesteps + 1;
            const float s       = 0.008f;
            std::vector<float> ac(steps);
            for (int i = 0; i < steps; i++) {
                const float x = (float)timesteps * (float)i / (float)(steps - 1);
                const float c = std::cos(((x / (float)timesteps) + s) / (1.f + s) * 3.14159265358979323846f * 0.5f);
                ac[i]         = c * c;
            }
            for (int i = steps - 1; i >= 0; i--)
                ac[i] = ac[i] / ac[0];
            thetas.resize(T + 1);
            for (int i = 0; i <= T; i++)
                thetas[i] = 1.f - ac[i + 1];
            thetas_cumsum.resize(T + 1);
            float acc = 0.f;
            for (int i = 0; i <= T; i++) {
                acc += thetas[i];
                thetas_cumsum[i] = acc - thetas[0];
            }
            dt = -1.f / thetas_cumsum[T] * std::log(0.005f);
            sigma_bars.resize(T + 1);
            for (int i = 0; i <= T; i++)
                sigma_bars[i] = std::sqrt(max_sigma * max_sigma * (1.f - std::exp(-2.f * thetas_cumsum[i] * dt)));
        }
    };

}  // namespace daclip

struct DaCLIPUIR : public GGMLRunner {
    std::unique_ptr<daclip::VisionTower> clip, control;
    std::unique_ptr<daclip::ConditionalUNet> unet;
    daclip::IRSDESchedule sde;
    std::vector<float> image_context, degra_context;  // 512 each, from encode()
    uint64_t seed  = 42;
    uint64_t calls = 0;

    static bool is_daclip(const String2TensorStorage& tensors) {
        return tensors.count("control.transformer.zero_modules.0.weight") && tensors.count("unet.init_conv.weight") &&
               tensors.count("clip.conv1.weight");
    }

    DaCLIPUIR(ggml_backend_t backend,
              const String2TensorStorage& tensor_storage_map      = {},
              std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager) {
        if (!is_daclip(tensor_storage_map))
            return;
        clip    = std::make_unique<daclip::VisionTower>(false);
        control = std::make_unique<daclip::VisionTower>(true);
        unet    = std::make_unique<daclip::ConditionalUNet>();
        clip->init(params_ctx, tensor_storage_map, "clip");
        control->init(params_ctx, tensor_storage_map, "control");
        unet->init(params_ctx, tensor_storage_map, "unet");
        // the innermost self-attention has (W/8)*(H/8) tokens; without flash attention
        // its score matrix dominates time and memory
        set_flash_attention_enabled(true);
        if (const char* s = std::getenv("SD_DACLIP_SEED"))
            seed = std::strtoull(s, nullptr, 10);
    }

    bool valid() const { return unet != nullptr; }

    std::string get_desc() override {
        return "daclip-uir";
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        if (!unet)
            return;
        clip->get_param_tensors(tensors, "clip");
        control->get_param_tensors(tensors, "control");
        unet->get_param_tensors(tensors, "unet");
    }

    // CLIP preprocessing as in the reference (torchvision Resize(224, BICUBIC) on a PIL
    // uint8 image, CenterCrop(224), Normalize). PIL resamples horizontally then
    // vertically, with an antialiased bicubic (a = -0.5) kernel and uint8 rounding after
    // each pass.
    static std::vector<float> clip_preprocess(const sd::Tensor<float>& img) {
        const int w = (int)img.shape()[0], h = (int)img.shape()[1];
        int nw, nh;
        if (w <= h) {
            nw = daclip::kImage;
            nh = (int)((int64_t)daclip::kImage * h / w);
        } else {
            nh = daclip::kImage;
            nw = (int)((int64_t)daclip::kImage * w / h);
        }
        auto cubic = [](double x) {
            const double a = -0.5;
            x              = std::fabs(x);
            if (x < 1.0)
                return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
            if (x < 2.0)
                return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
            return 0.0;
        };
        struct Coeffs {
            std::vector<int> start, count;
            std::vector<std::vector<double>> k;
        };
        auto coeffs = [&](int in, int out) {
            Coeffs c;
            const double scale   = (double)in / out;
            const double fscale  = std::max(scale, 1.0);
            const double support = 2.0 * fscale;
            for (int xx = 0; xx < out; xx++) {
                const double center = (xx + 0.5) * scale;
                int xmin            = std::max((int)(center - support + 0.5), 0);
                int xmax            = std::min((int)(center + support + 0.5), in) - xmin;
                std::vector<double> k(xmax);
                double ww = 0.0;
                for (int i = 0; i < xmax; i++) {
                    k[i] = cubic((i + xmin - center + 0.5) / fscale);
                    ww += k[i];
                }
                for (auto& v : k)
                    v = ww != 0.0 ? v / ww : 0.0;
                c.start.push_back(xmin);
                c.count.push_back(xmax);
                c.k.push_back(std::move(k));
            }
            return c;
        };
        auto clip8 = [](double v) { return (float)std::min(255.0, std::max(0.0, std::floor(v + 0.5))); };
        // uint8 source, as the reference converts the image with (x * 255).astype(uint8)
        std::vector<float> src((size_t)w * h * 3);
        for (size_t i = 0; i < src.size(); i++)
            src[i] = clip8(img.data()[i] * 255.0);
        std::vector<float> tmp((size_t)nw * h * 3), dst((size_t)nw * nh * 3);
        if (nw != w) {
            auto cx = coeffs(w, nw);
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < nw; x++) {
                        double acc = 0.0;
                        for (int i = 0; i < cx.count[x]; i++)
                            acc += cx.k[x][i] * src[((size_t)c * h + y) * w + cx.start[x] + i];
                        tmp[((size_t)c * h + y) * nw + x] = clip8(acc);
                    }
        } else {
            tmp = src;
        }
        if (nh != h) {
            auto cy = coeffs(h, nh);
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < nh; y++)
                    for (int x = 0; x < nw; x++) {
                        double acc = 0.0;
                        for (int i = 0; i < cy.count[y]; i++)
                            acc += cy.k[y][i] * tmp[((size_t)c * h + cy.start[y] + i) * nw + x];
                        dst[((size_t)c * nh + y) * nw + x] = clip8(acc);
                    }
        } else {
            dst = tmp;
        }
        const int top = (int)std::lround((nh - daclip::kImage) / 2.0), left = (int)std::lround((nw - daclip::kImage) / 2.0);
        const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
        const float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
        std::vector<float> out((size_t)daclip::kImage * daclip::kImage * 3);
        for (int c = 0; c < 3; c++)
            for (int y = 0; y < daclip::kImage; y++)
                for (int x = 0; x < daclip::kImage; x++)
                    out[((size_t)c * daclip::kImage + y) * daclip::kImage + x] =
                        (dst[((size_t)c * nh + y + top) * nw + x + left] / 255.f - mean[c]) / stdv[c];
        return out;
    }

    ggml_cgraph* build_encode_graph(const sd::Tensor<float>& image) {
        ggml_cgraph* gf = new_graph_custom(1 << 14);
        auto x          = make_input(image);
        auto ctx        = get_context();
        std::vector<ggml_tensor*> hiddens;
        auto degra = control->forward(&ctx, x, hiddens);
        auto img   = clip->forward(&ctx, x, hiddens);
        ggml_build_forward_expand(gf, ggml_concat(compute_ctx, img, degra, 0));
        return gf;
    }

    // Computes the image and degradation embeddings from the whole image [W, H, 3, 1].
    bool encode(int n_threads, const sd::Tensor<float>& img) {
        sd::Tensor<float> x({daclip::kImage, daclip::kImage, 3, 1});
        auto pre = clip_preprocess(img);
        std::copy(pre.begin(), pre.end(), x.data());
        auto get_graph = [&]() -> ggml_cgraph* { return build_encode_graph(x); };
        auto out       = GGMLRunner::compute(get_graph, n_threads, false);
        if (!out || out->numel() != 2 * daclip::kEmbed)
            return false;
        image_context.assign(out->data(), out->data() + daclip::kEmbed);
        degra_context.assign(out->data() + daclip::kEmbed, out->data() + 2 * daclip::kEmbed);
        return true;
    }

    ggml_cgraph* build_unet_graph(const sd::Tensor<float>& xt, const sd::Tensor<float>& mu, const sd::Tensor<float>& temb,
                                  const sd::Tensor<float>& degra, const sd::Tensor<float>& image) {
        ggml_cgraph* gf = new_graph_custom(1 << 15);
        auto ctx        = get_context();
        auto out        = unet->forward(&ctx, make_input(xt), make_input(mu), make_input(temb), make_input(degra), make_input(image));
        ggml_build_forward_expand(gf, out);
        return gf;
    }

    // One noise prediction on padded [W, H, 3, 1] inputs (W, H multiples of 16).
    sd::Tensor<float> predict_noise(int n_threads, const sd::Tensor<float>& xt, const sd::Tensor<float>& mu, float t) {
        sd::Tensor<float> temb({daclip::kNF, 1});
        const int half   = daclip::kNF / 2;
        const double emb = std::log(10000.0) / (half - 1);
        for (int i = 0; i < half; i++) {
            const float f       = (float)std::exp(-emb * i);
            temb.data()[i]      = std::sin(t * f);
            temb.data()[i + half] = std::cos(t * f);
        }
        sd::Tensor<float> degra({daclip::kEmbed, 1}), image({daclip::kEmbed, 1, 1});
        std::copy(degra_context.begin(), degra_context.end(), degra.data());
        std::copy(image_context.begin(), image_context.end(), image.data());
        auto get_graph = [&]() -> ggml_cgraph* { return build_unet_graph(xt, mu, temb, degra, image); };
        return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), xt.dim());
    }

    static sd::Tensor<float> reflect_pad(const sd::Tensor<float>& x, int64_t pw, int64_t ph) {
        const int64_t w = x.shape()[0], h = x.shape()[1], ch = x.shape()[2];
        if (pw == w && ph == h)
            return x;
        sd::Tensor<float> padded({pw, ph, ch, 1});
        auto reflect = [](int64_t i, int64_t n) {
            if (n == 1)
                return int64_t(0);
            const int64_t period = 2 * (n - 1);
            i %= period;
            return i < n ? i : period - i;
        };
        for (int64_t c = 0; c < ch; c++)
            for (int64_t yy = 0; yy < ph; yy++)
                for (int64_t xx = 0; xx < pw; xx++)
                    padded.data()[(c * ph + yy) * pw + xx] = x.data()[(c * h + reflect(yy, h)) * w + reflect(xx, w)];
        return padded;
    }

    // Restores one tile x: [W, H, 3, 1] in [0, 1]. encode() must have run.
    sd::Tensor<float> compute(const int n_threads, const sd::Tensor<float>& x) {
        if (image_context.empty())
            return {};
        const int64_t w = x.shape()[0], h = x.shape()[1];
        const int64_t pw = (w + 15) / 16 * 16, ph = (h + 15) / 16 * 16;
        const size_t n   = (size_t)w * h * 3;
        sd::Tensor<float> mu({w, h, 3, 1});
        std::copy(x.data(), x.data() + n, mu.data());
        const auto mu_pad = reflect_pad(mu, pw, ph);

        std::mt19937_64 rng(seed + 0x9E3779B97F4A7C15ull * (++calls));
        std::normal_distribution<float> normal(0.f, 1.f);
        sd::Tensor<float> xt({w, h, 3, 1});
        for (size_t i = 0; i < n; i++)
            xt.data()[i] = mu.data()[i] + normal(rng) * sde.max_sigma;

        for (int t = sde.T; t >= 1; t--) {
            auto noise_pad = predict_noise(n_threads, reflect_pad(xt, pw, ph), mu_pad, (float)t);
            if (noise_pad.empty())
                return {};
            const float A1 = std::exp(-sde.thetas[t] * sde.dt);
            const float B1 = std::exp(-sde.thetas_cumsum[t] * sde.dt);
            const float C1 = std::exp(-sde.thetas_cumsum[t - 1] * sde.dt);
            const float term1 = A1 * (1.f - C1 * C1) / (1.f - B1 * B1);
            const float term2 = C1 * (1.f - A1 * A1) / (1.f - B1 * B1);
            const float A2 = std::exp(-2.f * sde.thetas[t] * sde.dt);
            const float B2 = std::exp(-2.f * sde.thetas_cumsum[t] * sde.dt);
            const float C2 = std::exp(-2.f * sde.thetas_cumsum[t - 1] * sde.dt);
            const float var = std::max((1.f - A2) * (1.f - C2) / (1.f - B2), 1e-20f * sde.dt);
            const float stdv = std::exp(0.5f * std::log(var)) * sde.max_sigma;
            const float x0s  = std::exp(sde.thetas_cumsum[t] * sde.dt);
            const float sb   = sde.sigma_bars[t];
            for (int64_t c = 0; c < 3; c++)
                for (int64_t yy = 0; yy < h; yy++)
                    for (int64_t xx = 0; xx < w; xx++) {
                        const size_t i  = (size_t)(c * h + yy) * w + xx;
                        const float m   = mu.data()[i];
                        const float nz  = noise_pad.data()[(size_t)(c * ph + yy) * pw + xx];
                        const float x0  = (xt.data()[i] - m - sb * nz) * x0s + m;
                        const float mean = term1 * (xt.data()[i] - m) + term2 * (x0 - m) + m;
                        xt.data()[i]    = mean + stdv * normal(rng);
                    }
        }
        for (size_t i = 0; i < n; i++)
            xt.data()[i] = std::min(1.f, std::max(0.f, xt.data()[i]));
        return xt;
    }
};

#endif  // __SD_MODEL_UPSCALER_DACLIP_HPP__
