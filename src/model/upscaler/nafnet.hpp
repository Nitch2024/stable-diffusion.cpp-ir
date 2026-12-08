#ifndef __SD_MODEL_UPSCALER_NAFNET_HPP__
#define __SD_MODEL_UPSCALER_NAFNET_HPP__

#include <algorithm>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "core/util.h"
#include "model/common/ggml_block.hpp"

/*
    ===================================   NAFNet   ===================================
    References:
    https://github.com/megvii-research/NAFNet
    https://arxiv.org/abs/2204.04676

    A U-Net of NAFBlocks (LayerNorm, depthwise conv, SimpleGate, simplified channel
    attention) for denoising (SIDD) and deblurring (GoPro, REDS). Image in, image out
    at the same size. Inputs are zero padded on the right/bottom to a multiple of
    2^levels and cropped back, as in the reference.

    The deblurring models are evaluated with TLC ("test-time local converter"): the
    global average pool of each channel attention becomes a sliding mean whose window
    is 1.5x the training crop (384 px at full resolution, halved per level), replicate
    padded back to full size. The checkpoints do not record this, so the conversion
    script stores the full-resolution window as the length of a 1-D tensor named
    "tlc_kernel". Without it the pool is global, as for the SIDD models.

    Activations reach about 1e5, so convolutions use float32 weights (f16 im2col
    overflows) and LayerNorm uses a two-pass mean/variance.

    Tensors use the ggml image layout [W, H, C, N].
*/

struct NAFNetConfig {
    int width = 32;
    int middle = 1;
    std::vector<int> enc_blocks;
    std::vector<int> dec_blocks;
    int tlc_kernel = 0;  // full-resolution TLC window, 0 = global pool

    bool is_valid() const {
        return width > 0 && !enc_blocks.empty() && enc_blocks.size() == dec_blocks.size();
    }

    int pad_multiple() const {
        return 1 << enc_blocks.size();
    }

    static NAFNetConfig detect_from_weights(const String2TensorStorage& tensors, const std::string& prefix = "") {
        NAFNetConfig c;
        auto has = [&](const std::string& name) {
            return tensors.count(prefix.empty() ? name : prefix + "." + name) > 0;
        };
        auto count = [&](const std::string& stage) {
            int n = 0;
            while (has(stage + "." + std::to_string(n) + ".conv1.weight"))
                n++;
            return n;
        };
        auto intro = tensors.find(prefix.empty() ? "intro.weight" : prefix + ".intro.weight");
        if (intro == tensors.end() || intro->second.n_dims != 4 || intro->second.ne[2] != 3) {
            c.width = 0;
            return c;
        }
        c.width = (int)intro->second.ne[3];
        for (int i = 0; has("downs." + std::to_string(i) + ".weight"); i++)
            c.enc_blocks.push_back(count("encoders." + std::to_string(i)));
        for (int i = 0; has("ups." + std::to_string(i) + ".0.weight"); i++)
            c.dec_blocks.push_back(count("decoders." + std::to_string(i)));
        c.middle = count("middle_blks");
        auto tlc = tensors.find(prefix.empty() ? "tlc_kernel" : prefix + ".tlc_kernel");
        if (tlc != tensors.end())
            c.tlc_kernel = (int)tlc->second.ne[0];
        LOG_VERBOSE("nafnet: width=%d levels=%d middle=%d tlc=%d", c.width, (int)c.enc_blocks.size(), c.middle, c.tlc_kernel);
        return c;
    }
};

namespace nafnet {
    // Replicate padding along dim 0 or 1 of [W, H, C, N].
    inline ggml_tensor* replicate_pad(ggml_context* ctx, ggml_tensor* x, int dim, int left, int right) {
        auto edge = [&](bool first, int count) {
            int64_t ne[4] = {x->ne[0], x->ne[1], x->ne[2], x->ne[3]};
            ne[dim]        = 1;
            const size_t offset = first ? 0 : (x->ne[dim] - 1) * x->nb[dim];
            auto slice    = ggml_view_4d(ctx, x, ne[0], ne[1], ne[2], ne[3], x->nb[1], x->nb[2], x->nb[3], offset);
            ne[dim]       = count;
            return ggml_repeat_4d(ctx, ggml_cont(ctx, slice), ne[0], ne[1], ne[2], ne[3]);
        };
        if (left > 0)
            x = ggml_concat(ctx, edge(true, left), x, dim);
        if (right > 0)
            x = ggml_concat(ctx, x, edge(false, right), dim);
        return x;
    }

    // torch.nn.PixelShuffle: [W, H, C*r*r] -> [W*r, H*r, C]
    inline ggml_tensor* pixel_shuffle(ggml_context* ctx, ggml_tensor* x, int r) {
        const int64_t w = x->ne[0];
        const int64_t h = x->ne[1];
        const int64_t c = x->ne[2] / (r * r);
        const int64_t n = x->ne[3];
        x               = ggml_reshape_4d(ctx, x, w, h, r, r * c * n);
        x               = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3));
        x               = ggml_reshape_4d(ctx, x, r * w, h, r, c * n);
        x               = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        return ggml_reshape_4d(ctx, x, r * w, r * h, c, n);
    }
}

// Conv2d with float32 weights: NAFNet's activations reach about 6e4, close to the
// float16 limit, and the default f16 weights make im2col overflow.
class NAFConv2d : public Conv2d {
protected:
    void init_params(ggml_context* ctx, const String2TensorStorage& = {}, const std::string prefix = "") override {
        this->prefix     = prefix;
        params["weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kernel_size.second, kernel_size.first, in_channels, out_channels);
        if (bias)
            params["bias"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_channels);
    }

public:
    using Conv2d::Conv2d;
};

class NAFLayerNorm2d : public UnaryBlock {
protected:
    int64_t channels;
    void init_params(ggml_context* ctx, const String2TensorStorage& = {}, const std::string = "") override {
        params["weight"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
        params["bias"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
    }

public:
    explicit NAFLayerNorm2d(int64_t channels)
        : channels(channels) {}
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        // Two-pass mean/variance as in the reference. NAFNet's activations reach ~1e5,
        // where ggml_norm loses the variance to rounding and can return NaN.
        auto g  = ctx->ggml_ctx;
        x       = ggml_cont(g, ggml_permute(g, x, 1, 2, 0, 3));  // [C, W, H]
        auto xc = ggml_sub(g, x, ggml_mean(g, x));
        auto sd = ggml_sqrt(g, ggml_scale_bias(g, ggml_mean(g, ggml_sqr(g, xc)), 1.0f, 1e-6f));
        x       = ggml_add(g, ggml_mul(g, ggml_div(g, xc, sd), params["weight"]), params["bias"]);
        return ggml_cont(g, ggml_permute(g, x, 2, 0, 1, 3));
    }
};

class NAFDepthwiseConv : public UnaryBlock {
protected:
    int64_t channels;
    void init_params(ggml_context* ctx, const String2TensorStorage& = {}, const std::string = "") override {
        params["weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, 1, channels);
        params["bias"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, channels);
    }

public:
    explicit NAFDepthwiseConv(int64_t channels)
        : channels(channels) {}
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        return ggml_ext_conv_2d_grouped(ctx, x, params["weight"], params["bias"], (int)channels, 1, 1, 1, 1, 1, 1, true);
    }
};

class NAFBlock : public GGMLBlock {
protected:
    int64_t c;
    int pool_kernel;  // TLC window at this level, 0 = global
    void init_params(ggml_context* ctx, const String2TensorStorage& = {}, const std::string = "") override {
        params["beta"]  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, c, 1);
        params["gamma"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, c, 1);
    }

    // AdaptiveAvgPool2d(1), or TLC's sliding mean
    ggml_tensor* pool(ggml_context* ctx, ggml_tensor* x) const {
        const int64_t w = x->ne[0], h = x->ne[1], ch = x->ne[2];
        if (pool_kernel <= 0 || (pool_kernel >= w && pool_kernel >= h)) {
            auto m = ggml_mean(ctx, ggml_reshape_2d(ctx, x, w * h, ch));
            return ggml_reshape_4d(ctx, m, 1, 1, ch, 1);
        }
        const int kw = (int)std::min<int64_t>(pool_kernel, w);
        const int kh = (int)std::min<int64_t>(pool_kernel, h);
        // separable valid box filter, then replicate pad back to [w, h], centered
        auto out = x;
        if (kw > 1)
            out = ggml_pool_2d(ctx, out, GGML_OP_POOL_AVG, kw, 1, 1, 1, 0, 0);
        if (kh > 1)
            out = ggml_pool_2d(ctx, out, GGML_OP_POOL_AVG, 1, kh, 1, 1, 0, 0);
        const int dw = (int)(w - out->ne[0]);
        const int dh = (int)(h - out->ne[1]);
        out          = nafnet::replicate_pad(ctx, out, 0, dw / 2, (dw + 1) / 2);
        out          = nafnet::replicate_pad(ctx, out, 1, dh / 2, (dh + 1) / 2);
        return out;
    }

public:
    NAFBlock(int64_t c, int pool_kernel)
        : c(c), pool_kernel(pool_kernel) {
        blocks["norm1"] = std::make_shared<NAFLayerNorm2d>(c);
        blocks["norm2"] = std::make_shared<NAFLayerNorm2d>(c);
        blocks["conv1"] = std::make_shared<NAFConv2d>(c, 2 * c, std::pair{1, 1});
        blocks["conv2"] = std::make_shared<NAFDepthwiseConv>(2 * c);
        blocks["conv3"] = std::make_shared<NAFConv2d>(c, c, std::pair{1, 1});
        blocks["sca.1"] = std::make_shared<NAFConv2d>(c, c, std::pair{1, 1});
        blocks["conv4"] = std::make_shared<NAFConv2d>(c, 2 * c, std::pair{1, 1});
        blocks["conv5"] = std::make_shared<NAFConv2d>(c, c, std::pair{1, 1});
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* inp) {
        auto g    = ctx->ggml_ctx;
        auto conv = [&](const std::string& name, ggml_tensor* t) {
            return std::dynamic_pointer_cast<NAFConv2d>(blocks[name])->forward(ctx, t);
        };
        auto norm = [&](const std::string& name, ggml_tensor* t) {
            return std::dynamic_pointer_cast<NAFLayerNorm2d>(blocks[name])->forward(ctx, t);
        };
        auto gate = [&](ggml_tensor* t) {  // SimpleGate: first half * second half of channels
            const int64_t half = t->ne[2] / 2;
            auto a = ggml_view_4d(g, t, t->ne[0], t->ne[1], half, t->ne[3], t->nb[1], t->nb[2], t->nb[3], 0);
            auto b = ggml_view_4d(g, t, t->ne[0], t->ne[1], half, t->ne[3], t->nb[1], t->nb[2], t->nb[3], half * t->nb[2]);
            return ggml_mul(g, ggml_cont(g, a), b);
        };
        auto x = conv("conv1", norm("norm1", inp));
        x      = std::dynamic_pointer_cast<NAFDepthwiseConv>(blocks["conv2"])->forward(ctx, x);
        x      = gate(x);
        x      = ggml_mul(g, x, conv("sca.1", pool(g, x)));
        x      = conv("conv3", x);
        auto y = ggml_add(g, inp, ggml_mul(g, x, params["beta"]));
        x      = gate(conv("conv4", norm("norm2", y)));
        x      = conv("conv5", x);
        return ggml_add(g, y, ggml_mul(g, x, params["gamma"]));
    }
};

class NAFNetNet : public GGMLBlock {
protected:
    NAFNetConfig cfg;

    static std::string name(const std::string& stage, size_t i, int j) {
        return stage + "." + std::to_string(i) + "." + std::to_string(j);
    }
    int level_kernel(size_t level) const {
        return cfg.tlc_kernel > 0 ? std::max(1, cfg.tlc_kernel >> level) : 0;
    }

public:
    explicit NAFNetNet(NAFNetConfig config)
        : cfg(std::move(config)) {
        int64_t chan    = cfg.width;
        blocks["intro"] = std::make_shared<NAFConv2d>(3, chan, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1});
        for (size_t i = 0; i < cfg.enc_blocks.size(); i++) {
            for (int j = 0; j < cfg.enc_blocks[i]; j++)
                blocks[name("encoders", i, j)] = std::make_shared<NAFBlock>(chan, level_kernel(i));
            blocks["downs." + std::to_string(i)] = std::make_shared<NAFConv2d>(chan, 2 * chan, std::pair{2, 2}, std::pair{2, 2});
            chan *= 2;
        }
        for (int j = 0; j < cfg.middle; j++)
            blocks["middle_blks." + std::to_string(j)] = std::make_shared<NAFBlock>(chan, level_kernel(cfg.enc_blocks.size()));
        for (size_t i = 0; i < cfg.dec_blocks.size(); i++) {
            blocks["ups." + std::to_string(i) + ".0"] = std::make_shared<NAFConv2d>(chan, chan * 2, std::pair{1, 1}, std::pair{1, 1},
                                                                                  std::pair{0, 0}, std::pair{1, 1}, false);
            chan /= 2;
            const size_t level = cfg.dec_blocks.size() - 1 - i;
            for (int j = 0; j < cfg.dec_blocks[i]; j++)
                blocks[name("decoders", i, j)] = std::make_shared<NAFBlock>(chan, level_kernel(level));
        }
        blocks["ending"] = std::make_shared<NAFConv2d>(cfg.width, 3, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1});
    }

    // x: [W, H, 3, 1], already padded
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* inp) {
        auto g     = ctx->ggml_ctx;
        auto conv  = [&](const std::string& n, ggml_tensor* t) {
            return std::dynamic_pointer_cast<NAFConv2d>(blocks[n])->forward(ctx, t);
        };
        auto block = [&](const std::string& n, ggml_tensor* t) {
            t = std::dynamic_pointer_cast<NAFBlock>(blocks[n])->forward(ctx, t);
            sd::ggml_graph_cut::mark_graph_cut(t, "nafnet." + n, "x");
            return t;
        };
        auto x = conv("intro", inp);
        std::vector<ggml_tensor*> skips;
        for (size_t i = 0; i < cfg.enc_blocks.size(); i++) {
            for (int j = 0; j < cfg.enc_blocks[i]; j++)
                x = block(name("encoders", i, j), x);
            skips.push_back(x);
            x = conv("downs." + std::to_string(i), x);
        }
        for (int j = 0; j < cfg.middle; j++)
            x = block("middle_blks." + std::to_string(j), x);
        for (size_t i = 0; i < cfg.dec_blocks.size(); i++) {
            x = nafnet::pixel_shuffle(g, conv("ups." + std::to_string(i) + ".0", x), 2);
            x = ggml_add(g, x, skips[skips.size() - 1 - i]);
            for (int j = 0; j < cfg.dec_blocks[i]; j++)
                x = block(name("decoders", i, j), x);
        }
        return ggml_add(g, conv("ending", x), inp);
    }
};

struct NAFNet : public GGMLRunner {
    NAFNetConfig config;
    std::unique_ptr<NAFNetNet> net;

    NAFNet(ggml_backend_t backend,
           const String2TensorStorage& tensor_storage_map      = {},
           std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager),
          config(NAFNetConfig::detect_from_weights(tensor_storage_map)) {
        if (!config.is_valid())
            return;
        net = std::make_unique<NAFNetNet>(config);
        net->init(params_ctx, tensor_storage_map, "");
    }

    std::string get_desc() override {
        return "nafnet";
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        if (net)
            net->get_param_tensors(tensors);
    }

    ggml_cgraph* build_graph(const sd::Tensor<float>& x_tensor) {
        if (!net)
            return nullptr;
        ggml_cgraph* gf  = new_graph_custom(1 << 16);
        ggml_tensor* x   = make_input(x_tensor);
        const int m      = config.pad_multiple();
        const int64_t w  = x->ne[0], h = x->ne[1];
        const int pw     = (int)((m - w % m) % m), ph = (int)((m - h % m) % m);
        if (pw || ph)
            x = ggml_pad(compute_ctx, x, pw, ph, 0, 0);  // zeros, right/bottom
        auto runner_ctx  = get_context();
        ggml_tensor* out = net->forward(&runner_ctx, x);
        if (pw || ph)
            out = ggml_cont(compute_ctx, ggml_view_4d(compute_ctx, out, w, h, out->ne[2], out->ne[3],
                                                       out->nb[1], out->nb[2], out->nb[3], 0));
        ggml_build_forward_expand(gf, out);
        return gf;
    }

    sd::Tensor<float> compute(const int n_threads, const sd::Tensor<float>& x) {
        auto get_graph = [&]() -> ggml_cgraph* { return build_graph(x); };
        return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), x.dim());
    }
};

#endif  // __SD_MODEL_UPSCALER_NAFNET_HPP__
