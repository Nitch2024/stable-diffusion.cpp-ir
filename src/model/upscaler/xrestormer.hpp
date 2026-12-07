#ifndef __SD_MODEL_UPSCALER_XRESTORMER_HPP__
#define __SD_MODEL_UPSCALER_XRESTORMER_HPP__

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "core/util.h"
#include "model/common/ggml_block.hpp"

/*
    ================================   X-Restormer   ================================
    References:
    https://github.com/Andrew0613/X-Restormer
    https://arxiv.org/abs/2310.11881

    A Restormer-style U-Net whose blocks pair transposed channel attention with
    overlapping cross-attention (OCAB): 8x8 query windows attend to 12x12 key/value
    windows with a decomposed relative position bias. The same network is trained
    for denoising, deblurring, deraining, dehazing and (with a bilinear pre-upsample)
    super-resolution.

    Tensors use the ggml image layout [W, H, C, N]. Inputs are reflect padded on the
    right/bottom to a multiple of 64 (the U-Net depth times the window size) and the
    output is cropped back, as in the reference test code.

    The checkpoints do not record the SR factor; the conversion script stores it as
    the length of a 1-D tensor named "upscale_factor". Without it the scale is 1.
*/

struct XRestormerConfig {
    int scale                     = 1;
    int dim                       = 48;
    std::array<int, 4> num_blocks = {2, 4, 4, 4};
    int num_refinement            = 4;
    std::array<int, 4> ch_heads   = {1, 2, 4, 8};
    std::array<int, 4> sp_heads   = {1, 2, 4, 8};
    std::array<int, 4> ffn_hidden = {127, 255, 510, 1021};
    int ffn_hidden_dec1           = 255;  // level-1 decoder and refinement run at 2*dim
    int window                    = 8;
    int overlap_window            = 12;
    int dim_head                  = 16;

    bool is_valid() const {
        return dim > 0 && scale > 0 && num_blocks[0] > 0 && overlap_window > window;
    }

    int pad_multiple() const {
        // The network sees the scaled image, which must divide by window * 2^3.
        const int m = window * 8;
        return m / std::gcd(m, scale);
    }

    static XRestormerConfig detect_from_weights(const String2TensorStorage& tensors, const std::string& prefix = "") {
        XRestormerConfig c;
        auto get = [&](const std::string& name) -> const TensorStorage* {
            auto it = tensors.find(prefix.empty() ? name : prefix + "." + name);
            return it == tensors.end() ? nullptr : &it->second;
        };
        auto count = [&](const std::string& stage) {
            int n = 0;
            while (get(stage + "." + std::to_string(n) + ".norm1.body.weight") != nullptr)
                n++;
            return n;
        };
        const TensorStorage* embed = get("patch_embed.proj.weight");
        if (embed == nullptr || embed->n_dims != 4 || embed->ne[2] != 3) {
            c.dim = 0;
            return c;
        }
        c.dim                                     = (int)embed->ne[3];
        const std::array<std::string, 4> encoders = {"encoder_level1", "encoder_level2", "encoder_level3", "latent"};
        for (int i = 0; i < 4; i++) {
            c.num_blocks[i] = count(encoders[i]);
            if (c.num_blocks[i] == 0) {
                c.dim = 0;
                return c;
            }
            const std::string b = encoders[i] + ".0.";
            auto temp           = get(b + "channel_attn.temperature");
            auto rel            = get(b + "spatial_attn.rel_pos_emb.rel_height");
            auto qkv            = get(b + "spatial_attn.qkv.weight");
            auto ffn            = get(b + "channel_ffn.project_out.weight");
            if (temp == nullptr || rel == nullptr || qkv == nullptr || ffn == nullptr) {
                c.dim = 0;
                return c;
            }
            c.ch_heads[i]     = (int)temp->ne[2];
            c.dim_head        = (int)rel->ne[0];
            c.overlap_window  = (int)(rel->ne[1] + 1) / 2;
            c.sp_heads[i]     = (int)(qkv->ne[3] / 3 / c.dim_head);
            c.ffn_hidden[i]   = (int)ffn->ne[2];
        }
        c.num_refinement = count("refinement");
        if (auto f = get("decoder_level1.0.channel_ffn.project_out.weight"))
            c.ffn_hidden_dec1 = (int)f->ne[2];
        if (auto s = get("upscale_factor"))
            c.scale = (int)s->ne[0];
        // window_size is not stored; the released models use 8 with overlap ratio 0.5.
        c.window = 8;
        LOG_VERBOSE("xrestormer: scale=%d dim=%d blocks=[%d,%d,%d,%d] refine=%d window=%d/%d",
                    c.scale, c.dim, c.num_blocks[0], c.num_blocks[1], c.num_blocks[2], c.num_blocks[3],
                    c.num_refinement, c.window, c.overlap_window);
        return c;
    }
};

namespace xrestormer {
    // [W, H, C, N] <-> [C, W, H, N]
    inline ggml_tensor* to_channels_first(GGMLRunnerContext* ctx, ggml_tensor* x) {
        return ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, x, 1, 2, 0, 3));
    }
    inline ggml_tensor* to_channels_last(GGMLRunnerContext* ctx, ggml_tensor* x) {
        return ggml_cont(ctx->ggml_ctx, ggml_permute(ctx->ggml_ctx, x, 2, 0, 1, 3));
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

    // torch.nn.PixelUnshuffle(2): [W, H, C] -> [W/2, H/2, C*4], channel = c*4 + i*2 + j
    inline ggml_tensor* pixel_unshuffle2(ggml_context* ctx, ggml_tensor* x) {
        const int64_t w = x->ne[0] / 2;
        const int64_t h = x->ne[1] / 2;
        const int64_t c = x->ne[2];
        x               = ggml_reshape_4d(ctx, x, 2, w, 2, h * c);              // [j, w2, i, (h2, c)]
        x               = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));     // [w2, j, i, (h2, c)]
        x               = ggml_reshape_4d(ctx, x, w, 4, h, c);                  // [w2, (j, i), h2, c]
        x               = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));     // [w2, h2, (j, i), c]
        return ggml_reshape_4d(ctx, x, w, h, 4 * c, 1);
    }
}

class XRLayerNorm : public UnaryBlock {
protected:
    int64_t dim;
    void init_params(ggml_context* ctx, const String2TensorStorage& = {}, const std::string = "") override {
        params["body.weight"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
        params["body.bias"]   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, dim);
    }

public:
    explicit XRLayerNorm(int64_t dim)
        : dim(dim) {}
    // x: [W, H, C] -> normalized over C, returned channels-first [C, W, H]
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        x = xrestormer::to_channels_first(ctx, x);
        return ggml_ext_layer_norm(ctx, x, params["body.weight"], params["body.bias"], 1e-5f);
    }
};

class XRDepthwiseConv : public UnaryBlock {
protected:
    int64_t channels;
    void init_params(ggml_context* ctx, const String2TensorStorage& = {}, const std::string = "") override {
        params["weight"] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 3, 3, 1, channels);
    }

public:
    explicit XRDepthwiseConv(int64_t channels)
        : channels(channels) {}
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        return ggml_ext_conv_2d_grouped(ctx, x, params["weight"], nullptr, (int)channels, 1, 1, 1, 1, 1, 1, true);
    }
};

// 1x1 convolution without bias on a channels-first tensor [Cin, W, H] -> [Cout, W, H].
class XRPointwise : public GGMLBlock {
protected:
    int64_t in_ch, out_ch;
    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
        params["weight"] = ggml_new_tensor_4d(ctx, get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F16), 1, 1, in_ch, out_ch);
    }

public:
    XRPointwise(int64_t in_ch, int64_t out_ch)
        : in_ch(in_ch), out_ch(out_ch) {}
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
        auto w   = ggml_reshape_2d(ctx->ggml_ctx, params["weight"], in_ch, out_ch);
        auto out = ggml_mul_mat(ctx->ggml_ctx, w, ggml_reshape_2d(ctx->ggml_ctx, x, in_ch, x->ne[1] * x->ne[2]));
        return ggml_reshape_3d(ctx->ggml_ctx, out, out_ch, x->ne[1], x->ne[2]);
    }
};

// Gated-Dconv feed-forward: channels-first input, channels-last output.
class XRFeedForward : public GGMLBlock {
protected:
    int64_t hidden;

public:
    XRFeedForward(int64_t dim, int64_t hidden)
        : hidden(hidden) {
        blocks["project_in"]  = std::make_shared<XRPointwise>(dim, hidden * 2);
        blocks["dwconv"]      = std::make_shared<XRDepthwiseConv>(hidden * 2);
        blocks["project_out"] = std::make_shared<XRPointwise>(hidden, dim);
    }
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x_cf) {
        auto pin  = std::dynamic_pointer_cast<XRPointwise>(blocks["project_in"]);
        auto dw   = std::dynamic_pointer_cast<XRDepthwiseConv>(blocks["dwconv"]);
        auto pout = std::dynamic_pointer_cast<XRPointwise>(blocks["project_out"]);
        auto c    = ctx->ggml_ctx;
        auto h    = xrestormer::to_channels_last(ctx, pin->forward(ctx, x_cf));
        h         = dw->forward(ctx, h);  // [W, H, 2*hidden]
        auto x1   = ggml_view_3d(c, h, h->ne[0], h->ne[1], hidden, h->nb[1], h->nb[2], 0);
        auto x2   = ggml_view_3d(c, h, h->ne[0], h->ne[1], hidden, h->nb[1], h->nb[2], hidden * h->nb[2]);
        h         = ggml_mul(c, ggml_gelu_erf(c, ggml_cont(c, x1)), x2);
        h         = xrestormer::to_channels_first(ctx, h);
        return xrestormer::to_channels_last(ctx, pout->forward(ctx, h));
    }
};

// Transposed (channel) self-attention: channels-first input, channels-last output.
class XRChannelAttention : public GGMLBlock {
protected:
    int64_t dim;
    int heads;
    void init_params(ggml_context* ctx, const String2TensorStorage& = {}, const std::string = "") override {
        params["temperature"] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, heads);
    }

public:
    XRChannelAttention(int64_t dim, int heads)
        : dim(dim), heads(heads) {
        blocks["qkv"]         = std::make_shared<XRPointwise>(dim, dim * 3);
        blocks["qkv_dwconv"]  = std::make_shared<XRDepthwiseConv>(dim * 3);
        blocks["project_out"] = std::make_shared<XRPointwise>(dim, dim);
    }
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x_cf) {
        auto qkv_conv = std::dynamic_pointer_cast<XRPointwise>(blocks["qkv"]);
        auto dw       = std::dynamic_pointer_cast<XRDepthwiseConv>(blocks["qkv_dwconv"]);
        auto pout     = std::dynamic_pointer_cast<XRPointwise>(blocks["project_out"]);
        auto c        = ctx->ggml_ctx;
        const int64_t W = x_cf->ne[1], H = x_cf->ne[2], hw = W * H, dc = dim / heads;

        auto qkv   = dw->forward(ctx, xrestormer::to_channels_last(ctx, qkv_conv->forward(ctx, x_cf)));  // [W, H, 3C]
        auto chunk = [&](int i) {
            auto v = ggml_view_3d(c, qkv, W, H, dim, qkv->nb[1], qkv->nb[2], i * dim * qkv->nb[2]);
            return ggml_reshape_3d(c, ggml_cont(c, v), hw, dc, heads);
        };
        auto q    = ggml_l2_norm(c, chunk(0), 1e-12f);
        auto k    = ggml_l2_norm(c, chunk(1), 1e-12f);
        auto v    = chunk(2);
        auto attn = ggml_mul_mat(c, k, q);  // [dc_k, dc_q, heads]
        attn      = ggml_mul(c, attn, params["temperature"]);
        attn      = ggml_soft_max(c, attn);
        auto vt   = ggml_cont(c, ggml_transpose(c, v));  // [dc, hw, heads]
        auto out  = ggml_mul_mat(c, vt, attn);           // [hw, dc_q, heads]
        out       = ggml_reshape_3d(c, out, W, H, dim);
        return xrestormer::to_channels_last(ctx, pout->forward(ctx, xrestormer::to_channels_first(ctx, out)));
    }
};

// Overlapping cross-attention: channels-first input, channels-last output.
class XROCAB : public GGMLBlock {
protected:
    int64_t dim;
    int heads, dim_head, window, overlap;
    void init_params(ggml_context* ctx, const String2TensorStorage& = {}, const std::string = "") override {
        params["rel_pos_emb.rel_height"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim_head, 2 * overlap - 1);
        params["rel_pos_emb.rel_width"]  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim_head, 2 * overlap - 1);
    }

    // Unfold with kernel=overlap, stride=window, zero padding (overlap-window)/2 on a
    // channels-first tensor [C, W, H] -> [C, overlap*overlap, nW*nH].
    ggml_tensor* unfold(ggml_context* c, ggml_tensor* x) const {
        const int pad    = (overlap - window) / 2;
        const int extra  = overlap - window;
        const int64_t C  = x->ne[0];
        const int64_t nW = x->ne[1] / window;
        const int64_t nH = x->ne[2] / window;
        auto p           = ggml_pad_ext(c, x, 0, 0, pad, pad, pad, pad, 0, 0);  // [C, W+2p, H+2p]
        // windows along W
        auto a  = ggml_view_4d(c, p, C, window, nW, p->ne[2], p->nb[1], window * p->nb[1], p->nb[2], 0);
        auto b  = ggml_view_4d(c, p, C, extra, nW, p->ne[2], p->nb[1], window * p->nb[1], p->nb[2], window * p->nb[1]);
        auto kw = ggml_concat(c, ggml_cont(c, a), ggml_cont(c, b), 1);  // [C, ov, nW, H+2p]
        // windows along H
        const int64_t row = C * overlap * nW;
        auto a2 = ggml_view_3d(c, kw, row, window, nH, kw->nb[3], window * kw->nb[3], 0);
        auto b2 = ggml_view_3d(c, kw, row, extra, nH, kw->nb[3], window * kw->nb[3], window * kw->nb[3]);
        auto kh = ggml_concat(c, ggml_cont(c, a2), ggml_cont(c, b2), 1);  // [(C, kx, wx), ky, wy]
        kh      = ggml_reshape_4d(c, kh, C * overlap, nW, overlap, nH);
        kh      = ggml_cont(c, ggml_permute(c, kh, 0, 2, 1, 3));  // [(C, kx), ky, wx, wy]
        return ggml_reshape_3d(c, kh, C, overlap * overlap, nW * nH);
    }

public:
    XROCAB(int64_t dim, int heads, int dim_head, int window, int overlap)
        : dim(dim), heads(heads), dim_head(dim_head), window(window), overlap(overlap) {
        blocks["qkv"]         = std::make_shared<XRPointwise>(dim, (int64_t)heads * dim_head * 3);
        blocks["project_out"] = std::make_shared<XRPointwise>((int64_t)heads * dim_head, dim);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x_cf, ggml_tensor* rel_w_index, ggml_tensor* rel_h_index) {
        auto qkv_conv    = std::dynamic_pointer_cast<XRPointwise>(blocks["qkv"]);
        auto pout        = std::dynamic_pointer_cast<XRPointwise>(blocks["project_out"]);
        auto c           = ctx->ggml_ctx;
        const int64_t W  = x_cf->ne[1], H = x_cf->ne[2];
        const int64_t nW = W / window, nH = H / window, nwin = nW * nH;
        const int64_t inner = (int64_t)heads * dim_head;
        const int64_t nq = (int64_t)window * window, nk = (int64_t)overlap * overlap;

        auto qkv   = qkv_conv->forward(ctx, x_cf);  // [3*inner, W, H]
        auto chunk = [&](int i) {
            return ggml_cont(c, ggml_view_3d(c, qkv, inner, W, H, qkv->nb[1], qkv->nb[2], i * inner * qkv->nb[0]));
        };
        // queries: [d, nq, heads, nwin]
        auto q = ggml_reshape_4d(c, chunk(0), inner * window, nW, window, nH);
        q      = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));
        q      = ggml_reshape_4d(c, q, dim_head, heads, nq, nwin);
        q      = ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3));
        q      = ggml_scale(c, q, 1.0f / std::sqrt((float)dim_head));
        // keys: [d, nk, heads, nwin]; values: [nk, d, heads, nwin]
        auto k = ggml_reshape_4d(c, unfold(c, chunk(1)), dim_head, heads, nk, nwin);
        auto v = k;
        k      = ggml_cont(c, ggml_permute(c, k, 0, 2, 1, 3));
        v      = ggml_reshape_4d(c, unfold(c, chunk(2)), dim_head, heads, nk, nwin);
        v      = ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3));

        // relative position bias: per query, a [d, nk] table gathered from the 1-D embeddings
        auto table = ggml_add(c, ggml_get_rows(c, params["rel_pos_emb.rel_width"], rel_w_index),
                              ggml_get_rows(c, params["rel_pos_emb.rel_height"], rel_h_index));
        table      = ggml_reshape_4d(c, table, dim_head, nk, nq, 1);
        auto bias  = ggml_mul_mat(c, table, ggml_reshape_4d(c, q, dim_head, 1, nq, heads * nwin));  // [nk, 1, nq, heads*nwin]
        bias       = ggml_reshape_4d(c, bias, nk, nq, heads, nwin);

        auto attn = ggml_mul_mat(c, k, q);  // [nk, nq, heads, nwin]
        attn      = ggml_soft_max_ext(c, attn, bias, 1.0f, 0.0f);
        auto out  = ggml_mul_mat(c, v, attn);  // [d, nq, heads, nwin]

        out = ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3));  // [(d, heads), px, py, wx, wy]
        out = ggml_reshape_4d(c, out, inner * window, window, nW, nH);
        out = ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3));  // [(C, px), wx, py, wy]
        out = ggml_reshape_3d(c, out, inner, W, H);
        return xrestormer::to_channels_last(ctx, pout->forward(ctx, out));
    }
};

struct XRIndices {
    ggml_tensor* rel_w = nullptr;
    ggml_tensor* rel_h = nullptr;
};

class XRTransformerBlock : public GGMLBlock {
public:
    XRTransformerBlock(int64_t dim, int ch_heads, int sp_heads, int64_t ffn_hidden, const XRestormerConfig& cfg) {
        blocks["spatial_attn"] = std::make_shared<XROCAB>(dim, sp_heads, cfg.dim_head, cfg.window, cfg.overlap_window);
        blocks["channel_attn"] = std::make_shared<XRChannelAttention>(dim, ch_heads);
        for (int i = 1; i <= 4; i++)
            blocks["norm" + std::to_string(i)] = std::make_shared<XRLayerNorm>(dim);
        blocks["channel_ffn"] = std::make_shared<XRFeedForward>(dim, ffn_hidden);
        blocks["spatial_ffn"] = std::make_shared<XRFeedForward>(dim, ffn_hidden);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, const XRIndices& idx) {
        auto norm = [&](int i, ggml_tensor* t) {
            return std::dynamic_pointer_cast<XRLayerNorm>(blocks["norm" + std::to_string(i)])->forward(ctx, t);
        };
        auto ca  = std::dynamic_pointer_cast<XRChannelAttention>(blocks["channel_attn"]);
        auto sa  = std::dynamic_pointer_cast<XROCAB>(blocks["spatial_attn"]);
        auto cf  = std::dynamic_pointer_cast<XRFeedForward>(blocks["channel_ffn"]);
        auto sf  = std::dynamic_pointer_cast<XRFeedForward>(blocks["spatial_ffn"]);
        auto c   = ctx->ggml_ctx;
        x        = ggml_add(c, x, ca->forward(ctx, norm(1, x)));
        x        = ggml_add(c, x, cf->forward(ctx, norm(2, x)));
        x        = ggml_add(c, x, sa->forward(ctx, norm(3, x), idx.rel_w, idx.rel_h));
        x        = ggml_add(c, x, sf->forward(ctx, norm(4, x)));
        return x;
    }
};

class XRestormerNet : public GGMLBlock {
protected:
    XRestormerConfig cfg;

    void add_stage(const std::string& name, int n, int64_t dim, int level, int64_t ffn_hidden) {
        for (int i = 0; i < n; i++)
            blocks[name + "." + std::to_string(i)] = std::make_shared<XRTransformerBlock>(dim, cfg.ch_heads[level], cfg.sp_heads[level], ffn_hidden, cfg);
    }

    ggml_tensor* run_stage(GGMLRunnerContext* ctx, const std::string& name, int n, ggml_tensor* x, const XRIndices& idx) {
        for (int i = 0; i < n; i++) {
            x = std::dynamic_pointer_cast<XRTransformerBlock>(blocks[name + "." + std::to_string(i)])->forward(ctx, x, idx);
            sd::ggml_graph_cut::mark_graph_cut(x, "xrestormer." + name + "." + std::to_string(i), "x");
        }
        return x;
    }

    ggml_tensor* conv(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x) {
        return std::dynamic_pointer_cast<Conv2d>(blocks[name])->forward(ctx, x);
    }

public:
    explicit XRestormerNet(XRestormerConfig config)
        : cfg(std::move(config)) {
        const int64_t d = cfg.dim;
        blocks["patch_embed.proj"] = std::make_shared<Conv2d>(3, d, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1}, std::pair{1, 1}, false);
        add_stage("encoder_level1", cfg.num_blocks[0], d, 0, cfg.ffn_hidden[0]);
        blocks["down1_2.body.0"] = std::make_shared<Conv2d>(d, d / 2, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1}, std::pair{1, 1}, false);
        add_stage("encoder_level2", cfg.num_blocks[1], d * 2, 1, cfg.ffn_hidden[1]);
        blocks["down2_3.body.0"] = std::make_shared<Conv2d>(d * 2, d, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1}, std::pair{1, 1}, false);
        add_stage("encoder_level3", cfg.num_blocks[2], d * 4, 2, cfg.ffn_hidden[2]);
        blocks["down3_4.body.0"] = std::make_shared<Conv2d>(d * 4, d * 2, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1}, std::pair{1, 1}, false);
        add_stage("latent", cfg.num_blocks[3], d * 8, 3, cfg.ffn_hidden[3]);

        blocks["up4_3.body.0"]       = std::make_shared<Conv2d>(d * 8, d * 16, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1}, std::pair{1, 1}, false);
        blocks["reduce_chan_level3"] = std::make_shared<Conv2d>(d * 8, d * 4, std::pair{1, 1}, std::pair{1, 1}, std::pair{0, 0}, std::pair{1, 1}, false);
        add_stage("decoder_level3", cfg.num_blocks[2], d * 4, 2, cfg.ffn_hidden[2]);
        blocks["up3_2.body.0"]       = std::make_shared<Conv2d>(d * 4, d * 8, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1}, std::pair{1, 1}, false);
        blocks["reduce_chan_level2"] = std::make_shared<Conv2d>(d * 4, d * 2, std::pair{1, 1}, std::pair{1, 1}, std::pair{0, 0}, std::pair{1, 1}, false);
        add_stage("decoder_level2", cfg.num_blocks[1], d * 2, 1, cfg.ffn_hidden[1]);
        blocks["up2_1.body.0"] = std::make_shared<Conv2d>(d * 2, d * 4, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1}, std::pair{1, 1}, false);
        add_stage("decoder_level1", cfg.num_blocks[0], d * 2, 0, cfg.ffn_hidden_dec1);
        add_stage("refinement", cfg.num_refinement, d * 2, 0, cfg.ffn_hidden_dec1);
        blocks["output"] = std::make_shared<Conv2d>(d * 2, 3, std::pair{3, 3}, std::pair{1, 1}, std::pair{1, 1}, std::pair{1, 1}, false);
    }

    // x: [W, H, 3, 1], already scaled and padded
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, const XRIndices& idx) {
        auto c   = ctx->ggml_ctx;
        auto e1  = run_stage(ctx, "encoder_level1", cfg.num_blocks[0], conv(ctx, "patch_embed.proj", x), idx);
        auto e2  = run_stage(ctx, "encoder_level2", cfg.num_blocks[1], xrestormer::pixel_unshuffle2(c, conv(ctx, "down1_2.body.0", e1)), idx);
        auto e3  = run_stage(ctx, "encoder_level3", cfg.num_blocks[2], xrestormer::pixel_unshuffle2(c, conv(ctx, "down2_3.body.0", e2)), idx);
        auto lat = run_stage(ctx, "latent", cfg.num_blocks[3], xrestormer::pixel_unshuffle2(c, conv(ctx, "down3_4.body.0", e3)), idx);

        auto d3 = xrestormer::pixel_shuffle(c, conv(ctx, "up4_3.body.0", lat), 2);
        d3      = conv(ctx, "reduce_chan_level3", ggml_concat(c, d3, e3, 2));
        d3      = run_stage(ctx, "decoder_level3", cfg.num_blocks[2], d3, idx);
        auto d2 = xrestormer::pixel_shuffle(c, conv(ctx, "up3_2.body.0", d3), 2);
        d2      = conv(ctx, "reduce_chan_level2", ggml_concat(c, d2, e2, 2));
        d2      = run_stage(ctx, "decoder_level2", cfg.num_blocks[1], d2, idx);
        auto d1 = ggml_concat(c, xrestormer::pixel_shuffle(c, conv(ctx, "up2_1.body.0", d2), 2), e1, 2);
        d1      = run_stage(ctx, "decoder_level1", cfg.num_blocks[0], d1, idx);
        d1      = run_stage(ctx, "refinement", cfg.num_refinement, d1, idx);
        return ggml_add(c, conv(ctx, "output", d1), x);
    }
};

struct XRestormer : public GGMLRunner {
    XRestormerConfig config;
    std::unique_ptr<XRestormerNet> net;
    std::vector<int32_t> rel_w_index;
    std::vector<int32_t> rel_h_index;

    XRestormer(ggml_backend_t backend,
               const String2TensorStorage& tensor_storage_map      = {},
               std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
        : GGMLRunner(backend, weight_manager),
          config(XRestormerConfig::detect_from_weights(tensor_storage_map)) {
        if (!config.is_valid())
            return;
        net = std::make_unique<XRestormerNet>(config);
        net->init(params_ctx, tensor_storage_map, "");
        // Index of the 1-D relative embedding for query (px, py) and key (kx, ky):
        // width uses kx - px + ov - 1, height ky - py + ov - 1.
        const int ws = config.window, ov = config.overlap_window;
        for (int p = 0; p < ws * ws; p++) {
            for (int k = 0; k < ov * ov; k++) {
                rel_w_index.push_back(k % ov - p % ws + ov - 1);
                rel_h_index.push_back(k / ov - p / ws + ov - 1);
            }
        }
    }

    std::string get_desc() override {
        return "xrestormer";
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors) {
        if (net)
            net->get_param_tensors(tensors);
    }

    ggml_cgraph* build_graph(const sd::Tensor<float>& x_tensor) {
        if (!net)
            return nullptr;
        ggml_cgraph* gf = new_graph_custom(1 << 17);
        ggml_tensor* x  = make_input(x_tensor);
        XRIndices idx;
        idx.rel_w = ggml_new_tensor_1d(compute_ctx, GGML_TYPE_I32, (int64_t)rel_w_index.size());
        idx.rel_h = ggml_new_tensor_1d(compute_ctx, GGML_TYPE_I32, (int64_t)rel_h_index.size());
        set_backend_tensor_data(idx.rel_w, rel_w_index.data());
        set_backend_tensor_data(idx.rel_h, rel_h_index.data());
        auto runner_ctx = get_context();
        if (config.scale > 1) {
            x = ggml_interpolate(compute_ctx, x, x->ne[0] * config.scale, x->ne[1] * config.scale, x->ne[2], x->ne[3],
                                 GGML_SCALE_MODE_BILINEAR);
        }
        ggml_tensor* out = net->forward(&runner_ctx, x, idx);
        ggml_build_forward_expand(gf, out);
        return gf;
    }

    // x: [W, H, 3, 1] in [0, 1]; returns [W*scale, H*scale, 3, 1]
    sd::Tensor<float> compute(const int n_threads, const sd::Tensor<float>& x) {
        const int64_t w = x.shape()[0], h = x.shape()[1], ch = x.shape()[2];
        const int m      = config.pad_multiple();
        const int64_t pw = (w + m - 1) / m * m, ph = (h + m - 1) / m * m;
        sd::Tensor<float> padded = x;
        if (pw != w || ph != h) {
            // reflect padding on the right/bottom (torch 'reflect': the edge is not repeated)
            padded = sd::Tensor<float>({pw, ph, ch, 1});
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
        }
        auto get_graph = [&]() -> ggml_cgraph* { return build_graph(padded); };
        auto result    = restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), padded.dim());
        if (result.empty() || (pw == w && ph == h))
            return result;
        const int s       = config.scale;
        const int64_t ow = w * s, oh = h * s, rw = pw * s, rh = ph * s;
        sd::Tensor<float> cropped({ow, oh, ch, 1});
        for (int64_t c = 0; c < ch; c++)
            for (int64_t yy = 0; yy < oh; yy++)
                std::copy_n(result.data() + (c * rh + yy) * rw, ow, cropped.data() + (c * oh + yy) * ow);
        return cropped;
    }
};

#endif  // __SD_MODEL_UPSCALER_XRESTORMER_HPP__
