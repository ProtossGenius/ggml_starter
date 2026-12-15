// FILE_PATH: /home/fakename/workspace/ggml_starter/modules/llmcc/src/backend_ggml.cpp
#include "llmcc/backend.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>

namespace llmcc {

namespace {

int get_kv_int(const gguf_context* ctx, const std::string& key, int def_val) {
    int64_t idx = gguf_find_key(ctx, key.c_str());
    if (idx < 0) return def_val;
    switch (gguf_get_kv_type(ctx, idx)) {
        case GGUF_TYPE_UINT32: return static_cast<int>(gguf_get_val_u32(ctx, idx));
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(ctx, idx);
        case GGUF_TYPE_UINT64: return static_cast<int>(gguf_get_val_u64(ctx, idx));
        default:               return def_val;
    }
}

float get_kv_float(const gguf_context* ctx, const std::string& key, float def_val) {
    int64_t idx = gguf_find_key(ctx, key.c_str());
    if (idx < 0) return def_val;
    return gguf_get_val_f32(ctx, idx);
}

std::string get_kv_str(const gguf_context* ctx, const std::string& key, const std::string& def_val) {
    int64_t idx = gguf_find_key(ctx, key.c_str());
    if (idx < 0) return def_val;
    return gguf_get_val_str(ctx, idx);
}

} // namespace

class GgmlBackend final : public Backend {
public:
    GgmlBackend() {
        backend_ = ggml_backend_init_best();
    }

    ~GgmlBackend() override {
        release();
        if (backend_) ggml_backend_free(backend_);
    }

    const char* name() const override {
        return backend_ ? ggml_backend_name(backend_) : "GGML_NONE";
    }

    bool load_gguf(const char* gguf_path,
                   int         max_ctx,
                   ModelConfig& out_cfg,
                   VocabData&   out_vocab) override {
        release();

        ggml_context* meta_ctx = nullptr;
        gguf_init_params gparams = {
            /* .no_alloc = */ true,
            /* .ctx      = */ &meta_ctx,
        };
        gguf_context* gctx = gguf_init_from_file(gguf_path, gparams);
        if (!gctx || !meta_ctx) {
            std::fprintf(stderr, "[llmcc/ggml] Failed to open GGUF: %s\n", gguf_path);
            return false;
        }

        // 1. 解析超参数
        cfg_.arch      = get_kv_str(gctx, "general.architecture", "qwen2");
        cfg_.n_embd    = get_kv_int(gctx, cfg_.arch + ".embedding_length", 896);
        cfg_.n_ff      = get_kv_int(gctx, cfg_.arch + ".feed_forward_length", 4864);
        cfg_.n_layer   = get_kv_int(gctx, cfg_.arch + ".block_count", 24);
        cfg_.n_head    = get_kv_int(gctx, cfg_.arch + ".attention.head_count", 14);
        cfg_.n_head_kv = get_kv_int(gctx, cfg_.arch + ".attention.head_count_kv", 2);
        cfg_.rms_eps   = get_kv_float(gctx, cfg_.arch + ".attention.layer_norm_rms_epsilon", 1e-6f);
        cfg_.rope_base = get_kv_float(gctx, cfg_.arch + ".rope.freq_base", 1000000.0f);
        cfg_.bos_id    = get_kv_int(gctx, "tokenizer.ggml.bos_token_id", 151643);
        cfg_.eos_id    = get_kv_int(gctx, "tokenizer.ggml.eos_token_id", 151645);
        // 向上对齐到 32，便于 Flash Attention 掩码与静态图对齐
        cfg_.n_ctx     = ((max_ctx + 31) / 32) * 32;

        // 2. 解析词表
        int64_t tok_key = gguf_find_key(gctx, "tokenizer.ggml.tokens");
        if (tok_key >= 0) {
            size_t n_tok = gguf_get_arr_n(gctx, tok_key);
            cfg_.n_vocab = static_cast<int>(n_tok);
            out_vocab.tokens.resize(n_tok);
            for (size_t i = 0; i < n_tok; ++i) {
                out_vocab.tokens[i] = gguf_get_arr_str(gctx, tok_key, i);
            }
        }
        out_vocab.bos_id = cfg_.bos_id;
        out_vocab.eos_id = cfg_.eos_id;
        out_cfg          = cfg_;

        // 3. 在 GPU/最优后端上分配权重显存并从文件加载
        weight_ctx_ = meta_ctx;
        weight_buf_ = ggml_backend_alloc_ctx_tensors(weight_ctx_, backend_);
        if (!weight_buf_) {
            std::fprintf(stderr, "[llmcc/ggml] Failed to allocate weight buffer on %s\n", name());
            gguf_free(gctx);
            return false;
        }

        FILE* fp = std::fopen(gguf_path, "rb");
        if (!fp) {
            gguf_free(gctx);
            return false;
        }
        const size_t  data_offset = gguf_get_data_offset(gctx);
        const int64_t n_tensors   = gguf_get_n_tensors(gctx);
        std::vector<uint8_t> staging;

        for (int64_t i = 0; i < n_tensors; ++i) {
            const char*  tname  = gguf_get_tensor_name(gctx, i);
            ggml_tensor* t      = ggml_get_tensor(weight_ctx_, tname);
            const size_t nbytes = ggml_nbytes(t);
            const size_t off    = data_offset + gguf_get_tensor_offset(gctx, i);

            staging.resize(nbytes);
            std::fseek(fp, static_cast<long>(off), SEEK_SET);
            if (std::fread(staging.data(), 1, nbytes, fp) != nbytes) {
                std::fprintf(stderr, "[llmcc/ggml] Short read for tensor %s\n", tname);
                std::fclose(fp);
                gguf_free(gctx);
                return false;
            }
            ggml_backend_tensor_set(t, staging.data(), 0, nbytes);
            weights_[tname] = t;
        }
        std::fclose(fp);
        gguf_free(gctx);

        allocr_        = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        decode_allocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        return true;
    }

    bool init_kv(const ModelIR& ir) override {
        if (kv_buf_) { ggml_backend_buffer_free(kv_buf_); kv_buf_ = nullptr; }
        if (kv_ctx_) { ggml_free(kv_ctx_); kv_ctx_ = nullptr; }
        kv_banks_.clear();

        size_t total_tensors = 0;
        for (const auto& spec : ir.kv_caches) {
            total_tensors += static_cast<size_t>(spec.n_layers) * 2;
        }
        if (total_tensors == 0) return true;

        ggml_init_params kv_params = {
            /* .mem_size   = */ ggml_tensor_overhead() * (total_tensors + 4),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        kv_ctx_ = ggml_init(kv_params);

        for (const auto& spec : ir.kv_caches) {
            KvBank bank;
            bank.dtype = (spec.dtype == DType::F16) ? GGML_TYPE_F16 : GGML_TYPE_F32;
            bank.k.resize(spec.n_layers);
            bank.v.resize(spec.n_layers);
            for (int l = 0; l < spec.n_layers; ++l) {
                bank.k[l] = ggml_new_tensor_2d(kv_ctx_, bank.dtype, spec.kv_dim, spec.n_ctx);
                bank.v[l] = ggml_new_tensor_2d(kv_ctx_, bank.dtype, spec.kv_dim, spec.n_ctx);
            }
            kv_banks_[spec.name] = std::move(bank);
        }
        kv_buf_ = ggml_backend_alloc_ctx_tensors(kv_ctx_, backend_);
        reset_kv();
        return kv_buf_ != nullptr;
    }

    void reset_kv() override {
        if (kv_buf_) ggml_backend_buffer_clear(kv_buf_, 0);
    }

    bool execute(const ModelIR&              ir,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        const int n_tokens = static_cast<int>(tokens.size());
        if (n_tokens == 1) {
            return execute_decode_cached(ir, tokens[0], n_past, out_logits);
        }
        return execute_prefill(ir, tokens, n_past, out_logits);
    }

    struct ExecCtx {
        ggml_context*                                 ctx;
        ggml_cgraph*                                  gf;
        ggml_tensor*                                  inp_pos;
        ggml_tensor*                                  inp_pos_i64;
        ggml_tensor*                                  kq_mask;
        int                                           n_tokens;
        int                                           n_past;
        int                                           n_kv_view; // 读取 KV Cache 的长度
        int                                           head_dim;
        int                                           kv_dim;
        bool                                          is_static_decode;
        std::unordered_map<std::string, ggml_tensor*> slots;
    };

    ggml_tensor* get_weight(const std::string& wname) const {
        auto it = weights_.find(wname);
        if (it != weights_.end()) return it->second;
        if (wname == "output.weight") {
            auto emb = weights_.find("token_embd.weight");
            if (emb != weights_.end()) return emb->second;
        }
        return nullptr;
    }

    // 以下 op_* 方法由 LLMCC_OP_LIST 强制检查，缺一不可
    void op_EMBEDDING(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = ggml_get_rows(c.ctx, get_weight(node.weight), c.slots[node.in0]);
    }

    void op_RMS_NORM(const OpNode& node, ExecCtx& c) {
        ggml_tensor* t = ggml_rms_norm(c.ctx, c.slots[node.in0], cfg_.rms_eps);
        c.slots[node.out] = ggml_mul(c.ctx, t, get_weight(node.weight));
    }

    void op_LINEAR(const OpNode& node, ExecCtx& c) {
        ggml_tensor* in = c.slots[node.in0];
        // 优化 1：Prefill 阶段 LM Head 只对最后一个 token 做矩阵乘法，避免浪费 (n_tokens - 1) 倍计算
        if (node.out == "logits" && c.n_tokens > 1) {
            in = ggml_view_2d(c.ctx, in, in->ne[0], 1, in->nb[1],
                              static_cast<size_t>(c.n_tokens - 1) * in->nb[1]);
        }
        ggml_tensor* t = ggml_mul_mat(c.ctx, get_weight(node.weight), in);
        if (!node.bias.empty()) {
            if (ggml_tensor* b = get_weight(node.bias)) t = ggml_add(c.ctx, t, b);
        }
        c.slots[node.out] = t;
    }

    void op_ROPE_NEOX(const OpNode& node, ExecCtx& c) {
        ggml_tensor* in = c.slots[node.in0];
        int n_h = static_cast<int>(in->ne[0]) / c.head_dim;
        ggml_tensor* v3 = ggml_reshape_3d(c.ctx, in, c.head_dim, n_h, c.n_tokens);
        c.slots[node.out] = ggml_rope_ext(
            c.ctx, v3, c.inp_pos, nullptr,
            c.head_dim, GGML_ROPE_TYPE_NEOX, 0,
            cfg_.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    }

    void op_GQA_ATTENTION(const OpNode& node, ExecCtx& c) {
        const int l = node.layer_idx;
        auto& bank  = kv_banks_.at(node.weight);
        ggml_tensor* k_layer = bank.k[l];
        ggml_tensor* v_layer = bank.v[l];

        ggml_tensor* q_cur  = c.slots[node.in0]; // [head_dim, n_head, n_tokens]
        ggml_tensor* k_cur  = c.slots[node.in1]; // [head_dim, n_head_kv, n_tokens]
        ggml_tensor* v_cur  = c.slots[node.in2]; // [kv_dim, n_tokens]
        ggml_tensor* k_flat = ggml_reshape_2d(c.ctx, k_cur, c.kv_dim, c.n_tokens);

        // 写入 KV Cache（按 IR 声明的 bank 与 dtype）
        if (c.is_static_decode) {
            ggml_build_forward_expand(c.gf, ggml_set_rows(c.ctx, k_layer, k_flat, c.inp_pos_i64));
            ggml_build_forward_expand(c.gf, ggml_set_rows(c.ctx, v_layer, v_cur,  c.inp_pos_i64));
        } else {
            ggml_tensor* k_dst = ggml_view_2d(c.ctx, k_layer, c.kv_dim, c.n_tokens,
                                              k_layer->nb[1],
                                              static_cast<size_t>(c.n_past) * k_layer->nb[1]);
            ggml_tensor* v_dst = ggml_view_2d(c.ctx, v_layer, c.kv_dim, c.n_tokens,
                                              v_layer->nb[1],
                                              static_cast<size_t>(c.n_past) * v_layer->nb[1]);
            ggml_build_forward_expand(c.gf, ggml_cpy(c.ctx, k_flat, k_dst));
            ggml_build_forward_expand(c.gf, ggml_cpy(c.ctx, v_cur,  v_dst));
        }

        const size_t head_stride = static_cast<size_t>(c.head_dim) * ggml_type_size(bank.dtype);
        ggml_tensor* k_all = ggml_view_3d(c.ctx, k_layer, c.head_dim, cfg_.n_head_kv, c.n_kv_view,
                                          head_stride, k_layer->nb[1], 0);
        k_all = ggml_permute(c.ctx, k_all, 0, 2, 1, 3); // [head_dim, n_kv_view, n_head_kv]

        ggml_tensor* v_all = ggml_view_3d(c.ctx, v_layer, c.head_dim, cfg_.n_head_kv, c.n_kv_view,
                                          head_stride, v_layer->nb[1], 0);
        v_all = ggml_permute(c.ctx, v_all, 0, 2, 1, 3); // [head_dim, n_kv_view, n_head_kv]

        ggml_tensor* q_perm = ggml_permute(c.ctx, q_cur, 0, 2, 1, 3); // [head_dim, n_tokens, n_head]
        ggml_tensor* kqv = ggml_flash_attn_ext(
            c.ctx, q_perm, k_all, v_all, c.kq_mask,
            1.0f / std::sqrt(static_cast<float>(c.head_dim)), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(kqv, GGML_PREC_F32);

        // ggml_flash_attn_ext 输出形状已为 [head_dim, n_head, n_tokens]
        c.slots[node.out] = ggml_reshape_2d(c.ctx, kqv, cfg_.n_embd, c.n_tokens);
    }

    void op_SWIGLU(const OpNode& node, ExecCtx& c) {
        ggml_tensor* gate = ggml_silu(c.ctx, c.slots[node.in0]);
        c.slots[node.out] = ggml_mul(c.ctx, gate, c.slots[node.in1]);
    }

    void op_RESIDUAL_ADD(const OpNode& node, ExecCtx& c) {
        c.slots[node.out] = ggml_add(c.ctx, c.slots[node.in0], c.slots[node.in1]);
    }

private:
    // Prefill 路径（动态长度 n_tokens > 1）
    bool execute_prefill(const ModelIR&              ir,
                         const std::vector<int32_t>& tokens,
                         int                         n_past,
                         std::vector<float>&         out_logits) {
        const int n_tokens = static_cast<int>(tokens.size());
        const int head_dim = cfg_.n_embd / cfg_.n_head;
        const int kv_dim   = head_dim * cfg_.n_head_kv;
        const int n_kv     = n_past + n_tokens;

        const size_t max_nodes = ir.ops.size() * 16 + 256;
        ggml_init_params gparams = {
            /* .mem_size   = */ ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        ggml_context* ctx = ggml_init(gparams);
        ggml_cgraph*  gf  = ggml_new_graph_custom(ctx, max_nodes, false);

        ggml_tensor* inp_tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_tensor* inp_pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_tensor* kq_mask    = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tokens);
        ggml_set_input(inp_tokens);
        ggml_set_input(inp_pos);
        ggml_set_input(kq_mask);

        ExecCtx ectx{ctx, gf, inp_pos, nullptr, kq_mask, n_tokens, n_past, n_kv, head_dim, kv_dim, false, {}};
        ectx.slots["tokens"] = inp_tokens;

        for (const auto& node : ir.ops) {
            dispatch_op(*this, node, ectx);
        }

        // op_LINEAR 已经对 logits 做了最后 token 切片，这里直接作为输出
        ggml_tensor* logits_last = ectx.slots["logits"];
        ggml_set_output(logits_last);
        ggml_build_forward_expand(gf, logits_last);

        ggml_gallocr_alloc_graph(allocr_, gf);

        std::vector<int32_t> pos_data(n_tokens);
        for (int i = 0; i < n_tokens; ++i) pos_data[i] = n_past + i;

        const ggml_fp16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf_f16 = ggml_fp32_to_fp16(-INFINITY);
        std::vector<ggml_fp16_t> mask_data(static_cast<size_t>(n_kv) * n_tokens, zero_f16);
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = n_past + i + 1; j < n_kv; ++j) {
                mask_data[static_cast<size_t>(i) * n_kv + j] = ninf_f16;
            }
        }

        ggml_backend_tensor_set(inp_tokens, tokens.data(), 0, ggml_nbytes(inp_tokens));
        ggml_backend_tensor_set(inp_pos, pos_data.data(), 0, ggml_nbytes(inp_pos));
        ggml_backend_tensor_set(kq_mask, mask_data.data(), 0, ggml_nbytes(kq_mask));

        ggml_backend_graph_compute(backend_, gf);

        out_logits.resize(cfg_.n_vocab);
        ggml_backend_tensor_get(logits_last, out_logits.data(), 0,
                                static_cast<size_t>(cfg_.n_vocab) * sizeof(float));

        ggml_free(ctx);
        return true;
    }

    // 优化 3：Decode 静态图缓存路径（n_tokens == 1，支持 CUDA Graph 复用）
    bool execute_decode_cached(const ModelIR&      ir,
                               int32_t             token,
                               int                 n_past,
                               std::vector<float>& out_logits) {
        if (!decode_gf_) {
            const int head_dim = cfg_.n_embd / cfg_.n_head;
            const int kv_dim   = head_dim * cfg_.n_head_kv;
            const size_t max_nodes = ir.ops.size() * 16 + 256;

            ggml_init_params gparams = {
                /* .mem_size   = */ ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };
            decode_ctx_ = ggml_init(gparams);
            decode_gf_  = ggml_new_graph_custom(decode_ctx_, max_nodes, false);

            decode_inp_tokens_  = ggml_new_tensor_1d(decode_ctx_, GGML_TYPE_I32, 1);
            decode_inp_pos_     = ggml_new_tensor_1d(decode_ctx_, GGML_TYPE_I32, 1);
            decode_inp_pos_i64_ = ggml_new_tensor_1d(decode_ctx_, GGML_TYPE_I64, 1);
            decode_kq_mask_     = ggml_new_tensor_2d(decode_ctx_, GGML_TYPE_F16, cfg_.n_ctx, 1);
            ggml_set_input(decode_inp_tokens_);
            ggml_set_input(decode_inp_pos_);
            ggml_set_input(decode_inp_pos_i64_);
            ggml_set_input(decode_kq_mask_);

            ExecCtx ectx{decode_ctx_, decode_gf_, decode_inp_pos_, decode_inp_pos_i64_,
                         decode_kq_mask_, 1, 0, cfg_.n_ctx, head_dim, kv_dim, true, {}};
            ectx.slots["tokens"] = decode_inp_tokens_;

            for (const auto& node : ir.ops) {
                dispatch_op(*this, node, ectx);
            }

            decode_logits_ = ectx.slots["logits"];
            ggml_set_output(decode_logits_);
            ggml_build_forward_expand(decode_gf_, decode_logits_);

            ggml_gallocr_alloc_graph(decode_allocr_, decode_gf_);
            decode_mask_host_.resize(cfg_.n_ctx);
        }

        const int32_t pos32 = n_past;
        const int64_t pos64 = n_past;
        const ggml_fp16_t zero_f16 = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf_f16 = ggml_fp32_to_fp16(-INFINITY);
        for (int j = 0; j < cfg_.n_ctx; ++j) {
            decode_mask_host_[j] = (j <= n_past) ? zero_f16 : ninf_f16;
        }

        ggml_backend_tensor_set(decode_inp_tokens_, &token, 0, sizeof(int32_t));
        ggml_backend_tensor_set(decode_inp_pos_, &pos32, 0, sizeof(int32_t));
        ggml_backend_tensor_set(decode_inp_pos_i64_, &pos64, 0, sizeof(int64_t));
        ggml_backend_tensor_set(decode_kq_mask_, decode_mask_host_.data(), 0,
                                static_cast<size_t>(cfg_.n_ctx) * sizeof(ggml_fp16_t));

        ggml_backend_graph_compute(backend_, decode_gf_);

        out_logits.resize(cfg_.n_vocab);
        ggml_backend_tensor_get(decode_logits_, out_logits.data(), 0,
                                static_cast<size_t>(cfg_.n_vocab) * sizeof(float));
        return true;
    }

    void release() {
        if (decode_ctx_)    { ggml_free(decode_ctx_);                decode_ctx_    = nullptr; }
        decode_gf_ = nullptr;
        if (decode_allocr_) { ggml_gallocr_free(decode_allocr_);     decode_allocr_ = nullptr; }
        if (allocr_)        { ggml_gallocr_free(allocr_);            allocr_        = nullptr; }
        if (kv_buf_)        { ggml_backend_buffer_free(kv_buf_);     kv_buf_        = nullptr; }
        if (kv_ctx_)        { ggml_free(kv_ctx_);                    kv_ctx_        = nullptr; }
        if (weight_buf_)    { ggml_backend_buffer_free(weight_buf_); weight_buf_    = nullptr; }
        if (weight_ctx_)    { ggml_free(weight_ctx_);                weight_ctx_    = nullptr; }
        weights_.clear();
        kv_banks_.clear();
        decode_mask_host_.clear();
    }

    ggml_backend_t        backend_    = nullptr;
    ggml_context*         weight_ctx_ = nullptr;
    ggml_backend_buffer_t weight_buf_ = nullptr;
    ggml_context*         kv_ctx_     = nullptr;
    ggml_backend_buffer_t kv_buf_     = nullptr;
    ggml_gallocr_t        allocr_     = nullptr;

    // Decode 静态图缓存
    ggml_context*            decode_ctx_         = nullptr;
    ggml_cgraph*             decode_gf_          = nullptr;
    ggml_gallocr_t           decode_allocr_      = nullptr;
    ggml_tensor*             decode_inp_tokens_  = nullptr;
    ggml_tensor*             decode_inp_pos_     = nullptr;
    ggml_tensor*             decode_inp_pos_i64_ = nullptr;
    ggml_tensor*             decode_kq_mask_     = nullptr;
    ggml_tensor*             decode_logits_      = nullptr;
    std::vector<ggml_fp16_t> decode_mask_host_;

    struct KvBank {
        ggml_type                 dtype = GGML_TYPE_F16;
        std::vector<ggml_tensor*> k;
        std::vector<ggml_tensor*> v;
    };

    ModelConfig                                   cfg_;
    std::unordered_map<std::string, ggml_tensor*> weights_;
    std::unordered_map<std::string, KvBank>       kv_banks_;
};

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<GgmlBackend>();
}

} // namespace llmcc
