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
        cfg_.n_ctx     = max_ctx;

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
        const size_t data_offset = gguf_get_data_offset(gctx);
        const int64_t n_tensors  = gguf_get_n_tensors(gctx);
        std::vector<uint8_t> staging;

        for (int64_t i = 0; i < n_tensors; ++i) {
            const char*   tname = gguf_get_tensor_name(gctx, i);
            ggml_tensor*  t     = ggml_get_tensor(weight_ctx_, tname);
            const size_t  nbytes = ggml_nbytes(t);
            const size_t  off    = data_offset + gguf_get_tensor_offset(gctx, i);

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

        // 4. 在同一后端分配 KV Cache（F32，形状 [head_dim * n_head_kv, n_ctx] 每层）
        const int head_dim = cfg_.n_embd / cfg_.n_head;
        const int kv_dim   = head_dim * cfg_.n_head_kv;

        ggml_init_params kv_params = {
            /* .mem_size   = */ ggml_tensor_overhead() * static_cast<size_t>(cfg_.n_layer * 2 + 4),
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        kv_ctx_ = ggml_init(kv_params);
        k_cache_.resize(cfg_.n_layer);
        v_cache_.resize(cfg_.n_layer);
        for (int l = 0; l < cfg_.n_layer; ++l) {
            k_cache_[l] = ggml_new_tensor_2d(kv_ctx_, GGML_TYPE_F32, kv_dim, cfg_.n_ctx);
            v_cache_[l] = ggml_new_tensor_2d(kv_ctx_, GGML_TYPE_F32, kv_dim, cfg_.n_ctx);
        }
        kv_buf_ = ggml_backend_alloc_ctx_tensors(kv_ctx_, backend_);
        reset_kv();

        allocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        return true;
    }

    void reset_kv() override {
        if (kv_buf_) ggml_backend_buffer_clear(kv_buf_, 0);
    }

    bool execute(const ModelIR&              ir,
                 const std::vector<int32_t>& tokens,
                 int                         n_past,
                 std::vector<float>&         out_logits) override {
        const int n_tokens = static_cast<int>(tokens.size());
        const int head_dim = cfg_.n_embd / cfg_.n_head;
        const int kv_dim   = head_dim * cfg_.n_head_kv;

        // 1. 创建本轮计算图元数据上下文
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
        ggml_tensor* kq_mask    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_past + n_tokens, n_tokens);
        ggml_set_input(inp_tokens);
        ggml_set_input(inp_pos);
        ggml_set_input(kq_mask);

        std::unordered_map<std::string, ggml_tensor*> slots;
        slots["tokens"] = inp_tokens;

        auto get_w = [&](const std::string& wname) -> ggml_tensor* {
            auto it = weights_.find(wname);
            if (it != weights_.end()) return it->second;
            // Qwen2.5-0.5B 词表共享：若无 output.weight 则回退 token_embd.weight
            if (wname == "output.weight") {
                auto emb = weights_.find("token_embd.weight");
                if (emb != weights_.end()) return emb->second;
            }
            return nullptr;
        };

        // 2. 将 ModelIR 逐节点编译为 ggml 计算图
        for (const auto& node : ir.ops) {
            switch (node.op) {
                case OpType::EMBEDDING: {
                    ggml_tensor* w = get_w(node.weight);
                    slots[node.out] = ggml_get_rows(ctx, w, slots[node.in0]);
                    break;
                }
                case OpType::RMS_NORM: {
                    ggml_tensor* w = get_w(node.weight);
                    ggml_tensor* t = ggml_rms_norm(ctx, slots[node.in0], cfg_.rms_eps);
                    slots[node.out] = ggml_mul(ctx, t, w);
                    break;
                }
                case OpType::LINEAR: {
                    ggml_tensor* w = get_w(node.weight);
                    ggml_tensor* t = ggml_mul_mat(ctx, w, slots[node.in0]);
                    if (!node.bias.empty()) {
                        ggml_tensor* b = get_w(node.bias);
                        if (b) t = ggml_add(ctx, t, b);
                    }
                    slots[node.out] = t;
                    break;
                }
                case OpType::ROPE_NEOX: {
                    ggml_tensor* in = slots[node.in0];
                    int n_h = static_cast<int>(in->ne[0]) / head_dim;
                    ggml_tensor* v3 = ggml_reshape_3d(ctx, in, head_dim, n_h, n_tokens);
                    slots[node.out] = ggml_rope_ext(
                        ctx, v3, inp_pos, nullptr,
                        head_dim, GGML_ROPE_TYPE_NEOX, 0,
                        cfg_.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                    break;
                }
                case OpType::GQA_ATTENTION: {
                    const int l = node.layer_idx;
                    ggml_tensor* q_cur = slots[node.in0]; // [head_dim, n_head, n_tokens]
                    ggml_tensor* k_cur = slots[node.in1]; // [head_dim, n_head_kv, n_tokens]
                    ggml_tensor* v_cur = slots[node.in2]; // [kv_dim, n_tokens]

                    // 写入 KV Cache
                    ggml_tensor* k_flat = ggml_reshape_2d(ctx, k_cur, kv_dim, n_tokens);
                    ggml_tensor* k_dst  = ggml_view_2d(ctx, k_cache_[l], kv_dim, n_tokens,
                                                       k_cache_[l]->nb[1],
                                                       static_cast<size_t>(n_past) * k_cache_[l]->nb[1]);
                    ggml_tensor* v_dst  = ggml_view_2d(ctx, v_cache_[l], kv_dim, n_tokens,
                                                       v_cache_[l]->nb[1],
                                                       static_cast<size_t>(n_past) * v_cache_[l]->nb[1]);
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, k_flat, k_dst));
                    ggml_build_forward_expand(gf, ggml_cpy(ctx, v_cur, v_dst));

                    // 读取 [0 .. n_past + n_tokens) 的完整 K, V
                    const int n_kv = n_past + n_tokens;
                    ggml_tensor* k_all = ggml_view_3d(ctx, k_cache_[l], head_dim, cfg_.n_head_kv, n_kv,
                                                      head_dim * sizeof(float), k_cache_[l]->nb[1], 0);
                    k_all = ggml_permute(ctx, k_all, 0, 2, 1, 3); // [head_dim, n_kv, n_head_kv]

                    ggml_tensor* q_perm = ggml_permute(ctx, q_cur, 0, 2, 1, 3); // [head_dim, n_tokens, n_head]
                    ggml_tensor* kq     = ggml_mul_mat(ctx, k_all, q_perm);     // [n_kv, n_tokens, n_head]
                    kq = ggml_soft_max_ext(ctx, kq, kq_mask, 1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f);

                    ggml_tensor* v_all = ggml_view_3d(ctx, v_cache_[l], head_dim, cfg_.n_head_kv, n_kv,
                                                      head_dim * sizeof(float), v_cache_[l]->nb[1], 0);
                    v_all = ggml_cont(ctx, ggml_permute(ctx, v_all, 1, 2, 0, 3)); // [n_kv, head_dim, n_head_kv]

                    ggml_tensor* kqv = ggml_mul_mat(ctx, v_all, kq); // [head_dim, n_tokens, n_head]
                    kqv = ggml_permute(ctx, kqv, 0, 2, 1, 3);        // [head_dim, n_head, n_tokens]
                    slots[node.out] = ggml_reshape_2d(ctx, ggml_cont(ctx, kqv), cfg_.n_embd, n_tokens);
                    break;
                }
                case OpType::SWIGLU: {
                    ggml_tensor* gate = ggml_silu(ctx, slots[node.in0]);
                    slots[node.out]   = ggml_mul(ctx, gate, slots[node.in1]);
                    break;
                }
                case OpType::RESIDUAL_ADD: {
                    slots[node.out] = ggml_add(ctx, slots[node.in0], slots[node.in1]);
                    break;
                }
            }
        }

        ggml_tensor* logits_all = slots["logits"]; // [n_vocab, n_tokens]
        // 仅取最后一个 token 的 logits
        ggml_tensor* logits_last = ggml_view_1d(ctx, logits_all, cfg_.n_vocab,
                                                static_cast<size_t>(n_tokens - 1) * logits_all->nb[1]);
        ggml_set_output(logits_last);
        ggml_build_forward_expand(gf, logits_last);

        // 3. 分配图显存并填充输入（含因果掩码）
        ggml_gallocr_alloc_graph(allocr_, gf);

        std::vector<int32_t> pos_data(n_tokens);
        for (int i = 0; i < n_tokens; ++i) pos_data[i] = n_past + i;

        const int n_kv = n_past + n_tokens;
        std::vector<float> mask_data(static_cast<size_t>(n_kv) * n_tokens, 0.0f);
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = n_past + i + 1; j < n_kv; ++j) {
                mask_data[static_cast<size_t>(i) * n_kv + j] = -INFINITY;
            }
        }

        ggml_backend_tensor_set(inp_tokens, tokens.data(), 0, ggml_nbytes(inp_tokens));
        ggml_backend_tensor_set(inp_pos, pos_data.data(), 0, ggml_nbytes(inp_pos));
        ggml_backend_tensor_set(kq_mask, mask_data.data(), 0, ggml_nbytes(kq_mask));

        // 4. 在 GPU 上一次性执行整张计算图
        ggml_backend_graph_compute(backend_, gf);

        out_logits.resize(cfg_.n_vocab);
        ggml_backend_tensor_get(logits_last, out_logits.data(), 0,
                                static_cast<size_t>(cfg_.n_vocab) * sizeof(float));

        ggml_free(ctx);
        return true;
    }

private:
    void release() {
        if (allocr_)     { ggml_gallocr_free(allocr_);         allocr_     = nullptr; }
        if (kv_buf_)     { ggml_backend_buffer_free(kv_buf_);  kv_buf_     = nullptr; }
        if (kv_ctx_)     { ggml_free(kv_ctx_);                 kv_ctx_     = nullptr; }
        if (weight_buf_) { ggml_backend_buffer_free(weight_buf_); weight_buf_ = nullptr; }
        if (weight_ctx_) { ggml_free(weight_ctx_);             weight_ctx_ = nullptr; }
        weights_.clear();
        k_cache_.clear();
        v_cache_.clear();
    }

    ggml_backend_t        backend_    = nullptr;
    ggml_context*         weight_ctx_ = nullptr;
    ggml_backend_buffer_t weight_buf_ = nullptr;
    ggml_context*         kv_ctx_     = nullptr;
    ggml_backend_buffer_t kv_buf_     = nullptr;
    ggml_gallocr_t        allocr_     = nullptr;

    ModelConfig                                   cfg_;
    std::unordered_map<std::string, ggml_tensor*> weights_;
    std::vector<ggml_tensor*>                     k_cache_;
    std::vector<ggml_tensor*>                     v_cache_;
};

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<GgmlBackend>();
}

} // namespace llmcc
