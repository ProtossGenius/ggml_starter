// FILE_PATH: /home/fakename/workspace/ggml_starter/modules/llmcc/include/llmcc/backend.hpp
#pragma once

#include "llmcc/ir.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llmcc {

struct ModelConfig {
    std::string arch;
    int   n_embd      = 0;
    int   n_ff        = 0;
    int   n_layer     = 0;
    int   n_head      = 0;
    int   n_head_kv   = 0;
    int   n_vocab     = 0;
    int   n_ctx       = 512;
    float rms_eps     = 1e-6f;
    float rope_base   = 1000000.0f;
    int   bos_id      = 151643;
    int   eos_id      = 151645;
};

struct VocabData {
    std::vector<std::string> tokens;
    std::vector<float>       scores;
    std::vector<int32_t>     token_types;
    int                      bos_id = 151643;
    int                      eos_id = 151645;
};

class Backend {
public:
    virtual ~Backend() = default;

    virtual const char* name() const = 0;

    // 加载 GGUF 权重、超参数与词表，并初始化 KV Cache
    virtual bool load_gguf(const char* gguf_path,
                           int         max_ctx,
                           ModelConfig& out_cfg,
                           VocabData&   out_vocab) = 0;

    // 清空 KV Cache（开始新会话前调用）
    virtual void reset_kv() = 0;

    // 根据 ModelIR 执行一次前向传播（支持 n_tokens > 1 的 GPU Prefill 与 n_tokens == 1 的 Decode）
    // 返回最后一个 token 的 logits，长度为 cfg.n_vocab
    virtual bool execute(const ModelIR&            ir,
                         const std::vector<int32_t>& tokens,
                         int                       n_past,
                         std::vector<float>&       out_logits) = 0;
};

// 编译期由 CMake 宏（LLMCC_BACKEND_GGML / CPU / MLX）决定链接哪个工厂实现
std::unique_ptr<Backend> create_backend();

} // namespace llmcc
