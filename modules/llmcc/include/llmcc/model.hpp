// FILE_PATH: /home/fakename/workspace/ggml_starter/modules/llmcc/include/llmcc/model.hpp
#pragma once

#include "llmcc/backend.hpp"
#include "llmcc/ir.hpp"
#include "llmcc/string.hpp"
#include <cstdint>
#include <memory>
#include <vector>

namespace llmcc {

class Model {
public:
    Model();
    ~Model();

    // 加载 GGUF 模型；若 ir.ops 为空则根据 GGUF 架构名自动生成默认 IR（如 qwen2）
    bool init(const char* gguf_path, int max_ctx = 512, const ModelIR& custom_ir = {});

    void set_generation_params(float temperature, int max_new_tokens);

    const ModelConfig& config() const { return cfg_; }
    const char*        backend_name() const { return backend_ ? backend_->name() : "NONE"; }

    // 简单词表编码/解码（基于 GGUF 内置词表）
    std::vector<int32_t> encode(const String& text) const;
    String               decode_token(int32_t token_id) const;

    // 清空 KV Cache
    void reset_kv();

    // 执行单次 Prefill/Decode 并返回最后 token 的 logits（用于数值精度对齐测试）
    bool forward_tokens(const std::vector<int32_t>& tokens, int n_past, std::vector<float>& out_logits);

    // 完整生成：Prefill + 自回归 Decode
    void generate(const String& prompt, String& output, std::vector<int32_t>* out_tokens = nullptr);

private:
    std::unique_ptr<Backend> backend_;
    ModelConfig              cfg_;
    VocabData                vocab_;
    ModelIR                  ir_;
    float                    temperature_    = 0.0f;
    int                      max_new_tokens_ = 64;

    int32_t sample_greedy(const std::vector<float>& logits) const;
};

// 顶层流式接口: String("prompts ...") >> model >> output;
struct GeneratePipe {
    const String& prompt;
    Model&        model;
};

inline GeneratePipe operator>>(const String& prompt, Model& model) {
    return GeneratePipe{prompt, model};
}

inline String& operator>>(const GeneratePipe& pipe, String& output) {
    pipe.model.generate(pipe.prompt, output);
    return output;
}

} // namespace llmcc
