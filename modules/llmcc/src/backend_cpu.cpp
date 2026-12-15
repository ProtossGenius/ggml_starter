// FILE_PATH: /home/fakename/workspace/ggml_starter/modules/llmcc/src/backend_cpu.cpp
#include "llmcc/backend.hpp"
#include <cstdio>

namespace llmcc {

class CpuBackend final : public Backend {
public:
    const char* name() const override { return "CPU"; }

    bool load_gguf(const char* /*gguf_path*/, int /*max_ctx*/,
                   ModelConfig& /*out_cfg*/, VocabData& /*out_vocab*/) override {
        std::fprintf(stderr, "[llmcc/cpu] Pure CPU GGUF loader not yet implemented; build with -DLLMCC_BACKEND=GGML.\n");
        return false;
    }

    void reset_kv() override {}

    bool execute(const ModelIR& /*ir*/, const std::vector<int32_t>& /*tokens*/,
                 int /*n_past*/, std::vector<float>& /*out_logits*/) override {
        return false;
    }
};

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<CpuBackend>();
}

} // namespace llmcc
