// FILE_PATH: /home/fakename/workspace/ggml_starter/modules/llmcc/src/backend_cpu.cpp
#include "llmcc/backend.hpp"
#include <cstdio>

namespace llmcc {

class CpuBackend final : public Backend {
public:
    struct ExecCtx {};

    const char* name() const override { return "CPU"; }

    bool load_gguf(const char* /*gguf_path*/, int /*max_ctx*/,
                   ModelConfig& /*out_cfg*/, VocabData& /*out_vocab*/) override {
        std::fprintf(stderr, "[llmcc/cpu] Pure CPU GGUF loader not yet implemented; build with -DLLMCC_BACKEND=GGML.\n");
        return false;
    }

    bool init_kv(const ModelIR& /*ir*/) override { return true; }
    void reset_kv() override {}

    bool execute(const ModelIR& ir, const std::vector<int32_t>& /*tokens*/,
                 int /*n_past*/, std::vector<float>& /*out_logits*/) override {
        ExecCtx ctx;
        for (const auto& node : ir.ops) {
            dispatch_op(*this, node, ctx);
        }
        return false;
    }

    void op_EMBEDDING(const OpNode&, ExecCtx&) {}
    void op_RMS_NORM(const OpNode&, ExecCtx&) {}
    void op_LINEAR(const OpNode&, ExecCtx&) {}
    void op_ROPE_NEOX(const OpNode&, ExecCtx&) {}
    void op_GQA_ATTENTION(const OpNode&, ExecCtx&) {}
    void op_SWIGLU(const OpNode&, ExecCtx&) {}
    void op_RESIDUAL_ADD(const OpNode&, ExecCtx&) {}
};

std::unique_ptr<Backend> create_backend() {
    return std::make_unique<CpuBackend>();
}

} // namespace llmcc
