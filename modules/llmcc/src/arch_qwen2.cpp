// FILE_PATH: /home/fakename/workspace/ggml_starter/modules/llmcc/src/arch_qwen2.cpp
#include "llmcc/ir.hpp"

namespace llmcc {
namespace {

ModelIR build_qwen2(const ModelConfig& cfg) {
    GraphBuilder g("qwen2");

    // 显式计算并声明当前架构的 KV Cache 规格（层数、kv_dim、上下文长度、F16 精度）
    const int head_dim = cfg.n_embd / cfg.n_head;
    const int kv_dim   = head_dim * cfg.n_head_kv;
    auto kv = g.kv_cache("kv", cfg.n_layer, kv_dim, cfg.n_ctx, DType::F16);

    auto x   = g.var("x");
    auto xb  = g.var("xb");
    auto xb2 = g.var("xb2");
    auto q   = g.var("q");
    auto k   = g.var("k");
    auto v   = g.var("v");
    auto hb  = g.var("hb");
    auto hb2 = g.var("hb2");

    g.tokens >> embedding("token_embd.weight") >> x;

    g.for_each_layer(cfg.n_layer, [&](int l) {
        auto L = [&](const char* s) { return GraphBuilder::layer_name(l, s); };

        x   >> rmsnorm(L("attn_norm.weight")) >> xb;
        xb  >> linear(L("attn_q.weight"), L("attn_q.bias")) >> q;
        xb  >> linear(L("attn_k.weight"), L("attn_k.bias")) >> k;
        xb  >> linear(L("attn_v.weight"), L("attn_v.bias")) >> v;
        q   >> rope_neox() >> q;
        k   >> rope_neox() >> k;
        q   >> gqa_attention(k, v, kv) >> xb;
        xb  >> linear(L("attn_output.weight")) >> xb2;
        xb2 >> residual_add(x);

        x   >> rmsnorm(L("ffn_norm.weight")) >> xb;
        xb  >> linear(L("ffn_gate.weight"))  >> hb;
        xb  >> linear(L("ffn_up.weight"))    >> hb2;
        hb2 >> swiglu(hb)                    >> hb;
        hb  >> linear(L("ffn_down.weight"))  >> xb;
        xb  >> residual_add(x);
    });

    x >> rmsnorm("output_norm.weight") >> x;
    x >> linear("output.weight")       >> g.logits;

    return g.ir;
}

LLMCC_REGISTER_ARCH("qwen2", build_qwen2);

} // namespace
} // namespace llmcc
