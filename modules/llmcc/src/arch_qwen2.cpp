// FILE_PATH: /home/fakename/workspace/ggml_starter/modules/llmcc/src/arch_qwen2.cpp
#include "llmcc/ir.hpp"

namespace llmcc {
namespace {

ModelIR build_qwen2(int n_layers) {
    GraphBuilder g("qwen2");

    auto x   = g.var("x");
    auto xb  = g.var("xb");
    auto xb2 = g.var("xb2");
    auto q   = g.var("q");
    auto k   = g.var("k");
    auto v   = g.var("v");
    auto hb  = g.var("hb");
    auto hb2 = g.var("hb2");

    g.tokens >> embedding("token_embd.weight") >> x;

    g.for_each_layer(n_layers, [&](int l) {
        auto L = [&](const char* s) { return GraphBuilder::layer_name(l, s); };

        x   >> rmsnorm(L("attn_norm.weight")) >> xb;
        xb  >> linear(L("attn_q.weight"), L("attn_q.bias")) >> q;
        xb  >> linear(L("attn_k.weight"), L("attn_k.bias")) >> k;
        xb  >> linear(L("attn_v.weight"), L("attn_v.bias")) >> v;
        q   >> rope_neox() >> q;
        k   >> rope_neox() >> k;
        q   >> gqa_attention(k, v) >> xb;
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
