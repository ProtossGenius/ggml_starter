// FILE_PATH: /home/fakename/workspace/ggml_starter/modules/llmcc/include/llmcc/ir.hpp
/**
 * llmcc/ir.hpp - 模型结构化描述 IR 与 C++ `>>` 声明式构图 DSL
 *
 * 用法示例（在 Model 外部声明 Qwen2 计算图，支持 Prefill 批处理与 KV Cache）：
 *   GraphBuilder g("qwen2");
 *   g.tokens >> embedding("token_embd.weight") >> g.x;
 *   g.for_each_layer([&](auto& L) {
 *       g.x   >> rmsnorm(L("blk.{i}.attn_norm.weight")) >> g.xb;
 *       g.xb  >> linear(L("blk.{i}.attn_q.weight"), L("blk.{i}.attn_q.bias")) >> g.q;
 *       g.xb  >> linear(L("blk.{i}.attn_k.weight"), L("blk.{i}.attn_k.bias")) >> g.k;
 *       g.xb  >> linear(L("blk.{i}.attn_v.weight"), L("blk.{i}.attn_v.bias")) >> g.v;
 *       g.q   >> rope_neox() >> g.q;
 *       g.k   >> rope_neox() >> g.k;
 *       g.q   >> gqa_attention(g.k, g.v) >> g.xb;
 *       g.xb  >> linear(L("blk.{i}.attn_output.weight")) >> g.xb2;
 *       g.xb2 >> residual_add(g.x);
 *       ...
 *   });
 */
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace llmcc {

enum class OpType {
    EMBEDDING,     // tokens -> x
    RMS_NORM,      // in -> out (param: weight_name)
    LINEAR,        // in -> out (param: weight_name, optional bias_name)
    ROPE_NEOX,     // in -> out (Qwen2 / NeoX half-split RoPE)
    GQA_ATTENTION, // q + k + v + KV Cache -> out (支持 Prefill 因果掩码与 Decode)
    SWIGLU,        // gate(hb) * silu + up(hb2) -> out
    RESIDUAL_ADD,  // dst = dst + src
};

struct OpNode {
    OpType      op;
    int         layer_idx = -1; // -1 表示非层内全局算子
    std::string in0;
    std::string in1;
    std::string in2;
    std::string out;
    std::string weight;
    std::string bias;
};

struct ModelIR {
    std::string         arch_name;
    std::vector<OpNode> ops;

    // 预留：未来可直接从外部 .llmcc 文本文件解析生成 ModelIR
    static ModelIR from_qwen2(int n_layers);
};

// ----------------------------------------------------------------------------
// C++ `>>` 声明式构图 DSL
// ----------------------------------------------------------------------------

struct GraphBuilder;

struct Slot {
    GraphBuilder* graph;
    std::string   name;
};

struct EmbeddingDesc { std::string weight; };
struct RmsNormDesc   { std::string weight; };
struct LinearDesc    { std::string weight; std::string bias; };
struct RopeNeoxDesc  {};
struct GqaAttnDesc   { std::string k_slot; std::string v_slot; };
struct SwiGLUDesc    { std::string gate_slot; };
struct ResidualDesc  { std::string target_slot; };

inline EmbeddingDesc embedding(const std::string& w) { return {w}; }
inline RmsNormDesc   rmsnorm(const std::string& w) { return {w}; }
inline LinearDesc    linear(const std::string& w, const std::string& b = "") { return {w, b}; }
inline RopeNeoxDesc  rope_neox() { return {}; }
inline GqaAttnDesc   gqa_attention(const Slot& k, const Slot& v) { return {k.name, v.name}; }
inline SwiGLUDesc    swiglu(const Slot& gate) { return {gate.name}; }
inline ResidualDesc  residual_add(const Slot& target) { return {target.name}; }

struct GraphBuilder {
    ModelIR ir;
    int     current_layer = -1;

    Slot tokens{this, "tokens"};
    Slot x{this, "x"};
    Slot xb{this, "xb"};
    Slot xb2{this, "xb2"};
    Slot q{this, "q"};
    Slot k{this, "k"};
    Slot v{this, "v"};
    Slot hb{this, "hb"};
    Slot hb2{this, "hb2"};
    Slot logits{this, "logits"};

    explicit GraphBuilder(const std::string& arch) { ir.arch_name = arch; }

    void emit(OpNode node) {
        node.layer_idx = current_layer;
        ir.ops.push_back(std::move(node));
    }

    void for_each_layer(int n_layers, const std::function<void(int)>& fn) {
        for (int i = 0; i < n_layers; ++i) {
            current_layer = i;
            fn(i);
        }
        current_layer = -1;
    }

    static std::string layer_name(int idx, const char* suffix) {
        return "blk." + std::to_string(idx) + "." + suffix;
    }
};

template <typename Desc>
struct PendingOp {
    Slot in;
    Desc desc;
};

template <typename Desc>
inline PendingOp<Desc> operator>>(const Slot& in, const Desc& desc) {
    return PendingOp<Desc>{in, desc};
}

inline Slot operator>>(const PendingOp<EmbeddingDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::EMBEDDING, -1, p.in.name, "", "", out.name, p.desc.weight, ""});
    return out;
}

inline Slot operator>>(const PendingOp<RmsNormDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::RMS_NORM, -1, p.in.name, "", "", out.name, p.desc.weight, ""});
    return out;
}

inline Slot operator>>(const PendingOp<LinearDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::LINEAR, -1, p.in.name, "", "", out.name, p.desc.weight, p.desc.bias});
    return out;
}

inline Slot operator>>(const PendingOp<RopeNeoxDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::ROPE_NEOX, -1, p.in.name, "", "", out.name, "", ""});
    return out;
}

inline Slot operator>>(const PendingOp<GqaAttnDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::GQA_ATTENTION, -1, p.in.name, p.desc.k_slot, p.desc.v_slot, out.name, "", ""});
    return out;
}

inline Slot operator>>(const PendingOp<SwiGLUDesc>& p, const Slot& out) {
    p.in.graph->emit({OpType::SWIGLU, -1, p.desc.gate_slot, p.in.name, "", out.name, "", ""});
    return out;
}

// 原地残差连接: g.xb2 >> residual_add(g.x);
inline Slot operator>>(const Slot& src, const ResidualDesc& desc) {
    src.graph->emit({OpType::RESIDUAL_ADD, -1, desc.target_slot, src.name, "", desc.target_slot, "", ""});
    return Slot{src.graph, desc.target_slot};
}

inline ModelIR ModelIR::from_qwen2(int n_layers) {
    GraphBuilder g("qwen2");

    g.tokens >> embedding("token_embd.weight") >> g.x;

    g.for_each_layer(n_layers, [&](int l) {
        auto L = [&](const char* s) { return GraphBuilder::layer_name(l, s); };

        // Attention Block
        g.x   >> rmsnorm(L("attn_norm.weight")) >> g.xb;
        g.xb  >> linear(L("attn_q.weight"), L("attn_q.bias")) >> g.q;
        g.xb  >> linear(L("attn_k.weight"), L("attn_k.bias")) >> g.k;
        g.xb  >> linear(L("attn_v.weight"), L("attn_v.bias")) >> g.v;
        g.q   >> rope_neox() >> g.q;
        g.k   >> rope_neox() >> g.k;
        g.q   >> gqa_attention(g.k, g.v) >> g.xb;
        g.xb  >> linear(L("attn_output.weight")) >> g.xb2;
        g.xb2 >> residual_add(g.x);

        // FFN Block (SwiGLU)
        g.x   >> rmsnorm(L("ffn_norm.weight")) >> g.xb;
        g.xb  >> linear(L("ffn_gate.weight")) >> g.hb;
        g.xb  >> linear(L("ffn_up.weight"))   >> g.hb2;
        g.hb2 >> swiglu(g.hb) >> g.hb;
        g.hb  >> linear(L("ffn_down.weight")) >> g.xb;
        g.xb  >> residual_add(g.x);
    });

    // Final RMSNorm + LM Head (若 output.weight 不存在则后端自动回退到 token_embd.weight)
    g.x >> rmsnorm("output_norm.weight") >> g.x;
    g.x >> linear("output.weight") >> g.logits;

    return g.ir;
}

} // namespace llmcc
