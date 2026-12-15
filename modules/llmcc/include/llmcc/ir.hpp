// FILE_PATH: /home/fakename/workspace/ggml_starter/modules/llmcc/include/llmcc/ir.hpp
/**
 * llmcc/ir.hpp - 模型结构化描述 IR、动态槽位 >> DSL、架构注册表与算子编译期分发
 */
#pragma once

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace llmcc {

// ============================================================================
// 1. 算子统一清单（X-Macro）
//    新增算子只需在此处加一行 X(NEW_OP)，所有后端在编译期会被强制要求实现
//    op_NEW_OP(const OpNode&, ExecCtx&)，否则编译直接失败。
// ============================================================================
#define LLMCC_OP_LIST(X) \
    X(EMBEDDING)         \
    X(RMS_NORM)          \
    X(LINEAR)            \
    X(ROPE_NEOX)         \
    X(GQA_ATTENTION)     \
    X(SWIGLU)            \
    X(RESIDUAL_ADD)

enum class OpType {
#define LLMCC_ENUM_ITEM(NAME) NAME,
    LLMCC_OP_LIST(LLMCC_ENUM_ITEM)
#undef LLMCC_ENUM_ITEM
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
};

// 编译期算子分发器：若 Handler 缺少任意 op_<NAME> 成员函数，编译立即失败
template <typename Handler, typename ExecCtx>
inline void dispatch_op(Handler& handler, const OpNode& node, ExecCtx& ctx) {
    switch (node.op) {
#define LLMCC_DISPATCH_CASE(NAME) \
    case OpType::NAME:            \
        handler.op_##NAME(node, ctx); \
        break;
        LLMCC_OP_LIST(LLMCC_DISPATCH_CASE)
#undef LLMCC_DISPATCH_CASE
    }
}

// ============================================================================
// 2. 架构注册表（新增模型架构无需修改 Model::init）
// ============================================================================
class ArchRegistry {
public:
    using BuilderFn = std::function<ModelIR(int n_layers)>;

    static ArchRegistry& instance() {
        static ArchRegistry reg;
        return reg;
    }

    void register_arch(const std::string& arch_name, BuilderFn fn) {
        builders_[arch_name] = std::move(fn);
    }

    bool build(const std::string& arch_name, int n_layers, ModelIR& out_ir) const {
        auto it = builders_.find(arch_name);
        if (it == builders_.end()) return false;
        out_ir = it->second(n_layers);
        return true;
    }

private:
    std::unordered_map<std::string, BuilderFn> builders_;
};

struct ArchRegistrar {
    ArchRegistrar(const char* arch_name, ArchRegistry::BuilderFn fn) {
        ArchRegistry::instance().register_arch(arch_name, std::move(fn));
    }
};

#define LLMCC_CONCAT_IMPL(a, b) a##b
#define LLMCC_CONCAT(a, b) LLMCC_CONCAT_IMPL(a, b)
#define LLMCC_REGISTER_ARCH(ARCH_NAME, BUILDER_FN) \
    static ::llmcc::ArchRegistrar LLMCC_CONCAT(_llmcc_arch_reg_, __LINE__)(ARCH_NAME, BUILDER_FN)

// ============================================================================
// 3. C++ `>>` 声明式构图 DSL（支持任意动态槽位）
// ============================================================================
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

    // 仅保留标准输入/输出入口槽位，其余中间槽位全部通过 var("...") 按需创建
    Slot tokens{this, "tokens"};
    Slot logits{this, "logits"};

    explicit GraphBuilder(const std::string& arch) { ir.arch_name = arch; }

    Slot var(const std::string& name) { return Slot{this, name}; }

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

inline Slot operator>>(const Slot& src, const ResidualDesc& desc) {
    src.graph->emit({OpType::RESIDUAL_ADD, -1, desc.target_slot, src.name, "", desc.target_slot, "", ""});
    return Slot{src.graph, desc.target_slot};
}

} // namespace llmcc
