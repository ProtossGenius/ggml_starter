<!-- FILE_PATH: /home/fakename/workspace/ggml_starter/README.md -->
# ggml_starter / llmcc

基于 C++17 构建的模块化大语言模型推理框架 `llmcc`，采用 **ModelIR + C++ `>>` 流式构图 DSL** 将模型结构描述与底层计算后端（GGML / CPU / MLX）解耦，支持 GPU Prefill 与 KV Cache 增量 Decode。

## 目录结构

```text
ggml_starter/
├── modules/
│   ├── ggml_env/          # GGML 环境与设备检测模块
│   └── llmcc/             # 核心推理模块（头文件与实现分离）
│       ├── include/llmcc/
│       │   ├── string.hpp     # 轻量级自定义 String
│       │   ├── ir.hpp         # ModelIR、动态槽位 >> DSL、ArchRegistry 与算子编译期分发
│       │   ├── backend.hpp    # 后端统一接口声明
│       │   └── model.hpp      # Model 通用执行引擎
│       └── src/
│           ├── model.cpp
│           ├── arch_qwen2.cpp     # Qwen2 架构定义与自动注册
│           ├── backend_ggml.cpp   # GGML 后端（支持 GPU Prefill）
│           ├── backend_cpu.cpp    # 纯 CPU 后端
│           └── backend_mlx.cpp    # Apple MLX 后端（预留）
├── src/
│   ├── main.cpp
│   └── verify_qwen.cpp    # 原生 GGML vs llmcc 精度/输出一致性验证
└── third_party/ggml/
```

## 快速开始

### 1. 编译与切换后端

通过 CMake 参数 `-DLLMCC_BACKEND=GGML|CPU|MLX` 在编译期切换后端（默认 `GGML`）：

```bash
# 默认编译（GGML 后端，自动检测 GPU）
make build

# 切换纯 CPU 后端示例
cmake -B build_cpu -G Ninja -DLLMCC_BACKEND=CPU
ninja -C build_cpu
```

### 2. 顶层调用示例

```cpp
#include "llmcc/model.hpp"
#include <cstdio>

int main() {
    llmcc::Model model;
    model.init("models/qwen2.5-0.5b-instruct-q8_0.gguf", 512);
    model.set_generation_params(0.0f, 64); // temperature=0 (greedy), max_new_tokens=64

    llmcc::String output;
    llmcc::String("The capital of France is") >> model >> output;
    std::printf("%s\n", output.c_str());
    return 0;
}
```

### 3. 运行一致性验证

```bash
./build/verify_qwen models/qwen2.5-0.5b-instruct-q8_0.gguf "The capital of France is" 32
```

---

## 如何引入一个新的模型

在 `llmcc` 中，`Model` 类不包含任何具体模型的硬编码。引入一个新架构（例如 Llama3、Gemma2、Mistral 等）只需按以下 4 步操作：

### 第 1 步：新建架构文件并注册（无需修改 `Model::init`）

在 `modules/llmcc/src/` 下新建 `arch_llama.cpp`，使用 `g.var("...")` 动态声明任意所需槽位，并通过 `LLMCC_REGISTER_ARCH` 自动注册：

```cpp
#include "llmcc/ir.hpp"

namespace llmcc {
namespace {

ModelIR build_llama(int n_layers) {
    GraphBuilder g("llama");
    auto x = g.var("x"), xb = g.var("xb"), xb2 = g.var("xb2");
    auto q = g.var("q"), k = g.var("k"), v = g.var("v");
    auto hb = g.var("hb"), hb2 = g.var("hb2");

    g.tokens >> embedding("token_embd.weight") >> x;

    g.for_each_layer(n_layers, [&](int l) {
        auto L = [&](const char* s) { return GraphBuilder::layer_name(l, s); };

        x   >> rmsnorm(L("attn_norm.weight")) >> xb;
        xb  >> linear(L("attn_q.weight"))     >> q;
        xb  >> linear(L("attn_k.weight"))     >> k;
        xb  >> linear(L("attn_v.weight"))     >> v;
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

LLMCC_REGISTER_ARCH("llama", build_llama);

} // namespace
} // namespace llmcc
```

### 第 2 步：在 `modules/llmcc/CMakeLists.txt` 中挂载新文件

将该文件加入 `target_sources(llmcc INTERFACE ...)` 列表即可，无需改动 `model.cpp` 或 `ir.hpp`。

### 第 3 步：（可选）扩展新算子（带编译期完备性强制检查）

如果新模型需要新算子（例如 `GELU`）：
1. 在 `modules/llmcc/include/llmcc/ir.hpp` 的 `LLMCC_OP_LIST(X)` 宏中新增一行 `X(GELU)`，并添加对应的 `>>` 描述符；
2. 在各后端实现类（`backend_ggml.cpp`、`backend_cpu.cpp`、`backend_mlx.cpp`）中补齐 `op_GELU(const OpNode&, ExecCtx&)`。**如果任一后端遗漏实现，编译该后端时会直接报错失败**，避免运行时漏算子。

### 第 4 步：精度与输出对齐验证

使用同一份 GGUF 权重、相同 Prompt 和 `temperature = 0.0f`（贪心解码），参考 `src/verify_qwen.cpp` 验证：
1. Prefill 阶段最后一个 token 的 `logits` 最大绝对误差 `< 1e-4`；
2. 连续 Decode 生成的文本与参考实现逐字一致。
