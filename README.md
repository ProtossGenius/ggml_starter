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
│       │   ├── ir.hpp         # ModelIR 与 >> 声明式构图 DSL
│       │   ├── backend.hpp    # 后端统一接口声明
│       │   └── model.hpp      # Model 通用执行引擎
│       └── src/
│           ├── model.cpp
│           ├── backend_ggml.cpp   # GGML 后端（支持 GPU Prefill）
│           ├── backend_cpu.cpp    # 纯 CPU 后端
│           └── backend_mlx.cpp    # Apple MLX 后端（预留）
├── src/
│   ├── main.cpp
│   └── verify_qwen.cpp    # 原生 GGML vs llmcc 精度/输出一致性验证
└── third_party/ggml/
