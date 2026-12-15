#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODEL="${1:-models/qwen2.5-0.5b-instruct-q8_0.gguf}"
PROMPT="${2:-The capital of France is}"
STEPS="${3:-32}"

echo "============================================================"
echo "[1/4] 硬件与驱动环境检查"
echo "============================================================"
if command -v lspci >/dev/null 2>&1; then
    echo "--- PCI GPU 设备 ---"
    lspci | grep -iE "vga|3d|display" || true
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "--- NVIDIA Driver ---"
    nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader || true
fi

if command -v nvcc >/dev/null 2>&1; then
    echo "--- NVCC ---"
    nvcc --version | tail -n 2 || true
fi

if command -v rocminfo >/dev/null 2>&1; then
    echo "--- ROCm ---"
    rocminfo | grep -E "Name:|Marketing Name:" | head -n 6 || true
fi

if command -v vulkaninfo >/dev/null 2>&1; then
    echo "--- Vulkan Devices ---"
    vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverInfo" | head -n 6 || true
fi

echo ""
echo "============================================================"
echo "[2/4] 当前 CMake 编译后端配置 (build/CMakeCache.txt)"
echo "============================================================"
if [ -f build/CMakeCache.txt ]; then
    grep -E "^GGML_(CUDA|HIP|ROCM|VULKAN|METAL|SYCL|OPENCL|RPC|BLAS):BOOL=" build/CMakeCache.txt || true
    grep -E "^LLMCC_BACKEND:" build/CMakeCache.txt || true
else
    echo "未找到 build/CMakeCache.txt，请先运行 make build"
    exit 1
fi

echo ""
echo "============================================================"
echo "[3/4] 基础算子 GPU 后端测试 (./build/app)"
echo "============================================================"
if [ ! -x ./build/app ]; then
    echo "错误: ./build/app 不存在，请先运行 make build"
    exit 1
fi

APP_OUT="$(./build/app 2>&1 || true)"
echo "$APP_OUT"

APP_BACKEND="$(echo "$APP_OUT" | sed -n 's/.*Using Backend:[[:space:]]*//p' | head -n 1)"
echo "-> app 实际命中后端: ${APP_BACKEND:-UNKNOWN}"

echo ""
echo "============================================================"
echo "[4/4] Qwen2.5 模型 GPU 推理与一致性测试 (./build/verify_qwen)"
echo "============================================================"
if [ ! -x ./build/verify_qwen ]; then
    echo "错误: ./build/verify_qwen 不存在，请先运行 make build"
    exit 1
fi

if [ ! -f "$MODEL" ]; then
    echo "错误: 未找到模型文件 $MODEL"
    exit 1
fi

VERIFY_OUT="$(./build/verify_qwen "$MODEL" "$PROMPT" "$STEPS" 2>&1 || true)"
echo "$VERIFY_OUT"

LLMCC_BACKEND_NAME="$(echo "$VERIFY_OUT" | sed -n 's/.*\[llmcc\] Backend:[[:space:]]*//p' | head -n 1)"
NATIVE_BACKEND_NAME="$(echo "$VERIFY_OUT" | sed -n 's/.*\[native\] Backend:[[:space:]]*//p' | head -n 1)"

echo ""
echo "============================================================"
echo "[诊断结论]"
echo "============================================================"
echo "llmcc  后端: ${LLMCC_BACKEND_NAME:-UNKNOWN}"
echo "native 后端: ${NATIVE_BACKEND_NAME:-UNKNOWN}"

if echo "$VERIFY_OUT" | grep -q "forward compatibility was attempted on non supported HW"; then
    echo "⚠️  检测到 CUDA forward compatibility 报错（通常是驱动与 cuda-compat 不匹配，或显卡架构不支持当前 CUDA）。"
    echo "   排查建议："
    echo "   1) 检查 LD_LIBRARY_PATH 是否混入了 /usr/local/cuda/compat，可尝试: env -u LD_LIBRARY_PATH ./scripts/test_gpu.sh"
    echo "   2) 或改用 Vulkan / ROCm 后端重编: make clean && make build GPU_BACKEND=vulkan"
fi

if [ -z "$LLMCC_BACKEND_NAME" ] || [ "$LLMCC_BACKEND_NAME" = "CPU" ]; then
    echo "❌ FAIL: 当前运行在 CPU 上，未能启用 GPU 加速。"
    exit 2
fi

if echo "$VERIFY_OUT" | grep -q "PASS: outputs match!"; then
    echo "✅ PASS: GPU 后端 (${LLMCC_BACKEND_NAME}) 运行正常，且 llmcc 与原生 GGML 输出完全一致！"
    exit 0
else
    echo "❌ FAIL: GPU 后端 (${LLMCC_BACKEND_NAME}) 已启用，但输出校验未通过。"
    exit 3
fi
