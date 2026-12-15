#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODEL="${1:-models/qwen2.5-0.5b-instruct-q8_0.gguf}"
N_PROMPT="${2:-128}"
N_GEN="${3:-64}"
RUNS="${4:-3}"

if [ ! -x ./build/bench_llmcc ]; then
    echo "错误: ./build/bench_llmcc 不存在，请先执行 make build"
    exit 1
fi

if [ ! -f "$MODEL" ]; then
    echo "错误: 未找到模型文件 $MODEL"
    exit 1
fi

echo "============================================================"
echo "运行 llmcc 基准测试 (p=${N_PROMPT}, n=${N_GEN}, runs=${RUNS})"
echo "============================================================"
LLMCC_OUT="$(./build/bench_llmcc "$MODEL" "$N_PROMPT" "$N_GEN" "$RUNS" 2>&1)"
echo "$LLMCC_OUT"

LLMCC_BACKEND="$(echo "$LLMCC_OUT" | sed -n 's/^BACKEND=//p' | tail -n 1)"
LLMCC_PP="$(echo "$LLMCC_OUT" | sed -n 's/.*PREFILL_TPS=\([0-9.]*\).*/\1/p' | tail -n 1)"
LLMCC_TG="$(echo "$LLMCC_OUT" | sed -n 's/.*DECODE_TPS=\([0-9.]*\).*/\1/p' | tail -n 1)"

# 查找本机 llama-bench
LLAMA_BENCH=""
for cand in \
    "$(command -v llama-bench 2>/dev/null || true)" \
    "/home/fakename/workspace/llama.cpp/build/bin/llama-bench" \
    "/home/fakename/workspace/llama.cpp/llama-bench"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
        LLAMA_BENCH="$cand"
        break
    fi
done

echo ""
echo "============================================================"
echo "运行 llama.cpp (llama-bench) 基准测试"
echo "============================================================"
if [ -z "$LLAMA_BENCH" ]; then
    echo "⚠️  未找到 llama-bench 可执行文件（已检查 PATH 与 /home/fakename/workspace/llama.cpp/build/bin/llama-bench）。"
    echo "   可在 /home/fakename/workspace/llama.cpp 中编译 llama-bench 后重新运行本脚本。"
    exit 0
fi

# 保持与 llmcc 相同的设备模式（CPU vs GPU）
if [ "$LLMCC_BACKEND" = "CPU" ]; then
    NGL=0
else
    NGL=99
fi

echo "使用 llama-bench: $LLAMA_BENCH (ngl=${NGL})"
LLAMA_CSV="$("$LLAMA_BENCH" -m "$MODEL" -p "$N_PROMPT" -n "$N_GEN" -r "$RUNS" -ngl "$NGL" -o csv 2>/dev/null)"
echo "$LLAMA_CSV"

# 用 Python csv.DictReader 稳定解析带引号的 CSV，避免列号偏移
read -r LLAMA_BACKEND LLAMA_PP LLAMA_TG < <(
python3 -c '
import csv, sys
p_target, n_target = int(sys.argv[1]), int(sys.argv[2])
backend, pp, tg = "UNKNOWN", "N/A", "N/A"
for row in csv.DictReader(sys.stdin):
    backend = row.get("backends", backend) or backend
    p = int(row.get("n_prompt", 0))
    n = int(row.get("n_gen", 0))
    ts = "{:.2f}".format(float(row["avg_ts"]))
    if p == p_target and n == 0:
        pp = ts
    elif p == 0 and n == n_target:
        tg = ts
print(backend, pp, tg)
' "$N_PROMPT" "$N_GEN" <<< "$LLAMA_CSV"
)

echo ""
echo "============================================================"
echo "性能对比汇总 (Model: $(basename "$MODEL"))"
echo "  llmcc 后端: ${LLMCC_BACKEND} | llama.cpp 后端: ${LLAMA_BACKEND}"
echo "============================================================"
if [ "$LLMCC_BACKEND" != "CPU" ] && [ "$LLAMA_BACKEND" = "CPU" ]; then
    echo "⚠️  注意: llama-bench 编译时未启用 GPU，当前为 llmcc(GPU) vs llama.cpp(CPU) 的跨设备对比！"
fi
printf "| %-14s | %-18s | %-18s |\n" "阶段" "llmcc (tok/s)" "llama.cpp (tok/s)"
printf "|----------------|--------------------|--------------------|\n"
printf "| %-14s | %-18s | %-18s |\n" "Prefill p=${N_PROMPT}" "${LLMCC_PP:-N/A}" "${LLAMA_PP:-N/A}"
printf "| %-14s | %-18s | %-18s |\n" "Decode  n=${N_GEN}" "${LLMCC_TG:-N/A}" "${LLAMA_TG:-N/A}"
