// FILE_PATH: /home/fakename/workspace/ggml_starter/src/bench_llmcc.cpp
#include "llmcc/model.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int32_t argmax(const std::vector<float>& v) {
    int32_t best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = static_cast<int32_t>(i);
    }
    return best;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model.gguf> [n_prompt=128] [n_gen=64] [runs=3]\n", argv[0]);
        return 1;
    }

    const char* model_path = argv[1];
    const int   n_prompt   = (argc >= 3) ? std::atoi(argv[2]) : 128;
    const int   n_gen      = (argc >= 4) ? std::atoi(argv[3]) : 64;
    const int   runs       = (argc >= 5) ? std::atoi(argv[4]) : 3;

    const int max_ctx = n_prompt + n_gen + 16;

    llmcc::Model model;
    if (!model.init(model_path, max_ctx)) {
        std::fprintf(stderr, "[bench_llmcc] Failed to init model: %s\n", model_path);
        return 1;
    }

    // 构造固定长度的 prompt token 序列
    std::vector<int32_t> seed = model.encode(llmcc::String("The quick brown fox jumps over the lazy dog. "));
    if (seed.empty()) seed.push_back(1);
    std::vector<int32_t> prompt_ids(n_prompt);
    for (int i = 0; i < n_prompt; ++i) {
        prompt_ids[i] = seed[i % seed.size()];
    }

    std::vector<float> logits;

    // Warmup（避免首次编译 kernel / 缺页影响计时）
    model.reset_kv();
    model.forward_tokens(std::vector<int32_t>{prompt_ids[0]}, 0, logits);

    double total_prefill_ms = 0.0;
    double total_decode_ms  = 0.0;

    for (int r = 0; r < runs; ++r) {
        model.reset_kv();

        // 1. Prefill 计时
        auto t0 = std::chrono::steady_clock::now();
        model.forward_tokens(prompt_ids, 0, logits);
        auto t1 = std::chrono::steady_clock::now();

        double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        total_prefill_ms += prefill_ms;

        // 2. Decode 计时（利用 KV Cache，逐 token 前向）
        int32_t next_id = argmax(logits);
        int     n_past  = n_prompt;

        auto t2 = std::chrono::steady_clock::now();
        for (int s = 0; s < n_gen; ++s) {
            model.forward_tokens(std::vector<int32_t>{next_id}, n_past, logits);
            next_id = argmax(logits);
            n_past += 1;
        }
        auto t3 = std::chrono::steady_clock::now();

        double decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        total_decode_ms += decode_ms;
    }

    double avg_prefill_ms = total_prefill_ms / runs;
    double avg_decode_ms  = total_decode_ms / runs;
    double prefill_tps    = (n_prompt * 1000.0) / avg_prefill_ms;
    double decode_tps     = (n_gen * 1000.0) / avg_decode_ms;

    std::printf("BACKEND=%s\n", model.backend_name());
    std::printf("PREFILL_TOKENS=%d PREFILL_MS=%.2f PREFILL_TPS=%.2f\n", n_prompt, avg_prefill_ms, prefill_tps);
    std::printf("DECODE_TOKENS=%d DECODE_MS=%.2f DECODE_TPS=%.2f\n", n_gen, avg_decode_ms, decode_tps);
    return 0;
}
