// FILE_PATH: /home/fakename/workspace/ggml_starter/modules/llmcc/src/model.cpp
#include "llmcc/model.hpp"
#include <algorithm>
#include <cstdio>
#include <unordered_map>

namespace llmcc {

Model::Model() : backend_(create_backend()) {}
Model::~Model() = default;

bool Model::init(const char* gguf_path, int max_ctx, const ModelIR& custom_ir) {
    if (!backend_->load_gguf(gguf_path, max_ctx, cfg_, vocab_)) {
        return false;
    }
    if (!custom_ir.ops.empty()) {
        ir_ = custom_ir;
    } else if (!ArchRegistry::instance().build(cfg_.arch, cfg_, ir_)) {
        std::fprintf(stderr, "[llmcc] Unregistered arch '%s' and no custom IR provided\n", cfg_.arch.c_str());
        return false;
    }
    return backend_->init_kv(ir_);
}

void Model::set_generation_params(float temperature, int max_new_tokens) {
    temperature_    = temperature;
    max_new_tokens_ = max_new_tokens;
}

std::vector<int32_t> Model::encode(const String& text) const {
    // 基于词表的最长前缀贪心匹配（兼容 Qwen2 GPT-2 byte-level 空格 Ġ = \xC4\xA0）
    std::unordered_map<std::string, int32_t> tok2id;
    tok2id.reserve(vocab_.tokens.size());
    for (size_t i = 0; i < vocab_.tokens.size(); ++i) {
        tok2id[vocab_.tokens[i]] = static_cast<int32_t>(i);
    }

    // 将 ASCII 空格替换为 Qwen2/GPT2 BPE 的 Ġ (\xC4\xA0)
    std::string raw(text.c_str(), text.size());
    std::string mapped;
    mapped.reserve(raw.size() * 2);
    for (char c : raw) {
        if (c == ' ') {
            mapped.push_back('\xC4');
            mapped.push_back('\xA0');
        } else if (c == '\n') {
            mapped.push_back('\xC4');
            mapped.push_back('\x8A');
        } else {
            mapped.push_back(c);
        }
    }

    std::vector<int32_t> ids;
    size_t pos = 0;
    while (pos < mapped.size()) {
        int32_t best_id  = -1;
        size_t  best_len = 0;
        size_t  max_try  = std::min<size_t>(32, mapped.size() - pos);
        for (size_t len = max_try; len >= 1; --len) {
            auto it = tok2id.find(mapped.substr(pos, len));
            if (it != tok2id.end()) {
                best_id  = it->second;
                best_len = len;
                break;
            }
        }
        if (best_id != -1) {
            ids.push_back(best_id);
            pos += best_len;
        } else {
            pos += 1;
        }
    }
    return ids;
}

String Model::decode_token(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= vocab_.tokens.size()) {
        return String("");
    }
    const std::string& s = vocab_.tokens[token_id];
    String out;
    for (size_t i = 0; i < s.size();) {
        // 还原 GPT-2 BPE Ġ (\xC4\xA0 -> ' ') 与 Ċ (\xC4\x8A -> '\n')
        if (i + 1 < s.size() && static_cast<unsigned char>(s[i]) == 0xC4) {
            unsigned char b = static_cast<unsigned char>(s[i + 1]);
            if (b == 0xA0) { out.append(" ", 1);  i += 2; continue; }
            if (b == 0x8A) { out.append("\n", 1); i += 2; continue; }
        }
        out.append(&s[i], 1);
        i += 1;
    }
    return out;
}

void Model::reset_kv() {
    if (backend_) backend_->reset_kv();
}

bool Model::forward_tokens(const std::vector<int32_t>& tokens, int n_past, std::vector<float>& out_logits) {
    return backend_->execute(ir_, tokens, n_past, out_logits);
}

int32_t Model::sample_greedy(const std::vector<float>& logits) const {
    int32_t best_id = 0;
    float   best_v  = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_v) {
            best_v  = logits[i];
            best_id = static_cast<int32_t>(i);
        }
    }
    return best_id;
}

void Model::generate(const String& prompt, String& output, std::vector<int32_t>* out_tokens) {
    output.clear();
    if (out_tokens) out_tokens->clear();
    backend_->reset_kv();

    std::vector<int32_t> prompt_ids = encode(prompt);
    if (prompt_ids.empty()) return;

    std::vector<float> logits;
    // 1. GPU Prefill：一次性送入整个 prompt
    if (!backend_->execute(ir_, prompt_ids, 0, logits)) {
        std::fprintf(stderr, "[llmcc] Prefill failed\n");
        return;
    }

    int n_past = static_cast<int>(prompt_ids.size());
    int32_t next_id = sample_greedy(logits);

    // 2. 自回归 Decode
    for (int step = 0; step < max_new_tokens_; ++step) {
        if (next_id == cfg_.eos_id || next_id == cfg_.bos_id) break;

        if (out_tokens) out_tokens->push_back(next_id);
        String piece = decode_token(next_id);
        output.append(piece.c_str(), piece.size());

        if (n_past >= cfg_.n_ctx) break;
        std::vector<int32_t> cur = {next_id};
        if (!backend_->execute(ir_, cur, n_past, logits)) break;
        n_past += 1;
        next_id = sample_greedy(logits);
    }
}

} // namespace llmcc
