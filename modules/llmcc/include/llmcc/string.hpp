// FILE_PATH: /home/fakename/workspace/ggml_starter/modules/llmcc/include/llmcc/string.hpp
/**
 * llmcc/string.hpp - 轻量级自定义 String（RAII 管理内存，无 std::string 依赖）
 */
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace llmcc {

class String {
public:
    String() : data_(nullptr), len_(0), cap_(0) {
        reserve(16);
        data_[0] = '\0';
    }

    explicit String(const char* s) : data_(nullptr), len_(0), cap_(0) {
        if (!s) {
            reserve(16);
            data_[0] = '\0';
        } else {
            size_t n = std::strlen(s);
            reserve(n + 1);
            std::memcpy(data_, s, n + 1);
            len_ = n;
        }
    }

    String(const String& other) : data_(nullptr), len_(0), cap_(0) {
        reserve(other.len_ + 1);
        std::memcpy(data_, other.data_, other.len_ + 1);
        len_ = other.len_;
    }

    String(String&& other) noexcept
        : data_(other.data_), len_(other.len_), cap_(other.cap_) {
        other.data_ = nullptr;
        other.len_  = 0;
        other.cap_  = 0;
    }

    String& operator=(const String& other) {
        if (this != &other) {
            reserve(other.len_ + 1);
            std::memcpy(data_, other.data_, other.len_ + 1);
            len_ = other.len_;
        }
        return *this;
    }

    String& operator=(String&& other) noexcept {
        if (this != &other) {
            std::free(data_);
            data_       = other.data_;
            len_        = other.len_;
            cap_        = other.cap_;
            other.data_ = nullptr;
            other.len_  = 0;
            other.cap_  = 0;
        }
        return *this;
    }

    ~String() { std::free(data_); }

    const char* c_str() const { return data_ ? data_ : ""; }
    size_t      size() const { return len_; }
    bool        empty() const { return len_ == 0; }

    void clear() {
        len_ = 0;
        if (data_) data_[0] = '\0';
    }

    void reserve(size_t new_cap) {
        if (new_cap <= cap_) return;
        size_t alloc_cap = cap_ == 0 ? 16 : cap_;
        while (alloc_cap < new_cap) alloc_cap *= 2;
        char* p = static_cast<char*>(std::realloc(data_, alloc_cap));
        if (!p) {
            std::fprintf(stderr, "[llmcc] String realloc failed\n");
            std::exit(EXIT_FAILURE);
        }
        data_ = p;
        cap_  = alloc_cap;
    }

    void append(const char* s, size_t n) {
        if (!s || n == 0) return;
        reserve(len_ + n + 1);
        std::memcpy(data_ + len_, s, n);
        len_ += n;
        data_[len_] = '\0';
    }

    void append(const char* s) {
        if (!s) return;
        append(s, std::strlen(s));
    }

    bool operator==(const String& other) const {
        return len_ == other.len_ && std::memcmp(c_str(), other.c_str(), len_) == 0;
    }

    bool operator!=(const String& other) const { return !(*this == other); }

private:
    char*  data_;
    size_t len_;
    size_t cap_;
};

} // namespace llmcc
