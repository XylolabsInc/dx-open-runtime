// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Deterministic inputs shared with the Rust test: an LCG mapped to [-1, 1).
#include <cstdint>
#include <cstdio>
#include <vector>
struct Lcg {
    uint32_t s;
    float next() { s = s * 1664525u + 1013904223u; return float(s >> 8) * (1.0f / 8388608.0f) - 1.0f; }
};
inline std::vector<float> values(uint32_t seed, int n) { Lcg g{seed}; std::vector<float> v(n); for (auto& x : v) x = g.next(); return v; }
inline void emit(const char* tag, int n, const float* v, int count) {
    std::printf("%s %d", tag, n);
    for (int i = 0; i < count; ++i) { uint32_t b; __builtin_memcpy(&b, &v[i], 4); std::printf(" %08x", b); }
    std::printf("\n");
}
