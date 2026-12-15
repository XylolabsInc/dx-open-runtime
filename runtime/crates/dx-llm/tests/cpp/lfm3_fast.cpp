// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// AVX2 host kernels of the shipped LFM3 runtime (exp256, hsum256, SwiGLU and grouped-query
// attention from its lfm3.cpp), for ../data/lfm3_fast.golden. Intrinsics fix every rounding,
// so any AVX2 + FMA host gives the same bits.
#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <immintrin.h>

static __m256 exp256(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
    const __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

static float hsum256(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

static float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

static void swiglu(const float* gate, const float* up, float* product, int n) {
    int j = 0;
    const __m256 one = _mm256_set1_ps(1.f);
    for (; j + 8 <= n; j += 8) {
        const __m256 g = _mm256_loadu_ps(gate + j);
        const __m256 ex = exp256(_mm256_sub_ps(_mm256_setzero_ps(), g));
        const __m256 silu = _mm256_div_ps(g, _mm256_add_ps(one, ex));
        _mm256_storeu_ps(product + j, _mm256_mul_ps(silu, _mm256_loadu_ps(up + j)));
    }
    for (; j < n; ++j) product[j] = (gate[j] / (1.f + std::exp(-gate[j]))) * up[j];
}

constexpr int head_dim = 128, heads = 16, kv_heads = 4, per = heads / kv_heads, kv_width = kv_heads * head_dim;

static void attention(const float* query, const float* keys, const float* values, const float* gates,
                      float* operator_out, int slots, int count, int start) {
    const float attention_scale = 1.f / std::sqrt(float(head_dim));
    std::vector<float> probs4(size_t(per) * slots);
    for (int g = 0; g < kv_heads; ++g) {
        const float* q[per];
        float* pr[per];
        for (int h = 0; h < per; ++h) {
            q[h] = query + (g * per + h) * head_dim;
            pr[h] = probs4.data() + size_t(h) * slots;
        }
        for (int j = 0; j < count; ++j) {
            const float* k = keys + size_t((start + j) % slots) * kv_width + g * head_dim;
            __m256 acc[per];
            for (int h = 0; h < per; ++h) acc[h] = _mm256_setzero_ps();
            for (int d = 0; d < head_dim; d += 8) {
                const __m256 kv = _mm256_loadu_ps(k + d);
                for (int h = 0; h < per; ++h) acc[h] = _mm256_fmadd_ps(_mm256_loadu_ps(q[h] + d), kv, acc[h]);
            }
            for (int h = 0; h < per; ++h) pr[h][j] = hsum256(acc[h]) * attention_scale;
        }
        float inv[per];
        for (int h = 0; h < per; ++h) {
            float pk = -INFINITY;
            for (int j = 0; j < count; ++j) pk = std::max(pk, pr[h][j]);
            const __m256 vpk = _mm256_set1_ps(pk);
            __m256 tot = _mm256_setzero_ps();
            int j = 0;
            for (; j + 8 <= count; j += 8) {
                const __m256 e = exp256(_mm256_sub_ps(_mm256_loadu_ps(pr[h] + j), vpk));
                _mm256_storeu_ps(pr[h] + j, e);
                tot = _mm256_add_ps(tot, e);
            }
            float total = hsum256(tot);
            for (; j < count; ++j) { pr[h][j] = std::exp(pr[h][j] - pk); total += pr[h][j]; }
            inv[h] = 1.f / total;
        }
        __m256 out[per][head_dim / 8];
        for (int h = 0; h < per; ++h)
            for (int d = 0; d < head_dim / 8; ++d) out[h][d] = _mm256_setzero_ps();
        for (int j = 0; j < count; ++j) {
            const float* v = values + size_t((start + j) % slots) * kv_width + g * head_dim;
            __m256 p[per];
            for (int h = 0; h < per; ++h) p[h] = _mm256_set1_ps(pr[h][j] * inv[h]);
            for (int d = 0; d < head_dim / 8; ++d) {
                const __m256 vv = _mm256_loadu_ps(v + d * 8);
                for (int h = 0; h < per; ++h) out[h][d] = _mm256_fmadd_ps(p[h], vv, out[h][d]);
            }
        }
        for (int h = 0; h < per; ++h) {
            const __m256 gate = _mm256_set1_ps(sigmoid(gates[g * per + h]));
            float* o = operator_out + (g * per + h) * head_dim;
            for (int d = 0; d < head_dim / 8; ++d) _mm256_storeu_ps(o + d * 8, _mm256_mul_ps(out[h][d], gate));
        }
    }
}

int main() {
    for (int scale : {1, 30, 100}) {
        auto x = values(41 * scale, 64);
        for (auto& v : x) v *= float(scale);
        std::vector<float> y(64);
        for (int i = 0; i < 64; i += 8) _mm256_storeu_ps(y.data() + i, exp256(_mm256_loadu_ps(x.data() + i)));
        emit("exp", scale, y.data(), 64);
    }
    for (int n : {20, 7680}) {
        auto g = values(43 * n, n), u = values(47 * n, n);
        for (auto& v : g) v *= 12.f;
        std::vector<float> y(n);
        swiglu(g.data(), u.data(), y.data(), n);
        emit("swiglu", n, y.data(), n);
    }
    // (slots, live count, ring start): a full window, a short prefix and a wrapped ring.
    const int cases[3][3] = {{40, 40, 0}, {40, 13, 0}, {24, 24, 7}};
    for (const auto& c : cases) {
        const int slots = c[0], count = c[1], start = c[2];
        auto q = values(53 * count + start, heads * head_dim), k = values(59 * count + start, slots * kv_width);
        auto v = values(61 * count + start, slots * kv_width), gates = values(67 * count + start, heads);
        for (auto& x : q) x *= 3.f;
        std::vector<float> out(heads * head_dim);
        attention(q.data(), k.data(), v.data(), gates.data(), out.data(), slots, count, start);
        emit("attn", count * 100 + start, out.data(), heads * head_dim);
    }
}
