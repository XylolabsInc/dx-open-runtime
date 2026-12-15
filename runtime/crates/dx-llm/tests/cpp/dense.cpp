// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Kernels as written in runtime/dx_open_llm.cpp of the 3.0 C++ runtime (FMA contraction on).
#include "common.hpp"
#include <cmath>
float dot(const float* a, const float* b, int n) {
    float sum = 0;
#pragma omp simd reduction(+:sum)
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
void rms(const float* input, const float* weight, float* output, int n, float epsilon) {
    const float factor = 1.f / std::sqrt(dot(input, input, n) / n + epsilon);
    for (int i = 0; i < n; ++i) output[i] = (input[i] * factor) * weight[i];
}
void rotate(float* vector, const float* cosine, int head_dim) {
    const int half = head_dim / 2;
    const auto* sine = cosine + half;
    for (int i = 0; i < half; ++i) {
        const float a = vector[i], b = vector[i + half];
        vector[i] = a * cosine[i] - b * sine[i];
        vector[i + half] = b * cosine[i] + a * sine[i];
    }
}
void axpy(float p, const float* value, float* result, int size) {
    for (int i = 0; i < size; ++i) result[i] += p * value[i];
}
void dense_cases() {
    for (int n : {3, 15, 16, 64, 100, 128, 576, 1000, 1024}) {
        auto a = values(n, n), b = values(n + 7, n);
        float d = dot(a.data(), b.data(), n);
        emit("dot", n, &d, 1);
    }
    for (int n : {64, 576, 1000}) {
        auto x = values(3 * n, n), w = values(5 * n, n);
        std::vector<float> y(n);
        rms(x.data(), w.data(), y.data(), n, 1e-6f);
        emit("rms", n, y.data(), n);
    }
    for (int d : {64, 128}) {
        auto v = values(11 * d, d), cs = values(13 * d, d);
        rotate(v.data(), cs.data(), d);
        emit("rotate", d, v.data(), d);
    }
    for (int d : {64, 128}) {
        auto r = values(17 * d, d), v = values(19 * d, d);
        for (int j = 0; j < 9; ++j) axpy(0.1f * float(j + 1), v.data(), r.data(), d);
        emit("axpy", d, r.data(), d);
    }
}
