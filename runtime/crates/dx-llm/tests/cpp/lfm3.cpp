// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Kernels as written in runtime/lfm3.cpp of the 3.0 C++ runtime (built with -ffp-contract=off).
#include "common.hpp"
#include <cmath>
float dot64(const float* a, const float* b, int n) {
    double sum = 0;
#pragma omp simd reduction(+:sum)
    for (int i = 0; i < n; ++i) sum += double(a[i]) * b[i];
    return float(sum);
}
void rms64(const float* input, const float* norm, float* out, int rows) {
    const float gain = 1.f / std::sqrt(dot64(input, input, rows) / rows + 1.e-5f);
    for (int i = 0; i < rows; ++i) out[i] = (input[i] * gain) * norm[i];
}
void lfm3_cases() {
    for (int n : {7, 16, 128, 2048, 2050}) {
        auto a = values(23 * n, n), b = values(29 * n, n);
        float d = dot64(a.data(), b.data(), n);
        emit("dot64", n, &d, 1);
    }
    for (int n : {128, 2048}) {
        auto x = values(31 * n, n), w = values(37 * n, n);
        std::vector<float> y(n);
        rms64(x.data(), w.data(), y.data(), n);
        emit("rms64", n, y.data(), n);
    }
}
