// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
#pragma once

#include "dx_open_rt.hpp"

namespace dx::llm {
struct Timing {
    double wall = 0, device = 0, runtime = 0, head_wall = 0, head_device = 0;
};

struct Lfm3Dimensions {
    static constexpr int width = 2048, ffn = 7680;
    static constexpr int layers = 24, heads = 16, kv_heads = 4, head_dim = 128;
    static constexpr int vocab = 128000, window = 256, filter = 7, max_context = 262144;
    static constexpr int eos = 124900;
    static constexpr int kv_width() { return kv_heads * head_dim; }
    static constexpr bool stop(int id) { return id == eos; }
    int context;
};

struct Projection {
    std::filesystem::path path;
    size_t input, output, padded;
};

std::vector<Projection> lfm3_graphs(const std::filesystem::path& pack,
                                    const std::filesystem::path& graphs);
uint64_t lfm3_resident_bytes(std::span<const Projection> graphs);

class ProjectionBackend {
public:
    virtual ~ProjectionBackend() = default;
    virtual Residency residency() const = 0;
    virtual double run(size_t graph, std::span<const float> input, std::span<float> output) = 0;
    virtual size_t batch_limit(size_t /*first*/, size_t /*count*/) const { return 1; }
    virtual double run_shared(size_t first, size_t count, std::span<const float> input,
                              std::span<float> output) {
        double ms = 0;
        if (count == 0) return ms;
        const size_t stride = output.size() / count;
        for (size_t i = 0; i < count; ++i)
            ms += run(first + i, input, output.subspan(i * stride, stride));
        return ms;
    }
};

std::unique_ptr<ProjectionBackend> open_backend(std::span<const Projection> graphs,
                                                Submission submission,
                                                uint32_t spin_us = default_spin_us);
using BackendFactory = std::unique_ptr<ProjectionBackend> (*)(std::span<const Projection>,
                                                              Submission, uint32_t);

class Lfm3 {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Lfm3(const std::filesystem::path& pack, const std::filesystem::path& graphs,
         const std::filesystem::path& fp32, int context, Submission submission,
         uint32_t spin_us = default_spin_us, bool use_batch = true,
         BackendFactory factory = open_backend);
    ~Lfm3();

    const Lfm3Dimensions& dimensions() const;
    std::span<const float> output() const;
    Residency residency() const;
    uint64_t kv_bytes() const;
    int head_shards() const;
    bool head_batched() const;
    void forward(int token, int position, bool predict, Timing& timing);
};
} // namespace dx::llm
