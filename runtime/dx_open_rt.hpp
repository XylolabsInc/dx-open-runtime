// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
#pragma once
#include "dx_uapi.hpp"
#include "dxnn_v9.hpp"

#include <memory>

namespace dx {

abi::DeviceInfo device_info();
Model inspect(const std::filesystem::path& model);

struct DmaResult {
    double write_gbps, read_gbps;
};
DmaResult dma_test();

enum class Submission { combined, split };
struct Residency {
    size_t graphs;
    uint64_t device_bytes;
    size_t dma_buffers, pinned_buffers;
};

using Input = std::span<const std::byte>;
using Output = std::span<std::byte>;

// One session owns the device and its activation arena. Calls are synchronous.
class Session {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit Session(std::span<const std::filesystem::path> graphs,
                     Submission submission = Submission::combined);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    const Model& model(size_t graph) const;
    Residency residency() const;
    abi::Response run(size_t graph, std::span<const Input> inputs,
                      std::span<const Output> outputs);
    abi::Response run_f32(size_t graph, std::span<const float> input,
                          std::span<float> output);
};

// Single-model convenience API. Write inputs and read outputs in graph order.
class Runtime {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit Runtime(const std::filesystem::path& model,
                     Submission submission = Submission::combined);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    const Model& model() const;
    Residency residency() const;
    Output input_data(const std::string& name);
    Input output_data(const std::string& name) const;
    std::span<float> input(const std::string& name);
    std::span<const float> output(const std::string& name) const;
    abi::Response run();
};
} // namespace dx
