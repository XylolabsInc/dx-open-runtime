// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
#pragma once
#include "dx_uapi.hpp"
#include "dxnn_v9.hpp"

#include <memory>

namespace dx {

abi::DeviceInfo device_info();
// Send DXRT_CMD_RECOVERY: reset the DMA channels and reboot the device
// firmware. Clears a fenced device (EIO on every call). Refuses while
// another process has @path open unless @force. Returns the device record
// once IDENTIFY answers again.
abi::DeviceInfo recover_device(const std::string& path = "/dev/dxrt0", bool force = false);
Model inspect(const std::filesystem::path& model);

struct DmaResult {
    double write_gbps, read_gbps;
};
DmaResult dma_test();

enum class Submission { combined, split, automatic, fast };
inline constexpr uint32_t default_spin_us = 250;
abi::Capabilities driver_capabilities();
abi::CapabilitiesV2 driver_extensions();
struct Residency {
    size_t graphs;
    uint64_t device_bytes;
    size_t dma_buffers, pinned_buffers;
    size_t mapped_bytes;
    uint32_t spin_us, batch_capacity;
};

using Input = std::span<const std::byte>;
using Output = std::span<std::byte>;

// One session owns the device and its activation arena. Serialize access.
class Session {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit Session(std::span<const std::filesystem::path> graphs,
                     Submission submission = Submission::automatic,
                     uint32_t spin_us = default_spin_us);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    const Model& model(size_t graph) const;
    Residency residency() const;
    abi::Response run(size_t graph, std::span<const Input> inputs,
                      std::span<const Output> outputs);
    // One outstanding plan. Inputs are copied by submit. Output storage is
    // supplied at wait, so neither call retains the caller's spans.
    bool async_supported() const;
    void submit_async(size_t graph, std::span<const Input> inputs);
    abi::Response wait_async(size_t graph, std::span<const Output> outputs);
    abi::Response run_f32(size_t graph, std::span<const float> input,
                          std::span<float> output);
    // Run consecutive independent FP32 graphs. Results are concatenated
    // in graph order. The return value sums firmware microseconds.
    uint64_t run_shared_f32(size_t first, size_t count, std::span<const float> input,
                            std::span<float> output);
    void submit_shared_f32_async(size_t first, size_t count, std::span<const float> input);
    uint64_t wait_shared_f32_async(std::span<float> output);
};

// Single-model convenience API. Write inputs and read outputs in graph order.
class Runtime {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit Runtime(const std::filesystem::path& model,
                     Submission submission = Submission::automatic,
                     uint32_t spin_us = default_spin_us);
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
    bool async_supported() const;
    void submit_async();
    abi::Response wait_async();
};
} // namespace dx
