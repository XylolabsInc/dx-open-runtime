// SPDX-License-Identifier: MIT
#pragma once
#include "dx_uapi.hpp"
#include "dxnn_v9.hpp"
#include <memory>

namespace dx {
abi::DeviceInfo device_info();

struct DmaResult {
    double write_gbps, read_gbps;
};
DmaResult dma_test();

// One session owns the device memory map. Call run() from one thread at a time.
class Runtime {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit Runtime(const std::filesystem::path& model);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    const Model& model() const;
    std::span<float> input(const std::string& name);
    std::span<const float> output(const std::string& name) const;
    abi::Response run();
};
} // namespace dx
