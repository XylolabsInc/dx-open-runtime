// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
#include "dx_open_rt.hpp"

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

// Compare independent projections with one FP32 input. Pass graphs in output order.
int main(int argc, char** argv) try {
    if (argc < 4) throw std::invalid_argument("usage: bench_shared input.f32 graph0.dxnn graph1.dxnn ...");
    std::vector<std::filesystem::path> paths(argv + 2, argv + argc);
    dx::Session session(paths, dx::Submission::fast);
    const auto mem = session.residency();
    if (paths.size() > mem.batch_capacity) throw std::invalid_argument("unsupported batch size");
    size_t bytes = session.model(0).input_bytes + 4096, count = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        count += session.model(i).outputs.at(0).elements();
        bytes += session.model(i).output_arena;
    }
    if (bytes > mem.mapped_bytes) throw std::invalid_argument("batch exceeds DMA window");
    std::vector<float> input(session.model(0).inputs.at(0).elements()), output(count), reference(count);
    std::ifstream file(argv[1], std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(input.data()), input.size() * sizeof(float)))
        throw std::runtime_error("cannot read input vector");
    auto execute = [&](bool shared) -> uint64_t {
        if (shared) return session.run_shared_f32(0, paths.size(), input, output);
        auto dst = std::span(output);
        uint64_t us = 0;
        for (size_t i = 0; i < paths.size(); ++i) {
            auto n = session.model(i).outputs.at(0).elements();
            us += session.run_f32(i, input, dst.first(n)).inf_time;
            dst = dst.subspan(n);
        }
        return us;
    };
    execute(false);
    reference = output;
    using Clock = std::chrono::steady_clock;
    constexpr int iterations = 100;
    for (bool shared : {false, true}) {
        uint64_t fw = 0;
        double us = 0;
        for (int i = -10; i < iterations; ++i) {
            auto start = Clock::now();
            auto sum = execute(shared);
            auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start);
            if (std::memcmp(reference.data(), output.data(), count * sizeof(float)))
                throw std::runtime_error("output mismatch");
            if (i >= 0) {
                fw += sum;
                us += elapsed.count();
            }
        }
        std::cout << (shared ? "shared" : "serial") << " graphs=" << paths.size()
                  << " wall_us=" << us / iterations << " fw_sum_us=" << double(fw) / iterations
                  << " graphs_per_s=" << paths.size() * iterations * 1e6 / us
                  << " verified_floats=" << count << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
