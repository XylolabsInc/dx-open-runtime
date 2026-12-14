// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
#include "dx_open_rt.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

namespace {
namespace fs = std::filesystem;

int count(std::string_view s) {
    int n{};
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || end != s.data() + s.size() || n <= 0)
        throw std::invalid_argument("expected a positive count");
    return n;
}

fs::path filename(const fs::path& dir, const dx::Tensor& t, int frame) {
    return dir / (t.name + "_" + std::to_string(frame) + ".bin");
}

void load(dx::Runtime& rt, const fs::path& dir, int frame) {
    for (auto& t : rt.model().inputs) {
        auto path = filename(dir, t, frame);
        auto data = rt.input_data(t.name);
        if (fs::file_size(path) != data.size_bytes() ||
            !std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(data.data()),
                                                       data.size_bytes()))
            throw std::runtime_error("invalid input " + path.string());
    }
}

void save(const dx::Runtime& rt, const fs::path& dir, int frame) {
    for (auto& t : rt.model().outputs) {
        auto path = filename(dir, t, frame);
        auto data = rt.output_data(t.name);
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(data.data()), data.size_bytes());
        file.close();
        if (!file) throw std::runtime_error("cannot write " + path.string());
    }
}

void bench(dx::Runtime& rt, int loops) {
    constexpr int warmup = 10;
    for (int k = 0; k < warmup; ++k) rt.run();
    uint64_t us = 0;
    auto start = std::chrono::steady_clock::now();
    for (int k = 0; k < loops; ++k) us += rt.run().inf_time;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::cout << "warmup=" << warmup << " loops=" << loops << " mean_ms=" << ms / loops
              << " fps=" << loops * 1000.0 / ms << " device_ms=" << us / (loops * 1000.0) << '\n';
}
void describe(const dx::Model& model) {
    std::cout << "npu=1 cpu=0 commands=" << model.commands << '\n';
    const auto print = [](std::string_view direction, const dx::Tensor& tensor) {
        std::cout << direction << ' ' << tensor.name
                  << (tensor.dtype == dx::DType::f32 ? " FLOAT32" : " UINT8") << " shape=";
        for (size_t index = 0; index < tensor.shape.size(); ++index)
            std::cout << (index == 0 ? "" : "x") << tensor.shape[index];
        std::cout << " bytes=" << tensor.logical_bytes() << '\n';
    };
    for (auto& t : model.inputs) print("input", t);
    for (auto& t : model.outputs) print("output", t);
}

void run_frames(dx::Runtime& rt, const fs::path& inputs, const fs::path& outputs, int frames) {
    fs::create_directories(outputs);
    for (int frame = 0; frame < frames; ++frame) {
        load(rt, inputs, frame);
        rt.run();
        save(rt, outputs, frame);
    }
    std::cout << "frames=" << frames << '\n';
}

void model_command(int argc, char** argv) {
    fs::path model = argv[2], inputs, outputs;
    int loops = 0, frames = 1;
    auto submission = dx::Submission::automatic;
    uint32_t spin_us = dx::default_spin_us;
    for (int i = 3; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (option == "--fast") { submission = dx::Submission::fast; continue; }
        if (option == "--v2") { submission = dx::Submission::combined; continue; }
        if (option == "--split") {
            submission = dx::Submission::split;
            continue;
        }
        if (++i == argc) throw std::invalid_argument("missing argument for " + std::string(option));
        if (option == "--inputs") inputs = argv[i];
        else if (option == "--outputs") outputs = argv[i];
        else if (option == "--frames") frames = count(argv[i]);
        else if (option == "--spin-us") spin_us = std::string_view(argv[i]) == "0" ? 0 : count(argv[i]);
        else if (option == "--bench") loops = count(argv[i]);
        else throw std::invalid_argument("unknown argument: " + std::string(option));
    }
    if (inputs.empty() || (loops == 0 && outputs.empty()))
        throw std::invalid_argument("--model requires --inputs and either --outputs or --bench");
    dx::Runtime rt(model, submission, spin_us);
    const auto r = rt.residency();
    std::cout << "device_bytes=" << r.device_bytes << " pinned_buffers="
              << r.pinned_buffers << '/' << r.dma_buffers << " mapped_bytes=" << r.mapped_bytes
              << " spin_us=" << r.spin_us << '\n';
    if (loops) {
        load(rt, inputs, 0);
        bench(rt, loops);
    }
    if (!outputs.empty()) run_frames(rt, inputs, outputs, frames);
}

constexpr auto usage = "dx_open_rt --model MODEL --inputs DIR [--outputs DIR] [--frames N] [--bench N] [--split|--v2|--fast] [--spin-us N]\n"
                       "           --inspect MODEL | --info | --caps | --dma-test | --recover [DEVICE] [--force]\n"
                       "           --run MODEL IN_DIR OUT_DIR FRAMES | --bench MODEL LOOPS [IN_DIR]\n";
} // namespace

int main(int argc, char** argv) try {
    std::cout << std::fixed << std::setprecision(6);
    std::string_view mode = argc > 1 ? argv[1] : "";
    if (mode == "--help") {
        std::cout << usage;
    } else if (mode == "--inspect" && argc == 3) {
        describe(dx::inspect(argv[2]));
    } else if (mode == "--model" && argc >= 3) {
        model_command(argc, argv);
    } else if (mode == "--caps" && argc == 2) {
        const auto c = dx::driver_capabilities();
        const auto ext = dx::driver_extensions();
        std::cout << "exec_abi=" << c.version << " ops=" << c.max_ops << " plans=" << c.max_plans
                  << " max_mapping=" << c.max_mapping << " max_spin_us=" << c.max_spin_us
                  << " channels=" << c.channels << " extensions=" << ext.version
                  << " features=" << ext.features << " ext_mapping=" << ext.max_mapping
                  << " sg_bytes=" << ext.max_sg_bytes
                  << " sg_blocks=" << ext.max_sg_blocks << " chain=" << ext.max_chain << '\n';
    } else if (mode == "--info" && argc == 2) {
        auto d = dx::device_info();
        std::cout << "DX-M1 type=" << d.type << " variant=" << d.variant
                  << " fw=" << d.fw_ver / 100 << '.' << d.fw_ver / 10 % 10 << '.' << d.fw_ver % 10
                  << " board=" << d.bd_type << " rev=" << d.bd_rev
                  << " base=0x" << std::hex << d.mem_addr << " size=0x" << d.mem_size << std::dec
                  << " dma_channels=" << d.num_dma_ch << " ddr_type=" << d.ddr_type
                  << " ddr_freq=" << d.ddr_freq << '\n';
    } else if (mode == "--recover" && argc <= 4) {
        std::string device = "/dev/dxrt0";
        bool force = false, named = false;
        for (int i = 2; i < argc; ++i) {
            const std::string_view a = argv[i];
            if (a == "--force" && !force) force = true;
            else if (!a.starts_with("--") && !named) device = a, named = true;
            else throw std::invalid_argument(usage);
        }
        const auto d = dx::recover_device(device, force);
        std::cout << "recovered fw=" << d.fw_ver / 100 << '.' << d.fw_ver / 10 % 10 << '.'
                  << d.fw_ver % 10 << '\n';
    } else if (mode == "--dma-test" && argc == 2) {
        auto r = dx::dma_test();
        std::cout << "4 MiB bit-exact write_GB/s=" << r.write_gbps
                  << " read_GB/s=" << r.read_gbps << '\n';
    } else if (mode == "--run" && argc == 6) {
        int frames = count(argv[5]);
        dx::Runtime rt(argv[2]);
        run_frames(rt, argv[3], argv[4], frames);
    } else if (mode == "--bench" && (argc == 4 || argc == 5)) {
        int loops = count(argv[3]);
        dx::Runtime rt(argv[2]);
        if (argc == 5) load(rt, argv[4], 0);
        bench(rt, loops);
    } else {
        std::cerr << usage;
        return 2;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "dx_open_rt: " << e.what() << '\n';
    return 1;
}
