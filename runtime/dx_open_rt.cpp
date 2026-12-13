// SPDX-License-Identifier: MIT
#include "dx_open_rt.hpp"

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <sys/file.h>
#include <system_error>
#include <unistd.h>

namespace dx {
namespace detail {
using Clock = std::chrono::steady_clock;
using Buffer = std::unique_ptr<float, decltype(&std::free)>;

Buffer allocate(uint32_t bytes) {
    void* p = nullptr;
    int rc = posix_memalign(&p, sysconf(_SC_PAGESIZE), bytes);
    if (rc) throw std::system_error(rc, std::generic_category(), "DMA allocation");
    std::memset(p, 0, bytes);
    return Buffer(static_cast<float*>(p), std::free);
}

struct Fd {
    int fd = ::open("/dev/dxrt0", O_RDWR | O_CLOEXEC);
    ~Fd() { if (fd >= 0) ::close(fd); }
    Fd() = default;
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
};

class Device {
    Fd handle;
    bool scheduled = false;
    uint32_t bound = 0;
public:
    abi::DeviceInfo info{};

    void send(abi::Command cmd, void* data, uint32_t size = 0, int sub = 0) {
        abi::Message message{cmd, sub, data, size};
        if (ioctl(handle.fd, abi::DXRT_IOCTL_MESSAGE, &message) < 0) {
            int error = errno;
            throw std::system_error(error, std::generic_category(),
                                    "DXRT command " + std::to_string(cmd));
        }
    }
    Device() {
        if (handle.fd < 0) throw std::system_error(errno, std::generic_category(), "/dev/dxrt0");
        if (flock(handle.fd, LOCK_EX | LOCK_NB))
            throw std::system_error(errno, std::generic_category(), "lock /dev/dxrt0");
        // IDENTIFY returns the firmware-sized mailbox payload. DeviceInfo
        // describes only its stable prefix, even with a zero request size.
        std::array<uint32_t, 1000> mailbox{};
        send(abi::identify, mailbox.data());
        std::memcpy(&info, mailbox.data(), sizeof info);
        if (info.type || (info.variant != 202 && info.variant != 200) || !info.num_dma_ch ||
            !info.mem_size || info.mem_size > (1ull << 32) ||
            info.mem_addr > UINT64_MAX - info.mem_size)
            throw std::runtime_error("expected DX-M1 accelerator with 32-bit device offsets");
    }
    void schedule() {
        send(abi::schedule, &bound, sizeof bound, abi::add);
        scheduled = true;
    }
    ~Device() {
        if (scheduled) {
            try { send(abi::schedule, &bound, sizeof bound, abi::remove); }
            catch (const std::exception& e) { std::cerr << "schedule cleanup: " << e.what() << '\n'; }
        }
        // Closing the descriptor releases all buffer registrations.
    }
    abi::Memory memory(void* data, uint32_t offset, uint32_t bytes) const {
        if (!data || !bytes || uint64_t(offset) + bytes > info.mem_size)
            throw std::runtime_error("invalid DMA range");
        return {reinterpret_cast<uintptr_t>(data), info.mem_addr, offset, bytes};
    }
    abi::Memory buffer(float* data, uint32_t offset, uint32_t bytes, abi::Direction dir) {
        auto mem = memory(data, offset, bytes);
        abi::Registration reg{mem.data, bytes, dir, 0};
        try {
            send(abi::register_buffer, &reg, sizeof reg);
        } catch (const std::system_error& error) {
            // WRITE_MEM and READ_MEM also support per-transfer page pinning.
            if (error.code().value() != ENOMEM && error.code().value() != EOPNOTSUPP)
                throw;
            std::cerr << "using per-transfer DMA mapping for " << bytes << " bytes\n";
        }
        return mem;
    }
    void transfer(abi::Command cmd, abi::Memory mem) {
        abi::Transfer transfer{mem, 0};
        send(cmd, &transfer);
    }
    void upload(v9::Container& file, v9::Blob blob, uint32_t offset) {
        auto staging = allocate(blob.size);
        file.read(blob, staging.get());
        transfer(abi::write_mem, memory(staging.get(), offset, blob.size));
    }
};

struct Layout {
    uint32_t cmd, weight, input, output;

    Layout(const Model& m, uint64_t capacity) {
        auto page = [](uint64_t n) { return (n + 4095) & ~4095ull; };
        const uint64_t code = page(m.rmap.size), weights = page(m.weight.size);
        // The traced allocator uses activation slot 5 after a reserved page.
        // OUTPUT includes scratch space. Only the exposed tensor prefix comes back.
        uint64_t slot = uint64_t(m.input_bytes) + m.output_arena;
        if (capacity % 4096 || 4096 + 6 * slot + code + weights > capacity)
            throw std::runtime_error("model layout exceeds device memory");
        weight = capacity - weights;
        cmd = weight - code;
        input = 4096 + 5 * slot;
        output = input + m.input_bytes;
    }
};
} // namespace detail

abi::DeviceInfo device_info() { return detail::Device().info; }

DmaResult dma_test() {
    constexpr uint32_t bytes = 4u << 20;
    auto src = detail::allocate(bytes), dst = detail::allocate(bytes);
    detail::Device device;
    if (device.info.mem_size < (64u << 20)) throw std::runtime_error("DMA window too small");
    uint32_t offset = device.info.mem_size - (64u << 20);
    auto out = device.buffer(src.get(), offset, bytes, abi::h2c);
    auto in = device.buffer(dst.get(), offset, bytes, abi::c2h);
    for (size_t i = 0; i < bytes / sizeof(float); ++i)
        src.get()[i] = float((i * 2654435761u) & 0xffffffu);
    auto start = detail::Clock::now();
    device.transfer(abi::write_mem, out);
    auto mid = detail::Clock::now();
    device.transfer(abi::read_mem, in);
    auto end = detail::Clock::now();
    if (std::memcmp(src.get(), dst.get(), bytes)) throw std::runtime_error("DMA mismatch");
    return {bytes / std::chrono::duration<double, std::nano>(mid - start).count(),
            bytes / std::chrono::duration<double, std::nano>(end - mid).count()};
}

struct Runtime::Impl {
    Model model;
    std::map<std::string, std::vector<float>> inputs, outputs;
    detail::Buffer in{nullptr, std::free}, out{nullptr, std::free};
    detail::Device device; // Must close before freeing pinned memory.
    abi::Request req{};
    bool pending = false;

    explicit Impl(v9::Container& file) : model(v9::parse(file)) {
        detail::Layout layout(model, device.info.mem_size);
        in = detail::allocate(model.input_bytes);
        out = detail::allocate(model.output_bytes);
        for (auto& t : model.inputs) inputs[t.name].resize(t.elements());
        for (auto& t : model.outputs) outputs[t.name].resize(t.elements());
        req.input = device.buffer(in.get(), layout.input, model.input_bytes, abi::h2c);
        req.output = device.buffer(out.get(), layout.output, model.output_bytes, abi::c2h);
        req.proc_id = ::getpid();
        req.model_cmds = model.commands;
        req.cmd_offset = layout.cmd;
        req.weight_offset = layout.weight;
        device.upload(file, model.rmap, layout.cmd);
        device.upload(file, model.weight, layout.weight);
        device.schedule();
    }

    abi::Response run() {
        if (pending) throw std::runtime_error("previous request incomplete");
        for (auto& t : model.inputs)
            t.pack(inputs.at(t.name), {in.get(), model.input_bytes / sizeof(float)});
        device.transfer(abi::write_mem, req.input);
        if (++req.req_id == 0) ++req.req_id;
        pending = true;
        device.send(abi::npu_run_req, &req);
        abi::Response response{}; // First word selects completion channel zero.
        device.send(abi::npu_run_resp_v2, &response);
        if (response.status || response.req_id != req.req_id || response.proc_id != req.proc_id ||
            response.dma_ch != 0)
            throw std::runtime_error("unexpected completion id=" + std::to_string(response.req_id)
                                     + " status=" + std::to_string(response.status));
        pending = false;
        device.transfer(abi::read_mem, req.output);
        for (auto& t : model.outputs)
            t.unpack({out.get(), model.output_bytes / sizeof(float)}, outputs.at(t.name));
        return response;
    }
};

Runtime::Runtime(const std::filesystem::path& path) {
    v9::Container file(path);
    impl = std::make_unique<Impl>(file);
}
Runtime::~Runtime() = default;
const Model& Runtime::model() const { return impl->model; }
std::span<float> Runtime::input(const std::string& name) { return impl->inputs.at(name); }
std::span<const float> Runtime::output(const std::string& name) const { return impl->outputs.at(name); }
abi::Response Runtime::run() { return impl->run(); }
} // namespace dx

#ifndef DX_OPEN_RT_NO_MAIN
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
        auto data = rt.input(t.name);
        if (fs::file_size(path) != data.size_bytes() ||
            !std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(data.data()),
                                                       data.size_bytes()))
            throw std::runtime_error("invalid input " + path.string());
    }
}

void save(const dx::Runtime& rt, const fs::path& dir, int frame) {
    for (auto& t : rt.model().outputs) {
        auto path = filename(dir, t, frame);
        auto data = rt.output(t.name);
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
    auto start = dx::detail::Clock::now();
    for (int k = 0; k < loops; ++k) us += rt.run().inf_time;
    double ms = std::chrono::duration<double, std::milli>(dx::detail::Clock::now() - start).count();
    std::cout << "warmup=" << warmup << " loops=" << loops << " mean_ms=" << ms / loops
              << " fps=" << loops * 1000.0 / ms << " device_ms=" << us / (loops * 1000.0) << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    std::cout << std::fixed << std::setprecision(4);
    std::string_view mode = argc > 1 ? argv[1] : "";
    if (mode == "--info" && argc == 2) {
        auto d = dx::device_info();
        std::cout << "DX-M1 type=" << d.type << " variant=" << d.variant
                  << " fw=" << d.fw_ver / 100 << '.' << d.fw_ver / 10 % 10 << '.' << d.fw_ver % 10
                  << " board=" << d.bd_type << " rev=" << d.bd_rev
                  << " base=0x" << std::hex << d.mem_addr << " size=0x" << d.mem_size << std::dec
                  << " dma_channels=" << d.num_dma_ch << " ddr_type=" << d.ddr_type
                  << " ddr_freq=" << d.ddr_freq << '\n';
    } else if (mode == "--dma-test" && argc == 2) {
        auto r = dx::dma_test();
        std::cout << "4 MiB bit-exact write_GB/s=" << r.write_gbps
                  << " read_GB/s=" << r.read_gbps << '\n';
    } else if (mode == "--run" && argc == 6) {
        int frames = count(argv[5]);
        dx::Runtime rt(argv[2]);
        fs::create_directories(argv[4]);
        for (int k = 0; k < frames; ++k) {
            load(rt, argv[3], k);
            rt.run();
            save(rt, argv[4], k);
        }
        std::cout << "frames=" << frames << '\n';
    } else if (mode == "--bench" && (argc == 4 || argc == 5)) {
        int loops = count(argv[3]);
        dx::Runtime rt(argv[2]);
        if (argc == 5) load(rt, argv[4], 0);
        bench(rt, loops);
    } else {
        std::cerr << "dx_open_rt --info | --dma-test | --run MODEL IN_DIR OUT_DIR FRAMES"
                     " | --bench MODEL LOOPS [IN_DIR]\n";
        return 2;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "dx_open_rt: " << e.what() << '\n';
    return 1;
}
#endif
