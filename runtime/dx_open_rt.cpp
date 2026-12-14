// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
#include "dx_open_rt.hpp"

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <fcntl.h>
#include <iostream>
#include <sys/file.h>
#include <sys/mman.h>
#include <system_error>
#include <unistd.h>
#include <variant>

namespace dx {
namespace {
using Clock = std::chrono::steady_clock;
using Buffer = std::unique_ptr<std::byte, decltype(&std::free)>;
constexpr uint64_t device_page = 4096;

Buffer allocate(uint32_t bytes) {
    const auto page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) throw std::runtime_error("cannot determine host page size");
    void* p = nullptr;
    const int rc = posix_memalign(&p, page_size, bytes);
    if (rc) throw std::system_error(rc, std::generic_category(), "DMA allocation");
    std::memset(p, 0, bytes);
    return Buffer(static_cast<std::byte*>(p), std::free);
}

struct Fd {
    int fd = ::open("/dev/dxrt0", O_RDWR | O_CLOEXEC);
    ~Fd() { if (fd >= 0) ::close(fd); }
    Fd() = default;
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
};

struct Mapping {
    std::byte* data = nullptr;
    size_t bytes = 0;
    Mapping() = default;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() { if (data) ::munmap(data, bytes); }
};

class Device {
    Fd handle;
    bool scheduled = false;
    uint32_t bound = 0;
public:
    abi::DeviceInfo info{};
    Mapping window;

    abi::Capabilities capabilities() const {
        abi::Capabilities caps{};
        if (ioctl(handle.fd, abi::DXRT_IOCTL_FAST_CAPS, &caps) < 0) {
            if (errno == EINVAL || errno == ENOTTY || errno == EOPNOTSUPP) return {};
            throw std::system_error(errno, std::generic_category(), "FAST_CAPS");
        }
        if (caps.version != abi::fast_version || caps.max_ops != abi::max_ops ||
            !caps.max_plans || caps.max_mapping < device_page ||
            caps.channels != info.num_dma_ch || sysconf(_SC_PAGESIZE) != device_page)
            return {};
        return caps;
    }

    bool map(size_t bytes) {
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, handle.fd, 0);
        if (p == MAP_FAILED) {
            if (errno == ENOMEM || errno == EOPNOTSUPP) return false;
            throw std::system_error(errno, std::generic_category(), "map DMA window");
        }
        window.data = static_cast<std::byte*>(p);
        window.bytes = bytes;
        return true;
    }

    void install(const abi::Plan& plan) {
        if (ioctl(handle.fd, abi::DXRT_IOCTL_FAST_PLAN, &plan) < 0)
            throw std::system_error(errno, std::generic_category(), "FAST_PLAN");
    }

    void execute(uint32_t slot, bool batch) {
        const auto cmd = batch ? abi::DXRT_IOCTL_EXEC_BATCH : abi::DXRT_IOCTL_EXEC_SYNC;
        if (ioctl(handle.fd, cmd, static_cast<unsigned long>(slot)) < 0)
            throw std::system_error(errno, std::generic_category(), batch ? "EXEC_BATCH" : "EXEC_SYNC");
    }

    abi::Response result(size_t index) const {
        abi::Response r{};
        std::memcpy(&r, window.data + index * sizeof r, sizeof r);
        if (r.status || !r.req_id || r.proc_id != uint32_t(getpid()) || r.dma_ch < 0 || uint32_t(r.dma_ch) >= info.num_dma_ch)
            throw std::runtime_error("invalid v3 completion");
        return r;
    }

    void send(abi::Command cmd, void* data, uint32_t size = 0, int sub = 0) {
        abi::Message message{cmd, sub, data, size};
        if (ioctl(handle.fd, abi::DXRT_IOCTL_MESSAGE, &message) < 0) {
            const int error = errno;
            throw std::system_error(error, std::generic_category(),
                                    "DXRT command " + std::to_string(cmd));
        }
    }

    Device() {
        if (handle.fd < 0) throw std::system_error(errno, std::generic_category(), "/dev/dxrt0");
        if (flock(handle.fd, LOCK_EX | LOCK_NB))
            throw std::system_error(errno, std::generic_category(), "lock /dev/dxrt0");
        // IDENTIFY writes a mailbox payload. DeviceInfo describes its stable prefix.
        std::array<uint32_t, 1000> mailbox{};
        send(abi::identify, mailbox.data());
        std::memcpy(&info, mailbox.data(), sizeof info);
        if (info.type || (info.variant != 202 && info.variant != 200) || !info.num_dma_ch ||
            !info.mem_size || info.mem_size > (1ull << 32) || info.mem_size % device_page ||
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
        // Closing the descriptor releases the registered buffers.
    }

    abi::Memory memory(void* data, uint32_t offset, uint32_t bytes) const {
        if (!data || !bytes || uint64_t(offset) + bytes > info.mem_size)
            throw std::runtime_error("invalid DMA range");
        return {reinterpret_cast<uintptr_t>(data), info.mem_addr, offset, bytes};
    }

    bool pin(void* data, uint32_t bytes, abi::Direction dir) {
        abi::Registration reg{reinterpret_cast<uintptr_t>(data), bytes, dir, 0};
        try {
            send(abi::register_buffer, &reg, sizeof reg);
            return true;
        } catch (const std::system_error& error) {
            if (error.code().value() != ENOMEM && error.code().value() != EOPNOTSUPP)
                throw;
            std::cerr << "using per-transfer DMA mapping for " << bytes << " bytes\n";
            return false;
        }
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

struct ResidentGraph {
    Model model;
    abi::Request request{};
};

std::vector<v9::Container> open_models(std::span<const std::filesystem::path> paths) {
    if (paths.empty()) throw std::invalid_argument("a session needs at least one graph");
    std::vector<v9::Container> files;
    files.reserve(paths.size());
    for (const auto& path : paths) files.emplace_back(path);
    return files;
}

std::vector<ResidentGraph> parse_models(std::vector<v9::Container>& files) {
    std::vector<ResidentGraph> graphs;
    graphs.reserve(files.size());
    for (auto& file : files) graphs.push_back({v9::parse(file)});
    return graphs;
}

uint64_t align_page(uint64_t bytes) {
    return (bytes + device_page - 1) / device_page * device_page;
}

using HostData = std::variant<std::vector<float>, std::vector<std::byte>>;

HostData host_data(const Tensor& t) {
    if (t.dtype == DType::f32) return std::vector<float>(t.elements());
    return std::vector<std::byte>(t.logical_bytes());
}
} // namespace

abi::DeviceInfo device_info() { return Device().info; }
abi::Capabilities driver_capabilities() { return Device().capabilities(); }

Model inspect(const std::filesystem::path& path) {
    v9::Container file(path);
    return v9::parse(file);
}

DmaResult dma_test() {
    constexpr uint32_t bytes = 4u << 20;
    auto src = allocate(bytes), dst = allocate(bytes);
    Device device;
    if (device.info.mem_size < (64u << 20)) throw std::runtime_error("DMA window too small");
    const uint32_t offset = device.info.mem_size - (64u << 20);
    device.pin(src.get(), bytes, abi::h2c);
    device.pin(dst.get(), bytes, abi::c2h);
    for (size_t i = 0; i < bytes; ++i) src.get()[i] = std::byte((i * 157u + i / 64) & 255);
    const auto start = Clock::now();
    device.transfer(abi::write_mem, device.memory(src.get(), offset, bytes));
    const auto mid = Clock::now();
    device.transfer(abi::read_mem, device.memory(dst.get(), offset, bytes));
    const auto end = Clock::now();
    if (std::memcmp(src.get(), dst.get(), bytes)) throw std::runtime_error("DMA mismatch");
    return {bytes / std::chrono::duration<double, std::nano>(mid - start).count(),
            bytes / std::chrono::duration<double, std::nano>(end - mid).count()};
}

struct Session::Impl {
    std::vector<ResidentGraph> graphs;
    std::map<uint32_t, Buffer> inputs, outputs;
    Device device; // Close the descriptor before freeing the pinned memory.
    const Submission submission;
    uint64_t used = 0;
    size_t pinned = 0;
    uint32_t serial = 0;
    bool pending = false;

    uint32_t spin = 0, batch_capacity = 0;
    size_t batch_first = 0, batch_count = 0;
    uint64_t available = 0;

    abi::FastGraph descriptor(size_t index) const {
        const auto& [m, r] = graphs.at(index);
        return {r.cmd_offset, m.commands, r.weight_offset, m.weight.size, m.output_bytes, m.output_arena};
    }

    Impl(std::vector<v9::Container> files, Submission mode, uint32_t spin_us)
        : graphs(parse_models(files)), submission(mode) {
        const auto caps = mode == Submission::combined || mode == Submission::split
            ? abi::Capabilities{} : device.capabilities();
        bool fast = caps.version && graphs.size() <= caps.max_plans;
        if (fast && spin_us > caps.max_spin_us) throw std::invalid_argument("spin budget too large");
        uint64_t arena = 0, payload = 0;
        for (const auto& g : graphs) {
            arena = std::max(arena, uint64_t(g.model.input_bytes) + g.model.output_arena);
            payload = std::max(payload, uint64_t(g.model.input_bytes) + g.model.output_bytes);
        }
        const uint64_t activation_end = device_page + align_page(arena);
        uint64_t top = device.info.mem_size;
        for (auto& g : graphs) {
            const auto weights = align_page(g.model.weight.size);
            const auto commands = align_page(g.model.rmap.size);
            if (top < activation_end + weights + commands)
                throw std::runtime_error("resident graphs exceed device memory");
            top -= weights;
            g.request.weight_offset = top;
            top -= commands;
            g.request.cmd_offset = top;
        }
        available = top - device_page;
        used = activation_end + device.info.mem_size - top;
        if (mode == Submission::fast && !fast)
            throw std::runtime_error("v3 driver required");
        bool coherent = fast && payload + device_page <= caps.max_mapping;
        if (!coherent) fast = prepare_buffers() && fast;
        for (size_t i = 0; i < graphs.size(); ++i) {
            auto& [model, request] = graphs[i];
            request.proc_id = ::getpid();
            request.model_cmds = model.commands;
            device.upload(files[i], model.rmap, request.cmd_offset);
            device.upload(files[i], model.weight, request.weight_offset);
        }
        device.schedule();
        if (fast) {
            const size_t bytes = !coherent ? device_page :
                graphs.size() > 1 ? caps.max_mapping : align_page(device_page + payload);
            if (!device.map(bytes)) {
                if (coherent) prepare_buffers();
                fast = false;
            }
        }
        if (!fast) {
            if (mode == Submission::fast) throw std::runtime_error("v3 DMA resources unavailable");
            return;
        }
        spin = spin_us;
        if (coherent && graphs.size() < caps.max_plans && caps.channels == 3 && graphs.size() > 1) {
            batch_capacity = caps.max_ops;
            // Reserve a disjoint region below the first command blob. The mapping
            // holds a result page followed by the activation arena.
            available = std::min<uint64_t>(available, device.window.bytes - device_page);
            used += std::max(activation_end, device_page + available) - activation_end;
        }
        for (size_t i = 0; i < graphs.size(); ++i) {
            auto& [model, r] = graphs[i];
            abi::Plan plan{};
            plan.slot = i;
            plan.count = 1;
            plan.spin_us = spin;
            plan.input_offset = device_page;
            plan.input_bytes = model.input_bytes;
            plan.graph[0] = descriptor(i);
            if (coherent) {
                auto* base = device.window.data + device_page;
                r.input = device.memory(base, device_page, model.input_bytes);
                r.output = device.memory(base + model.input_bytes, device_page + model.input_bytes,
                                         model.output_bytes);
            } else {
                plan.input_va = r.input.data;
                plan.output_va = r.output.data;
            }
            device.install(plan);
        }
    }

    bool prepare_buffers() {
        for (auto& [model, r] : graphs) {
            r.input = buffer(inputs, device_page, model.input_bytes, abi::h2c);
            r.output = buffer(outputs, device_page + model.input_bytes, model.output_bytes, abi::c2h);
        }
        return pinned == inputs.size() + outputs.size();
    }

    abi::Memory buffer(std::map<uint32_t, Buffer>& pool, uint32_t offset,
                       uint32_t bytes, abi::Direction direction) {
        auto it = pool.find(bytes);
        if (it == pool.end()) {
            it = pool.emplace(bytes, allocate(bytes)).first;
            pinned += device.pin(it->second.get(), bytes, direction);
        }
        return device.memory(it->second.get(), offset, bytes);
    }

    abi::Response run(size_t index, std::span<const Input> in, std::span<const Output> out) {
        if (pending) throw std::runtime_error("previous request incomplete");
        auto& [model, request] = graphs.at(index);
        if (model.inputs.size() != in.size() || model.outputs.size() != out.size())
            throw std::invalid_argument("graph input or output count mismatch");
        for (size_t i = 0; i < out.size(); ++i)
            if (out[i].size() != model.outputs[i].logical_bytes())
                throw std::invalid_argument("output size mismatch: " + model.outputs[i].name);

        auto dma_in = Output(reinterpret_cast<std::byte*>(request.input.data), request.input.size);
        auto dma_out = Input(reinterpret_cast<const std::byte*>(request.output.data), request.output.size);
        for (size_t i = 0; i < in.size(); ++i) model.inputs[i].pack(in[i], dma_in);
        if (++serial == 0) ++serial;
        request.req_id = serial;
        pending = true;
        abi::Response response{};
        if (device.window.data) {
            device.execute(index, false);
            response = device.result(0);
        } else {
            if (submission == Submission::split) {
                device.transfer(abi::write_mem, request.input);
                device.send(abi::npu_run_req, &request, sizeof request);
            } else {
                // WRITE_INPUT_DMA_CH0 performs the input transfer and submits the request.
                device.send(abi::write_input_dma_ch0, &request, sizeof request);
            }
            // The first word selects channel zero. The ioctl then replaces it with the response.
            device.send(abi::read_output_dma_ch0, &response, sizeof response);
            if (response.status || response.req_id != request.req_id || response.proc_id != request.proc_id ||
                response.dma_ch != 0)
                throw std::runtime_error("unexpected completion id=" + std::to_string(response.req_id) +
                                         " status=" + std::to_string(response.status));
        }
        pending = false;
        for (size_t i = 0; i < out.size(); ++i) model.outputs[i].unpack(dma_out, out[i]);
        return response;
    }
};

Session::Session(std::span<const std::filesystem::path> graphs, Submission submission, uint32_t spin_us)
    : impl(std::make_unique<Impl>(open_models(graphs), submission, spin_us)) {}
Session::~Session() = default;
const Model& Session::model(size_t graph) const { return impl->graphs.at(graph).model; }
Residency Session::residency() const {
    return {impl->graphs.size(), impl->used, impl->inputs.size() + impl->outputs.size(), impl->pinned,
            impl->device.window.bytes, impl->spin, impl->batch_capacity};
}
abi::Response Session::run(size_t graph, std::span<const Input> in, std::span<const Output> out) {
    return impl->run(graph, in, out);
}
abi::Response Session::run_f32(size_t graph, std::span<const float> in, std::span<float> out) {
    const auto& m = model(graph);
    if (m.inputs.size() != 1 || m.outputs.size() != 1 || m.inputs[0].dtype != DType::f32 ||
        m.outputs[0].dtype != DType::f32)
        throw std::invalid_argument("run_f32 expects one FP32 input and output");
    return run(graph, std::array{std::as_bytes(in)}, std::array{std::as_writable_bytes(out)});
}

uint64_t Session::run_shared_f32(size_t first, size_t count, std::span<const float> input,
                                 std::span<float> output) {
    auto& s = *impl;
    if (s.pending) throw std::runtime_error("previous request incomplete");
    if (!count || first >= s.graphs.size() || count > s.graphs.size() - first)
        throw std::out_of_range("invalid graph range");
    const auto& initial = model(first);
    size_t remaining = output.size();
    uint64_t required = initial.input_bytes;
    for (size_t i = 0; i < count; ++i) {
        const auto& m = model(first + i);
        if (m.inputs.size() != 1 || m.outputs.size() != 1 || m.inputs[0].dtype != DType::f32 ||
            m.outputs[0].dtype != DType::f32 || m.inputs[0].elements() != input.size() ||
            m.outputs[0].elements() > remaining || m.input_bytes != initial.input_bytes ||
            m.inputs[0].shape != initial.inputs[0].shape || m.inputs[0].offset != initial.inputs[0].offset ||
            m.inputs[0].transpose != initial.inputs[0].transpose ||
            m.inputs[0].stride != initial.inputs[0].stride || m.inputs[0].bytes != initial.inputs[0].bytes)
            throw std::invalid_argument("incompatible shared FP32 tensors");
        remaining -= m.outputs[0].elements();
        required += m.output_arena;
    }
    if (remaining) throw std::invalid_argument("wrong concatenated output size");
    uint64_t us = 0;
    if (count == 1 || count > s.batch_capacity || required > s.available ||
        required + device_page > s.device.window.bytes) {
        for (size_t i = 0; i < count; ++i) {
            auto n = model(first + i).outputs.front().elements();
            us += run_f32(first + i, input, output.first(n)).inf_time;
            output = output.subspan(n);
        }
        return us;
    }
    const uint32_t slot = s.graphs.size();
    if (s.batch_first != first || s.batch_count != count) {
        abi::Plan plan{};
        plan.slot = slot;
        plan.count = count;
        plan.spin_us = s.spin;
        plan.input_offset = device_page;
        plan.input_bytes = initial.input_bytes;
        for (size_t i = 0; i < count; ++i) plan.graph[i] = s.descriptor(first + i);
        s.device.install(plan);
        s.batch_first = first;
        s.batch_count = count;
    }
    auto* base = s.device.window.data + device_page;
    initial.inputs[0].pack(std::as_bytes(input), Output(base, initial.input_bytes));
    s.pending = true;
    s.device.execute(slot, true);
    auto* src = base + initial.input_bytes;
    for (size_t i = 0; i < count; ++i) {
        const auto& m = model(first + i);
        us += s.device.result(i).inf_time;
        auto n = m.outputs[0].elements();
        m.outputs[0].unpack(Input(src, m.output_bytes), std::as_writable_bytes(output.first(n)));
        output = output.subspan(n);
        src += m.output_arena;
    }
    s.pending = false;
    return us;
}

struct Runtime::Impl {
    Session session;
    std::map<std::string, HostData> inputs, outputs;
    std::vector<Input> input_views;
    std::vector<Output> output_views;

    Impl(const std::filesystem::path& path, Submission mode, uint32_t spin_us)
        : session(std::span{&path, 1u}, mode, spin_us) {
        const auto& m = session.model(0);
        for (const auto& t : m.inputs) {
            auto& data = inputs.emplace(t.name, host_data(t)).first->second;
            input_views.push_back(std::visit([](auto& v) { return std::as_bytes(std::span{v}); }, data));
        }
        for (const auto& t : m.outputs) {
            auto& data = outputs.emplace(t.name, host_data(t)).first->second;
            output_views.push_back(std::visit([](auto& v) { return std::as_writable_bytes(std::span{v}); }, data));
        }
    }
};

Runtime::Runtime(const std::filesystem::path& path, Submission mode, uint32_t spin_us)
    : impl(std::make_unique<Impl>(path, mode, spin_us)) {}
Runtime::~Runtime() = default;
const Model& Runtime::model() const { return impl->session.model(0); }
Residency Runtime::residency() const { return impl->session.residency(); }
Output Runtime::input_data(const std::string& name) {
    return std::visit([](auto& v) { return std::as_writable_bytes(std::span{v}); }, impl->inputs.at(name));
}
Input Runtime::output_data(const std::string& name) const {
    return std::visit([](const auto& v) { return std::as_bytes(std::span{v}); }, impl->outputs.at(name));
}
std::span<float> Runtime::input(const std::string& name) {
    return std::get<std::vector<float>>(impl->inputs.at(name));
}
std::span<const float> Runtime::output(const std::string& name) const {
    return std::get<std::vector<float>>(impl->outputs.at(name));
}
abi::Response Runtime::run() { return impl->session.run(0, impl->input_views, impl->output_views); }
} // namespace dx
