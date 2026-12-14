// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//
// Per-call dispatch latency probe for the DX-M1 fast ABI. Loads graphs
// resident, then runs them back to back through EXEC_SYNC and reports wall
// time, firmware time and (with dxrt_driver fast_trace=1) the per-phase trace.
// Outputs are hashed so two driver settings can be compared byte for byte.
//
//   g++ -std=c++20 -O2 -o dispatch_bench tools/dispatch_bench.cpp
//   ./dispatch_bench --iters 300 --spin-us 2000 [--gap-us 100] graph.dxnn...
#include "../runtime/dx_uapi.hpp"
#include "../runtime/dxnn_v9.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace abi = dx::abi;
namespace {
constexpr uint64_t page = 4096;
uint64_t align_page(uint64_t v) { return (v + page - 1) / page * page; }

uint64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + ts.tv_nsec;
}

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error(what + ": " + std::strerror(errno));
}

constexpr size_t trace_offset = abi::fast_trace_offset, trace_slots = abi::fast_trace_slots,
                 raw_slot = abi::trace_cpu;

struct Graph {
    std::string path;
    dx::Model model;
    uint32_t cmd_offset = 0, weight_offset = 0;
    std::vector<double> wall, fw, over;
    std::vector<std::array<int64_t, trace_slots>> trace;
};

struct Device {
    int fd = -1;
    abi::DeviceInfo info{};
    abi::Capabilities caps{};
    std::byte* window = nullptr;
    size_t window_bytes = 0;
    std::vector<uint32_t> bounds; // scheduler bindings to remove on close

    void send(abi::Command cmd, void* data, uint32_t size = 0, int sub = 0) {
        abi::Message m{cmd, sub, data, size};
        if (ioctl(fd, abi::DXRT_IOCTL_MESSAGE, &m) < 0) fail("DXRT command " + std::to_string(cmd));
    }
    Device() {
        fd = ::open("/dev/dxrt0", O_RDWR | O_CLOEXEC);
        if (fd < 0) fail("/dev/dxrt0");
        if (flock(fd, LOCK_EX | LOCK_NB)) fail("lock /dev/dxrt0");
        std::array<uint32_t, 1000> mailbox{};
        send(abi::identify, mailbox.data());
        std::memcpy(&info, mailbox.data(), sizeof info);
        if (info.type || !info.num_dma_ch || !info.mem_size || info.mem_size > (1ull << 32))
            throw std::runtime_error("unexpected device");
        if (ioctl(fd, abi::DXRT_IOCTL_FAST_CAPS, &caps) < 0) fail("FAST_CAPS");
        if (caps.version < 3) throw std::runtime_error("fast ABI 3 required");
    }
    ~Device() {
        if (window) munmap(window, window_bytes);
        for (auto b : bounds) {
            abi::Message m{abi::schedule, abi::remove, &b, sizeof b};
            ioctl(fd, abi::DXRT_IOCTL_MESSAGE, &m);
        }
        ::close(fd);
    }
    void upload(dx::v9::Container& file, dx::v9::Blob blob, uint32_t offset) {
        void* p = nullptr;
        if (posix_memalign(&p, page, blob.size)) throw std::bad_alloc();
        file.read(blob, p);
        abi::Transfer t{{reinterpret_cast<uintptr_t>(p), info.mem_addr, offset, blob.size}, 0};
        send(abi::write_mem, &t);
        std::free(p);
    }
};

double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(q * (v.size() - 1) + 0.5))];
}

uint64_t fnv(const std::byte* p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) { h ^= uint8_t(p[i]); h *= 0x100000001b3ull; }
    return h;
}

// Printed names for abi::TraceSlot (times relative to slot 1 = ioctl entry).
const char* const trace_names[trace_slots] = {
    "magic", "entry", "h2d_prep", "h2d_bell", "h2d_isr", "h2d_cb", "h2d_seen", "h2d_exit",
    "sub_start", "sub_full", "sub_lockbell", "sub_locked", "sub_enq", "sub_unlock", "sub_irqdone",
    "resp_isr", "resp_read", "reap_seen", "d2h_prep", "d2h_bell", "d2h_isr", "d2h_cb",
    "d2h_seen", "d2h_exit", "exit", "x25", "x26", "x27", "x28", "x29", "cpu", "resp_cpu",
    "h2d_cpu", "d2h_cpu", "bar_ns", "opts", "polls", "x37", "x38", "x39"};
} // namespace

int main(int argc, char** argv) try {
    int iters = 200, warm = 20, cpu = -1, bound = -1;
    uint32_t spin = 250, gap_us = 0;
    bool quiet = false;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { if (++i >= argc) throw std::invalid_argument(a + " needs a value"); return std::string(argv[i]); };
        if (a == "--iters") iters = std::stoi(next());
        else if (a == "--warm") warm = std::stoi(next());
        else if (a == "--spin-us") spin = std::stoul(next());
        else if (a == "--cpu") cpu = std::stoi(next());
        else if (a == "--bound") bound = std::stoi(next());
        else if (a == "--gap-us") gap_us = std::stoul(next());
        else if (a == "--quiet") quiet = true;
        else paths.push_back(a);
    }
    if (paths.empty()) throw std::invalid_argument("usage: dispatch_bench [--iters N] [--spin-us N] [--cpu N] graph.dxnn...");
    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        if (sched_setaffinity(0, sizeof set, &set)) fail("sched_setaffinity");
    }
    Device dev;
    std::vector<Graph> graphs(paths.size());
    uint64_t top = dev.info.mem_size, payload = 0, arena = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        auto& g = graphs[i];
        g.path = paths[i];
        dx::v9::Container file(g.path);
        g.model = dx::v9::parse(file);
        top -= align_page(g.model.weight.size);
        g.weight_offset = top;
        top -= align_page(g.model.rmap.size);
        g.cmd_offset = top;
        dev.upload(file, g.model.rmap, g.cmd_offset);
        dev.upload(file, g.model.weight, g.weight_offset);
        payload = std::max<uint64_t>(payload, g.model.input_bytes + g.model.output_bytes);
        arena = std::max<uint64_t>(arena, g.model.input_bytes + g.model.output_arena);
    }
    if (top < page + align_page(arena)) throw std::runtime_error("graphs exceed device memory");
    uint32_t normal = 0;
    dev.send(abi::schedule, &normal, sizeof normal, abi::add);
    dev.bounds.push_back(normal);
    // Optional extra scheduler binding for the driver's fast_bound experiment.
    if (bound > 0) {
        uint32_t b = bound;
        dev.send(abi::schedule, &b, sizeof b, abi::add);
        dev.bounds.push_back(b);
    }
    dev.window_bytes = align_page(page + payload);
    void* w = mmap(nullptr, dev.window_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, dev.fd, 0);
    if (w == MAP_FAILED) fail("mmap");
    dev.window = static_cast<std::byte*>(w);
    for (size_t i = 0; i < graphs.size(); ++i) {
        const auto& m = graphs[i].model;
        abi::Plan plan{};
        plan.slot = i;
        plan.count = 1;
        plan.spin_us = spin;
        plan.input_offset = page;
        plan.input_bytes = m.input_bytes;
        plan.graph[0] = {graphs[i].cmd_offset, m.commands, graphs[i].weight_offset, m.weight.size,
                         m.output_bytes, m.output_arena};
        if (ioctl(dev.fd, abi::DXRT_IOCTL_FAST_PLAN, &plan) < 0) fail("FAST_PLAN");
    }
    uint64_t hash = 0xcbf29ce484222325ull;
    auto* in = dev.window + page;
    auto* trace = reinterpret_cast<const uint64_t*>(dev.window + trace_offset);
    for (int it = -warm; it < iters; ++it) {
        for (size_t i = 0; i < graphs.size(); ++i) {
            auto& g = graphs[i];
            // Deterministic small FP32 values in the packed input arena.
            auto* f = reinterpret_cast<float*>(in);
            const size_t n = g.model.input_bytes / 4;
            const unsigned seed = unsigned(it + warm) * 131u + unsigned(i) * 7u;
            for (size_t k = 0; k < n; ++k) f[k] = float(int((k * 7 + seed) % 31) - 15) / 31.f;
            // Optional busy gap emulating host math between dependent graphs.
            if (gap_us) {
                const uint64_t until = now_ns() + uint64_t(gap_us) * 1000;
                while (now_ns() < until) {}
            }
            const uint64_t t0 = now_ns();
            if (ioctl(dev.fd, abi::DXRT_IOCTL_EXEC_SYNC, static_cast<unsigned long>(i)) < 0)
                fail("EXEC_SYNC " + g.path);
            const uint64_t t1 = now_ns();
            abi::Response r{};
            std::memcpy(&r, dev.window, sizeof r);
            if (r.status || !r.req_id) throw std::runtime_error("bad completion");
            hash = fnv(in + g.model.input_bytes, g.model.output_bytes, hash);
            if (it < 0) continue;
            const double wall = (t1 - t0) / 1e3;
            g.wall.push_back(wall);
            g.fw.push_back(r.inf_time);
            g.over.push_back(wall - r.inf_time);
            if (trace[0] == abi::fast_trace_magic) {
                std::array<int64_t, trace_slots> d{};
                for (size_t s = 2; s < trace_slots; ++s)
                    d[s] = !trace[s] ? -1 : s >= raw_slot ? int64_t(trace[s]) : int64_t(trace[s] - trace[1]);
                g.trace.push_back(d);
            }
        }
    }
    double sum_over = 0;
    for (auto& g : graphs) {
        const auto name = g.path.substr(g.path.find_last_of('/') + 1);
        std::printf("graph=%s cmds=%u in=%u out=%u n=%zu wall_med=%.2f fw_med=%.1f over_med=%.2f over_p10=%.2f over_p90=%.2f\n",
                    name.c_str(), g.model.commands, g.model.input_bytes, g.model.output_bytes, g.wall.size(),
                    pct(g.wall, .5), pct(g.fw, .5), pct(g.over, .5), pct(g.over, .1), pct(g.over, .9));
        sum_over += pct(g.over, .5);
        if (!g.trace.empty() && !quiet) {
            std::printf("  trace(us from entry, median):");
            for (size_t s = 2; s < trace_slots; ++s) {
                std::vector<double> v;
                for (auto& d : g.trace) if (d[s] >= 0) v.push_back(s >= raw_slot ? d[s] : d[s] / 1e3);
                if (v.size() * 2 > g.trace.size())
                    std::printf(s >= raw_slot ? " %s=%.0f" : " %s=%.2f", trace_names[s], pct(v, .5));
            }
            std::printf("\n");
        }
    }
    std::printf("mean_over_med=%.2f spin=%u gap=%u hash=%016" PRIx64 "\n", sum_over / graphs.size(), spin, gap_us, hash);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "dispatch_bench: %s\n", e.what());
    return 1;
}
