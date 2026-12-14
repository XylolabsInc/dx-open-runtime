// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//
// Per-call dispatch latency probe for the DX-M1 fast ABI. Loads graphs
// resident, then runs them back to back through EXEC_SYNC and reports wall
// time, firmware time and (with dxrt_driver fast_trace=1) the per-phase trace.
// --async runs the same input synchronously, then compares every output
// byte after SUBMIT, independent host work and WAIT. --teardown uses two
// private child sessions before opening the timed session.
// --window-4m and --sg require fast_trace=1 to prove both DMA paths;
// --sg also needs fast_opt bit 9.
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
#include <cstdlib>
#include <memory>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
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

// --huge: back registered buffers with transparent huge pages (each rounded
// up to 2 MiB), so a polled SG list stays within fast_sg_max_blocks without
// an IOMMU that merges the mapping.
bool huge_pins = false;
constexpr uint64_t huge = 2u << 20;

constexpr size_t trace_offset = abi::fast_trace_offset, trace_slots = abi::fast_trace_slots,
                 raw_slot = abi::trace_cpu;

struct Graph {
    std::string path;
    dx::Model model;
    uint32_t cmd_offset = 0, weight_offset = 0;
    std::vector<double> wall, fw, over, submit, work, wait;
    std::byte *input = nullptr, *output = nullptr;
    uint32_t output_bytes = 0;
    std::vector<std::byte> reference;
    std::vector<std::array<int64_t, trace_slots>> trace;
};

struct Device {
    int fd = -1;
    abi::DeviceInfo info{};
    abi::Capabilities caps{};
    abi::CapabilitiesV2 ext{};
    std::vector<std::unique_ptr<std::byte, decltype(&std::free)>> buffers;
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
        if (caps.version != 3 || caps.max_ops != abi::max_ops || sysconf(_SC_PAGESIZE) != long(page))
            throw std::runtime_error("fast ABI 3 and 4 KiB pages required");
        if (ioctl(fd, abi::DXRT_IOCTL_FAST_CAPS_V2, &ext) < 0 &&
            errno != ENOTTY && errno != EINVAL && errno != EOPNOTSUPP)
            fail("FAST_CAPS_V2");
    }
    std::byte* pin(uint32_t bytes, abi::Direction dir) {
        void* ptr = nullptr;
        const bool thp = huge_pins;
        const uint64_t span = thp ? (uint64_t(bytes) + huge - 1) / huge * huge : bytes;
        if (posix_memalign(&ptr, thp ? huge : page, span)) throw std::bad_alloc();
        buffers.emplace_back(static_cast<std::byte*>(ptr), std::free);
        if (thp && madvise(ptr, span, MADV_HUGEPAGE)) fail("madvise");
        std::memset(ptr, 0, bytes);
        abi::Registration reg{reinterpret_cast<uintptr_t>(ptr), bytes, dir, 0};
        abi::Message msg{abi::register_buffer, 0, &reg, sizeof reg};
        if (ioctl(fd, abi::DXRT_IOCTL_MESSAGE, &msg) < 0) {
            int error = errno;
            rlimit limit{};
            getrlimit(RLIMIT_MEMLOCK, &limit);
            errno = error;
            fail("register " + std::to_string(bytes) + " bytes, RLIMIT_MEMLOCK=" +
                 std::to_string(limit.rlim_cur));
        }
        return static_cast<std::byte*>(ptr);
    }
    void exec(unsigned long cmd, unsigned long slot) const {
        if (ioctl(fd, cmd, slot) < 0) fail("execution ioctl " + std::to_string(cmd));
    }
    uint64_t check_results(uint32_t count) const {
        uint64_t us = 0;
        for (uint32_t i = 0; i < count; ++i) {
            abi::Response r{};
            std::memcpy(&r, window + i * sizeof r, sizeof r);
            if (r.status || !r.req_id || r.proc_id != uint32_t(getpid()) ||
                r.dma_ch < 0 || uint32_t(r.dma_ch) >= info.num_dma_ch || r.model_type)
                throw std::runtime_error("bad completion");
            us += r.inf_time;
        }
        return us;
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
        std::unique_ptr<void, decltype(&std::free)> staging(p, std::free);
        file.read(blob, p);
        abi::Transfer t{{reinterpret_cast<uintptr_t>(p), info.mem_addr, offset, blob.size}, 0};
        send(abi::write_mem, &t);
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
    "h2d_cpu", "d2h_cpu", "bar_ns", "opts", "polls", "h2d_blocks", "d2h_blocks", "x39"};

constexpr uint64_t four_mib = 4u << 20;

struct Options {
    uint32_t spin = 250, batch = 1, host_us = 0;
    bool window4 = false, sg = false, async = false, teardown = false;
};

void load(Device& dev, std::vector<Graph>& graphs, const std::vector<std::string>& paths,
          const Options& opt, int bound) {
    if (paths.size() > dev.caps.max_plans || opt.spin > dev.caps.max_spin_us ||
        !opt.batch || opt.batch > dev.caps.max_ops)
        throw std::invalid_argument("plan, batch or spin limit");
    if ((opt.async || opt.teardown) && (dev.ext.version != abi::extension_version ||
                                       !(dev.ext.features & abi::feature_async)))
        throw std::runtime_error("async support required");
    const uint64_t max_map = dev.ext.max_mapping ? std::max<uint64_t>(dev.caps.max_mapping, dev.ext.max_mapping) : dev.caps.max_mapping;
    if (opt.window4 && max_map < four_mib)
        throw std::runtime_error("4 MiB window unavailable");
    uint64_t top = dev.info.mem_size, mapped = opt.window4 ? four_mib : page;
    for (size_t i = 0; i < paths.size(); ++i) {
        auto& g = graphs[i];
        g.path = paths[i];
        dx::v9::Container file(g.path);
        g.model = dx::v9::parse(file);
        const auto& m = g.model;
        const uint64_t outputs = uint64_t(opt.batch - 1) * m.output_arena + m.output_bytes;
        const uint64_t arena = uint64_t(m.input_bytes) + uint64_t(opt.batch) * m.output_arena;
        const uint64_t blobs = align_page(m.weight.size) + align_page(m.rmap.size);
        if (page + align_page(arena) + blobs > top)
            throw std::runtime_error("graphs exceed device memory");
        g.output_bytes = outputs;
        const auto size = align_page(page + m.input_bytes + outputs);
        if (opt.window4 && size > four_mib) throw std::runtime_error("graph exceeds 4 MiB window");
        if (opt.sg && !(dev.ext.features & abi::feature_sg))
            throw std::runtime_error("--sg needs polled SG (dxrt_driver fast_opt bit 9, 0x200)");
        if (opt.sg && (std::max(m.input_bytes, g.output_bytes) <= four_mib ||
            std::max(m.input_bytes, g.output_bytes) > dev.ext.max_sg_bytes))
            throw std::runtime_error("--sg needs a transfer over 4 MiB and at most 32 MiB");
        if (size > max_map || opt.sg) {
            g.input = dev.pin(m.input_bytes, abi::h2c);
            g.output = dev.pin(g.output_bytes, abi::c2h);
        } else {
            mapped = std::max(mapped, size);
        }
        top -= align_page(m.weight.size);
        g.weight_offset = top;
        top -= align_page(m.rmap.size);
        g.cmd_offset = top;
        if (opt.async) g.reference.resize(g.output_bytes);
    }
    // Check every arena against the lowest command blob before uploading.
    for (const auto& g : graphs)
        if (page + g.model.input_bytes + uint64_t(opt.batch) * g.model.output_arena > top)
            throw std::runtime_error("activation arena overlaps weights or commands");
    for (auto& g : graphs) {
        dx::v9::Container file(g.path);
        dev.upload(file, g.model.rmap, g.cmd_offset);
        dev.upload(file, g.model.weight, g.weight_offset);
    }
    uint32_t normal = 0;
    dev.send(abi::schedule, &normal, sizeof normal, abi::add);
    dev.bounds.push_back(normal);
    if (bound > 0) {
        uint32_t b = bound;
        dev.send(abi::schedule, &b, sizeof b, abi::add);
        dev.bounds.push_back(b);
    }
    dev.window_bytes = mapped;
    void* w = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_SHARED, dev.fd, 0);
    if (w == MAP_FAILED) fail("mmap");
    dev.window = static_cast<std::byte*>(w);
    for (size_t i = 0; i < graphs.size(); ++i) {
        auto& g = graphs[i];
        const auto& m = g.model;
        abi::Plan plan{};
        plan.slot = i;
        plan.count = opt.batch;
        plan.spin_us = opt.spin;
        plan.input_offset = page;
        plan.input_bytes = m.input_bytes;
        if (g.input) {
            plan.input_va = reinterpret_cast<uintptr_t>(g.input);
            plan.output_va = reinterpret_cast<uintptr_t>(g.output);
        } else {
            g.input = dev.window + page;
            g.output = g.input + m.input_bytes;
        }
        for (uint32_t j = 0; j < opt.batch; ++j)
            plan.graph[j] = {g.cmd_offset, m.commands, g.weight_offset, m.weight.size,
                             m.output_bytes, m.output_arena};
        if (ioctl(dev.fd, abi::DXRT_IOCTL_FAST_PLAN, &plan) < 0) fail("FAST_PLAN");
    }
}

// Each child opens its own file. Closing an inherited descriptor exercises
// neither owner flush nor final release. A fresh session must work after each.
void teardown_test(const std::vector<std::string>& paths, const Options& opt, int bound) {
    for (bool kill_owner : {false, true}) {
        pid_t child = fork();
        if (child < 0) fail("fork");
        if (!child) {
            try {
                Device dev;
                std::vector<Graph> graphs(paths.size());
                load(dev, graphs, paths, opt, bound);
                dev.exec(abi::DXRT_IOCTL_EXEC_SUBMIT, 0);
                if (kill_owner) {
                    ::kill(getpid(), SIGKILL);
                    _exit(2);
                }
                // Close first to exercise flush while the VMA retains the file.
                if (::close(dev.fd) || munmap(dev.window, dev.window_bytes)) _exit(3);
                _exit(0);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "teardown child: %s\n", e.what());
                _exit(4);
            }
        }
        int status;
        while (waitpid(child, &status, 0) < 0)
            if (errno != EINTR) fail("waitpid");
        if (kill_owner ? !WIFSIGNALED(status) || WTERMSIG(status) != SIGKILL
                       : !WIFEXITED(status) || WEXITSTATUS(status))
            throw std::runtime_error("teardown child failed");
        Device fresh;
        std::vector<Graph> graphs(paths.size());
        load(fresh, graphs, paths, opt, bound);
        fresh.exec(opt.batch > 1 ? abi::DXRT_IOCTL_EXEC_BATCH : abi::DXRT_IOCTL_EXEC_SYNC, 0);
        fresh.check_results(opt.batch);
        std::printf("teardown=%s reopen=ok\n", kill_owner ? "SIGKILL" : "close");
    }
}

uint64_t host_work(uint32_t us, uint64_t seed) {
    const auto end = now_ns() + uint64_t(us) * 1000;
    while (now_ns() < end)
        for (unsigned i = 0; i < 64; ++i) seed = (seed ^ (seed >> 13)) * 0x100000001b3ull + i;
    return seed;
}
} // namespace

int main(int argc, char** argv) try {
    int iters = 200, warm = 20, cpu = -1, bound = -1;
    Options opt;
    uint32_t gap_us = 0;
    bool quiet = false;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&] { if (++i >= argc) throw std::invalid_argument(a + " needs a value"); return std::string(argv[i]); };
        if (a == "--iters") iters = std::stoi(next());
        else if (a == "--warm") warm = std::stoi(next());
        else if (a == "--spin-us") opt.spin = std::stoul(next());
        else if (a == "--batch") opt.batch = std::stoul(next());
        else if (a == "--host-us") opt.host_us = std::stoul(next());
        else if (a == "--async") opt.async = true;
        else if (a == "--teardown") opt.teardown = true;
        else if (a == "--window-4m") opt.window4 = true;
        else if (a == "--sg") opt.sg = true;
        else if (a == "--huge") huge_pins = true;
        else if (a == "--cpu") cpu = std::stoi(next());
        else if (a == "--bound") bound = std::stoi(next());
        else if (a == "--gap-us") gap_us = std::stoul(next());
        else if (a == "--quiet") quiet = true;
        else if (a.starts_with("--")) throw std::invalid_argument("unknown option " + a);
        else paths.push_back(a);
    }
    if (paths.empty() || (opt.window4 && opt.sg) || (opt.host_us && !opt.async) ||
        iters <= 0 || warm < 0 || cpu >= CPU_SETSIZE)
        throw std::invalid_argument("usage: dispatch_bench [--window-4m | --sg] [--huge] [--async [--host-us N]] "
                                    "[--teardown] [--batch N] [--iters N] [--spin-us N] graph.dxnn...");
    if (opt.async && !opt.host_us) opt.host_us = 50;
    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        if (sched_setaffinity(0, sizeof set, &set)) fail("sched_setaffinity");
    }
    if (opt.teardown) teardown_test(paths, opt, bound);
    Device dev;
    std::vector<Graph> graphs(paths.size());
    load(dev, graphs, paths, opt, bound);
    uint64_t hash = 0xcbf29ce484222325ull, work = 1;
    const auto sync = opt.batch > 1 ? abi::DXRT_IOCTL_EXEC_BATCH : abi::DXRT_IOCTL_EXEC_SYNC;
    auto* trace = reinterpret_cast<const uint64_t*>(dev.window + trace_offset);
    for (int it = -warm; it < iters; ++it) {
        for (size_t i = 0; i < graphs.size(); ++i) {
            auto& g = graphs[i];
            // Deterministic small FP32 values in the packed input arena.
            auto* f = reinterpret_cast<float*>(g.input);
            const size_t n = g.model.input_bytes / 4;
            const unsigned seed = (unsigned(it) + unsigned(warm)) * 131u + unsigned(i) * 7u;
            for (size_t k = 0; k < n; ++k) f[k] = float(int((k * 7 + seed) % 31) - 15) / 31.f;
            if (opt.async) {
                dev.exec(sync, i);
                dev.check_results(opt.batch);
                std::memcpy(g.reference.data(), g.output, g.output_bytes);
                // Detect a skipped readback even for a constant output.
                for (size_t k = 0; k < g.output_bytes; ++k) g.output[k] = ~g.reference[k];
            }
            if (opt.window4 || opt.sg) std::memset(dev.window + trace_offset, 0, trace_slots * sizeof(uint64_t));
            // Optional busy gap emulating host math between dependent graphs.
            if (gap_us) {
                const uint64_t until = now_ns() + uint64_t(gap_us) * 1000;
                while (now_ns() < until) {}
            }
            const uint64_t t0 = now_ns();
            uint64_t submitted = 0, worked = 0;
            if (opt.async) {
                dev.exec(abi::DXRT_IOCTL_EXEC_SUBMIT, i);
                submitted = now_ns();
                work = host_work(opt.host_us, work);
                worked = now_ns();
                dev.exec(abi::DXRT_IOCTL_EXEC_WAIT, i);
            } else {
                dev.exec(sync, i);
            }
            const uint64_t t1 = now_ns();
            const auto fw = dev.check_results(opt.batch);
            if (opt.async && std::memcmp(g.output, g.reference.data(), g.output_bytes))
                throw std::runtime_error("async output mismatch " + g.path);
            if ((opt.window4 || opt.sg) && (trace[0] != abi::fast_trace_magic ||
                !trace[abi::trace_h2d_blocks] || !trace[abi::trace_d2h_blocks]))
                throw std::runtime_error("polled DMA unconfirmed for " + g.path + " (h2d_blocks=" +
                                         std::to_string(trace[abi::trace_h2d_blocks]) + " d2h_blocks=" +
                                         std::to_string(trace[abi::trace_d2h_blocks]) +
                                         "), check fast_trace=1, fast_opt bit 2 (window) or 9 (SG)");
            hash = fnv(g.output, g.output_bytes, hash);
            if (it < 0) continue;
            const double wall = (t1 - t0) / 1e3;
            g.wall.push_back(wall);
            g.fw.push_back(fw);
            g.over.push_back(wall - fw);
            if (opt.async) {
                g.submit.push_back((submitted - t0) / 1e3);
                g.work.push_back((worked - submitted) / 1e3);
                g.wait.push_back((t1 - worked) / 1e3);
            }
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
                    name.c_str(), g.model.commands, g.model.input_bytes, g.output_bytes, g.wall.size(),
                    pct(g.wall, .5), pct(g.fw, .5), pct(g.over, .5), pct(g.over, .1), pct(g.over, .9));
        sum_over += pct(g.over, .5);
        if (opt.async)
            std::printf("  async=byte-exact submit_us=%.2f host_us=%.2f wait_us=%.2f work=%016" PRIx64 "\n",
                        pct(g.submit, .5), pct(g.work, .5), pct(g.wait, .5), work);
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
    std::printf("mapped=%zu registered=%zu batch=%u\n", dev.window_bytes, dev.buffers.size(), opt.batch);
    std::printf("mean_over_med=%.2f spin=%u gap=%u hash=%016" PRIx64 "\n", sum_over / graphs.size(), opt.spin, gap_us, hash);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "dispatch_bench: %s\n", e.what());
    return 1;
}
