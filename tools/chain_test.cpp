// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//
// EXEC_CHAIN hardware check (dxm1-open 3.2.x). Runs graphs G0..Gn-1 as one
// chain and as separate EXEC_SYNC calls with the output copied through the
// host, and compares the final output bytes. Each graph's input size must
// equal the previous graph's output size. Also checks that a chain with a
// wrong flag or a size mismatch is refused before any transfer.
// --expect-fault: run with dxrt_driver fast_fault=1 armed. The first call
// must fail with EPROTO and the next call on the same file with EIO (the
// session ends, the device is not fenced); the test then stops.
//
//   g++ -std=c++20 -O2 -Iruntime tools/chain_test.cpp -o /tmp/chain_test
//   /tmp/chain_test --rounds 20 G0.dxnn G1.dxnn [G2.dxnn ...]
#include "dx_uapi.hpp"
#include "dxnn_v9.hpp"

#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace abi = dx::abi;
namespace {
constexpr uint64_t page = 4096;
uint64_t align_page(uint64_t v) { return (v + page - 1) / page * page; }

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error(what + ": " + std::strerror(errno));
}

uint64_t fnv(const std::byte* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    for (size_t i = 0; i < n; ++i) { h ^= uint8_t(p[i]); h *= 0x100000001b3ull; }
    return h;
}

struct Device {
    int fd = -1;
    abi::DeviceInfo info{};
    abi::CapabilitiesV2 ext{};
    std::byte* window = nullptr;
    size_t window_bytes = 0;
    uint32_t bound = 0;
    bool scheduled = false;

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
        if (ioctl(fd, abi::DXRT_IOCTL_FAST_CAPS_V2, &ext) < 0) fail("FAST_CAPS_V2");
        if (ext.version != abi::extension_version || !(ext.features & abi::feature_chain))
            throw std::runtime_error("EXEC_CHAIN not supported");
    }
    ~Device() {
        if (window) munmap(window, window_bytes);
        if (scheduled) {
            abi::Message m{abi::schedule, abi::remove, &bound, sizeof bound};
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
    void check(uint32_t count) const {
        for (uint32_t i = 0; i < count; ++i) {
            abi::Response r{};
            std::memcpy(&r, window + i * sizeof r, sizeof r);
            if (r.status || !r.req_id || r.proc_id != uint32_t(getpid()) || r.model_type)
                throw std::runtime_error("bad completion " + std::to_string(i));
        }
    }
};

struct Graph {
    dx::Model model;
    uint32_t cmd_offset = 0, weight_offset = 0;
};
} // namespace

int main(int argc, char** argv) try {
    int rounds = 10;
    bool expect_fault = false;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--rounds" && i + 1 < argc) rounds = std::stoi(argv[++i]);
        else if (a == "--expect-fault") expect_fault = true;
        else paths.push_back(a);
    }
    const uint32_t n = paths.size();
    if (n < 2 || n > abi::max_chain) throw std::invalid_argument("need 2..8 graphs");
    Device dev;
    std::vector<Graph> g(n);
    uint64_t top = dev.info.mem_size, arena_end = page, window = page;
    std::vector<uint32_t> offset(n);
    offset[0] = page;
    for (uint32_t i = 0; i < n; ++i) {
        dx::v9::Container file(paths[i]);
        g[i].model = dx::v9::parse(file);
        const auto& m = g[i].model;
        if (i && m.input_bytes != g[i - 1].model.output_bytes)
            throw std::runtime_error("graph " + std::to_string(i) + " input differs from previous output");
        if (i) offset[i] = offset[i - 1] + g[i - 1].model.input_bytes;
        arena_end = std::max<uint64_t>(arena_end, uint64_t(offset[i]) + m.input_bytes + m.output_arena);
        arena_end = std::max<uint64_t>(arena_end, page + m.input_bytes + m.output_arena);
        window = std::max<uint64_t>(window, align_page(page + m.input_bytes + m.output_bytes));
        top -= align_page(m.weight.size);
        g[i].weight_offset = top;
        top -= align_page(m.rmap.size);
        g[i].cmd_offset = top;
        dev.upload(file, m.rmap, g[i].cmd_offset);
        dev.upload(file, m.weight, g[i].weight_offset);
    }
    if (arena_end > top) throw std::runtime_error("arena overlaps weights or commands");
    dev.send(abi::schedule, &dev.bound, sizeof dev.bound, abi::add);
    dev.scheduled = true;
    void* w = mmap(nullptr, window, PROT_READ | PROT_WRITE, MAP_SHARED, dev.fd, 0);
    if (w == MAP_FAILED) fail("mmap");
    dev.window = static_cast<std::byte*>(w);
    dev.window_bytes = window;

    // Slots 0..n-1: the chain. Slots 100..: the same graphs as plain plans.
    for (uint32_t i = 0; i < n; ++i) {
        const auto& m = g[i].model;
        for (bool chained : {true, false}) {
            abi::Plan plan{};
            plan.slot = chained ? i : 100 + i;
            plan.count = 1;
            plan.spin_us = 2000;
            plan.flags = chained ? (i ? abi::skip_in : 0) | (i + 1 < n ? abi::skip_out : 0) : 0;
            plan.input_offset = chained ? offset[i] : page;
            plan.input_bytes = m.input_bytes;
            plan.graph[0] = {g[i].cmd_offset, m.commands, g[i].weight_offset, m.weight.size,
                             m.output_bytes, m.output_arena};
            if (ioctl(dev.fd, abi::DXRT_IOCTL_FAST_PLAN, &plan) < 0) fail("FAST_PLAN");
        }
    }
    // Refusals: a plain plan inside a chain, and a chain of one.
    {
        abi::Chain bad{n, {}};
        for (uint32_t i = 0; i < n; ++i) bad.slots[i] = i;
        bad.slots[n - 1] = 100 + n - 1;
        if (ioctl(dev.fd, abi::DXRT_IOCTL_EXEC_CHAIN, &bad) == 0 || errno != EINVAL)
            throw std::runtime_error("chain with a plain plan was not refused");
        abi::Chain one{1, {0}};
        if (ioctl(dev.fd, abi::DXRT_IOCTL_EXEC_CHAIN, &one) == 0 || errno != EINVAL)
            throw std::runtime_error("chain of one was not refused");
    }
    if (expect_fault) {
        const int first = ioctl(dev.fd, abi::DXRT_IOCTL_EXEC_SYNC, 100ul) < 0 ? errno : 0;
        const int second = ioctl(dev.fd, abi::DXRT_IOCTL_EXEC_SYNC, 100ul) < 0 ? errno : 0;
        std::printf("fault first=%s second=%s\n", first ? std::strerror(first) : "ok",
                    second ? std::strerror(second) : "ok");
        return first == EPROTO && second == EIO ? 0 : 1;
    }
    const uint32_t in0 = g[0].model.input_bytes;
    const uint32_t last_in = g[n - 1].model.input_bytes, last_out = g[n - 1].model.output_bytes;
    std::vector<std::byte> input(in0), ref, got(last_out);
    uint64_t seed = 0x9e3779b97f4a7c15ull, hash = 0xcbf29ce484222325ull;
    for (int r = 0; r < rounds; ++r) {
        for (auto& b : input) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; b = std::byte(seed); }
        // Reference: each graph alone, the output carried through host memory.
        ref = input;
        for (uint32_t i = 0; i < n; ++i) {
            const auto& m = g[i].model;
            std::memcpy(dev.window + page, ref.data(), m.input_bytes);
            if (ioctl(dev.fd, abi::DXRT_IOCTL_EXEC_SYNC, 100ul + i) < 0) fail("EXEC_SYNC");
            dev.check(1);
            ref.assign(dev.window + page + m.input_bytes, dev.window + page + m.input_bytes + m.output_bytes);
        }
        std::memset(dev.window + page, 0, window - page);
        std::memcpy(dev.window + page, input.data(), in0);
        abi::Chain chain{n, {}};
        for (uint32_t i = 0; i < n; ++i) chain.slots[i] = i;
        if (ioctl(dev.fd, abi::DXRT_IOCTL_EXEC_CHAIN, &chain) < 0) fail("EXEC_CHAIN");
        dev.check(n);
        std::memcpy(got.data(), dev.window + page + last_in, last_out);
        if (got != ref) {
            size_t k = 0;
            while (k < got.size() && got[k] == ref[k]) ++k;
            throw std::runtime_error("chain output differs at byte " + std::to_string(k) +
                                     " in round " + std::to_string(r));
        }
        hash = fnv(got.data(), got.size(), hash);
    }
    std::printf("chain graphs=%u rounds=%d bytes=%u refusals=ok chain=byte-exact hash=%016llx\n",
                n, rounds, last_out, static_cast<unsigned long long>(hash));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "chain_test: %s\n", e.what());
    return 1;
}
