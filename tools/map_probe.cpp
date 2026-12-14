// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//
// Fast-window mapping check for dxm1-open 3.2.x. An ABI 3 client (3.1.0
// runtime) maps FAST_CAPS.max_mapping for multi-graph sessions and gives up
// on ENOMEM ("v3 DMA resources unavailable"). FAST_CAPS must stay at 1 MiB
// and that mapping must succeed. The ABI 4 size is tried too and timed: a
// failure there is allowed (the 3.2 runtime steps down) but must be fast.
// Each attempt uses its own open file (one window per file).
//
//   g++ -std=c++20 -O2 -Iruntime tools/map_probe.cpp -o /tmp/map_probe && /tmp/map_probe 20
#include "dx_uapi.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace abi = dx::abi;
namespace {
struct Session {
    int fd = -1;
    abi::Capabilities caps{};
    abi::CapabilitiesV2 ext{};
    Session() {
        fd = ::open("/dev/dxrt0", O_RDWR | O_CLOEXEC);
        if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB)) throw std::runtime_error(std::string("open: ") + std::strerror(errno));
        std::array<uint32_t, 1000> mailbox{};
        abi::Message m{abi::identify, 0, mailbox.data(), 0};
        if (ioctl(fd, abi::DXRT_IOCTL_MESSAGE, &m) < 0) throw std::runtime_error("IDENTIFY");
        if (ioctl(fd, abi::DXRT_IOCTL_FAST_CAPS, &caps) < 0) throw std::runtime_error("FAST_CAPS");
        if (ioctl(fd, abi::DXRT_IOCTL_FAST_CAPS_V2, &ext) < 0) ext = {};
    }
    ~Session() { ::close(fd); }
    // Returns 0 or errno, and the time mmap took.
    int map(size_t bytes, double& us) {
        const auto t0 = std::chrono::steady_clock::now();
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (p == MAP_FAILED) return errno;
        static_cast<volatile char*>(p)[bytes - 1] = 1;
        munmap(p, bytes);
        return 0;
    }
};
} // namespace

int main(int argc, char** argv) try {
    const int rounds = argc > 1 ? std::stoi(argv[1]) : 20;
    int v3_fail = 0, v4_fail = 0;
    double v3_max = 0, v4_max = 0, us;
    uint32_t v3_size = 0, v4_size = 0;
    for (int r = 0; r < rounds; ++r) {
        {
            Session s;
            if (s.caps.version != 3) throw std::runtime_error("FAST_CAPS version");
            v3_size = s.caps.max_mapping;
            if (s.map(v3_size, us)) ++v3_fail;
            v3_max = std::max(v3_max, us);
        }
        Session s;
        v4_size = s.ext.max_mapping;
        if (!v4_size) continue;
        const int e = s.map(v4_size, us);
        if (e && e != ENOMEM) throw std::runtime_error(std::string("ABI 4 mmap: ") + std::strerror(e));
        if (e) ++v4_fail;
        v4_max = std::max(v4_max, us);
    }
    std::printf("abi3 max_mapping=%u maps=%d/%d max_us=%.0f; abi4 max_mapping=%u maps=%d/%d (ENOMEM %d) max_us=%.0f\n",
                v3_size, rounds - v3_fail, rounds, v3_max, v4_size, rounds - v4_fail, rounds, v4_fail, v4_max);
    return v3_fail || v3_size > (1u << 20) ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "map_probe: %s\n", e.what());
    return 2;
}
