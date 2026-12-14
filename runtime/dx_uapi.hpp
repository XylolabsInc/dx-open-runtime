// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
#pragma once
#include <bit>
#include <cstddef>
#include <cstdint>
#include <sys/ioctl.h>

namespace dx::abi {
using std::int8_t;
using std::int16_t;
using std::int32_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;
static_assert(sizeof(void*) == 8 && std::endian::native == std::endian::little);

enum Command : int32_t {
    identify = 0, write_mem = 7, read_mem = 8,
    write_input_dma_ch0 = 11, read_output_dma_ch0 = 14,
    schedule = 20, npu_run_req = 22, npu_run_resp = 23, recovery = 25,
    npu_run_resp_v2 = 30, register_buffer = 32, unregister_buffer = 33
};
enum Schedule : int32_t { add = 1, remove = 2 };
enum Direction : uint32_t { h2c = 0, c2h = 1 };

struct Message {
    Command cmd;
    int32_t sub_cmd;
    void* data;
    uint32_t size;
};
inline constexpr auto DXRT_IOCTL_MESSAGE = _IOW('D', 0, Message);

struct DeviceInfo {
    uint32_t type, variant;
    uint64_t mem_addr, mem_size;
    uint32_t num_dma_ch;
    uint16_t fw_ver, bd_rev, bd_type, ddr_freq, ddr_type, interface;
};
struct Memory {
    uint64_t data, base;
    uint32_t offset, size;
};
struct Transfer {
    Memory memory;
    uint32_t ch;
};
struct Registration {
    uint64_t addr, size;
    Direction dir;
    uint32_t reserved;
};
struct Request {
    uint32_t req_id, task_id;
    Memory input, output;
    int16_t npu_id;
    int8_t model_type, model_format;
    uint32_t model_cmds, cmd_offset, weight_offset;
    uint32_t model_cmds2, cmd_offset2, weight_offset2;
    int32_t dma_ch;
    uint32_t arg0, status, proc_id, prior, prior_level, bandwidth, bound, queue;
};
struct Response {
    uint32_t req_id, inf_time;
    uint16_t argmax, model_type;
    int32_t status;
    uint32_t ppu_filter_num, proc_id, queue;
    int32_t dma_ch;
    uint32_t ddr_wr_bw, ddr_rd_bw;
};

static_assert(DXRT_IOCTL_MESSAGE == 0x40184400 && sizeof(Message) == 24);
static_assert(offsetof(Message, data) == 8 && offsetof(Message, size) == 16);
static_assert(sizeof(DeviceInfo) == 40 && offsetof(DeviceInfo, fw_ver) == 28);
static_assert(sizeof(Memory) == 24 && offsetof(Memory, offset) == 16);
static_assert(sizeof(Transfer) == 32 && offsetof(Transfer, ch) == 24);
static_assert(sizeof(Registration) == 24 && offsetof(Registration, dir) == 16);
static_assert(sizeof(Request) == 120 && offsetof(Request, input) == 8);
static_assert(offsetof(Request, output) == 32 && offsetof(Request, npu_id) == 56);
static_assert(offsetof(Request, cmd_offset) == 64 && offsetof(Request, weight_offset) == 68);
static_assert(offsetof(Request, dma_ch) == 84 && offsetof(Request, proc_id) == 96);
static_assert(offsetof(Request, bound) == 112 && offsetof(Request, queue) == 116);
static_assert(sizeof(Response) == 40 && offsetof(Response, status) == 12);
static_assert(offsetof(Response, proc_id) == 20 && offsetof(Response, dma_ch) == 28);

// Fixed-width mirror of modules/include/dx_fast.h in the patched kernel tree.
inline constexpr uint32_t fast_version = 3, max_ops = 32;
struct Capabilities {
    uint32_t version, max_ops, max_plans, max_mapping, max_spin_us, channels;
};
struct FastGraph {
    uint32_t cmd_offset, commands, weight_offset, weight_bytes;
    uint32_t output_bytes, output_arena;
};
struct Plan {
    uint32_t slot, count, flags, spin_us, input_offset, input_bytes;
    uint64_t input_va, output_va;
    FastGraph graph[max_ops];
};
inline constexpr uint32_t skip_in = 1, skip_out = 2;
inline constexpr auto DXRT_IOCTL_FAST_CAPS = _IOR('D', 0x40, Capabilities);
inline constexpr auto DXRT_IOCTL_FAST_PLAN = _IOW('D', 0x41, Plan);
inline constexpr auto DXRT_IOCTL_EXEC_SYNC = _IO('D', 0x42);
inline constexpr auto DXRT_IOCTL_EXEC_BATCH = _IO('D', 0x43);
static_assert(sizeof(Capabilities) == 24 && sizeof(FastGraph) == 24);
static_assert(sizeof(Plan) == 808 && offsetof(Plan, graph) == 40);
static_assert(DXRT_IOCTL_FAST_CAPS == 0x80184440 && DXRT_IOCTL_FAST_PLAN == 0x43284441);
static_assert(DXRT_IOCTL_EXEC_SYNC == 0x4442 && DXRT_IOCTL_EXEC_BATCH == 0x4443);

// Keep FAST_CAPS at version 3 for clients using equality checks.
inline constexpr uint32_t extension_version = 4, max_chain = 8;
inline constexpr uint32_t feature_async = 1, feature_sg = 2, feature_chain = 4;
struct CapabilitiesV2 {
    uint32_t version, features, max_mapping, max_sg_bytes, max_sg_blocks, max_chain;
};
struct Chain {
    uint32_t count, slots[max_chain];
};
inline constexpr auto DXRT_IOCTL_FAST_CAPS_V2 = _IOR('D', 0x44, CapabilitiesV2);
inline constexpr auto DXRT_IOCTL_EXEC_SUBMIT = _IO('D', 0x45);
inline constexpr auto DXRT_IOCTL_EXEC_WAIT = _IO('D', 0x46);
inline constexpr auto DXRT_IOCTL_EXEC_CHAIN = _IOW('D', 0x47, Chain);
static_assert(sizeof(CapabilitiesV2) == 24 && sizeof(Chain) == 36);
static_assert(DXRT_IOCTL_FAST_CAPS_V2 == 0x80184444 && DXRT_IOCTL_EXEC_CHAIN == 0x40244447);
static_assert(DXRT_IOCTL_EXEC_SUBMIT == 0x4445 && DXRT_IOCTL_EXEC_WAIT == 0x4446);

// dxm1-open 3.1 with dxrt_driver fast_trace=1: after each EXEC the results page
// holds u64 stamps at byte 2048 (slot 0 = magic). Slots 1..29 are
// CLOCK_MONOTONIC ns, 30.. raw values; a zero slot was not reached.
inline constexpr size_t fast_trace_offset = 2048, fast_trace_slots = 40;
inline constexpr uint64_t fast_trace_magic = 0x44585452; // "DXTR"
enum TraceSlot : uint32_t {
    trace_entry = 1,
    trace_h2d = 2,      // +0 prep, +1 doorbell, +2 ISR, +3 callback, +4 seen, +5 exit
    trace_submit = 8, trace_full, trace_lock_bell, trace_locked, trace_enqueued,
    trace_unlocked, trace_acked,
    trace_reply_isr = 15, trace_reply_read, trace_reply_seen,
    trace_d2h = 18,     // same layout as trace_h2d
    trace_exit = 24,
    trace_cpu = 30, trace_reply_cpu, trace_h2d_cpu, trace_d2h_cpu, // CPU + 1
    trace_mmio_read_ns, trace_options, trace_dma_polls,
    trace_h2d_blocks, trace_d2h_blocks, // 3.2 polled eDMA blocks, zero on fallback
};

} // namespace dx::abi
