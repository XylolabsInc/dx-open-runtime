// SPDX-License-Identifier: MIT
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
    schedule = 20, npu_run_req = 22, npu_run_resp = 23,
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
} // namespace dx::abi
