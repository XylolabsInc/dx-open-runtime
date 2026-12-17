// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Fixed-layout mirror of the DX-M1 driver user ABI.
//!
//! The legacy message interface follows `modules/include/dxrt_drv.h` of the GPL-2.0 DX-M1
//! driver (`dxrt_message_t` and the device-information, memory, request and response
//! records it carries). Execution ABI 3 follows `modules/include/dx_fast.h` (`dx_fast_caps`,
//! `dx_fast_graph`, `dx_fast_plan`) added by `driver/patches/0002-dxm1-exec.patch` of
//! [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver), and the
//! dxm1-open 3.2 extension (`FAST_CAPS_V2`, `EXEC_SUBMIT`, `EXEC_WAIT`, `EXEC_CHAIN`). Only the
//! constants and field layouts this runtime uses are mirrored; the asserts below pin every
//! offset.

use core::ffi::c_void;
use core::mem::{offset_of, size_of};

/// Device and host page size assumed by the device memory map.
pub const PAGE: u64 = 4096;

/// Legacy `DXRT_IOCTL_MESSAGE` command codes.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    Identify = 0,
    WriteMem = 7,
    ReadMem = 8,
    WriteInputDmaCh0 = 11,
    ReadOutputDmaCh0 = 14,
    Schedule = 20,
    NpuRunReq = 22,
    NpuRunResp = 23,
    /// Reboot the firmware and clear a fenced device (dxm1-open 3.2.2).
    Recovery = 25,
    NpuRunRespV2 = 30,
    RegisterBuffer = 32,
    UnregisterBuffer = 33,
}

/// Sub-commands of [`Command::Schedule`].
pub const SCHEDULE_ADD: i32 = 1;
pub const SCHEDULE_REMOVE: i32 = 2;

/// DMA direction of a registered buffer.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    HostToCard = 0,
    CardToHost = 1,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Message {
    pub cmd: i32,
    pub sub_cmd: i32,
    pub data: *mut c_void,
    pub size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceInfo {
    pub r#type: u32,
    pub variant: u32,
    pub mem_addr: u64,
    pub mem_size: u64,
    pub num_dma_ch: u32,
    pub fw_ver: u16,
    pub bd_rev: u16,
    pub bd_type: u16,
    pub ddr_freq: u16,
    pub ddr_type: u16,
    pub interface: u16,
}

/// Host address, device base, device offset and size of one transfer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub data: u64,
    pub base: u64,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Transfer {
    pub memory: Memory,
    pub ch: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Registration {
    pub addr: u64,
    pub size: u64,
    pub dir: Direction,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Request {
    pub req_id: u32,
    pub task_id: u32,
    pub input: Memory,
    pub output: Memory,
    pub npu_id: i16,
    pub model_type: i8,
    pub model_format: i8,
    pub model_cmds: u32,
    pub cmd_offset: u32,
    pub weight_offset: u32,
    pub model_cmds2: u32,
    pub cmd_offset2: u32,
    pub weight_offset2: u32,
    pub dma_ch: i32,
    pub arg0: u32,
    pub status: u32,
    pub proc_id: u32,
    pub prior: u32,
    pub prior_level: u32,
    pub bandwidth: u32,
    pub bound: u32,
    pub queue: u32,
}

/// Completion record. `inf_time` is the firmware duration in microseconds.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Response {
    pub req_id: u32,
    pub inf_time: u32,
    pub argmax: u16,
    pub model_type: u16,
    pub status: i32,
    pub ppu_filter_num: u32,
    pub proc_id: u32,
    pub queue: u32,
    pub dma_ch: i32,
    pub ddr_wr_bw: u32,
    pub ddr_rd_bw: u32,
}

/// Execution ABI 3 version and plan limits.
pub const FAST_VERSION: u32 = 3;
pub const MAX_OPS: usize = 32;
/// Maximum number of installed plans for the synchronous execution ABI 3.
pub const FAST_MAX_PLANS: u32 = 1024;
/// Maximum coherent mapping in bytes for the synchronous execution ABI 3.
pub const FAST_MAX_MAPPING: u32 = 1 << 20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capabilities {
    pub version: u32,
    pub max_ops: u32,
    pub max_plans: u32,
    pub max_mapping: u32,
    pub max_spin_us: u32,
    pub channels: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FastGraph {
    pub cmd_offset: u32,
    pub commands: u32,
    pub weight_offset: u32,
    pub weight_bytes: u32,
    pub output_bytes: u32,
    pub output_arena: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub slot: u32,
    pub count: u32,
    pub flags: u32,
    pub spin_us: u32,
    pub input_offset: u32,
    pub input_bytes: u32,
    pub input_va: u64,
    pub output_va: u64,
    pub graph: [FastGraph; MAX_OPS],
}

/// Plan flags.
pub const SKIP_IN: u32 = 1;
pub const SKIP_OUT: u32 = 2;

const IOC_NONE: u32 = 0;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

/// Linux `_IOC` encoding shared by x86-64 and arm64.
const fn ioc(dir: u32, kind: u8, nr: u8, size: usize) -> u32 {
    (dir << 30) | ((size as u32) << 16) | ((kind as u32) << 8) | nr as u32
}

pub const DXRT_IOCTL_MESSAGE: u32 = ioc(IOC_WRITE, b'D', 0, size_of::<Message>());
pub const DXRT_IOCTL_FAST_CAPS: u32 = ioc(IOC_READ, b'D', 0x40, size_of::<Capabilities>());
pub const DXRT_IOCTL_FAST_PLAN: u32 = ioc(IOC_WRITE, b'D', 0x41, size_of::<Plan>());
pub const DXRT_IOCTL_EXEC_SYNC: u32 = ioc(IOC_NONE, b'D', 0x42, 0);
pub const DXRT_IOCTL_EXEC_BATCH: u32 = ioc(IOC_NONE, b'D', 0x43, 0);

/// dxm1-open 3.2 extension record (`FAST_CAPS_V2`). `FAST_CAPS` stays at version 3 for
/// clients that test it for equality.
pub const EXTENSION_VERSION: u32 = 4;
/// Maximum coherent mapping in bytes for the execution ABI 4 extension.
pub const FAST_V2_MAX_MAPPING: u32 = 4 << 20;
/// Most plans one `EXEC_CHAIN` runs.
pub const MAX_CHAIN: usize = 8;
/// `CapabilitiesV2::features` bits: `EXEC_SUBMIT`/`EXEC_WAIT`, polled scatter-gather DMA
/// for registered buffers, `EXEC_CHAIN`.
pub const FEATURE_ASYNC: u32 = 1;
pub const FEATURE_SG: u32 = 2;
pub const FEATURE_CHAIN: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CapabilitiesV2 {
    pub version: u32,
    pub features: u32,
    pub max_mapping: u32,
    pub max_sg_bytes: u32,
    pub max_sg_blocks: u32,
    pub max_chain: u32,
}

/// `EXEC_CHAIN` argument: plan slots run in order, outputs staying on the device.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Chain {
    pub count: u32,
    pub slots: [u32; MAX_CHAIN],
}

pub const DXRT_IOCTL_FAST_CAPS_V2: u32 = ioc(IOC_READ, b'D', 0x44, size_of::<CapabilitiesV2>());
pub const DXRT_IOCTL_EXEC_SUBMIT: u32 = ioc(IOC_NONE, b'D', 0x45, 0);
pub const DXRT_IOCTL_EXEC_WAIT: u32 = ioc(IOC_NONE, b'D', 0x46, 0);
pub const DXRT_IOCTL_EXEC_CHAIN: u32 = ioc(IOC_WRITE, b'D', 0x47, size_of::<Chain>());

const _: () = {
    assert!(size_of::<usize>() == 8 && cfg!(target_endian = "little"));
    assert!(DXRT_IOCTL_MESSAGE == 0x4018_4400 && size_of::<Message>() == 24);
    assert!(offset_of!(Message, data) == 8 && offset_of!(Message, size) == 16);
    assert!(size_of::<DeviceInfo>() == 40 && offset_of!(DeviceInfo, fw_ver) == 28);
    assert!(size_of::<Memory>() == 24 && offset_of!(Memory, offset) == 16);
    assert!(size_of::<Transfer>() == 32 && offset_of!(Transfer, ch) == 24);
    assert!(size_of::<Registration>() == 24 && offset_of!(Registration, dir) == 16);
    assert!(size_of::<Request>() == 120 && offset_of!(Request, input) == 8);
    assert!(offset_of!(Request, output) == 32 && offset_of!(Request, npu_id) == 56);
    assert!(offset_of!(Request, cmd_offset) == 64 && offset_of!(Request, weight_offset) == 68);
    assert!(offset_of!(Request, dma_ch) == 84 && offset_of!(Request, proc_id) == 96);
    assert!(offset_of!(Request, bound) == 112 && offset_of!(Request, queue) == 116);
    assert!(size_of::<Response>() == 40 && offset_of!(Response, status) == 12);
    assert!(offset_of!(Response, proc_id) == 20 && offset_of!(Response, dma_ch) == 28);
    assert!(size_of::<Capabilities>() == 24 && size_of::<FastGraph>() == 24);
    assert!(size_of::<Plan>() == 808 && offset_of!(Plan, graph) == 40);
    assert!(DXRT_IOCTL_FAST_CAPS == 0x8018_4440 && DXRT_IOCTL_FAST_PLAN == 0x4328_4441);
    assert!(DXRT_IOCTL_EXEC_SYNC == 0x4442 && DXRT_IOCTL_EXEC_BATCH == 0x4443);
    assert!(size_of::<CapabilitiesV2>() == 24 && size_of::<Chain>() == 36);
    assert!(DXRT_IOCTL_FAST_CAPS_V2 == 0x8018_4444 && DXRT_IOCTL_EXEC_CHAIN == 0x4024_4447);
    assert!(DXRT_IOCTL_EXEC_SUBMIT == 0x4445 && DXRT_IOCTL_EXEC_WAIT == 0x4446);
};

impl Response {
    /// Decode one 40-byte completion record written by the driver.
    pub fn from_bytes(bytes: &[u8; 40]) -> Self {
        let word = |i: usize| u32::from_ne_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        let half = |i: usize| u16::from_ne_bytes([bytes[i], bytes[i + 1]]);
        Self {
            req_id: word(0),
            inf_time: word(4),
            argmax: half(8),
            model_type: half(10),
            status: word(12) as i32,
            ppu_filter_num: word(16),
            proc_id: word(20),
            queue: word(24),
            dma_ch: word(28) as i32,
            ddr_wr_bw: word(32),
            ddr_rd_bw: word(36),
        }
    }
}

impl DeviceInfo {
    /// Decode the stable prefix of the IDENTIFY mailbox.
    pub fn from_mailbox(words: &[u32]) -> Self {
        let lo = |i: usize| u64::from(words[i]) | (u64::from(words[i + 1]) << 32);
        let pair = |i: usize| (words[i] as u16, (words[i] >> 16) as u16);
        let (fw_ver, bd_rev) = pair(7);
        let (bd_type, ddr_freq) = pair(8);
        let (ddr_type, interface) = pair(9);
        Self {
            r#type: words[0],
            variant: words[1],
            mem_addr: lo(2),
            mem_size: lo(4),
            num_dma_ch: words[6],
            fw_ver,
            bd_rev,
            bd_type,
            ddr_freq,
            ddr_type,
            interface,
        }
    }
}

/// dxm1-open 3.1 with `dxrt_driver fast_trace=1`: after each EXEC the results page holds
/// `u64` stamps from this byte offset. Slot 0 is [`FAST_TRACE_MAGIC`], slots 1 to 29 are
/// `CLOCK_MONOTONIC` nanoseconds and later slots raw values; a zero slot was not reached.
pub const FAST_TRACE_OFFSET: usize = 2048;
pub const FAST_TRACE_SLOTS: usize = 40;
/// `"DXTR"`.
pub const FAST_TRACE_MAGIC: u64 = 0x4458_5452;
/// First slot holding a raw value (CPU numbers, MMIO read time, options, DMA polls).
pub const FAST_TRACE_RAW: usize = 30;
/// Polled eDMA blocks of the host-to-device and device-to-host copies (dxm1-open 3.2;
/// zero when the copy fell back to the interrupt path).
pub const FAST_TRACE_H2D_BLOCKS: usize = 37;
pub const FAST_TRACE_D2H_BLOCKS: usize = 38;
/// Slot names: entry, host-to-device copy (prep, doorbell, ISR, callback, seen, exit),
/// submit (start, full, lock doorbell, locked, enqueued, unlocked, acked), reply (ISR,
/// read, seen), device-to-host copy (as host-to-device), exit, then the raw slots.
pub const FAST_TRACE_NAMES: [&str; FAST_TRACE_SLOTS] = [
    "magic",
    "entry",
    "h2d_prep",
    "h2d_bell",
    "h2d_isr",
    "h2d_cb",
    "h2d_seen",
    "h2d_exit",
    "sub_start",
    "sub_full",
    "sub_lockbell",
    "sub_locked",
    "sub_enq",
    "sub_unlock",
    "sub_irqdone",
    "resp_isr",
    "resp_read",
    "reap_seen",
    "d2h_prep",
    "d2h_bell",
    "d2h_isr",
    "d2h_cb",
    "d2h_seen",
    "d2h_exit",
    "exit",
    "x25",
    "x26",
    "x27",
    "x28",
    "x29",
    "cpu",
    "resp_cpu",
    "h2d_cpu",
    "d2h_cpu",
    "bar_ns",
    "opts",
    "polls",
    "h2d_blocks",
    "d2h_blocks",
    "x39",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_round_trip() {
        let mut raw = [0u8; 40];
        raw[0..4].copy_from_slice(&7u32.to_ne_bytes());
        raw[4..8].copy_from_slice(&1234u32.to_ne_bytes());
        raw[12..16].copy_from_slice(&(-5i32).to_ne_bytes());
        raw[20..24].copy_from_slice(&99u32.to_ne_bytes());
        raw[28..32].copy_from_slice(&2i32.to_ne_bytes());
        let r = Response::from_bytes(&raw);
        assert_eq!((r.req_id, r.inf_time, r.status, r.proc_id, r.dma_ch), (7, 1234, -5, 99, 2));
    }

    #[test]
    fn mailbox_prefix() {
        let mut words = [0u32; 10];
        words[1] = 202;
        words[2] = 0x1000;
        words[4] = 0xfb00_0000;
        words[6] = 3;
        words[7] = 276 | (2 << 16);
        words[8] = 5 | (5600 << 16);
        words[9] = 4 | (1 << 16);
        let d = DeviceInfo::from_mailbox(&words);
        assert_eq!((d.variant, d.mem_addr, d.mem_size, d.num_dma_ch), (202, 0x1000, 0xfb00_0000, 3));
        assert_eq!((d.fw_ver, d.bd_rev, d.bd_type, d.ddr_freq, d.ddr_type, d.interface), (276, 2, 5, 5600, 4, 1));
    }
}
