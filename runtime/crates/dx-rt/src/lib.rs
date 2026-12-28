// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Open runtime for DXNN v9 models on DEEPX DX-M1 over `/dev/dxrt0`.
//!
//! [`Session`] keeps many graphs resident and runs them synchronously; [`Runtime`] wraps
//! a single model with named host buffers.

mod device;
mod error;
mod path_switch;
mod runtime;
mod session;
mod session_plan;

#[cfg(test)]
#[path = "device/mock.rs"]
pub(crate) mod mock;

#[cfg(all(not(test), not(feature = "sim")))]
mod os {
    pub(crate) use dx_uapi::{BufferId, Device as OsDevice, Host};

    pub(crate) fn host_page_size() -> crate::Result<u64> {
        Ok(dx_uapi::page_size().map_err(|e| crate::Error::system("page size", &e))? as u64)
    }
}

#[cfg(all(not(test), feature = "sim"))]
#[path = "device/sim.rs"]
mod os;
#[cfg(feature = "sim")]
pub mod sim;

// Keep the session unit tests on the mock and test simulated plans directly.
#[cfg(all(test, feature = "sim"))]
#[path = "device/sim.rs"]
#[allow(dead_code)]
mod sim_device;

pub use dx_uapi::{Capabilities, DeviceInfo, Response};
pub use dxnn::{DType, Json, Model, RowInputConversion, Tensor, VlaRowInput};
pub use error::{Error, ErrorKind, Result, catch_panic};
pub use path_switch::PathSwitch;
pub use runtime::Runtime;
pub use session::packed::PackedGroupStatus;
pub use session::{
    Arena, ArenaBinding, ArenaCall, COMMAND_BYTES, ChainResult, DEFAULT_ASYNC_REAP, DEFAULT_SPIN_US, ExecSpan,
    ExecTiming, MAX_BATCH, PackedGroupPreview, PackedMember, Place, Residency, ResidentCall, ResidentSession, Session,
    SharedWeightReport, SingleExec, Submission, check_packed, packed_commands, packed_pair_commands, packed_places,
};
pub use session_plan::{SessionMemory, SessionPlan};

use device::Host;
use dx_uapi::Direction;
use std::path::Path;
use std::time::Instant;

/// Whether the runtime was built to use host simulation.
pub const SIMULATED: bool = cfg!(feature = "sim");

/// Report the checked execution extensions; an older driver returns a zeroed record.
pub fn driver_extensions() -> Result<dx_uapi::CapabilitiesV2> {
    device::Device::open()?.extensions()
}

/// Open the device and report its identity.
pub fn device_info() -> Result<DeviceInfo> {
    if SIMULATED {
        return Err(Error::runtime("device identity requires a DX-M1 card"));
    }
    Ok(device::Device::open()?.info)
}

/// Clear a fenced device: reboot its firmware (`DXRT_CMD_RECOVERY`) and wait until IDENTIFY
/// answers again. Refuses while other processes have `device` open unless `force` is set.
pub fn recover(device: &Path, force: bool) -> Result<DeviceInfo> {
    if SIMULATED {
        return Err(Error::runtime("RECOVERY requires a DX-M1 card"));
    }
    device::recover(device, force)
}

/// Execution ABI 3 limits (all zero without a usable fast path).
pub fn driver_capabilities() -> Result<Capabilities> {
    device::Device::open()?.capabilities()
}

/// Parse a model file without opening the device.
pub fn inspect(model: &Path) -> Result<Model> {
    Ok(dxnn::inspect(model)?)
}

/// Inspect an FP32 row graph and its internal INT8 input conversion without opening the device.
pub fn inspect_row_conversion(model: &Path) -> Result<(Model, RowInputConversion)> {
    Ok(dxnn::inspect_row_conversion(model)?)
}

/// Inspect a VLA row graph and its FORMATTED input encoder, if any.
pub fn inspect_vla_row(model: &Path, logical_input: usize) -> Result<(Model, Option<VlaRowInput>)> {
    Ok(dxnn::inspect_vla_row(model, logical_input)?)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DmaResult {
    pub write_gbps: f64,
    pub read_gbps: f64,
}

/// Round-trip 4 MiB through the top 64 MiB of device memory and check it bit for bit.
pub fn dma_test() -> Result<DmaResult> {
    if SIMULATED {
        return Err(Error::runtime("DMA measurements require a DX-M1 card"));
    }
    const BYTES: u32 = 4 << 20;
    let mut d = device::Device::open()?;
    if d.info.mem_size < 64 << 20 {
        return Err(Error::runtime("DMA window too small"));
    }
    let offset = (d.info.mem_size - (64 << 20)) as u32;
    let alloc = |d: &mut device::Device| d.os.alloc(BYTES as usize).map_err(|e| Error::system("DMA allocation", &e));
    let (src, dst) = (alloc(&mut d)?, alloc(&mut d)?);
    d.pin(src, BYTES, Direction::HostToCard)?;
    d.pin(dst, BYTES, Direction::CardToHost)?;
    for (i, b) in d.os.buffer_mut(src).iter_mut().enumerate() {
        *b = (i.wrapping_mul(157).wrapping_add(i / 64) & 255) as u8;
    }
    let start = Instant::now();
    d.write_mem(Host::Buffer(src, 0), offset, BYTES)?;
    let mid = Instant::now();
    d.read_mem(Host::Buffer(dst, 0), offset, BYTES)?;
    let end = Instant::now();
    if d.os.buffer(src) != d.os.buffer(dst) {
        return Err(Error::runtime("DMA mismatch"));
    }
    let gbps = |ns: f64| f64::from(BYTES) / ns;
    Ok(DmaResult { write_gbps: gbps((mid - start).as_nanos() as f64), read_gbps: gbps((end - mid).as_nanos() as f64) })
}

#[cfg(test)]
mod os {
    pub(crate) use crate::mock::{BufferId, Host, MockDevice as OsDevice, host_page_size};
}
