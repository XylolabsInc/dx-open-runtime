// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Dev-only mock-backed compilation of `dx-rt` so downstream crate tests can drive the exact
//! production `Session`, `SessionPlan`, and `Device` logic without exposing any mock feature or
//! mock code in `dx-rt` library builds.

#![allow(dead_code, unused_imports)]

#[path = "../../dx-rt/src/device/mock.rs"]
pub mod mock;

mod os {
    pub(crate) use crate::mock::{BufferId, Host, MockDevice as OsDevice, host_page_size};
}

#[path = "../../dx-rt/src/device.rs"]
mod device;
#[path = "../../dx-rt/src/error.rs"]
mod error;
#[path = "../../dx-rt/src/path_switch.rs"]
mod path_switch;
#[path = "../../dx-rt/src/session.rs"]
mod session;
#[path = "../../dx-rt/src/session_plan.rs"]
mod session_plan;

pub use dx_uapi::{Capabilities, Response};
pub use dxnn::{DType, Json, Model, RowInputConversion, Tensor, VlaRowInput};
pub use error::{Error, ErrorKind, Result};
pub use mock::{Call, DropEvent, MockCard, MockGuard};
pub use path_switch::PathSwitch;
pub use session::packed::PackedGroupStatus;
pub use session::{
    Arena, ArenaBinding, ArenaCall, COMMAND_BYTES, DEFAULT_ASYNC_REAP, DEFAULT_SPIN_US, ExecSpan, ExecTiming,
    MAX_BATCH, PackedGroupPreview, PackedMember, Place, Residency, ResidentCall, ResidentSession, Session,
    SharedWeightReport, SingleExec, Submission, check_packed, packed_commands, packed_pair_commands, packed_places,
};
pub use session_plan::{SessionMemory, SessionPlan};

use std::path::Path;

pub const SIMULATED: bool = false;

pub fn inspect(model: &Path) -> Result<Model> {
    Ok(dxnn::inspect(model)?)
}

pub fn inspect_row_conversion(model: &Path) -> Result<(Model, RowInputConversion)> {
    Ok(dxnn::inspect_row_conversion(model)?)
}

pub fn inspect_vla_row(model: &Path, logical_input: usize) -> Result<(Model, Option<VlaRowInput>)> {
    Ok(dxnn::inspect_vla_row(model, logical_input)?)
}
