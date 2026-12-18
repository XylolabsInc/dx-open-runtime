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
#[path = "../../dx-rt/src/session.rs"]
mod session;
#[path = "../../dx-rt/src/session_plan.rs"]
mod session_plan;

pub use dx_uapi::Response;
pub use error::{Error, ErrorKind, Result};
pub use mock::{Call, DropEvent, MockCard, MockGuard};
pub use session::{DEFAULT_SPIN_US, Residency, Session, Submission};
pub use session_plan::{SessionMemory, SessionPlan};
