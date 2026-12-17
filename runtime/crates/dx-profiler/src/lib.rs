// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! DEEPX DX-M1 Open Profiler v1:
//! - Perfetto / Chrome Trace JSON export (`M`, `X`, `C` records) separating NPU firmware
//!   execution (`fw_us`), driver/PCIe/IRQ gaps (`ioctl_us`), host CPU ops, and monotonic counters.
//! - Roofline bandwidth & hotspot analyzer (`ProfileSummary`, top-10 graphs & host ops,
//!   p50/p95/p99 TPOT, and automatic bottleneck classification).
//! - Zero cost when disabled (`Option<&Profiler>::None`).

pub mod analyze;
pub mod profiler;
pub mod schema;
pub mod telemetry;

pub use analyze::{
    BottleneckTag, GraphHotspot, HostGapHotspot, HostHotspot, ProfileSummary, TpotPercentiles, analyze_trace_json,
    analyze_trace_json_with_peak,
};
pub use profiler::{HostScopeGuard, Profiler, sanitize_model_label};
pub use schema::{
    AsyncIoctlSpans, CounterSample, GraphMeta, HostOpKind, HostSpan, NpuSpan, PID_COUNTERS, PID_DRIVER, PID_HOST,
    PID_NPU, PROFILER_VERSION, TokenStepRecord, TraceDocument, TraceEvent, TraceMetadata,
};
pub use telemetry::{TEMP_PATH_ENV, parse_temp_file, read_npu_temp_c};

use std::fmt;

/// Error returned by profiler I/O or trace parsing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub message: String,
}

impl Error {
    pub fn format(msg: impl Into<String>) -> Self {
        Self { message: msg.into() }
    }

    pub fn io(msg: impl Into<String>) -> Self {
        Self { message: msg.into() }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dx-profiler: {}", self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
