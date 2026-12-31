// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Trace event and metadata types for DX-M1 Open Profiler v1.

use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Profiler schema version written into Perfetto trace metadata.
pub const PROFILER_VERSION: u32 = 1;

/// Perfetto synthetic process IDs separating hardware, driver, host CPU, and counters.
pub const PID_NPU: u32 = 1;
pub const PID_DRIVER: u32 = 2;
pub const PID_HOST: u32 = 3;
pub const PID_COUNTERS: u32 = 4;

/// Perfetto thread IDs inside each process swimlane.
pub const TID_NPU_FW: u32 = 1;
pub const TID_DRIVER_IOCTL: u32 = 1;
pub const TID_DRIVER_GAP: u32 = 2;
pub const TID_HOST_CPU: u32 = 1;
pub const TID_CTR_TEMP: u32 = 1;
pub const TID_CTR_MEM: u32 = 2;
pub const TID_CTR_TPOT: u32 = 3;
pub const TID_CTR_TPS: u32 = 4;

/// Categorized host CPU operator kinds executed alongside DX-M1 NPU projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostOpKind {
    RmsNorm,
    Rope,
    Attention,
    OutlierMatvec,
    Fwht,
    ShortConv,
    BankSwap,
    Sampling,
    #[serde(rename = "swiglu", alias = "swi_glu")]
    SwiGlu,
    Embed,
    Other,
}

impl HostOpKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RmsNorm => "rms_norm",
            Self::Rope => "rope",
            Self::Attention => "attention",
            Self::OutlierMatvec => "outlier_matvec",
            Self::Fwht => "fwht",
            Self::ShortConv => "short_conv",
            Self::BankSwap => "bank_swap",
            Self::Sampling => "sampling",
            Self::SwiGlu => "swiglu",
            Self::Embed => "embed",
            Self::Other => "other",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "rms_norm" => Self::RmsNorm,
            "rope" => Self::Rope,
            "attention" | "spin_kv_pool" => Self::Attention,
            "outlier_matvec" | "outlier_k8" => Self::OutlierMatvec,
            "fwht" | "hadamard" => Self::Fwht,
            "short_conv" | "deltanet" => Self::ShortConv,
            "bank_swap" => Self::BankSwap,
            "sampling" | "argmax" => Self::Sampling,
            "swiglu" => Self::SwiGlu,
            "embed" => Self::Embed,
            _ => Self::Other,
        }
    }
}

/// Static graph byte sizes extracted from a `.dxnn` v9 container header.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphMeta {
    pub name: String,
    pub weight_bytes: u64,
    pub rmap_bytes: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub commands: u32,
    pub is_batch: bool,
    pub batch_graphs: u32,
}

impl GraphMeta {
    /// Inspect a `.dxnn` v9 model file to record its exact weight, command, and I/O byte sizes.
    pub fn from_dxnn(name: impl Into<String>, path: &Path) -> Result<Self> {
        let model = dxnn::inspect(path).map_err(|e| Error::format(format!("{}: {e}", path.display())))?;
        Ok(Self::from_model(name, &model))
    }

    /// Build [`GraphMeta`] directly from an already parsed [`dxnn::Model`].
    pub fn from_model(name: impl Into<String>, model: &dxnn::Model) -> Self {
        Self {
            name: name.into(),
            weight_bytes: u64::from(model.weight.size),
            rmap_bytes: u64::from(model.rmap.size),
            input_bytes: u64::from(model.input_bytes),
            output_bytes: u64::from(model.output_bytes),
            commands: model.commands,
            is_batch: false,
            batch_graphs: 1,
        }
    }

    /// Total I/O transfer bytes (input + output).
    pub fn io_bytes(&self) -> u64 {
        self.input_bytes.saturating_add(self.output_bytes)
    }

    /// Total LPDDR5 traffic per invocation (weights + command stream + activations).
    pub fn dram_bytes(&self) -> u64 {
        self.weight_bytes
            .saturating_add(self.rmap_bytes)
            .saturating_add(self.input_bytes)
            .saturating_add(self.output_bytes)
    }
}

/// Separate `EXEC_SUBMIT` and `EXEC_WAIT` ioctl intervals captured under `--async-reap`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AsyncIoctlSpans {
    pub submit_start_us: f64,
    pub submit_dur_us: f64,
    pub wait_start_us: f64,
    pub wait_dur_us: f64,
}

/// One recorded NPU graph dispatch combining dispatch wall time (`wall_us`), measured single-op
/// elapsed device time (`fw_us`), summed member firmware work (`fw_work_us`), and single-op
/// host+driver gap (`ioctl_us`).
///
/// For concurrent multi-member batches (`is_batch && batch_count > 1`), firmware reports summed
/// per-member work (`fw_work_us`) rather than elapsed device time, so `fw_us` and `ioctl_us` are
/// `None` (unknown) instead of fabricated from `wall_us` and `fw_work_us`.
///
/// For split async `--async-reap` dispatches (`async_ioctls.is_some()`), `wall_us` holds the
/// summed `EXEC_SUBMIT` + `EXEC_WAIT` ioctl duration, `fw_us` holds the hardware-reported single-op
/// firmware time, `async_ioctls` retains both ioctl intervals at their real timestamps, and
/// `ioctl_us` is `None` (unspecified) because firmware runs across the userspace reap wait.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NpuSpan {
    pub graph: String,
    pub start_us: f64,
    pub wall_us: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fw_us: Option<f64>,
    #[serde(default)]
    pub fw_work_us: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ioctl_us: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_ioctls: Option<AsyncIoctlSpans>,
    pub weight_bytes: u64,
    pub rmap_bytes: u64,
    pub io_bytes: u64,
    pub is_batch: bool,
    pub batch_count: u32,
    pub token_pos: Option<u32>,
}

impl NpuSpan {
    pub fn is_concurrent_batch(&self) -> bool {
        self.is_batch && self.batch_count > 1
    }

    pub fn dram_bytes(&self) -> u64 {
        self.weight_bytes.saturating_add(self.rmap_bytes).saturating_add(self.io_bytes)
    }

    /// Elapsed call wall time in microseconds.
    ///
    /// For synchronous and concurrent-batch dispatches this equals `wall_us`. For split async
    /// `--async-reap` dispatches (`EXEC_SUBMIT` + userspace reap wait + `EXEC_WAIT`), this is
    /// the measured interval from `submit_start_us` to `wait_start_us + wait_dur_us` (at least
    /// `wall_us`), while `wall_us` preserves the summed ioctl duration (`submit_dur + wait_dur`).
    pub fn call_elapsed_us(&self) -> f64 {
        match self.async_ioctls {
            Some(ai) => ((ai.wait_start_us + ai.wait_dur_us) - ai.submit_start_us).max(self.wall_us).max(0.0),
            None => self.wall_us.max(0.0),
        }
    }
}

/// One recorded host CPU operator span.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostSpan {
    pub kind: HostOpKind,
    pub label: String,
    pub start_us: f64,
    pub dur_us: f64,
    pub layer: Option<u32>,
    pub token_pos: Option<u32>,
}

/// One time-series counter sample synced to the monotonic profiler clock.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CounterSample {
    pub ts_us: f64,
    pub name: String,
    pub tid: u32,
    pub key: String,
    pub value: f64,
}

/// Per-token step timing captured from prefill or decode loops.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenStepRecord {
    pub ts_us: f64,
    pub token_pos: u32,
    pub stage: String,
    pub wall_ms: f64,
    pub fw_ms: f64,
    pub runtime_ms: f64,
    pub host_cpu_ms: f64,
    pub resident_lpddr5_mib: f64,
    pub temp_c: Option<f64>,
}

/// Top-level Chrome Trace / Perfetto JSON metadata block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceMetadata {
    pub profiler: String,
    pub version: u32,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lpddr5_peak_bytes_per_sec: Option<f64>,
    pub resident_lpddr5_bytes: u64,
}

/// Standard Chrome Trace Event Format (`M`, `X`, `C`) record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceEvent {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cat: Option<String>,
    pub ph: String,
    pub pid: u32,
    pub tid: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ts: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dur: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<serde_json::Value>,
}

/// Top-level Chrome Trace / Perfetto JSON container.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceDocument {
    #[serde(rename = "displayTimeUnit")]
    pub display_time_unit: String,
    pub metadata: TraceMetadata,
    #[serde(rename = "traceEvents")]
    pub trace_events: Vec<TraceEvent>,
}
