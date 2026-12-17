// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Thread-safe Perfetto profiler with zero cost when passed as `Option<&Profiler>::None`.

use crate::analyze::{ProfileSummary, analyze_records};
use crate::schema::{
    AsyncIoctlSpans, CounterSample, GraphMeta, HostOpKind, HostSpan, NpuSpan, PID_COUNTERS, PID_DRIVER, PID_HOST,
    PID_NPU, PROFILER_VERSION, TID_CTR_MEM, TID_CTR_TEMP, TID_CTR_TPOT, TID_CTR_TPS, TID_DRIVER_GAP, TID_DRIVER_IOCTL,
    TID_HOST_CPU, TID_NPU_FW, TokenStepRecord, TraceDocument, TraceEvent, TraceMetadata,
};
use crate::telemetry::read_npu_temp_c;
use crate::{Error, Result};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

#[derive(Debug)]
struct ProfilerInner {
    model_name: String,
    resident_lpddr5_bytes: u64,
    lpddr5_peak_bytes_per_sec: Option<f64>,
    poll_temp: bool,
    graphs: BTreeMap<String, GraphMeta>,
    npu_spans: Vec<NpuSpan>,
    host_spans: Vec<HostSpan>,
    counters: Vec<CounterSample>,
    token_steps: Vec<TokenStepRecord>,
    decode_tokens: u64,
    decode_wall_ms: f64,
}

/// Validate an explicitly supplied profile model label (`[A-Za-z0-9_-]`, 1..=64 ASCII bytes).
/// Rejects dots, path separators, whitespace, and punctuation so hostnames or paths cannot leak.
pub fn sanitize_model_label(raw: &str) -> Result<String> {
    if raw.is_empty() || raw.len() > 64 {
        return Err(Error::format("profile label must be 1..=64 ASCII characters"));
    }
    if !raw.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
        return Err(Error::format(
            "profile label may contain only ASCII letters, digits, '-' and '_' (no dots or paths)",
        ));
    }
    Ok(raw.to_owned())
}

/// Normalize NPU dispatch timings.
///
/// For single-op dispatches (`!(is_batch && batch_count > 1)`), hardware reports exact elapsed
/// firmware time (`fw_us = Some(fw_work_us)`) and host+driver dispatch overhead
/// (`ioctl_us = Some((wall_us - fw_work_us).max(0.0))`).
///
/// For concurrent multi-member batches (`is_batch && batch_count > 1`), hardware reports summed
/// per-member work (`fw_work_us`) across overlapping cores rather than wall-clock elapsed device
/// time. Leaving `fw_us = None` and `ioctl_us = None` avoids fabricating either an elapsed
/// firmware span or a driver/IRQ gap.
#[inline]
fn normalize_npu_timing(
    wall_us: f64,
    raw_fw_us: f64,
    is_batch: bool,
    batch_count: u32,
) -> (f64, Option<f64>, f64, Option<f64>) {
    let wall_us = wall_us.max(0.0);
    let fw_work_us = raw_fw_us.max(0.0);
    if is_batch && batch_count > 1 {
        (wall_us, None, fw_work_us, None)
    } else {
        (wall_us, Some(fw_work_us), fw_work_us, Some((wall_us - fw_work_us).max(0.0)))
    }
}

/// Zero-overhead-when-disabled profiler capturing NPU firmware spans, driver/ioctl gaps,
/// host CPU operator spans, and monotonic telemetry counters.
#[derive(Debug)]
pub struct Profiler {
    origin: Instant,
    inner: Mutex<ProfilerInner>,
}

impl Profiler {
    /// Create an enabled profiler anchored at the current monotonic instant.
    pub fn new(model_name: impl Into<String>) -> Self {
        Self {
            origin: Instant::now(),
            inner: Mutex::new(ProfilerInner {
                model_name: model_name.into(),
                resident_lpddr5_bytes: 0,
                lpddr5_peak_bytes_per_sec: None,
                poll_temp: true,
                graphs: BTreeMap::new(),
                npu_spans: Vec::new(),
                host_spans: Vec::new(),
                counters: Vec::new(),
                token_steps: Vec::new(),
                decode_tokens: 0,
                decode_wall_ms: 0.0,
            }),
        }
    }

    /// Enable or disable automatic sysfs temperature polling on token steps.
    pub fn set_poll_temperature(&self, enabled: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.poll_temp = enabled;
        }
    }

    /// Update the model label written into trace metadata and summaries.
    pub fn set_model_name(&self, name: impl Into<String>) {
        if let Ok(mut g) = self.inner.lock() {
            g.model_name = name.into();
        }
    }

    /// Set an optional measured reference peak memory bandwidth in GB/s for `% peak` reporting.
    /// Defaults to `None` (reports raw achieved GB/s without assuming an unsourced hardware peak).
    pub fn set_peak_bw_gbs(&self, peak_gbs: Option<f64>) {
        if let Ok(mut g) = self.inner.lock() {
            g.lpddr5_peak_bytes_per_sec = peak_gbs.filter(|v| v.is_finite() && *v > 0.0).map(|v| v * 1e9);
        }
    }

    /// Monotonic timestamp in microseconds relative to profiler start.
    #[inline]
    pub fn now_us(&self) -> f64 {
        self.origin.elapsed().as_secs_f64() * 1_000_000.0
    }

    /// Convert a monotonic [`Instant`] captured at a dispatch boundary into microseconds relative
    /// to profiler start.
    #[inline]
    pub fn us_since_origin(&self, at: Instant) -> f64 {
        at.saturating_duration_since(self.origin).as_secs_f64() * 1_000_000.0
    }

    /// Register static `.dxnn` weight/command/IO byte metadata for roofline bandwidth calculation.
    pub fn register_graph(&self, meta: GraphMeta) {
        if let Ok(mut g) = self.inner.lock() {
            g.graphs.insert(meta.name.clone(), meta);
        }
    }

    /// Inspect a `.dxnn` file on disk and register its metadata under `name`.
    pub fn register_dxnn_file(&self, name: impl Into<String>, path: &Path) -> Result<()> {
        let meta = GraphMeta::from_dxnn(name, path)?;
        self.register_graph(meta);
        Ok(())
    }

    /// Record resident LPDDR5 footprint and emit a synced memory counter sample.
    pub fn set_resident_bytes(&self, bytes: u64) {
        let ts = self.now_us();
        if let Ok(mut g) = self.inner.lock() {
            g.resident_lpddr5_bytes = bytes;
            g.counters.push(CounterSample {
                ts_us: ts,
                name: "lpddr5_mib".into(),
                tid: TID_CTR_MEM,
                key: "lpddr5_mib".into(),
                value: bytes as f64 / (1024.0 * 1024.0),
            });
        }
    }

    /// Record one NPU dispatch (`EXEC_SYNC`, `EXEC_BATCH`, or legacy submit) separating
    /// elapsed device time (`fw_us`), summed firmware work (`fw_work_us`), and driver gap (`wall_us - fw_us`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_npu_call(
        &self,
        graph: &str,
        start_us: f64,
        wall_us: f64,
        fw_us: f64,
        is_batch: bool,
        batch_count: u32,
        token_pos: Option<u32>,
    ) {
        let batch_count = batch_count.max(1);
        let (wall_us, fw_us, fw_work_us, ioctl_us) = normalize_npu_timing(wall_us, fw_us, is_batch, batch_count);
        if let Ok(mut g) = self.inner.lock() {
            let (weight_bytes, rmap_bytes, io_bytes) = match g.graphs.get(graph) {
                Some(meta) => (meta.weight_bytes, meta.rmap_bytes, meta.io_bytes()),
                None => (0, 0, 0),
            };
            g.npu_spans.push(NpuSpan {
                graph: graph.to_owned(),
                start_us,
                wall_us,
                fw_us,
                fw_work_us,
                ioctl_us,
                async_ioctls: None,
                weight_bytes,
                rmap_bytes,
                io_bytes,
                is_batch,
                batch_count,
                token_pos,
            });
        }
    }

    /// Record one NPU dispatch with explicit byte sizes (useful when no pre-registered graph exists).
    #[allow(clippy::too_many_arguments)]
    pub fn record_npu_call_with_bytes(
        &self,
        graph: &str,
        start_us: f64,
        wall_us: f64,
        fw_us: f64,
        weight_bytes: u64,
        rmap_bytes: u64,
        io_bytes: u64,
        is_batch: bool,
        batch_count: u32,
        token_pos: Option<u32>,
    ) {
        let batch_count = batch_count.max(1);
        let (wall_us, fw_us, fw_work_us, ioctl_us) = normalize_npu_timing(wall_us, fw_us, is_batch, batch_count);
        if let Ok(mut g) = self.inner.lock() {
            g.npu_spans.push(NpuSpan {
                graph: graph.to_owned(),
                start_us,
                wall_us,
                fw_us,
                fw_work_us,
                ioctl_us,
                async_ioctls: None,
                weight_bytes,
                rmap_bytes,
                io_bytes,
                is_batch,
                batch_count,
                token_pos,
            });
        }
    }

    /// Record one split async `--async-reap` NPU dispatch (`EXEC_SUBMIT` + `EXEC_WAIT`) retaining
    /// both ioctl intervals at their real timestamps, using their sum as aggregate ioctl duration,
    /// and leaving the driver/IRQ gap unspecified (`None`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_npu_call_async(
        &self,
        graph: &str,
        submit_start_us: f64,
        submit_dur_us: f64,
        wait_start_us: f64,
        wait_dur_us: f64,
        fw_us: f64,
        token_pos: Option<u32>,
    ) {
        let submit_dur_us = submit_dur_us.max(0.0);
        let wait_dur_us = wait_dur_us.max(0.0);
        let fw_us = fw_us.max(0.0);
        if let Ok(mut g) = self.inner.lock() {
            let (weight_bytes, rmap_bytes, io_bytes) = match g.graphs.get(graph) {
                Some(meta) => (meta.weight_bytes, meta.rmap_bytes, meta.io_bytes()),
                None => (0, 0, 0),
            };
            g.npu_spans.push(NpuSpan {
                graph: graph.to_owned(),
                start_us: submit_start_us,
                wall_us: submit_dur_us + wait_dur_us,
                fw_us: Some(fw_us),
                fw_work_us: fw_us,
                ioctl_us: None,
                async_ioctls: Some(AsyncIoctlSpans { submit_start_us, submit_dur_us, wait_start_us, wait_dur_us }),
                weight_bytes,
                rmap_bytes,
                io_bytes,
                is_batch: false,
                batch_count: 1,
                token_pos,
            });
        }
    }

    /// Record one split async `--async-reap` NPU dispatch with explicit byte sizes.
    #[allow(clippy::too_many_arguments)]
    pub fn record_npu_call_async_with_bytes(
        &self,
        graph: &str,
        submit_start_us: f64,
        submit_dur_us: f64,
        wait_start_us: f64,
        wait_dur_us: f64,
        fw_us: f64,
        weight_bytes: u64,
        rmap_bytes: u64,
        io_bytes: u64,
        token_pos: Option<u32>,
    ) {
        let submit_dur_us = submit_dur_us.max(0.0);
        let wait_dur_us = wait_dur_us.max(0.0);
        let fw_us = fw_us.max(0.0);
        if let Ok(mut g) = self.inner.lock() {
            g.npu_spans.push(NpuSpan {
                graph: graph.to_owned(),
                start_us: submit_start_us,
                wall_us: submit_dur_us + wait_dur_us,
                fw_us: Some(fw_us),
                fw_work_us: fw_us,
                ioctl_us: None,
                async_ioctls: Some(AsyncIoctlSpans { submit_start_us, submit_dur_us, wait_start_us, wait_dur_us }),
                weight_bytes,
                rmap_bytes,
                io_bytes,
                is_batch: false,
                batch_count: 1,
                token_pos,
            });
        }
    }

    /// Record one host CPU operator span.
    pub fn record_host_op(
        &self,
        kind: HostOpKind,
        label: impl Into<String>,
        start_us: f64,
        dur_us: f64,
        layer: Option<u32>,
        token_pos: Option<u32>,
    ) {
        if let Ok(mut g) = self.inner.lock() {
            g.host_spans.push(HostSpan {
                kind,
                label: label.into(),
                start_us,
                dur_us: dur_us.max(0.0),
                layer,
                token_pos,
            });
        }
    }

    /// Zero-cost RAII scope guard for host CPU operations.
    /// When `profiler` is `None`, performs zero clock reads, zero allocations, and zero locks.
    #[inline]
    pub fn scope_host<'a>(
        profiler: Option<&'a Profiler>,
        kind: HostOpKind,
        label: &'static str,
        layer: Option<u32>,
        token_pos: Option<u32>,
    ) -> HostScopeGuard<'a> {
        match profiler {
            Some(p) => HostScopeGuard {
                inner: Some(ActiveHostScope {
                    profiler: p,
                    kind,
                    label,
                    layer,
                    token_pos,
                    start_us: p.now_us(),
                    start: Instant::now(),
                }),
            },
            None => HostScopeGuard { inner: None },
        }
    }

    /// Record one completed token step and emit synced Perfetto counters (`tpot_ms`,
    /// rolling `tok_per_sec`, `lpddr5_mib`, and optional `temp_c`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_token_step(
        &self,
        token_pos: u32,
        stage: &str,
        wall_ms: f64,
        fw_ms: f64,
        runtime_ms: f64,
        host_cpu_ms: f64,
        resident_bytes: Option<u64>,
        temp_c: Option<f64>,
    ) {
        let ts = self.now_us();
        if let Ok(mut g) = self.inner.lock() {
            if let Some(bytes) = resident_bytes {
                g.resident_lpddr5_bytes = bytes;
            }
            let resident_mib = g.resident_lpddr5_bytes as f64 / (1024.0 * 1024.0);
            let measured_temp = temp_c.or_else(|| if g.poll_temp { read_npu_temp_c() } else { None });

            if stage == "decode" && wall_ms > 0.0 {
                g.decode_tokens += 1;
                g.decode_wall_ms += wall_ms;
                let rolling_tps = (g.decode_tokens as f64 * 1000.0) / g.decode_wall_ms;
                g.counters.push(CounterSample {
                    ts_us: ts,
                    name: "tpot_ms".into(),
                    tid: TID_CTR_TPOT,
                    key: "tpot_ms".into(),
                    value: wall_ms,
                });
                g.counters.push(CounterSample {
                    ts_us: ts,
                    name: "tok_per_sec".into(),
                    tid: TID_CTR_TPS,
                    key: "tok_per_sec".into(),
                    value: rolling_tps,
                });
            }
            if g.resident_lpddr5_bytes > 0 {
                g.counters.push(CounterSample {
                    ts_us: ts,
                    name: "lpddr5_mib".into(),
                    tid: TID_CTR_MEM,
                    key: "lpddr5_mib".into(),
                    value: resident_mib,
                });
            }
            if let Some(tc) = measured_temp {
                g.counters.push(CounterSample {
                    ts_us: ts,
                    name: "temp_c".into(),
                    tid: TID_CTR_TEMP,
                    key: "temp_c".into(),
                    value: tc,
                });
            }
            g.token_steps.push(TokenStepRecord {
                ts_us: ts,
                token_pos,
                stage: stage.to_owned(),
                wall_ms,
                fw_ms,
                runtime_ms,
                host_cpu_ms,
                resident_lpddr5_mib: resident_mib,
                temp_c: measured_temp,
            });
        }
    }

    /// Record an explicit chip temperature sample (useful in tests or external telemetry loops).
    pub fn record_temp_c(&self, temp_c: f64) {
        let ts = self.now_us();
        if let Ok(mut g) = self.inner.lock() {
            g.counters.push(CounterSample {
                ts_us: ts,
                name: "temp_c".into(),
                tid: TID_CTR_TEMP,
                key: "temp_c".into(),
                value: temp_c,
            });
        }
    }

    /// Build a complete Perfetto / Chrome Trace JSON document (`M`, `X`, `C` records).
    pub fn to_trace_document(&self) -> TraceDocument {
        let g = self.inner.lock().expect("profiler lock");
        let mut events = Vec::with_capacity(12 + g.npu_spans.len() * 3 + g.host_spans.len() + g.counters.len());

        // Process and thread metadata (`M`) records for clean Perfetto swimlanes.
        let meta_proc = |pid: u32, name: &str| TraceEvent {
            name: "process_name".into(),
            cat: None,
            ph: "M".into(),
            pid,
            tid: 0,
            ts: None,
            dur: None,
            args: Some(json!({ "name": name })),
        };
        let meta_thread = |pid: u32, tid: u32, name: &str| TraceEvent {
            name: "thread_name".into(),
            cat: None,
            ph: "M".into(),
            pid,
            tid,
            ts: None,
            dur: None,
            args: Some(json!({ "name": name })),
        };

        events.push(meta_proc(PID_NPU, "DX-M1 NPU Firmware"));
        events.push(meta_thread(PID_NPU, TID_NPU_FW, "fw_us"));
        events.push(meta_proc(PID_DRIVER, "DX-M1 Driver / PCIe"));
        events.push(meta_thread(PID_DRIVER, TID_DRIVER_IOCTL, "ioctl_wall"));
        events.push(meta_thread(PID_DRIVER, TID_DRIVER_GAP, "ioctl_gap_us"));
        events.push(meta_proc(PID_HOST, "Host CPU Ops"));
        events.push(meta_thread(PID_HOST, TID_HOST_CPU, "host_ops"));
        events.push(meta_proc(PID_COUNTERS, "Telemetry Counters"));
        events.push(meta_thread(PID_COUNTERS, TID_CTR_TEMP, "temp_c"));
        events.push(meta_thread(PID_COUNTERS, TID_CTR_MEM, "lpddr5_mib"));
        events.push(meta_thread(PID_COUNTERS, TID_CTR_TPOT, "tpot_ms"));
        events.push(meta_thread(PID_COUNTERS, TID_CTR_TPS, "tok_per_sec"));

        for s in &g.npu_spans {
            let dram_bytes = s.dram_bytes();
            let wall_bw_gbs = if s.wall_us > 0.0 { (dram_bytes as f64) / (s.wall_us * 1e-6) / 1e9 } else { 0.0 };
            if let (Some(ai), Some(fw_us)) = (s.async_ioctls, s.fw_us) {
                let bw_gbs = if fw_us > 0.0 { (dram_bytes as f64) / (fw_us * 1e-6) / 1e9 } else { 0.0 };
                events.push(TraceEvent {
                    name: s.graph.clone(),
                    cat: Some("npu_fw".into()),
                    ph: "X".into(),
                    pid: PID_NPU,
                    tid: TID_NPU_FW,
                    ts: Some(ai.submit_start_us + ai.submit_dur_us),
                    dur: Some(fw_us),
                    args: Some(json!({
                        "graph": s.graph,
                        "fw_us": fw_us,
                        "fw_work_us": s.fw_work_us,
                        "wall_us": s.wall_us,
                        "timing_mode": "async_split_ioctls",
                        "submit_start_us": ai.submit_start_us,
                        "submit_dur_us": ai.submit_dur_us,
                        "wait_start_us": ai.wait_start_us,
                        "wait_dur_us": ai.wait_dur_us,
                        "weight_bytes": s.weight_bytes,
                        "rmap_bytes": s.rmap_bytes,
                        "io_bytes": s.io_bytes,
                        "dram_bytes": dram_bytes,
                        "bw_gbs": bw_gbs,
                        "wall_bw_gbs": wall_bw_gbs,
                        "is_batch": false,
                        "batch_count": 1,
                        "token_pos": s.token_pos,
                    })),
                });
                events.push(TraceEvent {
                    name: format!("EXEC_SUBMIT {}", s.graph),
                    cat: Some("driver_ioctl".into()),
                    ph: "X".into(),
                    pid: PID_DRIVER,
                    tid: TID_DRIVER_IOCTL,
                    ts: Some(ai.submit_start_us),
                    dur: Some(ai.submit_dur_us),
                    args: Some(json!({
                        "graph": s.graph,
                        "phase": "submit",
                        "timing_mode": "async_split_ioctls",
                        "wall_us": s.wall_us,
                        "fw_us": fw_us,
                        "fw_work_us": s.fw_work_us,
                        "is_batch": false,
                        "batch_count": 1,
                        "token_pos": s.token_pos,
                    })),
                });
                events.push(TraceEvent {
                    name: format!("EXEC_WAIT {}", s.graph),
                    cat: Some("driver_ioctl".into()),
                    ph: "X".into(),
                    pid: PID_DRIVER,
                    tid: TID_DRIVER_IOCTL,
                    ts: Some(ai.wait_start_us),
                    dur: Some(ai.wait_dur_us),
                    args: Some(json!({
                        "graph": s.graph,
                        "phase": "wait",
                        "timing_mode": "async_split_ioctls",
                        "wall_us": s.wall_us,
                        "fw_us": fw_us,
                        "fw_work_us": s.fw_work_us,
                        "is_batch": false,
                        "batch_count": 1,
                        "token_pos": s.token_pos,
                    })),
                });
            } else if let (Some(fw_us), Some(ioctl_us)) = (s.fw_us, s.ioctl_us) {
                let bw_gbs = if fw_us > 0.0 { (dram_bytes as f64) / (fw_us * 1e-6) / 1e9 } else { 0.0 };
                let fw_start = s.start_us + ioctl_us * 0.5;
                events.push(TraceEvent {
                    name: s.graph.clone(),
                    cat: Some("npu_fw".into()),
                    ph: "X".into(),
                    pid: PID_NPU,
                    tid: TID_NPU_FW,
                    ts: Some(fw_start),
                    dur: Some(fw_us),
                    args: Some(json!({
                        "graph": s.graph,
                        "fw_us": fw_us,
                        "fw_work_us": s.fw_work_us,
                        "wall_us": s.wall_us,
                        "ioctl_us": ioctl_us,
                        "weight_bytes": s.weight_bytes,
                        "rmap_bytes": s.rmap_bytes,
                        "io_bytes": s.io_bytes,
                        "dram_bytes": dram_bytes,
                        "bw_gbs": bw_gbs,
                        "wall_bw_gbs": wall_bw_gbs,
                        "is_batch": s.is_batch,
                        "batch_count": s.batch_count,
                        "token_pos": s.token_pos,
                    })),
                });
                events.push(TraceEvent {
                    name: if s.is_batch { format!("EXEC_BATCH {}", s.graph) } else { format!("EXEC {}", s.graph) },
                    cat: Some("driver_ioctl".into()),
                    ph: "X".into(),
                    pid: PID_DRIVER,
                    tid: TID_DRIVER_IOCTL,
                    ts: Some(s.start_us),
                    dur: Some(s.wall_us),
                    args: Some(json!({
                        "graph": s.graph,
                        "wall_us": s.wall_us,
                        "fw_us": fw_us,
                        "fw_work_us": s.fw_work_us,
                        "ioctl_us": ioctl_us,
                        "is_batch": s.is_batch,
                        "batch_count": s.batch_count,
                        "token_pos": s.token_pos,
                    })),
                });
                if ioctl_us > 0.0 {
                    events.push(TraceEvent {
                        name: format!("gap {}", s.graph),
                        cat: Some("ioctl_gap".into()),
                        ph: "X".into(),
                        pid: PID_DRIVER,
                        tid: TID_DRIVER_GAP,
                        ts: Some(s.start_us),
                        dur: Some(ioctl_us),
                        args: Some(json!({
                            "graph": s.graph,
                            "ioctl_us": ioctl_us,
                            "wall_us": s.wall_us,
                            "fw_us": fw_us,
                            "token_pos": s.token_pos,
                        })),
                    });
                }
            } else {
                // Concurrent multi-member batch: elapsed device FW span and driver gap are unknown
                // because hardware reports summed member work (`fw_work_us`) while members overlap.
                // Export only the measured call wall span without fabricating `npu_fw` or `ioctl_gap`.
                events.push(TraceEvent {
                    name: format!("EXEC_BATCH {}", s.graph),
                    cat: Some("driver_ioctl".into()),
                    ph: "X".into(),
                    pid: PID_DRIVER,
                    tid: TID_DRIVER_IOCTL,
                    ts: Some(s.start_us),
                    dur: Some(s.wall_us),
                    args: Some(json!({
                        "graph": s.graph,
                        "wall_us": s.wall_us,
                        "fw_work_us": s.fw_work_us,
                        "timing_mode": "concurrent_batch_summed_work",
                        "weight_bytes": s.weight_bytes,
                        "rmap_bytes": s.rmap_bytes,
                        "io_bytes": s.io_bytes,
                        "dram_bytes": dram_bytes,
                        "wall_bw_gbs": wall_bw_gbs,
                        "is_batch": true,
                        "batch_count": s.batch_count,
                        "token_pos": s.token_pos,
                    })),
                });
            }
        }

        for h in &g.host_spans {
            events.push(TraceEvent {
                name: h.label.clone(),
                cat: Some("host_op".into()),
                ph: "X".into(),
                pid: PID_HOST,
                tid: TID_HOST_CPU,
                ts: Some(h.start_us),
                dur: Some(h.dur_us),
                args: Some(json!({
                    "op_kind": h.kind.as_str(),
                    "layer": h.layer,
                    "token_pos": h.token_pos,
                })),
            });
        }

        for c in &g.counters {
            events.push(TraceEvent {
                name: c.name.clone(),
                cat: Some("counter".into()),
                ph: "C".into(),
                pid: PID_COUNTERS,
                tid: c.tid,
                ts: Some(c.ts_us),
                dur: None,
                args: Some(json!({ &c.key: c.value })),
            });
        }

        TraceDocument {
            display_time_unit: "ms".into(),
            metadata: TraceMetadata {
                profiler: "dx-open-profiler".into(),
                version: PROFILER_VERSION,
                model: g.model_name.clone(),
                lpddr5_peak_bytes_per_sec: g.lpddr5_peak_bytes_per_sec,
                resident_lpddr5_bytes: g.resident_lpddr5_bytes,
            },
            trace_events: events,
        }
    }

    /// Serialize to Perfetto / Chrome Trace JSON string.
    pub fn export_perfetto_json(&self) -> Result<String> {
        serde_json::to_string_pretty(&self.to_trace_document()).map_err(|e| Error::format(e.to_string()))
    }

    /// Write Perfetto / Chrome Trace JSON to `path`.
    pub fn write_perfetto_json(&self, path: &Path) -> Result<()> {
        let json = self.export_perfetto_json()?;
        std::fs::write(path, json).map_err(|e| Error::io(format!("{}: {e}", path.display())))
    }

    /// Compute roofline bandwidth, hotspot tables, TPOT percentiles, and bottleneck tags.
    pub fn analyze(&self) -> ProfileSummary {
        let g = self.inner.lock().expect("profiler lock");
        analyze_records(
            &g.model_name,
            g.resident_lpddr5_bytes,
            g.lpddr5_peak_bytes_per_sec,
            &g.npu_spans,
            &g.host_spans,
            &g.counters,
            &g.token_steps,
        )
    }

    /// Write structured JSON roofline summary to `path`.
    pub fn write_summary_json(&self, path: &Path) -> Result<()> {
        let summary = self.analyze();
        let json = serde_json::to_string_pretty(&summary).map_err(|e| Error::format(e.to_string()))?;
        std::fs::write(path, json).map_err(|e| Error::io(format!("{}: {e}", path.display())))
    }
}

#[derive(Debug)]
struct ActiveHostScope<'a> {
    profiler: &'a Profiler,
    kind: HostOpKind,
    label: &'static str,
    layer: Option<u32>,
    token_pos: Option<u32>,
    start_us: f64,
    start: Instant,
}

/// RAII scope guard returned by [`Profiler::scope_host`].
#[derive(Debug)]
pub struct HostScopeGuard<'a> {
    inner: Option<ActiveHostScope<'a>>,
}

impl Drop for HostScopeGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(active) = self.inner.take() {
            let dur_us = active.start.elapsed().as_secs_f64() * 1_000_000.0;
            active.profiler.record_host_op(
                active.kind,
                active.label,
                active.start_us,
                dur_us,
                active.layer,
                active.token_pos,
            );
        }
    }
}
