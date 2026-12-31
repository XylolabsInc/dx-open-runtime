// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! LPDDR5 roofline, top-10 hotspot, TPOT percentile, and bottleneck analyzer.

use crate::schema::{AsyncIoctlSpans, CounterSample, HostOpKind, HostSpan, NpuSpan, TokenStepRecord, TraceDocument};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Automatic bottleneck classification for a graph or full run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BottleneckTag {
    #[serde(rename = "LPDDR5-bound")]
    Lpddr5Bound,
    #[serde(rename = "Launch/IRQ-bound")]
    LaunchIrqBound,
    #[serde(rename = "Host-CPU-bound")]
    HostCpuBound,
    #[serde(rename = "Concurrent-batch")]
    ConcurrentBatch,
    #[serde(rename = "Balanced")]
    Balanced,
}

impl BottleneckTag {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lpddr5Bound => "LPDDR5-bound",
            Self::LaunchIrqBound => "Launch/IRQ-bound",
            Self::HostCpuBound => "Host-CPU-bound",
            Self::ConcurrentBatch => "Concurrent-batch",
            Self::Balanced => "Balanced",
        }
    }
}

/// Aggregated hotspot row for one NPU graph name.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "GraphHotspotWire")]
pub struct GraphHotspot {
    pub name: String,
    pub calls: u64,
    pub total_wall_us: f64,
    /// Measured elapsed device firmware time (`None` for concurrent multi-member batches where
    /// only summed per-member work is reported).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_fw_us: Option<f64>,
    #[serde(default)]
    pub total_fw_work_us: f64,
    /// Measured host+driver dispatch gap over calls with a measured gap (`None` when none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_ioctl_us: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_fw_us: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_ioctl_us: Option<f64>,
    /// Number of calls for this graph with a measured host+driver dispatch gap.
    #[serde(default)]
    pub ioctl_measured_calls: u64,
    pub weight_bytes: u64,
    pub io_bytes: u64,
    pub dram_bytes: u64,
    /// Achieved LPDDR5 bandwidth over measured elapsed device time (`None` for concurrent batches).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub achieved_bw_gbs: Option<f64>,
    /// Lower-bound LPDDR5 throughput over total elapsed call wall time (`dram_bytes / call_elapsed_us`).
    #[serde(default)]
    pub wall_bw_gbs: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_bw_pct: Option<f64>,
    pub share_of_total_pct: f64,
    pub bottleneck: BottleneckTag,
}

#[derive(Deserialize)]
struct GraphHotspotWire {
    name: String,
    calls: u64,
    total_wall_us: f64,
    #[serde(default)]
    total_fw_us: Option<f64>,
    #[serde(default)]
    total_fw_work_us: f64,
    #[serde(default)]
    total_ioctl_us: Option<f64>,
    #[serde(default)]
    mean_fw_us: Option<f64>,
    #[serde(default)]
    mean_ioctl_us: Option<f64>,
    #[serde(default)]
    ioctl_measured_calls: Option<u64>,
    weight_bytes: u64,
    io_bytes: u64,
    dram_bytes: u64,
    #[serde(default)]
    achieved_bw_gbs: Option<f64>,
    #[serde(default)]
    wall_bw_gbs: f64,
    #[serde(default)]
    peak_bw_pct: Option<f64>,
    share_of_total_pct: f64,
    bottleneck: BottleneckTag,
}

impl From<GraphHotspotWire> for GraphHotspot {
    fn from(w: GraphHotspotWire) -> Self {
        // Legacy v8 summaries omitted `ioctl_measured_calls`; infer `calls` when a measured gap exists.
        let ioctl_measured_calls = match w.ioctl_measured_calls {
            Some(c) => c,
            None if w.total_ioctl_us.is_some() => w.calls,
            None => 0,
        };
        Self {
            name: w.name,
            calls: w.calls,
            total_wall_us: w.total_wall_us,
            total_fw_us: w.total_fw_us,
            total_fw_work_us: w.total_fw_work_us,
            total_ioctl_us: w.total_ioctl_us,
            mean_fw_us: w.mean_fw_us,
            mean_ioctl_us: w.mean_ioctl_us,
            ioctl_measured_calls,
            weight_bytes: w.weight_bytes,
            io_bytes: w.io_bytes,
            dram_bytes: w.dram_bytes,
            achieved_bw_gbs: w.achieved_bw_gbs,
            wall_bw_gbs: w.wall_bw_gbs,
            peak_bw_pct: w.peak_bw_pct,
            share_of_total_pct: w.share_of_total_pct,
            bottleneck: w.bottleneck,
        }
    }
}

/// Aggregated hotspot row for one host CPU operator label.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostHotspot {
    pub label: String,
    pub op_kind: HostOpKind,
    pub calls: u64,
    pub total_us: f64,
    pub mean_us: f64,
    pub max_us: f64,
    pub share_of_total_pct: f64,
}

/// Aggregated non-FW host gap row combining host CPU ops and driver/PCIe/IRQ gaps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostGapHotspot {
    pub source: String,
    pub label: String,
    pub calls: u64,
    pub total_us: f64,
    pub mean_us: f64,
    pub max_us: f64,
    pub share_of_total_pct: f64,
}

/// Decode TPOT percentile statistics.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TpotPercentiles {
    pub count: usize,
    pub mean_ms: f64,
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub mean_tok_per_sec: f64,
}

/// Complete roofline & hotspot summary produced from either live spans or a Perfetto JSON trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProfileSummary {
    pub model: String,
    pub total_wall_ms: f64,
    pub npu_fw_ms: f64,
    pub ioctl_gap_ms: f64,
    #[serde(default)]
    pub ioctl_gap_measured_calls: u64,
    #[serde(default)]
    pub ioctl_gap_unmeasured_calls: u64,
    #[serde(default)]
    pub batch_wall_ms: f64,
    #[serde(default)]
    pub batch_fw_work_ms: f64,
    pub host_cpu_ms: f64,
    pub npu_fw_pct: f64,
    pub ioctl_gap_pct: f64,
    #[serde(default)]
    pub batch_wall_pct: f64,
    pub host_cpu_pct: f64,
    pub aggregate_dram_bytes: u64,
    pub aggregate_weight_bytes: u64,
    /// Achieved LPDDR5 bandwidth over measured single-op elapsed firmware spans (`0.0` when none).
    pub aggregate_bw_gbs: f64,
    /// Wall-clock LPDDR5 throughput over concurrent multi-member batch calls (`None` when none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_wall_bw_gbs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aggregate_peak_bw_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lpddr5_peak_gbs: Option<f64>,
    pub resident_lpddr5_mib: f64,
    pub peak_temp_c: Option<f64>,
    pub mean_temp_c: Option<f64>,
    pub tpot: TpotPercentiles,
    pub overall_bottleneck: BottleneckTag,
    pub top_graphs: Vec<GraphHotspot>,
    pub top_host_ops: Vec<HostHotspot>,
    pub top_host_gaps: Vec<HostGapHotspot>,
}

/// Analyze live profiler records into a [`ProfileSummary`].
pub fn analyze_records(
    model: &str,
    resident_lpddr5_bytes: u64,
    peak_bytes_per_sec: Option<f64>,
    npu_spans: &[NpuSpan],
    host_spans: &[HostSpan],
    counters: &[CounterSample],
    token_steps: &[TokenStepRecord],
) -> ProfileSummary {
    let peak_gbs = peak_bytes_per_sec.filter(|v| v.is_finite() && *v > 0.0).map(|v| v / 1e9);

    let mut total_fw_us = 0.0f64;
    let mut total_ioctl_us = 0.0f64;
    let mut total_ioctl_measured_calls = 0u64;
    let mut total_ioctl_unmeasured_calls = 0u64;
    let mut total_batch_wall_us = 0.0f64;
    let mut total_batch_fw_work_us = 0.0f64;
    let mut measured_dram_bytes = 0u64;
    let mut batch_dram_bytes = 0u64;
    let mut total_dram_bytes = 0u64;
    let mut total_weight_bytes = 0u64;

    struct GraphAcc {
        calls: u64,
        fw_measured_calls: u64,
        fw_unmeasured_calls: u64,
        ioctl_measured_calls: u64,
        ioctl_unmeasured_calls: u64,
        wall_us: f64,
        call_elapsed_us: f64,
        accounted_us: f64,
        fw_us: f64,
        fw_work_us: f64,
        ioctl_us: f64,
        max_ioctl_us: f64,
        weight_bytes: u64,
        io_bytes: u64,
        dram_bytes: u64,
        total_dram_bytes: u64,
    }
    let mut graph_map: BTreeMap<&str, GraphAcc> = BTreeMap::new();
    for s in npu_spans {
        let dram = s.dram_bytes();
        let fw_work = if s.fw_work_us > 0.0 { s.fw_work_us } else { s.fw_us.unwrap_or(0.0) };
        let call_elapsed = s.call_elapsed_us();
        total_dram_bytes = total_dram_bytes.saturating_add(dram);
        total_weight_bytes = total_weight_bytes.saturating_add(s.weight_bytes);
        let entry = graph_map.entry(s.graph.as_str()).or_insert(GraphAcc {
            calls: 0,
            fw_measured_calls: 0,
            fw_unmeasured_calls: 0,
            ioctl_measured_calls: 0,
            ioctl_unmeasured_calls: 0,
            wall_us: 0.0,
            call_elapsed_us: 0.0,
            accounted_us: 0.0,
            fw_us: 0.0,
            fw_work_us: 0.0,
            ioctl_us: 0.0,
            max_ioctl_us: 0.0,
            weight_bytes: s.weight_bytes,
            io_bytes: s.io_bytes,
            dram_bytes: dram,
            total_dram_bytes: 0,
        });
        entry.calls += 1;
        entry.wall_us += s.wall_us;
        entry.call_elapsed_us += call_elapsed;
        entry.fw_work_us += fw_work;
        entry.weight_bytes = entry.weight_bytes.max(s.weight_bytes);
        entry.io_bytes = entry.io_bytes.max(s.io_bytes);
        entry.dram_bytes = entry.dram_bytes.max(dram);
        entry.total_dram_bytes = entry.total_dram_bytes.saturating_add(dram);
        if let Some(fw_us) = s.fw_us {
            total_fw_us += fw_us;
            measured_dram_bytes = measured_dram_bytes.saturating_add(dram);
            entry.fw_measured_calls += 1;
            entry.fw_us += fw_us;
            entry.accounted_us += fw_us;
            if let Some(ioctl_us) = s.ioctl_us {
                total_ioctl_us += ioctl_us;
                total_ioctl_measured_calls += 1;
                entry.ioctl_measured_calls += 1;
                entry.ioctl_us += ioctl_us;
                entry.accounted_us += ioctl_us;
                entry.max_ioctl_us = entry.max_ioctl_us.max(ioctl_us);
            } else {
                total_ioctl_unmeasured_calls += 1;
                entry.ioctl_unmeasured_calls += 1;
            }
        } else {
            total_batch_wall_us += s.wall_us;
            total_batch_fw_work_us += fw_work;
            total_ioctl_unmeasured_calls += 1;
            batch_dram_bytes = batch_dram_bytes.saturating_add(dram);
            entry.fw_unmeasured_calls += 1;
            entry.ioctl_unmeasured_calls += 1;
            entry.accounted_us += s.wall_us;
        }
    }

    struct HostAcc {
        op_kind: HostOpKind,
        calls: u64,
        total_us: f64,
        max_us: f64,
    }
    let mut total_host_us = 0.0f64;
    let mut host_map: BTreeMap<&str, HostAcc> = BTreeMap::new();
    for h in host_spans {
        let dur_us = if h.dur_us.is_finite() { h.dur_us.max(0.0) } else { 0.0 };
        total_host_us += dur_us;
        let entry = host_map.entry(h.label.as_str()).or_insert(HostAcc {
            op_kind: h.kind,
            calls: 0,
            total_us: 0.0,
            max_us: 0.0,
        });
        entry.calls += 1;
        entry.total_us += dur_us;
        entry.max_us = entry.max_us.max(dur_us);
    }

    let accounted_us = total_fw_us + total_ioctl_us + total_batch_wall_us + total_host_us;
    let pct = |part: f64| if accounted_us > 0.0 { (part / accounted_us) * 100.0 } else { 0.0 };
    let npu_fw_pct = pct(total_fw_us);
    let ioctl_gap_pct = pct(total_ioctl_us);
    let batch_wall_pct = pct(total_batch_wall_us);
    let host_cpu_pct = pct(total_host_us);

    let aggregate_bw_gbs =
        if total_fw_us > 0.0 { (measured_dram_bytes as f64) / (total_fw_us * 1e-6) / 1e9 } else { 0.0 };
    let batch_wall_bw_gbs =
        (total_batch_wall_us > 0.0).then_some((batch_dram_bytes as f64) / (total_batch_wall_us * 1e-6) / 1e9);
    let aggregate_peak_bw_pct = peak_gbs.filter(|_| total_fw_us > 0.0).map(|p| (aggregate_bw_gbs / p) * 100.0);

    let mut top_host_gaps: Vec<HostGapHotspot> = Vec::new();
    for (name, a) in &graph_map {
        if a.ioctl_measured_calls > 0 && a.ioctl_us > 0.0 {
            top_host_gaps.push(HostGapHotspot {
                source: "driver_irq".into(),
                label: format!("ioctl:{name}"),
                calls: a.ioctl_measured_calls,
                total_us: a.ioctl_us,
                mean_us: a.ioctl_us / (a.ioctl_measured_calls.max(1) as f64),
                max_us: a.max_ioctl_us,
                share_of_total_pct: pct(a.ioctl_us),
            });
        }
    }
    for (label, a) in &host_map {
        top_host_gaps.push(HostGapHotspot {
            source: a.op_kind.as_str().into(),
            label: (*label).to_owned(),
            calls: a.calls,
            total_us: a.total_us,
            mean_us: a.total_us / (a.calls.max(1) as f64),
            max_us: a.max_us,
            share_of_total_pct: pct(a.total_us),
        });
    }
    top_host_gaps.sort_by(|a, b| b.total_us.total_cmp(&a.total_us).then_with(|| a.label.cmp(&b.label)));
    top_host_gaps.truncate(10);

    let mut top_graphs: Vec<GraphHotspot> = graph_map
        .into_iter()
        .map(|(name, a)| {
            let calls_f = a.calls.max(1) as f64;
            let wall_bw_gbs = if a.call_elapsed_us > 0.0 {
                (a.total_dram_bytes as f64) / (a.call_elapsed_us * 1e-6) / 1e9
            } else {
                0.0
            };
            let exact_fw = a.fw_unmeasured_calls == 0 && a.fw_measured_calls > 0;
            let has_ioctl = a.ioctl_measured_calls > 0;
            let total_ioctl_us = has_ioctl.then_some(a.ioctl_us);
            let mean_ioctl_us = has_ioctl.then_some(a.ioctl_us / (a.ioctl_measured_calls as f64));
            let (total_fw_us, mean_fw_us, achieved_bw_gbs, peak_pct, bottleneck) = if exact_fw {
                let bw_gbs = if a.fw_us > 0.0 { (a.total_dram_bytes as f64) / (a.fw_us * 1e-6) / 1e9 } else { 0.0 };
                let peak_pct = peak_gbs.map(|p| (bw_gbs / p) * 100.0);
                let ioctl_ratio = if has_ioctl && a.accounted_us > 0.0 { a.ioctl_us / a.accounted_us } else { 0.0 };
                let bottleneck = if has_ioctl && ioctl_ratio >= 0.35 {
                    BottleneckTag::LaunchIrqBound
                } else if peak_pct.is_some_and(|p| p >= 50.0) {
                    BottleneckTag::Lpddr5Bound
                } else {
                    BottleneckTag::Balanced
                };
                (Some(a.fw_us), Some(a.fw_us / calls_f), Some(bw_gbs), peak_pct, bottleneck)
            } else {
                (None, None, None, None, BottleneckTag::ConcurrentBatch)
            };
            GraphHotspot {
                name: name.to_owned(),
                calls: a.calls,
                total_wall_us: a.wall_us,
                total_fw_us,
                total_fw_work_us: a.fw_work_us,
                total_ioctl_us,
                mean_fw_us,
                mean_ioctl_us,
                ioctl_measured_calls: a.ioctl_measured_calls,
                weight_bytes: a.weight_bytes,
                io_bytes: a.io_bytes,
                dram_bytes: a.dram_bytes,
                achieved_bw_gbs,
                wall_bw_gbs,
                peak_bw_pct: peak_pct,
                share_of_total_pct: pct(a.accounted_us),
                bottleneck,
            }
        })
        .collect();
    top_graphs.sort_by(|a, b| b.total_wall_us.total_cmp(&a.total_wall_us).then_with(|| a.name.cmp(&b.name)));
    top_graphs.truncate(10);

    let mut top_host_ops: Vec<HostHotspot> = host_map
        .into_iter()
        .map(|(label, a)| HostHotspot {
            label: label.to_owned(),
            op_kind: a.op_kind,
            calls: a.calls,
            total_us: a.total_us,
            mean_us: a.total_us / (a.calls.max(1) as f64),
            max_us: a.max_us,
            share_of_total_pct: pct(a.total_us),
        })
        .collect();
    top_host_ops.sort_by(|a, b| b.total_us.total_cmp(&a.total_us).then_with(|| a.label.cmp(&b.label)));
    top_host_ops.truncate(10);

    // Collect TPOT samples from decode token steps or fallback to `tpot_ms` counter samples.
    let mut tpots: Vec<f64> =
        token_steps.iter().filter(|s| s.stage == "decode" && s.wall_ms > 0.0).map(|s| s.wall_ms).collect();
    if tpots.is_empty() {
        tpots = counters.iter().filter(|c| c.key == "tpot_ms" && c.value > 0.0).map(|c| c.value).collect();
    }
    let tpot = compute_tpot_percentiles(&mut tpots);

    // Collect chip temperature samples.
    let temps: Vec<f64> =
        counters.iter().filter(|c| c.key == "temp_c" && c.value.is_finite()).map(|c| c.value).collect();
    let (peak_temp_c, mean_temp_c) = if temps.is_empty() {
        (None, None)
    } else {
        let peak = temps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean = temps.iter().sum::<f64>() / temps.len() as f64;
        (Some(peak), Some(mean))
    };

    let overall_bottleneck = classify_overall(npu_fw_pct, ioctl_gap_pct, host_cpu_pct, aggregate_peak_bw_pct);

    ProfileSummary {
        model: model.to_owned(),
        total_wall_ms: accounted_us / 1000.0,
        npu_fw_ms: total_fw_us / 1000.0,
        ioctl_gap_ms: total_ioctl_us / 1000.0,
        ioctl_gap_measured_calls: total_ioctl_measured_calls,
        ioctl_gap_unmeasured_calls: total_ioctl_unmeasured_calls,
        batch_wall_ms: total_batch_wall_us / 1000.0,
        batch_fw_work_ms: total_batch_fw_work_us / 1000.0,
        host_cpu_ms: total_host_us / 1000.0,
        npu_fw_pct,
        ioctl_gap_pct,
        batch_wall_pct,
        host_cpu_pct,
        aggregate_dram_bytes: total_dram_bytes,
        aggregate_weight_bytes: total_weight_bytes,
        aggregate_bw_gbs,
        batch_wall_bw_gbs,
        aggregate_peak_bw_pct,
        lpddr5_peak_gbs: peak_gbs,
        resident_lpddr5_mib: resident_lpddr5_bytes as f64 / (1024.0 * 1024.0),
        peak_temp_c,
        mean_temp_c,
        tpot,
        overall_bottleneck,
        top_graphs,
        top_host_ops,
        top_host_gaps,
    }
}

/// Parse any Perfetto / Chrome Trace JSON exported by Rust `dx-profiler`
/// and compute its [`ProfileSummary`]. Uses `metadata.lpddr5_peak_bytes_per_sec` when present.
pub fn analyze_trace_json(raw_json: &str) -> Result<ProfileSummary> {
    analyze_trace_json_with_peak(raw_json, None)
}

/// Like [`analyze_trace_json`], with an optional user-supplied reference peak bandwidth in GB/s
/// overriding the trace metadata.
pub fn analyze_trace_json_with_peak(raw_json: &str, peak_bw_gbs: Option<f64>) -> Result<ProfileSummary> {
    let doc: TraceDocument = serde_json::from_str(raw_json).map_err(|e| Error::format(format!("trace JSON: {e}")))?;
    let mut npu_spans = Vec::new();
    let mut host_spans = Vec::new();
    let mut counters = Vec::new();

    for ev in &doc.trace_events {
        match ev.ph.as_str() {
            "X" => {
                let cat = ev.cat.as_deref().unwrap_or("");
                let ts = ev.ts.unwrap_or(0.0);
                let dur = ev.dur.unwrap_or(0.0);
                let args = ev.args.as_ref();
                if cat == "npu_fw" {
                    let arg_f = |k: &str, def: f64| args.and_then(|a| a.get(k)).and_then(|v| v.as_f64()).unwrap_or(def);
                    let arg_u = |k: &str| args.and_then(|a| a.get(k)).and_then(|v| v.as_u64()).unwrap_or(0);
                    let is_batch = args.and_then(|a| a.get("is_batch")).and_then(|v| v.as_bool()).unwrap_or(false);
                    let batch_count = arg_u("batch_count").max(1) as u32;
                    let raw_fw = arg_f("fw_us", dur).max(0.0);
                    let wall_us = arg_f("wall_us", raw_fw).max(0.0);
                    let fw_work_us = arg_f("fw_work_us", raw_fw).max(0.0);
                    let is_async_split =
                        args.and_then(|a| a.get("timing_mode")).and_then(|v| v.as_str()) == Some("async_split_ioctls");
                    let (fw_us, ioctl_us, async_ioctls) = if is_batch && batch_count > 1 {
                        (None, None, None)
                    } else if is_async_split {
                        let ai = match (
                            args.and_then(|a| a.get("submit_start_us")).and_then(|v| v.as_f64()),
                            args.and_then(|a| a.get("submit_dur_us")).and_then(|v| v.as_f64()),
                            args.and_then(|a| a.get("wait_start_us")).and_then(|v| v.as_f64()),
                            args.and_then(|a| a.get("wait_dur_us")).and_then(|v| v.as_f64()),
                        ) {
                            (Some(ss), Some(sd), Some(ws), Some(wd)) => Some(AsyncIoctlSpans {
                                submit_start_us: ss,
                                submit_dur_us: sd.max(0.0),
                                wait_start_us: ws,
                                wait_dur_us: wd.max(0.0),
                            }),
                            _ => args.and_then(|a| a.get("call_elapsed_us")).and_then(|v| v.as_f64()).map(|el| {
                                AsyncIoctlSpans {
                                    submit_start_us: ts,
                                    submit_dur_us: 0.0,
                                    wait_start_us: ts,
                                    wait_dur_us: el.max(wall_us),
                                }
                            }),
                        };
                        (Some(raw_fw), None, ai)
                    } else {
                        (Some(raw_fw), Some(arg_f("ioctl_us", (wall_us - raw_fw).max(0.0)).max(0.0)), None)
                    };
                    let graph =
                        args.and_then(|a| a.get("graph")).and_then(|v| v.as_str()).unwrap_or(&ev.name).to_owned();
                    npu_spans.push(NpuSpan {
                        graph,
                        start_us: ts,
                        wall_us,
                        fw_us,
                        fw_work_us,
                        ioctl_us,
                        async_ioctls,
                        weight_bytes: arg_u("weight_bytes"),
                        rmap_bytes: arg_u("rmap_bytes"),
                        io_bytes: arg_u("io_bytes"),
                        is_batch,
                        batch_count,
                        token_pos: args.and_then(|a| a.get("token_pos")).and_then(|v| v.as_u64()).map(|v| v as u32),
                    });
                } else if cat == "driver_ioctl"
                    && args.and_then(|a| a.get("timing_mode")).and_then(|v| v.as_str()) == Some("async_split_ioctls")
                    && args.and_then(|a| a.get("phase")).and_then(|v| v.as_str()) == Some("wait")
                    && (args.and_then(|a| a.get("call_elapsed_us")).is_some()
                        || args.and_then(|a| a.get("submit_start_us")).is_some()
                        || args.and_then(|a| a.get("dram_bytes")).is_some())
                {
                    let arg_f = |k: &str, def: f64| args.and_then(|a| a.get(k)).and_then(|v| v.as_f64()).unwrap_or(def);
                    let arg_u = |k: &str| args.and_then(|a| a.get(k)).and_then(|v| v.as_u64()).unwrap_or(0);
                    let raw_fw = arg_f("fw_us", 0.0).max(0.0);
                    let wall_us = arg_f("wall_us", dur).max(0.0);
                    let fw_work_us = arg_f("fw_work_us", raw_fw).max(0.0);
                    let ai = match (
                        args.and_then(|a| a.get("submit_start_us")).and_then(|v| v.as_f64()),
                        args.and_then(|a| a.get("submit_dur_us")).and_then(|v| v.as_f64()),
                        args.and_then(|a| a.get("wait_start_us")).and_then(|v| v.as_f64()),
                        args.and_then(|a| a.get("wait_dur_us")).and_then(|v| v.as_f64()),
                    ) {
                        (Some(ss), Some(sd), Some(ws), Some(wd)) => Some(AsyncIoctlSpans {
                            submit_start_us: ss,
                            submit_dur_us: sd.max(0.0),
                            wait_start_us: ws,
                            wait_dur_us: wd.max(0.0),
                        }),
                        _ => args.and_then(|a| a.get("call_elapsed_us")).and_then(|v| v.as_f64()).map(|el| {
                            AsyncIoctlSpans {
                                submit_start_us: ts,
                                submit_dur_us: 0.0,
                                wait_start_us: ts,
                                wait_dur_us: el.max(wall_us),
                            }
                        }),
                    };
                    let start_us = ai.map_or(ts, |a| a.submit_start_us);
                    let graph =
                        args.and_then(|a| a.get("graph")).and_then(|v| v.as_str()).unwrap_or(&ev.name).to_owned();
                    npu_spans.push(NpuSpan {
                        graph,
                        start_us,
                        wall_us,
                        fw_us: Some(raw_fw),
                        fw_work_us,
                        ioctl_us: None,
                        async_ioctls: ai,
                        weight_bytes: arg_u("weight_bytes"),
                        rmap_bytes: arg_u("rmap_bytes"),
                        io_bytes: arg_u("io_bytes"),
                        is_batch: false,
                        batch_count: 1,
                        token_pos: args.and_then(|a| a.get("token_pos")).and_then(|v| v.as_u64()).map(|v| v as u32),
                    });
                } else if cat == "driver_ioctl"
                    && args.and_then(|a| a.get("is_batch")).and_then(|v| v.as_bool()).unwrap_or(false)
                    && args.and_then(|a| a.get("batch_count")).and_then(|v| v.as_u64()).unwrap_or(1) > 1
                    && args.and_then(|a| a.get("fw_us")).is_none()
                {
                    let arg_f = |k: &str, def: f64| args.and_then(|a| a.get(k)).and_then(|v| v.as_f64()).unwrap_or(def);
                    let arg_u = |k: &str| args.and_then(|a| a.get(k)).and_then(|v| v.as_u64()).unwrap_or(0);
                    let batch_count = arg_u("batch_count").max(1) as u32;
                    let wall_us = arg_f("wall_us", dur).max(0.0);
                    let fw_work_us = arg_f("fw_work_us", 0.0).max(0.0);
                    let graph =
                        args.and_then(|a| a.get("graph")).and_then(|v| v.as_str()).unwrap_or(&ev.name).to_owned();
                    npu_spans.push(NpuSpan {
                        graph,
                        start_us: ts,
                        wall_us,
                        fw_us: None,
                        fw_work_us,
                        ioctl_us: None,
                        async_ioctls: None,
                        weight_bytes: arg_u("weight_bytes"),
                        rmap_bytes: arg_u("rmap_bytes"),
                        io_bytes: arg_u("io_bytes"),
                        is_batch: true,
                        batch_count,
                        token_pos: args.and_then(|a| a.get("token_pos")).and_then(|v| v.as_u64()).map(|v| v as u32),
                    });
                } else if cat == "host_op" {
                    let kind = args
                        .and_then(|a| a.get("op_kind"))
                        .and_then(|v| v.as_str())
                        .map(HostOpKind::parse)
                        .unwrap_or(HostOpKind::Other);
                    host_spans.push(HostSpan {
                        kind,
                        label: ev.name.clone(),
                        start_us: ts,
                        dur_us: if dur.is_finite() { dur.max(0.0) } else { 0.0 },
                        layer: args.and_then(|a| a.get("layer")).and_then(|v| v.as_u64()).map(|v| v as u32),
                        token_pos: args.and_then(|a| a.get("token_pos")).and_then(|v| v.as_u64()).map(|v| v as u32),
                    });
                }
            }
            "C" => {
                let ts = ev.ts.unwrap_or(0.0);
                if let Some(obj) = ev.args.as_ref().and_then(|a| a.as_object()) {
                    for (k, v) in obj {
                        if let Some(val) = v.as_f64() {
                            counters.push(CounterSample {
                                ts_us: ts,
                                name: ev.name.clone(),
                                tid: ev.tid,
                                key: k.clone(),
                                value: val,
                            });
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let peak_bps =
        peak_bw_gbs.filter(|v| v.is_finite() && *v > 0.0).map(|v| v * 1e9).or(doc.metadata.lpddr5_peak_bytes_per_sec);

    Ok(analyze_records(
        &doc.metadata.model,
        doc.metadata.resident_lpddr5_bytes,
        peak_bps,
        &npu_spans,
        &host_spans,
        &counters,
        &[],
    ))
}

fn classify_overall(npu_fw_pct: f64, ioctl_gap_pct: f64, host_cpu_pct: f64, peak_bw_pct: Option<f64>) -> BottleneckTag {
    if host_cpu_pct >= 30.0 && host_cpu_pct >= ioctl_gap_pct && host_cpu_pct >= npu_fw_pct * 0.6 {
        BottleneckTag::HostCpuBound
    } else if ioctl_gap_pct >= 25.0 && ioctl_gap_pct >= host_cpu_pct {
        BottleneckTag::LaunchIrqBound
    } else if npu_fw_pct >= 50.0 || peak_bw_pct.is_some_and(|p| p >= 50.0) {
        BottleneckTag::Lpddr5Bound
    } else {
        BottleneckTag::Balanced
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = (p / 100.0) * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn compute_tpot_percentiles(samples: &mut [f64]) -> TpotPercentiles {
    if samples.is_empty() {
        return TpotPercentiles::default();
    }
    samples.sort_by(f64::total_cmp);
    let sum: f64 = samples.iter().sum();
    let mean_ms = sum / samples.len() as f64;
    let mean_tok_per_sec = if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 };
    TpotPercentiles {
        count: samples.len(),
        mean_ms,
        min_ms: samples[0],
        p50_ms: percentile_sorted(samples, 50.0),
        p95_ms: percentile_sorted(samples, 95.0),
        p99_ms: percentile_sorted(samples, 99.0),
        max_ms: *samples.last().unwrap_or(&0.0),
        mean_tok_per_sec,
    }
}

impl ProfileSummary {
    /// Render a clean human-readable CLI roofline & hotspot summary table.
    pub fn format_table(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "=== DX-M1 Open Profiler Summary: {} ===", self.model);
        let total_gap_calls = self.ioctl_gap_measured_calls + self.ioctl_gap_unmeasured_calls;
        let gap_part = if self.ioctl_gap_measured_calls == 0 && self.ioctl_gap_unmeasured_calls > 0 {
            format!("Driver/IRQ Gap=n/a (0/{total_gap_calls} measured)")
        } else if self.ioctl_gap_unmeasured_calls > 0 {
            format!(
                "Driver/IRQ Gap={:.2} ms ({:.1}%, {}/{} measured)",
                self.ioctl_gap_ms, self.ioctl_gap_pct, self.ioctl_gap_measured_calls, total_gap_calls
            )
        } else {
            format!("Driver/IRQ Gap={:.2} ms ({:.1}%)", self.ioctl_gap_ms, self.ioctl_gap_pct)
        };
        if self.batch_wall_ms > 0.0 {
            let _ = writeln!(
                s,
                "Breakdown  : total={:.2} ms | NPU FW={:.2} ms ({:.1}%) | {} | Batch Wall={:.2} ms ({:.1}%, work={:.2} ms, gap=n/a) | Host CPU={:.2} ms ({:.1}%)",
                self.total_wall_ms,
                self.npu_fw_ms,
                self.npu_fw_pct,
                gap_part,
                self.batch_wall_ms,
                self.batch_wall_pct,
                self.batch_fw_work_ms,
                self.host_cpu_ms,
                self.host_cpu_pct,
            );
        } else {
            let _ = writeln!(
                s,
                "Breakdown  : total={:.2} ms | NPU FW={:.2} ms ({:.1}%) | {} | Host CPU={:.2} ms ({:.1}%)",
                self.total_wall_ms, self.npu_fw_ms, self.npu_fw_pct, gap_part, self.host_cpu_ms, self.host_cpu_pct,
            );
        }
        if let (Some(peak_gbs), Some(peak_pct)) = (self.lpddr5_peak_gbs, self.aggregate_peak_bw_pct) {
            let _ = writeln!(
                s,
                "Roofline   : achieved={:.2} / {:.1} GB/s ({:.1}% peak) | DRAM traffic={:.2} MiB (weights={:.2} MiB) | resident={:.1} MiB",
                self.aggregate_bw_gbs,
                peak_gbs,
                peak_pct,
                self.aggregate_dram_bytes as f64 / (1024.0 * 1024.0),
                self.aggregate_weight_bytes as f64 / (1024.0 * 1024.0),
                self.resident_lpddr5_mib,
            );
        } else {
            let _ = writeln!(
                s,
                "Roofline   : achieved={:.2} GB/s | DRAM traffic={:.2} MiB (weights={:.2} MiB) | resident={:.1} MiB",
                self.aggregate_bw_gbs,
                self.aggregate_dram_bytes as f64 / (1024.0 * 1024.0),
                self.aggregate_weight_bytes as f64 / (1024.0 * 1024.0),
                self.resident_lpddr5_mib,
            );
        }
        if self.tpot.count > 0 {
            let _ = writeln!(
                s,
                "TPOT ({:>3}) : mean={:.3} ms | p50={:.3} ms | p95={:.3} ms | p99={:.3} ms | rate={:.2} tokens/s",
                self.tpot.count,
                self.tpot.mean_ms,
                self.tpot.p50_ms,
                self.tpot.p95_ms,
                self.tpot.p99_ms,
                self.tpot.mean_tok_per_sec,
            );
        }
        if let (Some(mean_t), Some(peak_t)) = (self.mean_temp_c, self.peak_temp_c) {
            let _ = writeln!(s, "Thermal    : mean={mean_t:.1} C | peak={peak_t:.1} C");
        }
        let _ = writeln!(s, "Bottleneck : {}", self.overall_bottleneck.as_str());

        if !self.top_graphs.is_empty() {
            let _ = writeln!(s, "\nTop-10 Hotspot Graphs:");
            let _ = writeln!(
                s,
                "{:<28} {:>6} {:>9} {:>9} {:>13} {:>9} {:>7} {:<16}",
                "Graph", "Calls", "Wall(ms)", "FW(ms)", "Gap(ms)", "BW(GB/s)", "Share%", "Tag"
            );
            for g in &self.top_graphs {
                let fw_cell = g.total_fw_us.map_or_else(|| "n/a".into(), |v| format!("{:.3}", v / 1000.0));
                let measured = if g.ioctl_measured_calls == 0 && g.total_ioctl_us.is_some() {
                    g.calls
                } else {
                    g.ioctl_measured_calls
                };
                let gap_cell = match g.total_ioctl_us {
                    None => "n/a".into(),
                    Some(v) if measured < g.calls => {
                        format!("{:.3}({}/{})", v / 1000.0, measured, g.calls)
                    }
                    Some(v) => format!("{:.3}", v / 1000.0),
                };
                let bw_cell = g.achieved_bw_gbs.map_or_else(|| "n/a".into(), |v| format!("{v:.2}"));
                let _ = writeln!(
                    s,
                    "{:<28} {:>6} {:>9.3} {:>9} {:>13} {:>9} {:>6.1}% {:<16}",
                    truncate(&g.name, 28),
                    g.calls,
                    g.total_wall_us / 1000.0,
                    fw_cell,
                    gap_cell,
                    bw_cell,
                    g.share_of_total_pct,
                    g.bottleneck.as_str(),
                );
            }
        }

        if !self.top_host_gaps.is_empty() {
            let _ = writeln!(s, "\nTop-10 Host Gaps (CPU Ops & Driver/IRQ):");
            let _ = writeln!(
                s,
                "{:<28} {:<15} {:>6} {:>9} {:>9} {:>9} {:>7}",
                "Gap / Op", "Source", "Calls", "Total(ms)", "Mean(us)", "Max(us)", "Share%"
            );
            for h in &self.top_host_gaps {
                let _ = writeln!(
                    s,
                    "{:<28} {:<15} {:>6} {:>9.3} {:>9.1} {:>9.1} {:>6.1}%",
                    truncate(&h.label, 28),
                    h.source,
                    h.calls,
                    h.total_us / 1000.0,
                    h.mean_us,
                    h.max_us,
                    h.share_of_total_pct,
                );
            }
        }
        s
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
        out.push('~');
        out
    }
}
