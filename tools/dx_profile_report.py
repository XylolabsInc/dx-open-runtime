#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Offline Perfetto / Chrome Trace roofline and hotspot analyzer for DEEPX DX-M1.

Reads trace JSON emitted by Rust `dx_open_llm --profile <trace.json>`, `dx_open_prof`,
or the C++20 header `runtime/include/dx_profiler.hpp` and produces:
  - NPU FW % vs Driver/PCIe/IRQ Gap % vs Host CPU Op % breakdown
  - Achieved LPDDR5 bandwidth in GB/s (and optional % of peak when `--peak-bw-gbs` is supplied)
  - Top-10 hotspot graphs and Top-10 host gaps (CPU ops + driver/IRQ gaps)
  - Decode TPOT p50/p95/p99 percentiles and chip thermal summary
  - Automatic bottleneck classification (LPDDR5-bound, Launch/IRQ-bound, Host-CPU-bound, Balanced)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def percentile_sorted(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (p / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def classify_overall(
    npu_fw_pct: float,
    ioctl_gap_pct: float,
    host_cpu_pct: float,
    peak_bw_pct: float | None,
) -> str:
    if host_cpu_pct >= 30.0 and host_cpu_pct >= ioctl_gap_pct and host_cpu_pct >= npu_fw_pct * 0.6:
        return "Host-CPU-bound"
    if ioctl_gap_pct >= 25.0 and ioctl_gap_pct >= host_cpu_pct:
        return "Launch/IRQ-bound"
    if npu_fw_pct >= 50.0 or (peak_bw_pct is not None and peak_bw_pct >= 50.0):
        return "LPDDR5-bound"
    return "Balanced"


def analyze_trace(doc: dict[str, Any], peak_bw_gbs: float | None = None) -> dict[str, Any]:
    meta = doc.get("metadata") or {}
    model = str(meta.get("model", "unknown"))
    peak_gbs: float | None = None
    if peak_bw_gbs is not None and math.isfinite(peak_bw_gbs) and peak_bw_gbs > 0.0:
        peak_gbs = float(peak_bw_gbs)
    elif meta.get("lpddr5_peak_bytes_per_sec") is not None:
        raw_bps = float(meta["lpddr5_peak_bytes_per_sec"])
        if math.isfinite(raw_bps) and raw_bps > 0.0:
            peak_gbs = raw_bps / 1e9
    resident_bytes = int(meta.get("resident_lpddr5_bytes", 0))

    events = doc.get("traceEvents")
    if not isinstance(events, list):
        raise ValueError("trace JSON missing traceEvents array")

    graph_acc: dict[str, dict[str, Any]] = {}
    host_acc: dict[str, dict[str, Any]] = {}
    tpot_samples: list[float] = []
    temp_samples: list[float] = []

    total_fw_us = 0.0
    total_ioctl_us = 0.0
    total_ioctl_measured_calls = 0
    total_ioctl_unmeasured_calls = 0
    total_batch_wall_us = 0.0
    total_batch_fw_work_us = 0.0
    total_host_us = 0.0
    measured_dram_bytes = 0
    batch_dram_bytes = 0
    total_dram_bytes = 0
    total_weight_bytes = 0

    def record_npu_span(
        name: str,
        wall_us: float,
        call_elapsed_us: float,
        fw_us: float | None,
        fw_work_us: float,
        ioctl_us: float | None,
        weight_bytes: int,
        io_bytes: int,
        dram: int,
    ) -> None:
        nonlocal total_fw_us, total_ioctl_us, total_ioctl_measured_calls, total_ioctl_unmeasured_calls
        nonlocal total_batch_wall_us, total_batch_fw_work_us
        nonlocal measured_dram_bytes, batch_dram_bytes, total_dram_bytes, total_weight_bytes
        total_dram_bytes += dram
        total_weight_bytes += weight_bytes
        g = graph_acc.setdefault(
            name,
            {
                "calls": 0,
                "fw_measured_calls": 0,
                "fw_unmeasured_calls": 0,
                "ioctl_measured_calls": 0,
                "ioctl_unmeasured_calls": 0,
                "wall_us": 0.0,
                "call_elapsed_us": 0.0,
                "accounted_us": 0.0,
                "fw_us": 0.0,
                "fw_work_us": 0.0,
                "ioctl_us": 0.0,
                "max_ioctl_us": 0.0,
                "weight_bytes": 0,
                "io_bytes": 0,
                "dram_bytes": 0,
                "total_dram_bytes": 0,
            },
        )
        g["calls"] += 1
        g["wall_us"] += wall_us
        g["call_elapsed_us"] += max(wall_us, call_elapsed_us)
        g["fw_work_us"] += fw_work_us
        g["weight_bytes"] = max(g["weight_bytes"], weight_bytes)
        g["io_bytes"] = max(g["io_bytes"], io_bytes)
        g["dram_bytes"] = max(g["dram_bytes"], dram)
        g["total_dram_bytes"] += dram
        if fw_us is not None:
            total_fw_us += fw_us
            measured_dram_bytes += dram
            g["fw_measured_calls"] += 1
            g["fw_us"] += fw_us
            g["accounted_us"] += fw_us
            if ioctl_us is not None:
                total_ioctl_us += ioctl_us
                total_ioctl_measured_calls += 1
                g["ioctl_measured_calls"] += 1
                g["ioctl_us"] += ioctl_us
                g["accounted_us"] += ioctl_us
                g["max_ioctl_us"] = max(g["max_ioctl_us"], ioctl_us)
            else:
                total_ioctl_unmeasured_calls += 1
                g["ioctl_unmeasured_calls"] += 1
        else:
            total_batch_wall_us += wall_us
            total_batch_fw_work_us += fw_work_us
            total_ioctl_unmeasured_calls += 1
            batch_dram_bytes += dram
            g["fw_unmeasured_calls"] += 1
            g["ioctl_unmeasured_calls"] += 1
            g["accounted_us"] += wall_us

    def async_call_elapsed_us(args: dict[str, Any], wall_us: float) -> float:
        if all(k in args for k in ("submit_start_us", "wait_start_us", "wait_dur_us")):
            span = (float(args["wait_start_us"]) + max(0.0, float(args["wait_dur_us"]))) - float(
                args["submit_start_us"]
            )
            return max(wall_us, max(0.0, span))
        if "call_elapsed_us" in args:
            return max(wall_us, max(0.0, float(args["call_elapsed_us"])))
        return wall_us

    for ev in events:
        if not isinstance(ev, dict):
            continue
        ph = ev.get("ph")
        args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
        if ph == "X":
            cat = ev.get("cat") or ""
            dur = float(ev.get("dur", 0.0))
            if cat == "npu_fw":
                is_batch = bool(args.get("is_batch", False))
                batch_count = max(1, int(args.get("batch_count", 1)))
                raw_fw = max(0.0, float(args.get("fw_us", dur)))
                wall_us = max(0.0, float(args.get("wall_us", raw_fw)))
                fw_work_us = max(0.0, float(args.get("fw_work_us", raw_fw)))
                if is_batch and batch_count > 1:
                    fw_us: float | None = None
                    ioctl_us: float | None = None
                    call_elapsed_us = wall_us
                elif args.get("timing_mode") == "async_split_ioctls":
                    fw_us = raw_fw
                    ioctl_us = None
                    call_elapsed_us = async_call_elapsed_us(args, wall_us)
                else:
                    fw_us = raw_fw
                    ioctl_us = max(0.0, float(args.get("ioctl_us", max(0.0, wall_us - raw_fw))))
                    call_elapsed_us = wall_us
                weight_bytes = int(args.get("weight_bytes", 0))
                rmap_bytes = int(args.get("rmap_bytes", 0))
                io_bytes = int(args.get("io_bytes", 0))
                dram = int(args.get("dram_bytes", weight_bytes + rmap_bytes + io_bytes))
                name = str(args.get("graph") or ev.get("name") or "graph")
                record_npu_span(name, wall_us, call_elapsed_us, fw_us, fw_work_us, ioctl_us, weight_bytes, io_bytes, dram)
            elif (
                cat == "driver_ioctl"
                and args.get("timing_mode") == "async_split_ioctls"
                and args.get("phase") == "wait"
                and ("call_elapsed_us" in args or "submit_start_us" in args or "dram_bytes" in args)
            ):
                raw_fw = max(0.0, float(args.get("fw_us", 0.0)))
                wall_us = max(0.0, float(args.get("wall_us", dur)))
                fw_work_us = max(0.0, float(args.get("fw_work_us", raw_fw)))
                call_elapsed_us = async_call_elapsed_us(args, wall_us)
                weight_bytes = int(args.get("weight_bytes", 0))
                rmap_bytes = int(args.get("rmap_bytes", 0))
                io_bytes = int(args.get("io_bytes", 0))
                dram = int(args.get("dram_bytes", weight_bytes + rmap_bytes + io_bytes))
                name = str(args.get("graph") or ev.get("name") or "graph")
                record_npu_span(name, wall_us, call_elapsed_us, raw_fw, fw_work_us, None, weight_bytes, io_bytes, dram)
            elif (
                cat == "driver_ioctl"
                and bool(args.get("is_batch", False))
                and int(args.get("batch_count", 1)) > 1
                and "fw_us" not in args
            ):
                wall_us = max(0.0, float(args.get("wall_us", dur)))
                fw_work_us = max(0.0, float(args.get("fw_work_us", 0.0)))
                weight_bytes = int(args.get("weight_bytes", 0))
                rmap_bytes = int(args.get("rmap_bytes", 0))
                io_bytes = int(args.get("io_bytes", 0))
                dram = int(args.get("dram_bytes", weight_bytes + rmap_bytes + io_bytes))
                name = str(args.get("graph") or ev.get("name") or "batch")
                record_npu_span(name, wall_us, wall_us, None, fw_work_us, None, weight_bytes, io_bytes, dram)
            elif cat == "host_op":
                dur_us = max(0.0, dur)
                label = str(ev.get("name") or "host_op")
                op_kind = str(args.get("op_kind") or "other")
                total_host_us += dur_us
                h = host_acc.setdefault(
                    label,
                    {"op_kind": op_kind, "calls": 0, "total_us": 0.0, "max_us": 0.0},
                )
                h["op_kind"] = op_kind
                h["calls"] += 1
                h["total_us"] += dur_us
                h["max_us"] = max(h["max_us"], dur_us)
        elif ph == "C":
            if "tpot_ms" in args:
                val = float(args["tpot_ms"])
                if val > 0.0:
                    tpot_samples.append(val)
            if "temp_c" in args:
                val = float(args["temp_c"])
                if math.isfinite(val):
                    temp_samples.append(val)

    accounted_us = total_fw_us + total_ioctl_us + total_batch_wall_us + total_host_us

    def pct(part: float) -> float:
        return (part / accounted_us) * 100.0 if accounted_us > 0.0 else 0.0

    npu_fw_pct = pct(total_fw_us)
    ioctl_gap_pct = pct(total_ioctl_us)
    batch_wall_pct = pct(total_batch_wall_us)
    host_cpu_pct = pct(total_host_us)
    agg_bw = (measured_dram_bytes / (total_fw_us * 1e-6) / 1e9) if total_fw_us > 0.0 else 0.0
    batch_wall_bw = (
        (batch_dram_bytes / (total_batch_wall_us * 1e-6) / 1e9) if total_batch_wall_us > 0.0 else None
    )
    agg_peak_pct = (agg_bw / peak_gbs) * 100.0 if (peak_gbs is not None and total_fw_us > 0.0) else None

    top_graphs: list[dict[str, Any]] = []
    for name, a in graph_acc.items():
        calls = max(1, int(a["calls"]))
        wall_bw = (
            (a["total_dram_bytes"] / (a["call_elapsed_us"] * 1e-6) / 1e9) if a["call_elapsed_us"] > 0.0 else 0.0
        )
        exact_fw = a["fw_unmeasured_calls"] == 0 and a["fw_measured_calls"] > 0
        has_ioctl = a["ioctl_measured_calls"] > 0
        row: dict[str, Any] = {
            "name": name,
            "calls": a["calls"],
            "total_wall_us": a["wall_us"],
            "total_fw_work_us": a["fw_work_us"],
            "ioctl_measured_calls": a["ioctl_measured_calls"],
            "weight_bytes": a["weight_bytes"],
            "io_bytes": a["io_bytes"],
            "dram_bytes": a["dram_bytes"],
            "wall_bw_gbs": wall_bw,
            "share_of_total_pct": pct(a["accounted_us"]),
        }
        if has_ioctl:
            row["total_ioctl_us"] = a["ioctl_us"]
            row["mean_ioctl_us"] = a["ioctl_us"] / a["ioctl_measured_calls"]
        if exact_fw:
            bw = (a["total_dram_bytes"] / (a["fw_us"] * 1e-6) / 1e9) if a["fw_us"] > 0.0 else 0.0
            peak_pct = (bw / peak_gbs) * 100.0 if peak_gbs is not None else None
            ioctl_ratio = (a["ioctl_us"] / a["accounted_us"]) if (has_ioctl and a["accounted_us"] > 0.0) else 0.0
            if has_ioctl and ioctl_ratio >= 0.35:
                tag = "Launch/IRQ-bound"
            elif peak_pct is not None and peak_pct >= 50.0:
                tag = "LPDDR5-bound"
            else:
                tag = "Balanced"
            row["total_fw_us"] = a["fw_us"]
            row["mean_fw_us"] = a["fw_us"] / calls
            row["achieved_bw_gbs"] = bw
            if peak_pct is not None:
                row["peak_bw_pct"] = peak_pct
            row["bottleneck"] = tag
        else:
            row["bottleneck"] = "Concurrent-batch"
        top_graphs.append(row)
    top_graphs.sort(key=lambda r: (-r["total_wall_us"], r["name"]))
    top_graphs = top_graphs[:10]

    top_host_ops: list[dict[str, Any]] = []
    for label, a in host_acc.items():
        calls = max(1, int(a["calls"]))
        top_host_ops.append(
            {
                "label": label,
                "op_kind": a["op_kind"],
                "calls": a["calls"],
                "total_us": a["total_us"],
                "mean_us": a["total_us"] / calls,
                "max_us": a["max_us"],
                "share_of_total_pct": pct(a["total_us"]),
            }
        )
    top_host_ops.sort(key=lambda r: (-r["total_us"], r["label"]))
    top_host_ops = top_host_ops[:10]

    top_host_gaps: list[dict[str, Any]] = []
    for name, a in graph_acc.items():
        if a["ioctl_measured_calls"] > 0 and a["ioctl_us"] > 0.0:
            calls = max(1, int(a["ioctl_measured_calls"]))
            top_host_gaps.append(
                {
                    "source": "driver_irq",
                    "label": f"ioctl:{name}",
                    "calls": a["ioctl_measured_calls"],
                    "total_us": a["ioctl_us"],
                    "mean_us": a["ioctl_us"] / calls,
                    "max_us": a["max_ioctl_us"],
                    "share_of_total_pct": pct(a["ioctl_us"]),
                }
            )
    for label, a in host_acc.items():
        calls = max(1, int(a["calls"]))
        top_host_gaps.append(
            {
                "source": a["op_kind"],
                "label": label,
                "calls": a["calls"],
                "total_us": a["total_us"],
                "mean_us": a["total_us"] / calls,
                "max_us": a["max_us"],
                "share_of_total_pct": pct(a["total_us"]),
            }
        )
    top_host_gaps.sort(key=lambda r: (-r["total_us"], r["label"]))
    top_host_gaps = top_host_gaps[:10]

    if tpot_samples:
        tpot_samples.sort()
        mean_ms = sum(tpot_samples) / len(tpot_samples)
        tpot = {
            "count": len(tpot_samples),
            "mean_ms": mean_ms,
            "min_ms": tpot_samples[0],
            "p50_ms": percentile_sorted(tpot_samples, 50.0),
            "p95_ms": percentile_sorted(tpot_samples, 95.0),
            "p99_ms": percentile_sorted(tpot_samples, 99.0),
            "max_ms": tpot_samples[-1],
            "mean_tok_per_sec": (1000.0 / mean_ms) if mean_ms > 0.0 else 0.0,
        }
    else:
        tpot = {
            "count": 0,
            "mean_ms": 0.0,
            "min_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
            "mean_tok_per_sec": 0.0,
        }

    mean_temp = (sum(temp_samples) / len(temp_samples)) if temp_samples else None
    peak_temp = max(temp_samples) if temp_samples else None

    result: dict[str, Any] = {
        "model": model,
        "total_wall_ms": accounted_us / 1000.0,
        "npu_fw_ms": total_fw_us / 1000.0,
        "ioctl_gap_ms": total_ioctl_us / 1000.0,
        "ioctl_gap_measured_calls": total_ioctl_measured_calls,
        "ioctl_gap_unmeasured_calls": total_ioctl_unmeasured_calls,
        "batch_wall_ms": total_batch_wall_us / 1000.0,
        "batch_fw_work_ms": total_batch_fw_work_us / 1000.0,
        "host_cpu_ms": total_host_us / 1000.0,
        "npu_fw_pct": npu_fw_pct,
        "ioctl_gap_pct": ioctl_gap_pct,
        "batch_wall_pct": batch_wall_pct,
        "host_cpu_pct": host_cpu_pct,
        "aggregate_dram_bytes": total_dram_bytes,
        "aggregate_weight_bytes": total_weight_bytes,
        "aggregate_bw_gbs": agg_bw,
        "resident_lpddr5_mib": resident_bytes / (1024.0 * 1024.0),
        "peak_temp_c": peak_temp,
        "mean_temp_c": mean_temp,
        "tpot": tpot,
        "overall_bottleneck": classify_overall(npu_fw_pct, ioctl_gap_pct, host_cpu_pct, agg_peak_pct),
        "top_graphs": top_graphs,
        "top_host_ops": top_host_ops,
        "top_host_gaps": top_host_gaps,
    }
    if batch_wall_bw is not None:
        result["batch_wall_bw_gbs"] = batch_wall_bw
    if agg_peak_pct is not None:
        result["aggregate_peak_bw_pct"] = agg_peak_pct
    if peak_gbs is not None:
        result["lpddr5_peak_gbs"] = peak_gbs
    return result


def _trunc(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "~"


def format_table(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"=== DX-M1 Open Profiler Summary: {summary['model']} ===")
    gap_measured = int(summary.get("ioctl_gap_measured_calls", 0))
    gap_unmeasured = int(summary.get("ioctl_gap_unmeasured_calls", 0))
    total_gap_calls = gap_measured + gap_unmeasured
    if gap_measured == 0 and gap_unmeasured > 0:
        gap_part = f"Driver/IRQ Gap=n/a (0/{total_gap_calls} measured)"
    elif gap_unmeasured > 0:
        gap_part = (
            f"Driver/IRQ Gap={summary['ioctl_gap_ms']:.2f} ms "
            f"({summary['ioctl_gap_pct']:.1f}%, {gap_measured}/{total_gap_calls} measured)"
        )
    else:
        gap_part = f"Driver/IRQ Gap={summary['ioctl_gap_ms']:.2f} ms ({summary['ioctl_gap_pct']:.1f}%)"
    if summary.get("batch_wall_ms", 0.0) > 0.0:
        lines.append(
            f"Breakdown  : total={summary['total_wall_ms']:.2f} ms | "
            f"NPU FW={summary['npu_fw_ms']:.2f} ms ({summary['npu_fw_pct']:.1f}%) | "
            f"{gap_part} | "
            f"Batch Wall={summary['batch_wall_ms']:.2f} ms ({summary['batch_wall_pct']:.1f}%, "
            f"work={summary['batch_fw_work_ms']:.2f} ms, gap=n/a) | "
            f"Host CPU={summary['host_cpu_ms']:.2f} ms ({summary['host_cpu_pct']:.1f}%)"
        )
    else:
        lines.append(
            f"Breakdown  : total={summary['total_wall_ms']:.2f} ms | "
            f"NPU FW={summary['npu_fw_ms']:.2f} ms ({summary['npu_fw_pct']:.1f}%) | "
            f"{gap_part} | "
            f"Host CPU={summary['host_cpu_ms']:.2f} ms ({summary['host_cpu_pct']:.1f}%)"
        )
    dram_mib = summary["aggregate_dram_bytes"] / (1024.0 * 1024.0)
    wt_mib = summary["aggregate_weight_bytes"] / (1024.0 * 1024.0)
    if summary.get("lpddr5_peak_gbs") is not None and summary.get("aggregate_peak_bw_pct") is not None:
        lines.append(
            f"Roofline   : achieved={summary['aggregate_bw_gbs']:.2f} / {summary['lpddr5_peak_gbs']:.1f} GB/s "
            f"({summary['aggregate_peak_bw_pct']:.1f}% peak) | "
            f"DRAM traffic={dram_mib:.2f} MiB (weights={wt_mib:.2f} MiB) | "
            f"resident={summary['resident_lpddr5_mib']:.1f} MiB"
        )
    else:
        lines.append(
            f"Roofline   : achieved={summary['aggregate_bw_gbs']:.2f} GB/s | "
            f"DRAM traffic={dram_mib:.2f} MiB (weights={wt_mib:.2f} MiB) | "
            f"resident={summary['resident_lpddr5_mib']:.1f} MiB"
        )
    tpot = summary["tpot"]
    if tpot["count"] > 0:
        lines.append(
            f"TPOT ({tpot['count']:>3}) : mean={tpot['mean_ms']:.3f} ms | "
            f"p50={tpot['p50_ms']:.3f} ms | p95={tpot['p95_ms']:.3f} ms | "
            f"p99={tpot['p99_ms']:.3f} ms | rate={tpot['mean_tok_per_sec']:.2f} tokens/s"
        )
    if summary["mean_temp_c"] is not None and summary["peak_temp_c"] is not None:
        lines.append(f"Thermal    : mean={summary['mean_temp_c']:.1f} C | peak={summary['peak_temp_c']:.1f} C")
    lines.append(f"Bottleneck : {summary['overall_bottleneck']}")

    if summary["top_graphs"]:
        lines.append("")
        lines.append("Top-10 Hotspot Graphs:")
        lines.append(
            f"{'Graph':<28} {'Calls':>6} {'Wall(ms)':>9} {'FW(ms)':>9} {'Gap(ms)':>13} "
            f"{'BW(GB/s)':>9} {'Share%':>7} {'Tag':<16}"
        )
        for g in summary["top_graphs"]:
            fw_cell = "n/a" if g.get("total_fw_us") is None else f"{g['total_fw_us'] / 1000.0:.3f}"
            if g.get("total_ioctl_us") is None:
                gap_cell = "n/a"
            else:
                raw_measured = g.get("ioctl_measured_calls")
                measured = (
                    int(g["calls"])
                    if (raw_measured is None or int(raw_measured) == 0)
                    else int(raw_measured)
                )
                if measured < int(g["calls"]):
                    gap_cell = f"{g['total_ioctl_us'] / 1000.0:.3f}({measured}/{g['calls']})"
                else:
                    gap_cell = f"{g['total_ioctl_us'] / 1000.0:.3f}"
            bw_cell = "n/a" if g.get("achieved_bw_gbs") is None else f"{g['achieved_bw_gbs']:.2f}"
            lines.append(
                f"{_trunc(g['name'], 28):<28} {g['calls']:>6} {g['total_wall_us'] / 1000.0:>9.3f} "
                f"{fw_cell:>9} {gap_cell:>13} {bw_cell:>9} {g['share_of_total_pct']:>6.1f}% {g['bottleneck']:<16}"
            )

    if summary["top_host_gaps"]:
        lines.append("")
        lines.append("Top-10 Host Gaps (CPU Ops & Driver/IRQ):")
        lines.append(
            f"{'Gap / Op':<28} {'Source':<15} {'Calls':>6} {'Total(ms)':>9} "
            f"{'Mean(us)':>9} {'Max(us)':>9} {'Share%':>7}"
        )
        for h in summary["top_host_gaps"]:
            lines.append(
                f"{_trunc(h['label'], 28):<28} {h['source']:<15} {h['calls']:>6} "
                f"{h['total_us'] / 1000.0:>9.3f} {h['mean_us']:>9.1f} "
                f"{h['max_us']:>9.1f} {h['share_of_total_pct']:>6.1f}%"
            )
    return "\n".join(lines) + "\n"


def run_self_test() -> None:
    fixture = {
        "displayTimeUnit": "ms",
        "metadata": {
            "profiler": "dx-open-profiler",
            "version": 1,
            "model": "self-test-fixture",
            "resident_lpddr5_bytes": 1_048_576_000,
        },
        "traceEvents": [
            {"name": "process_name", "ph": "M", "pid": 1, "tid": 0, "args": {"name": "DX-M1 NPU Firmware"}},
            {
                "name": "l00_gate_up",
                "cat": "npu_fw",
                "ph": "X",
                "pid": 1,
                "tid": 1,
                "ts": 50.0,
                "dur": 1000.0,
                "args": {
                    "graph": "l00_gate_up",
                    "fw_us": 1000.0,
                    "wall_us": 1100.0,
                    "ioctl_us": 100.0,
                    "weight_bytes": 29_000_000,
                    "rmap_bytes": 500_000,
                    "io_bytes": 500_000,
                    "dram_bytes": 30_000_000,
                },
            },
            {
                "name": "l00_qkv",
                "cat": "npu_fw",
                "ph": "X",
                "pid": 1,
                "tid": 1,
                "ts": 1300.0,
                "dur": 200.0,
                "args": {
                    "graph": "l00_qkv",
                    "fw_us": 200.0,
                    "wall_us": 400.0,
                    "ioctl_us": 200.0,
                    "weight_bytes": 1_000_000,
                    "rmap_bytes": 0,
                    "io_bytes": 0,
                    "dram_bytes": 1_000_000,
                },
            },
            {
                "name": "spin_kv_pool",
                "cat": "host_op",
                "ph": "X",
                "pid": 3,
                "tid": 1,
                "ts": 1600.0,
                "dur": 300.0,
                "args": {"op_kind": "attention"},
            },
            {
                "name": "rms_norm",
                "cat": "host_op",
                "ph": "X",
                "pid": 3,
                "tid": 1,
                "ts": 1900.0,
                "dur": 200.0,
                "args": {"op_kind": "rms_norm"},
            },
            {"name": "tpot_ms", "cat": "counter", "ph": "C", "pid": 4, "tid": 3, "ts": 100.0, "args": {"tpot_ms": 10.0}},
            {"name": "tpot_ms", "cat": "counter", "ph": "C", "pid": 4, "tid": 3, "ts": 200.0, "args": {"tpot_ms": 30.0}},
            {"name": "tpot_ms", "cat": "counter", "ph": "C", "pid": 4, "tid": 3, "ts": 300.0, "args": {"tpot_ms": 50.0}},
            {"name": "temp_c", "cat": "counter", "ph": "C", "pid": 4, "tid": 1, "ts": 100.0, "args": {"temp_c": 52.0}},
            {"name": "temp_c", "cat": "counter", "ph": "C", "pid": 4, "tid": 1, "ts": 200.0, "args": {"temp_c": 56.0}},
        ],
    }
    s = analyze_trace(fixture)
    assert abs(s["total_wall_ms"] - 2.0) < 1e-6
    assert abs(s["npu_fw_pct"] - 60.0) < 1e-6
    assert abs(s["ioctl_gap_pct"] - 15.0) < 1e-6
    assert abs(s["host_cpu_pct"] - 25.0) < 1e-6
    assert s["overall_bottleneck"] == "LPDDR5-bound"
    assert "lpddr5_peak_gbs" not in s
    assert "aggregate_peak_bw_pct" not in s
    assert s["top_graphs"][0]["name"] == "l00_gate_up"
    assert abs(s["top_graphs"][0]["achieved_bw_gbs"] - 30.0) < 1e-5
    assert "peak_bw_pct" not in s["top_graphs"][0]
    assert s["top_graphs"][0]["bottleneck"] == "Balanced"
    assert s["top_graphs"][1]["bottleneck"] == "Launch/IRQ-bound"
    assert s["top_host_gaps"][0]["label"] == "spin_kv_pool"
    assert s["top_host_gaps"][1]["label"] == "ioctl:l00_qkv"
    assert abs(s["tpot"]["p50_ms"] - 30.0) < 1e-6
    assert abs(s["mean_temp_c"] - 54.0) < 1e-6
    assert abs(s["peak_temp_c"] - 56.0) < 1e-6
    table = format_table(s)
    assert "% peak" not in table
    assert "51.2" not in table
    assert "Top-10 Hotspot Graphs:" in table
    assert "Top-10 Host Gaps (CPU Ops & Driver/IRQ):" in table

    s_peak = analyze_trace(fixture, peak_bw_gbs=50.0)
    assert abs(s_peak["lpddr5_peak_gbs"] - 50.0) < 1e-6
    assert abs(s_peak["top_graphs"][0]["peak_bw_pct"] - 60.0) < 1e-4
    assert s_peak["top_graphs"][0]["bottleneck"] == "LPDDR5-bound"
    table_peak = format_table(s_peak)
    assert "/ 50.0 " in table_peak
    assert "% peak)" in table_peak

    # Concurrent batches must preserve summed fw_work_us and wall_us without fabricating
    # elapsed firmware spans or driver gaps (both work > wall and work < wall cases, and
    # both the new driver_ioctl encoding and legacy npu_fw encoding).
    for wall_us, fw_work_us, batch_count, dram_bytes, exp_wall_bw in [
        (2060.0, 2200.0, 18, 41_200_000, 20.0),
        (3000.0, 2200.0, 2, 30_000_000, 10.0),
    ]:
        batch_doc = {
            "displayTimeUnit": "ms",
            "metadata": {"profiler": "dx-open-profiler", "version": 1, "model": "dense", "resident_lpddr5_bytes": 0},
            "traceEvents": [
                {
                    "name": "EXEC_BATCH head_batch",
                    "cat": "driver_ioctl",
                    "ph": "X",
                    "pid": 2,
                    "tid": 1,
                    "ts": 100.0,
                    "dur": wall_us,
                    "args": {
                        "graph": "head_batch",
                        "wall_us": wall_us,
                        "fw_work_us": fw_work_us,
                        "timing_mode": "concurrent_batch_summed_work",
                        "weight_bytes": dram_bytes,
                        "rmap_bytes": 0,
                        "io_bytes": 0,
                        "dram_bytes": dram_bytes,
                        "is_batch": True,
                        "batch_count": batch_count,
                    },
                }
            ],
        }
        sb = analyze_trace(batch_doc)
        assert abs(sb["total_wall_ms"] - wall_us / 1000.0) < 1e-6
        assert abs(sb["npu_fw_ms"]) < 1e-9
        assert abs(sb["ioctl_gap_ms"]) < 1e-9
        assert abs(sb["batch_wall_ms"] - wall_us / 1000.0) < 1e-6
        assert abs(sb["batch_fw_work_ms"] - fw_work_us / 1000.0) < 1e-6
        assert abs(sb["aggregate_bw_gbs"]) < 1e-9
        assert abs(sb["batch_wall_bw_gbs"] - exp_wall_bw) < 1e-4
        assert sb["top_host_gaps"] == []
        row = sb["top_graphs"][0]
        assert "total_fw_us" not in row
        assert "total_ioctl_us" not in row
        assert "achieved_bw_gbs" not in row
        assert abs(row["total_fw_work_us"] - fw_work_us) < 1e-6
        assert abs(row["wall_bw_gbs"] - exp_wall_bw) < 1e-4
        assert row["bottleneck"] == "Concurrent-batch"
        btable = format_table(sb)
        assert "Batch Wall=" in btable
        assert "Concurrent-batch" in btable

    # Legacy npu_fw batch traces also refuse to fabricate elapsed fw_us / ioctl_us.
    legacy_batch_doc = {
        "displayTimeUnit": "ms",
        "metadata": {"profiler": "dx-open-profiler", "version": 1, "model": "dense", "resident_lpddr5_bytes": 0},
        "traceEvents": [
            {
                "name": "head_batch",
                "cat": "npu_fw",
                "ph": "X",
                "pid": 1,
                "tid": 1,
                "ts": 100.0,
                "dur": 2200.0,
                "args": {
                    "graph": "head_batch",
                    "fw_us": 2200.0,
                    "wall_us": 3000.0,
                    "ioctl_us": 800.0,
                    "weight_bytes": 30_000_000,
                    "rmap_bytes": 0,
                    "io_bytes": 0,
                    "dram_bytes": 30_000_000,
                    "is_batch": True,
                    "batch_count": 2,
                },
            }
        ],
    }
    sl = analyze_trace(legacy_batch_doc)
    assert abs(sl["npu_fw_ms"]) < 1e-9
    assert abs(sl["ioctl_gap_ms"]) < 1e-9
    assert abs(sl["batch_wall_ms"] - 3.0) < 1e-6
    assert sl["top_host_gaps"] == []
    assert sl["top_graphs"][0]["bottleneck"] == "Concurrent-batch"

    # Async split ioctl traces carry metadata once on EXEC_WAIT (no fabricated npu_fw span),
    # keep summed ioctl wall_us, compute wall_bw_gbs over submit_start..wait_end (8.558 ms),
    # and report Driver/IRQ gap availability explicitly in the breakdown.
    async_doc = {
        "displayTimeUnit": "ms",
        "metadata": {"profiler": "dx-open-profiler", "version": 1, "model": "dense", "resident_lpddr5_bytes": 0},
        "traceEvents": [
            {
                "name": "EXEC_SUBMIT head00",
                "cat": "driver_ioctl",
                "ph": "X",
                "pid": 2,
                "tid": 1,
                "ts": 100.0,
                "dur": 1500.0,
                "args": {
                    "graph": "head00",
                    "phase": "submit",
                    "timing_mode": "async_split_ioctls",
                    "submit_start_us": 100.0,
                    "submit_dur_us": 1500.0,
                },
            },
            {
                "name": "EXEC_WAIT head00",
                "cat": "driver_ioctl",
                "ph": "X",
                "pid": 2,
                "tid": 1,
                "ts": 7127.0,
                "dur": 1531.0,
                "args": {
                    "graph": "head00",
                    "phase": "wait",
                    "timing_mode": "async_split_ioctls",
                    "fw_us": 8000.0,
                    "fw_work_us": 8000.0,
                    "wall_us": 3031.0,
                    "call_elapsed_us": 8558.0,
                    "submit_start_us": 100.0,
                    "submit_dur_us": 1500.0,
                    "wait_start_us": 7127.0,
                    "wait_dur_us": 1531.0,
                    "weight_bytes": 20_000_000,
                    "rmap_bytes": 512,
                    "io_bytes": 8192,
                    "dram_bytes": 20_008_704,
                    "is_batch": False,
                    "batch_count": 1,
                },
            },
        ],
    }
    sa = analyze_trace(async_doc)
    assert abs(sa["npu_fw_ms"] - 8.0) < 1e-6
    assert abs(sa["ioctl_gap_ms"]) < 1e-9
    assert sa["ioctl_gap_measured_calls"] == 0
    assert sa["ioctl_gap_unmeasured_calls"] == 1
    assert abs(sa["batch_wall_ms"]) < 1e-9
    assert sa["top_host_gaps"] == []
    arow = sa["top_graphs"][0]
    assert abs(arow["total_wall_us"] - 3031.0) < 1e-6
    assert abs(arow["total_fw_us"] - 8000.0) < 1e-6
    assert arow["ioctl_measured_calls"] == 0
    assert "total_ioctl_us" not in arow
    assert abs(arow["achieved_bw_gbs"] - (20_008_704 / 0.008 / 1e9)) < 1e-5
    assert abs(arow["wall_bw_gbs"] - (20_008_704 / 0.008558 / 1e9)) < 1e-5
    assert abs(arow["share_of_total_pct"] - 100.0) < 1e-6
    atable = format_table(sa)
    assert "Driver/IRQ Gap=n/a (0/1 measured)" in atable
    assert "Driver/IRQ Gap=0.00 ms" not in atable

    # Mixed sync + async calls for one graph must give 100.0% graph share and retain the
    # measured synchronous gap subset with its call count.
    mixed_doc = {
        "displayTimeUnit": "ms",
        "metadata": {"profiler": "dx-open-profiler", "version": 1, "model": "dense", "resident_lpddr5_bytes": 0},
        "traceEvents": [
            {
                "name": "head00",
                "cat": "npu_fw",
                "ph": "X",
                "pid": 1,
                "tid": 1,
                "ts": 1800.0,
                "dur": 6400.0,
                "args": {
                    "graph": "head00",
                    "fw_us": 6400.0,
                    "fw_work_us": 6400.0,
                    "wall_us": 10_000.0,
                    "ioctl_us": 3600.0,
                    "weight_bytes": 20_000_000,
                    "rmap_bytes": 0,
                    "io_bytes": 8192,
                    "dram_bytes": 20_008_192,
                    "is_batch": False,
                    "batch_count": 1,
                },
            },
            {
                "name": "EXEC_WAIT head00",
                "cat": "driver_ioctl",
                "ph": "X",
                "pid": 2,
                "tid": 1,
                "ts": 18_027.0,
                "dur": 1531.0,
                "args": {
                    "graph": "head00",
                    "phase": "wait",
                    "timing_mode": "async_split_ioctls",
                    "fw_us": 6400.0,
                    "fw_work_us": 6400.0,
                    "wall_us": 3031.0,
                    "call_elapsed_us": 8558.0,
                    "submit_start_us": 11_000.0,
                    "submit_dur_us": 1500.0,
                    "wait_start_us": 18_027.0,
                    "wait_dur_us": 1531.0,
                    "weight_bytes": 20_000_000,
                    "rmap_bytes": 0,
                    "io_bytes": 8192,
                    "dram_bytes": 20_008_192,
                    "is_batch": False,
                    "batch_count": 1,
                },
            },
        ],
    }
    sm = analyze_trace(mixed_doc)
    assert abs(sm["total_wall_ms"] - 16.4) < 1e-6
    assert abs(sm["npu_fw_ms"] - 12.8) < 1e-6
    assert abs(sm["ioctl_gap_ms"] - 3.6) < 1e-6
    assert sm["ioctl_gap_measured_calls"] == 1
    assert sm["ioctl_gap_unmeasured_calls"] == 1
    mrow = sm["top_graphs"][0]
    assert mrow["calls"] == 2
    assert mrow["ioctl_measured_calls"] == 1
    assert abs(mrow["total_ioctl_us"] - 3600.0) < 1e-6
    assert abs(mrow["mean_ioctl_us"] - 3600.0) < 1e-6
    assert abs(mrow["share_of_total_pct"] - 100.0) < 1e-6
    assert len(sm["top_host_gaps"]) == 1
    assert sm["top_host_gaps"][0]["label"] == "ioctl:head00"
    assert sm["top_host_gaps"][0]["calls"] == 1
    mtable = format_table(sm)
    assert "Driver/IRQ Gap=3.60 ms (22.0%, 1/2 measured)" in mtable
    assert "3.600(1/2)" in mtable

    # Sync + concurrent batch sharing a graph label must keep the measured sync gap on the graph row.
    sync_batch_doc = {
        "displayTimeUnit": "ms",
        "metadata": {"profiler": "dx-open-profiler", "version": 1, "model": "dense", "resident_lpddr5_bytes": 0},
        "traceEvents": [
            {
                "name": "head",
                "cat": "npu_fw",
                "ph": "X",
                "pid": 1,
                "tid": 1,
                "ts": 1800.0,
                "dur": 6400.0,
                "args": {
                    "graph": "head",
                    "fw_us": 6400.0,
                    "fw_work_us": 6400.0,
                    "wall_us": 10_000.0,
                    "ioctl_us": 3600.0,
                    "weight_bytes": 20_000_000,
                    "rmap_bytes": 0,
                    "io_bytes": 8192,
                    "dram_bytes": 20_008_192,
                    "is_batch": False,
                    "batch_count": 1,
                },
            },
            {
                "name": "EXEC_BATCH head",
                "cat": "driver_ioctl",
                "ph": "X",
                "pid": 2,
                "tid": 1,
                "ts": 11_000.0,
                "dur": 2060.0,
                "args": {
                    "graph": "head",
                    "wall_us": 2060.0,
                    "fw_work_us": 2200.0,
                    "timing_mode": "concurrent_batch_summed_work",
                    "weight_bytes": 20_600_000,
                    "rmap_bytes": 0,
                    "io_bytes": 0,
                    "dram_bytes": 20_600_000,
                    "is_batch": True,
                    "batch_count": 2,
                },
            },
        ],
    }
    ssb = analyze_trace(sync_batch_doc)
    sbrow = ssb["top_graphs"][0]
    assert sbrow["calls"] == 2
    assert sbrow["ioctl_measured_calls"] == 1
    assert "total_fw_us" not in sbrow
    assert abs(sbrow["total_ioctl_us"] - 3600.0) < 1e-6
    assert abs(sbrow["mean_ioctl_us"] - 3600.0) < 1e-6
    assert "3.600(1/2)" in format_table(ssb)

    # Combined v8 legacy npu_fw + v9 EXEC_WAIT async trace must count both calls.
    combined_doc = {
        "displayTimeUnit": "ms",
        "metadata": {"profiler": "dx-open-profiler", "version": 1, "model": "dense", "resident_lpddr5_bytes": 0},
        "traceEvents": [
            {
                "name": "head00",
                "cat": "npu_fw",
                "ph": "X",
                "pid": 1,
                "tid": 1,
                "ts": 1600.0,
                "dur": 8000.0,
                "args": {
                    "graph": "head00",
                    "fw_us": 8000.0,
                    "fw_work_us": 8000.0,
                    "wall_us": 3031.0,
                    "timing_mode": "async_split_ioctls",
                    "submit_start_us": 100.0,
                    "submit_dur_us": 1500.0,
                    "wait_start_us": 7127.0,
                    "wait_dur_us": 1531.0,
                    "weight_bytes": 20_000_000,
                    "rmap_bytes": 512,
                    "io_bytes": 8192,
                    "dram_bytes": 20_008_704,
                    "is_batch": False,
                    "batch_count": 1,
                },
            },
            {
                "name": "EXEC_WAIT head00",
                "cat": "driver_ioctl",
                "ph": "X",
                "pid": 2,
                "tid": 1,
                "ts": 7127.0,
                "dur": 1531.0,
                "args": {"graph": "head00", "phase": "wait", "timing_mode": "async_split_ioctls", "wall_us": 3031.0, "fw_us": 8000.0},
            },
            {
                "name": "EXEC_WAIT head00",
                "cat": "driver_ioctl",
                "ph": "X",
                "pid": 2,
                "tid": 1,
                "ts": 17127.0,
                "dur": 1531.0,
                "args": {
                    "graph": "head00",
                    "phase": "wait",
                    "timing_mode": "async_split_ioctls",
                    "fw_us": 8000.0,
                    "fw_work_us": 8000.0,
                    "wall_us": 3031.0,
                    "call_elapsed_us": 8558.0,
                    "submit_start_us": 10100.0,
                    "submit_dur_us": 1500.0,
                    "wait_start_us": 17127.0,
                    "wait_dur_us": 1531.0,
                    "weight_bytes": 20_000_000,
                    "rmap_bytes": 512,
                    "io_bytes": 8192,
                    "dram_bytes": 20_008_704,
                    "is_batch": False,
                    "batch_count": 1,
                },
            },
        ],
    }
    sc = analyze_trace(combined_doc)
    assert sc["top_graphs"][0]["calls"] == 2
    assert abs(sc["npu_fw_ms"] - 16.0) < 1e-6
    assert sc["aggregate_dram_bytes"] == 40_017_408

    # All-concurrent trace with --peak-bw-gbs preserves lpddr5_peak_gbs matching Rust JSON.
    sb_peak = analyze_trace(batch_doc, peak_bw_gbs=32.0)
    assert abs(sb_peak["lpddr5_peak_gbs"] - 32.0) < 1e-6
    assert "aggregate_peak_bw_pct" not in sb_peak
    print("PYTHON_PROFILE_REPORT_SELF_TEST_PASS")


def main() -> int:
    parser = argparse.ArgumentParser(description="DX-M1 Open Profiler roofline & hotspot analyzer")
    parser.add_argument("trace", nargs="?", help="Path to Perfetto / Chrome Trace JSON")
    parser.add_argument("--json", dest="json_out", help="Write structured summary JSON to this path")
    parser.add_argument(
        "--peak-bw-gbs",
        type=float,
        default=None,
        help="Optional measured reference memory bandwidth in GB/s for %% peak reporting",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in roofline fixture checks")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    if not args.trace:
        parser.print_help(sys.stderr)
        return 2

    if args.peak_bw_gbs is not None and (not math.isfinite(args.peak_bw_gbs) or args.peak_bw_gbs <= 0.0):
        sys.stderr.write("--peak-bw-gbs must be finite and positive\n")
        return 2

    trace_path = Path(args.trace)
    doc = json.loads(trace_path.read_text(encoding="utf-8"))
    summary = analyze_trace(doc, peak_bw_gbs=args.peak_bw_gbs)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(format_table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
