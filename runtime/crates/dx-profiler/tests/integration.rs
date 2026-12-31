// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Integration tests for `dx-profiler` (Perfetto JSON export, roofline bandwidth,
//! top-10 hotspots, TPOT percentiles, bottleneck tags, `.dxnn` header metadata, and sysfs temp).

use dx_profiler::*;

#[test]
fn perfetto_export_and_roundtrip_roofline_matches_exact_fixture() {
    let prof = Profiler::new("Qwen3-0.6B-synthetic");
    prof.set_poll_temperature(false);
    prof.set_resident_bytes(1_048_576_000); // 1000 MiB

    // Graph A: 30,000,000 B total DRAM in 1000 us FW -> exactly 30.0 GB per second (LPDDR5-bound)
    // Wall = 1100 us -> ioctl gap = 100 us (9.1% of graph wall)
    prof.register_graph(GraphMeta {
        name: "l00_gate_up".into(),
        weight_bytes: 29_000_000,
        rmap_bytes: 500_000,
        input_bytes: 250_000,
        output_bytes: 250_000,
        commands: 520,
        is_batch: false,
        batch_graphs: 1,
    });
    // Graph B: small projection, 200 us FW, 400 us wall -> 200 us gap (50% -> Launch/IRQ-bound)
    prof.register_graph(GraphMeta {
        name: "l00_qkv".into(),
        weight_bytes: 1_000_000,
        rmap_bytes: 0,
        input_bytes: 0,
        output_bytes: 0,
        commands: 16,
        is_batch: false,
        batch_graphs: 1,
    });

    prof.record_npu_call("l00_gate_up", 0.0, 1100.0, 1000.0, false, 1, Some(0));
    prof.record_npu_call("l00_qkv", 1200.0, 400.0, 200.0, false, 1, Some(0));
    prof.record_host_op(HostOpKind::RmsNorm, "rms_norm", 1600.0, 120.0, Some(0), Some(0));
    prof.record_host_op(HostOpKind::Attention, "spin_kv_pool", 1720.0, 280.0, Some(0), Some(0));
    prof.record_host_op(HostOpKind::OutlierMatvec, "outlier_k8", 2000.0, 50.0, Some(0), Some(0));
    prof.record_host_op(HostOpKind::Fwht, "fwht_hadamard", 2050.0, 30.0, Some(0), Some(0));
    prof.record_host_op(HostOpKind::BankSwap, "bank_swap", 2080.0, 20.0, None, Some(0));

    // Token decode steps: 10, 20, 30, 40, 50 ms -> p50 = 30.0, mean = 30.0
    for (i, w) in [10.0, 20.0, 30.0, 40.0, 50.0].iter().enumerate() {
        prof.record_token_step(i as u32, "decode", *w, 1.2, 1.5, 0.5, None, Some(52.0 + i as f64));
    }

    let raw_json = prof.export_perfetto_json().unwrap();
    let doc: TraceDocument = serde_json::from_str(&raw_json).expect("valid Perfetto JSON");
    assert_eq!(doc.display_time_unit, "ms");
    assert_eq!(doc.metadata.profiler, "dx-open-profiler");
    assert_eq!(doc.metadata.version, 1);

    // Must contain M (metadata), X (duration), and C (counter) Chrome Trace events.
    assert!(doc.trace_events.iter().any(|e| e.ph == "M"));
    assert!(doc.trace_events.iter().any(|e| e.ph == "X" && e.cat.as_deref() == Some("npu_fw")));
    assert!(doc.trace_events.iter().any(|e| e.ph == "X" && e.cat.as_deref() == Some("driver_ioctl")));
    assert!(doc.trace_events.iter().any(|e| e.ph == "X" && e.cat.as_deref() == Some("ioctl_gap")));
    assert!(doc.trace_events.iter().any(|e| e.ph == "X" && e.cat.as_deref() == Some("host_op")));
    assert!(doc.trace_events.iter().any(|e| e.ph == "C" && e.name == "temp_c"));
    assert!(doc.trace_events.iter().any(|e| e.ph == "C" && e.name == "lpddr5_mib"));
    assert!(doc.trace_events.iter().any(|e| e.ph == "C" && e.name == "tpot_ms"));
    assert!(doc.trace_events.iter().any(|e| e.ph == "C" && e.name == "tok_per_sec"));

    // Verify exact roofline numbers directly AND via JSON re-parse round-trip (default: no unsourced peak).
    assert!(doc.metadata.lpddr5_peak_bytes_per_sec.is_none());
    assert!(!raw_json.contains("51.2"));
    let live = prof.analyze();
    let from_json = analyze_trace_json(&raw_json).unwrap();

    // Total accounted = 1200 us FW + 300 us gap + 500 us host = 2000 us = 2.0 ms.
    for s in [&live, &from_json] {
        assert!((s.total_wall_ms - 2.0).abs() < 1e-6);
        assert!((s.npu_fw_ms - 1.2).abs() < 1e-6);
        assert!((s.ioctl_gap_ms - 0.3).abs() < 1e-6);
        assert!((s.host_cpu_ms - 0.5).abs() < 1e-6);
        assert!((s.npu_fw_pct - 60.0).abs() < 1e-6);
        assert!((s.ioctl_gap_pct - 15.0).abs() < 1e-6);
        assert!((s.host_cpu_pct - 25.0).abs() < 1e-6);
        assert_eq!(s.overall_bottleneck, BottleneckTag::Lpddr5Bound);
        assert!(s.lpddr5_peak_gbs.is_none());
        assert!(s.aggregate_peak_bw_pct.is_none());

        // Aggregate DRAM = 31,000,000 B / 1.2 ms = 25.8333...
        let expected_bw = 31_000_000.0 / 1.2e-3 / 1e9;
        assert!((s.aggregate_bw_gbs - expected_bw).abs() < 1e-4);

        // Top graphs ordering and per-graph tags (no unsourced peak -> Balanced unless IRQ-bound).
        assert_eq!(s.top_graphs.len(), 2);
        assert_eq!(s.top_graphs[0].name, "l00_gate_up");
        assert!((s.top_graphs[0].achieved_bw_gbs.unwrap() - 30.0).abs() < 1e-5);
        assert!(s.top_graphs[0].peak_bw_pct.is_none());
        assert_eq!(s.top_graphs[0].bottleneck, BottleneckTag::Balanced);
        assert_eq!(s.top_graphs[1].name, "l00_qkv");
        assert_eq!(s.top_graphs[1].bottleneck, BottleneckTag::LaunchIrqBound);

        // TPOT percentiles.
        assert_eq!(s.tpot.count, 5);
        assert!((s.tpot.p50_ms - 30.0).abs() < 1e-6);
        assert!((s.tpot.p95_ms - 48.0).abs() < 1e-6);
        assert!((s.tpot.p99_ms - 49.6).abs() < 1e-6);
        assert!((s.mean_temp_c.unwrap() - 54.0).abs() < 1e-6);
        assert!((s.peak_temp_c.unwrap() - 56.0).abs() < 1e-6);
    }

    let table = live.format_table();
    assert!(!table.contains("% peak"));
    assert!(!table.contains("51.2"));
    assert!(table.contains("Top-10 Hotspot Graphs:"));
    assert!(table.contains("Top-10 Host Gaps (CPU Ops & Driver/IRQ):"));
    assert!(table.contains("ioctl:l00_qkv"));
    assert!(table.contains("LPDDR5-bound"));
    assert!(table.contains("Launch/IRQ-bound"));
    assert_eq!(live.top_host_gaps[0].label, "spin_kv_pool");
    assert_eq!(live.top_host_gaps[1].label, "ioctl:l00_qkv");
    assert_eq!(live.top_host_gaps[1].source, "driver_irq");

    // With a user-supplied reference peak (50.0), % peak and per-graph Lpddr5Bound activate.
    let with_peak = analyze_trace_json_with_peak(&raw_json, Some(50.0)).unwrap();
    assert_eq!(with_peak.lpddr5_peak_gbs, Some(50.0));
    assert!((with_peak.top_graphs[0].peak_bw_pct.unwrap() - 60.0).abs() < 1e-4);
    assert_eq!(with_peak.top_graphs[0].bottleneck, BottleneckTag::Lpddr5Bound);
    let table_with_peak = with_peak.format_table();
    assert!(table_with_peak.contains("/ 50.0 "));
    assert!(table_with_peak.contains("% peak)"));
}

#[test]
fn bottleneck_classification_and_top10_capping() {
    // 1. Host-CPU-bound regime with 15 graphs + 15 host ops -> capped at top 10 each.
    let prof = Profiler::new("host-heavy");
    prof.set_poll_temperature(false);
    for i in 0..15u32 {
        let name = format!("g{i:02}");
        prof.record_npu_call_with_bytes(&name, f64::from(i) * 100.0, 50.0, 45.0, 100_000, 0, 0, false, 1, None);
        prof.record_host_op(
            HostOpKind::Attention,
            format!("attn_{i:02}"),
            0.0,
            f64::from(i + 1) * 100.0,
            Some(i),
            None,
        );
    }
    let s = prof.analyze();
    assert_eq!(s.overall_bottleneck, BottleneckTag::HostCpuBound);
    assert_eq!(s.top_graphs.len(), 10);
    assert_eq!(s.top_host_ops.len(), 10);
    assert_eq!(s.top_host_ops[0].label, "attn_14");

    // 2. Launch/IRQ-bound regime.
    let prof2 = Profiler::new("irq-heavy");
    prof2.set_poll_temperature(false);
    prof2.record_npu_call_with_bytes("tiny", 0.0, 1000.0, 100.0, 64_000, 0, 0, false, 1, None);
    let s2 = prof2.analyze();
    assert_eq!(s2.overall_bottleneck, BottleneckTag::LaunchIrqBound);
}

#[test]
fn disabled_scope_guard_is_noop_and_dxnn_meta_extracts_exact_bytes() {
    // Zero-cost None path compiles and executes without allocating or locking.
    {
        let _guard = Profiler::scope_host(None, HostOpKind::RmsNorm, "rms_norm", Some(0), Some(0));
    }

    // Build a minimal valid DXNN v9 file and verify GraphMeta::from_dxnn extracts exact sizes.
    let rmap = vec![0u8; 960];
    let weight = vec![7u8; 128];
    let graph_info =
        br#"{"inputs":["x"],"outputs":["y"],"toposort_order":["npu_0"],"graphs":[{"name":"npu_0","device":"NPU"}]}"#;
    let rmap_info = br#"{"name":"npu_0","version":{"npu":"M1A_4K"},"counts":{"cmd":1},"memory":[{"name":"RMAP","type":"DRAM","offset":0,"size":960},{"name":"WEIGHT","type":"DRAM","offset":0,"size":128},{"name":"INPUT","type":"DRAM","offset":0,"size":256},{"name":"OUTPUT","type":"DRAM","offset":0,"size":64},{"name":"TEMP","type":"DRAM","offset":0,"size":0}],"inputs":[{"name":"x","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":64,"scale":null,"bias":null,"transpose":null,"shape":[1,16],"shape_encoded":[1,16],"memory":{"name":"INPUT","type":"DRAM","offset":0,"size":256}}],"outputs":[{"name":"y","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":16,"scale":null,"bias":null,"transpose":null,"shape":[1,16],"shape_encoded":[1,16],"memory":{"name":"OUTPUT","type":"DRAM","offset":0,"size":64}}]}"#;

    let mut payload = Vec::new();
    let gi_off = payload.len();
    payload.extend_from_slice(graph_info);
    let rmap_off = payload.len();
    payload.extend_from_slice(&rmap);
    let weight_off = payload.len();
    payload.extend_from_slice(&weight);
    let ri_off = payload.len();
    payload.extend_from_slice(rmap_info);

    let mut header = serde_json::json!({
        "schema_version": 1,
        "version": 9,
        "payload_offset": 32,
        "payload_size": payload.len(),
        "hw_config": {"chip_version": "M1A", "mac": 4, "is_unsigned": false},
        "data": {
            "graph_info": {"type": "str", "offset": gi_off, "size": graph_info.len()},
            "compiled_data": {
                "M1A_4K": {
                    "npu_0": {
                        "rmap": {"type": "bytes", "offset": rmap_off, "size": rmap.len()},
                        "weight": {"type": "bytes", "offset": weight_off, "size": weight.len()},
                        "rmap_info": {"type": "str", "offset": ri_off, "size": rmap_info.len()}
                    }
                }
            }
        }
    });
    let mut text = serde_json::to_string(&header).unwrap();
    for _ in 0..8 {
        let want = 32 + text.len();
        if header["payload_offset"].as_u64() == Some(want as u64) {
            break;
        }
        header["payload_offset"] = serde_json::json!(want);
        text = serde_json::to_string(&header).unwrap();
    }
    let mut raw = Vec::new();
    raw.extend_from_slice(b"DXNN");
    raw.extend_from_slice(&9u32.to_le_bytes());
    raw.extend_from_slice(&(text.len() as u64).to_le_bytes());
    raw.extend_from_slice(&dxnn::crc32(text.as_bytes()).to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());
    raw.extend_from_slice(&[0u8; 8]);
    raw.extend_from_slice(text.as_bytes());
    raw.extend_from_slice(&payload);

    let path = std::env::temp_dir().join(format!("dx_profiler_meta_{}.dxnn", std::process::id()));
    std::fs::write(&path, &raw).unwrap();
    let meta = GraphMeta::from_dxnn("test_layer", &path).unwrap();
    let _ = std::fs::remove_file(&path);

    assert_eq!(meta.weight_bytes, 128);
    assert_eq!(meta.rmap_bytes, 960);
    assert_eq!(meta.input_bytes, 256);
    assert_eq!(meta.output_bytes, 64);
    assert_eq!(meta.dram_bytes(), 1408);
    assert_eq!(meta.commands, 1);
}

#[test]
fn telemetry_temp_parser_handles_millidegrees_degrees_and_missing_files() {
    let dir = std::env::temp_dir();
    let p_milli = dir.join(format!("dx_prof_temp_milli_{}.txt", std::process::id()));
    let p_deg = dir.join(format!("dx_prof_temp_deg_{}.txt", std::process::id()));
    let p_missing = dir.join(format!("dx_prof_temp_missing_{}.txt", std::process::id()));

    std::fs::write(&p_milli, "54250\n").unwrap();
    std::fs::write(&p_deg, "49.5\n").unwrap();

    assert!((parse_temp_file(&p_milli).unwrap() - 54.25).abs() < 1e-6);
    assert!((parse_temp_file(&p_deg).unwrap() - 49.5).abs() < 1e-6);
    assert!(parse_temp_file(&p_missing).is_none());

    let _ = std::fs::remove_file(&p_milli);
    let _ = std::fs::remove_file(&p_deg);
}

#[test]
fn concurrent_batch_preserves_summed_work_without_fabricating_elapsed_fw_or_driver_gap() {
    // Fixture (a): 2.20 ms summed member work inside 2.06 ms call wall (4 overlapping shards).
    // Fixture (b): 2.20 ms summed member work inside 3.00 ms call wall (e.g. two overlapping 1.10 ms members).
    // Neither fixture may emit a fabricated `npu_fw` elapsed span or a fabricated `ioctl_gap` (`0.00` or `0.80 ms`).
    for (wall_us, fw_work_us, dram_bytes, members) in
        [(2060.0, 2200.0, 20_600_000u64, 4u32), (3000.0, 2200.0, 30_000_000u64, 2u32)]
    {
        let prof = Profiler::new("dense");
        prof.set_poll_temperature(false);
        prof.record_npu_call_with_bytes(
            "head_batch",
            100.0,
            wall_us,
            fw_work_us,
            dram_bytes,
            0,
            0,
            true,
            members,
            Some(0),
        );

        let doc = prof.to_trace_document();
        assert!(
            !doc.trace_events.iter().any(|e| e.cat.as_deref() == Some("npu_fw")),
            "concurrent batch must not emit fabricated npu_fw elapsed span (wall={wall_us})"
        );
        assert!(
            !doc.trace_events.iter().any(|e| e.cat.as_deref() == Some("ioctl_gap")),
            "concurrent batch must not emit fabricated ioctl_gap span (wall={wall_us})"
        );
        let drv = doc
            .trace_events
            .iter()
            .find(|e| e.cat.as_deref() == Some("driver_ioctl"))
            .expect("driver_ioctl batch event");
        assert_eq!(drv.dur, Some(wall_us));
        let args = drv.args.as_ref().expect("args");
        assert_eq!(args["wall_us"].as_f64(), Some(wall_us));
        assert_eq!(args["fw_work_us"].as_f64(), Some(fw_work_us));
        assert_eq!(args["timing_mode"].as_str(), Some("concurrent_batch_summed_work"));
        assert!(args.get("fw_us").is_none());
        assert!(args.get("ioctl_us").is_none());

        let expected_wall_bw = (dram_bytes as f64) / (wall_us * 1e-6) / 1e9;
        let live = prof.analyze();
        let json = prof.export_perfetto_json().unwrap();
        let rt = analyze_trace_json(&json).unwrap();
        for sum in [&live, &rt] {
            assert!((sum.total_wall_ms - wall_us / 1000.0).abs() < 1e-6);
            assert_eq!(sum.npu_fw_ms, 0.0);
            assert_eq!(sum.ioctl_gap_ms, 0.0);
            assert!((sum.batch_wall_ms - wall_us / 1000.0).abs() < 1e-6);
            assert!((sum.batch_fw_work_ms - fw_work_us / 1000.0).abs() < 1e-6);
            assert_eq!(sum.aggregate_bw_gbs, 0.0);
            assert!((sum.batch_wall_bw_gbs.unwrap() - expected_wall_bw).abs() < 1e-6);
            assert!(sum.top_host_gaps.is_empty(), "must not fabricate ioctl gap entry");
            assert_eq!(sum.top_graphs.len(), 1);
            let g = &sum.top_graphs[0];
            assert_eq!(g.total_fw_us, None);
            assert_eq!(g.total_ioctl_us, None);
            assert_eq!(g.mean_fw_us, None);
            assert_eq!(g.mean_ioctl_us, None);
            assert_eq!(g.achieved_bw_gbs, None);
            assert!((g.total_fw_work_us - fw_work_us).abs() < 1e-6);
            assert!((g.wall_bw_gbs - expected_wall_bw).abs() < 1e-6);
            assert_eq!(g.bottleneck, BottleneckTag::ConcurrentBatch);
        }
        let table = live.format_table();
        assert!(table.contains("Batch Wall="));
        assert!(table.contains("gap=n/a"));
        assert!(table.contains("Concurrent-batch"));
    }

    // Fixture (c): mixed single-op (n=1) + concurrent batch keeps single-op exact and uncontaminated.
    let prof = Profiler::new("dense");
    prof.set_poll_temperature(false);
    prof.record_npu_call_with_bytes("l00_qkv", 0.0, 1100.0, 1000.0, 30_000_000, 0, 0, false, 1, Some(0));
    prof.record_npu_call_with_bytes("head_batch", 1200.0, 3000.0, 2200.0, 30_000_000, 0, 0, true, 2, Some(0));
    let live = prof.analyze();
    let rt = analyze_trace_json(&prof.export_perfetto_json().unwrap()).unwrap();
    for s in [&live, &rt] {
        assert!((s.npu_fw_ms - 1.0).abs() < 1e-6);
        assert!((s.ioctl_gap_ms - 0.1).abs() < 1e-6);
        assert!((s.batch_wall_ms - 3.0).abs() < 1e-6);
        assert!((s.total_wall_ms - 4.1).abs() < 1e-6);
        assert!((s.aggregate_bw_gbs - 30.0).abs() < 1e-5);
        assert!((s.batch_wall_bw_gbs.unwrap() - 10.0).abs() < 1e-5);
        assert_eq!(s.top_host_gaps.len(), 1);
        assert_eq!(s.top_host_gaps[0].label, "ioctl:l00_qkv");
    }
}

#[test]
fn sanitize_model_label_rejects_paths_and_hostnames() {
    assert_eq!(sanitize_model_label("dense").unwrap(), "dense");
    assert_eq!(sanitize_model_label("Qwen3_0-6B").unwrap(), "Qwen3_0-6B");
    assert!(sanitize_model_label("").is_err());
    assert!(sanitize_model_label("review-node.invalid_review_canary_value").is_err());
    assert!(sanitize_model_label("/tmp/secret").is_err());
    assert!(sanitize_model_label("host:port").is_err());
    assert!(sanitize_model_label("a".repeat(65).as_str()).is_err());
}

#[test]
fn async_split_ioctl_omits_fabricated_fw_slice_and_uses_elapsed_wall_bw() {
    // Reproduces the exact fixed-interval async fixture:
    // submit 0.100..1.600 ms (1500 us), wait 7.127..8.658 ms (1531 us), FW 8.000 ms (8000 us),
    // DRAM traffic 20,008,704 B -> ioctl sum = 3.031 ms, elapsed call wall = 8.558 ms,
    // so wall throughput uses 8.558 ms (not the 3.031 ms ioctl sum).
    let prof = Profiler::new("dense");
    prof.set_poll_temperature(false);
    prof.record_npu_call_async_with_bytes(
        "head00",
        100.0,
        1500.0,
        7127.0,
        1531.0,
        8000.0,
        20_000_000,
        512,
        8192,
        Some(0),
    );

    let doc = prof.to_trace_document();
    assert!(
        doc.trace_events.iter().all(|e| e.cat.as_deref() != Some("npu_fw")),
        "async split ioctl must not fabricate an npu_fw span that could extend past EXEC_WAIT"
    );
    assert!(doc.trace_events.iter().all(|e| e.cat.as_deref() != Some("ioctl_gap")));
    let wait_ev = doc
        .trace_events
        .iter()
        .find(|e| e.cat.as_deref() == Some("driver_ioctl") && e.name == "EXEC_WAIT head00")
        .expect("EXEC_WAIT event");
    let wait_args = wait_ev.args.as_ref().unwrap();
    assert_eq!(wait_args["wall_us"].as_f64(), Some(3031.0));
    assert_eq!(wait_args["call_elapsed_us"].as_f64(), Some(8558.0));
    assert_eq!(wait_args["fw_us"].as_f64(), Some(8000.0));
    assert_eq!(wait_args["dram_bytes"].as_u64(), Some(20_008_704));
    let expected_fw_bw = 20_008_704.0 / (8000.0 * 1e-6) / 1e9;
    let expected_wall_bw = 20_008_704.0 / (8558.0 * 1e-6) / 1e9;
    assert!((wait_args["bw_gbs"].as_f64().unwrap() - expected_fw_bw).abs() < 1e-5);
    assert!((wait_args["wall_bw_gbs"].as_f64().unwrap() - expected_wall_bw).abs() < 1e-5);

    let live = prof.analyze();
    let json = prof.export_perfetto_json().unwrap();
    let rt = analyze_trace_json(&json).unwrap();
    for sum in [&live, &rt] {
        assert!((sum.npu_fw_ms - 8.0).abs() < 1e-6);
        assert!((sum.ioctl_gap_ms).abs() < 1e-9);
        assert_eq!(sum.ioctl_gap_measured_calls, 0);
        assert_eq!(sum.ioctl_gap_unmeasured_calls, 1);
        assert!(sum.top_host_gaps.is_empty());
        assert_eq!(sum.top_graphs.len(), 1);
        let row = &sum.top_graphs[0];
        assert!((row.total_wall_us - 3031.0).abs() < 1e-6);
        assert_eq!(row.total_fw_us, Some(8000.0));
        assert_eq!(row.total_ioctl_us, None);
        assert_eq!(row.ioctl_measured_calls, 0);
        assert!((row.achieved_bw_gbs.unwrap() - expected_fw_bw).abs() < 1e-5);
        assert!((row.wall_bw_gbs - expected_wall_bw).abs() < 1e-5);
        assert!((row.share_of_total_pct - 100.0).abs() < 1e-6);
        let table = sum.format_table();
        assert!(table.contains("Driver/IRQ Gap=n/a (0/1 measured)"), "{table}");
        assert!(!table.contains("Driver/IRQ Gap=0.00 ms"), "{table}");
    }
}

#[test]
fn mixed_sync_and_async_graph_retains_full_share_and_measured_gap_subset() {
    // One graph runs synchronously first (6.400 ms FW + 3.600 ms gap = 10.000 ms wall),
    // then asynchronously after estimator warmup (6.400 ms FW, submit+wait ioctl sum 3.031 ms,
    // call elapsed 8.558 ms). Total accounted = 12.800 + 3.600 = 16.400 ms.
    // The sole graph must account for 100.0% (NOT 78.05%), retain its 1 measured gap in
    // top_host_gaps and GraphHotspot, and report gap availability (1/2 measured).
    let prof = Profiler::new("dense");
    prof.set_poll_temperature(false);
    prof.record_npu_call_with_bytes("head00", 0.0, 10_000.0, 6400.0, 20_000_000, 0, 8192, false, 1, Some(0));
    prof.record_npu_call_async_with_bytes(
        "head00",
        11_000.0,
        1500.0,
        18_027.0,
        1531.0,
        6400.0,
        20_000_000,
        0,
        8192,
        Some(1),
    );

    let live = prof.analyze();
    let json = prof.export_perfetto_json().unwrap();
    let rt = analyze_trace_json(&json).unwrap();
    let expected_wall_bw = (2.0 * 20_008_192.0) / ((10_000.0 + 8558.0) * 1e-6) / 1e9;
    for sum in [&live, &rt] {
        assert!((sum.total_wall_ms - 16.4).abs() < 1e-6);
        assert!((sum.npu_fw_ms - 12.8).abs() < 1e-6);
        assert!((sum.ioctl_gap_ms - 3.6).abs() < 1e-6);
        assert_eq!(sum.ioctl_gap_measured_calls, 1);
        assert_eq!(sum.ioctl_gap_unmeasured_calls, 1);

        assert_eq!(sum.top_graphs.len(), 1);
        let row = &sum.top_graphs[0];
        assert_eq!(row.calls, 2);
        assert_eq!(row.ioctl_measured_calls, 1);
        assert!((row.total_wall_us - 13_031.0).abs() < 1e-6);
        assert_eq!(row.total_fw_us, Some(12_800.0));
        assert_eq!(row.total_ioctl_us, Some(3600.0));
        assert_eq!(row.mean_ioctl_us, Some(3600.0));
        assert!((row.share_of_total_pct - 100.0).abs() < 1e-6);
        assert!((row.wall_bw_gbs - expected_wall_bw).abs() < 1e-5);

        assert_eq!(sum.top_host_gaps.len(), 1);
        let gap = &sum.top_host_gaps[0];
        assert_eq!(gap.source, "driver_irq");
        assert_eq!(gap.label, "ioctl:head00");
        assert_eq!(gap.calls, 1);
        assert!((gap.total_us - 3600.0).abs() < 1e-6);
        assert!((gap.mean_us - 3600.0).abs() < 1e-6);
        assert!((gap.share_of_total_pct - (3600.0 / 16_400.0 * 100.0)).abs() < 1e-5);

        let table = sum.format_table();
        assert!(table.contains("Driver/IRQ Gap=3.60 ms (22.0%, 1/2 measured)"), "{table}");
        assert!(table.contains("3.600(1/2)"), "{table}");
        assert!(table.contains("100.0%"), "{table}");
    }
}

#[test]
fn same_label_sync_and_concurrent_batch_preserves_measured_sync_gap() {
    // Sync call (10.000 ms wall, 6.400 ms FW, 3.600 ms gap) + concurrent 2-member batch
    // (2.060 ms wall, 2.200 ms summed work) sharing label "head".
    let prof = Profiler::new("dense");
    prof.set_poll_temperature(false);
    prof.record_npu_call_with_bytes("head", 0.0, 10_000.0, 6400.0, 20_000_000, 0, 8192, false, 1, Some(0));
    prof.record_npu_call_with_bytes("head", 11_000.0, 2060.0, 2200.0, 20_600_000, 0, 0, true, 2, Some(1));

    let live = prof.analyze();
    let rt = analyze_trace_json(&prof.export_perfetto_json().unwrap()).unwrap();
    for sum in [&live, &rt] {
        assert_eq!(sum.top_graphs.len(), 1);
        let row = &sum.top_graphs[0];
        assert_eq!(row.calls, 2);
        assert_eq!(row.ioctl_measured_calls, 1);
        assert_eq!(row.total_fw_us, None);
        assert_eq!(row.total_ioctl_us, Some(3600.0));
        assert_eq!(row.mean_ioctl_us, Some(3600.0));
        assert!((row.share_of_total_pct - 100.0).abs() < 1e-6);
        assert_eq!(sum.top_host_gaps.len(), 1);
        assert_eq!(sum.top_host_gaps[0].label, "ioctl:head");
        let table = sum.format_table();
        assert!(table.contains("3.600(1/2)"), "{table}");
    }
}

#[test]
fn combined_legacy_v8_and_v9_async_trace_counts_both_dispatches() {
    let combined = r#"{
      "displayTimeUnit": "ms",
      "metadata": {"profiler": "dx-open-profiler", "version": 1, "model": "dense", "resident_lpddr5_bytes": 0},
      "traceEvents": [
        {"name": "head00", "cat": "npu_fw", "ph": "X", "pid": 1, "tid": 1, "ts": 1600.0, "dur": 8000.0,
         "args": {"graph": "head00", "fw_us": 8000.0, "fw_work_us": 8000.0, "wall_us": 3031.0,
                  "timing_mode": "async_split_ioctls", "submit_start_us": 100.0, "submit_dur_us": 1500.0,
                  "wait_start_us": 7127.0, "wait_dur_us": 1531.0, "weight_bytes": 20000000, "rmap_bytes": 512,
                  "io_bytes": 8192, "dram_bytes": 20008704, "is_batch": false, "batch_count": 1}},
        {"name": "EXEC_SUBMIT head00", "cat": "driver_ioctl", "ph": "X", "pid": 2, "tid": 1, "ts": 100.0, "dur": 1500.0,
         "args": {"graph": "head00", "phase": "submit", "timing_mode": "async_split_ioctls", "wall_us": 3031.0, "fw_us": 8000.0}},
        {"name": "EXEC_WAIT head00", "cat": "driver_ioctl", "ph": "X", "pid": 2, "tid": 1, "ts": 7127.0, "dur": 1531.0,
         "args": {"graph": "head00", "phase": "wait", "timing_mode": "async_split_ioctls", "wall_us": 3031.0, "fw_us": 8000.0}},
        {"name": "EXEC_SUBMIT head00", "cat": "driver_ioctl", "ph": "X", "pid": 2, "tid": 1, "ts": 10100.0, "dur": 1500.0,
         "args": {"graph": "head00", "phase": "submit", "timing_mode": "async_split_ioctls", "submit_start_us": 10100.0, "submit_dur_us": 1500.0}},
        {"name": "EXEC_WAIT head00", "cat": "driver_ioctl", "ph": "X", "pid": 2, "tid": 1, "ts": 17127.0, "dur": 1531.0,
         "args": {"graph": "head00", "phase": "wait", "timing_mode": "async_split_ioctls", "fw_us": 8000.0, "fw_work_us": 8000.0,
                  "wall_us": 3031.0, "call_elapsed_us": 8558.0, "submit_start_us": 10100.0, "submit_dur_us": 1500.0,
                  "wait_start_us": 17127.0, "wait_dur_us": 1531.0, "weight_bytes": 20000000, "rmap_bytes": 512,
                  "io_bytes": 8192, "dram_bytes": 20008704, "is_batch": false, "batch_count": 1}}
      ]
    }"#;
    let sum = analyze_trace_json(combined).unwrap();
    assert_eq!(sum.top_graphs.len(), 1);
    assert_eq!(sum.top_graphs[0].calls, 2);
    assert!((sum.npu_fw_ms - 16.0).abs() < 1e-6);
    assert_eq!(sum.aggregate_dram_bytes, 40_017_408);
}

#[test]
fn saved_v8_summary_infers_measured_gap_calls_without_zero_denominator() {
    let v8_json = r#"{
      "model": "dense",
      "total_wall_ms": 2.076,
      "npu_fw_ms": 1.0,
      "ioctl_gap_ms": 1.076,
      "host_cpu_ms": 0.0,
      "npu_fw_pct": 48.16955684007707,
      "ioctl_gap_pct": 51.83044315992293,
      "host_cpu_pct": 0.0,
      "aggregate_dram_bytes": 20000000,
      "aggregate_weight_bytes": 20000000,
      "aggregate_bw_gbs": 20.0,
      "resident_lpddr5_mib": 100.0,
      "peak_temp_c": null,
      "mean_temp_c": null,
      "tpot": {"count": 0, "mean_ms": 0.0, "min_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "mean_tok_per_sec": 0.0},
      "overall_bottleneck": "Launch/IRQ-bound",
      "top_graphs": [{
        "name": "head00",
        "calls": 1,
        "total_wall_us": 2076.0,
        "total_fw_us": 1000.0,
        "total_fw_work_us": 1000.0,
        "total_ioctl_us": 1076.0,
        "mean_fw_us": 1000.0,
        "mean_ioctl_us": 1076.0,
        "weight_bytes": 20000000,
        "io_bytes": 0,
        "dram_bytes": 20000000,
        "achieved_bw_gbs": 20.0,
        "wall_bw_gbs": 9.633911,
        "share_of_total_pct": 100.0,
        "bottleneck": "Launch/IRQ-bound"
      }],
      "top_host_ops": [],
      "top_host_gaps": []
    }"#;
    let sum: dx_profiler::ProfileSummary = serde_json::from_str(v8_json).unwrap();
    assert_eq!(sum.top_graphs[0].ioctl_measured_calls, 1);
    let table = sum.format_table();
    assert!(table.contains("1.076"), "{table}");
    assert!(!table.contains("1.076(0/1)"), "{table}");
}

#[test]
fn host_op_kind_serde_matches_as_str_and_parse() {
    let all = [
        HostOpKind::RmsNorm,
        HostOpKind::Rope,
        HostOpKind::Attention,
        HostOpKind::OutlierMatvec,
        HostOpKind::Fwht,
        HostOpKind::ShortConv,
        HostOpKind::BankSwap,
        HostOpKind::Sampling,
        HostOpKind::SwiGlu,
        HostOpKind::Embed,
        HostOpKind::Other,
    ];
    for kind in all {
        assert_eq!(serde_json::to_value(kind).unwrap(), serde_json::json!(kind.as_str()));
        assert_eq!(HostOpKind::parse(kind.as_str()), kind);
        let roundtrip: HostOpKind = serde_json::from_value(serde_json::json!(kind.as_str())).unwrap();
        assert_eq!(roundtrip, kind);
    }
    assert_eq!(serde_json::to_string(&HostOpKind::SwiGlu).unwrap(), "\"swiglu\"");
    assert_eq!(serde_json::from_str::<HostOpKind>("\"swiglu\"").unwrap(), HostOpKind::SwiGlu);
    assert_eq!(serde_json::from_str::<HostOpKind>("\"swi_glu\"").unwrap(), HostOpKind::SwiGlu);
}

#[test]
fn analyze_clamps_negative_host_op_durations() {
    let trace = r#"{
      "displayTimeUnit": "ms",
      "metadata": {"profiler": "dx-open-profiler", "version": 1, "model": "dense", "resident_lpddr5_bytes": 0},
      "traceEvents": [
        {"name": "l00_qkv", "cat": "npu_fw", "ph": "X", "pid": 1, "tid": 1, "ts": 0.0, "dur": 1000.0,
         "args": {"graph": "l00_qkv", "fw_us": 1000.0, "wall_us": 1000.0, "weight_bytes": 4096, "rmap_bytes": 0,
                  "io_bytes": 0, "is_batch": false, "batch_count": 1}},
        {"name": "rms_norm", "cat": "host_op", "ph": "X", "pid": 3, "tid": 1, "ts": 1000.0, "dur": -500.0,
         "args": {"op_kind": "rms_norm"}}
      ]
    }"#;
    let sum = analyze_trace_json(trace).unwrap();
    assert_eq!(sum.host_cpu_ms, 0.0);
    assert_eq!(sum.host_cpu_pct, 0.0);
    assert!((sum.npu_fw_pct - 100.0).abs() < 1e-6, "npu_fw_pct={}", sum.npu_fw_pct);
    assert!((sum.total_wall_ms - 1.0).abs() < 1e-6);

    let direct = analyze::analyze_records(
        "dense",
        0,
        None,
        &[NpuSpan {
            graph: "l00_qkv".into(),
            start_us: 0.0,
            wall_us: 1000.0,
            fw_us: Some(1000.0),
            fw_work_us: 1000.0,
            ioctl_us: Some(0.0),
            async_ioctls: None,
            weight_bytes: 4096,
            rmap_bytes: 0,
            io_bytes: 0,
            is_batch: false,
            batch_count: 1,
            token_pos: None,
        }],
        &[HostSpan {
            kind: HostOpKind::RmsNorm,
            label: "rms_norm".into(),
            start_us: 1000.0,
            dur_us: -500.0,
            layer: None,
            token_pos: None,
        }],
        &[],
        &[],
    );
    assert_eq!(direct.host_cpu_ms, 0.0);
    assert!((direct.npu_fw_pct - 100.0).abs() < 1e-6);
}
