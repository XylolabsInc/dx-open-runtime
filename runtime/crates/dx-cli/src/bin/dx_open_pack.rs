// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `dx_open_pack`: inspect, verify, plan, dry-run/benchmark, and run `.dxpack` (`DXPK` v1)
//! bundles and `.dxnn` v9 `xylo_ext` extensions.

use dx_pack::{
    DEFAULT_DXM1_LPDDR5_BYTES, DeclarativeModelConfig, DxPackArchive, Error, ExecChainScheduler, HybridGraphExecutor,
    MockGraphBackend, Result, SharedWeightPlanner, TensorValue, read_xylo_ext_path,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "dx_open_pack inspect <MODEL.dxpack|MODEL.dxnn>
             verify  <MODEL.dxpack> [--no-sha256]
             plan    <MODEL.dxpack> [--mem-bytes N] [--abi 3|4]
             dry-run <MODEL.dxpack> [--loops N]
             bench-mock <MODEL.dxpack> [--loops N]
             run     <MODEL.dxpack> [--graph NAME] [--inputs DIR] [--outputs DIR] [--spin-us N]
             --bundle <MODEL.dxpack>
";

fn inspect_file(path: &Path) -> Result<()> {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    if ext.eq_ignore_ascii_case("dxnn") {
        let model = dx_rt::inspect(path).map_err(|e| Error::format(e.to_string()))?;
        println!(
            "dxnn={} commands={} input={} B output={} B output_arena={} B",
            path.display(),
            model.commands,
            model.input_bytes,
            model.output_bytes,
            model.output_arena
        );
        match read_xylo_ext_path(path)? {
            Some(x) => {
                let pretty = serde_json::to_string_pretty(&x).map_err(|e| Error::format(e.to_string()))?;
                println!("xylo_ext={pretty}");
            }
            None => println!("xylo_ext=none"),
        }
        return Ok(());
    }

    let archive = DxPackArchive::open(path)?;
    let h = archive.header();
    let m = archive.manifest();
    let cfg = DeclarativeModelConfig::from_manifest(m);
    println!(
        "dxpack={} version={} mmap={} bundle='{}' arch={:?} workload={:?} sections={} graphs={} host_tensors={} total_bytes={}",
        path.display(),
        h.version,
        archive.is_mmap(),
        m.bundle_name,
        m.arch.family,
        cfg.workload,
        archive.toc().len(),
        m.graphs.len(),
        m.host_tensors.len(),
        h.total_size
    );
    println!(
        "config layers={} hidden={} ffn={} heads={}/{} head_dim={} vocab={} hybrid={} kv_per_tok={} B prefill={:?} head_shards={}",
        cfg.num_layers,
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_attention_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.vocab_size,
        cfg.is_hybrid_mixer,
        cfg.kv_cache_bytes_per_token_fp32,
        cfg.prefill_seq_buckets,
        cfg.lm_head_shards
    );
    for p in &m.weight_pools {
        println!(
            "  pool[{}] name='{}' stored={} B logical={} B dedup_saved={} B direct_alias_saved={} B bits={:?}",
            p.pool_id,
            p.name,
            p.total_bytes,
            p.logical_bytes,
            p.dedup_saved_bytes,
            p.direct_alias_saved_bytes,
            p.bitwidths
        );
    }
    for g in &m.graphs {
        println!(
            "  graph {:24} role={:?} cmds={} rmap={} B weight={} B in={} B out={} B slices={}{}",
            g.name,
            g.role,
            g.commands,
            g.rmap_bytes,
            g.weight_bytes,
            g.input_bytes,
            g.output_bytes,
            g.weight_refs.len(),
            if g.xylo_ext.is_some() { " [xylo_ext]" } else { "" }
        );
    }
    for t in &m.host_tensors {
        println!(
            "  host_tensor {:18} dtype={:?} shape={:?} role={:?} bytes={}",
            t.name, t.dtype, t.shape, t.role, t.byte_len
        );
    }
    Ok(())
}

fn verify_bundle(path: &Path, check_sha256: bool) -> Result<()> {
    let archive = DxPackArchive::open(path)?;
    let report = archive.verify(check_sha256);
    if report.ok {
        println!(
            "verify=OK sections={} sha256={} mmap={}",
            report.sections_checked,
            report.sha256_verified,
            archive.is_mmap()
        );
        Ok(())
    } else {
        for issue in &report.issues {
            eprintln!("verify FAIL: {issue}");
        }
        Err(Error::checksum(format!("bundle verification failed ({} issue(s))", report.issues.len())))
    }
}

fn plan_bundle(path: &Path, mem_bytes: u64, abi: u32) -> Result<()> {
    let archive = DxPackArchive::open(path)?;
    let m = archive.manifest();
    let cfg = DeclarativeModelConfig::from_manifest(m);
    let plan = SharedWeightPlanner::new(mem_bytes).plan(m);
    println!(
        "plan bundle='{}' arch={:?} fits={} capacity={} B used={} B unshared={} B saved={} B ({:.1}%)",
        m.bundle_name,
        cfg.family,
        plan.fits_device,
        plan.device_capacity_bytes,
        plan.total_lpddr5_bytes,
        plan.unshared_lpddr5_bytes,
        plan.lpddr5_saved_bytes,
        plan.weight_savings_ratio() * 100.0
    );
    println!(
        "  arena={} B pools={} B rmaps={} B dedicated_weights={} B",
        plan.activation_arena_bytes, plan.pool_lpddr5_bytes, plan.rmap_lpddr5_bytes, plan.dedicated_weight_bytes
    );
    for g in &plan.graph_bindings {
        println!(
            "  graph {:24} cmd=0x{:08x} weight=0x{:08x} shared_alias={}",
            g.name, g.cmd_offset, g.weight_offset, g.shared_pool_alias
        );
    }
    if let Some(chain_spec) = &m.exec_chain {
        let sched = ExecChainScheduler::new(cfg.recommended_spin_us, abi, 8).schedule(chain_spec, &plan)?;
        println!(
            "  exec_chain abi={} slots={} groups={} aliases={} host_copies_eliminated={} B abi4_chain={} abi4_async={}",
            sched.abi_version,
            sched.slots.len(),
            sched.groups.len(),
            sched.aliases.len(),
            sched.host_copies_eliminated_bytes,
            sched.uses_abi4_chain,
            sched.uses_abi4_async_submit
        );
    }
    Ok(())
}

fn dry_run_bundle(path: &Path, loops: u32) -> Result<()> {
    let archive = DxPackArchive::open(path)?;
    let m = archive.manifest();
    let dag = m.hybrid_dag.clone().or_else(|| m.graphs.iter().find_map(|g| g.xylo_ext.as_ref()?.hybrid_dag.clone()));
    let Some(dag) = dag else {
        println!("dry-run: no hybrid_dag in '{}'; verified {} graphs in bundle", m.bundle_name, m.graphs.len());
        return Ok(());
    };
    let mut exec = HybridGraphExecutor::new(dag.clone())?;
    exec.load_host_tensors_from_archive(&archive)?;
    let mut mock = MockGraphBackend::new(true);

    let mut base_inputs = BTreeMap::new();
    for spec in &dag.inputs {
        let n: usize = spec.shape.iter().product::<usize>().max(1);
        let data: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.125).collect();
        base_inputs.insert(spec.name.clone(), TensorValue::new(spec.shape.clone(), data)?);
    }

    let start = Instant::now();
    let mut last_out = BTreeMap::new();
    for _ in 0..loops.max(1) {
        last_out = exec.run(&mut mock, base_inputs.clone())?;
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "dry-run bundle='{}' loops={} total_ms={:.3} mean_ms={:.4} mock_npu_calls={} outputs={}",
        m.bundle_name,
        loops.max(1),
        ms,
        ms / f64::from(loops.max(1)),
        mock.total_calls(),
        last_out.len()
    );
    Ok(())
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn run_live_bundle(
    path: &Path,
    graph_filter: Option<&str>,
    inputs_dir: Option<&Path>,
    outputs_dir: Option<&Path>,
    spin_us: u32,
) -> Result<()> {
    let archive = DxPackArchive::open(path)?;
    let m = archive.manifest();
    let selected: Vec<&dx_pack::BundledGraphDesc> = match graph_filter {
        Some(name) => {
            let g = m
                .graphs
                .iter()
                .find(|g| g.name == name)
                .ok_or_else(|| Error::invalid(format!("graph '{name}' not found in bundle")))?;
            vec![g]
        }
        None => m.graphs.iter().collect(),
    };
    if selected.is_empty() {
        return Err(Error::invalid("bundle contains no NPU graphs"));
    }

    // Materialize requested graphs into temporary .dxnn files for dx-rt::Session residency.
    let tmp_dir = std::env::temp_dir().join(format!("dx_open_pack_live_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir).map_err(|e| Error::io(e.to_string()))?;
    let mut paths: Vec<(String, PathBuf)> = Vec::with_capacity(selected.len());
    for g in &selected {
        let meta_bytes = archive.section_bytes(g.meta_section_id)?;
        let meta: serde_json::Value = serde_json::from_slice(&meta_bytes).map_err(|e| Error::format(e.to_string()))?;
        let rmap = archive.graph_rmap_bytes(&g.name)?;
        let weight = archive.graph_weight_bytes(&g.name)?;
        let raw_dxnn = build_standalone_dxnn(&meta, &rmap, &weight)?;
        let p = tmp_dir.join(format!("{}.dxnn", g.name));
        std::fs::write(&p, raw_dxnn).map_err(|e| Error::io(e.to_string()))?;
        paths.push((g.name.clone(), p));
    }

    let backend_res = dx_pack::DxRtBackend::open(&paths, dx_rt::Submission::Automatic, spin_us);
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let mut backend = backend_res?;

    if let Some(dag) = m.hybrid_dag.clone() {
        let mut exec = HybridGraphExecutor::new(dag.clone())?;
        exec.load_host_tensors_from_archive(&archive)?;
        let mut inputs = BTreeMap::new();
        for spec in &dag.inputs {
            let n: usize = spec.shape.iter().product::<usize>().max(1);
            let data = if let Some(dir) = inputs_dir {
                let raw =
                    std::fs::read(dir.join(format!("{}_0.bin", spec.name))).map_err(|e| Error::io(e.to_string()))?;
                raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
            } else {
                vec![0.0f32; n]
            };
            inputs.insert(spec.name.clone(), TensorValue::new(spec.shape.clone(), data)?);
        }
        let outputs = exec.run(&mut backend, inputs)?;
        if let Some(dir) = outputs_dir {
            std::fs::create_dir_all(dir).map_err(|e| Error::io(e.to_string()))?;
            for (name, tensor) in &outputs {
                let bytes: Vec<u8> = tensor.data.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(dir.join(format!("{name}_0.bin")), bytes).map_err(|e| Error::io(e.to_string()))?;
            }
        }
        println!("live-run bundle='{}' outputs={}", m.bundle_name, outputs.len());
    } else {
        let res = backend.session().residency();
        println!(
            "live-loaded bundle='{}' graphs={} device_bytes={} mapped_bytes={}",
            m.bundle_name, res.graphs, res.device_bytes, res.mapped_bytes
        );
    }
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
fn run_live_bundle(_: &Path, _: Option<&str>, _: Option<&Path>, _: Option<&Path>, _: u32) -> Result<()> {
    Err(Error::runtime("DX-M1 execution requires 64-bit Linux"))
}

#[cfg(any(test, all(target_os = "linux", target_pointer_width = "64")))]
fn build_standalone_dxnn(meta: &serde_json::Value, rmap: &[u8], weight: &[u8]) -> Result<Vec<u8>> {
    let target = meta.get("target").and_then(|v| v.as_str()).unwrap_or("M1A_4K");
    let npu_name = meta.get("npu_graph_name").and_then(|v| v.as_str()).unwrap_or("npu_0");
    let hw = meta
        .get("hw_config")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({"chip_version": "M1A", "mac": 4, "is_unsigned": false}));
    let graph_info = serde_json::to_vec(meta.get("graph_info").ok_or_else(|| Error::format("missing graph_info"))?)
        .map_err(|e| Error::format(e.to_string()))?;
    let rmap_info = serde_json::to_vec(meta.get("rmap_info").ok_or_else(|| Error::format("missing rmap_info"))?)
        .map_err(|e| Error::format(e.to_string()))?;

    let mut payload = Vec::with_capacity(graph_info.len() + rmap.len() + weight.len() + rmap_info.len());
    let gi_off = payload.len();
    payload.extend_from_slice(&graph_info);
    let rmap_off = payload.len();
    payload.extend_from_slice(rmap);
    let weight_off = payload.len();
    payload.extend_from_slice(weight);
    let ri_off = payload.len();
    payload.extend_from_slice(&rmap_info);

    let mut header = serde_json::json!({
        "schema_version": 1,
        "version": 9,
        "payload_offset": 32,
        "payload_size": payload.len(),
        "hw_config": hw,
        "data": {
            "graph_info": {"type": "str", "offset": gi_off, "size": graph_info.len()},
            "compiled_data": {
                target: {
                    npu_name: {
                        "rmap": {"type": "bytes", "offset": rmap_off, "size": rmap.len()},
                        "weight": {"type": "bytes", "offset": weight_off, "size": weight.len()},
                        "rmap_info": {"type": "str", "offset": ri_off, "size": rmap_info.len()}
                    }
                }
            }
        }
    });
    let mut text = serde_json::to_string(&header).map_err(|e| Error::format(e.to_string()))?;
    for _ in 0..8 {
        let want = 32 + text.len();
        if header["payload_offset"].as_u64() == Some(want as u64) {
            break;
        }
        header["payload_offset"] = serde_json::json!(want);
        text = serde_json::to_string(&header).map_err(|e| Error::format(e.to_string()))?;
    }
    let mut out = Vec::with_capacity(32 + text.len() + payload.len());
    out.extend_from_slice(b"DXNN");
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(&dx_pack::crc32(text.as_bytes()).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&[0u8; 8]);
    out.extend_from_slice(text.as_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

fn parse_u64(s: &str, name: &str) -> Result<u64> {
    s.parse::<u64>().map_err(|_| Error::invalid(format!("invalid integer for {name}: {s}")))
}

fn dispatch(args: &[String]) -> Result<bool> {
    let cmd = args.get(1).map_or("", String::as_str);
    match cmd {
        "--help" | "-h" | "" => {
            print!("{USAGE}");
            Ok(cmd == "--help" || cmd == "-h")
        }
        "--bundle" | "inspect" => {
            let file = args.get(2).ok_or_else(|| Error::invalid("missing file path"))?;
            inspect_file(Path::new(file))?;
            Ok(true)
        }
        "verify" => {
            let file = args.get(2).ok_or_else(|| Error::invalid("missing bundle path"))?;
            let no_sha = args[3..].iter().any(|a| a == "--no-sha256");
            verify_bundle(Path::new(file), !no_sha)?;
            Ok(true)
        }
        "plan" => {
            let file = args.get(2).ok_or_else(|| Error::invalid("missing bundle path"))?;
            let mut mem_bytes = DEFAULT_DXM1_LPDDR5_BYTES;
            let mut abi = 4u32;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--mem-bytes" => {
                        i += 1;
                        let v = args.get(i).ok_or_else(|| Error::invalid("missing --mem-bytes value"))?;
                        mem_bytes = parse_u64(v, "--mem-bytes")?;
                    }
                    "--abi" => {
                        i += 1;
                        let v = args.get(i).ok_or_else(|| Error::invalid("missing --abi value"))?;
                        abi = parse_u64(v, "--abi")? as u32;
                    }
                    other => return Err(Error::invalid(format!("unknown option '{other}'"))),
                }
                i += 1;
            }
            plan_bundle(Path::new(file), mem_bytes, abi)?;
            Ok(true)
        }
        "dry-run" | "bench-mock" => {
            let file = args.get(2).ok_or_else(|| Error::invalid("missing bundle path"))?;
            let mut loops = if cmd == "bench-mock" { 100u32 } else { 1u32 };
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--loops" => {
                        i += 1;
                        let v = args.get(i).ok_or_else(|| Error::invalid("missing --loops value"))?;
                        loops = parse_u64(v, "--loops")? as u32;
                    }
                    other => return Err(Error::invalid(format!("unknown option '{other}'"))),
                }
                i += 1;
            }
            dry_run_bundle(Path::new(file), loops)?;
            Ok(true)
        }
        "run" => {
            let file = args.get(2).ok_or_else(|| Error::invalid("missing bundle path"))?;
            let mut graph = None::<String>;
            let mut inputs = None::<PathBuf>;
            let mut outputs = None::<PathBuf>;
            let mut spin_us = dx_rt::DEFAULT_SPIN_US;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--graph" => {
                        i += 1;
                        graph = Some(args.get(i).ok_or_else(|| Error::invalid("missing --graph value"))?.clone());
                    }
                    "--inputs" => {
                        i += 1;
                        inputs =
                            Some(PathBuf::from(args.get(i).ok_or_else(|| Error::invalid("missing --inputs value"))?));
                    }
                    "--outputs" => {
                        i += 1;
                        outputs =
                            Some(PathBuf::from(args.get(i).ok_or_else(|| Error::invalid("missing --outputs value"))?));
                    }
                    "--spin-us" => {
                        i += 1;
                        let v = args.get(i).ok_or_else(|| Error::invalid("missing --spin-us value"))?;
                        spin_us = parse_u64(v, "--spin-us")? as u32;
                    }
                    other => return Err(Error::invalid(format!("unknown option '{other}'"))),
                }
                i += 1;
            }
            run_live_bundle(Path::new(file), graph.as_deref(), inputs.as_deref(), outputs.as_deref(), spin_us)?;
            Ok(true)
        }
        other => {
            eprintln!("dx_open_pack: unknown command '{other}'");
            eprint!("{USAGE}");
            Ok(false)
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match dispatch(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(2),
        Err(e) => {
            eprintln!("dx_open_pack: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_and_usage_dispatch() {
        assert!(dispatch(&["dx_open_pack".into(), "--help".into()]).unwrap());
        assert!(!dispatch(&["dx_open_pack".into()]).unwrap());
        assert!(!dispatch(&["dx_open_pack".into(), "unknown".into()]).unwrap());
    }

    #[test]
    fn standalone_dxnn_rebuilds_valid_v9() {
        let meta = serde_json::json!({
            "target": "M1A_4K",
            "npu_graph_name": "npu_0",
            "hw_config": {"chip_version": "M1A", "mac": 4, "is_unsigned": false},
            "graph_info": {"inputs": ["x"], "outputs": ["y"], "toposort_order": ["npu_0"], "graphs": [{"name": "npu_0", "device": "NPU"}]},
            "rmap_info": {
                "name": "npu_0",
                "version": {"npu": "M1A_4K"},
                "counts": {"cmd": 1},
                "memory": [
                    {"name": "RMAP", "type": "DRAM", "offset": 0, "size": 960},
                    {"name": "WEIGHT", "type": "DRAM", "offset": 0, "size": 64},
                    {"name": "INPUT", "type": "DRAM", "offset": 0, "size": 256},
                    {"name": "OUTPUT", "type": "DRAM", "offset": 0, "size": 64},
                    {"name": "TEMP", "type": "DRAM", "offset": 0, "size": 0}
                ],
                "inputs": [{"name": "x", "dtype": "FLOAT32", "dtype_encoded": "FLOAT32", "layout": "ALIGNED", "align_unit": 64, "scale": null, "bias": null, "transpose": null, "shape": [1, 16], "shape_encoded": [1, 16], "memory": {"name": "INPUT", "type": "DRAM", "offset": 0, "size": 256}}],
                "outputs": [{"name": "y", "dtype": "FLOAT32", "dtype_encoded": "FLOAT32", "layout": "ALIGNED", "align_unit": 16, "scale": null, "bias": null, "transpose": null, "shape": [1, 16], "shape_encoded": [1, 16], "memory": {"name": "OUTPUT", "type": "DRAM", "offset": 0, "size": 64}}]
            }
        });
        let raw = build_standalone_dxnn(&meta, &[0u8; 960], &[1u8; 64]).unwrap();
        let path = std::env::temp_dir().join(format!("dx_open_pack_rebuild_{}.dxnn", std::process::id()));
        std::fs::write(&path, &raw).unwrap();
        let m = dx_rt::inspect(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(m.commands, 1);
        assert_eq!(m.weight.size, 64);
    }
}
