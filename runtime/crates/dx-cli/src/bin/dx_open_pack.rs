// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `dx_open_pack`: inspect, verify, plan, dry-run/benchmark, and run `.dxpack` (`DXPK` v1)
//! bundles and `.dxnn` v9 `xylo_ext` extensions, and report graph weight widths.

#[path = "../version.rs"]
mod version;

use dx_pack::quant::format_widths;
use dx_pack::{
    DEFAULT_DXM1_LPDDR5_BYTES, DeclarativeModelConfig, DxPackArchive, Error, ExecChainScheduler, GraphQuant,
    HybridGraphExecutor, MockGraphBackend, QUANT_FILE, QuantExt, QuantFile, Result, SharedWeightPlanner, TensorValue,
    group_graphs, read_xylo_ext_path,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "dx_open_pack inspect <MODEL.dxpack|MODEL.xyloq|MODEL.dxnn>
             verify  <MODEL.dxpack|MODEL.xyloq> [--no-sha256]
             plan    <MODEL.dxpack|MODEL.xyloq> [--mem-bytes N] [--abi 3|4]
             dry-run <MODEL.dxpack|MODEL.xyloq> [--loops N]
             bench-mock <MODEL.dxpack|MODEL.xyloq> [--loops N]
             run     <MODEL.dxpack|MODEL.xyloq> [--graph NAME] [--inputs DIR] [--outputs DIR] [--spin-us N]
             quant   [--graphs DIR]... <MODEL.dxnn|DIR|quant.json>...
             --bundle <MODEL.dxpack|MODEL.xyloq>
";

const GIB: f64 = (1u64 << 30) as f64;

/// The `xylo_ext` quantization fields of one graph: `quant=W6 blocks=2 method=plus imatrix=1a2b3c4d
/// calibration="..."`, or `quant=none`.
fn quant_fields(q: Option<&QuantExt>) -> String {
    let Some(q) = q else { return "quant=none".to_owned() };
    let mut out = format!("quant={}", q.default_bits.map_or("-".to_owned(), |b| format!("W{}", b.bits())));
    if !q.blocks.is_empty() {
        out += &format!(" blocks={}", q.blocks.len());
    }
    if let Some(m) = &q.method {
        out += &format!(" method={m}");
    }
    if let Some(im) = &q.imatrix {
        out += &format!(" imatrix={}", im.sha256.get(..8).unwrap_or(&im.sha256));
    }
    if let Some(c) = &q.calibration {
        out += &format!(" calibration={c:?}");
    }
    out
}

/// `dx_open_pack quant`: per graph, its weight fetches, widths, section sizes and `xylo_ext`
/// quantization fields; each `quant.json` checked against its graphs; then totals and whether the
/// weight and command sections fit the visible DX-M1 DRAM. Fails when any check fails.
fn quant_report(args: &[String]) -> Result<()> {
    let mut graph_dirs = Vec::<PathBuf>::new();
    let mut inputs = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--graphs" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| Error::invalid("missing --graphs value"))?;
                graph_dirs.push(PathBuf::from(v));
            }
            other if other.starts_with("--") => return Err(Error::invalid(format!("unknown option '{other}'"))),
            other => inputs.push(PathBuf::from(other)),
        }
        i += 1;
    }
    if inputs.is_empty() {
        return Err(Error::invalid("missing graph, directory or quant.json path"));
    }

    // Graphs named directly or found in a directory; quant.json files with the directories their
    // group names resolve in (every --graphs in order, else the directory holding the file).
    let dirs_or = |fallback: PathBuf| if graph_dirs.is_empty() { vec![fallback] } else { graph_dirs.clone() };
    let mut graphs = Vec::new();
    let mut quant_files = Vec::new();
    let has_ext = |p: &Path, ext: &str| p.extension().is_some_and(|x| x.eq_ignore_ascii_case(ext));
    for input in &inputs {
        if input.is_dir() {
            let entries = std::fs::read_dir(input).map_err(|e| Error::io(format!("{}: {e}", input.display())))?;
            let mut found: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| has_ext(p, "dxnn") && p.is_file())
                .collect();
            found.sort();
            graphs.extend(found);
            let file = input.join(QUANT_FILE);
            if file.is_file() {
                quant_files.push((file, dirs_or(input.clone())));
            }
        } else if has_ext(input, "json") {
            let parent = input.parent().map(Path::to_path_buf).unwrap_or_default();
            quant_files.push((input.clone(), dirs_or(parent)));
        } else {
            graphs.push(input.clone());
        }
    }

    // A group's graph that does not open fails both the graph report and the quant.json check
    // with the same message: count it once.
    let mut failures = BTreeSet::new();
    let mut fail = |message: &str| {
        if failures.insert(message.to_owned()) {
            eprintln!("quant FAIL: {message}");
        }
    };
    let mut checks = Vec::new();
    for (file, dirs) in quant_files {
        match QuantFile::read(&file) {
            Ok(q) => {
                graphs.extend(q.bits.keys().filter_map(|name| group_graphs(&dirs, name).ok()).flatten());
                checks.push((file, dirs, q));
            }
            Err(e) => fail(&e.message),
        }
    }
    let mut seen = BTreeSet::new();
    graphs.retain(|g| seen.insert(g.clone()));

    let (mut weight, mut rmap, mut fetched, mut weights) = (0u64, 0u64, 0u64, 0u64);
    let (mut fetches, mut tiles, mut read) = (0, 0, 0);
    for path in &graphs {
        let g = match GraphQuant::open(path) {
            Ok(g) => g,
            Err(e) => {
                fail(&e.message);
                continue;
            }
        };
        println!(
            "graph {} fetches={} tiles={} widths={} weight={} B rmap={} B {}",
            path.display(),
            g.fetches.len(),
            g.tiles(),
            format_widths(&g.widths()),
            g.weight_bytes,
            g.rmap_bytes,
            quant_fields(g.quant.as_ref())
        );
        if let Err(e) = g.verify() {
            fail(&e.message);
        }
        read += 1;
        weight += u64::from(g.weight_bytes);
        rmap += u64::from(g.rmap_bytes);
        fetches += g.fetches.len();
        tiles += g.tiles();
        fetched += g.fetches.iter().filter(|f| f.tile).map(|f| u64::from(f.bytes)).sum::<u64>();
        weights += g.fetches.iter().filter(|f| f.tile).map(|f| f.weights()).sum::<u64>();
    }
    for (file, dirs, q) in &checks {
        let (summary, errors) = q.check(dirs);
        let dirs: Vec<String> = dirs.iter().map(|d| d.display().to_string()).collect();
        println!("{} groups_in={} {summary}", file.display(), dirs.join(","));
        if let Some(c) = &q.calibration {
            println!("{} calibration={c:?}", file.display());
        }
        for e in &errors {
            fail(&e.message);
        }
    }

    let resident = weight + rmap;
    let bpw =
        if weights > 0 { format!(" bits/weight={:.2}", fetched as f64 * 8.0 / weights as f64) } else { String::new() };
    println!(
        "total graphs={read} fetches={fetches} tiles={tiles}{bpw} weight={weight} B rmap={rmap} B weight+rmap={resident} B ({:.2} GiB) \
         dram={DEFAULT_DXM1_LPDDR5_BYTES} B ({:.2} GiB) fits={}",
        resident as f64 / GIB,
        DEFAULT_DXM1_LPDDR5_BYTES as f64 / GIB,
        if resident <= DEFAULT_DXM1_LPDDR5_BYTES { "yes" } else { "no" }
    );
    if !failures.is_empty() {
        return Err(Error::invalid(format!("{} quantization check(s) failed", failures.len())));
    }
    Ok(())
}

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

fn dag_input_elements(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).ok_or_else(|| Error::format("DAG input shape overflow"))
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
        let n = dag_input_elements(&spec.shape)?;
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

#[cfg(any(feature = "sim", all(target_os = "linux", target_pointer_width = "64")))]
fn run_bundle(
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
    for (i, g) in selected.iter().enumerate() {
        let meta_bytes = archive.section_bytes(g.meta_section_id)?;
        let meta: serde_json::Value = serde_json::from_slice(&meta_bytes).map_err(|e| Error::format(e.to_string()))?;
        let rmap = archive.graph_rmap_bytes(&g.name)?;
        let weight = archive.graph_weight_bytes(&g.name)?;
        let raw_dxnn = build_standalone_dxnn(&meta, &rmap, &weight)?;
        // the graph name comes from the bundle and may hold path separators
        let p = tmp_dir.join(format!("{i}.dxnn"));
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
            let n = dag_input_elements(&spec.shape)?;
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

#[cfg(not(any(feature = "sim", all(target_os = "linux", target_pointer_width = "64"))))]
fn run_bundle(_: &Path, _: Option<&str>, _: Option<&Path>, _: Option<&Path>, _: u32) -> Result<()> {
    Err(Error::runtime("DX-M1 execution requires 64-bit Linux"))
}

#[cfg(any(test, feature = "sim", all(target_os = "linux", target_pointer_width = "64")))]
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

fn parse_u32(s: &str, name: &str) -> Result<u32> {
    s.parse::<u32>().map_err(|_| Error::invalid(format!("invalid integer for {name}: {s}")))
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
                        abi = parse_u32(v, "--abi")?;
                        if !matches!(abi, 3 | 4) {
                            return Err(Error::invalid(format!("unsupported --abi value: {abi} (expected 3 or 4)")));
                        }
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
                        loops = parse_u32(v, "--loops")?;
                        if loops == 0 {
                            return Err(Error::invalid("--loops must be >= 1"));
                        }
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
                        spin_us = parse_u32(v, "--spin-us")?;
                    }
                    other => return Err(Error::invalid(format!("unknown option '{other}'"))),
                }
                i += 1;
            }
            run_bundle(Path::new(file), graph.as_deref(), inputs.as_deref(), outputs.as_deref(), spin_us)?;
            Ok(true)
        }
        "quant" => {
            quant_report(&args[2..])?;
            Ok(true)
        }
        other => {
            eprintln!("dx_open_pack: unknown command '{other}'");
            eprint!("{USAGE}");
            Ok(false)
        }
    }
}

pub fn main() -> ExitCode {
    if version::printed("dx_open_pack") {
        return ExitCode::SUCCESS;
    }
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

    /// A one-command graph whose PE0 loads a 96 x 64-byte tile of `bits`-bit weights.
    fn graph_with_fetch(bits: u32) -> Vec<u8> {
        let mut words = [0u32; 240];
        words[0] = 0x2008;
        words[125] = 0x01 | ((bits / 2) << 4);
        words[130] = 0x4001;
        words[131] = (96 << 16) | 96;
        // a weight tile: 64 output channels, n x K x bits == 8 x 64 x 96
        words[94] = 64;
        words[99] = (8 * 96 / bits) << 16;
        let rmap: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        build_standalone_dxnn(&standalone_meta(), &rmap, &[1u8; 64]).unwrap()
    }

    #[test]
    fn quant_report_checks_quant_json() {
        let dir = std::env::temp_dir().join(format!("dx_open_pack_quant_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("l00_qkv.dxnn"), graph_with_fetch(6)).unwrap();
        for s in 0..3 {
            std::fs::write(dir.join(format!("head{s:02}.dxnn")), graph_with_fetch(4)).unwrap();
        }
        let arg = |p: &Path| p.display().to_string();
        let run = |extra: &[String]| {
            let mut args = vec!["dx_open_pack".to_owned(), "quant".to_owned()];
            args.extend_from_slice(extra);
            dispatch(&args)
        };
        // Graphs only, then the directory with a matching quant.json.
        assert!(run(&[arg(&dir.join("l00_qkv.dxnn"))]).unwrap());
        std::fs::write(
            dir.join("quant.json"),
            r#"{"version": 1, "method": "plus", "bits": {"l00_qkv": 6, "head": 4}}"#,
        )
        .unwrap();
        assert!(run(&[arg(&dir)]).unwrap());
        // A quant.json passed as a file, with group names resolved in --graphs.
        let pack = dir.join("pack");
        std::fs::create_dir_all(&pack).unwrap();
        std::fs::write(pack.join("quant.json"), r#"{"version": 1, "bits": {"head": 6}}"#).unwrap();
        let err = run(&["--graphs".to_owned(), arg(&dir), arg(&pack.join("quant.json"))]).unwrap_err();
        assert_eq!(err.message, "3 quantization check(s) failed");
        let err = run(&[arg(&pack)]).unwrap_err();
        assert!(err.message.contains("1 quantization check(s) failed"), "{}", err.message);
        assert!(run(&[]).is_err());
        assert!(run(&["--bogus".to_owned()]).is_err());
        // Groups resolve in every --graphs directory in order.
        let prefill = dir.join("prefill");
        std::fs::create_dir_all(&prefill).unwrap();
        std::fs::write(prefill.join("p00_qkv.dxnn"), graph_with_fetch(6)).unwrap();
        std::fs::write(pack.join("quant.json"), r#"{"version": 1, "bits": {"head": 4, "p00_qkv": 6}}"#).unwrap();
        let both =
            ["--graphs".to_owned(), arg(&dir), "--graphs".to_owned(), arg(&prefill), arg(&pack.join("quant.json"))];
        assert!(run(&both).unwrap());
        let err = run(&["--graphs".to_owned(), arg(&dir), arg(&pack.join("quant.json"))]).unwrap_err();
        assert_eq!(err.message, "1 quantization check(s) failed");
        // A shard that does not open counts once.
        let shards = dir.join("shards");
        std::fs::create_dir_all(&shards).unwrap();
        std::fs::write(shards.join("head00.dxnn"), graph_with_fetch(4)).unwrap();
        std::fs::write(shards.join("head01.dxnn"), b"DXNN").unwrap();
        std::fs::write(shards.join("quant.json"), r#"{"version": 1, "bits": {"head": 4}}"#).unwrap();
        assert_eq!(run(&[arg(&shards)]).unwrap_err().message, "1 quantization check(s) failed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn standalone_meta() -> serde_json::Value {
        serde_json::json!({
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
        })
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

    #[test]
    fn graph_names_cannot_leave_the_temporary_directory() {
        struct Guard(PathBuf);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let make_dxpack = |graph_name: &str| -> Vec<u8> {
            let meta_bytes = serde_json::to_vec(&serde_json::json!({
                "graph_info": {},
                "rmap_info": {}
            }))
            .unwrap();
            let rmap_bytes = vec![0u8; 64];
            let manifest_bytes = serde_json::to_vec(&serde_json::json!({
                "format_version": 1,
                "bundle_name": "names",
                "created_by": "test",
                "arch": {
                    "family": "Vision",
                    "model_name": "test"
                },
                "graphs": [{
                    "name": graph_name,
                    "target": "M1A_4K",
                    "npu_graph_name": "npu_0",
                    "rmap_section_id": 1,
                    "meta_section_id": 0,
                    "commands": 1,
                    "rmap_bytes": 64,
                    "weight_bytes": 0,
                    "input_bytes": 0,
                    "output_bytes": 0,
                    "output_arena": 0,
                    "inputs": [],
                    "outputs": [],
                    "weight_refs": []
                }]
            }))
            .unwrap();

            let toc_offset = dx_pack::HEADER_SIZE as u64;
            let manifest_offset = dx_pack::PAGE_ALIGN;
            let payload_offset =
                dx_pack::format::align_up(manifest_offset + manifest_bytes.len() as u64, dx_pack::PAGE_ALIGN);
            let sec0_offset = payload_offset;
            let sec1_offset = dx_pack::format::align_up(sec0_offset + meta_bytes.len() as u64, dx_pack::PAGE_ALIGN);
            let total_size = sec1_offset + rmap_bytes.len() as u64;

            let mut toc = Vec::with_capacity(2 * dx_pack::TOC_ENTRY_SIZE);
            for (id, kind, offset, data) in [
                (0u32, dx_pack::SectionKind::GraphMeta, sec0_offset, meta_bytes.as_slice()),
                (1u32, dx_pack::SectionKind::GraphRmap, sec1_offset, rmap_bytes.as_slice()),
            ] {
                let crc = dx_pack::crc32(data);
                let sha = dx_pack::sha256_bytes(data);
                toc.extend_from_slice(&id.to_le_bytes());
                toc.extend_from_slice(&(kind as u16).to_le_bytes());
                toc.push(dx_pack::Compression::None as u8);
                toc.push(dx_pack::TOC_FLAG_PAGE_ALIGNED);
                toc.extend_from_slice(&offset.to_le_bytes());
                toc.extend_from_slice(&(data.len() as u64).to_le_bytes());
                toc.extend_from_slice(&(data.len() as u64).to_le_bytes());
                toc.extend_from_slice(&crc.to_le_bytes());
                toc.extend_from_slice(&crc.to_le_bytes());
                toc.extend_from_slice(&sha);
                toc.extend_from_slice(&[0u8; 24]);
            }
            assert_eq!(toc.len(), 2 * dx_pack::TOC_ENTRY_SIZE);

            let mut header = Vec::with_capacity(dx_pack::HEADER_SIZE);
            header.extend_from_slice(dx_pack::DXPK_MAGIC);
            header.extend_from_slice(&dx_pack::DXPK_VERSION.to_le_bytes());
            header.extend_from_slice(&0u16.to_le_bytes());
            header.extend_from_slice(&manifest_offset.to_le_bytes());
            header.extend_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
            header.extend_from_slice(&dx_pack::crc32(&manifest_bytes).to_le_bytes());
            header.extend_from_slice(&2u32.to_le_bytes());
            header.extend_from_slice(&toc_offset.to_le_bytes());
            header.extend_from_slice(&payload_offset.to_le_bytes());
            header.extend_from_slice(&total_size.to_le_bytes());
            let header_crc = dx_pack::crc32(&header);
            header.extend_from_slice(&header_crc.to_le_bytes());
            header.extend_from_slice(&dx_pack::crc32(&toc).to_le_bytes());
            assert_eq!(header.len(), dx_pack::HEADER_SIZE);

            let mut buf = vec![0u8; total_size as usize];
            buf[..dx_pack::HEADER_SIZE].copy_from_slice(&header);
            buf[toc_offset as usize..toc_offset as usize + toc.len()].copy_from_slice(&toc);
            buf[manifest_offset as usize..manifest_offset as usize + manifest_bytes.len()]
                .copy_from_slice(&manifest_bytes);
            buf[sec0_offset as usize..sec0_offset as usize + meta_bytes.len()].copy_from_slice(&meta_bytes);
            buf[sec1_offset as usize..sec1_offset as usize + rmap_bytes.len()].copy_from_slice(&rmap_bytes);
            buf
        };

        assert!(DxPackArchive::from_bytes(make_dxpack("safe")).is_ok());

        let dir_name = format!("dx_open_pack_graph_names_{}", std::process::id());
        let dir = std::env::temp_dir().join(&dir_name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let _guard = Guard(dir.clone());

        let traversal = format!("../{dir_name}/escape");
        let escaped = dir.join("escape.dxnn");
        let bundle = dir.join("traversal.dxpack");
        std::fs::write(&bundle, make_dxpack(&traversal)).unwrap();

        let res = run_bundle(&bundle, None, None, None, 0);
        assert!(res.is_err(), "expected traversal graph name to fail");
        assert!(!escaped.exists(), "run_bundle wrote outside its temp directory to {}", escaped.display());
    }

    #[test]
    fn dry_run_rejects_overflowing_dag_input_shape() {
        let dag = dx_pack::HybridDag {
            inputs: vec![dx_pack::DagTensorSpec {
                name: "x".into(),
                dtype: dx_pack::HostDType::F32,
                shape: vec![usize::MAX, usize::MAX],
            }],
            outputs: vec![dx_pack::DagTensorSpec {
                name: "x".into(),
                dtype: dx_pack::HostDType::F32,
                shape: vec![usize::MAX, usize::MAX],
            }],
            nodes: vec![],
        };
        let manifest_bytes = serde_json::to_vec(&serde_json::json!({
            "format_version": 1,
            "bundle_name": "ovf-dag",
            "created_by": "test",
            "arch": {
                "family": "Vision",
                "model_name": "test"
            },
            "graphs": [],
            "hybrid_dag": dag
        }))
        .unwrap();
        let toc_offset = dx_pack::HEADER_SIZE as u64;
        let manifest_offset = dx_pack::PAGE_ALIGN;
        let payload_offset =
            dx_pack::format::align_up(manifest_offset + manifest_bytes.len() as u64, dx_pack::PAGE_ALIGN);
        let total_size = payload_offset;

        let mut header = Vec::with_capacity(dx_pack::HEADER_SIZE);
        header.extend_from_slice(dx_pack::DXPK_MAGIC);
        header.extend_from_slice(&dx_pack::DXPK_VERSION.to_le_bytes());
        header.extend_from_slice(&0u16.to_le_bytes());
        header.extend_from_slice(&manifest_offset.to_le_bytes());
        header.extend_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
        header.extend_from_slice(&dx_pack::crc32(&manifest_bytes).to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
        header.extend_from_slice(&toc_offset.to_le_bytes());
        header.extend_from_slice(&payload_offset.to_le_bytes());
        header.extend_from_slice(&total_size.to_le_bytes());
        let header_crc = dx_pack::crc32(&header);
        header.extend_from_slice(&header_crc.to_le_bytes());
        header.extend_from_slice(&dx_pack::crc32(&[]).to_le_bytes());

        let mut buf = vec![0u8; total_size as usize];
        buf[..dx_pack::HEADER_SIZE].copy_from_slice(&header);
        buf[manifest_offset as usize..manifest_offset as usize + manifest_bytes.len()].copy_from_slice(&manifest_bytes);

        let path = std::env::temp_dir().join(format!("dx_open_pack_ovf_dag_{}.dxpack", std::process::id()));
        std::fs::write(&path, &buf).unwrap();
        let res = dry_run_bundle(&path, 1);
        let _ = std::fs::remove_file(&path);
        assert!(res.is_err());
    }

    #[test]
    fn dispatch_rejects_truncated_u32_flags() {
        for argv in [
            vec!["dx_open_pack", "plan", "foo.dxpack", "--abi", "4294967300"],
            vec!["dx_open_pack", "dry-run", "foo.dxpack", "--loops", "4294967296"],
            vec!["dx_open_pack", "run", "foo.dxpack", "--spin-us", "4294967296"],
        ] {
            let owned: Vec<String> = argv.into_iter().map(String::from).collect();
            let err = dispatch(&owned).unwrap_err();
            assert_eq!(err.kind, dx_pack::ErrorKind::Invalid);
        }
    }
}
