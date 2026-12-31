// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end CLI tests for the `npu40-rt` extension commands.

use std::process::Command;

use npu40_ext::{
    ArchFamily, BundleEntryMeta, CompressionKind, EntryKind, FEATURE_A16_S8S8_V1,
    FEATURE_BATCHED_GEMM_V1, FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL,
    FLAG_HAS_STREAM_CHUNKS, FLAG_HAS_XYLO_EXT, N40P_HEADER_SIZE, N40P_MAGIC, N40P_VERSION,
    N40P_VERSION_EXTENDED, N40PackArchive, N40PackManifest, PAYLOAD_ALIGN, StreamChunkDesc,
    StreamChunkTable, TOC_ENTRY_SIZE, XyloArch, XyloDynParams, XyloExt, crc32_hash, hex_encode,
    sha256_bytes,
};
use npu40_ioctl::NPU40_DRAM_BASE_ADDR;
use npu40_n40::{N40_MAGIC, N40_SENTINEL, n40_byte_sum};

fn npu40_rt_bin() -> &'static str {
    env!("CARGO_BIN_EXE_npu40-rt")
}

fn build_min_n40_with_ext(a16: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&N40_MAGIC);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&7u16.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.push(4);
    out.push(1);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    // MsgPack: {"info": {}, "xylo_ext": {"schema_version": 1, "xylo_arch": {"family": "Yolo"}}}
    let mut mp = Vec::new();
    mp.push(if a16 { 0x83 } else { 0x82 });
    mp.push(0xa4);
    mp.extend_from_slice(b"info");
    mp.push(0x80); // {}
    mp.push(0xa8);
    mp.extend_from_slice(b"xylo_ext");
    mp.push(0x82); // fixmap(2)
    mp.push(0xae);
    mp.extend_from_slice(b"schema_version");
    mp.push(0x01);
    mp.push(0xa9);
    mp.extend_from_slice(b"xylo_arch");
    mp.push(0x81); // fixmap(1)
    mp.push(0xa6);
    mp.extend_from_slice(b"family");
    mp.push(0xa4);
    mp.extend_from_slice(b"Yolo");
    if a16 {
        mp.extend_from_slice(b"\xa8n40c_sim\x82\xabin_act_bits\x10\xacout_act_bits\x10");
    }
    let padded_channels = if a16 { 128 } else { 8 };

    out.extend_from_slice(b"@MMA");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0x1fe0u32.to_le_bytes());
    out.extend_from_slice(&(mp.len() as u32).to_le_bytes());
    out.extend_from_slice(&mp);
    out.extend_from_slice(&n40_byte_sum(&mp).to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(&N40_SENTINEL);

    out.extend_from_slice(b"@BDY");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(b"@MTA");
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);

    out.extend_from_slice(b"@CRE");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(-2i16).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0x04u32.to_le_bytes()); // Global8
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(&N40_SENTINEL);

    // @IPT 1x1x8
    out.extend_from_slice(b"@IPT");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(b"in");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(-2i16).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0x04u32.to_le_bytes());
    out.extend_from_slice(&0x3fu32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&NPU40_DRAM_BASE_ADDR.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&7u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    for d in [1u32, 1, 8, 1, 1, 8, 1, 1, padded_channels] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    for d in [-1i32, -1, -1] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    let sc = 0.05f32.to_le_bytes();
    out.extend_from_slice(&sc);
    out.extend_from_slice(&n40_byte_sum(&sc).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(&N40_SENTINEL);

    // @OPT 1x1x8
    out.extend_from_slice(b"@OPT");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(b"out");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(-2i16).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0x04u32.to_le_bytes());
    out.extend_from_slice(&0x3fu32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(NPU40_DRAM_BASE_ADDR + 0x1000).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&7u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    for d in [1u32, 1, 8, 1, 1, 8, 1, 1, padded_channels] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    for d in [-1i32, -1, -1] {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    let osc = 0.25f32.to_le_bytes();
    out.extend_from_slice(&osc);
    out.extend_from_slice(&n40_byte_sum(&osc).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(&N40_SENTINEL);

    out.extend_from_slice(b"@SQL");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);

    out.extend_from_slice(b"@BIN");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(b"@RMI");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(b"@CAD");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(b"@RLC");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(&N40_SENTINEL);

    let csum = n40_byte_sum(&out[..0x14]).wrapping_add(n40_byte_sum(&out[0x18..]));
    out[0x14..0x18].copy_from_slice(&csum.to_le_bytes());
    out
}

fn build_min_n40pack(n40: &[u8], declare_a16: bool) -> Vec<u8> {
    build_min_n40pack_with_arch(n40, declare_a16, XyloArch::new(ArchFamily::Yolo))
}

fn build_min_n40pack_with_arch(n40: &[u8], declare_a16: bool, arch: XyloArch) -> Vec<u8> {
    let align = |v: u64, a: u64| (v + (a - 1)) & !(a - 1);
    let sha = sha256_bytes(n40);
    let crc = crc32_hash(n40);
    let mut flags = FLAG_HAS_STREAM_CHUNKS | FLAG_HAS_XYLO_EXT;
    let (version, required_features) = if declare_a16 {
        flags |= FLAG_HAS_A16_ACTIVATIONS;
        (N40P_VERSION_EXTENDED, vec![FEATURE_A16_S8S8_V1.into()])
    } else {
        (N40P_VERSION, Vec::new())
    };
    let mut manifest = N40PackManifest {
        format_version: version,
        bundle_name: "cli-test".into(),
        default_chunk_bytes: 64 * 1024 * 1024,
        xylo_ext: XyloExt {
            xylo_dyn_params: Some(XyloDynParams::npu40_pciecard_default()),
            xylo_arch: Some(arch),
            ..XyloExt::default()
        },
        entries: vec![BundleEntryMeta {
            toc_index: 0,
            name: "yolo.n40".into(),
            kind: EntryKind::N40Subgraph,
            dtype: None,
            shape: Vec::new(),
            compression: CompressionKind::None,
            raw_len: n40.len() as u64,
            stored_len: n40.len() as u64,
            crc32: crc,
            sha256: hex_encode(&sha),
            chunk_range: Some([0, 1]),
            npu_ddr_addr: None,
        }],
        stream_chunks: StreamChunkTable {
            max_chunk_bytes: 64 * 1024 * 1024,
            chunks: vec![StreamChunkDesc {
                chunk_index: 0,
                toc_index: 0,
                entry_name: "yolo.n40".into(),
                logical_offset: 0,
                file_offset: 0,
                comp_len: n40.len() as u64,
                raw_len: n40.len() as u64,
                compression: CompressionKind::None,
                crc32: crc,
                sha256: hex_encode(&sha),
            }],
        },
        expert_table: None,
        required_features,
    };

    let toc_bytes = TOC_ENTRY_SIZE as u64;
    let mut payload_off = align(64 + 512 + toc_bytes, PAYLOAD_ALIGN);
    let (mb, toc_off) = loop {
        manifest.stream_chunks.chunks[0].file_offset = payload_off;
        let mb = serde_json::to_vec(&manifest).unwrap();
        let to = align(64 + mb.len() as u64, 8);
        let po = align(to + toc_bytes, PAYLOAD_ALIGN);
        if po == payload_off {
            break (mb, to);
        }
        payload_off = po;
    };

    let total_size = payload_off + n40.len() as u64;
    let mut hdr = [0u8; N40P_HEADER_SIZE];
    hdr[0..4].copy_from_slice(&N40P_MAGIC);
    hdr[4..6].copy_from_slice(&version.to_le_bytes());
    hdr[6..8].copy_from_slice(&flags.to_le_bytes());
    hdr[0x08..0x10].copy_from_slice(&64u64.to_le_bytes());
    hdr[0x10..0x18].copy_from_slice(&(mb.len() as u64).to_le_bytes());
    hdr[0x18..0x1C].copy_from_slice(&crc32_hash(&mb).to_le_bytes());
    hdr[0x1C..0x20].copy_from_slice(&1u32.to_le_bytes());
    hdr[0x20..0x28].copy_from_slice(&toc_off.to_le_bytes());
    hdr[0x28..0x30].copy_from_slice(&payload_off.to_le_bytes());
    hdr[0x30..0x38].copy_from_slice(&total_size.to_le_bytes());
    let hcrc = crc32_hash(&hdr[0..0x3C]);
    hdr[0x3C..0x40].copy_from_slice(&hcrc.to_le_bytes());

    let mut toc = [0u8; TOC_ENTRY_SIZE];
    toc[0x00..0x04].copy_from_slice(&0u32.to_le_bytes());
    toc[0x04..0x06].copy_from_slice(&0u16.to_le_bytes());
    toc[0x06..0x08].copy_from_slice(&0u16.to_le_bytes());
    toc[0x08..0x10].copy_from_slice(&payload_off.to_le_bytes());
    toc[0x10..0x18].copy_from_slice(&(n40.len() as u64).to_le_bytes());
    toc[0x18..0x20].copy_from_slice(&(n40.len() as u64).to_le_bytes());
    toc[0x20..0x24].copy_from_slice(&crc.to_le_bytes());
    toc[0x24..0x28].copy_from_slice(&crc.to_le_bytes());
    toc[0x28..0x48].copy_from_slice(&sha);

    let mut out = Vec::with_capacity(total_size as usize);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&mb);
    out.resize(toc_off as usize, 0);
    out.extend_from_slice(&toc);
    out.resize(payload_off as usize, 0);
    out.extend_from_slice(n40);
    out
}

#[test]
fn cli_ext_inspect_bundle_inspect_and_bundle_run_mock() {
    let base = std::env::temp_dir().join(format!("npu40_cli_ext_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir");

    let n40_path = base.join("yolo_ext.n40");
    let pack_path = base.join("yolo.n40pack");
    let n40_bytes = build_min_n40_with_ext(false);
    std::fs::write(&n40_path, &n40_bytes).expect("write n40");
    std::fs::write(&pack_path, build_min_n40pack(&n40_bytes, false)).expect("write pack");

    // Standard `npu40-rt inspect --verify-checksums` still works unchanged on enriched .n40!
    let st = Command::new(npu40_rt_bin())
        .args(["inspect"])
        .arg(&n40_path)
        .args(["--verify-checksums"])
        .status()
        .expect("inspect");
    assert!(st.success(), "standard inspect failed");

    // `npu40-rt ext-inspect` displays Yolo architecture from @MMA xylo_ext
    let out = Command::new(npu40_rt_bin())
        .args(["ext-inspect"])
        .arg(&n40_path)
        .output()
        .expect("ext-inspect");
    assert!(out.status.success(), "ext-inspect failed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Yolo"), "stdout: {stdout}");

    // `npu40-rt bundle-inspect --verify` passes CRC-32 + SHA-256 verification
    let out = Command::new(npu40_rt_bin())
        .args(["bundle-inspect"])
        .arg(&pack_path)
        .args(["--verify"])
        .output()
        .expect("bundle-inspect");
    assert!(out.status.success(), "bundle-inspect --verify failed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Verify:        PASS"), "stdout: {stdout}");

    // `npu40-rt bundle-run --mock --mode global8 --iters 5` runs cleanly on MockDevice
    let out = Command::new(npu40_rt_bin())
        .args(["bundle-run"])
        .arg(&pack_path)
        .args(["--mock", "--mode", "global8", "--iters", "5"])
        .output()
        .expect("bundle-run");
    assert!(out.status.success(), "bundle-run failed");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("5 iters"), "stdout: {stdout}");
    assert!(stdout.contains("bar4_writes=8"), "stdout: {stdout}");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn pack_llm_chat_notes_an_unknown_template() {
    let mut arch = XyloArch::new(ArchFamily::Qwen3);
    arch.model_name = Some("Qwen/Qwen3-4B".into());
    arch.chat_template = Some("{{ messages[0].content }}".into());
    let pack = build_min_n40pack_with_arch(&build_min_n40_with_ext(false), false, arch);
    let path = std::env::temp_dir().join(format!(
        "npu40_cli_unknown_chat_{}.n40pack",
        std::process::id()
    ));
    std::fs::write(&path, pack).unwrap();
    let output = Command::new(npu40_rt_bin())
        .arg("pack-llm")
        .arg(&path)
        .args(["--chat", "--mock"])
        .output()
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    // The pack holds no model, so the run stops later, not at the template.
    assert!(!stderr.contains("unsupported chat template"), "{stderr}");
    assert!(stderr.contains("note: xylo_arch.chat_template"), "{stderr}");
    assert!(stderr.contains("--prompt-ids"), "{stderr}");
}

#[test]
fn pack_llm_rejects_existing_trace_before_multimodal_setup() {
    let prompts = std::env::temp_dir().join(format!(
        "npu40_cli_trace_prompts_{}.txt",
        std::process::id()
    ));
    let input = "Keep this prompt.\n";
    std::fs::write(&prompts, input).unwrap();
    let output = Command::new(npu40_rt_bin())
        .arg("pack-llm")
        .arg(prompts.with_extension("n40pack"))
        .args(["--mock", "--prompts-file"])
        .arg(&prompts)
        .arg("--dispatch-trace")
        .arg(&prompts)
        .arg("--vision-pack")
        .arg(prompts.with_extension("vision.n40pack"))
        .arg("--image")
        .arg(prompts.with_extension("ppm"))
        .output()
        .unwrap();
    let after = std::fs::read_to_string(&prompts).unwrap();
    std::fs::remove_file(&prompts).unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(
        stderr.contains("cannot create new dispatch trace"),
        "{stderr}"
    );
    assert!(stderr.contains(&prompts.display().to_string()), "{stderr}");
    assert_eq!(after, input);
}

#[test]
fn bundle_run_mock_rejects_valid_a16_v2_pack() {
    let path = std::env::temp_dir().join(format!("npu40_cli_a16_{}.n40pack", std::process::id()));
    let pack = build_min_n40pack(&build_min_n40_with_ext(true), true);
    let archive = N40PackArchive::from_bytes(pack.clone()).unwrap();
    assert_eq!(archive.header().version, N40P_VERSION_EXTENDED);
    archive.verify_all().expect("verify A16 v2 fixture");
    std::fs::write(&path, pack).unwrap();

    let result = Command::new(npu40_rt_bin())
        .arg("bundle-run")
        .arg(&path)
        .arg("--mock")
        .output();
    std::fs::remove_file(&path).unwrap();

    let result = result.expect("bundle-run");
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains(FEATURE_A16_S8S8_V1), "{stderr}");
    assert!(stderr.contains("npu40-rt pack-llm"), "{stderr}");
}

#[test]
fn bundle_run_mock_rejects_batched_gemm_v1_v2_pack() {
    let path =
        std::env::temp_dir().join(format!("npu40_cli_batched_{}.n40pack", std::process::id()));
    let n40_bytes = build_min_n40_with_ext(false);
    let raw_crc = crc32_hash(&n40_bytes);
    let raw_sha = sha256_bytes(&n40_bytes);
    let manifest = N40PackManifest {
        format_version: N40P_VERSION_EXTENDED,
        bundle_name: "batched-bundle-run-test".into(),
        default_chunk_bytes: 1024 * 1024,
        xylo_ext: XyloExt::default(),
        required_features: vec![FEATURE_BATCHED_GEMM_V1.into()],
        entries: vec![BundleEntryMeta {
            toc_index: 0,
            name: "model.n40".into(),
            kind: EntryKind::N40Subgraph,
            dtype: None,
            shape: vec![],
            compression: CompressionKind::None,
            raw_len: n40_bytes.len() as u64,
            stored_len: n40_bytes.len() as u64,
            crc32: raw_crc,
            sha256: hex_encode(&raw_sha),
            chunk_range: None,
            npu_ddr_addr: None,
        }],
        stream_chunks: StreamChunkTable {
            max_chunk_bytes: 1024 * 1024,
            chunks: vec![],
        },
        expert_table: None,
    };
    let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
    let manifest_crc = crc32_hash(&manifest_bytes);
    let manifest_offset = N40P_HEADER_SIZE as u64;
    let toc_offset = manifest_offset + manifest_bytes.len() as u64;
    let payload_offset =
        (toc_offset + TOC_ENTRY_SIZE as u64).div_ceil(PAYLOAD_ALIGN) * PAYLOAD_ALIGN;
    let total_size = payload_offset + n40_bytes.len() as u64;
    let mut pack = vec![0u8; total_size as usize];
    pack[manifest_offset as usize..manifest_offset as usize + manifest_bytes.len()]
        .copy_from_slice(&manifest_bytes);
    let t = toc_offset as usize;
    pack[t..t + 4].copy_from_slice(&0u32.to_le_bytes());
    pack[t + 4..t + 6].copy_from_slice(&0u16.to_le_bytes());
    pack[t + 6..t + 8].copy_from_slice(&0u16.to_le_bytes());
    pack[t + 8..t + 16].copy_from_slice(&payload_offset.to_le_bytes());
    pack[t + 16..t + 24].copy_from_slice(&(n40_bytes.len() as u64).to_le_bytes());
    pack[t + 24..t + 32].copy_from_slice(&(n40_bytes.len() as u64).to_le_bytes());
    pack[t + 32..t + 36].copy_from_slice(&raw_crc.to_le_bytes());
    pack[t + 36..t + 40].copy_from_slice(&raw_crc.to_le_bytes());
    pack[t + 40..t + 72].copy_from_slice(&raw_sha);
    pack[payload_offset as usize..payload_offset as usize + n40_bytes.len()]
        .copy_from_slice(&n40_bytes);
    let flags = FLAG_HAS_XYLO_EXT | FLAG_HAS_BATCHED_PREFILL;
    let mut hdr = [0u8; N40P_HEADER_SIZE];
    hdr[0..4].copy_from_slice(&N40P_MAGIC);
    hdr[4..6].copy_from_slice(&N40P_VERSION_EXTENDED.to_le_bytes());
    hdr[6..8].copy_from_slice(&flags.to_le_bytes());
    hdr[0x08..0x10].copy_from_slice(&manifest_offset.to_le_bytes());
    hdr[0x10..0x18].copy_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
    hdr[0x18..0x1C].copy_from_slice(&manifest_crc.to_le_bytes());
    hdr[0x1C..0x20].copy_from_slice(&1u32.to_le_bytes());
    hdr[0x20..0x28].copy_from_slice(&toc_offset.to_le_bytes());
    hdr[0x28..0x30].copy_from_slice(&payload_offset.to_le_bytes());
    hdr[0x30..0x38].copy_from_slice(&total_size.to_le_bytes());
    let hcrc = crc32_hash(&hdr[0..0x3C]);
    hdr[0x3C..0x40].copy_from_slice(&hcrc.to_le_bytes());
    pack[0..N40P_HEADER_SIZE].copy_from_slice(&hdr);

    std::fs::write(&path, pack).unwrap();
    let result = Command::new(npu40_rt_bin())
        .arg("bundle-run")
        .arg(&path)
        .arg("--mock")
        .output();
    std::fs::remove_file(&path).unwrap();

    let result = result.expect("bundle-run");
    assert!(!result.status.success());
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains(FEATURE_BATCHED_GEMM_V1), "{stderr}");
    assert!(stderr.contains("npu40-rt pack-llm"), "{stderr}");
}

#[test]
fn cli_ext_xyloq_bundle_inspect_bundle_run_and_corruption_refusal() {
    use npu40_ext::xyloq_layout;

    let base = std::env::temp_dir().join(format!("npu40_cli_xyloq_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("mkdir");

    let n40_bytes = build_min_n40_with_ext(false);
    let native_bytes = build_min_n40pack(&n40_bytes, false);
    let native = N40PackArchive::from_bytes(native_bytes).expect("parse native");

    let mut manifest = native.manifest().clone();
    for ch in &mut manifest.stream_chunks.chunks {
        ch.file_offset = 0;
    }
    let manifest_bytes = serde_json::to_vec(&manifest).expect("manifest json");
    let prog_row = xyloq_layout::entry_row_name(0, EntryKind::N40Subgraph.to_code(), "yolo.n40");
    let mut rows: Vec<(String, &[u8])> = vec![
        (
            xyloq_layout::MANIFEST_ROW_NAME.to_owned(),
            manifest_bytes.as_slice(),
        ),
        (prog_row, n40_bytes.as_slice()),
    ];
    rows.sort_by(|a, b| a.0.cmp(&b.0));

    let xq_path = base.join("yolo.xyloq");
    let mut writer = xyloq::Writer::new(&xq_path, xyloq::DEFAULT_BUDGET).expect("xyloq writer");
    for (name, data) in rows {
        writer
            .add_row(
                xyloq::RowSpec {
                    name: &name,
                    dtype: "blob",
                    shape: &[],
                    part: 0,
                    length: data.len() as u64,
                },
                std::io::Cursor::new(data),
            )
            .expect("add row");
    }
    let mut functions = serde_json::Map::new();
    functions.insert(
        xyloq_layout::GRAPH_ENTRY_ID.to_owned(),
        serde_json::json!({ "in": [["x", "u8"]], "body": [], "out": ["x"] }),
    );
    let mut entries = serde_json::Map::new();
    entries.insert(
        xyloq_layout::GRAPH_ENTRY_ID.to_owned(),
        serde_json::json!({
            "fn": xyloq_layout::GRAPH_ENTRY_ID,
            "in": [["x", "u8", [1], "byte"]],
            "out": [["y", "u8", [1], "byte"]],
            "bounds": {},
            "read": [],
            "write": []
        }),
    );
    let mut assets = serde_json::Map::new();
    assets.insert(
        xyloq_layout::MANIFEST_ASSET_ID.to_owned(),
        serde_json::json!([
            xyloq_layout::MANIFEST_ASSET_FORMAT,
            1,
            xyloq_layout::MANIFEST_ROW_NAME
        ]),
    );
    let mut extra = serde_json::Map::new();
    extra.insert(
        xyloq_layout::EXTRA_FORMAT_KEY.to_owned(),
        serde_json::json!(xyloq_layout::FORMAT_TAG),
    );
    extra.insert(
        xyloq_layout::EXTRA_MANIFEST_ROW_KEY.to_owned(),
        serde_json::json!(xyloq_layout::MANIFEST_ROW_NAME),
    );
    extra.insert(
        xyloq_layout::EXTRA_VERSION_KEY.to_owned(),
        serde_json::json!(native.header().version),
    );
    extra.insert(
        xyloq_layout::EXTRA_FLAGS_KEY.to_owned(),
        serde_json::json!(native.header().flags),
    );
    extra.insert(
        xyloq_layout::EXTRA_RESERVED_KEY.to_owned(),
        serde_json::json!(native.header().reserved),
    );
    let xq_manifest = serde_json::json!({
        "requires": { "xyloq/core": [1, "1.0"] },
        "optional": {},
        "graph": {
            "sets": {},
            "functions": functions,
            "entries": entries,
            "states": {},
            "resources": {}
        },
        "assets": assets,
        "programs": {},
        "extra": extra
    });
    writer.finish(xq_manifest, None).expect("finish xyloq");

    // Rename copy with .n40pack extension to confirm CLI accepts XyloQ by file magic.
    let renamed_path = base.join("yolo_magic.n40pack");
    std::fs::copy(&xq_path, &renamed_path).expect("copy");

    for path in [&xq_path, &renamed_path] {
        let out = Command::new(npu40_rt_bin())
            .args(["bundle-inspect"])
            .arg(path)
            .args(["--verify"])
            .output()
            .expect("bundle-inspect xyloq");
        assert!(out.status.success(), "bundle-inspect failed: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("Verify:        PASS"), "stdout: {stdout}");

        let out = Command::new(npu40_rt_bin())
            .args(["bundle-run"])
            .arg(path)
            .args(["--mock", "--mode", "global8", "--iters", "3"])
            .output()
            .expect("bundle-run xyloq");
        assert!(out.status.success(), "bundle-run failed: {out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("3 iters"), "stdout: {stdout}");
    }

    // Corrupted .xyloq must be refused by bundle-inspect --verify.
    let mut corrupted = std::fs::read(&xq_path).expect("read xyloq");
    let last = corrupted.len() - 1;
    corrupted[last] ^= 0xff;
    let bad_path = base.join("corrupted.xyloq");
    std::fs::write(&bad_path, &corrupted).expect("write corrupted");
    let out = Command::new(npu40_rt_bin())
        .args(["bundle-inspect"])
        .arg(&bad_path)
        .args(["--verify"])
        .output()
        .expect("bundle-inspect corrupted");
    assert!(
        !out.status.success(),
        "corrupted .xyloq must fail bundle-inspect --verify"
    );

    let _ = std::fs::remove_dir_all(&base);
}
