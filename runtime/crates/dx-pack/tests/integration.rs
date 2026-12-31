// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! End-to-end integration tests for `dx-pack` (archive, `xylo_ext`, shared-weight planner,
//! ABI 4 chain scheduler, pre/post processor, hybrid DAG executor, declarative model config).

use dx_pack::*;
use std::borrow::Cow;
use std::collections::BTreeMap;

/// Build a valid DXPK v1 archive in-memory (matching `dxcc-pack` wire layout) for self-contained
/// runtime testing; cross-repo round-trip against actual `dxcc-pack` output is also verified.
fn encode_dxpk(manifest: &DxPackManifest, sections: &[(SectionKind, Compression, Vec<u8>)]) -> Vec<u8> {
    let manifest_bytes = serde_json::to_vec(manifest).unwrap();
    let manifest_crc = crc32fast::hash(&manifest_bytes);

    let mut stored_list = Vec::with_capacity(sections.len());
    let mut any_comp = false;
    for (kind, codec, raw) in sections {
        let (actual_codec, stored) = match codec {
            Compression::None => (Compression::None, raw.clone()),
            Compression::Lz4 => (Compression::Lz4, lz4_flex::block::compress(raw)),
            Compression::Zstd => (
                Compression::Zstd,
                ruzstd::encoding::compress_to_vec(raw.as_slice(), ruzstd::encoding::CompressionLevel::Fastest),
            ),
        };
        if actual_codec != Compression::None {
            any_comp = true;
        }
        stored_list.push((*kind, actual_codec, stored, raw.len() as u64, crc32fast::hash(raw), sha256_bytes(raw)));
    }

    let toc_offset = HEADER_SIZE as u64;
    let toc_len = (stored_list.len() * TOC_ENTRY_SIZE) as u64;
    let manifest_offset = align_up(toc_offset + toc_len, PAGE_ALIGN);
    let payload_offset = align_up(manifest_offset + manifest_bytes.len() as u64, PAGE_ALIGN);

    let mut cursor = payload_offset;
    let mut toc_raw = Vec::with_capacity(toc_len as usize);
    let mut offsets = Vec::with_capacity(stored_list.len());
    for (idx, (kind, codec, stored, uncomp_len, uncomp_crc, digest)) in stored_list.iter().enumerate() {
        cursor = align_up(cursor, PAGE_ALIGN);
        offsets.push(cursor);
        let mut e = [0u8; TOC_ENTRY_SIZE];
        e[0..4].copy_from_slice(&(idx as u32).to_le_bytes());
        e[4..6].copy_from_slice(&(*kind as u16).to_le_bytes());
        e[6] = *codec as u8;
        e[7] = TOC_FLAG_PAGE_ALIGNED;
        e[8..16].copy_from_slice(&cursor.to_le_bytes());
        e[16..24].copy_from_slice(&(stored.len() as u64).to_le_bytes());
        e[24..32].copy_from_slice(&uncomp_len.to_le_bytes());
        e[32..36].copy_from_slice(&crc32fast::hash(stored).to_le_bytes());
        e[36..40].copy_from_slice(&uncomp_crc.to_le_bytes());
        e[40..72].copy_from_slice(digest);
        toc_raw.extend_from_slice(&e);
        cursor += stored.len() as u64;
    }
    let total_size = cursor;
    let toc_crc = crc32fast::hash(&toc_raw);

    let mut flags = FLAG_HAS_SHA256;
    if any_comp {
        flags |= FLAG_HAS_COMPRESSION;
    }
    if !manifest.weight_pools.is_empty() {
        flags |= FLAG_HAS_SHARED_WEIGHT_POOL;
    }

    let mut hdr = [0u8; HEADER_SIZE];
    hdr[0..4].copy_from_slice(DXPK_MAGIC);
    hdr[4..6].copy_from_slice(&DXPK_VERSION.to_le_bytes());
    hdr[6..8].copy_from_slice(&flags.to_le_bytes());
    hdr[8..16].copy_from_slice(&manifest_offset.to_le_bytes());
    hdr[16..24].copy_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
    hdr[24..28].copy_from_slice(&manifest_crc.to_le_bytes());
    hdr[28..32].copy_from_slice(&(stored_list.len() as u32).to_le_bytes());
    hdr[32..40].copy_from_slice(&toc_offset.to_le_bytes());
    hdr[40..48].copy_from_slice(&payload_offset.to_le_bytes());
    hdr[48..56].copy_from_slice(&total_size.to_le_bytes());
    let hcrc = crc32fast::hash(&hdr[0..56]);
    hdr[56..60].copy_from_slice(&hcrc.to_le_bytes());
    hdr[60..64].copy_from_slice(&toc_crc.to_le_bytes());

    let mut out = Vec::with_capacity(total_size as usize);
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&toc_raw);
    out.resize(manifest_offset as usize, 0);
    out.extend_from_slice(&manifest_bytes);
    for (off, (_, _, stored, ..)) in offsets.into_iter().zip(stored_list.iter()) {
        out.resize(off as usize, 0);
        out.extend_from_slice(stored);
    }
    out
}

fn align_up(n: u64, align: u64) -> u64 {
    (n + align - 1) & !(align - 1)
}

fn sample_arch(family: ArchFamily) -> ArchSpec {
    ArchSpec {
        family,
        model_name: format!("{family:?}-demo"),
        num_layers: 24,
        hidden_size: 2048,
        intermediate_size: 7680,
        num_attention_heads: 16,
        num_kv_heads: 4,
        head_dim: 128,
        rope_theta: 1_000_000.0,
        rope_scaling: None,
        norm_eps: 1e-5,
        norm_type: NormKind::RmsNorm,
        activation: ActivationKind::SwiGLU,
        vocab_size: 128_000,
        max_position_embeddings: 32_768,
        tie_embeddings: false,
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
        layer_kinds: (0..24).map(|i| if i % 4 == 2 { LayerKind::Attention } else { LayerKind::ShortConv }).collect(),
        short_conv_kernel: Some(7),
        qk_norm: true,
        sliding_window: Some(256),
        vision_encoder: None,
        audio_encoder: None,
        extra: BTreeMap::new(),
    }
}

fn make_graph(
    name: &str,
    role: GraphRole,
    rmap_sec: u32,
    weight_bytes: u32,
    pool_off: u64,
    direct: bool,
) -> BundledGraphDesc {
    BundledGraphDesc {
        name: name.into(),
        role,
        target: "M1A_4K".into(),
        npu_graph_name: "npu_0".into(),
        rmap_section_id: rmap_sec,
        meta_section_id: rmap_sec,
        commands: 4,
        rmap_bytes: 3840,
        weight_bytes,
        input_bytes: 4096,
        output_bytes: 4096,
        output_arena: 8192,
        inputs: vec![],
        outputs: vec![],
        weight_refs: vec![WeightSliceRef {
            pool_id: 0,
            pool_offset: pool_off,
            graph_weight_offset: 0,
            byte_len: u64::from(weight_bytes),
            direct_alias: direct,
        }],
        xylo_ext: None,
    }
}

#[test]
fn archive_mmap_decompression_and_corruption_checks() {
    let weights = vec![0x5au8; 16384];
    let rmap = vec![0x11u8; 3840];
    let norms: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let norm_bytes: Vec<u8> = norms.iter().flat_map(|v| v.to_le_bytes()).collect();

    let manifest = DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "test-bundle".into(),
        created_by: "test".into(),
        arch: sample_arch(ArchFamily::Lfm3),
        weight_pools: vec![WeightPoolDesc {
            pool_id: 0,
            name: "main".into(),
            section_id: 0,
            total_bytes: weights.len() as u64,
            logical_bytes: (weights.len() * 4) as u64,
            dedup_saved_bytes: (weights.len() * 3) as u64,
            direct_alias_saved_bytes: (weights.len() * 3) as u64,
            unique_chunks: 4,
            reused_chunks: 12,
            bitwidths: vec![6],
        }],
        graphs: vec![
            make_graph("prefill_128", GraphRole::Prefill { seq_len: 128 }, 1, 16384, 0, true),
            make_graph("prefill_32", GraphRole::Prefill { seq_len: 32 }, 1, 16384, 0, true),
            make_graph("prefill_8", GraphRole::Prefill { seq_len: 8 }, 1, 16384, 0, true),
            make_graph("decode_1", GraphRole::Decode, 1, 16384, 0, true),
        ],
        host_tensors: vec![HostTensorEntry {
            name: "norms.f32".into(),
            dtype: HostDType::F32,
            shape: vec![4],
            role: HostTensorRole::Norm,
            section_id: 2,
            offset_in_section: 0,
            byte_len: norm_bytes.len() as u64,
        }],
        tokenizer_section_id: Some(3),
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: BTreeMap::new(),
    };

    for codec in [Compression::None, Compression::Lz4, Compression::Zstd] {
        let raw = encode_dxpk(
            &manifest,
            &[
                (SectionKind::WeightPool, codec, weights.clone()),
                (SectionKind::GraphRmap, codec, rmap.clone()),
                (SectionKind::HostTensor, codec, norm_bytes.clone()),
                (SectionKind::Tokenizer, codec, br#"{"vocab":128000}"#.to_vec()),
            ],
        );

        let path = std::env::temp_dir().join(format!("dx_pack_test_{}_{codec:?}.dxpack", std::process::id()));
        std::fs::write(&path, &raw).unwrap();
        let arch = DxPackArchive::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        assert!(arch.is_mmap(), "Linux open() must use zero-copy mmap");

        let rep = arch.verify(true);
        assert!(rep.ok, "issues: {:?}", rep.issues);
        assert_eq!(arch.host_tensor_f32("norms.f32").unwrap(), norms);
        assert_eq!(arch.graph_weight_bytes("decode_1").unwrap(), weights);
        assert_eq!(arch.graph_rmap_bytes("prefill_128").unwrap().as_ref(), rmap.as_slice());
        assert_eq!(arch.tokenizer_bytes().unwrap().unwrap().as_ref(), br#"{"vocab":128000}"#);
        if codec == Compression::None {
            assert!(matches!(arch.section_bytes(0).unwrap(), Cow::Borrowed(_)));
        }

        // Flip a byte in the last payload section -> verify catches corruption.
        let mut corrupted = raw;
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0x80;
        let bad_arch = DxPackArchive::from_bytes(corrupted).unwrap();
        assert!(!bad_arch.verify(true).ok);
    }
}

#[test]
fn dxnn_v9_with_xylo_ext_reads_cleanly_in_both_dxnn_and_dx_pack() {
    // Construct a minimal spec-valid DXNN v9 file WITH an attached xylo_ext "str" section.
    let rmap = vec![0u8; 960];
    let weight = vec![1u8; 64];
    let graph_info =
        br#"{"inputs":["x"],"outputs":["y"],"toposort_order":["npu_0"],"graphs":[{"name":"npu_0","device":"NPU"}]}"#;
    let rmap_info = br#"{"name":"npu_0","version":{"npu":"M1A_4K"},"counts":{"cmd":1},"memory":[{"name":"RMAP","type":"DRAM","offset":0,"size":960},{"name":"WEIGHT","type":"DRAM","offset":0,"size":64},{"name":"INPUT","type":"DRAM","offset":0,"size":256},{"name":"OUTPUT","type":"DRAM","offset":0,"size":64},{"name":"TEMP","type":"DRAM","offset":0,"size":0}],"inputs":[{"name":"x","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":64,"scale":null,"bias":null,"transpose":null,"shape":[1,16],"shape_encoded":[1,16],"memory":{"name":"INPUT","type":"DRAM","offset":0,"size":256}}],"outputs":[{"name":"y","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":16,"scale":null,"bias":null,"transpose":null,"shape":[1,16],"shape_encoded":[1,16],"memory":{"name":"OUTPUT","type":"DRAM","offset":0,"size":64}}]}"#;

    let ext = XyloExt {
        version: XYLO_EXT_VERSION,
        quant: Some(QuantExt { default_bits: Some(WeightBits::W4), two_plane_residual: true, ..Default::default() }),
        io_hints: Some(IoHints {
            classification: Some(ClassificationHint { apply_softmax: true, top_k: 3, temperature: 1.0 }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let ext_bytes = serde_json::to_vec(&ext).unwrap();

    let mut payload = Vec::new();
    let gi_off = payload.len();
    payload.extend_from_slice(graph_info);
    let rmap_off = payload.len();
    payload.extend_from_slice(&rmap);
    let weight_off = payload.len();
    payload.extend_from_slice(&weight);
    let ri_off = payload.len();
    payload.extend_from_slice(rmap_info);
    let ext_off = payload.len();
    payload.extend_from_slice(&ext_bytes);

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
            },
            "xylo_ext": {"type": "str", "offset": ext_off, "size": ext_bytes.len()}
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

    let path = std::env::temp_dir().join(format!("dx_pack_xylo_ext_{}.dxnn", std::process::id()));
    std::fs::write(&path, &raw).unwrap();

    // 1. Existing unmodified dxnn::inspect MUST parse this file with zero issues (backward compatibility!).
    let model = dxnn::inspect(&path).expect("stock dxnn::inspect must ignore xylo_ext");
    assert_eq!(model.commands, 1);
    assert_eq!(model.weight.size, 64);

    // 2. dx_pack::read_xylo_ext_path reads our exact extension cleanly.
    let parsed_ext = read_xylo_ext_path(&path).unwrap().expect("xylo_ext present");
    assert_eq!(parsed_ext, ext);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn shared_weight_planner_and_abi4_chain_scheduler() {
    let weight_sz = 1_048_576u32; // 1 MiB per graph
    let manifest = DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "shared-llm".into(),
        created_by: "test".into(),
        arch: sample_arch(ArchFamily::Qwen3),
        weight_pools: vec![WeightPoolDesc {
            pool_id: 0,
            name: "main".into(),
            section_id: 0,
            total_bytes: u64::from(weight_sz),
            logical_bytes: u64::from(weight_sz) * 4,
            dedup_saved_bytes: u64::from(weight_sz) * 3,
            direct_alias_saved_bytes: u64::from(weight_sz) * 3,
            unique_chunks: 256,
            reused_chunks: 768,
            bitwidths: vec![6],
        }],
        graphs: vec![
            make_graph("prefill_128", GraphRole::Prefill { seq_len: 128 }, 1, weight_sz, 0, true),
            make_graph("prefill_32", GraphRole::Prefill { seq_len: 32 }, 2, weight_sz, 0, true),
            make_graph("prefill_8", GraphRole::Prefill { seq_len: 8 }, 3, weight_sz, 0, true),
            make_graph("decode_1", GraphRole::Decode, 4, weight_sz, 0, true),
            make_graph("head_0", GraphRole::LmHead { shard: 0 }, 5, 4096, 0, false),
            make_graph("head_1", GraphRole::LmHead { shard: 1 }, 6, 4096, 0, false),
        ],
        host_tensors: vec![],
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: Some(ExecChainSpec {
            abi_version: 4,
            max_chain: 8,
            steps: vec![
                ChainStep {
                    step_id: 0,
                    graph_name: "decode_1".into(),
                    schedule: CoreSchedule::SingleCore,
                    skip_in: false,
                    skip_out: true,
                    spin_us: Some(500),
                },
                ChainStep {
                    step_id: 1,
                    graph_name: "head_0".into(),
                    schedule: CoreSchedule::ThreeCoreBatch { batch_group: "lm_head".into() },
                    skip_in: true,
                    skip_out: false,
                    spin_us: Some(500),
                },
                ChainStep {
                    step_id: 2,
                    graph_name: "head_1".into(),
                    schedule: CoreSchedule::ThreeCoreBatch { batch_group: "lm_head".into() },
                    skip_in: true,
                    skip_out: false,
                    spin_us: Some(500),
                },
            ],
            aliases: vec![BufferAlias {
                src_step: 0,
                src_output_offset: 0,
                dst_step: 1,
                dst_input_offset: 0,
                byte_len: 4096,
                zero_copy: true,
            }],
            async_pipeline: Some(AsyncPipelineSpec {
                stages: 2,
                num_cores: 3,
                use_exec_submit: true,
                use_exec_chain: true,
            }),
        }),
        metadata: BTreeMap::new(),
    };

    let plan = SharedWeightPlanner::default().plan(&manifest);
    assert!(plan.fits_device);
    assert_eq!(plan.lpddr5_saved_bytes, u64::from(weight_sz) * 3);
    assert!(plan.weight_savings_ratio() > 0.74);

    // All 4 prefill/decode graphs bind to the exact same single-copy LPDDR5 weight address.
    let w0 = plan.graph("prefill_128").unwrap().weight_offset;
    for name in ["prefill_32", "prefill_8", "decode_1"] {
        let g = plan.graph(name).unwrap();
        assert!(g.shared_pool_alias);
        assert_eq!(g.weight_offset, w0);
    }
    assert!(!plan.graph("head_0").unwrap().shared_pool_alias);

    // Lower ExecChainSpec against the MemoryPlan.
    let sched = ExecChainScheduler::default().schedule(manifest.exec_chain.as_ref().unwrap(), &plan).unwrap();
    assert!(sched.uses_abi4_chain);
    assert_eq!(sched.slots.len(), 2); // step 0 + coalesced 3-core batch [head_0, head_1]
    assert!(sched.slots[1].three_core_batch);
    assert_eq!(sched.slots[1].graph_names, vec!["head_0", "head_1"]);
    assert_eq!(sched.slots[0].output_offset, sched.slots[1].input_offset);
    assert_eq!(sched.slots[0].flags & PLAN_FLAG_SKIP_OUT, PLAN_FLAG_SKIP_OUT);
    assert_eq!(sched.slots[1].flags & PLAN_FLAG_SKIP_IN, PLAN_FLAG_SKIP_IN);
    assert_eq!(sched.host_copies_eliminated_bytes, 4096);
    assert_eq!(sched.groups.len(), 1);
    assert_eq!(sched.groups[0].slots, vec![0, 1]);
}

#[test]
fn prepost_rgb_letterbox_softmax_yolo_and_mel() {
    // 1. Letterbox 4x2 -> 4x4 (pad_y = 1 top and bottom with 114).
    let rgb = vec![200u8; 4 * 2 * 3];
    let lb_hint = LetterboxHint { target_width: 4, target_height: 4, pad_value: 114, stride_align: 2 };
    let (boxed, tf) = PrePostProcessor::letterbox_rgb(&rgb, 4, 2, &lb_hint).unwrap();
    assert_eq!(boxed.len(), 4 * 4 * 3);
    assert_eq!((tf.scale, tf.pad_x, tf.pad_y), (1.0, 0.0, 1.0));
    assert_eq!(boxed[0], 114);
    assert_eq!(boxed[4 * 3], 200);

    // 2. RGB normalize NCHW & NHWC padded stride.
    let norm_hint = RgbNormalizeHint {
        mean: [0.5, 0.5, 0.5],
        std: [0.5, 0.5, 0.5],
        scale: 1.0 / 255.0,
        bgr: false,
        output_layout: TensorLayout::Nchw,
        nhwc_stride_bytes: None,
        letterbox: None,
    };
    let nchw = PrePostProcessor::rgb_normalize(&[255, 0, 127, 0, 255, 128], 2, 1, &norm_hint).unwrap();
    assert!((nchw[0] - 1.0).abs() < 1e-5);
    assert!((nchw[1] - (-1.0)).abs() < 1e-5);
    assert!((nchw[2] - (-1.0)).abs() < 1e-5);
    assert!((nchw[3] - 1.0).abs() < 1e-5);

    let nhwc_hint = RgbNormalizeHint { output_layout: TensorLayout::Nhwc, nhwc_stride_bytes: Some(64), ..norm_hint };
    let nhwc = PrePostProcessor::rgb_normalize(&[255, 0, 0, 0, 255, 0], 2, 1, &nhwc_hint).unwrap();
    assert_eq!(nhwc.len(), 16); // 64 bytes / 4 bytes per f32
    assert!((nhwc[0] - 1.0).abs() < 1e-5);
    assert_eq!(nhwc[15], 0.0);

    // 3. Softmax & Top-K classification.
    let cls = PrePostProcessor::classify(
        &[1.0, 3.0, 2.0, -1.0],
        &ClassificationHint { apply_softmax: true, top_k: 2, temperature: 1.0 },
    );
    assert_eq!(cls.len(), 2);
    assert_eq!(cls[0].0, 1);
    assert_eq!(cls[1].0, 2);
    assert!(cls[0].1 > cls[1].1);

    // 4. Anchor-free YOLO decode + NMS (overlapping same-class box suppressed, distinct class kept).
    let yolo_hint = YoloHint {
        anchor_free: true,
        num_classes: 2,
        reg_max: 0,
        strides: vec![8],
        conf_threshold: 0.5,
        iou_threshold: 0.45,
        max_detections: 10,
        input_width: 100,
        input_height: 100,
        class_agnostic: false,
    };
    // 3 boxes: [cx, cy, w, h, cls0, cls1]
    let raw_boxes = vec![
        50.0, 50.0, 20.0, 20.0, 0.90, 0.10, // class 0 high score
        51.0, 50.0, 20.0, 20.0, 0.75, 0.05, // class 0 overlapping -> suppressed
        50.0, 50.0, 20.0, 20.0, 0.05, 0.85, // class 1 same spot -> kept
    ];
    let dets = PrePostProcessor::yolo_decode_and_nms(&raw_boxes, 3, &yolo_hint, None).unwrap();
    assert_eq!(dets.len(), 2);
    assert_eq!(dets[0].class_id, 0);
    assert_eq!(dets[1].class_id, 1);

    // 5. Audio Mel spectrogram on 440 Hz sine wave.
    let pcm: Vec<f32> = (0..1600).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin()).collect();
    let mel = PrePostProcessor::audio_mel_spectrogram(
        &pcm,
        &AudioMelHint {
            sample_rate: 16_000,
            n_fft: 256,
            hop_length: 128,
            win_length: 256,
            n_mels: 32,
            f_min: 0.0,
            f_max: 8_000.0,
            log_floor: 1e-10,
            center: true,
        },
    )
    .unwrap();
    assert!(!mel.is_empty());
    assert!(mel.iter().all(|v| v.is_finite()));
}

#[test]
fn hybrid_dag_executor_runs_all_host_ops_and_mock_npu_graphs() {
    // Nodes intentionally given out of topological order to verify Kahn scheduling.
    let dag = HybridDag {
        inputs: vec![DagTensorSpec { name: "x".into(), dtype: HostDType::F32, shape: vec![2, 4] }],
        outputs: vec![
            DagTensorSpec { name: "probs".into(), dtype: HostDType::F32, shape: vec![2, 4] },
            DagTensorSpec { name: "top_vals".into(), dtype: HostDType::F32, shape: vec![2] },
        ],
        nodes: vec![
            DagNode {
                id: "topk".into(),
                op: DagOp::TopK { k: 2, largest: true, sorted: true },
                inputs: vec!["probs".into()],
                outputs: vec!["top_vals".into(), "top_idx".into()],
            },
            DagNode {
                id: "softmax".into(),
                op: DagOp::Softmax { axis: -1, temperature: 1.0 },
                inputs: vec!["cat".into()],
                outputs: vec!["probs".into()],
            },
            DagNode {
                id: "concat".into(),
                op: DagOp::Concat { axis: -1 },
                inputs: vec!["swi".into(), "ge".into()],
                outputs: vec!["cat".into()],
            },
            DagNode {
                id: "swiglu".into(),
                op: DagOp::SwiGLU { split_dim: None },
                inputs: vec!["sconv".into()],
                outputs: vec!["swi".into()],
            },
            DagNode {
                id: "geglu".into(),
                op: DagOp::GeGLU { approximate: true, split_dim: None },
                inputs: vec!["ln".into()],
                outputs: vec!["ge".into()],
            },
            DagNode {
                id: "ln".into(),
                op: DagOp::LayerNorm { eps: 1e-5, weight_tensor: None, bias_tensor: None },
                inputs: vec!["rope".into()],
                outputs: vec!["ln".into()],
            },
            DagNode {
                id: "sconv".into(),
                op: DagOp::ShortConv {
                    kernel_size: 2,
                    channels: 4,
                    causal: true,
                    weight_tensor: None,
                    bias_tensor: None,
                },
                inputs: vec!["rope".into()],
                outputs: vec!["sconv".into()],
            },
            DagNode {
                id: "rope".into(),
                op: DagOp::RoPE {
                    head_dim: 4,
                    rope_theta: 10_000.0,
                    interleaved: false,
                    position_offset: 0,
                    cos_sin_tensor: None,
                },
                inputs: vec!["npu_out".into()],
                outputs: vec!["rope".into()],
            },
            DagNode {
                id: "npu".into(),
                op: DagOp::NpuGraph { graph_name: "npu_0".into() },
                inputs: vec!["x_rms".into()],
                outputs: vec!["npu_out".into()],
            },
            DagNode {
                id: "rms".into(),
                op: DagOp::RmsNorm { eps: 1e-5, weight_tensor: Some("rms_w".into()) },
                inputs: vec!["x".into()],
                outputs: vec!["x_rms".into()],
            },
        ],
    };

    let exec = HybridGraphExecutor::new(dag).unwrap().with_host_tensor("rms_w", vec![1.0, 1.0, 1.0, 1.0]);
    let mut mock = MockGraphBackend::new(false);
    mock.register("npu_0", |ins| {
        let x = ins[0];
        let scaled: Vec<f32> = x.data.iter().map(|&v| v * 2.0 + 0.5).collect();
        Ok(vec![TensorValue::new(x.shape.clone(), scaled)?])
    });

    let mut inputs = BTreeMap::new();
    inputs.insert("x".into(), TensorValue::new(vec![2, 4], vec![1.0, -2.0, 3.0, 0.5, -1.0, 2.0, -0.5, 4.0]).unwrap());
    let outputs = exec.run(&mut mock, inputs).unwrap();
    assert_eq!(mock.call_count("npu_0"), 1);

    let probs = &outputs["probs"];
    assert_eq!(probs.shape, vec![2, 4]);
    let sum_row0: f32 = probs.data[0..4].iter().sum();
    let sum_row1: f32 = probs.data[4..8].iter().sum();
    assert!((sum_row0 - 1.0).abs() < 1e-5);
    assert!((sum_row1 - 1.0).abs() < 1e-5);

    let top_vals = &outputs["top_vals"];
    assert_eq!(top_vals.data.len(), 2);
    assert!(top_vals.data[0] >= top_vals.data[1]);
}

#[test]
fn declarative_model_config_covers_all_fifteen_families() {
    let families = [
        (ArchFamily::Llama, WorkloadClass::AutoregressiveLlm),
        (ArchFamily::Qwen2, WorkloadClass::AutoregressiveLlm),
        (ArchFamily::Qwen3, WorkloadClass::AutoregressiveLlm),
        (ArchFamily::Qwen3_5, WorkloadClass::AutoregressiveLlm),
        (ArchFamily::Qwen4, WorkloadClass::AutoregressiveLlm),
        (ArchFamily::Lfm2_5, WorkloadClass::AutoregressiveLlm),
        (ArchFamily::Lfm3, WorkloadClass::AutoregressiveLlm),
        (ArchFamily::Gemma4, WorkloadClass::AutoregressiveLlm),
        (ArchFamily::MiniCpm5, WorkloadClass::AutoregressiveLlm),
        (ArchFamily::Mistral, WorkloadClass::AutoregressiveLlm),
        (ArchFamily::Whisper, WorkloadClass::SpeechRecognition),
        (ArchFamily::SenseVoice, WorkloadClass::SpeechRecognition),
        (ArchFamily::Vlm, WorkloadClass::MultimodalVlm),
        (ArchFamily::OpenPilot, WorkloadClass::DrivingPolicy),
        (ArchFamily::Vision, WorkloadClass::Vision),
    ];

    for (fam, expected_workload) in families {
        let cfg = DeclarativeModelConfig::from_arch(&sample_arch(fam));
        assert_eq!(cfg.family, fam);
        assert_eq!(cfg.workload, expected_workload);
        assert_eq!(cfg.gqa_group_size, 4);
    }

    // LFM3 hybrid: 6 attention layers out of 24 -> KV cache uses only 6 attention layers.
    let lfm3 = DeclarativeModelConfig::from_arch(&sample_arch(ArchFamily::Lfm3));
    assert!(lfm3.is_hybrid_mixer);
    assert_eq!(lfm3.attention_layers, 6);
    assert_eq!(lfm3.short_conv_layers, 18);
    assert_eq!(lfm3.kv_cache_bytes_per_token_fp32, 2 * 6 * 4 * 128 * 4);
    assert_eq!(lfm3.kv_cache_bytes(1024), 2 * 6 * 4 * 128 * 4 * 1024);
}

#[test]
fn prepost_rejects_overflow_zero_stride_zero_std_and_zero_sample_rate() {
    // Letterbox source and target overflow / size limit.
    let small_lb = LetterboxHint { target_width: 4, target_height: 4, pad_value: 0, stride_align: 1 };
    assert!(PrePostProcessor::letterbox_rgb(&[], u32::MAX, u32::MAX, &small_lb).is_err());
    let huge_lb = LetterboxHint { target_width: 50_000, target_height: 50_000, pad_value: 0, stride_align: 1 };
    assert!(PrePostProcessor::letterbox_rgb(&[0, 0, 0], 1, 1, &huge_lb).is_err());

    // RGB normalize overflow, zero/NaN std, and huge NHWC stride.
    let mut norm = RgbNormalizeHint {
        mean: [0.0, 0.0, 0.0],
        std: [1.0, 1.0, 1.0],
        scale: 1.0 / 255.0,
        bgr: false,
        output_layout: TensorLayout::Nchw,
        nhwc_stride_bytes: None,
        letterbox: None,
    };
    assert!(PrePostProcessor::rgb_normalize(&[], u32::MAX, u32::MAX, &norm).is_err());
    norm.std = [0.0, 1.0, 1.0];
    assert!(PrePostProcessor::rgb_normalize(&[0, 0, 0], 1, 1, &norm).is_err());
    norm.std = [f32::NAN, 1.0, 1.0];
    assert!(PrePostProcessor::rgb_normalize(&[0, 0, 0], 1, 1, &norm).is_err());
    norm.std = [1.0, 1.0, 1.0];
    norm.output_layout = TensorLayout::Nhwc;
    norm.nhwc_stride_bytes = Some(u32::MAX - 3);
    assert!(PrePostProcessor::rgb_normalize(&[0u8; 3 * 1000], 1, 1000, &norm).is_err());

    // YOLO zero stride (div-by-zero) and box-count overflow.
    let bad_yolo = YoloHint {
        anchor_free: true,
        num_classes: 2,
        reg_max: 4,
        strides: vec![0],
        conf_threshold: 0.25,
        iou_threshold: 0.45,
        max_detections: 10,
        input_width: 64,
        input_height: 64,
        class_agnostic: false,
    };
    assert!(PrePostProcessor::yolo_decode_and_nms(&[0.0; 18], 1, &bad_yolo, None).is_err());
    assert!(PrePostProcessor::yolo_decode_and_nms(&[], usize::MAX, &bad_yolo, None).is_err());

    // Audio Mel zero sample_rate, invalid log_floor / frequency bounds, and oversized FFT.
    let base_mel = AudioMelHint {
        sample_rate: 16_000,
        n_fft: 256,
        hop_length: 128,
        win_length: 256,
        n_mels: 32,
        f_min: 0.0,
        f_max: 8_000.0,
        log_floor: 1e-10,
        center: true,
    };
    let pcm = [0.0f32; 512];
    assert!(
        PrePostProcessor::audio_mel_spectrogram(&pcm, &AudioMelHint { sample_rate: 0, ..base_mel.clone() }).is_err()
    );
    assert!(
        PrePostProcessor::audio_mel_spectrogram(&pcm, &AudioMelHint { log_floor: 0.0, ..base_mel.clone() }).is_err()
    );
    assert!(
        PrePostProcessor::audio_mel_spectrogram(&pcm, &AudioMelHint { log_floor: -1.0, ..base_mel.clone() }).is_err()
    );
    assert!(
        PrePostProcessor::audio_mel_spectrogram(&pcm, &AudioMelHint { f_min: 500.0, f_max: 500.0, ..base_mel.clone() })
            .is_err()
    );
    assert!(
        PrePostProcessor::audio_mel_spectrogram(&pcm, &AudioMelHint { n_fft: u32::MAX, win_length: 256, ..base_mel })
            .is_err()
    );
}

#[test]
fn decompression_stops_at_the_declared_size() {
    let payload: &[u8] = b"dxpack-test-payload";
    let zstd_stored = ruzstd::encoding::compress_to_vec(payload, ruzstd::encoding::CompressionLevel::Fastest);
    let lz4_stored = lz4_flex::block::compress(payload);

    let err = dx_pack::format::decompress_bytes(&zstd_stored, Compression::Zstd, usize::MAX)
        .expect_err("Zstd decompress with usize::MAX uncompressed_size must return Err");
    assert!(!err.message.is_empty());

    let err = dx_pack::format::decompress_bytes(&lz4_stored, Compression::Lz4, usize::MAX)
        .expect_err("LZ4 decompress with usize::MAX uncompressed_size must return Err");
    assert!(!err.message.is_empty());

    let zeros = vec![0u8; 64 * 1024];
    let expanding_zstd =
        ruzstd::encoding::compress_to_vec(zeros.as_slice(), ruzstd::encoding::CompressionLevel::Fastest);
    let err = dx_pack::format::decompress_bytes(&expanding_zstd, Compression::Zstd, 16)
        .expect_err("expanding Zstd stream must return Err when exceeding uncompressed_size");
    assert!(!err.message.is_empty());

    let manifest = DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "sizes".into(),
        created_by: "test".into(),
        arch: sample_arch(ArchFamily::Qwen3),
        weight_pools: vec![],
        graphs: vec![],
        host_tensors: vec![],
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: BTreeMap::new(),
    };
    let mut raw = encode_dxpk(&manifest, &[(SectionKind::Custom, Compression::Zstd, payload.to_vec())]);
    // Patch TOC entry 0's uncompressed_size (bytes 24..32) to u64::MAX and update header toc_crc32 (bytes 60..64).
    raw[HEADER_SIZE + 24..HEADER_SIZE + 32].copy_from_slice(&u64::MAX.to_le_bytes());
    let toc_crc = crc32fast::hash(&raw[HEADER_SIZE..HEADER_SIZE + TOC_ENTRY_SIZE]);
    raw[60..64].copy_from_slice(&toc_crc.to_le_bytes());

    let res: dx_pack::Result<()> = match DxPackArchive::from_bytes(raw) {
        Ok(arch) => arch.section_bytes(0).map(|_| ()),
        Err(e) => Err(e),
    };
    let err = res.expect_err("archive section with u64::MAX uncompressed_size must return Err");
    assert!(!err.message.is_empty());
}

#[test]
fn huge_pools_do_not_fit() {
    let make_pool = |pool_id: u32, total_bytes: u64| WeightPoolDesc {
        pool_id,
        name: format!("pool_{pool_id}"),
        section_id: pool_id,
        total_bytes,
        logical_bytes: total_bytes,
        dedup_saved_bytes: 0,
        direct_alias_saved_bytes: 0,
        unique_chunks: 1,
        reused_chunks: 0,
        bitwidths: vec![8],
    };
    let make_manifest = |weight_pools: Vec<WeightPoolDesc>| DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "sharing".into(),
        created_by: "test".into(),
        arch: sample_arch(ArchFamily::Qwen3),
        weight_pools,
        graphs: vec![],
        host_tensors: vec![],
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: BTreeMap::new(),
    };

    let planner = SharedWeightPlanner::default();
    for pools in [
        vec![make_pool(0, u64::MAX)],
        vec![make_pool(0, u64::MAX - (PAGE_ALIGN - 1))],
        vec![make_pool(0, 1u64 << 63), make_pool(1, 1u64 << 63)],
    ] {
        let plan = planner.plan(&make_manifest(pools));
        assert!(!plan.fits_device, "overflowing weight pool sizes must not fit device");
    }
}

#[test]
fn out_of_pool_slices_are_not_aliased() {
    let pool_bytes = PAGE_ALIGN;
    let planner = SharedWeightPlanner::default();
    for pool_off in [2048u64, 8192, u64::MAX] {
        let manifest = DxPackManifest {
            format_version: DXPACK_MANIFEST_VERSION,
            bundle_name: "shapes".into(),
            created_by: "test".into(),
            arch: sample_arch(ArchFamily::Qwen3),
            weight_pools: vec![WeightPoolDesc {
                pool_id: 0,
                name: "main".into(),
                section_id: 0,
                total_bytes: pool_bytes,
                logical_bytes: pool_bytes,
                dedup_saved_bytes: 0,
                direct_alias_saved_bytes: 0,
                unique_chunks: 1,
                reused_chunks: 0,
                bitwidths: vec![8],
            }],
            graphs: vec![make_graph("oob_graph", GraphRole::Decode, 1, pool_bytes as u32, pool_off, true)],
            host_tensors: vec![],
            tokenizer_section_id: None,
            chat_template_section_id: None,
            hybrid_dag: None,
            exec_chain: None,
            metadata: BTreeMap::new(),
        };
        let plan = planner.plan(&manifest);
        let g = plan.graph("oob_graph").expect("graph binding present");
        assert!(
            !g.shared_pool_alias,
            "out-of-bounds pool_offset {pool_off} on {pool_bytes}-byte pool must not bind as shared_pool_alias"
        );
        if plan.fits_device {
            assert!(
                g.weight_offset
                    .checked_add(u64::from(g.weight_bytes))
                    .is_some_and(|end| end <= plan.device_capacity_bytes),
                "dedicated fallback weight range must stay within device capacity"
            );
        }
    }
}

#[test]
fn letterbox_takes_a_very_tall_image() {
    let h: u32 = (1 << 24) + 4; // 16_777_220: (h - 1) rounds up to h in f32 (round-to-nearest-even)
    let mut rgb = vec![0u8; (h as usize) * 3];
    rgb[(h as usize - 1) * 3..].copy_from_slice(&[10, 20, 30]);
    let hint = LetterboxHint { target_width: 1, target_height: h, pad_value: 0, stride_align: 1 };

    let (out, tf) = PrePostProcessor::letterbox_rgb(&rgb, 1, h, &hint)
        .expect("1x(2^24+4) RGB image within MAX_IMAGE_BYTES must letterbox without panicking");
    assert_eq!(out.len(), rgb.len());
    assert_eq!(&out[(h as usize - 1) * 3..], &[10, 20, 30]);
    assert_eq!((tf.src_width, tf.src_height, tf.dst_width, tf.dst_height), (1, h, 1, h));
}

#[test]
fn tensor_value_and_concat_reject_shape_overflow() {
    let half_plus_one = (usize::MAX / 2) + 1;
    assert!(TensorValue::new(vec![half_plus_one, 2], vec![]).is_err());

    let dag = HybridDag {
        inputs: vec![
            DagTensorSpec { name: "a".into(), dtype: HostDType::F32, shape: vec![0, usize::MAX] },
            DagTensorSpec { name: "b".into(), dtype: HostDType::F32, shape: vec![0, 1] },
        ],
        outputs: vec![DagTensorSpec { name: "c".into(), dtype: HostDType::F32, shape: vec![0, 0] }],
        nodes: vec![DagNode {
            id: "cat".into(),
            op: DagOp::Concat { axis: 1 },
            inputs: vec!["a".into(), "b".into()],
            outputs: vec!["c".into()],
        }],
    };
    let exec = HybridGraphExecutor::new(dag).unwrap();
    let mut mock = MockGraphBackend::default();
    let mut inputs = BTreeMap::new();
    inputs.insert("a".into(), TensorValue::new(vec![0, usize::MAX], vec![]).unwrap());
    inputs.insert("b".into(), TensorValue::new(vec![0, 1], vec![]).unwrap());
    assert!(exec.run(&mut mock, inputs).is_err());
}

#[test]
fn hybrid_dag_rgb_normalize_nhwc_padded_stride() {
    let hint = RgbNormalizeHint {
        mean: [0.0, 0.0, 0.0],
        std: [1.0, 1.0, 1.0],
        scale: 1.0 / 255.0,
        bgr: false,
        output_layout: TensorLayout::Nhwc,
        nhwc_stride_bytes: Some(64),
        letterbox: None,
    };
    let dag = HybridDag {
        inputs: vec![DagTensorSpec { name: "img".into(), dtype: HostDType::F32, shape: vec![1, 3, 3] }],
        outputs: vec![DagTensorSpec { name: "out".into(), dtype: HostDType::F32, shape: vec![1, 1, 16] }],
        nodes: vec![DagNode {
            id: "norm".into(),
            op: DagOp::RgbNormalize { hint },
            inputs: vec!["img".into()],
            outputs: vec!["out".into()],
        }],
    };
    let exec = HybridGraphExecutor::new(dag).unwrap();
    let mut mock = MockGraphBackend::default();
    let mut inputs = BTreeMap::new();
    inputs.insert("img".into(), TensorValue::new(vec![1, 3, 3], vec![255.0; 9]).unwrap());
    let outputs = exec.run(&mut mock, inputs).unwrap();
    let out = &outputs["out"];
    assert_eq!(out.shape, vec![1, 1, 16]);
    assert_eq!(out.data.len(), 16);
    assert!((out.data[0] - 1.0).abs() < 1e-5);
    assert_eq!(out.data[15], 0.0);
}

#[test]
fn rope_handles_large_position_offset_without_overflow() {
    let dag_overflow = HybridDag {
        inputs: vec![DagTensorSpec { name: "x".into(), dtype: HostDType::F32, shape: vec![2, 4] }],
        outputs: vec![DagTensorSpec { name: "y".into(), dtype: HostDType::F32, shape: vec![2, 4] }],
        nodes: vec![DagNode {
            id: "rope".into(),
            op: DagOp::RoPE {
                head_dim: 4,
                rope_theta: 10_000.0,
                interleaved: false,
                position_offset: usize::MAX,
                cos_sin_tensor: None,
            },
            inputs: vec!["x".into()],
            outputs: vec!["y".into()],
        }],
    };
    let exec = HybridGraphExecutor::new(dag_overflow).unwrap();
    let mut mock = MockGraphBackend::default();
    let mut inputs = BTreeMap::new();
    inputs.insert("x".into(), TensorValue::new(vec![2, 4], vec![1.0; 8]).unwrap());
    assert!(exec.run(&mut mock, inputs).is_err());

    let wrap_offset = 1usize << (usize::BITS - 2);
    let dag_tbl = HybridDag {
        inputs: vec![DagTensorSpec { name: "x".into(), dtype: HostDType::F32, shape: vec![1, 4] }],
        outputs: vec![DagTensorSpec { name: "y".into(), dtype: HostDType::F32, shape: vec![1, 4] }],
        nodes: vec![DagNode {
            id: "rope".into(),
            op: DagOp::RoPE {
                head_dim: 4,
                rope_theta: 10_000.0,
                interleaved: false,
                position_offset: wrap_offset,
                cos_sin_tensor: Some("cs".into()),
            },
            inputs: vec!["x".into()],
            outputs: vec!["y".into()],
        }],
    };
    let exec_tbl = HybridGraphExecutor::new(dag_tbl).unwrap().with_host_tensor("cs", vec![99.0; 4]);
    let mut inputs = BTreeMap::new();
    inputs.insert("x".into(), TensorValue::new(vec![1, 4], vec![1.0, 0.0, 0.0, 0.0]).unwrap());
    let out = exec_tbl.run(&mut mock, inputs).unwrap();
    assert!(out["y"].data.iter().all(|v| v.abs() <= 1.001), "must not wrap into cs[0..2]");
}

#[test]
fn short_conv_rejects_oversized_kernel_without_panic() {
    let dag = HybridDag {
        inputs: vec![DagTensorSpec { name: "x".into(), dtype: HostDType::F32, shape: vec![1, 1] }],
        outputs: vec![DagTensorSpec { name: "y".into(), dtype: HostDType::F32, shape: vec![1, 1] }],
        nodes: vec![DagNode {
            id: "sc".into(),
            op: DagOp::ShortConv {
                kernel_size: (isize::MAX as usize) + 2,
                channels: 1,
                causal: true,
                weight_tensor: None,
                bias_tensor: None,
            },
            inputs: vec!["x".into()],
            outputs: vec!["y".into()],
        }],
    };
    let exec = HybridGraphExecutor::new(dag).unwrap();
    let mut mock = MockGraphBackend::default();
    let mut inputs = BTreeMap::new();
    inputs.insert("x".into(), TensorValue::new(vec![1, 1], vec![1.0]).unwrap());
    assert!(exec.run(&mut mock, inputs).is_err());
}

#[test]
fn scheduler_rejects_out_of_bounds_buffer_alias() {
    let manifest = DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "alias-oob".into(),
        created_by: "test".into(),
        arch: sample_arch(ArchFamily::Qwen3),
        weight_pools: vec![],
        graphs: vec![
            make_graph("g0", GraphRole::Decode, 1, 4096, 0, false),
            make_graph("g1", GraphRole::Decode, 2, 4096, 0, false),
        ],
        host_tensors: vec![],
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: BTreeMap::new(),
    };
    let plan = SharedWeightPlanner::default().plan(&manifest);
    let steps = vec![
        ChainStep {
            step_id: 0,
            graph_name: "g0".into(),
            schedule: CoreSchedule::SingleCore,
            skip_in: false,
            skip_out: false,
            spin_us: None,
        },
        ChainStep {
            step_id: 1,
            graph_name: "g1".into(),
            schedule: CoreSchedule::SingleCore,
            skip_in: false,
            skip_out: false,
            spin_us: None,
        },
    ];
    for alias in [
        BufferAlias {
            src_step: 0,
            src_output_offset: 1_000_000,
            dst_step: 1,
            dst_input_offset: 0,
            byte_len: 1_000_000_000,
            zero_copy: true,
        },
        BufferAlias {
            src_step: 0,
            src_output_offset: 0,
            dst_step: 1,
            dst_input_offset: 4096,
            byte_len: 4096,
            zero_copy: true,
        },
    ] {
        let spec = ExecChainSpec {
            abi_version: 4,
            max_chain: 8,
            steps: steps.clone(),
            aliases: vec![alias],
            async_pipeline: None,
        };
        assert!(ExecChainScheduler::default().schedule(&spec, &plan).is_err());
    }
}

#[test]
fn scheduler_sets_skip_out_from_lowered_aliases() {
    let manifest = DxPackManifest {
        format_version: DXPACK_MANIFEST_VERSION,
        bundle_name: "skip-out".into(),
        created_by: "test".into(),
        arch: sample_arch(ArchFamily::Qwen3),
        weight_pools: vec![],
        graphs: vec![
            make_graph("g0", GraphRole::Decode, 1, 4096, 0, false),
            make_graph("g1", GraphRole::Decode, 2, 4096, 0, false),
            make_graph("g2", GraphRole::Decode, 3, 4096, 0, false),
        ],
        host_tensors: vec![],
        tokenizer_section_id: None,
        chat_template_section_id: None,
        hybrid_dag: None,
        exec_chain: None,
        metadata: BTreeMap::new(),
    };
    let plan = SharedWeightPlanner::default().plan(&manifest);

    // 1. ThreeCoreBatch [step 0, step 1] aliased from step 0 by step 2.
    let spec_batch = ExecChainSpec {
        abi_version: 4,
        max_chain: 8,
        steps: vec![
            ChainStep {
                step_id: 0,
                graph_name: "g0".into(),
                schedule: CoreSchedule::ThreeCoreBatch { batch_group: "b".into() },
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
            ChainStep {
                step_id: 1,
                graph_name: "g1".into(),
                schedule: CoreSchedule::ThreeCoreBatch { batch_group: "b".into() },
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
            ChainStep {
                step_id: 2,
                graph_name: "g2".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
        ],
        aliases: vec![BufferAlias {
            src_step: 0,
            src_output_offset: 0,
            dst_step: 2,
            dst_input_offset: 0,
            byte_len: 4096,
            zero_copy: true,
        }],
        async_pipeline: None,
    };
    let sched_batch = ExecChainScheduler::default().schedule(&spec_batch, &plan).unwrap();
    assert_eq!(sched_batch.slots[0].flags & PLAN_FLAG_SKIP_OUT, PLAN_FLAG_SKIP_OUT);

    // 2. Fan-out with one zero_copy: true and one zero_copy: false alias.
    let spec_fanout = ExecChainSpec {
        abi_version: 4,
        max_chain: 8,
        steps: vec![
            ChainStep {
                step_id: 0,
                graph_name: "g0".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
            ChainStep {
                step_id: 1,
                graph_name: "g1".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
            ChainStep {
                step_id: 2,
                graph_name: "g2".into(),
                schedule: CoreSchedule::SingleCore,
                skip_in: false,
                skip_out: false,
                spin_us: None,
            },
        ],
        aliases: vec![
            BufferAlias {
                src_step: 0,
                src_output_offset: 0,
                dst_step: 1,
                dst_input_offset: 0,
                byte_len: 4096,
                zero_copy: true,
            },
            BufferAlias {
                src_step: 0,
                src_output_offset: 0,
                dst_step: 2,
                dst_input_offset: 0,
                byte_len: 4096,
                zero_copy: false,
            },
        ],
        async_pipeline: None,
    };
    let sched_fanout = ExecChainScheduler::default().schedule(&spec_fanout, &plan).unwrap();
    assert_eq!(sched_fanout.slots[0].flags & PLAN_FLAG_SKIP_OUT, PLAN_FLAG_SKIP_OUT);

    // 3. Dangling alias to nonexistent step 999 does not set PLAN_FLAG_SKIP_OUT.
    let spec_dangling = ExecChainSpec {
        abi_version: 4,
        max_chain: 8,
        steps: vec![ChainStep {
            step_id: 0,
            graph_name: "g0".into(),
            schedule: CoreSchedule::SingleCore,
            skip_in: false,
            skip_out: false,
            spin_us: None,
        }],
        aliases: vec![BufferAlias {
            src_step: 0,
            src_output_offset: 0,
            dst_step: 999,
            dst_input_offset: 0,
            byte_len: 4096,
            zero_copy: true,
        }],
        async_pipeline: None,
    };
    let sched_dangling = ExecChainScheduler::default().schedule(&spec_dangling, &plan).unwrap();
    assert_eq!(sched_dangling.slots[0].flags & PLAN_FLAG_SKIP_OUT, 0);
}

#[test]
fn declarative_model_config_saturates_kv_cache_overflow() {
    let mut arch = sample_arch(ArchFamily::Llama);
    arch.layer_kinds.clear();
    arch.num_layers = 2_000_000;
    arch.num_kv_heads = 2_000_000;
    arch.head_dim = 2_000_000;
    let cfg = DeclarativeModelConfig::from_arch(&arch);
    assert_eq!(cfg.kv_cache_bytes_per_token_fp32, u64::MAX);
    assert_eq!(cfg.kv_cache_bytes(usize::MAX), u64::MAX);
}
