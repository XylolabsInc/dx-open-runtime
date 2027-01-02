// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Mutex;

use super::*;
use crate::archive::{FEATURE_BATCHED_GEMM_V1, FEATURE_VARIANT_IO_V1, FLAG_HAS_BATCHED_PREFILL};
use crate::moe_dispatch::{SlotAudit, computing_experts, decode_residents, with_program_limit};
use crate::pack_llm::{
    PackLlmRunner, TEST_MOCK_DEVICE, TEST_MOCK_OPEN_COUNT, mock_prefill, validate_proj_entry,
};
use crate::pack_qwen::tests::{
    SynthEntry, TempPack, build_synthetic_i8_n40, write_synthetic_pack, write_synthetic_pack_full,
};
use npu40_n40::{BlobKind, CoreMode, N40_SENTINEL, N40Archive, n40_byte_sum};
use serde_json::json;

/// Keep the original v7 fixture's tensors, weights and quantization. The expert templates
/// need real relocation records to pass the v0.2.0 checks.
fn relocatable_template(
    k: usize,
    n: usize,
    weights: &[u8],
    params: &[u8],
    omit_parameter_patch: bool,
) -> Vec<u8> {
    let mut raw = build_synthetic_i8_n40(k, n, weights, params, &[1.0 / 127.0]);
    let archive = N40Archive::parse(&raw).unwrap();
    let bundle = &archive.bundles[0];
    let blob = |kind| bundle.static_blobs.iter().find(|b| b.kind == kind).unwrap();
    let boot = blob(BlobKind::ImemBootstrap);
    let boot_addr = boot.addr_for_mode(CoreMode::Single).unwrap();
    let boot_offset = boot.data_offset;
    let boot_len = boot.data_len;
    let input = bundle.inputs[0].addr_for_mode(CoreMode::Single).unwrap();
    let output = bundle.outputs[0].addr_for_mode(CoreMode::Single).unwrap();
    let weight = blob(BlobKind::Weights)
        .addr_for_mode(CoreMode::Single)
        .unwrap();
    let param = blob(BlobKind::Descriptor)
        .addr_for_mode(CoreMode::Single)
        .unwrap();

    // Both entries reach the same address loads. These streams exercise relocation on Mock.
    let mut words = vec![(0, 0); 8];
    words[0] = (0x6800_0000, 0x40);
    words.extend([(0x2000_0004, 64), (0x2000_0005, 1)]);
    let mut patches = Vec::new();
    for (base, is_dst) in [
        (input, false),
        (output, true),
        (weight, false),
        (param, false),
    ] {
        if omit_parameter_patch && base == param {
            continue;
        }
        let addr_word = words.len() as u32;
        let addr_reg = if is_dst { 3 } else { 2 };
        words.push((0x2000_0000 | addr_reg, base as u32));
        let bank = (base >> 32) as u32;
        let (src_reg, dst_reg, banks) = if is_dst {
            (0, 3, bank)
        } else {
            (2, 0, bank << 8)
        };
        let dma = (0x0c << 24) | (src_reg << 15) | (4 << 3);
        words.push((dma, (5 << 29) | (dst_reg << 23) | banks));
        patches.push((base, addr_word, is_dst));
    }
    words.push((0x7c00_0000, 0));
    let boot: Vec<u8> = words
        .into_iter()
        .flat_map(|(hi, lo): (u32, u32)| npu40_n40::encode_wire_word(hi, lo))
        .collect();

    let mut replacement = (boot.len() as u64).to_le_bytes().to_vec();
    replacement.extend_from_slice(&boot);
    replacement.extend_from_slice(&n40_byte_sum(&boot).to_le_bytes());
    raw.splice(boot_offset - 8..boot_offset + boot_len + 4, replacement);

    // Replace the patch table of the existing single-region group.
    let group = raw.windows(4).rposition(|tag| tag == b"@RLC").unwrap();
    let patch_table = group + 4 + 4 + 4 + 8 + 8 + 4 + N40_SENTINEL.len();
    raw.truncate(patch_table);
    raw.extend_from_slice(&(patches.len() as u32).to_le_bytes());
    for (base, addr_word, is_dst) in patches {
        raw.extend_from_slice(&base.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&addr_word.to_le_bytes());
        for uses_bank in [!is_dst, is_dst] {
            raw.extend_from_slice(&u32::from(uses_bank).to_le_bytes());
            if uses_bank {
                raw.extend_from_slice(&(addr_word + 1).to_le_bytes());
            }
        }
        raw.extend_from_slice(&N40_SENTINEL);
    }
    raw.extend_from_slice(&1u32.to_le_bytes());
    raw.extend_from_slice(&boot_addr.to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());
    raw.extend_from_slice(&N40_SENTINEL);
    raw.extend_from_slice(&N40_SENTINEL);
    raw
}

fn make_weg_prm(ic: usize, oc: usize, seed: u8) -> (Vec<u8>, Vec<u8>) {
    let ic_blk = ic.div_ceil(64);
    let oc_blk = oc.div_ceil(64);
    let mut weg = vec![0u8; ic_blk * oc_blk * 64 * 64];
    for (idx, b) in weg.iter_mut().enumerate() {
        let v = (((idx as u32)
            .wrapping_mul(37)
            .wrapping_add(u32::from(seed) * 13)
            % 7) as i8)
            - 3;
        *b = (v as u8).reverse_bits();
    }
    let mut prm = vec![0u8; oc_blk * 512];
    for blk in 0..oc_blk {
        let base = blk * 512;
        prm[base + 192..base + 256].fill(1);
        prm[base + 320..base + 384].fill(1);
        // Right-shift by 7 bits (14 - 7) so ic=64 dot products in [-3..3]*127 produce
        // non-zero i8 outputs instead of underflowing to 0.
        prm[base + npu40_n40::NPU40_POST_MAC_BASE_SHIFT_OFF] = 14;
    }
    (weg, prm)
}

const TEST_VOCAB: usize = 64;
const PREFILL_LENGTHS: [usize; 6] = [1, 63, 64, 65, 130, 200];

fn assert_bits_eq(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "element {i}");
    }
}

fn assert_prompt_state(a: &NemotronHPackRunner, b: &NemotronHPackRunner) {
    assert_eq!(a.mamba_states.len(), b.mamba_states.len());
    for (a, b) in a.mamba_states.iter().zip(&b.mamba_states) {
        assert_bits_eq(&a.conv_state, &b.conv_state);
        assert_bits_eq(&a.ssm_state, &b.ssm_state);
    }
    assert_eq!(a.kv_caches.len(), b.kv_caches.len());
    for (a, b) in a.kv_caches.iter().zip(&b.kv_caches) {
        a.assert_same_contents(b);
    }
}

fn test_prompt(len: usize, vocab: usize) -> Vec<u32> {
    (0..len)
        .map(|i| ((i * 29 + i / 7 + 3) % vocab) as u32)
        .collect()
}

fn compare_prefill_and_decode(a: &mut NemotronHPackRunner, b: &mut NemotronHPackRunner) {
    let mut npu_ns = 0;
    let vocab = a.cfg.vocab_size;
    for len in PREFILL_LENGTHS {
        let prompt = test_prompt(len, vocab);
        let expected = a.eval_prompt_logits(&prompt).unwrap();
        let actual = b.eval_prompt_logits(&prompt).unwrap();
        assert_bits_eq(&expected, &actual);
        assert_prompt_state(a, b);
        if matches!(a.opts.backend, PackBackend::CpuSim) {
            assert!(expected.iter().any(|&x| x != 0.0));
        }
        let last = b
            .prefill_tokens(&prompt, true, &mut npu_ns)
            .unwrap()
            .unwrap();
        assert_bits_eq(&expected[(len - 1) * vocab..], &last);
        assert_prompt_state(a, b);
        let next = |runner: &mut NemotronHPackRunner, npu_ns: &mut u64| {
            runner.step_token(17, len, true, npu_ns).unwrap().unwrap()
        };
        assert_bits_eq(&next(a, &mut npu_ns), &next(b, &mut npu_ns));
        assert_prompt_state(a, b);
    }
    let prompt = test_prompt(130, vocab);
    assert!(
        a.prefill_tokens(&prompt, false, &mut npu_ns)
            .unwrap()
            .is_none()
    );
    assert!(
        b.prefill_tokens(&prompt, false, &mut npu_ns)
            .unwrap()
            .is_none()
    );
    assert_prompt_state(a, b);
}

#[test]
fn nemotron_h_chunked_host_steps_match_sequential_prefill() {
    let pack = synthetic_pack(4, 8, false);
    let opts = PackLlmOptions {
        backend: PackBackend::CpuSim,
        max_seq_len: 201,
        kv_compact: true,
        ..Default::default()
    };
    let mut plain = NemotronHPackRunner::load(&pack.0, opts.clone()).unwrap();
    let mut chunked = NemotronHPackRunner::load(&pack.0, opts).unwrap();
    assert!(!chunked.prompt_batches);
    chunked.prompt_batches = true;
    compare_prefill_and_decode(&mut plain, &mut chunked);
}

#[test]
fn nemotron_h_reports_moe_prefill_counts_on_cpu_sim_and_mock() {
    let (cfg, mut entries) = synthetic_pack_parts(4, 8, false);
    let weights = entries
        .iter_mut()
        .find(|entry| entry.name == "layer_02_moe_router_w")
        .unwrap();
    *weights = SynthEntry::tensor(&weights.name, vec![4, 64], &[0.0; 4 * 64]);
    let pack = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    for (backend, dispatch_stats) in [(PackBackend::CpuSim, false), (PackBackend::Mock, true)] {
        let mut runner = NemotronHPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend,
                dispatch_stats,
                max_seq_len: 70,
                ..Default::default()
            },
        )
        .unwrap();
        for (batches, len) in [(false, 65), (true, 1), (true, 65)] {
            runner.prompt_batches = batches;
            let prompt = test_prompt(len, runner.cfg.vocab_size);
            let report = runner.generate_ids(&prompt, 3, false).unwrap();
            assert_eq!(report.generated_tokens, 3);
            let json = serde_json::to_value(report).unwrap();
            // Two experts per token, the same two for all tokens. A single token is not read as a
            // block.
            let expected = (batches && len > 1).then(|| {
                json!({
                    "chunks": 2,
                    "routed_rows": 130,
                    "distinct_experts": 4,
                    "batches_m4": 34,
                    "batches_m8": 18,
                    "calls_m1": 130,
                    "rows_m1": 130,
                    "calls_m4": 0,
                    "rows_m4": 0,
                    "calls_m8": 0,
                    "rows_m8": 0,
                })
            });
            assert_eq!(json.get("moe_prefill"), expected.as_ref());
            assert_eq!(json.get("dispatch").is_some(), dispatch_stats);
        }
    }
}

fn install_prefill_compute_hook(
    runner: &NemotronHPackRunner,
    path: &Path,
    mock: &npu40_ioctl::MockDevice,
    pending_rows: Arc<Mutex<VecDeque<usize>>>,
    projections_per_chunk: usize,
) -> Arc<Mutex<Vec<String>>> {
    assert_eq!(runner.hadamard_blk, 256);
    let mut projections = Vec::new();
    let trace = Arc::new(Mutex::new(Vec::new()));
    let io = runner.io.as_ref().unwrap();
    let mut routed = None;
    for layer in &runner.layers {
        match &layer.mixer {
            NemotronHMixer::Mamba {
                in_proj, out_proj, ..
            } => {
                projections.extend([in_proj, out_proj]);
            }
            NemotronHMixer::Attention { qkv, o_proj, .. } => {
                match qkv {
                    QkvProj::Fused(p) => projections.push(p),
                    QkvProj::Separate { q, k, v } => projections.extend([q, k, v]),
                }
                projections.push(o_proj);
            }
            NemotronHMixer::Moe(moe) => {
                projections.extend(moe.relu2_shared_projections());
                assert!(routed.is_none(), "expected one routed MoE layer");
                routed = Some(computing_experts(moe, mock, io.phys(), trace.clone()));
            }
            NemotronHMixer::Mlp { .. } => panic!("expected a MoE layer"),
        }
    }
    assert_eq!(projections.len(), projections_per_chunk);
    projections.push(&runner.lm_head);
    let reader = N40PackArchive::open(path).unwrap();
    mock.set_compute_hook(mock_prefill::hook(
        &reader,
        mock,
        io,
        &projections,
        pending_rows,
        routed.unwrap(),
        trace.clone(),
    ));
    trace
}

fn compare_mock_prefill_and_decode(
    plain_path: &Path,
    batched_path: &Path,
    shared_io: bool,
    projections_per_chunk: usize,
    batch_experts: bool,
    program_limit: Option<u64>,
) {
    let pending_rows = Arc::new(Mutex::new(VecDeque::new()));
    let make = |path: &Path| {
        let mock = Arc::new(npu40_ioctl::MockDevice::with_strict_dma());
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let opts = PackLlmOptions {
            backend: PackBackend::Mock,
            shared_io,
            max_seq_len: 201,
            ..Default::default()
        };
        let loaded = with_program_limit(program_limit, || NemotronHPackRunner::load(path, opts));
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        let runner = loaded.unwrap();
        let trace = install_prefill_compute_hook(
            &runner,
            path,
            &mock,
            pending_rows.clone(),
            projections_per_chunk,
        );
        (runner, mock, trace)
    };
    let (mut plain, plain_mock, plain_trace) = make(plain_path);
    let (mut batched, batched_mock, batched_trace) = make(batched_path);
    let mut cpu = NemotronHPackRunner::load(
        plain_path,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 201,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!plain.prompt_batches && batched.prompt_batches);
    let mut seen_batched = BTreeSet::new();
    let lengths = if batch_experts {
        [63, 1, 64, 65, 130, 200]
    } else {
        PREFILL_LENGTHS
    };
    for len in lengths {
        let prompt = test_prompt(len, plain.cfg.vocab_size);
        let plain_reads = plain_mock.stats().dma_reads;
        let batched_reads = batched_mock.stats().dma_reads;
        plain_trace.lock().unwrap().clear();
        batched_trace.lock().unwrap().clear();
        let expected = plain.eval_prompt_logits(&prompt).unwrap();
        assert!(expected.iter().any(|&x| x != 0.0), "{len} tokens");
        pending_rows.lock().unwrap().extend(
            prompt
                .chunks(64)
                .filter(|chunk| chunk.len() > 1)
                .flat_map(|chunk| std::iter::repeat_n(chunk.len(), projections_per_chunk)),
        );
        batched.scratch.moe.prefill_stats = MoePrefillStats::default();
        let actual = batched.eval_prompt_logits(&prompt).unwrap();
        let mut stats = batched.scratch.moe.prefill_stats;
        if len == 1 {
            // A single token is not read as a block.
            assert_eq!(stats, MoePrefillStats::default());
            stats.record_expert(plain.cfg.num_experts_per_tok);
            stats.calls_m1 = stats.routed_rows;
            stats.rows_m1 = stats.routed_rows;
        }
        assert!(
            pending_rows.lock().unwrap().is_empty(),
            "missed M64 dispatch: {len} tokens"
        );
        assert_bits_eq(&expected, &actual);
        assert_bits_eq(&cpu.eval_prompt_logits(&prompt).unwrap(), &actual);
        assert_prompt_state(&plain, &batched);
        assert_prompt_state(&cpu, &batched);
        let routed_and_head = len * (2 * plain.cfg.num_experts_per_tok + 1);
        let plain_dispatches = len * projections_per_chunk + routed_and_head;
        let batched_dispatches = len.div_ceil(64) * projections_per_chunk
            + len
            + 2 * (stats.calls_m1 + stats.calls_m4 + stats.calls_m8) as usize;
        assert_eq!(
            stats.rows_m1 + stats.rows_m4 + stats.rows_m8,
            stats.routed_rows
        );
        assert_eq!(
            stats.routed_rows as usize,
            len * plain.cfg.num_experts_per_tok
        );
        if !batch_experts || len == 1 {
            assert_eq!(stats.calls_m4 + stats.calls_m8, 0);
        }
        {
            let (mut calls, mut filled) = ([0; 3], [0; 3]);
            for call in batched_trace
                .lock()
                .unwrap()
                .iter()
                .filter(|name| name.contains(" expert "))
            {
                let (name, suffix) = call.rsplit_once(" M").unwrap();
                let (width, valid) = suffix.strip_suffix(')').unwrap().split_once(" (").unwrap();
                let width = width.parse::<usize>().unwrap();
                let valid = valid.parse::<u64>().unwrap();
                let i = [1, 4, 8].iter().position(|&m| m == width).unwrap();
                calls[i] += 1;
                filled[i] += valid;
                if width > 1 {
                    seen_batched.insert((name.ends_with(" W6"), width, valid < width as u64));
                }
            }
            assert_eq!(
                calls,
                [stats.calls_m1, stats.calls_m4, stats.calls_m8].map(|x| 2 * x)
            );
            assert_eq!(
                filled,
                [stats.rows_m1, stats.rows_m4, stats.rows_m8].map(|x| 2 * x)
            );
        }
        assert_eq!(plain_trace.lock().unwrap().len(), plain_dispatches);
        assert_eq!(batched_trace.lock().unwrap().len(), batched_dispatches);
        assert_eq!(
            plain_mock.stats().dma_reads - plain_reads,
            plain_dispatches as u64
        );
        assert_eq!(
            batched_mock.stats().dma_reads - batched_reads,
            batched_dispatches as u64
        );
        if len == 1 {
            assert_eq!(*plain_trace.lock().unwrap(), *batched_trace.lock().unwrap());
        }
        for (a, b) in plain.layers.iter().zip(&batched.layers) {
            if program_limit == Some(0)
                && let (NemotronHMixer::Moe(a), NemotronHMixer::Moe(b)) = (&a.mixer, &b.mixer)
            {
                assert_eq!(
                    decode_residents(a),
                    decode_residents(b),
                    "{len} prompt tokens"
                );
            }
        }

        plain_trace.lock().unwrap().clear();
        batched_trace.lock().unwrap().clear();
        let plain_before = plain.dispatch_totals();
        let batched_before = batched.dispatch_totals();
        let mut npu_ns = 0;
        let mut decode = |runner: &mut NemotronHPackRunner| {
            runner
                .step_token(17, len, true, &mut npu_ns)
                .unwrap()
                .unwrap()
        };
        let next = decode(&mut batched);
        assert_bits_eq(&decode(&mut plain), &next);
        assert_bits_eq(&decode(&mut cpu), &next);
        assert_eq!(*plain_trace.lock().unwrap(), *batched_trace.lock().unwrap());
        let a = plain.dispatch_totals().since(plain_before);
        let b = batched.dispatch_totals().since(batched_before);
        assert_eq!(a.dispatches, b.dispatches);
        if program_limit == Some(0) {
            assert_eq!(a.expert_slot_uploads, b.expert_slot_uploads);
            assert_eq!(a.expert_slot_upload_bytes, b.expert_slot_upload_bytes);
        }
        assert_prompt_state(&plain, &batched);
        assert_prompt_state(&cpu, &batched);
    }
    if batch_experts {
        for w6 in [false, true] {
            for width in [4, 8] {
                assert!(
                    seen_batched.contains(&(w6, width, true)),
                    "missing padded M{width} for W6={w6}: {seen_batched:?}"
                );
            }
        }
    }
    plain.shutdown().unwrap();
    batched.shutdown().unwrap();
}

#[test]
#[ignore = "requires the small packs generated by the compiler's Nemotron-H prefill test"]
fn nemotron_h_compiler_pack_prefill_mock_reads_staged_io() {
    let dir = std::env::var_os("N40C_NEMOTRON_H_TEST_PACKS").unwrap();
    let dir = Path::new(&dir);
    for (layout, projections) in [("fused", 6), ("separate", 8)] {
        let plain = dir.join(format!("{layout}-m1.n40pack"));
        let batched = dir.join(format!("{layout}-m64.n40pack"));
        for shared_io in [false, true] {
            for limit in [Some(0), None] {
                compare_mock_prefill_and_decode(
                    &plain,
                    &batched,
                    shared_io,
                    projections,
                    false,
                    limit,
                );
            }
        }
    }
}

fn expert_fixture_dir() -> PathBuf {
    PathBuf::from(std::env::var_os("N40C_NEMOTRON_H_EXPERT_TEST_PACKS").unwrap())
}

#[test]
#[ignore = "requires synthetic fused/separate M1 and expert-row compiler packs with W4/W6 up and W4 down"]
fn nemotron_h_expert_rows_match_prefill_state_and_decode() {
    let dir = expert_fixture_dir();
    for (layout, projections) in [("fused", 6), ("separate", 8)] {
        let plain = dir.join(format!("{layout}-m1.n40pack"));
        let batched = dir.join(format!("{layout}-expert-rows.n40pack"));
        let opts = PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 201,
            kv_compact: true,
            ..Default::default()
        };
        let mut cpu_m1 = NemotronHPackRunner::load(&plain, opts.clone()).unwrap();
        let mut cpu_batched = NemotronHPackRunner::load(&batched, opts).unwrap();
        compare_prefill_and_decode(&mut cpu_m1, &mut cpu_batched);
        for shared_io in [false, true] {
            for limit in [Some(0), None] {
                compare_mock_prefill_and_decode(
                    &plain,
                    &batched,
                    shared_io,
                    projections,
                    true,
                    limit,
                );
            }
        }
    }
}

#[test]
#[ignore = "requires the synthetic fused M64 compiler packs with and without expert row programs"]
fn nemotron_h_expert_widths_are_included_in_ddr_usage() {
    let dir = expert_fixture_dir();
    let opts = PackLlmOptions {
        backend: PackBackend::Mock,
        max_seq_len: 4096,
        ..Default::default()
    };
    let load =
        |path: &Path| with_program_limit(Some(0), || NemotronHPackRunner::load(path, opts.clone()));
    let plain = load(&dir.join("fused-m64.n40pack")).unwrap();
    let batched_path = dir.join("fused-expert-rows.n40pack");
    let batched = load(&batched_path).unwrap();
    let added = 3 * 2 * 65_536;
    assert_eq!(
        batched.ddr_allocated_bytes() - plain.ddr_allocated_bytes(),
        added
    );
    let memory = batched.mock_ddr_usage().unwrap();
    let used = memory.used_bytes_by_bank.iter().sum::<u64>();
    assert_eq!(used, batched.ddr_allocated_bytes());
    assert!(memory.total_bytes - used >= 128 * 1024 * 1024);

    // Leave one allocation quantum less than the required reserve after adding the slots.
    let limited = Arc::new(npu40_ioctl::MockDevice::with_strict_dma());
    let bank_bytes = memory.total_bytes / memory.used_bytes_by_bank.len() as u64;
    for (bank, used) in plain
        .mock_ddr_usage()
        .unwrap()
        .used_bytes_by_bank
        .into_iter()
        .enumerate()
    {
        let keep_free = used + 32 * 1024 * 1024 + if bank == 0 { added - 65_536 } else { 0 };
        let start = npu40_n40::NPU40_DRAM_BASE + bank as u64 * bank_bytes + keep_free;
        limited
            .alloc_ddr(bank_bytes - keep_free, 16, Some(start))
            .unwrap();
    }
    let legacy = Arc::new(SlotAudit::without_fast_info());
    let failing = Arc::new(SlotAudit::with_failing_fast_info());
    let devices: [(Arc<dyn Npu40Device>, &npu40_ioctl::MockDevice); 3] = [
        (limited.clone(), &limited),
        (legacy.clone(), &legacy.device),
        (failing.clone(), &failing.device),
    ];
    for (dev, mock) in devices {
        let mut cpu = NemotronHPackRunner::load(
            &dir.join("fused-m1.n40pack"),
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                ..opts.clone()
            },
        )
        .unwrap();
        let prompt = test_prompt(9, cpu.cfg.vocab_size);
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(dev));
        let loaded = load(&batched_path);
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        let mut runner = loaded.unwrap();
        assert_eq!(runner.ddr_allocated_bytes(), plain.ddr_allocated_bytes());
        assert_eq!(runner.ddr_allocated_by_bank, plain.ddr_allocated_by_bank);
        let pending_rows = Arc::new(Mutex::new(VecDeque::from([prompt.len(); 6])));
        let trace =
            install_prefill_compute_hook(&runner, &batched_path, mock, pending_rows.clone(), 6);
        let expected = cpu.eval_prompt_logits(&prompt).unwrap();
        assert!(expected.iter().any(|&x| x != 0.0));
        let logits = runner.eval_prompt_logits(&prompt).unwrap();
        let stats = runner.scratch.moe.prefill_stats;
        assert!(pending_rows.lock().unwrap().is_empty());
        assert_eq!(
            stats.calls_m1,
            (prompt.len() * runner.cfg.num_experts_per_tok) as u64
        );
        assert_eq!((stats.calls_m4, stats.calls_m8), (0, 0));
        assert_eq!(
            trace
                .lock()
                .unwrap()
                .iter()
                .filter(|call| call.ends_with(" M1 (1)") && call.contains(" expert "))
                .count(),
            2 * stats.calls_m1 as usize
        );
        assert_bits_eq(&expected, &logits);
        assert_prompt_state(&cpu, &runner);
        let next = |runner: &mut NemotronHPackRunner| {
            runner
                .step_token(17, prompt.len(), true, &mut 0)
                .unwrap()
                .unwrap()
        };
        assert_bits_eq(&next(&mut cpu), &next(&mut runner));
        assert_prompt_state(&cpu, &runner);
        runner.shutdown().unwrap();
    }
}

/// Move the input of the last variant that has the addresses `[input, output]` to an unrelated
/// region. The record stays valid and aligned.
fn with_moved_input(original: &[u8], [input, output]: [u64; 2]) -> Vec<u8> {
    let mut raw = original.to_vec();
    let addrs = [
        vec![0xcf],
        input.to_be_bytes().to_vec(),
        vec![0xcf],
        output.to_be_bytes().to_vec(),
    ]
    .concat();
    let mma = raw.windows(4).position(|tag| tag == b"@MMA").unwrap() + 16;
    let mma_len = u32::from_le_bytes(raw[mma - 4..mma].try_into().unwrap()) as usize;
    let checksum = mma + mma_len;
    let start = mma
        + raw[mma..checksum]
            .windows(addrs.len())
            .rposition(|w| w == addrs)
            .unwrap()
        + 1;
    let moved = input + if input + 4096 == output { 8192 } else { 4096 };
    raw[start..start + 8].copy_from_slice(&moved.to_be_bytes());
    let sum = n40_byte_sum(&raw[mma..checksum]);
    raw[checksum..checksum + 4].copy_from_slice(&sum.to_le_bytes());
    raw
}

#[test]
#[ignore = "requires a synthetic mixed W4/W6 compiler pack with expert row programs"]
fn nemotron_h_rejects_damaged_expert_variant_before_allocation() {
    let reader =
        N40PackArchive::open(expert_fixture_dir().join("fused-expert-rows.n40pack")).unwrap();
    let manifest = reader.manifest();
    let cfg: Value = serde_json::from_slice(&reader.read_entry("config.json").unwrap()).unwrap();
    let mut entries: Vec<_> = manifest
        .entries
        .iter()
        .filter(|e| e.name != "config.json")
        .map(|e| {
            let data = reader.read_entry(&e.name).unwrap();
            match e.kind {
                EntryKind::N40Subgraph => SynthEntry::n40(&e.name, data),
                EntryKind::HostTensor => {
                    SynthEntry::raw_tensor(&e.name, e.dtype.unwrap(), e.shape.clone(), data)
                }
                EntryKind::Config => {
                    SynthEntry::config_json(&e.name, &serde_json::from_slice(&data).unwrap())
                }
                EntryKind::Tokenizer => SynthEntry::tokenizer(data),
                _ => panic!("unexpected fixture entry {}", e.name),
            }
        })
        .collect();
    let target = entries
        .iter()
        .position(|e| e.name.contains("_moe_up_") && e.name.ends_with("_tmpl.n40"))
        .unwrap();
    let features: Vec<_> = manifest
        .required_features
        .iter()
        .map(String::as_str)
        .collect();
    let original = entries[target].data.clone();
    let archive = N40Archive::parse(&original).unwrap();
    let v = archive
        .graph
        .gemm_variants
        .as_ref()
        .unwrap()
        .variants
        .iter()
        .find(|v| v.rows == 8)
        .unwrap();
    let [input, output] = v.io_addrs.unwrap();
    let blob = archive.bundles[0]
        .instruction_blobs
        .iter()
        .find(|b| b.variant_id == Some(v.id) && b.kind == BlobKind::Instruction)
        .unwrap();
    let region = blob
        .inline_reloc
        .as_ref()
        .unwrap()
        .regions
        .iter()
        .position(|r| r.kind == 1 && r.addr == input)
        .unwrap();
    let reloc_offset = blob.data_offset + blob.data_len + 4 + N40_SENTINEL.len();
    let size = reloc_offset + 4 + (20 + N40_SENTINEL.len()) * region + 8;
    assert_eq!(&original[size - 8..size], &input.to_le_bytes());
    let plain = N40PackArchive::open(expert_fixture_dir().join("fused-m1.n40pack")).unwrap();

    for fault in ["relocation", "io_addrs", "feature"] {
        let mut raw = original.clone();
        if fault == "relocation" {
            raw[size..size + 8].copy_from_slice(&64u64.to_le_bytes());
        } else if fault == "io_addrs" {
            raw = with_moved_input(&original, [input, output]);
        } else {
            for entry in &mut entries {
                if entry.name.ends_with(".n40") && !entry.name.ends_with("_tmpl.n40") {
                    entry.data = plain.read_entry(&entry.name).unwrap();
                }
            }
        }
        entries[target].data = raw;
        let features: Vec<_> = features
            .iter()
            .copied()
            .filter(|&f| fault != "feature" || f != FEATURE_VARIANT_IO_V1)
            .collect();
        let pack = write_synthetic_pack_full(
            ArchFamily::NemotronH,
            cfg.clone(),
            false,
            None,
            &entries,
            &features,
            reader.header().flags,
        );
        let mock = Arc::new(npu40_ioctl::MockDevice::with_strict_dma());
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let check = if fault == "feature" {
            FEATURE_VARIANT_IO_V1
        } else {
            &entries[target].name
        };
        assert_rejected_before_open(&pack, check);
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        assert_eq!(mock.stats().ddr_alloc_count, 0, "{fault}");
    }
}

#[test]
#[ignore = "requires the small packs generated by the compiler's Nemotron-H prefill test"]
fn nemotron_h_compiler_pack_prefill_cpu_sim_and_mock() {
    let dir = std::env::var_os("N40C_NEMOTRON_H_TEST_PACKS").unwrap();
    let dir = Path::new(&dir);
    for layout in ["fused", "separate"] {
        let plain_path = dir.join(format!("{layout}-m1.n40pack"));
        let batched_path = dir.join(format!("{layout}-m64.n40pack"));
        let opts = PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 201,
            ..Default::default()
        };
        let mut plain = NemotronHPackRunner::load(&plain_path, opts.clone()).unwrap();
        let mut batched = NemotronHPackRunner::load(&batched_path, opts).unwrap();
        assert!(!plain.prompt_batches && batched.prompt_batches);
        compare_prefill_and_decode(&mut plain, &mut batched);
        plain.shutdown().unwrap();
        batched.shutdown().unwrap();

        for shared_io in [true, false] {
            let run = |path: &Path| {
                let trace = TempPack(path.with_extension(format!("prefill-{shared_io}.jsonl")));
                let mut runner = NemotronHPackRunner::load(
                    path,
                    PackLlmOptions {
                        backend: PackBackend::Mock,
                        shared_io,
                        dispatch_trace: Some(trace.0.clone()),
                        dispatch_stats: true,
                        max_seq_len: 201,
                        ..Default::default()
                    },
                )
                .unwrap();
                let prompt = test_prompt(65, runner.cfg.vocab_size);
                let report = runner.generate_ids(&prompt, 3, false).unwrap();
                runner.shutdown().unwrap();
                drop(runner);
                let events: Vec<Value> = std::fs::read_to_string(&trace.0)
                    .unwrap()
                    .lines()
                    .map(|line| serde_json::from_str(line).unwrap())
                    .filter(|line: &Value| line["kind"] == "dispatch")
                    .collect();
                (report, events)
            };
            let (plain, plain_events) = run(&plain_path);
            let (batched, batched_events) = run(&batched_path);
            let decode = |events: &[Value]| -> Vec<Value> {
                events
                    .iter()
                    .filter(|event| event["phase"] == "decode")
                    .map(|event| {
                        json!([
                            event["token"],
                            event["name"],
                            event["site"],
                            event["m_rows"],
                            event["core_mask"],
                            event["variant_id"]
                        ])
                    })
                    .collect()
            };
            assert!(!decode(&plain_events).is_empty());
            assert_eq!(decode(&plain_events), decode(&batched_events));
            assert_eq!(plain.generated_ids, batched.generated_ids);
            let count = if layout == "fused" { 6 } else { 8 };
            let actual: Vec<_> = batched_events
                .iter()
                .filter(|event| event["m_rows"] == 64)
                .collect();
            assert_eq!(actual.len(), count);
            assert!(actual.iter().all(|event| event["phase"] == "prefill"
                && event["token"] == 0
                && event["variant"] == "prefill_m64"
                && !event["name"].as_str().unwrap().contains("lm_head")
                && !event["name"].as_str().unwrap().contains("_moe_")));
            assert_eq!(
                plain.dispatch.unwrap().prefill.dispatches
                    - batched.dispatch.unwrap().prefill.dispatches,
                63 * count as u64
            );
        }
    }
}

#[test]
#[ignore = "requires the compiler's converted and merged synthetic Nemotron-H packs"]
fn nemotron_h_repacked_prefill_matches_direct_compile() {
    let dir = std::env::var_os("N40C_NEMOTRON_H_REPACK_TEST_PACKS").unwrap();
    let dir = Path::new(&dir);
    for layout in ["fused", "separate"] {
        for backend in [PackBackend::CpuSim, PackBackend::Mock] {
            let opts = PackLlmOptions {
                backend,
                max_seq_len: 201,
                ..Default::default()
            };
            let direct_path = dir.join(format!("{layout}-direct.n40pack"));
            for mode in ["added", "merged"] {
                let path = dir.join(format!("{layout}-{mode}.n40pack"));
                let mut direct = NemotronHPackRunner::load(&direct_path, opts.clone()).unwrap();
                let mut repacked = NemotronHPackRunner::load(&path, opts.clone()).unwrap();
                assert!(direct.prompt_batches && repacked.prompt_batches);
                compare_prefill_and_decode(&mut direct, &mut repacked);
                assert_eq!(direct.mock_ddr_usage(), repacked.mock_ddr_usage());
                if let Some(memory) = repacked.mock_ddr_usage() {
                    let info = repacked.dev.as_ref().unwrap().fast_info().unwrap().unwrap();
                    assert_eq!(memory.total_bytes, 16 << 30);
                    assert!(memory.used_bytes_by_bank.iter().all(|&bytes| bytes > 0));
                    let used = memory.used_bytes_by_bank.iter().sum::<u64>();
                    assert_eq!(used, repacked.ddr_allocated_bytes());
                    assert_eq!(used, info.ddr_total_bytes - info.ddr_free_bytes);
                }
                direct.shutdown().unwrap();
                repacked.shutdown().unwrap();
            }
        }
    }
}

fn synthetic_pack(
    mamba_heads: usize,
    ssm_state_size: usize,
    omit_expert_parameter_patch: bool,
) -> TempPack {
    let (cfg, entries) =
        synthetic_pack_parts(mamba_heads, ssm_state_size, omit_expert_parameter_patch);
    write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries)
}

fn synthetic_pack_parts(
    mamba_heads: usize,
    ssm_state_size: usize,
    omit_expert_parameter_patch: bool,
) -> (Value, Vec<SynthEntry>) {
    let h = 64usize;
    let vocab = 64usize;
    // Mamba-2 (L0)
    let mamba_hd = 16usize;
    let d_inner = mamba_heads * mamba_hd;
    let n_groups = 2usize;
    let conv_kernel = 4usize;
    let conv_dim = d_inner + 2 * n_groups * ssm_state_size;
    let in_proj_dim = d_inner + conv_dim + mamba_heads;
    // NoPE Attention (L1)
    let n_attn_heads = 2usize;
    let n_kv_heads = 1usize;
    let head_dim = 32usize;
    let q_dim = n_attn_heads * head_dim; // 64
    let kv_dim = n_kv_heads * head_dim; // 32
    // ReLU^2 MoE (L2)
    let n_experts = 4usize;
    let top_k = 2usize;
    let moe_inter = 64usize;
    let shared_inter = 64usize;

    let embed: Vec<f32> = (0..vocab * h)
        .map(|i| (((i * 29 + 3) % 89) as f32 - 44.0) * 0.02)
        .collect();
    let ones_h = vec![1.0f32; h];
    let ones_inner = vec![1.0f32; d_inner];
    let conv_w: Vec<f32> = (0..conv_dim * conv_kernel)
        .map(|i| (((i * 17 + 7) % 31) as f32 - 15.0) * 0.02)
        .collect();
    let conv_b: Vec<f32> = (0..conv_dim)
        .map(|i| (((i * 11 + 2) % 19) as f32 - 9.0) * 0.01)
        .collect();
    let a_log: Vec<f32> = (0..mamba_heads).map(|i| -0.5 + 0.1 * i as f32).collect();
    let d_vec: Vec<f32> = vec![1.0; mamba_heads];
    let dt_bias: Vec<f32> = (0..mamba_heads).map(|i| -1.0 + 0.25 * i as f32).collect();

    let router_w: Vec<f32> = (0..n_experts * h)
        .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) * 0.03)
        .collect();
    let router_bias: Vec<f32> = (0..n_experts).map(|i| 0.05 * i as f32 - 0.075).collect();

    let mk_n40 = |ic: usize, oc: usize, seed: u8| {
        let (w, p) = make_weg_prm(ic, oc, seed);
        build_synthetic_i8_n40(ic, oc, &w, &p, &[1.0 / 127.0])
    };

    // Build 4-expert contiguous slabs for layer 2 ReLU^2 MoE: up (64 -> 64) and down (64 -> 64).
    let mut up_weg = Vec::new();
    let mut up_prm = Vec::new();
    let mut dn_weg = Vec::new();
    let mut dn_prm = Vec::new();
    for e in 0..n_experts {
        let (uw, up) = make_weg_prm(h, moe_inter, 40 + e as u8);
        up_weg.extend_from_slice(&uw);
        up_prm.extend_from_slice(&up);
        let (dw, dp) = make_weg_prm(moe_inter, h, 80 + e as u8);
        dn_weg.extend_from_slice(&dw);
        dn_prm.extend_from_slice(&dp);
    }
    let (up_w0, up_p0) = make_weg_prm(h, moe_inter, 40);
    let (dn_w0, dn_p0) = make_weg_prm(moe_inter, h, 80);
    let up_tmpl = relocatable_template(h, moe_inter, &up_w0, &up_p0, omit_expert_parameter_patch);
    let dn_tmpl = relocatable_template(moe_inter, h, &dn_w0, &dn_p0, false);

    let group = |name: &str, weg: usize, prm: usize| {
        let name = |role: &str| format!("layer_02_moe_{name}_g0_{role}");
        json!({
            "bits": 8,
            "template_n40": name("tmpl.n40"),
            "expert_ids": [0, 1, 2, 3],
            "weg_entries": [name("weg_b0"), null, null, null],
            "weg_per_expert_bytes": [weg, 0, 0, 0],
            "prm_entry": name("prm"),
            "prm_per_expert_bytes": prm,
            "out_scales_entry": name("out_scales"),
            "out_scales_per_expert": 1,
            "max_w_l2_entry": name("max_w_l2"),
        })
    };
    let moe_meta = json!({
        "version": 1,
        "num_experts": n_experts,
        "top_k": top_k,
        "moe_intermediate_size": moe_inter,
        "shared_intermediate_size": shared_inter,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": true,
        "scoring": "sigmoid_with_bias_top_k",
        "activation": {"kind": "relu2"},
        "up_bank": {"k": h, "n": moe_inter, "groups": [group("up", up_w0.len(), up_p0.len())]},
        "down_bank": {"k": moe_inter, "n": h, "groups": [group("down", dn_w0.len(), dn_p0.len())]},
    });

    let cfg = json!({
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "hybrid_override_pattern": "M*E",
        "hidden_size": h,
        "intermediate_size": 128,
        "num_hidden_layers": 3,
        "vocab_size": vocab,
        "layer_norm_epsilon": 1e-5,
        "mamba_num_heads": mamba_heads,
        "mamba_head_dim": mamba_hd,
        "n_groups": n_groups,
        "ssm_state_size": ssm_state_size,
        "conv_kernel": conv_kernel,
        "use_conv_bias": true,
        "time_step_min": 0.001,
        "time_step_limit": [0.0, null],
        "num_attention_heads": n_attn_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "n_routed_experts": n_experts,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": moe_inter,
        "n_shared_experts": 1,
        "moe_shared_expert_intermediate_size": shared_inter,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": true,
        "bos_token_id": 1,
        "eos_token_id": [11]
    });

    let entries = vec![
        SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
        // Layer 0: Mamba-2
        SynthEntry::tensor("layer_00_norm", vec![h as u64], &ones_h),
        SynthEntry::n40("layer_00_mamba_in_proj.n40", mk_n40(h, in_proj_dim, 1)),
        SynthEntry::tensor(
            "layer_00_mamba_conv_w",
            vec![conv_dim as u64, conv_kernel as u64],
            &conv_w,
        ),
        SynthEntry::tensor("layer_00_mamba_conv_b", vec![conv_dim as u64], &conv_b),
        SynthEntry::tensor("layer_00_mamba_a_log", vec![mamba_heads as u64], &a_log),
        SynthEntry::tensor("layer_00_mamba_d", vec![mamba_heads as u64], &d_vec),
        SynthEntry::tensor("layer_00_mamba_dt_bias", vec![mamba_heads as u64], &dt_bias),
        SynthEntry::tensor("layer_00_mamba_norm", vec![d_inner as u64], &ones_inner),
        SynthEntry::n40("layer_00_mamba_out_proj.n40", mk_n40(d_inner, h, 2)),
        // Layer 1: NoPE Attention
        SynthEntry::tensor("layer_01_norm", vec![h as u64], &ones_h),
        SynthEntry::n40("layer_01_qkv_proj.n40", mk_n40(h, q_dim + 2 * kv_dim, 3)),
        SynthEntry::n40("layer_01_o_proj.n40", mk_n40(q_dim, h, 4)),
        // Layer 2: ReLU^2 MoE + shared ReLU^2 expert
        SynthEntry::tensor("layer_02_norm", vec![h as u64], &ones_h),
        SynthEntry::config_json("layer_02_moe_meta.json", &moe_meta),
        SynthEntry::tensor(
            "layer_02_moe_router_w",
            vec![n_experts as u64, h as u64],
            &router_w,
        ),
        SynthEntry::tensor(
            "layer_02_moe_router_bias",
            vec![n_experts as u64],
            &router_bias,
        ),
        SynthEntry::n40("layer_02_shared_up_proj.n40", mk_n40(h, shared_inter, 5)),
        SynthEntry::n40("layer_02_shared_down_proj.n40", mk_n40(shared_inter, h, 6)),
        SynthEntry::n40("layer_02_moe_up_g0_tmpl.n40", up_tmpl),
        SynthEntry::raw_bytes("layer_02_moe_up_g0_weg_b0", up_weg),
        SynthEntry::raw_bytes("layer_02_moe_up_g0_prm", up_prm),
        SynthEntry::tensor(
            "layer_02_moe_up_g0_out_scales",
            vec![n_experts as u64],
            &vec![1.0 / 127.0; n_experts],
        ),
        SynthEntry::tensor(
            "layer_02_moe_up_g0_max_w_l2",
            vec![n_experts as u64],
            &vec![8.0; n_experts],
        ),
        SynthEntry::n40("layer_02_moe_down_g0_tmpl.n40", dn_tmpl),
        SynthEntry::raw_bytes("layer_02_moe_down_g0_weg_b0", dn_weg),
        SynthEntry::raw_bytes("layer_02_moe_down_g0_prm", dn_prm),
        SynthEntry::tensor(
            "layer_02_moe_down_g0_out_scales",
            vec![n_experts as u64],
            &vec![1.0 / 127.0; n_experts],
        ),
        SynthEntry::tensor(
            "layer_02_moe_down_g0_max_w_l2",
            vec![n_experts as u64],
            &vec![8.0; n_experts],
        ),
        // Head
        SynthEntry::tensor("final_norm", vec![h as u64], &ones_h),
        SynthEntry::n40("lm_head.n40", mk_n40(h, vocab, 9)),
    ];

    (cfg, entries)
}

#[test]
fn nemotron_h_pack_runs_cpu_sim_and_mock_mamba_attn_and_relu2_moe() {
    let pack = synthetic_pack(4, 8, false);
    let vocab = TEST_VOCAB;

    let prompt = [2u32, 7, 13, 21];

    // 1. Direct NemotronHPackRunner on CpuSim: prefill_tokens & eval_prompt must match
    //    token-by-token step_token bit-for-bit across Mamba-2 + NoPE Attn + ReLU^2 MoE.
    let mut direct = NemotronHPackRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    assert_eq!(direct.config().effective_dt_min(), 0.0);
    assert_eq!(direct.config().effective_dt_max(), None);

    let mut npu_ns = 0u64;
    let prefill_last = direct
        .prefill_tokens(&prompt, true, &mut npu_ns)
        .unwrap()
        .unwrap();
    assert_eq!(prefill_last.len(), vocab);
    assert!(prefill_last.iter().all(|v| v.is_finite()));

    direct.reset();
    let mut step_all = Vec::with_capacity(prompt.len() * vocab);
    for (pos, &tid) in prompt.iter().enumerate() {
        let row = direct
            .step_token(tid as usize, pos, true, &mut npu_ns)
            .unwrap()
            .unwrap();
        step_all.extend_from_slice(&row);
    }
    let step_last = &step_all[(prompt.len() - 1) * vocab..];
    for (&a, &b) in prefill_last.iter().zip(step_last.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let eval_all = direct.eval_prompt(&prompt).unwrap();
    assert_eq!(eval_all.len(), step_all.len());
    for (&a, &b) in eval_all.iter().zip(step_all.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Verify Mamba-2 recurrent state evolves across identical repeated tokens.
    let repeat_logits = direct.eval_prompt(&[5, 5]).unwrap();
    let row0 = &repeat_logits[..vocab];
    let row1 = &repeat_logits[vocab..];
    let max_diff = row0
        .iter()
        .zip(row1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-6,
        "Mamba-2 state must evolve across repeated tokens, max_diff={max_diff}"
    );

    // 2. Unified PackLlmRunner on CpuSim.
    let mut runner = PackLlmRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    assert_eq!(runner.arch_family(), ArchFamily::NemotronH);
    assert_eq!(runner.eos_token_ids(), &[11, 2]);
    let expected = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n a \n<|im_end|>\n<|im_start|>assistant\n<think>";
    assert_eq!(runner.format_chat_prompt(" a \n", None), expected);
    assert_eq!(runner.format_chat_prompt(" a \n", Some(false)), expected);
    assert_eq!(
        runner.format_chat_prompt(" a \n", Some(true)),
        format!("{expected}</think>")
    );
    let logits = runner.eval_prompt_logits(&prompt).unwrap();
    assert_eq!(logits.len(), prompt.len() * vocab);
    for (&a, &b) in logits.iter().zip(step_all.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let rep = runner.generate_ids(&prompt, 3, false).unwrap();
    assert_eq!(rep.generated_tokens, 3);
    let rep = runner
        .generate_ids_with(&prompt, 3, false, &mut |id| {
            assert_eq!(id, rep.generated_ids[0]);
            ControlFlow::Break(())
        })
        .unwrap();
    assert_eq!(rep.generated_tokens, 1);

    // 3. Unified PackLlmRunner on Mock (4-bank DDR allocation + dynamic expert-offset dispatch).
    let mut mock_runner = PackLlmRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::Mock,
            num_banks: 4,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    assert!(mock_runner.ddr_allocated_bytes() > 0);
    let (last_logits, _, _) = mock_runner.eval_last_logits(&prompt).unwrap();
    assert_eq!(last_logits.len(), vocab);
    mock_runner.shutdown().unwrap();
}

fn assert_rejected_before_open(pack: &TempPack, expected_error: &str) {
    let opts = PackLlmOptions {
        backend: PackBackend::Mock,
        num_banks: 4,
        max_seq_len: 16,
        ..PackLlmOptions::default()
    };
    let opens = TEST_MOCK_OPEN_COUNT.get();
    let direct_err = NemotronHPackRunner::load(&pack.0, opts.clone()).err();
    assert_eq!(
        TEST_MOCK_OPEN_COUNT.get(),
        opens,
        "direct loader opened Mock"
    );
    let direct_err = direct_err.expect("invalid pack was accepted by the direct loader");
    assert!(
        direct_err.to_string().contains(expected_error),
        "{direct_err}"
    );

    let mut prepared = false;
    let unified_err = PackLlmRunner::load_with_prepare(&pack.0, opts, |_| {
        prepared = true;
        Ok(())
    })
    .err();
    assert_eq!(
        TEST_MOCK_OPEN_COUNT.get(),
        opens,
        "unified loader opened Mock"
    );
    assert!(
        !prepared,
        "unified loader prepared sidecars for an invalid pack"
    );
    let unified_err = unified_err.expect("invalid pack was accepted by the unified loader");
    assert!(
        unified_err.to_string().contains(expected_error),
        "{unified_err}"
    );
}

#[test]
fn nemotron_h_variant_io_requires_feature_on_every_read_path_before_open() {
    let (mut cfg, mut entries) = synthetic_pack_parts(4, 8, false);
    cfg["num_attention_heads"] = json!(14);
    let base = "layer_01_qkv_proj";
    let name = "layer_01_qkv_proj.n40";
    let qkv = crate::pack_llm::tests::synthetic_global8_gemm_with_prefill_io();
    let archive = N40Archive::parse(&qkv).unwrap();
    let io = archive.graph.gemm_variants.unwrap().variants[1].io_addrs;
    let moved = with_moved_input(&qkv, io.unwrap());
    let (w, p) = make_weg_prm(448, 64, 4);
    for entry in &mut entries {
        match entry.name.as_str() {
            "layer_01_qkv_proj.n40" => entry.data.clone_from(&qkv),
            "layer_01_o_proj.n40" => {
                entry.data = build_synthetic_i8_n40(448, 64, &w, &p, &[1.0 / 127.0]);
            }
            _ => {}
        }
    }
    let pack_of = |entries: &[SynthEntry], features: &[&str]| {
        write_synthetic_pack_full(
            ArchFamily::NemotronH,
            cfg.clone(),
            false,
            None,
            entries,
            features,
            FLAG_HAS_BATCHED_PREFILL,
        )
    };
    let good = pack_of(&entries, &[FEATURE_BATCHED_GEMM_V1, FEATURE_VARIANT_IO_V1]);
    let valid = N40PackArchive::open(&good.0).unwrap();
    valid.read_n40_subgraph(name).unwrap();
    valid.verify_all().unwrap();
    validate_proj_entry(&valid, base, 64, 512).unwrap();
    let mut runner = PackLlmRunner::load(
        &good.0,
        PackLlmOptions {
            backend: PackBackend::Mock,
            max_seq_len: 16,
            ..Default::default()
        },
    )
    .unwrap();
    runner.shutdown().unwrap();

    let bad = pack_of(&entries, &[FEATURE_BATCHED_GEMM_V1]);
    let invalid = N40PackArchive::open(&bad.0).unwrap();
    for (path, err) in [
        ("read_n40_subgraph", invalid.read_n40_subgraph(name).err()),
        ("verify_all", invalid.verify_all().err()),
        (
            "validate_proj_entry",
            validate_proj_entry(&invalid, base, 64, 512).err(),
        ),
    ] {
        let message = err
            .unwrap_or_else(|| panic!("{path} accepted {name} without {FEATURE_VARIANT_IO_V1}"))
            .to_string();
        assert!(
            message.contains(name) && message.contains(FEATURE_VARIANT_IO_V1),
            "{message}"
        );
    }
    assert_rejected_before_open(&bad, FEATURE_VARIANT_IO_V1);

    // The relocation record of the prompt program names another input.
    let entry = entries.iter_mut().find(|entry| entry.name == name).unwrap();
    entry.data = moved;
    let damaged = pack_of(&entries, &[FEATURE_BATCHED_GEMM_V1, FEATURE_VARIANT_IO_V1]);
    assert_rejected_before_open(&damaged, "relocation regions do not cover");
}

#[test]
fn nemotron_h_missing_last_layer_tensor_keeps_mock_closed() {
    let (cfg, mut entries) = synthetic_pack_parts(4, 8, false);
    entries.retain(|entry| entry.name != "layer_02_norm");
    let pack = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    assert_rejected_before_open(&pack, "layer_02_norm");
}

#[test]
fn nemotron_h_wrong_last_layer_tensor_shape_keeps_mock_closed() {
    let (cfg, mut entries) = synthetic_pack_parts(4, 8, false);
    let norm = entries
        .iter_mut()
        .find(|entry| entry.name == "layer_02_norm")
        .unwrap();
    *norm = SynthEntry::tensor("layer_02_norm", vec![8, 8], &[1.0; 64]);
    let pack = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    assert_rejected_before_open(&pack, "layer_02_norm");
}

#[test]
fn nemotron_h_requires_conv_bias_to_match_config() {
    let (mut cfg, mut entries) = synthetic_pack_parts(4, 8, false);
    let name = "layer_00_mamba_conv_b";
    cfg["use_conv_bias"] = json!(false);
    let unexpected = write_synthetic_pack(ArchFamily::NemotronH, cfg.clone(), 0, &entries);
    assert_rejected_before_open(&unexpected, name);

    entries.retain(|entry| entry.name != name);
    let disabled = write_synthetic_pack(ArchFamily::NemotronH, cfg.clone(), 0, &entries);
    NemotronHPackRunner::load(
        &disabled.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();

    cfg["use_conv_bias"] = json!(true);
    let missing = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    assert_rejected_before_open(&missing, name);
}

#[test]
fn nemotron_h_rejects_an_unused_shard_before_open() {
    let (cfg, mut entries) = synthetic_pack_parts(4, 8, false);
    let o_proj = entries
        .iter()
        .find(|entry| entry.name == "layer_01_o_proj.n40")
        .unwrap();
    entries.push(SynthEntry::n40(
        "layer_01_o_proj_s0.n40",
        o_proj.data.clone(),
    ));
    let pack = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    assert_rejected_before_open(&pack, "layer_01_o_proj_s0.n40");
}

#[test]
fn nemotron_h_rejects_an_mlp_projection_of_the_wrong_width_before_open() {
    let (mut cfg, mut entries) = synthetic_pack_parts(4, 8, false);
    cfg["hybrid_override_pattern"] = json!("M*-");
    entries.retain(|entry| !entry.name.starts_with("layer_02_") || entry.name == "layer_02_norm");
    // The MLP needs width 128. Both projections here have width 64.
    let (w, p) = make_weg_prm(64, 64, 10);
    let projection = build_synthetic_i8_n40(64, 64, &w, &p, &[1.0 / 127.0]);
    entries.push(SynthEntry::n40(
        "layer_02_mlp_up_proj.n40",
        projection.clone(),
    ));
    entries.push(SynthEntry::n40("layer_02_mlp_down_proj.n40", projection));
    let pack = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    assert_rejected_before_open(&pack, "layer_02_mlp_up_proj");
}

#[test]
fn nemotron_h_unspecified_time_step_limit_uses_nvidia_default() {
    let (mut cfg, entries) = synthetic_pack_parts(4, 8, false);
    cfg.as_object_mut().unwrap().remove("time_step_limit");
    let pack = write_synthetic_pack(ArchFamily::NemotronH, cfg, 0, &entries);
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let arch = reader.xylo_ext().xylo_arch.as_ref().unwrap();
    let cfg = NemotronHPackConfig::from_pack(&reader, arch, None).unwrap();
    assert_eq!(cfg.effective_dt_min(), 0.0);
    assert_eq!(cfg.effective_dt_max(), None);
}

#[test]
fn nemotron_h_rejects_an_expert_with_a_missing_patch_before_opening_device() {
    let pack = synthetic_pack(4, 8, true);
    let opts = PackLlmOptions {
        backend: PackBackend::Device("missing-test-device".into()),
        ..PackLlmOptions::default()
    };
    let Err(err) = NemotronHPackRunner::load(&pack.0, opts.clone()) else {
        panic!("incomplete expert relocations were accepted");
    };
    assert!(
        err.to_string().contains("no stream relocates address"),
        "{err}"
    );
    let Err(err) = PackLlmRunner::load(&pack.0, opts) else {
        panic!("incomplete expert relocations were accepted");
    };
    assert!(
        err.to_string().contains("no stream relocates address"),
        "{err}"
    );
}

#[test]
fn nemotron_h_reads_the_stop_ids_of_the_generation_config() {
    let (config, mut entries) = synthetic_pack_parts(4, 8, false);
    entries.push(SynthEntry::config_json(
        "generation_config.json",
        &json!({"eos_token_id": [2, 11, 5]}),
    ));
    let pack = write_synthetic_pack(ArchFamily::NemotronH, config, 0, &entries);
    let runner = NemotronHPackRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    assert_eq!(runner.eos_token_ids(), &[11, 2, 5]);
}

#[test]
fn nemotron_h_phase_timings_cover_prefill_and_decode() {
    let pack = synthetic_pack(4, 8, false);
    for backend in [PackBackend::CpuSim, PackBackend::Mock] {
        let is_mock = matches!(backend, PackBackend::Mock);
        let mut runner = NemotronHPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend,
                max_seq_len: 16,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let prompt = [2, 7, 13, 21];
        let ordinary = runner.generate_ids(&prompt, 3, false).unwrap();
        assert!(ordinary.phase_timings.is_none());
        runner.phase_timing = true;
        let timed = runner
            .generate_ids_with(&prompt, 3, false, &mut |_| {
                std::thread::sleep(Duration::from_millis(1));
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(timed.generated_ids, ordinary.generated_ids);
        assert!(timed.dispatch.is_none());
        let phases = timed.phase_timings.unwrap();
        for (stage, wall_ms) in [
            (&phases.prefill, timed.prefill_ms),
            (&phases.decode, timed.decode_ms),
        ] {
            let json = serde_json::to_value(stage).unwrap();
            let sum: f64 = json
                .as_object()
                .unwrap()
                .values()
                .map(|v| v.as_f64().unwrap())
                .sum();
            assert!((sum - wall_ms).abs() <= 0.001, "{sum:.3}/{wall_ms:.3} ms");
            assert!(stage.mamba_ssm_ms > 0.0 && stage.router_ms > 0.0);
            if is_mock {
                assert!(stage.expert_slot_patch_ms > 0.0 && stage.npu_wait_ms > 0.0);
            } else {
                assert!(stage.cpu_sim_projection_ms > 0.0);
            }
        }
        runner.shutdown().unwrap();
    }
}

#[test]
fn nemotron_h_decode_logits_match_scalar_for_128_tokens() {
    use crate::host_simd::{SimdLevel, host_thread_cap, supported_simd_levels, with_simd_level};

    const TOKENS: usize = 128;
    // Enough heads and state per block to use the pool at the requested 6- and 12-thread caps.
    let pack = synthetic_pack(16, 128, false);
    let mut runner = NemotronHPackRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: TOKENS,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    let mut decode = |host| {
        runner.mamba_host = host;
        runner.reset();
        let mut bits = Vec::with_capacity(TOKENS * TEST_VOCAB);
        let mut npu_ns = 0;
        for pos in 0..TOKENS {
            let id = (pos * 29 + pos / 3) % TEST_VOCAB;
            runner
                .forward_to_final_xn::<false>(id, pos, &mut npu_ns, true, None)
                .unwrap();
            runner.compute_logits::<false>(&mut npu_ns, None).unwrap();
            assert!(runner.scratch.logits.iter().all(|v| v.is_finite()));
            bits.extend(runner.scratch.logits.iter().map(|v| v.to_bits()));
        }
        bits
    };
    let reference = with_simd_level(SimdLevel::Scalar, || decode(MambaHost::scalar()));
    assert!(
        reference
            .as_chunks::<TEST_VOCAB>()
            .0
            .iter()
            .any(|row| row != &reference[..TEST_VOCAB])
    );
    let threads = host_thread_cap();
    for level in supported_simd_levels() {
        let host = MambaHost { level, threads };
        let logits = if threads == 1 {
            with_simd_level(level, || decode(host))
        } else {
            decode(host)
        };
        assert_eq!(logits.len(), reference.len());
        for (i, (&actual, &expected)) in logits.iter().zip(&reference).enumerate() {
            assert_eq!(actual, expected, "{level:?}, {threads} threads, logit {i}");
        }
        println!(
            "{level:?}, {threads} threads: {} logit bytes match",
            logits.len() * 4
        );
    }
}

/// Full Nemotron-H (Mamba-2 + NoPE Attention + ReLU² MoE) prompt logits and greedy tokens match
/// bit for bit between blocking submit and `done_poll` host overlap on `MockDevice`.
#[test]
fn nemotron_h_mock_done_poll_matches_blocking_logits_and_tokens() {
    use npu40_ioctl::MockDevice;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let pack = synthetic_pack(4, 8, false);
    let prompt = [2u32, 7, 13, 21];
    let run = |poll: bool| {
        let mock = Arc::new(MockDevice::new());
        mock.set_exec_model(Duration::from_micros(200), true);
        crate::pack_llm::TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                num_banks: 4,
                max_seq_len: 16,
                ..PackLlmOptions::default()
            },
        );
        crate::pack_llm::TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        let mut runner = runner.unwrap();
        let (in_phy, out_phy) = runner.io_phys().unwrap();
        let step = AtomicUsize::new(0);
        mock.set_compute_hook(Arc::new(move |_sel, _cq, mem| {
            let s = step.fetch_add(1, Ordering::Relaxed);
            let mut input = [0u8; 64];
            mem.read(in_phy, &mut input);
            let mut out = [0u8; 512];
            for (i, b) in out.iter_mut().enumerate() {
                let raw = input[i % input.len()].wrapping_add((i.wrapping_mul(17) + s * 31) as u8);
                *b = ((raw % 61) as i8 - 30) as u8;
            }
            mem.write(out_phy, &out);
        }));
        runner.arena_mut().unwrap().set_done_poll(poll);
        let logits: Vec<u32> = runner
            .eval_prompt_logits(&prompt)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let ids = runner
            .generate_ids(&prompt, 4, false)
            .unwrap()
            .generated_ids;
        runner.shutdown().unwrap();
        (logits, ids)
    };
    let (blocking_logits, blocking_ids) = run(false);
    assert!(
        blocking_logits
            .as_chunks::<TEST_VOCAB>()
            .0
            .iter()
            .any(|r| r[..] != blocking_logits[..TEST_VOCAB])
    );
    let (polled_logits, polled_ids) = run(true);
    assert_eq!(polled_logits, blocking_logits);
    assert_eq!(polled_ids, blocking_ids);
}

fn synthetic_global8_budget_pack() -> TempPack {
    use crate::archive::{
        FEATURE_BATCHED_GEMM_V1, FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL,
    };
    use crate::pack_minicpm5::tests::{EXPERTS, H, HADAMARD, VOCAB, expert_bank, gemm};
    use crate::pack_qwen::tests::write_synthetic_pack_full;

    let mamba_heads = 16usize;
    let mamba_hd = 8usize;
    let d_inner = mamba_heads * mamba_hd;
    let n_groups = 2usize;
    let ssm_state_size = 60usize;
    let conv_kernel = 4usize;
    let conv_dim = d_inner + 2 * n_groups * ssm_state_size;
    let in_proj_dim = d_inner + conv_dim + mamba_heads;
    let n_attn_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let q_dim = n_attn_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;
    let top_k = 2usize;
    let moe_inter = H;
    let shared_inter = H;

    let wave =
        |len: usize, f: f32| -> Vec<f32> { (0..len).map(|i| (i as f32 * f).sin() * 0.5).collect() };
    let ones_h = vec![1.0f32; H];
    let ones_inner = vec![1.0f32; d_inner];
    let conv_w: Vec<f32> = wave(conv_dim * conv_kernel, 0.07)
        .iter()
        .map(|v| v * 0.1)
        .collect();
    let conv_b: Vec<f32> = wave(conv_dim, 0.11).iter().map(|v| v * 0.05).collect();
    let a_log: Vec<f32> = (0..mamba_heads).map(|i| -0.5 + 0.05 * i as f32).collect();
    let d_vec = vec![1.0f32; mamba_heads];
    let dt_bias: Vec<f32> = (0..mamba_heads).map(|i| -1.0 + 0.1 * i as f32).collect();
    let router_w: Vec<f32> = wave(EXPERTS * H, 0.71).iter().map(|v| v * 0.2).collect();
    let router_bias = [0.02f32, -0.03, 0.01, 0.0, -0.01, 0.03];

    let (up_bank, up_entries) = expert_bank(2, "up", H, moe_inter, 100);
    let (down_bank, down_entries) = expert_bank(2, "down", moe_inter, H, 200);
    let moe_meta = json!({
        "version": 1,
        "num_experts": EXPERTS,
        "top_k": top_k,
        "moe_intermediate_size": moe_inter,
        "shared_intermediate_size": shared_inter,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": true,
        "scoring": "sigmoid_with_bias_top_k",
        "activation": {"kind": "relu2"},
        "up_bank": up_bank,
        "down_bank": down_bank,
    });

    let cfg = json!({
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "hybrid_override_pattern": "M*E",
        "hidden_size": H,
        "intermediate_size": H,
        "num_hidden_layers": 3,
        "vocab_size": VOCAB,
        "layer_norm_epsilon": 1e-5,
        "mamba_num_heads": mamba_heads,
        "mamba_head_dim": mamba_hd,
        "n_groups": n_groups,
        "ssm_state_size": ssm_state_size,
        "conv_kernel": conv_kernel,
        "use_conv_bias": true,
        "time_step_min": 0.001,
        "time_step_limit": [0.0, null],
        "num_attention_heads": n_attn_heads,
        "num_key_value_heads": n_kv_heads,
        "head_dim": head_dim,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": top_k,
        "moe_intermediate_size": moe_inter,
        "n_shared_experts": 1,
        "moe_shared_expert_intermediate_size": shared_inter,
        "routed_scaling_factor": 2.5,
        "norm_topk_prob": true,
        "bos_token_id": 0,
        "eos_token_id": [1, 511]
    });

    let h = H as u64;
    let mut entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![VOCAB as u64, h],
            &wave(VOCAB * H, 0.013),
        ),
        SynthEntry::tensor("layer_00_norm", vec![h], &ones_h),
        gemm("layer_00_mamba_in_proj.n40", H, in_proj_dim, 2),
        SynthEntry::tensor(
            "layer_00_mamba_conv_w",
            vec![conv_dim as u64, conv_kernel as u64],
            &conv_w,
        ),
        SynthEntry::tensor("layer_00_mamba_conv_b", vec![conv_dim as u64], &conv_b),
        SynthEntry::tensor("layer_00_mamba_a_log", vec![mamba_heads as u64], &a_log),
        SynthEntry::tensor("layer_00_mamba_d", vec![mamba_heads as u64], &d_vec),
        SynthEntry::tensor("layer_00_mamba_dt_bias", vec![mamba_heads as u64], &dt_bias),
        SynthEntry::tensor("layer_00_mamba_norm", vec![d_inner as u64], &ones_inner),
        gemm("layer_00_mamba_out_proj.n40", d_inner, H, 3),
        SynthEntry::tensor("layer_01_norm", vec![h], &ones_h),
        gemm("layer_01_qkv_proj.n40", H, qkv_dim, 4),
        gemm("layer_01_o_proj.n40", q_dim, H, 5),
        SynthEntry::tensor("layer_02_norm", vec![h], &ones_h),
        SynthEntry::config_json("layer_02_moe_meta.json", &moe_meta),
        SynthEntry::tensor("layer_02_moe_router_w", vec![EXPERTS as u64, h], &router_w),
        SynthEntry::tensor(
            "layer_02_moe_router_bias",
            vec![EXPERTS as u64],
            &router_bias,
        ),
        gemm("layer_02_shared_up_proj.n40", H, shared_inter, 6),
        gemm("layer_02_shared_down_proj.n40", shared_inter, H, 7),
        SynthEntry::tensor("final_norm", vec![h], &ones_h),
        gemm("lm_head.n40", H, VOCAB, 1),
    ];
    entries.extend(up_entries);
    entries.extend(down_entries);

    write_synthetic_pack_full(
        ArchFamily::NemotronH,
        cfg,
        true,
        Some(&SynthEntry::tensor(
            "hadamard_max_block",
            vec![1],
            &[HADAMARD as f32],
        )),
        &entries,
        &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    )
}

#[test]
fn nemotron_h_expert_budget_mib_matches_cpu_sim_and_no_budget_bit_exact() {
    use crate::pack_llm::tests::weight_reading_gemm_hook;
    use crate::pack_minicpm5::tests::VOCAB;
    use npu40_ioctl::MockDevice;

    let pack = synthetic_global8_budget_pack();
    // 68 tokens (> 64 rows) exercises two prompt blocks (64 + 4 rows) and multi-round streaming.
    let prompt: Vec<u32> = (0usize..68usize)
        .map(|i| (2usize + (i * 19usize + 7usize) % (VOCAB - 4usize)) as u32)
        .collect();

    let mut sim = PackLlmRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 96usize,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    let want_logits = sim.eval_prompt_logits(&prompt).unwrap();
    let want_rep = sim.generate_ids(&prompt, 3usize, false).unwrap();
    assert!(want_rep.expert_stream.is_none());

    let run_mock = |budget: Option<u64>| {
        let mock = Arc::new(MockDevice::with_strict_dma());
        mock.set_exec_model(Duration::from_micros(20u64), true);
        mock.set_compute_hook(weight_reading_gemm_hook());
        crate::pack_llm::TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                max_seq_len: 96usize,
                expert_budget_mib: budget,
                ..PackLlmOptions::default()
            },
        );
        crate::pack_llm::TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        let mut runner = runner.unwrap();
        let logits = runner.eval_prompt_logits(&prompt).unwrap();
        let (last_logits, _, _) = runner.eval_last_logits(&prompt).unwrap();
        let rep = runner.generate_ids(&prompt, 3usize, false).unwrap();
        runner.shutdown().unwrap();
        drop(runner);
        assert_eq!(mock.active_ddr_allocations(), 0usize);
        (logits, last_logits, rep)
    };

    let (no_budget_logits, no_budget_last, no_budget_rep) = run_mock(None);
    assert!(no_budget_rep.expert_stream.is_none());
    for (i, (&g, &w)) in no_budget_logits.iter().zip(&want_logits).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "no-budget mock[{i}]: {g} != {w}");
    }
    for (i, (&g, &w)) in no_budget_last
        .iter()
        .zip(&want_logits[(prompt.len() - 1) * VOCAB..])
        .enumerate()
    {
        assert_eq!(g.to_bits(), w.to_bits(), "no-budget last[{i}]: {g} != {w}");
    }
    assert_eq!(no_budget_rep.generated_ids, want_rep.generated_ids);

    // Budget 2 MiB gives 3 pool slots for 6 experts (~3.13 MiB fixed), forcing evictions.
    let (got_logits, got_last, rep) = run_mock(Some(2u64));
    for (i, (&g, &w)) in got_logits.iter().zip(&want_logits).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "budget=2 MiB logits[{i}]: {g} != {w}"
        );
    }
    for (i, (&g, &w)) in got_last.iter().zip(&no_budget_last).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "budget=2 MiB last[{i}]: {g} != {w}"
        );
    }
    assert_eq!(rep.generated_ids, want_rep.generated_ids);
    assert_eq!(rep.last_logits_top5, want_rep.last_logits_top5);
    assert!(
        rep.ddr_allocated_mib < no_budget_rep.ddr_allocated_mib,
        "budget=2 MiB should allocate less DDR ({:.2} vs {:.2} MiB)",
        rep.ddr_allocated_mib,
        no_budget_rep.ddr_allocated_mib
    );
    let stream = rep
        .expert_stream
        .as_ref()
        .expect("budgeted run must report expert_stream counters");
    assert!(stream.prefill.misses > 0u64, "expected prefill misses");
    assert!(
        stream.prefill.bytes_streamed > 0u64,
        "expected prefill bytes_streamed"
    );
    assert_eq!(
        stream.decode.hits + stream.decode.misses,
        (rep.generated_tokens.saturating_sub(1usize) * 2usize) as u64
    );

    // Budget 4 MiB fits all 6 experts fixed (~3.13 MiB): stays on the unpooled fixed path.
    let (fit_logits, _, fit_rep) = run_mock(Some(4u64));
    for (i, (&g, &w)) in fit_logits.iter().zip(&want_logits).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "all-fit logits[{i}]: {g} != {w}");
    }
    assert!(fit_rep.expert_stream.is_none());
    assert_eq!(
        fit_rep.ddr_allocated_mib.to_bits(),
        no_budget_rep.ddr_allocated_mib.to_bits()
    );
}
