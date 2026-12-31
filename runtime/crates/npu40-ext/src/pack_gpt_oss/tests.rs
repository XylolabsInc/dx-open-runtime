// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::collections::{BTreeSet, VecDeque};
use std::sync::Mutex;
use std::time::Duration;

use npu40_ioctl::{NPU40_DRAM_BANK_SIZE, MockDevice};
use npu40_n40::{NPU40_DRAM_BASE, BlobKind, N40Archive, n40_byte_sum};
use serde_json::json;

use super::*;
use crate::archive::{FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL};
use crate::moe_dispatch::{decode_residents, with_program_limit};
use crate::pack_llm::tests::{
    synthetic_global8_gemm_with_rows, weight_reading_gemm_hook, weight_reading_gemm_hook_with_rows,
};
use crate::pack_llm::{PackLlmRunner, TEST_MOCK_DEVICE, mock_prefill};
use crate::pack_minicpm5::tests::{
    EXPERTS, H, HADAMARD, HEAD_DIM, INTER, PROMPT, VOCAB, expert_bank, gemm,
};
use crate::pack_qwen::tests::{SynthEntry, TempPack, write_synthetic_pack_full};

const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const LAYERS: usize = 2;

struct Parts {
    hidden: usize,
    inter: usize,
    config: Value,
    moe_meta: Vec<Value>,
    entries: Vec<SynthEntry>,
}

fn wave(len: usize, f: f32, scale: f32) -> Vec<f32> {
    (0..len).map(|i| (i as f32 * f).sin() * scale).collect()
}

/// Two layers, the first with a window of 3 positions, so that it cuts the prompt.
fn parts() -> Parts {
    parts_with_dimensions(H, INTER)
}

fn parts_with_dimensions(hidden: usize, inter: usize) -> Parts {
    let config = json!({
        "architectures": ["GptOssForCausalLM"], "model_type": "gpt_oss", "hidden_act": "silu",
        "attention_bias": true, "tie_word_embeddings": false, "hidden_size": hidden,
        "intermediate_size": inter, "num_hidden_layers": LAYERS, "num_local_experts": EXPERTS,
        "num_experts_per_tok": 2, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM, "vocab_size": VOCAB, "sliding_window": 3,
        "layer_types": ["sliding_attention", "full_attention"], "rms_norm_eps": 1e-5,
        "rope_theta": 150_000, "eos_token_id": 511,
        "rope_scaling": {
            "rope_type": "yarn", "factor": 32.0, "original_max_position_embeddings": 4096,
            "beta_fast": 32.0, "beta_slow": 1.0, "truncate": false,
        },
    });
    let h = hidden as u64;
    let up_k = hidden.next_multiple_of(128);
    let down_k = inter.next_multiple_of(128);
    let up_width = 2 * inter;
    let e = EXPERTS as u64;
    let q_dim = HEADS * HEAD_DIM;
    let mut entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![VOCAB as u64, h],
            &wave(VOCAB * hidden, 0.013, 0.5),
        ),
        SynthEntry::tensor("final_norm", vec![h], &vec![1.0; hidden]),
        gemm("lm_head.n40", hidden.next_multiple_of(64), VOCAB, 1),
    ];
    let mut moe_meta = Vec::new();
    for l in 0..LAYERS {
        let name = |s: &str| format!("layer_{l:02}_{s}");
        let f = 0.31 + l as f32 * 0.2;
        let (mut up_bank, up) = expert_bank(
            l,
            "gate_up",
            up_k,
            up_width.next_multiple_of(512),
            100 + 50 * l,
        );
        up_bank["n"] = json!(up_width);
        let (mut down_bank, down) = expert_bank(
            l,
            "down",
            down_k,
            hidden.next_multiple_of(512),
            200 + 50 * l,
        );
        down_bank["n"] = json!(hidden);
        entries.extend([
            SynthEntry::tensor(name("input_layernorm"), vec![h], &vec![1.0; hidden]),
            SynthEntry::tensor(
                name("post_attention_layernorm"),
                vec![h],
                &vec![1.0; hidden],
            ),
            gemm(
                &name("qkv_proj.n40"),
                hidden.next_multiple_of(64),
                q_dim + 2 * KV_HEADS * HEAD_DIM,
                10 + l,
            ),
            SynthEntry::tensor(name("qkv_bias"), vec![512], &wave(512, f, 0.8)),
            gemm(
                &name("o_proj.n40"),
                q_dim,
                hidden.next_multiple_of(512),
                20 + l,
            ),
            SynthEntry::tensor(name("o_bias"), vec![h], &wave(hidden, f + 0.1, 0.3)),
            SynthEntry::tensor(name("attn_sinks"), vec![4], &[1.5, -0.5, 0.75, 2.5]),
            SynthEntry::tensor(
                name("moe_router_w"),
                vec![e, h],
                &wave(EXPERTS * hidden, f + 0.4, 0.1),
            ),
            SynthEntry::tensor(
                name("moe_router_bias"),
                vec![e],
                &[0.2, -0.3, 0.1, 0.0, -0.1, 0.3],
            ),
            SynthEntry::tensor(
                name("moe_gate_up_bias"),
                vec![e, (2 * inter) as u64],
                &wave(EXPERTS * 2 * inter, f + 0.5, 0.6),
            ),
            SynthEntry::tensor(
                name("moe_down_bias"),
                vec![e, h],
                &wave(EXPERTS * hidden, f + 0.6, 0.4),
            ),
        ]);
        entries.extend(up);
        entries.extend(down);
        moe_meta.push(json!({
            "version": 1, "num_experts": EXPERTS, "top_k": 2,
            "moe_intermediate_size": inter, "shared_intermediate_size": 0,
            "routed_scaling_factor": 1.0, "norm_topk_prob": true, "scoring": "softmax_top_k",
            "activation": {"kind": "clamped_glu", "alpha": 1.702, "limit": 7.0},
            "up_bank": up_bank, "down_bank": down_bank,
        }));
    }
    Parts {
        hidden,
        inter,
        config,
        moe_meta,
        entries,
    }
}

fn write(p: Parts) -> TempPack {
    write_pack(p, PrefillPrograms::None)
}

enum PrefillPrograms {
    None,
    Complete,
    MissingOutput,
}

fn set_logical_channels(n40: &mut Vec<u8>, tag: &[u8; 4], channels: usize) {
    let section = n40.windows(4).position(|bytes| bytes == tag).unwrap();
    let field = |at: usize| u32::from_le_bytes(n40[at..at + 4].try_into().unwrap()) as usize;
    // The synthetic section has one tensor: its name, then one target location of 28 bytes.
    let geometry = section + 12 + field(section + 8) + 28;
    let old = field(geometry + 36);
    if channels == old {
        return;
    }
    assert!(
        channels < old && channels.div_ceil(64) == old.div_ceil(64),
        "{channels} of {old}"
    );
    let channels_le = (channels as u32).to_le_bytes();
    for offset in [24, 36] {
        n40[geometry + offset..geometry + offset + 4].copy_from_slice(&channels_le);
    }
    if tag == b"@OPT" {
        let scales = geometry + 68;
        let checksum = n40_byte_sum(&n40[scales..scales + channels * 4]);
        n40.splice(
            scales + channels * 4..scales + old * 4 + 4,
            checksum.to_le_bytes(),
        );
    }
}

fn write_pack(mut p: Parts, programs: PrefillPrograms) -> TempPack {
    let mut features = vec![FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1];
    if !matches!(programs, PrefillPrograms::None) {
        features.push(FEATURE_VARIANT_IO_V1);
    }
    let (hidden, inter) = (p.hidden, p.inter);
    for entry in &mut p.entries {
        let expert = entry.name.ends_with("_tmpl.n40");
        let qkv = entry.name.ends_with("_qkv_proj.n40");
        let output = entry.name.ends_with("_o_proj.n40");
        let rows: &[usize] = match programs {
            PrefillPrograms::None => &[],
            _ if expert => &[4, 8],
            PrefillPrograms::MissingOutput if entry.name == "layer_01_o_proj.n40" => &[],
            _ if qkv || output => &[64],
            _ => &[],
        };
        if !rows.is_empty() {
            let archive = N40Archive::parse(&entry.data).unwrap();
            let bundle = &archive.bundles[0];
            let k = bundle.inputs[0].checked_logical_elements().unwrap();
            let n = bundle.outputs[0].checked_logical_elements().unwrap();
            let weights: Vec<_> = bundle
                .static_blobs
                .iter()
                .filter(|blob| blob.kind == BlobKind::Weights)
                .flat_map(|blob| archive.blob_bytes(blob).iter().copied())
                .collect();
            let params = bundle
                .static_blobs
                .iter()
                .find(|blob| blob.kind == BlobKind::Descriptor)
                .unwrap();
            let params = archive.blob_bytes(params);
            let scale = bundle.outputs[0].scales[0];
            entry.data = synthetic_global8_gemm_with_rows(k, n, &weights, params, scale, rows);
        }
        if hidden != H || inter != INTER {
            // Crop logical channels while keeping the synthetic program's full input and output tiles.
            if qkv || entry.name == "lm_head.n40" {
                set_logical_channels(&mut entry.data, b"@IPT", hidden);
            }
            if output || expert {
                let channels = if entry.name.contains("_gate_up_") {
                    2 * inter
                } else {
                    hidden
                };
                set_logical_channels(&mut entry.data, b"@OPT", channels);
            }
        }
    }
    for (l, meta) in p.moe_meta.iter().enumerate() {
        let name = format!("layer_{l:02}_moe_meta.json");
        p.entries.push(SynthEntry::config_json(&name, meta));
    }
    write_synthetic_pack_full(
        ArchFamily::GptOss,
        p.config,
        true,
        Some(&SynthEntry::tensor(
            "hadamard_max_block",
            vec![1],
            &[HADAMARD as f32],
        )),
        &p.entries,
        &features,
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    )
}

fn load(pack: &TempPack, backend: PackBackend, kv_compact: bool) -> Result<PackLlmRunner> {
    let opts = PackLlmOptions {
        max_seq_len: 16,
        dispatch_stats: true,
        backend,
        kv_compact,
        ..PackLlmOptions::default()
    };
    PackLlmRunner::load(&pack.0, opts)
}

fn load_on(mock: &Arc<MockDevice>, pack: &TempPack, kv_compact: bool) -> Result<PackLlmRunner> {
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
    let runner = load(pack, PackBackend::Mock, kv_compact);
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
    runner
}

fn sim_logits(p: Parts) -> Vec<f32> {
    let mut sim = load(&write(p), PackBackend::CpuSim, false).unwrap();
    sim.eval_prompt_logits(&PROMPT).unwrap()
}

const PREFILL_LENGTHS: [usize; 8] = [3, 1, 5, 63, 64, 65, 69, 130];

fn prompt(len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| ((i * 29 + i / 7 + 3) % VOCAB) as u32)
        .collect()
}

fn assert_bits_eq(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "element {i}");
    }
}

fn assert_kv_eq(a: &GptOssPackRunner, b: &GptOssPackRunner) {
    for (a, b) in a.kv_caches.iter().zip(&b.kv_caches) {
        a.assert_same_contents(b);
    }
}

fn compare_prompt(
    plain: &mut GptOssPackRunner,
    batched: &mut GptOssPackRunner,
    prompt: &[u32],
    prepare: impl Fn(),
) {
    let len = prompt.len();
    let expected = plain.eval_prompt_logits(prompt).unwrap();
    assert!(expected.iter().any(|&x| x != 0.0));
    prepare();
    assert_bits_eq(&expected, &batched.eval_prompt_logits(prompt).unwrap());
    assert_kv_eq(plain, batched);

    prepare();
    let (last, _, _) = batched.eval_last_logits(prompt).unwrap();
    assert_bits_eq(&expected[(len - 1) * VOCAB..], &last);
    assert_kv_eq(plain, batched);

    let decode = |r: &mut GptOssPackRunner| r.step_token(17, len, true, &mut 0).unwrap().unwrap();
    assert_bits_eq(&decode(plain), &decode(batched));
    assert_kv_eq(plain, batched);

    let a = plain.generate_ids(prompt, 2, false).unwrap();
    prepare();
    let b = batched.generate_ids(prompt, 2, false).unwrap();
    assert_eq!(a.generated_ids, b.generated_ids);
    assert!(a.moe_prefill.is_none());
    let blocks = prompt.chunks(64).filter(|ids| ids.len() > 1).count();
    let chunks = (batched.prefill_rows > 1 && blocks > 0).then_some((blocks * LAYERS) as u64);
    assert_eq!(b.moe_prefill.map(|stats| stats.chunks), chunks);
    assert_eq!(
        a.dispatch.unwrap().decode.dispatches,
        b.dispatch.unwrap().decode.dispatches
    );
    assert_kv_eq(plain, batched);

    // Generation leaves the last selected token for the caller to feed back.
    let token = *a.generated_ids.last().unwrap() as usize;
    let pos = len + a.generated_ids.len() - 1;
    let continue_decode =
        |r: &mut GptOssPackRunner| r.step_token(token, pos, true, &mut 0).unwrap().unwrap();
    assert_bits_eq(&continue_decode(plain), &continue_decode(batched));
    assert_kv_eq(plain, batched);
}

fn prefill_options(backend: PackBackend) -> PackLlmOptions {
    PackLlmOptions {
        dispatch_stats: true,
        backend,
        max_seq_len: 132,
        kv_compact: true,
        ..PackLlmOptions::default()
    }
}

#[test]
fn chunked_prefill_matches_one_row_in_simulator() {
    let plain = write(parts());
    let batched = write_pack(parts(), PrefillPrograms::Complete);
    let opts = prefill_options(PackBackend::CpuSim);
    let mut plain = GptOssPackRunner::load(&plain.0, opts.clone()).unwrap();
    let mut batched = GptOssPackRunner::load(&batched.0, opts).unwrap();
    assert_eq!((plain.prefill_rows, batched.prefill_rows), (1, 64));
    for len in PREFILL_LENGTHS {
        compare_prompt(&mut plain, &mut batched, &prompt(len), || {});
    }
    let stats = batched.scratch.moe.prefill_stats;
    assert!(stats.calls_m4 > 0 && stats.calls_m8 > 0);
}

fn load_prefill_mock(pack: &TempPack, mock: &Arc<MockDevice>) -> GptOssPackRunner {
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
    let loaded = GptOssPackRunner::load(&pack.0, prefill_options(PackBackend::Mock));
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
    loaded.unwrap()
}

#[test]
fn chunked_prefill_matches_one_row_on_computing_mock() {
    compare_mock_prompts(H, INTER);
}

#[test]
fn chunked_prefill_matches_one_row_with_padded_expert_inputs() {
    compare_mock_prompts(480, 240);
}

fn compare_mock_prompts(hidden: usize, inter: usize) {
    let plain_pack = write(parts_with_dimensions(hidden, inter));
    let batched_pack = write_pack(
        parts_with_dimensions(hidden, inter),
        PrefillPrograms::Complete,
    );
    let plain_mock = Arc::new(MockDevice::with_strict_dma());
    plain_mock.set_compute_hook(weight_reading_gemm_hook());
    let mut plain = load_prefill_mock(&plain_pack, &plain_mock);
    let mock = Arc::new(MockDevice::with_strict_dma());
    let mut batched = load_prefill_mock(&batched_pack, &mock);
    assert_eq!((plain.prefill_rows, batched.prefill_rows), (1, 64));

    let dense_rows = Arc::new(Mutex::new(VecDeque::new()));
    let seen = Arc::new(Mutex::new(BTreeSet::new()));
    let pending = dense_rows.clone();
    let expert_calls = seen.clone();
    mock.set_compute_hook(weight_reading_gemm_hook_with_rows(
        move |rows, params| match rows {
            1 => 1,
            64 => pending.lock().unwrap().pop_front().expect("unexpected M64"),
            4 | 8 => {
                let valid = mock_prefill::expert_rows();
                expert_calls.lock().unwrap().insert((rows, params, valid));
                valid
            }
            _ => panic!("unexpected M{rows}"),
        },
    ));
    for len in PREFILL_LENGTHS {
        let prompt = prompt(len);
        compare_prompt(&mut plain, &mut batched, &prompt, || {
            let mut pending = dense_rows.lock().unwrap();
            assert!(pending.is_empty());
            pending.extend(
                prompt
                    .chunks(64)
                    .filter(|ids| ids.len() > 1)
                    .flat_map(|ids| std::iter::repeat_n(ids.len(), 2 * LAYERS)),
            );
        });
        assert!(dense_rows.lock().unwrap().is_empty());
    }
    let seen = seen.lock().unwrap();
    for width in [4, 8] {
        let params: BTreeSet<_> = seen
            .iter()
            .filter(|&&(m, _, _)| m == width)
            .map(|&(_, p, _)| p)
            .collect();
        assert!(
            params.len() > 2 * LAYERS,
            "M{width} must reach several experts"
        );
        assert!(
            seen.iter()
                .any(|&(m, _, valid)| m == width && valid < width)
        );
    }
}

#[test]
fn chunked_prefill_restores_single_frame_decode_programs() {
    let plain_pack = write(parts());
    let batched_pack = write_pack(parts(), PrefillPrograms::Complete);
    let plain_mock = Arc::new(MockDevice::with_strict_dma());
    plain_mock.set_compute_hook(weight_reading_gemm_hook());
    let mock = Arc::new(MockDevice::with_strict_dma());
    mock.set_compute_hook(weight_reading_gemm_hook_with_rows(|rows, _| match rows {
        1 | 64 => rows,
        4 | 8 => mock_prefill::expert_rows(),
        _ => panic!("unexpected M{rows}"),
    }));
    let (mut plain, mut batched) = with_program_limit(Some(0), || {
        (
            load_prefill_mock(&plain_pack, &plain_mock),
            load_prefill_mock(&batched_pack, &mock),
        )
    });
    assert_eq!((plain.prefill_rows, batched.prefill_rows), (1, 64));
    let assert_residents = |plain: &GptOssPackRunner, batched: &GptOssPackRunner| {
        for (a, b) in plain.layers.iter().zip(&batched.layers) {
            let expected = decode_residents(&a.moe);
            assert!(expected.iter().all(Option::is_some));
            assert_eq!(expected, decode_residents(&b.moe));
        }
    };
    for len in [64, 65] {
        let ids = prompt(len);
        let (expected, _, _) = plain.eval_last_logits(&ids).unwrap();
        let (actual, _, _) = batched.eval_last_logits(&ids).unwrap();
        assert_bits_eq(&expected, &actual);
        assert_kv_eq(&plain, &batched);
        assert_residents(&plain, &batched);
    }

    let ids = prompt(65);
    let a = plain.generate_ids(&ids, 3, false).unwrap();
    let b = batched.generate_ids(&ids, 3, false).unwrap();
    assert_eq!(a.generated_ids, b.generated_ids);
    assert_eq!(a.last_logits_top5, b.last_logits_top5);
    let a = a.dispatch.unwrap().decode;
    let b = b.dispatch.unwrap().decode;
    assert_eq!(a.dispatches, b.dispatches);
    assert!(a.expert_slot_uploads.is_some_and(|uploads| uploads > 0));
    assert_eq!(a.expert_slot_uploads, b.expert_slot_uploads);
    assert_kv_eq(&plain, &batched);
    assert_residents(&plain, &batched);
}

#[test]
fn chunked_prefill_dma_failure_blocks_later_dispatches() {
    let pack = write_pack(parts(), PrefillPrograms::Complete);
    let prompt = prompt(65);
    // Time out one transfer later each time, until the output projection's result is the one lost.
    for transfers in 1..16 {
        let mock = Arc::new(MockDevice::with_strict_dma());
        let mut runner = load_prefill_mock(&pack, &mock);
        assert_eq!(runner.prefill_rows, 64);
        let dispatches = || {
            let stats = mock.stats();
            stats.infer_count + stats.cq_infer_count
        };
        let before = dispatches();
        mock.timeout_dma_after(transfers);
        let error = runner.eval_last_logits(&prompt).unwrap_err().to_string();
        let after = dispatches();
        let error_again = runner.eval_last_logits(&prompt).unwrap_err().to_string();
        assert!(error_again.contains("runner poisoned"), "{error_again}");
        let error_step = runner
            .step_token(17, 0, true, &mut 0)
            .unwrap_err()
            .to_string();
        assert!(error_step.contains("runner poisoned"), "{error_step}");
        assert_eq!(dispatches(), after);
        if error.contains("layer_00_o_proj.n40") && error.contains("output DMA read failed") {
            assert_eq!(after - before, 2);
            return;
        }
    }
    panic!("no lost transfer reached the output projection");
}

#[test]
fn chunked_prefill_falls_back_when_a_layer_lacks_a_wide_projection() {
    let plain_pack = write(parts());
    let partial_pack = write_pack(parts(), PrefillPrograms::MissingOutput);
    let plain_mock = Arc::new(MockDevice::with_strict_dma());
    plain_mock.set_compute_hook(weight_reading_gemm_hook());
    let mock = Arc::new(MockDevice::with_strict_dma());
    mock.set_compute_hook(weight_reading_gemm_hook());
    let mut plain = load_prefill_mock(&plain_pack, &plain_mock);
    let mut partial = load_prefill_mock(&partial_pack, &mock);
    assert_eq!((plain.prefill_rows, partial.prefill_rows), (1, 1));
    assert!(partial.layers[0].o_proj.has_batched_variant_for(64));
    assert!(!partial.layers[1].o_proj.has_batched_variant_for(64));
    compare_prompt(&mut plain, &mut partial, &prompt(69), || {});
}

#[test]
fn chunked_prefill_falls_back_when_card_memory_is_short() {
    let plain_pack = write(parts());
    let batched_pack = write_pack(parts(), PrefillPrograms::Complete);
    let plain_mock = Arc::new(MockDevice::with_strict_dma());
    plain_mock.set_compute_hook(weight_reading_gemm_hook());
    let mut plain = load_prefill_mock(&plain_pack, &plain_mock);
    let mock = Arc::new(MockDevice::with_strict_dma());
    for bank in 0..u64::from(mock.fast_info().unwrap().unwrap().ddr_banks) {
        let free = 16 * 1024 * 1024;
        mock.alloc_ddr(
            NPU40_DRAM_BANK_SIZE - free,
            16,
            Some(NPU40_DRAM_BASE + bank * NPU40_DRAM_BANK_SIZE + free),
        )
        .unwrap();
    }
    let mut limited = load_prefill_mock(&batched_pack, &mock);
    assert_eq!((plain.prefill_rows, limited.prefill_rows), (1, 1));
    mock.set_compute_hook(weight_reading_gemm_hook());
    compare_prompt(&mut plain, &mut limited, &prompt(65), || {});
}

/// The whole model on a mock that computes from the relocated addresses gives the CPU simulator's
/// logits and tokens, with the blocking submit, completion polling and the compact KV cache.
#[test]
fn device_path_matches_cpu_sim() {
    let pack = write(parts());
    let mut sim = load(&pack, PackBackend::CpuSim, false).unwrap();
    assert_eq!(sim.arch_family(), ArchFamily::GptOss);
    let want = sim.eval_prompt_logits(&PROMPT).unwrap();
    assert!(want.iter().all(|v| v.is_finite()));
    let want_ids = sim.generate_ids(&PROMPT, 4, false).unwrap().generated_ids;

    for (poll, kv_compact) in [(false, false), (true, false), (false, true)] {
        let mock = Arc::new(MockDevice::new());
        mock.set_exec_model(Duration::from_micros(200), true);
        let mut runner = load_on(&mock, &pack, kv_compact).unwrap();
        mock.set_compute_hook(weight_reading_gemm_hook());
        runner.arena_mut().unwrap().set_done_poll(poll);
        assert_eq!(runner.eval_prompt_logits(&PROMPT).unwrap(), want);
        let (last, _, _) = runner.eval_last_logits(&PROMPT).unwrap();
        assert_eq!(last, want[(PROMPT.len() - 1) * VOCAB..]);
        let report = runner.generate_ids(&PROMPT, 4, false).unwrap();
        if !kv_compact {
            assert_eq!(report.generated_ids, want_ids);
        }
        // Per token: attention (2) and two experts of two projections (4) in both layers, and
        // `lm_head` (1).
        assert_eq!(report.dispatch.unwrap().decode.dispatches, 3 * 13);
        runner.shutdown().unwrap();
        drop(runner);
        assert_eq!(mock.active_ddr_allocations(), 0);
    }
}

/// A pack that cannot run, or that says something the runner would ignore, is refused before the
/// device sees any call.
#[test]
fn malformed_packs_are_refused_before_device_memory_is_allocated() {
    type Edit = fn(&mut Parts);
    fn without(p: &mut Parts, name: &str) {
        let n = p.entries.len();
        p.entries.retain(|e| e.name != name);
        assert_eq!(p.entries.len(), n - 1, "{name}");
    }
    fn extra(p: &mut Parts, name: &str) {
        p.entries.push(SynthEntry::tensor(name, vec![1], &[1.0]));
    }
    fn shorten(p: &mut Parts, name: &str) {
        let entry = p.entries.iter_mut().find(|e| e.name == name).unwrap();
        entry.data.truncate(8);
    }
    fn replace(p: &mut Parts, entry: SynthEntry) {
        let slot = p.entries.iter_mut().find(|e| e.name == entry.name).unwrap();
        *slot = entry;
    }
    let cases: &[(&str, Edit)] = &[
        ("layer_01_attn_sinks", |p| without(p, "layer_01_attn_sinks")),
        ("layer_00_qkv_bias", |p| without(p, "layer_00_qkv_bias")),
        ("layer_00_o_bias", |p| shorten(p, "layer_00_o_bias")),
        ("layer_01_moe_down_bias", |p| {
            without(p, "layer_01_moe_down_bias");
        }),
        ("layer_01_moe_gate_up_bias", |p| {
            shorten(p, "layer_01_moe_gate_up_bias");
        }),
        ("layer_01_moe_router_bias", |p| {
            without(p, "layer_01_moe_router_bias");
        }),
        ("layer_0_o_bias: this runtime", |p| {
            extra(p, "layer_0_o_bias")
        }),
        ("routed_scaling_factor 2", |p| {
            p.moe_meta[0]["routed_scaling_factor"] = json!(2.0);
        }),
        ("norm_topk_prob false", |p| {
            p.moe_meta[0]["norm_topk_prob"] = json!(false);
        }),
        ("rope_scaling must be an object", |p| {
            p.config["rope_scaling"] = Value::Null;
        }),
        ("layer_01_q_norm: this runtime", |p| {
            extra(p, "layer_01_q_norm")
        }),
        ("layer_02_o_bias: this runtime", |p| {
            extra(p, "layer_02_o_bias")
        }),
        ("layer_01_moe_up_bias: this runtime", |p| {
            extra(p, "layer_01_moe_up_bias");
        }),
        ("lm_head_bias: this runtime", |p| extra(p, "lm_head_bias")),
        ("is not supported for the model", |p| {
            p.moe_meta[1]["scoring"] = json!("sigmoid_with_bias_top_k");
        }),
        ("is not supported for the model", |p| {
            p.moe_meta[1]["activation"]["limit"] = json!(6.0);
        }),
        ("unknown variant `swiglu`", |p| {
            p.moe_meta[0]["activation"] = json!({"kind": "swiglu"});
        }),
        ("does not match the model config", |p| {
            p.moe_meta[0]["shared_intermediate_size"] = json!(INTER);
        }),
        ("layer type", |p| {
            p.config["layer_types"][1] = json!("chunked_attention");
        }),
        ("layer_types does not cover", |p| {
            p.config["layer_types"] = json!(["full_attention"]);
        }),
        ("sliding_window", |p| p.config["sliding_window"] = json!(0)),
        ("attention_bias", |p| {
            p.config["attention_bias"] = json!(false);
        }),
        ("unsupported rope_type", |p| {
            p.config["rope_scaling"]["rope_type"] = json!("longrope");
        }),
        ("partial_rotary_factor", |p| {
            p.config["partial_rotary_factor"] = json!(0.5f64);
        }),
        ("partial_rotary_factor", |p| {
            p.config["rope_scaling"]["partial_rotary_factor"] = json!(0.5f64);
        }),
        ("mrope_section", |p| {
            p.config["mrope_section"] = json!([16u32, 24u32, 24u32]);
        }),
        ("mrope_interleaved", |p| {
            p.config["rope_scaling"] = json!({"rope_type": "default", "mrope_interleaved": true});
        }),
        ("rope_theta", |p| {
            p.config["rope_scaling"]["rope_theta"] = json!(10_000u64);
        }),
        ("rope_theta", |p| {
            let mut rp = p.config["rope_scaling"].clone();
            rp["rope_theta"] = json!(10_000u64);
            p.config["rope_parameters"] = rp;
        }),
        ("does not match rope_scaling", |p| {
            let full = p.config["rope_scaling"].clone();
            p.config["rope_parameters"] = json!({
                "full_attention": full,
                "sliding_attention": {"rope_type": "default"},
            });
        }),
        ("truncate must be a boolean", |p| {
            p.config["rope_scaling"]["truncate"] = json!(0u64);
        }),
        ("truncate must be a boolean", |p| {
            p.config["rope_scaling"]["truncate"] = json!("false");
        }),
        ("swiglu_limit", |p| {
            p.config["swiglu_limit"] = json!(6.0f64);
        }),
        ("swiglu_alpha", |p| {
            p.config["swiglu_alpha"] = json!(1.5f64);
        }),
        ("eos_token_id", |p| {
            p.config["eos_token_id"] = json!(u64::from(u32::MAX) + 1u64);
        }),
        ("eos_token_id", |p| {
            p.config["eos_token_id"] = json!("511");
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "layer_00_moe_router_w",
                    vec![H as u64, EXPERTS as u64],
                    &wave(EXPERTS * H, 0.71f32, 0.1f32),
                ),
            );
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "layer_00_moe_gate_up_bias",
                    vec![(2usize * INTER) as u64, EXPERTS as u64],
                    &wave(EXPERTS * 2usize * INTER, 0.81f32, 0.6f32),
                ),
            );
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "layer_00_moe_down_bias",
                    vec![H as u64, EXPERTS as u64],
                    &wave(EXPERTS * H, 0.91f32, 0.4f32),
                ),
            );
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "embed_tokens",
                    vec![(VOCAB * H) as u64],
                    &wave(VOCAB * H, 0.013f32, 0.5f32),
                ),
            );
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "layer_00_attn_sinks",
                    vec![2u64, 2u64],
                    &[1.5f32, -0.5f32, 0.75f32, 2.5f32],
                ),
            );
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "layer_00_moe_gate_up_g0_out_scales",
                    vec![2u64, 3u64],
                    &[0.16f32; EXPERTS],
                ),
            );
        }),
        ("expected a host tensor", |p| {
            replace(
                p,
                SynthEntry::config_json("layer_00_o_bias", &json!([0u32])),
            );
        }),
        ("extra.json: this runtime", |p| {
            p.entries
                .push(SynthEntry::config_json("extra.json", &json!({})));
        }),
        ("layer_00_o_bias_s0: this runtime", |p| {
            extra(p, "layer_00_o_bias_s0");
        }),
        ("layer_00_o_proj_s0.n40: this runtime", |p| {
            p.entries
                .push(gemm("layer_00_o_proj_s0.n40", HEADS * HEAD_DIM, H, 20usize));
        }),
        ("embed_tokens_scales: this runtime", |p| {
            p.entries.push(SynthEntry::tensor(
                "embed_tokens_scales",
                vec![VOCAB as u64],
                &[1.0f32; VOCAB],
            ));
        }),
    ];
    for (want, edit) in cases {
        let mut p = parts();
        edit(&mut p);
        let mock = Arc::new(MockDevice::new());
        let err = load_on(&mock, &write(p), false)
            .err()
            .unwrap_or_else(|| panic!("{want}: accepted"))
            .to_string();
        assert!(err.contains(want), "want {want:?}, got {err:?}");
        let stats = mock.stats();
        assert_eq!((stats.ddr_alloc_count, stats.dma_writes), (0, 0), "{want}");
    }
}

/// What the model's own template gives for one user message.
#[test]
fn chat_prompt_follows_the_model_template() {
    assert_eq!(
        ChatTemplate::Harmony.render("Hi", None, Some("2026-12-24")),
        "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n\
         Knowledge cutoff: 2024-06\nCurrent date: 2026-12-24\n\nReasoning: medium\n\n\
         # Valid channels: analysis, commentary, final. Channel must be included for every \
         message.<|end|><|start|>user<|message|>Hi<|end|><|start|>assistant"
    );
    let today = ChatTemplate::Harmony.render("Hi", None, None);
    let date = today.split("Current date: ").nth(1).unwrap();
    let date = date.split('\n').next().unwrap();
    let digits: Vec<bool> = date.bytes().map(|b| b.is_ascii_digit()).collect();
    assert_eq!(
        (date.len(), digits[4], digits[7]),
        (10, false, false),
        "{date}"
    );
}

#[test]
fn valid_config_extensions_and_chat_date_work_on_runner() {
    let mut p = parts();
    p.config["swiglu_limit"] = json!(7.0f64);
    p.config["swiglu_alpha"] = json!(1.702f64);
    p.config["partial_rotary_factor"] = json!(1.0f64);
    p.config["rope_scaling"]["rope_theta"] = json!(150_000u64);
    p.config["rope_scaling"]["partial_rotary_factor"] = json!(1.0f64);
    p.config["rope_parameters"] = p.config["rope_scaling"].clone();
    p.config["eos_token_id"] = json!([510u32, 511u32]);
    let embed = p
        .entries
        .iter_mut()
        .find(|e| e.name == "embed_tokens")
        .unwrap();
    *embed = SynthEntry::raw_tensor(
        "embed_tokens",
        HostTensorDtype::Q8,
        vec![VOCAB as u64, H as u64],
        vec![0u8; VOCAB * H],
    );
    p.entries.push(SynthEntry::tensor(
        "embed_tokens_scales",
        vec![VOCAB as u64],
        &[1.0f32; VOCAB],
    ));
    p.entries.push(SynthEntry::config_json(
        "generation_config.json",
        &json!({"eos_token_id": [511u32, 512u32]}),
    ));

    let runner = load(&write(p), PackBackend::CpuSim, false).unwrap();
    assert_eq!(runner.eos_token_ids(), &[510u32, 511u32, 512u32]);
    assert!(runner.uses_dated_chat_template());
    let default_date = runner.default_chat_date().unwrap();
    assert_eq!(default_date.len(), 10usize);
    assert_eq!(
        runner.format_chat_prompt_with_date("Hi", None, Some("2026-12-24")),
        ChatTemplate::Harmony.render("Hi", None, Some("2026-12-24"))
    );
    assert_eq!(
        runner.format_chat_prompt_with_date("Hi", None, Some(&default_date)),
        ChatTemplate::Harmony.render("Hi", None, Some(&default_date))
    );
    assert!(
        runner
            .format_chat_prompt("Hi", None)
            .contains(&format!("Current date: {default_date}"))
    );
}

/// Every 32nd logit of each prompt token, from `GptOssForCausalLM` of Transformers 5.27.1 in FP32
/// with the weights of [`parts`], the rotation folded back into them.
#[rustfmt::skip]
const REFERENCE: [[f32; 16]; PROMPT.len()] = [
    [0.55201, 0.46019, 0.40695, -0.07441, 0.30410, -0.28473, 1.10748, -0.02768, 0.91017, -0.39744, 0.22031, -1.04248, 1.69958, -0.08746, -0.75951, 0.25674],
    [0.31374, -1.63701, -0.64196, -0.78020, -0.43317, 1.02014, 1.15320, -1.21098, 1.08849, -1.05841, -0.53218, -0.37590, 0.68456, -1.26666, 1.25500, -1.03698],
    [-0.71535, 1.18122, -0.00741, -0.59240, 0.05453, -0.59198, 0.32725, -0.79980, 1.42463, -1.21658, -0.36653, 0.30955, -1.56534, 0.52481, 0.44074, -0.08061],
    [-0.78761, 0.95652, -0.13445, -0.65338, -0.32085, -1.43239, 0.26798, 0.69814, 0.31472, 0.40942, -0.99787, -0.44288, -0.87826, -0.25990, 1.40183, -0.43367],
    [0.28415, -0.45237, -0.40544, -1.07096, -0.52071, 0.50213, 1.91748, 0.31757, -0.29573, 0.49992, -1.84818, 0.17130, -2.03382, -1.90460, 0.00809, -1.10959],
];

/// The host math against another implementation: norms, rotation, RoPE, the window and the sinks
/// of attention, every bias, the router and the activation. The device path runs the same host
/// code as the CPU simulator, so comparing those two cannot find an error there.
#[test]
fn logits_match_transformers() {
    let got = sim_logits(parts());
    let worst = (0..PROMPT.len() * 16)
        .map(|j| (got[j / 16 * VOCAB + j % 16 * 32] - REFERENCE[j / 16][j % 16]).abs())
        .fold(0.0f32, f32::max);
    // The outputs of these projections keep about 10 bits. Hugging Face's model moves by up to
    // 0.03 with that rounding, and by more than 1 without any one part of the list above.
    assert!(worst < 0.03, "largest difference {worst}");
}

#[test]
fn refuses_expert_budget_mib() {
    let pack = write(parts());
    let opts = PackLlmOptions {
        max_seq_len: 16usize,
        backend: PackBackend::CpuSim,
        expert_budget_mib: Some(64u64),
        ..PackLlmOptions::default()
    };
    let Err(err) = PackLlmRunner::load(&pack.0, opts) else {
        panic!("GptOss must refuse --expert-budget-mib");
    };
    assert!(err.to_string().contains("--expert-budget-mib"), "{err}");
}
