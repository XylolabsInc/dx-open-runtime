// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::collections::{BTreeSet, VecDeque};
use std::sync::Mutex;
use std::time::Duration;

use npu40_ioctl::{NPU40_DRAM_BANK_SIZE, MockDevice};
use npu40_n40::NPU40_DRAM_BASE;
use serde_json::json;

use super::*;
use crate::archive::{FEATURE_BATCHED_GEMM_V1, FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL};
use crate::moe_dispatch::with_program_limit;
use crate::pack_llm::tests::{
    add_synthetic_gemm_rows, dma_jobs_before_batched_output, weight_reading_gemm_hook,
    weight_reading_gemm_hook_with_rows,
};
use crate::pack_llm::{
    PackLlmRunner, TEST_MOCK_DEVICE, mock_prefill, text_arena_requirements, trace_pack_placement,
};
use crate::pack_minicpm5::tests::{
    EXPERTS, H, HADAMARD, HEAD_DIM, INTER, PROMPT, VOCAB, expert_bank, gemm,
};
use crate::pack_qwen::tests::{SynthEntry, TempPack, write_synthetic_pack_full};

const LAYERS: usize = 2usize;
const HEADS: usize = 4usize;
const KV_HEADS: usize = 2usize;
const Q_DIM: usize = HEADS * HEAD_DIM;
const KV_DIM: usize = KV_HEADS * HEAD_DIM;
const QKV_PROJ_DIM: usize = Q_DIM + 2usize * KV_DIM;

struct Parts {
    config: Value,
    moe_meta: Vec<Value>,
    entries: Vec<SynthEntry>,
}

fn wave(len: usize, f: f32, scale: f32) -> Vec<f32> {
    (0usize..len)
        .map(|i| (i as f32 * f).sin() * scale)
        .collect()
}

fn norm_weights(len: usize, f: f32) -> Vec<f32> {
    (0usize..len)
        .map(|i| 1.0f32 + (i as f32 * f).sin() * 0.15f32)
        .collect()
}

/// Two MoE layers (6 experts, top-2, `softmax_top_k` with `norm_topk_prob = true`, no shared
/// expert, no biases), full GQA attention with per-head `q_norm` and `k_norm`.
fn parts() -> Parts {
    let config = json!({
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "hidden_act": "silu",
        "attention_bias": false,
        "tie_word_embeddings": false,
        "hidden_size": H,
        "intermediate_size": 1024usize,
        "moe_intermediate_size": INTER,
        "num_hidden_layers": LAYERS,
        "decoder_sparse_step": 1usize,
        "mlp_only_layers": [],
        "num_experts": EXPERTS,
        "num_experts_per_tok": 2usize,
        "norm_topk_prob": true,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6f64,
        "rope_theta": 1_000_000.0f64,
        "rope_scaling": null,
        "sliding_window": null,
        "use_sliding_window": false,
        "max_window_layers": LAYERS,
        "bos_token_id": 510u32,
        "eos_token_id": 511u32,
    });

    let h = H as u64;
    let e = EXPERTS as u64;
    let hd = HEAD_DIM as u64;
    let mut entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![VOCAB as u64, h],
            &wave(VOCAB * H, 0.013f32, 0.5f32),
        ),
        SynthEntry::tensor("final_norm", vec![h], &[1.0f32; H]),
        gemm("lm_head.n40", H, VOCAB, 1usize),
    ];
    let mut moe_meta = Vec::new();
    for l in 0usize..LAYERS {
        let name = |s: &str| format!("layer_{l:02}_{s}");
        let f = 0.31f32 + l as f32 * 0.2f32;
        let (up_bank, up) = expert_bank(l, "gate_up", H, 2usize * INTER, 100usize + 50usize * l);
        let (down_bank, down) = expert_bank(l, "down", INTER, H, 200usize + 50usize * l);
        entries.extend([
            SynthEntry::tensor(name("input_layernorm"), vec![h], &[1.0f32; H]),
            SynthEntry::tensor(name("post_attention_layernorm"), vec![h], &[1.0f32; H]),
            SynthEntry::tensor(name("q_norm"), vec![hd], &norm_weights(HEAD_DIM, f)),
            SynthEntry::tensor(
                name("k_norm"),
                vec![hd],
                &norm_weights(HEAD_DIM, f + 0.1f32),
            ),
            gemm(&name("qkv_proj.n40"), H, QKV_PROJ_DIM, 10usize + l),
            gemm(&name("o_proj.n40"), Q_DIM, H, 20usize + l),
            SynthEntry::tensor(
                name("moe_router_w"),
                vec![e, h],
                &wave(EXPERTS * H, f + 0.4f32, 0.1f32),
            ),
        ]);
        entries.extend(up);
        entries.extend(down);
        moe_meta.push(json!({
            "version": 1u32,
            "num_experts": EXPERTS,
            "top_k": 2usize,
            "moe_intermediate_size": INTER,
            "shared_intermediate_size": 0usize,
            "routed_scaling_factor": 1.0f64,
            "norm_topk_prob": true,
            "scoring": "softmax_top_k",
            "activation": {"kind": "swiglu"},
            "up_bank": up_bank,
            "down_bank": down_bank,
        }));
    }
    Parts {
        config,
        moe_meta,
        entries,
    }
}

fn write(p: Parts) -> TempPack {
    write_with_variants(p, false)
}

fn write_with_variants(mut p: Parts, wide: bool) -> TempPack {
    let mut features = vec![FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1];
    if wide {
        features.push(FEATURE_VARIANT_IO_V1);
    }
    for (l, meta) in p.moe_meta.iter().enumerate() {
        let name = format!("layer_{l:02}_moe_meta.json");
        p.entries.push(SynthEntry::config_json(&name, meta));
    }
    write_synthetic_pack_full(
        ArchFamily::Qwen3MoE,
        p.config,
        true,
        Some(&SynthEntry::tensor(
            "hadamard_max_block",
            vec![1u64],
            &[HADAMARD as f32],
        )),
        &p.entries,
        &features,
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    )
}

fn load(pack: &TempPack, backend: PackBackend, kv_compact: bool) -> Result<PackLlmRunner> {
    let opts = PackLlmOptions {
        max_seq_len: 16usize,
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

/// Checks load, prompt vs step-by-step decoding, CpuSim vs Mock parity (blocking submit,
/// completion polling, `--kv-compact`), arena sizing, and placement tracing.
#[test]
fn device_path_matches_cpu_sim_and_step_by_step() {
    let pack = write(parts());
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let (arena_in, arena_out) = text_arena_requirements(&reader).unwrap();
    assert!(arena_in >= H * 2usize);
    assert!(arena_out >= VOCAB * 2usize);
    let trace = trace_pack_placement(&pack.0, 4usize).unwrap();
    let arena = trace.arena.unwrap();
    assert_eq!((arena.max_in, arena.max_out), (arena_in, arena_out));
    assert!(
        trace
            .loads
            .iter()
            .any(|p| p.base_name == "layer_00_qkv_proj")
    );

    let mut sim = load(&pack, PackBackend::CpuSim, false).unwrap();
    assert_eq!(sim.arch_family(), ArchFamily::Qwen3MoE);
    assert_eq!(sim.bos_token_id(), Some(510u32));
    assert_eq!(sim.eos_token_ids(), &[511u32]);
    let want = sim.eval_prompt_logits(&PROMPT).unwrap();
    assert_eq!(want.len(), PROMPT.len() * VOCAB);
    assert!(want.iter().all(|v| v.is_finite()));
    assert_ne!(want[..VOCAB], want[VOCAB..2usize * VOCAB]);
    let want_ids = sim
        .generate_ids(&PROMPT, 4usize, false)
        .unwrap()
        .generated_ids;

    // Step-by-step decoding via `step_token` matches `eval_prompt_logits` bit for bit.
    let mut direct = Qwen3MoEPackRunner::load(
        &pack.0,
        PackLlmOptions {
            max_seq_len: 16usize,
            backend: PackBackend::CpuSim,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    let mut step_logits = Vec::with_capacity(PROMPT.len() * VOCAB);
    let mut npu_ns = 0u64;
    for (pos, &tid) in PROMPT.iter().enumerate() {
        let row = direct
            .step_token(tid as usize, pos, true, &mut npu_ns)
            .unwrap()
            .unwrap();
        step_logits.extend_from_slice(&row);
    }
    assert_eq!(step_logits, want);

    for (poll, kv_compact) in [(false, false), (true, false), (false, true)] {
        let mock = Arc::new(MockDevice::new());
        mock.set_exec_model(Duration::from_micros(200u64), true);
        let mut runner = load_on(&mock, &pack, kv_compact).unwrap();
        assert!(runner.ddr_allocated_bytes() > 0u64);
        mock.set_compute_hook(weight_reading_gemm_hook());
        runner.arena_mut().unwrap().set_done_poll(poll);
        assert_eq!(runner.eval_prompt_logits(&PROMPT).unwrap(), want);
        let (last, _, _) = runner.eval_last_logits(&PROMPT).unwrap();
        assert_eq!(last, want[(PROMPT.len() - 1usize) * VOCAB..]);
        let report = runner.generate_ids(&PROMPT, 4usize, false).unwrap();
        if !kv_compact {
            assert_eq!(report.generated_ids, want_ids);
        }
        // Per token: 2 layers * (2 attn + 4 routed experts) + `lm_head` = 13 dispatches;
        // 3 decode steps after prefill.
        let decode = report.dispatch.unwrap().decode;
        assert_eq!(decode.dispatches, 3u64 * 13u64);
        if poll {
            assert_eq!(decode.done_polls, Some(3u64 * 13u64));
            assert_eq!(decode.done_poll_fallbacks, Some(0u64));
        }
        runner.shutdown().unwrap();
        drop(runner);
        assert_eq!(mock.active_ddr_allocations(), 0usize);
    }
}

/// Missing, extra, and wrongly shaped entries or unsupported config fields are refused before any
/// device memory is allocated.
#[test]
fn malformed_packs_are_refused_before_device_memory_is_allocated() {
    type Edit = fn(&mut Parts);
    fn without(p: &mut Parts, name: &str) {
        let n = p.entries.len();
        p.entries.retain(|e| e.name != name);
        assert_eq!(p.entries.len(), n - 1usize, "{name}");
    }
    fn extra(p: &mut Parts, name: &str) {
        p.entries
            .push(SynthEntry::tensor(name, vec![1u64], &[1.0f32]));
    }
    fn replace(p: &mut Parts, entry: SynthEntry) {
        let slot = p.entries.iter_mut().find(|e| e.name == entry.name).unwrap();
        *slot = entry;
    }

    let cases: &[(&str, Edit)] = &[
        ("layer_00_qkv_proj", |p| without(p, "layer_00_qkv_proj.n40")),
        ("layer_00_o_proj", |p| without(p, "layer_00_o_proj.n40")),
        ("layer_00_q_norm", |p| without(p, "layer_00_q_norm")),
        ("layer_00_k_norm", |p| without(p, "layer_00_k_norm")),
        ("layer_00_input_layernorm", |p| {
            without(p, "layer_00_input_layernorm")
        }),
        ("layer_00_post_attention_layernorm", |p| {
            without(p, "layer_00_post_attention_layernorm")
        }),
        ("layer_00_moe_router_w", |p| {
            without(p, "layer_00_moe_router_w")
        }),
        ("final_norm", |p| without(p, "final_norm")),
        ("lm_head", |p| without(p, "lm_head.n40")),
        ("layer_00_moe_router_bias: this runtime", |p| {
            p.entries.push(SynthEntry::tensor(
                "layer_00_moe_router_bias",
                vec![EXPERTS as u64],
                &[0.0f32; EXPERTS],
            ));
        }),
        ("layer_00_moe_gate_up_bias: this runtime", |p| {
            p.entries.push(SynthEntry::tensor(
                "layer_00_moe_gate_up_bias",
                vec![EXPERTS as u64, (2usize * INTER) as u64],
                &[0.0f32; EXPERTS * 2usize * INTER],
            ));
        }),
        ("layer_00_qkv_bias: this runtime", |p| {
            p.entries.push(SynthEntry::tensor(
                "layer_00_qkv_bias",
                vec![QKV_PROJ_DIM as u64],
                &[0.0f32; QKV_PROJ_DIM],
            ));
        }),
        ("layer_00_shared_gate_up_proj: this runtime", |p| {
            p.entries.push(gemm(
                "layer_00_shared_gate_up_proj.n40",
                H,
                2usize * INTER,
                9usize,
            ));
        }),
        ("layer_02_input_layernorm: this runtime", |p| {
            extra(p, "layer_02_input_layernorm")
        }),
        ("embed_tokens_scales: this runtime", |p| {
            p.entries.push(SynthEntry::tensor(
                "embed_tokens_scales",
                vec![VOCAB as u64],
                &[1.0f32; VOCAB],
            ));
        }),
        ("extra.json: this runtime", |p| {
            p.entries
                .push(SynthEntry::config_json("extra.json", &json!({})));
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor("layer_00_q_norm", vec![H as u64], &[1.0f32; H]),
            );
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "layer_00_k_norm",
                    vec![(HEAD_DIM + 2usize) as u64],
                    &[1.0f32; HEAD_DIM + 2usize],
                ),
            );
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
                    "embed_tokens",
                    vec![(VOCAB * H) as u64],
                    &wave(VOCAB * H, 0.013f32, 0.5f32),
                ),
            );
        }),
        ("expected a host tensor", |p| {
            replace(
                p,
                SynthEntry::config_json("layer_00_q_norm", &json!([1u32])),
            );
        }),
        ("model_type", |p| {
            p.config["model_type"] = json!("qwen3");
        }),
        ("mlp_only_layers", |p| {
            p.config["mlp_only_layers"] = json!([0usize]);
        }),
        ("decoder_sparse_step", |p| {
            p.config["decoder_sparse_step"] = json!(2usize);
        }),
        ("sliding_window is not supported", |p| {
            p.config["sliding_window"] = json!(128usize);
        }),
        ("use_sliding_window", |p| {
            p.config["use_sliding_window"] = json!(true);
        }),
        ("rope_scaling is not supported", |p| {
            p.config["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0f64});
        }),
        ("attention_bias", |p| {
            p.config["attention_bias"] = json!(true);
        }),
        ("norm_topk_prob", |p| {
            p.config["norm_topk_prob"] = json!(false);
        }),
        ("tie_word_embeddings", |p| {
            p.config["tie_word_embeddings"] = json!(true);
        }),
        ("hidden_act", |p| {
            p.config["hidden_act"] = json!("gelu");
        }),
        ("routed_scaling_factor", |p| {
            p.moe_meta[0usize]["routed_scaling_factor"] = json!(1.8f64);
        }),
        ("norm_topk_prob", |p| {
            p.moe_meta[0usize]["norm_topk_prob"] = json!(false);
        }),
        ("does not match the model config", |p| {
            p.moe_meta[0usize]["shared_intermediate_size"] = json!(INTER);
        }),
    ];

    for (want, edit) in cases {
        let mut p = parts();
        edit(&mut p);
        let mock = Arc::new(MockDevice::new());
        let Err(err) = load_on(&mock, &write(p), false) else {
            panic!("expected failure containing {want:?}");
        };
        let msg = err.to_string();
        assert!(msg.contains(want), "want {want:?}, got {msg:?}");
        let stats = mock.stats();
        assert_eq!(
            (stats.ddr_alloc_count, stats.dma_writes),
            (0u64, 0u64),
            "{want}"
        );
    }
}

/// Checks Q8 embeddings with scales, EOS merging from `config.json` + `generation_config.json`,
/// and `rope_theta` differences (base vs Coder).
#[test]
fn q8_embed_eos_merge_and_coder_rope_theta() {
    let mut p = parts();
    p.config["eos_token_id"] = json!(151_645u32);
    let embed = p
        .entries
        .iter_mut()
        .find(|e| e.name == "embed_tokens")
        .unwrap();
    *embed = SynthEntry::raw_tensor(
        "embed_tokens",
        HostTensorDtype::Q8,
        vec![VOCAB as u64, H as u64],
        vec![1u8; VOCAB * H],
    );
    p.entries.push(SynthEntry::tensor(
        "embed_tokens_scales",
        vec![VOCAB as u64],
        &[0.1f32; VOCAB],
    ));
    p.entries.push(SynthEntry::config_json(
        "generation_config.json",
        &json!({"eos_token_id": [151_645u32, 151_643u32]}),
    ));

    let mut q8_runner = load(&write(p), PackBackend::CpuSim, false).unwrap();
    assert_eq!(q8_runner.eos_token_ids(), &[151_645u32, 151_643u32]);
    let q8_logits = q8_runner.eval_prompt_logits(&PROMPT).unwrap();
    assert!(q8_logits.iter().all(|v| v.is_finite()));

    let mut base_runner = load(&write(parts()), PackBackend::CpuSim, false).unwrap();
    let base_logits = base_runner.eval_prompt_logits(&PROMPT).unwrap();
    let mut coder_parts = parts();
    coder_parts.config["rope_theta"] = json!(10_000_000.0f64);
    let mut coder_runner = load(&write(coder_parts), PackBackend::CpuSim, false).unwrap();
    let coder_logits = coder_runner.eval_prompt_logits(&PROMPT).unwrap();
    assert_eq!(base_logits[..VOCAB], coder_logits[..VOCAB]);
    assert_ne!(base_logits[VOCAB..], coder_logits[VOCAB..]);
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
        panic!("Qwen3MoE must refuse --expert-budget-mib");
    };
    assert!(err.to_string().contains("--expert-budget-mib"), "{err}");
}

fn write_prefill_pack(wide: bool, omit_output: bool) -> TempPack {
    let mut p = parts();
    p.entries.push(SynthEntry::tensor(
        "layer_00_o_in_smooth_inv",
        vec![Q_DIM as u64],
        &norm_weights(Q_DIM, 0.7),
    ));
    if wide {
        for entry in &mut p.entries {
            if entry.name.ends_with("_tmpl.n40") {
                entry.data = add_synthetic_gemm_rows(&entry.data, &[4, 8]);
            } else if entry.name.starts_with("layer_")
                && entry.name.ends_with("_proj.n40")
                && !(omit_output && entry.name == "layer_01_o_proj.n40")
            {
                entry.data = add_synthetic_gemm_rows(&entry.data, &[64]);
            }
        }
    }
    write_with_variants(p, wide)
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

fn assert_kv_eq(a: &Qwen3MoEPackRunner, b: &Qwen3MoEPackRunner) {
    for (a, b) in a.kv_caches.iter().zip(&b.kv_caches) {
        a.assert_same_contents(b);
    }
}

fn compare_prompt(
    plain: &mut Qwen3MoEPackRunner,
    batched: &mut Qwen3MoEPackRunner,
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

    let decode = |r: &mut Qwen3MoEPackRunner| r.step_token(17, len, true, &mut 0).unwrap().unwrap();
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
    let a_dispatch = a.dispatch.unwrap();
    let b_dispatch = b.dispatch.unwrap();
    assert_eq!(a_dispatch.decode.dispatches, b_dispatch.decode.dispatches);
    assert_eq!(
        a_dispatch.decode.expert_slot_uploads,
        b_dispatch.decode.expert_slot_uploads
    );
    if chunks.is_none() {
        assert_eq!(a_dispatch.prefill.dispatches, b_dispatch.prefill.dispatches);
    }
    assert_kv_eq(plain, batched);

    // Generation leaves the last selected token for the caller to feed back.
    let token = *a.generated_ids.last().unwrap() as usize;
    let pos = len + a.generated_ids.len() - 1;
    let continue_decode =
        |r: &mut Qwen3MoEPackRunner| r.step_token(token, pos, true, &mut 0).unwrap().unwrap();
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
    let plain = write_prefill_pack(false, false);
    let batched = write_prefill_pack(true, false);
    let opts = prefill_options(PackBackend::CpuSim);
    let mut plain = Qwen3MoEPackRunner::load(&plain.0, opts.clone()).unwrap();
    let mut batched = Qwen3MoEPackRunner::load(&batched.0, opts).unwrap();
    assert_eq!((plain.prefill_rows, batched.prefill_rows), (1, 64));
    for len in PREFILL_LENGTHS {
        compare_prompt(&mut plain, &mut batched, &prompt(len), || {});
    }
    let stats = batched.scratch.moe.prefill_stats;
    assert!(stats.calls_m4 > 0 && stats.calls_m8 > 0);
}

fn load_prefill_mock(pack: &TempPack, mock: &Arc<MockDevice>) -> Qwen3MoEPackRunner {
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
    let loaded = Qwen3MoEPackRunner::load(&pack.0, prefill_options(PackBackend::Mock));
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
    loaded.unwrap()
}

#[test]
fn chunked_prefill_matches_one_row_on_computing_mock() {
    let plain_pack = write_prefill_pack(false, false);
    let batched_pack = write_prefill_pack(true, false);
    let plain_mock = Arc::new(MockDevice::with_strict_dma());
    plain_mock.set_compute_hook(weight_reading_gemm_hook());
    let mock = Arc::new(MockDevice::with_strict_dma());
    let (mut plain, mut batched) = with_program_limit(Some(0), || {
        (
            load_prefill_mock(&plain_pack, &plain_mock),
            load_prefill_mock(&batched_pack, &mock),
        )
    });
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
fn chunked_prefill_dma_failure_blocks_later_dispatches() {
    let pack = write_prefill_pack(true, false);
    let mock = Arc::new(MockDevice::with_strict_dma());
    let mut runner = load_prefill_mock(&pack, &mock);
    assert_eq!(runner.prefill_rows, 64);
    let layer = &runner.layers[0];
    let jobs = dma_jobs_before_batched_output(
        &[&layer.qkv_proj, &layer.o_proj],
        &mock,
        runner.io.as_mut().unwrap(),
        64,
    );
    let dispatches = || {
        let stats = mock.stats();
        stats.infer_count + stats.cq_infer_count
    };
    let before = dispatches();
    // Let QKV finish and the output projection submit, then time out reading its output.
    mock.timeout_dma_after(jobs);
    let prompt = prompt(65);
    let error = runner.eval_last_logits(&prompt).unwrap_err().to_string();
    assert!(
        error.contains("layer_00_o_proj.n40") && error.contains("output DMA read failed"),
        "{error}"
    );
    let after = dispatches();
    assert_eq!(after - before, 2);
    let error = runner.eval_last_logits(&prompt).unwrap_err().to_string();
    assert!(error.contains("runner poisoned"), "{error}");
    assert_eq!(dispatches(), after);
    let error = runner
        .step_token(17, 0, true, &mut 0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("runner poisoned"), "{error}");
    assert_eq!(dispatches(), after);
}

#[test]
fn chunked_prefill_falls_back_when_a_layer_lacks_a_wide_projection() {
    let plain_pack = write_prefill_pack(false, false);
    let partial_pack = write_prefill_pack(true, true);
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
    let plain_pack = write_prefill_pack(false, false);
    let batched_pack = write_prefill_pack(true, false);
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
