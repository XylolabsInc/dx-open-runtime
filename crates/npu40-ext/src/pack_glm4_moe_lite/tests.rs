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
use crate::pack_minicpm5::tests::{EXPERTS, H, HADAMARD, INTER, PROMPT, VOCAB, expert_bank, gemm};
use crate::pack_qwen::tests::{SynthEntry, TempPack, write_synthetic_pack_full};

const LAYERS: usize = 2usize;
const HEADS: usize = 4usize;
const Q_LORA_RANK: usize = 256usize;
const KV_LORA_RANK: usize = 192usize;
const QK_NOPE: usize = 64usize;
const QK_ROPE: usize = 64usize;
const QK_HEAD: usize = QK_NOPE + QK_ROPE;
const V_HEAD: usize = 64usize;
const QKV_A_DIM: usize = Q_LORA_RANK + KV_LORA_RANK + QK_ROPE;
const Q_B_DIM: usize = HEADS * QK_HEAD;
const KV_B_DIM: usize = HEADS * (QK_NOPE + V_HEAD);
const ATTN_OUT_DIM: usize = HEADS * V_HEAD;

struct Parts {
    config: Value,
    moe_meta: Value,
    entries: Vec<SynthEntry>,
}

fn wave(len: usize, f: f32, scale: f32) -> Vec<f32> {
    (0usize..len)
        .map(|i| (i as f32 * f).sin() * scale)
        .collect()
}

/// Two layers: layer 0 dense SwiGLU, layer 1 MoE (6 experts, top-2, 1 shared expert,
/// `routed_scaling_factor = 1.8`, sigmoid-with-bias routing), MLA attention on both.
fn parts() -> Parts {
    let config = json!({
        "architectures": ["Glm4MoeLiteForCausalLM"],
        "model_type": "glm4_moe_lite",
        "hidden_act": "silu",
        "attention_bias": false,
        "tie_word_embeddings": false,
        "hidden_size": H,
        "intermediate_size": INTER,
        "moe_intermediate_size": INTER,
        "num_hidden_layers": LAYERS,
        "first_k_dense_replace": 1usize,
        "num_nextn_predict_layers": 1usize,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": 2usize,
        "n_shared_experts": 1usize,
        "n_group": 1usize,
        "topk_group": 1usize,
        "topk_method": "noaux_tc",
        "routed_scaling_factor": 1.8f64,
        "norm_topk_prob": true,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "q_lora_rank": Q_LORA_RANK,
        "kv_lora_rank": KV_LORA_RANK,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-5f64,
        "rope_theta": 1_000_000.0f64,
        "rope_scaling": null,
        "partial_rotary_factor": 1.0f64,
        "eos_token_id": [509u32, 510u32, 511u32],
    });
    let (up_bank, up) = expert_bank(1usize, "gate_up", H, 2usize * INTER, 100usize);
    let (down_bank, down) = expert_bank(1usize, "down", INTER, H, 200usize);
    let moe_meta = json!({
        "version": 1u32,
        "num_experts": EXPERTS,
        "top_k": 2usize,
        "moe_intermediate_size": INTER,
        "shared_intermediate_size": INTER,
        "routed_scaling_factor": 1.8f64,
        "norm_topk_prob": true,
        "scoring": "sigmoid_with_bias_top_k",
        "activation": {"kind": "swiglu"},
        "up_bank": up_bank,
        "down_bank": down_bank,
    });

    let h = H as u64;
    let e = EXPERTS as u64;
    let mut entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![VOCAB as u64, h],
            &wave(VOCAB * H, 0.013f32, 0.5f32),
        ),
        SynthEntry::tensor("final_norm", vec![h], &[1.0f32; H]),
        gemm("lm_head.n40", H, VOCAB, 1usize),
        gemm("layer_00_gate_up_proj.n40", H, 2usize * INTER, 2usize),
        gemm("layer_00_down_proj.n40", INTER, H, 3usize),
        SynthEntry::tensor(
            "layer_01_moe_router_w",
            vec![e, h],
            &wave(EXPERTS * H, 0.71f32, 0.1f32),
        ),
        SynthEntry::tensor(
            "layer_01_moe_router_bias",
            vec![e],
            &[0.02f32, -0.03f32, 0.01f32, 0.0f32, -0.01f32, 0.03f32],
        ),
        gemm(
            "layer_01_shared_gate_up_proj.n40",
            H,
            2usize * INTER,
            4usize,
        ),
        gemm("layer_01_shared_down_proj.n40", INTER, H, 5usize),
    ];
    for l in 0usize..LAYERS {
        let name = |s: &str| format!("layer_{l:02}_{s}");
        entries.extend([
            SynthEntry::tensor(name("input_layernorm"), vec![h], &[1.0f32; H]),
            SynthEntry::tensor(name("post_attention_layernorm"), vec![h], &[1.0f32; H]),
            SynthEntry::tensor(
                name("q_a_layernorm"),
                vec![Q_LORA_RANK as u64],
                &[1.0f32; Q_LORA_RANK],
            ),
            SynthEntry::tensor(
                name("kv_a_layernorm"),
                vec![KV_LORA_RANK as u64],
                &[1.0f32; KV_LORA_RANK],
            ),
            gemm(&name("qkv_a_proj.n40"), H, QKV_A_DIM, 10usize + l),
            gemm(&name("q_b_proj.n40"), Q_LORA_RANK, Q_B_DIM, 20usize + l),
            gemm(&name("kv_b_proj.n40"), KV_LORA_RANK, KV_B_DIM, 30usize + l),
            gemm(&name("o_proj.n40"), ATTN_OUT_DIM, H, 40usize + l),
        ]);
    }
    entries.extend(up);
    entries.extend(down);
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
    p.entries.push(SynthEntry::config_json(
        "layer_01_moe_meta.json",
        &p.moe_meta,
    ));
    write_synthetic_pack_full(
        ArchFamily::Glm4MoELite,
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
            .any(|p| p.base_name == "layer_00_qkv_a_proj")
    );

    let mut sim = load(&pack, PackBackend::CpuSim, false).unwrap();
    assert_eq!(sim.arch_family(), ArchFamily::Glm4MoELite);
    assert_eq!(sim.eos_token_ids(), &[509u32, 510u32, 511u32]);
    let want = sim.eval_prompt_logits(&PROMPT).unwrap();
    assert_eq!(want.len(), PROMPT.len() * VOCAB);
    assert!(want.iter().all(|v| v.is_finite()));
    assert_ne!(want[..VOCAB], want[VOCAB..2usize * VOCAB]);
    let want_ids = sim
        .generate_ids(&PROMPT, 4usize, false)
        .unwrap()
        .generated_ids;

    // Step-by-step decoding via `step_token` matches `eval_prompt_logits` bit for bit.
    let mut direct = Glm4MoELitePackRunner::load(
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
        mock.set_compute_hook(weight_reading_gemm_hook());
        runner.arena_mut().unwrap().set_done_poll(poll);
        assert_eq!(runner.eval_prompt_logits(&PROMPT).unwrap(), want);
        let (last, _, _) = runner.eval_last_logits(&PROMPT).unwrap();
        assert_eq!(last, want[(PROMPT.len() - 1usize) * VOCAB..]);
        let report = runner.generate_ids(&PROMPT, 4usize, false).unwrap();
        if !kv_compact {
            assert_eq!(report.generated_ids, want_ids);
        }
        // Per token: layer 0 (4 MLA + 2 dense MLP = 6), layer 1 (4 MLA + 2 shared + 4 routed = 10),
        // and `lm_head` (1) = 17 dispatches; 3 decode steps after prefill.
        let decode = report.dispatch.unwrap().decode;
        assert_eq!(decode.dispatches, 3u64 * 17u64);
        if poll {
            assert_eq!(decode.done_polls, Some(3u64 * 17u64));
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
        ("layer_00_qkv_a_proj", |p| {
            without(p, "layer_00_qkv_a_proj.n40")
        }),
        ("layer_00_q_a_layernorm", |p| {
            without(p, "layer_00_q_a_layernorm")
        }),
        ("layer_00_kv_a_layernorm", |p| {
            without(p, "layer_00_kv_a_layernorm")
        }),
        ("layer_00_q_b_proj", |p| without(p, "layer_00_q_b_proj.n40")),
        ("layer_00_kv_b_proj", |p| {
            without(p, "layer_00_kv_b_proj.n40")
        }),
        ("layer_00_o_proj", |p| without(p, "layer_00_o_proj.n40")),
        ("layer_00_gate_proj", |p| {
            without(p, "layer_00_gate_up_proj.n40")
        }),
        ("layer_01_moe_router_bias", |p| {
            without(p, "layer_01_moe_router_bias")
        }),
        ("layer_01_shared_down_proj", |p| {
            without(p, "layer_01_shared_down_proj.n40")
        }),
        ("final_norm", |p| without(p, "final_norm")),
        ("layer_47_input_layernorm: this runtime", |p| {
            extra(p, "layer_47_input_layernorm")
        }),
        ("layer_02_input_layernorm: this runtime", |p| {
            extra(p, "layer_02_input_layernorm")
        }),
        ("layer_00_moe_router_w: this runtime", |p| {
            extra(p, "layer_00_moe_router_w")
        }),
        ("layer_01_gate_up_proj.n40: this runtime", |p| {
            p.entries
                .push(gemm("layer_01_gate_up_proj.n40", H, 2usize * INTER, 9usize));
        }),
        ("extra.json: this runtime", |p| {
            p.entries
                .push(SynthEntry::config_json("extra.json", &json!({})));
        }),
        ("embed_tokens_scales: this runtime", |p| {
            p.entries.push(SynthEntry::tensor(
                "embed_tokens_scales",
                vec![VOCAB as u64],
                &[1.0f32; VOCAB],
            ));
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "layer_00_q_a_layernorm",
                    vec![KV_LORA_RANK as u64],
                    &[1.0f32; KV_LORA_RANK],
                ),
            );
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "layer_00_kv_a_layernorm",
                    vec![Q_LORA_RANK as u64],
                    &[1.0f32; Q_LORA_RANK],
                ),
            );
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "layer_01_moe_router_w",
                    vec![H as u64, EXPERTS as u64],
                    &wave(EXPERTS * H, 0.71f32, 0.1f32),
                ),
            );
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "layer_01_moe_router_bias",
                    vec![(EXPERTS + 1usize) as u64],
                    &[0.0f32; EXPERTS + 1usize],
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
                SynthEntry::config_json("layer_00_q_a_layernorm", &json!([1u32])),
            );
        }),
        ("model_type", |p| {
            p.config["model_type"] = json!("deepseek_v3");
        }),
        ("rope_scaling is not supported", |p| {
            p.config["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0f64});
        }),
        ("does not match the model config", |p| {
            p.moe_meta["routed_scaling_factor"] = json!(1.0f64);
        }),
        ("does not match the model config", |p| {
            p.moe_meta["norm_topk_prob"] = json!(false);
        }),
        ("n_group", |p| {
            p.config["n_group"] = json!(2usize);
        }),
        ("num_key_value_heads", |p| {
            p.config["num_key_value_heads"] = json!(2usize);
        }),
        ("qk_rope_head_dim must be even", |p| {
            p.config["qk_rope_head_dim"] = json!(63usize);
        }),
    ];

    for (want, edit) in cases {
        let mut p = parts();
        edit(&mut p);
        let mock = Arc::new(MockDevice::new());
        let err = load_on(&mock, &write(p), false)
            .err()
            .expect(want)
            .to_string();
        assert!(err.contains(want), "want {want:?}, got {err:?}");
        let stats = mock.stats();
        assert_eq!(
            (stats.ddr_alloc_count, stats.dma_writes),
            (0u64, 0u64),
            "{want}"
        );
    }
}

/// Checks chat prompt formatting (thinking on by default, off with `Some(true)`), Q8 embeddings
/// with scales, 3 EOS tokens from `config.json` + `generation_config.json`, and `rope_interleave`.
#[test]
fn chat_prompt_q8_embed_eos_and_rope_interleave() {
    let mut p = parts();
    p.config["eos_token_id"] = json!([154_820u32, 154_827u32]);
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
        &json!({"eos_token_id": [154_827u32, 154_829u32]}),
    ));

    let runner = load(&write(p), PackBackend::CpuSim, false).unwrap();
    assert_eq!(
        runner.eos_token_ids(),
        &[154_820u32, 154_827u32, 154_829u32]
    );
    assert_eq!(
        runner.format_chat_prompt(" Hi ", None),
        "[gMASK]<sop><|user|> Hi <|assistant|><think>"
    );
    assert_eq!(
        runner.format_chat_prompt("Hi", Some(false)),
        "[gMASK]<sop><|user|>Hi<|assistant|><think>"
    );
    assert_eq!(
        runner.format_chat_prompt("Hi", Some(true)),
        "[gMASK]<sop><|user|>Hi<|assistant|></think>"
    );

    let mut interleaved = load(&write(parts()), PackBackend::CpuSim, false).unwrap();
    let logits_inter = interleaved.eval_prompt_logits(&PROMPT).unwrap();
    let mut non_inter_parts = parts();
    non_inter_parts.config["rope_interleave"] = json!(false);
    let mut non_inter = load(&write(non_inter_parts), PackBackend::CpuSim, false).unwrap();
    let logits_split = non_inter.eval_prompt_logits(&PROMPT).unwrap();
    // Position 0 has angle 0 (identical), later positions differ between interleaved and split-half.
    assert_ne!(logits_inter, logits_split);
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
        panic!("Glm4MoELite must refuse --expert-budget-mib");
    };
    assert!(err.to_string().contains("--expert-budget-mib"), "{err}");
}

fn write_prefill_pack(wide: bool, omit_shared_down: bool) -> TempPack {
    let mut p = parts();
    if wide {
        for entry in &mut p.entries {
            if entry.name.ends_with("_tmpl.n40") {
                entry.data = add_synthetic_gemm_rows(&entry.data, &[4, 8]);
            } else if entry.name.starts_with("layer_")
                && entry.name.ends_with("_proj.n40")
                && !(omit_shared_down && entry.name == "layer_01_shared_down_proj.n40")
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

fn assert_kv_eq(a: &Glm4MoELitePackRunner, b: &Glm4MoELitePackRunner) {
    for (a, b) in a.kv_caches.iter().zip(&b.kv_caches) {
        assert_bits_eq(&a.k, &b.k);
        assert_bits_eq(&a.v, &b.v);
        assert_eq!(
            a.compact.as_ref().map(|c| (&c.kb, &c.vb)),
            b.compact.as_ref().map(|c| (&c.kb, &c.vb))
        );
    }
}

fn compare_prompt(
    plain: &mut Glm4MoELitePackRunner,
    batched: &mut Glm4MoELitePackRunner,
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

    let decode =
        |r: &mut Glm4MoELitePackRunner| r.step_token(17, len, true, &mut 0).unwrap().unwrap();
    assert_bits_eq(&decode(plain), &decode(batched));
    assert_kv_eq(plain, batched);

    let a = plain.generate_ids(prompt, 2, false).unwrap();
    prepare();
    let b = batched.generate_ids(prompt, 2, false).unwrap();
    assert_eq!(a.generated_ids, b.generated_ids);
    assert!(a.moe_prefill.is_none());
    let blocks = prompt.chunks(64).filter(|ids| ids.len() > 1).count();
    let chunks = (batched.prefill_rows > 1 && blocks > 0).then_some(blocks as u64);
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
        |r: &mut Glm4MoELitePackRunner| r.step_token(token, pos, true, &mut 0).unwrap().unwrap();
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
    let mut plain = Glm4MoELitePackRunner::load(&plain.0, opts.clone()).unwrap();
    let mut batched = Glm4MoELitePackRunner::load(&batched.0, opts).unwrap();
    assert_eq!((plain.prefill_rows, batched.prefill_rows), (1, 64));
    for len in PREFILL_LENGTHS {
        compare_prompt(&mut plain, &mut batched, &prompt(len), || {});
    }
    let stats = batched.scratch.moe.as_ref().unwrap().prefill_stats;
    assert!(stats.calls_m4 > 0 && stats.calls_m8 > 0);
}

fn load_prefill_mock(pack: &TempPack, mock: &Arc<MockDevice>) -> Glm4MoELitePackRunner {
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
    let loaded = Glm4MoELitePackRunner::load(&pack.0, prefill_options(PackBackend::Mock));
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
                    .flat_map(|ids| std::iter::repeat_n(ids.len(), 6 * LAYERS)),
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
        assert!(params.len() > 2, "M{width} must reach several experts");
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
        &[&layer.qkv_a_proj, &layer.q_b_proj],
        &mock,
        runner.io.as_mut().unwrap(),
        64,
    );
    let dispatches = || {
        let stats = mock.stats();
        stats.infer_count + stats.cq_infer_count
    };
    let before = dispatches();
    // Let QKV-A finish and Q-B submit, then time out reading Q-B's output.
    mock.timeout_dma_after(jobs);
    let prompt = prompt(65);
    let error = runner.eval_last_logits(&prompt).unwrap_err().to_string();
    assert!(
        error.contains("layer_00_q_b_proj.n40") && error.contains("output DMA read failed"),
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
fn chunked_prefill_falls_back_when_shared_expert_lacks_a_wide_projection() {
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
    let Glm4Ffn::Moe(moe) = &partial.layers[1].ffn else {
        panic!("expected an MoE layer");
    };
    assert!(!moe.has_shared_row_batch(64));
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
