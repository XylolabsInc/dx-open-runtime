// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::sync::Mutex;
use std::time::Duration;

use npu40_ioctl::MockDevice;
use serde_json::json;

use super::*;
use crate::archive::{FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL};
use crate::moe_dispatch::{tiny_minicpm5_prefill_pack, with_moe_chain, with_program_limit};
use crate::pack_llm::mock_prefill::{
    self, PREFILL_LENGTHS, add_layer_prefill_programs, assert_prefill_bits_eq, limit_prefill_memory,
};
use crate::pack_llm::tests::{
    synthetic_gemm_params, synthetic_global8_gemm, weight_reading_gemm_hook,
    weight_reading_gemm_hook_with_rows,
};
use crate::pack_llm::{PackLlmRunner, TEST_MOCK_DEVICE};
use crate::pack_qwen::tests::{SynthEntry, TempPack, write_synthetic_pack_full};

pub(crate) const H: usize = 512;
pub(crate) const INTER: usize = 256;
pub(crate) const VOCAB: usize = 512;
pub(crate) const HEAD_DIM: usize = 64;
pub(crate) const EXPERTS: usize = 6;
/// Rotation block of the packs: the projections' inputs are Walsh-Hadamard transformed.
pub(crate) const HADAMARD: usize = 64;
/// Output scale and shift that keep the outputs of [`weights`] in range: weight = code * 0.0025.
const OUT_SCALE: f32 = 0.16;
const SHIFT: u8 = 15 + 13;
pub(crate) const PROMPT: [u32; 5] = [2, 77, 130, 401, 9];

fn weights(k: usize, n: usize, seed: usize) -> Vec<u8> {
    let mut s = seed as u64 * 0x9e37_79b9 + 1;
    (0..k * n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((s >> 40) % 61) as i8 - 30) as u8
        })
        .collect()
}

pub(crate) fn gemm(name: &str, k: usize, n: usize, seed: usize) -> SynthEntry {
    let n40 = synthetic_global8_gemm(
        k,
        n,
        &weights(k, n, seed),
        &synthetic_gemm_params(n, SHIFT),
        OUT_SCALE,
    );
    SynthEntry::n40(name, n40)
}

/// Entries and metadata of one expert projection of `layer`.
pub(crate) fn expert_bank(
    layer: usize,
    role: &str,
    k: usize,
    n: usize,
    seed: usize,
) -> (Value, Vec<SynthEntry>) {
    let name = |s: &str| format!("layer_{layer:02}_moe_{role}_g0_{s}");
    let per = k * n / 4;
    let all: Vec<Vec<u8>> = (0..EXPERTS).map(|e| weights(k, n, seed + e)).collect();
    let mut entries = vec![gemm(&name("tmpl.n40"), k, n, seed)];
    for b in 0..4 {
        let slab = all
            .iter()
            .flat_map(|w| w[b * per..(b + 1) * per].to_vec())
            .collect();
        entries.push(SynthEntry::raw_bytes(name(&format!("weg_b{b}")), slab));
    }
    entries.push(SynthEntry::raw_bytes(
        name("prm"),
        synthetic_gemm_params(n, SHIFT).repeat(EXPERTS),
    ));
    let e = EXPERTS as u64;
    entries.push(SynthEntry::tensor(
        name("out_scales"),
        vec![e],
        &[OUT_SCALE; EXPERTS],
    ));
    entries.push(SynthEntry::tensor(
        name("max_w_l2"),
        vec![e],
        &[700.0; EXPERTS],
    ));
    let meta = json!({"k": k, "n": n, "groups": [{
        "bits": 8,
        "template_n40": name("tmpl.n40"),
        "expert_ids": (0..EXPERTS).collect::<Vec<_>>(),
        "weg_entries": (0..4).map(|b| name(&format!("weg_b{b}"))).collect::<Vec<_>>(),
        "weg_per_expert_bytes": vec![per; 4],
        "prm_entry": name("prm"),
        "prm_per_expert_bytes": n / 64 * 512,
        "out_scales_entry": name("out_scales"),
        "out_scales_per_expert": 1,
        "max_w_l2_entry": name("max_w_l2"),
    }]});
    (meta, entries)
}

/// The parts of a two-layer pack (dense, then MoE).
struct Parts {
    config: Value,
    moe_meta: Value,
    entries: Vec<SynthEntry>,
}

fn parts() -> Parts {
    parts_with_gate(true)
}

/// `fused`: the gate comes out of `q_proj`, as in packs of the released checkpoint. Otherwise it
/// has its own `att_gate` projection.
fn parts_with_gate(fused: bool) -> Parts {
    let (heads, kv_heads) = if fused { (3, 1) } else { (8, 4) };
    let config = json!({
        "architectures": ["MiniCPM5MoEForCausalLM"], "model_type": "minicpm5_moe",
        "hidden_act": "silu", "hidden_size": H, "intermediate_size": INTER,
        "moe_intermediate_size": INTER, "num_hidden_layers": 2, "first_k_dense_replace": 1,
        "n_routed_experts": EXPERTS, "num_experts_per_tok": 2, "n_shared_experts": 1,
        "routed_scaling_factor": 3.66, "use_gated_attention": true, "rope_scaling": null,
        "num_attention_heads": heads, "num_key_value_heads": kv_heads, "head_dim": HEAD_DIM,
        "vocab_size": VOCAB, "rope_theta": 5_000_000.0, "rms_norm_eps": 1e-6,
        "bos_token_id": 0, "eos_token_id": [1, 511],
    });
    let (up_bank, up) = expert_bank(1, "gate_up", H, 2 * INTER, 100);
    let (down_bank, down) = expert_bank(1, "down", INTER, H, 200);
    let moe_meta = json!({
        "version": 1, "num_experts": EXPERTS, "top_k": 2,
        "moe_intermediate_size": INTER, "shared_intermediate_size": INTER,
        "routed_scaling_factor": 3.66, "norm_topk_prob": true,
        "scoring": "sigmoid_with_bias_top_k", "activation": {"kind": "swiglu"},
        "up_bank": up_bank, "down_bank": down_bank,
    });

    let wave =
        |len: usize, f: f32| -> Vec<f32> { (0..len).map(|i| (i as f32 * f).sin() * 0.5).collect() };
    let router: Vec<f32> = wave(EXPERTS * H, 0.71).iter().map(|w| w * 0.2).collect();
    let h = H as u64;
    let q_dim = heads * HEAD_DIM;
    let qkv = q_dim * if fused { 2 } else { 1 } + 2 * kv_heads * HEAD_DIM;
    let mut entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![VOCAB as u64, h],
            &wave(VOCAB * H, 0.013),
        ),
        SynthEntry::tensor("final_norm", vec![h], &[1.0; H]),
        gemm("lm_head.n40", H, VOCAB, 1),
        gemm("layer_00_gate_up_proj.n40", H, 2 * INTER, 2),
        gemm("layer_00_down_proj.n40", INTER, H, 3),
        SynthEntry::tensor("layer_01_moe_router_w", vec![EXPERTS as u64, h], &router),
        SynthEntry::tensor(
            "layer_01_moe_router_bias",
            vec![EXPERTS as u64],
            &[0.02, -0.03, 0.01, 0.0, -0.01, 0.03],
        ),
        gemm("layer_01_shared_gate_up_proj.n40", H, 2 * INTER, 4),
        gemm("layer_01_shared_down_proj.n40", INTER, H, 5),
    ];
    for l in 0..2 {
        let name = |s: &str| format!("layer_{l:02}_{s}");
        entries.extend([
            SynthEntry::tensor(name("input_layernorm"), vec![h], &[1.0; H]),
            SynthEntry::tensor(name("post_attention_layernorm"), vec![h], &[1.0; H]),
            gemm(&name("qkv_proj.n40"), H, qkv, 10 + l),
            gemm(&name("o_proj.n40"), q_dim, H, 20 + l),
        ]);
        if !fused {
            entries.push(gemm(&name("att_gate.n40"), H, q_dim, 30 + l));
        }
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
    write_prefill(p, false)
}

fn write_prefill(mut p: Parts, wide: bool) -> TempPack {
    let mut features = vec![FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1];
    if wide {
        features.push(FEATURE_VARIANT_IO_V1);
        add_layer_prefill_programs(&mut p.entries);
    }
    p.entries.push(SynthEntry::config_json(
        "layer_01_moe_meta.json",
        &p.moe_meta,
    ));
    write_synthetic_pack_full(
        ArchFamily::MiniCpm5MoE,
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

pub(crate) fn synthetic_moe_pack() -> TempPack {
    write(parts())
}

fn load(pack: &TempPack, opts: PackLlmOptions) -> Result<PackLlmRunner> {
    PackLlmRunner::load(
        &pack.0,
        PackLlmOptions {
            max_seq_len: 16,
            dispatch_stats: true,
            ..opts
        },
    )
}

fn load_on(mock: &Arc<MockDevice>, pack: &TempPack, opts: PackLlmOptions) -> Result<PackLlmRunner> {
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
    let runner = load(
        pack,
        PackLlmOptions {
            backend: PackBackend::Mock,
            ..opts
        },
    );
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
    runner
}

fn cpu_sim(pack: &TempPack) -> PackLlmRunner {
    load(
        pack,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            ..PackLlmOptions::default()
        },
    )
    .unwrap()
}

/// The whole model on a mock that computes from the relocated addresses gives the CPU simulator's
/// logits and tokens, with the blocking submit, completion polling and the compact KV cache.
#[test]
fn device_path_matches_cpu_sim() {
    let pack = synthetic_moe_pack();
    let mut sim = cpu_sim(&pack);
    assert_eq!(sim.arch_family(), ArchFamily::MiniCpm5MoE);
    let want = sim.eval_prompt_logits(&PROMPT).unwrap();
    assert_eq!(want.len(), PROMPT.len() * VOCAB);
    assert!(want.iter().all(|v| v.is_finite()));
    assert_ne!(want[..VOCAB], want[VOCAB..2 * VOCAB]);
    let want_ids = sim.generate_ids(&PROMPT, 4, false).unwrap().generated_ids;

    for (poll, kv_compact) in [(false, false), (true, false), (false, true)] {
        let mock = Arc::new(MockDevice::new());
        mock.set_exec_model(Duration::from_micros(200), true);
        let opts = PackLlmOptions {
            kv_compact,
            ..PackLlmOptions::default()
        };
        let mut runner = load_on(&mock, &pack, opts).unwrap();
        mock.set_compute_hook(weight_reading_gemm_hook());
        runner.arena_mut().unwrap().set_done_poll(poll);
        assert_eq!(runner.eval_prompt_logits(&PROMPT).unwrap(), want);
        let (last, _, _) = runner.eval_last_logits(&PROMPT).unwrap();
        assert_eq!(last, want[(PROMPT.len() - 1) * VOCAB..]);
        let report = runner.generate_ids(&PROMPT, 4, false).unwrap();
        if !kv_compact {
            assert_eq!(report.generated_ids, want_ids);
        }

        // Per token: attention and dense MLP of layer 0 (4), attention and shared expert of
        // layer 1 (4), two experts of two projections each (4), and `lm_head` (1).
        let decode = report.dispatch.unwrap().decode;
        assert_eq!(decode.dispatches, 3 * 13);
        if poll {
            assert_eq!(decode.done_polls, Some(3 * 13));
            assert_eq!(decode.done_poll_fallbacks, Some(0));
            // 9 static projections and one estimate per expert projection.
            assert_eq!(runner.arena_mut().unwrap().done_poll_waves(), 11);
        }
        runner.shutdown().unwrap();
        drop(runner);
        assert_eq!(mock.active_ddr_allocations(), 0);
    }
}

/// A gate with its own projection runs the same way, and changes the output.
#[test]
fn separate_gate_projection_matches_cpu_sim() {
    let pack = write(parts_with_gate(false));
    let want = cpu_sim(&pack).eval_prompt_logits(&PROMPT).unwrap();
    let mock = Arc::new(MockDevice::new());
    let mut runner = load_on(&mock, &pack, PackLlmOptions::default()).unwrap();
    mock.set_compute_hook(weight_reading_gemm_hook());
    assert_eq!(runner.eval_prompt_logits(&PROMPT).unwrap(), want);

    let mut p = parts_with_gate(false);
    for l in 0..2 {
        let name = format!("layer_{l:02}_att_gate.n40");
        let gate = p.entries.iter_mut().find(|e| e.name == name).unwrap();
        gate.data = gemm("x", H, 512, 90 + l).data;
    }
    let other = cpu_sim(&write(p)).eval_prompt_logits(&PROMPT).unwrap();
    assert_ne!(other, want);
}

/// A pack that cannot run is refused before the device sees any call.
#[test]
fn malformed_packs_are_refused_before_device_memory_is_allocated() {
    fn entry<'a>(p: &'a mut Parts, name: &str) -> &'a mut SynthEntry {
        p.entries.iter_mut().find(|e| e.name == name).unwrap()
    }
    fn without(p: &mut Parts, name: &str) {
        let n = p.entries.len();
        p.entries.retain(|e| e.name != name);
        assert_eq!(p.entries.len(), n - 1, "{name}");
    }
    type Edit = fn(&mut Parts);
    let cases: &[(&str, Edit)] = &[
        ("layer_01_o_proj", |p| without(p, "layer_01_o_proj.n40")),
        ("lm_head", |p| without(p, "lm_head.n40")),
        ("layer_01_shared_down_proj", |p| {
            without(p, "layer_01_shared_down_proj.n40");
        }),
        ("layer_01_input_layernorm", |p| {
            without(p, "layer_01_input_layernorm");
        }),
        ("layer_01_moe_router_w", |p| {
            without(p, "layer_01_moe_router_w");
        }),
        ("layer_01_moe_down_g0_weg_b3", |p| {
            without(p, "layer_01_moe_down_g0_weg_b3");
        }),
        ("layer_01_moe_router_w bias", |p| {
            entry(p, "layer_01_moe_router_bias").data.truncate(8);
        }),
        ("layer_01_moe_gate_up_g0_prm", |p| {
            entry(p, "layer_01_moe_gate_up_g0_prm").data.truncate(4096);
        }),
        ("layer_01_o_proj.n40: input shape", |p| {
            entry(p, "layer_01_o_proj.n40").data = gemm("x", INTER, H, 1).data;
        }),
        ("layer_01_shared_expert_gate: this runtime", |p| {
            let gate = SynthEntry::tensor("layer_01_shared_expert_gate", vec![1], &[1.0]);
            p.entries.push(gate);
        }),
        ("lm_head_smooth_inv: this runtime", |p| {
            let extra = SynthEntry::tensor("lm_head_smooth_inv", vec![1], &[1.0]);
            p.entries.push(extra);
        }),
        ("layer_00_att_gate_head: this runtime", |p| {
            let gate = SynthEntry::tensor("layer_00_att_gate_head", vec![1], &[1.0]);
            p.entries.push(gate);
        }),
        ("expert 5 is missing", |p| {
            p.moe_meta["up_bank"]["groups"][0]["expert_ids"] = json!([0, 1, 2, 3, 4]);
        }),
        ("does not match the model config", |p| {
            p.moe_meta["top_k"] = json!(3);
        }),
        ("unsupported version 2", |p| {
            p.moe_meta["version"] = json!(2)
        }),
        ("unknown variant `relu2`", |p| {
            p.moe_meta["activation"] = json!({"kind": "relu2"});
        }),
        ("rope_scaling", |p| {
            p.config["rope_scaling"] = json!({"type": "linear", "factor": 2.0});
        }),
        ("hidden_act", |p| p.config["hidden_act"] = json!("gelu")),
        ("num_experts_per_tok must be positive", |p| {
            p.config["num_experts_per_tok"] = json!(0);
        }),
        ("n_group", |p| p.config["n_group"] = json!(4)),
        ("topk_group", |p| p.config["topk_group"] = json!(2)),
        ("attention_bias", |p| {
            p.config["attention_bias"] = json!(true)
        }),
        ("rope_type", |p| {
            p.config["rope_parameters"] = json!({"rope_type": "yarn", "rope_theta": 5e6});
        }),
        ("mlp_layer_types", |p| {
            p.config["mlp_layer_types"] = json!(["dense", "dense"]);
        }),
        ("does not match the model config", |p| {
            p.config["routed_scaling_factor"] = json!(1.0);
        }),
        ("does not match the model config", |p| {
            p.config["norm_topk_prob"] = json!(false);
        }),
        ("exceeds the pack's", |p| {
            p.config["num_hidden_layers"] = json!(1u64 << 60);
        }),
        ("layer_01_moe_down_in_smooth_inv: this runtime", |p| {
            let extra = SynthEntry::tensor("layer_01_moe_down_in_smooth_inv", vec![1], &[1.0]);
            p.entries.push(extra);
        }),
        ("moe_router_temperature: this runtime", |p| {
            let extra = SynthEntry::tensor("moe_router_temperature", vec![1], &[1.0]);
            p.entries.push(extra);
        }),
        ("layer_02_input_layernorm: this runtime", |p| {
            let extra = SynthEntry::tensor("layer_02_input_layernorm", vec![1], &[1.0]);
            p.entries.push(extra);
        }),
        ("weight norms must be positive", |p| {
            entry(p, "layer_01_moe_down_g0_max_w_l2").data[..4].fill(0);
        }),
        ("'n_shared_experts'", |p| {
            p.config.as_object_mut().unwrap().remove("n_shared_experts");
        }),
    ];
    for (want, edit) in cases {
        let mut p = parts();
        edit(&mut p);
        let mock = Arc::new(MockDevice::new());
        let err = load_on(&mock, &write(p), PackLlmOptions::default())
            .err()
            .unwrap_or_else(|| panic!("{want}: accepted"))
            .to_string();
        assert!(err.contains(want), "want {want:?}, got {err:?}");
        let stats = mock.stats();
        assert_eq!(
            (stats.ddr_alloc_count, stats.dma_writes, stats.dma_pin_count),
            (0, 0, 0),
            "{want}"
        );
    }
}

#[test]
fn positions_past_the_context_are_refused() {
    let pack = write(parts());
    let mut r = cpu_sim(&pack);
    let long: Vec<u32> = (0..17).collect();
    assert!(r.eval_prompt_logits(&long).is_err());
    assert!(r.eval_last_logits(&long).is_err());
    assert!(r.generate_ids(&long, 1, false).is_err());
    // Refused before the first dispatch, not at position 16.
    let mock = Arc::new(MockDevice::new());
    let mut on_mock = load_on(&mock, &pack, PackLlmOptions::default()).unwrap();
    assert!(on_mock.generate_ids(&long, 1, false).is_err());
    assert!(on_mock.eval_last_logits(&long).is_err());
    assert!(on_mock.eval_prompt_logits(&long).is_err());
    assert_eq!(mock.stats().infer_count, 0);
    assert!(r.eval_last_logits(&[VOCAB as u32]).is_err());
    // The context holds 16 tokens: a 15-token prompt leaves room for one step.
    let ids = r.generate_ids(&long[..15], 8, false).unwrap().generated_ids;
    assert_eq!(ids.len(), 2);
}

/// The callback sees every ID in order, `Break` ends the run after that ID, and the runner then
/// starts the next prompt from scratch.
#[test]
fn token_callback_sees_every_id_and_can_stop() {
    let pack = write(parts());
    let mut r = cpu_sim(&pack);
    let all = r.generate_ids(&PROMPT, 4, false).unwrap().generated_ids;
    assert_eq!(all.len(), 4);
    for stop_after in [4, 2, 1] {
        let mut seen = Vec::new();
        let report = r
            .generate_ids_with(&PROMPT, 4, false, &mut |id| {
                seen.push(id);
                if seen.len() == stop_after {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        assert_eq!(seen, all[..stop_after]);
        assert_eq!(report.generated_ids, seen);
        assert_eq!(report.generated_tokens, stop_after);
    }
    let again = r.generate_ids(&PROMPT, 4, false).unwrap();
    assert_eq!(again.generated_ids, all);
}

#[test]
fn chat_prompt_follows_the_model_template() {
    assert_eq!(
        ChatTemplate::MiniCpm5 { default_open: true }.render("Hi", Some(false), None),
        "<s><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    assert_eq!(
        ChatTemplate::MiniCpm5 { default_open: true }.render("Hi", Some(true), None),
        "<s><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

/// Every 32nd logit of each prompt token, from `MiniCPM5MoeForCausalLM` of Transformers 5.27.1 in
/// FP32 with the weights of [`parts`], the rotation folded back into them.
#[rustfmt::skip]
const REFERENCE: [[f32; 16]; PROMPT.len()] = [
    [-1.39787, 0.61167, 1.67925, 0.46279, 0.46844, 1.06253, 0.89212, -0.53813, 0.04454, 1.18606, -0.47395, -0.32308, 0.68004, -1.34099, 0.10991, 1.11217],
    [1.95727, -0.40932, -0.81914, 1.46043, 0.23707, -0.01083, 0.13070, 0.91920, -0.64416, 0.21727, 0.13071, 1.27224, -0.56129, -0.25867, -0.29910, 0.95658],
    [1.22496, 0.41174, -1.00377, 1.14268, 0.15709, 0.24681, -1.83750, 0.89701, -0.12368, 0.18677, -1.33489, 1.95390, -1.22592, -0.61444, 0.29893, -1.68502],
    [0.43477, 0.90931, 0.40761, 1.13106, -0.36434, 0.49852, -0.60868, 0.39292, -0.04978, 0.84983, -1.91537, 1.09329, -1.07000, -0.31475, 0.97492, -1.99429],
    [3.02009, 1.39198, -1.77776, 2.11437, 0.01962, -0.55017, -0.64254, 2.09591, -1.87214, -1.00748, 0.67532, 0.05937, -0.97799, 0.88358, -1.21474, 0.85454],
];

/// The host math against another implementation: norms, rotation, RoPE, attention, the order of
/// query and gate, the router's input and the expert sum. The device path runs the same host
/// code as the CPU simulator, so comparing those two cannot find an error there.
#[test]
fn logits_match_transformers() {
    let pack = write(parts());
    let got = cpu_sim(&pack).eval_prompt_logits(&PROMPT).unwrap();
    let worst = (0..PROMPT.len() * 16)
        .map(|j| (got[j / 16 * VOCAB + j % 16 * 32] - REFERENCE[j / 16][j % 16]).abs())
        .fold(0.0f32, f32::max);
    // The projections round inputs and outputs to 16 bits; the logits reach 3.9.
    assert!(worst < 0.015, "largest difference {worst}");
}

/// Full MiniCPM5 prompt logits and greedy tokens (fused attention gate and separate `att_gate`,
/// including `mul_sigmoid_inplace` and MoE `forward_token`) match the scalar reference bit for bit
/// at every SIMD level this host supports and under default multi-threading.
#[test]
fn minicpm5_logits_and_tokens_match_scalar_across_simd_levels() {
    use crate::host_simd::{SimdLevel, supported_simd_levels, with_simd_level};

    for fused in [true, false] {
        let pack = write(parts_with_gate(fused));
        let run = || {
            let mut r = cpu_sim(&pack);
            let logits: Vec<u32> = r
                .eval_prompt_logits(&PROMPT)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let ids = r.generate_ids(&PROMPT, 4, false).unwrap().generated_ids;
            (logits, ids)
        };
        let (want_logits, want_ids) = with_simd_level(SimdLevel::Scalar, run);
        for level in supported_simd_levels() {
            let (got_logits, got_ids) = with_simd_level(level, run);
            assert_eq!(got_logits, want_logits, "fused={fused} {level:?} logits");
            assert_eq!(got_ids, want_ids, "fused={fused} {level:?} ids");
        }
        let (default_logits, default_ids) = run();
        assert_eq!(default_logits, want_logits, "fused={fused} default logits");
        assert_eq!(default_ids, want_ids, "fused={fused} default ids");
    }
}

#[test]
fn expert_budget_mib_matches_cpu_sim_and_no_budget_bit_exact() {
    let pack = synthetic_moe_pack();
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
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                max_seq_len: 96usize,
                expert_budget_mib: budget,
                ..PackLlmOptions::default()
            },
        );
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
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

    // Budget 1 MiB gives 2 pool slots for 6 experts (~2.38 MiB fixed), forcing evictions.
    let (got_logits, got_last, rep) = run_mock(Some(1u64));
    for (i, (&g, &w)) in got_logits.iter().zip(&want_logits).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "budget=1 MiB logits[{i}]: {g} != {w}"
        );
    }
    for (i, (&g, &w)) in got_last.iter().zip(&no_budget_last).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "budget=1 MiB last[{i}]: {g} != {w}"
        );
    }
    assert_eq!(rep.generated_ids, want_rep.generated_ids);
    assert_eq!(rep.last_logits_top5, want_rep.last_logits_top5);
    assert!(
        rep.ddr_allocated_mib < no_budget_rep.ddr_allocated_mib,
        "budget=1 MiB should allocate less DDR ({:.2} vs {:.2} MiB)",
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

    // Budget 4 MiB fits all 6 experts fixed (~2.38 MiB): stays on the unpooled fixed path.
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

#[test]
fn dispatch_trace_sets_token_for_shared_expert_in_forward_block() {
    let pack = synthetic_moe_pack();
    let trace = TempPack(pack.0.with_extension("moe-block-trace.jsonl"));
    // 68 tokens (> 64 rows) exercises two chunks (0..64 and 64..68).
    let prompt: Vec<u32> = (0usize..68usize)
        .map(|i| (2usize + (i * 19usize + 7usize) % (VOCAB - 4usize)) as u32)
        .collect();

    let mock = Arc::new(MockDevice::new());
    mock.set_compute_hook(weight_reading_gemm_hook());
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
    let runner = PackLlmRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::Mock,
            max_seq_len: 96usize,
            expert_budget_mib: Some(1u64),
            dispatch_trace: Some(trace.0.clone()),
            ..PackLlmOptions::default()
        },
    );
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
    let mut runner = runner.unwrap();
    runner.generate_ids(&prompt, 2usize, false).unwrap();
    runner.shutdown().unwrap();
    drop(runner);
    assert_eq!(mock.active_ddr_allocations(), 0usize);

    let mut lines: Vec<Value> = std::fs::read_to_string(&trace.0)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        lines.pop().unwrap(),
        json!({ "kind": "summary", "dropped_records": 0 })
    );
    assert_eq!(lines[0]["kind"], "header");

    let want_tokens: Vec<u64> = (0..prompt.len() as u64).collect();
    for proj in [
        "layer_00_gate_up_proj.n40",
        "layer_00_down_proj.n40",
        "layer_01_shared_gate_up_proj.n40",
        "layer_01_shared_down_proj.n40",
    ] {
        let got_tokens: Vec<u64> = lines[1..]
            .iter()
            .filter(|line| {
                line["kind"] == "dispatch" && line["phase"] == "prefill" && line["name"] == proj
            })
            .map(|line| line["token"].as_u64().unwrap())
            .collect();
        assert_eq!(got_tokens, want_tokens, "prefill trace tokens for {proj}");
    }
    let prefill_lm_head: Vec<u64> = lines[1..]
        .iter()
        .filter(|line| {
            line["kind"] == "dispatch"
                && line["phase"] == "prefill"
                && line["name"] == "lm_head.n40"
        })
        .map(|line| line["token"].as_u64().unwrap())
        .collect();
    assert_eq!(prefill_lm_head, vec![(prompt.len() - 1) as u64]);
}

fn load_prefill_mock(
    pack: &TempPack,
    mock: &Arc<MockDevice>,
    chains: bool,
) -> MiniCpm5MoEPackRunner {
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
    let loaded = with_moe_chain(chains, || {
        MiniCpm5MoEPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                dispatch_stats: true,
                max_seq_len: 138,
                kv_compact: true,
                ..PackLlmOptions::default()
            },
        )
    });
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
    loaded.unwrap()
}

fn prefill_prompt(len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| ((i * 29 + i / 7 + 3) % VOCAB) as u32)
        .collect()
}

fn assert_prefill_kv_eq(a: &MiniCpm5MoEPackRunner, b: &MiniCpm5MoEPackRunner) {
    for (a, b) in a.kv_caches.iter().zip(&b.kv_caches) {
        a.assert_same_contents(b);
    }
}

fn compare_prefill(
    plain: &mut MiniCpm5MoEPackRunner,
    wide: &mut MiniCpm5MoEPackRunner,
    ids: &[u32],
    prepare: impl Fn(),
) -> u64 {
    let len = ids.len();
    let expected = plain.eval_prompt_logits(ids).unwrap();
    assert!(expected.iter().any(|&v| v != 0.0));
    prepare();
    assert_prefill_bits_eq(&expected, &wide.eval_prompt_logits(ids).unwrap());
    assert_prefill_kv_eq(plain, wide);

    let expected_last = &expected[(len - 1) * VOCAB..];
    prepare();
    assert_prefill_bits_eq(expected_last, &wide.eval_last_logits(ids).unwrap().0);
    assert_prefill_kv_eq(plain, wide);
    let decode =
        |r: &mut MiniCpm5MoEPackRunner| r.step_token(17, len, true, &mut 0).unwrap().unwrap();
    assert_prefill_bits_eq(&decode(plain), &decode(wide));
    assert_prefill_kv_eq(plain, wide);

    let a = plain.generate_ids(ids, 2, false).unwrap();
    prepare();
    let b = wide.generate_ids(ids, 2, false).unwrap();
    assert_eq!(a.generated_ids, b.generated_ids);
    assert_eq!(a.last_logits_top5, b.last_logits_top5);
    assert_prefill_kv_eq(plain, wide);
    assert!(a.moe_prefill.is_none());
    let blocks = ids.chunks(64).filter(|chunk| chunk.len() > 1).count();
    let chunks = (wide.prefill_rows > 1 && blocks > 0).then_some(blocks as u64);
    assert_eq!(b.moe_prefill.map(|stats| stats.chunks), chunks);
    assert_eq!(wide.scratch.moe.prefill_stats.chunks, chunks.unwrap_or(0));
    if let Some(stats) = b.moe_prefill {
        let routed = ids
            .chunks(64)
            .filter(|chunk| chunk.len() > 1)
            .map(<[_]>::len)
            .sum::<usize>();
        assert_eq!(
            stats.routed_rows,
            (routed * wide.cfg.num_experts_per_tok) as u64
        );
        if len >= 63 {
            assert!(stats.calls_m8 > 0);
        }
        if len == 3 && wide.cfg.num_experts_per_tok == 6 {
            assert!(stats.calls_m4 > 0);
        }
    }
    let a_dispatch = a.dispatch.unwrap();
    let b_dispatch = b.dispatch.unwrap();
    assert_eq!(a_dispatch.decode.dispatches, b_dispatch.decode.dispatches);
    if wide.prefill_rows == 1 {
        assert_eq!(a_dispatch.prefill.dispatches, b_dispatch.prefill.dispatches);
    }

    let token = *a.generated_ids.last().unwrap() as usize;
    let pos = len + a.generated_ids.len() - 1;
    let continue_decode =
        |r: &mut MiniCpm5MoEPackRunner| r.step_token(token, pos, true, &mut 0).unwrap().unwrap();
    assert_prefill_bits_eq(&continue_decode(plain), &continue_decode(wide));
    assert_prefill_kv_eq(plain, wide);
    b_dispatch.decode.dispatches
}

fn compare_prefill_packs(
    old_pack: &TempPack,
    wide_pack: &TempPack,
    chains: bool,
    m64_per_block: usize,
    lengths: impl IntoIterator<Item = usize>,
) {
    let old_mock = Arc::new(MockDevice::with_strict_dma());
    old_mock.set_compute_hook(weight_reading_gemm_hook());
    let mock = Arc::new(MockDevice::with_strict_dma());
    let (mut plain, mut wide) = with_program_limit(Some(0), || {
        (
            load_prefill_mock(old_pack, &old_mock, chains),
            load_prefill_mock(wide_pack, &mock, chains),
        )
    });
    assert_eq!((plain.prefill_rows, wide.prefill_rows), (1, 64));

    let pending = Arc::new(Mutex::new(VecDeque::new()));
    let hook_pending = pending.clone();
    mock.set_compute_hook(weight_reading_gemm_hook_with_rows(
        move |rows, _| match rows {
            1 => 1,
            4 | 8 => mock_prefill::expert_rows(),
            64 => hook_pending
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected M64"),
            _ => panic!("unexpected M{rows}"),
        },
    ));
    for len in lengths {
        let ids = prefill_prompt(len);
        let dispatches = compare_prefill(&mut plain, &mut wide, &ids, || {
            let mut pending = pending.lock().unwrap();
            assert!(pending.is_empty());
            pending.extend(
                ids.chunks(64)
                    .filter(|chunk| chunk.len() > 1)
                    .flat_map(|chunk| std::iter::repeat_n(chunk.len(), m64_per_block)),
            );
        });
        assert!(pending.lock().unwrap().is_empty());
        if m64_per_block == 8 {
            if chains {
                assert!(dispatches < 21);
            } else {
                assert_eq!(dispatches, 21);
            }
        }
    }
}

#[test]
fn batched_prefill_matches_one_row_with_and_without_chains() {
    for chains in [false, true] {
        let old = tiny_minicpm5_prefill_pack(chains, false);
        let wide = tiny_minicpm5_prefill_pack(chains, true);
        compare_prefill_packs(
            &old,
            &wide,
            chains,
            8,
            PREFILL_LENGTHS.into_iter().chain([1]),
        );
    }
}

#[test]
fn borrowed_batch_slots_preserve_prefill_and_decode() {
    let pack = tiny_minicpm5_prefill_pack(false, true);
    let load = |limit| {
        let mock = Arc::new(MockDevice::with_strict_dma());
        let mut runner = with_program_limit(Some(limit), || load_prefill_mock(&pack, &mock, false));
        assert_eq!(runner.prefill_rows, 64);
        assert_eq!(
            runner
                .layers
                .iter_mut()
                .filter_map(MiniCpm5Layer::moe_mut)
                .any(|moe| moe.borrowed_frame_count() != 0),
            limit != 0,
        );
        let pending = Arc::new(Mutex::new(VecDeque::new()));
        let trace = Arc::new(Mutex::new(Vec::new()));
        let rows_pending = pending.clone();
        let dispatches = trace.clone();
        mock.set_compute_hook(weight_reading_gemm_hook_with_rows(move |rows, params| {
            dispatches.lock().unwrap().push((rows, params));
            match rows {
                1 => 1,
                4 | 8 => mock_prefill::expert_rows(),
                64 => rows_pending
                    .lock()
                    .unwrap()
                    .pop_front()
                    .expect("unexpected M64"),
                _ => panic!("unexpected M{rows}"),
            }
        }));
        (runner, pending, trace)
    };
    let (mut plain, plain_pending, plain_trace) = load(0);
    // No dedicated frame allocation fits this budget.
    let (mut lent, lent_pending, lent_trace) = load(1);
    for len in [1, 3, 63, 64, 65, 69, 130] {
        for ids in [
            prefill_prompt(len),
            prefill_prompt(69).into_iter().rev().collect(),
        ] {
            for pending in [&plain_pending, &lent_pending] {
                pending.lock().unwrap().extend(
                    ids.chunks(64)
                        .filter(|chunk| chunk.len() > 1)
                        .flat_map(|chunk| std::iter::repeat_n(chunk.len(), 8)),
                );
            }
            assert_prefill_bits_eq(
                &plain.eval_prompt_logits(&ids).unwrap(),
                &lent.eval_prompt_logits(&ids).unwrap(),
            );
            assert!(plain_pending.lock().unwrap().is_empty());
            assert!(lent_pending.lock().unwrap().is_empty());
            assert_prefill_kv_eq(&plain, &lent);
            for step in 0..8 {
                let pos = ids.len() + step;
                let token = (step * 17 + 7) % VOCAB;
                let expected = plain.step_token(token, pos, true, &mut 0).unwrap().unwrap();
                let actual = lent.step_token(token, pos, true, &mut 0).unwrap().unwrap();
                assert_prefill_bits_eq(&expected, &actual);
                assert_prefill_kv_eq(&plain, &lent);
            }
            let expected = std::mem::take(&mut *plain_trace.lock().unwrap());
            let actual = std::mem::take(&mut *lent_trace.lock().unwrap());
            assert_eq!(
                expected,
                actual,
                "program and expert order for {} rows",
                ids.len()
            );
        }
    }
}

#[test]
fn batched_prefill_matches_one_row_with_separate_attention_gate() {
    let old = write(parts_with_gate(false));
    let wide = write_prefill(parts_with_gate(false), true);
    compare_prefill_packs(&old, &wide, false, 10, [69]);
}

#[test]
fn batched_prefill_falls_back_when_card_memory_is_short() {
    for chains in [false, true] {
        let old = tiny_minicpm5_prefill_pack(chains, false);
        let wide = tiny_minicpm5_prefill_pack(chains, true);
        let old_mock = Arc::new(MockDevice::with_strict_dma());
        old_mock.set_compute_hook(weight_reading_gemm_hook());
        let mock = Arc::new(MockDevice::with_strict_dma());
        limit_prefill_memory(&mock);
        mock.set_compute_hook(weight_reading_gemm_hook());
        let mut plain = load_prefill_mock(&old, &old_mock, chains);
        let mut limited = load_prefill_mock(&wide, &mock, chains);
        assert_eq!((plain.prefill_rows, limited.prefill_rows), (1, 1));
        compare_prefill(&mut plain, &mut limited, &prefill_prompt(65), || {});
    }
}

#[test]
fn batched_prefill_dma_failure_stops_dispatch() {
    let pack = tiny_minicpm5_prefill_pack(true, true);
    let ids = prefill_prompt(65);
    for transfers in 1..16 {
        let mock = Arc::new(MockDevice::with_strict_dma());
        let mut runner = load_prefill_mock(&pack, &mock, true);
        assert_eq!(runner.prefill_rows, 64);
        let dispatches = || {
            let stats = mock.stats();
            stats.infer_count + stats.cq_infer_count
        };
        let before = dispatches();
        mock.timeout_dma_after(transfers);
        let error = runner.eval_last_logits(&ids).unwrap_err().to_string();
        let after = dispatches();
        let retry = runner.eval_last_logits(&ids).unwrap_err().to_string();
        assert!(retry.contains("runner poisoned"), "{retry}");
        let decode = runner
            .step_token(17, 0, true, &mut 0)
            .unwrap_err()
            .to_string();
        assert!(decode.contains("runner poisoned"), "{decode}");
        assert_eq!(dispatches(), after);
        if error.contains("layer_00_o_proj.n40") && error.contains("output DMA read failed") {
            assert_eq!(after - before, 2);
            return;
        }
    }
    panic!("no lost transfer reached the attention output projection");
}
