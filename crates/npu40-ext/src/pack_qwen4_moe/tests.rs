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
use crate::moe_dispatch::{decode_residents, with_program_limit};
use crate::pack_llm::mock_prefill::{
    PREFILL_LENGTHS, add_layer_prefill_programs, assert_prefill_bits_eq, limit_prefill_memory,
};
use crate::pack_llm::tests::{
    synthetic_gemm_params, synthetic_global8_gemm, weight_reading_gemm_hook,
    weight_reading_gemm_hook_with_rows,
};
use crate::pack_llm::{
    PackLlmRunner, TEST_MOCK_DEVICE, TEST_MOCK_OPEN_COUNT, mock_prefill, text_arena_requirements,
};
use crate::pack_qwen::tests::{SynthEntry, TempPack, write_synthetic_pack_full};

const H: usize = 512;
const HC: usize = 4;
const LR: usize = 32;
const HC_H: usize = HC * H;
const VOCAB: usize = 512;
// GDN (layer 0)
const HK: usize = 4;
const HV: usize = 8;
const DK: usize = 64;
const DV: usize = 64;
const GDN_CK: usize = 4;
const GDN_KEY_DIM: usize = HK * DK; // 256
const GDN_VAL_DIM: usize = HV * DV; // 512
const GDN_CONV_DIM: usize = 2 * GDN_KEY_DIM + GDN_VAL_DIM; // 1024
const GDN_IN_DIM: usize = GDN_CONV_DIM + GDN_VAL_DIM; // 1536
// Full Attention (layer 1)
const ATTN_HEADS: usize = 4;
const ATTN_KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const Q_DIM: usize = ATTN_HEADS * HEAD_DIM; // 512
const Q_OUT: usize = 2 * Q_DIM; // 1024
const KV_DIM: usize = ATTN_KV_HEADS * HEAD_DIM; // 256
const QKV_DIM: usize = Q_OUT + 2 * KV_DIM; // 1536
// MoE + gated shared expert
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const MOE_INTER: usize = 256;
const SHARED_INTER: usize = 256;
// Host PLE (layer 1, ple_layer_ids = [2])
const NGRAM_SIZE: usize = 3;
const HEADS_PER_NGRAM: usize = 2;
const PLE_HEADS: usize = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM; // 4
const PLE_ROW_DIM: usize = 32;
const PLE_EMBED_DIM: usize = PLE_HEADS * PLE_ROW_DIM; // 128
const PLE_CK: usize = 4;
const PLE_CD: usize = 3;
const PLE_TOTAL_ROWS: usize = 152;
/// Rotation block of the packs: projection inputs are Walsh-Hadamard transformed.
const HADAMARD: usize = 64;
/// Output scale and shift keeping outputs of [`weights`] in range.
const OUT_SCALE: f32 = 0.16;
const SHIFT: u8 = 15 + 13;
const PROMPT: [u32; 5] = [2, 77, 130, 401, 9];
/// 11-token prompt exercising the full 9-slot PLE dilated conv1d ring (`k=4, d=3`).
const LONG_PROMPT: [u32; 11] = [3, 7, 13, 21, 5, 9, 17, 11, 25, 4, 19];

struct TempFileGuard(std::path::PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn weights_bytes(k: usize, n: usize, bits: u8, seed: usize) -> Vec<u8> {
    let len = k * n * usize::from(bits) / 8;
    let mut s = seed as u64 * 0x9e37_79b9 + 1;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            if bits == 8 {
                (((s >> 40) % 61) as i8 - 30) as u8
            } else {
                (s >> 40) as u8
            }
        })
        .collect()
}

fn gemm(name: &str, k: usize, n: usize, seed: usize) -> SynthEntry {
    let n40 = synthetic_global8_gemm(
        k,
        n,
        &weights_bytes(k, n, 8, seed),
        &synthetic_gemm_params(n, SHIFT),
        OUT_SCALE,
    );
    SynthEntry::n40(name, n40)
}

fn make_ple_int2_sidecar(total_rows: usize, row_dim: usize) -> Vec<u8> {
    let row_bytes = ple_int2_row_bytes(row_dim);
    let q_bytes = row_dim / 4;
    let n_blocks = row_dim / PLE_INT2_BLOCK;
    let mut out = vec![0u8; PLE_INT2_SIDECAR_HEADER_BYTES + total_rows * row_bytes];
    out[0..8].copy_from_slice(&PLE_INT2_SIDECAR_MAGIC);
    out[8..12].copy_from_slice(&1u32.to_le_bytes());
    out[12..16].copy_from_slice(&(row_dim as u32).to_le_bytes());
    out[16..24].copy_from_slice(&(total_rows as u64).to_le_bytes());
    out[24..28].copy_from_slice(&(row_bytes as u32).to_le_bytes());
    let scale_bf16 = ((0.125f32.to_bits() >> 16) as u16).to_le_bytes();
    for r in 0..total_rows {
        let base = PLE_INT2_SIDECAR_HEADER_BYTES + r * row_bytes;
        for b in 0..q_bytes {
            out[base + b] = ((r.wrapping_mul(17) + b.wrapping_mul(31) + 5) & 0xFF) as u8;
        }
        for blk in 0..n_blocks {
            out[base + q_bytes + 2 * blk] = scale_bf16[0];
            out[base + q_bytes + 2 * blk + 1] = scale_bf16[1];
        }
    }
    out
}

/// Build an expert bank with one or more bitwidth groups.
fn expert_bank(
    layer: usize,
    role: &str,
    k: usize,
    n: usize,
    groups_spec: &[(&[usize], u8)],
    seed: usize,
) -> (Value, Vec<SynthEntry>) {
    let mut entries = Vec::new();
    let mut groups = Vec::new();
    for (g, &(ids, bits)) in groups_spec.iter().enumerate() {
        let name = |s: &str| format!("layer_{layer:02}_moe_{role}_g{g}_{s}");
        let weight_bytes = k * n * usize::from(bits) / 8;
        let per = weight_bytes / 4;
        let all: Vec<Vec<u8>> = ids
            .iter()
            .map(|&e| weights_bytes(k, n, bits, seed + e))
            .collect();
        let tmpl =
            synthetic_global8_gemm(k, n, &all[0], &synthetic_gemm_params(n, SHIFT), OUT_SCALE);
        entries.push(SynthEntry::n40(name("tmpl.n40"), tmpl));
        for b in 0..4 {
            let slab = all
                .iter()
                .flat_map(|w| w[b * per..(b + 1) * per].to_vec())
                .collect();
            entries.push(SynthEntry::raw_bytes(name(&format!("weg_b{b}")), slab));
        }
        entries.push(SynthEntry::raw_bytes(
            name("prm"),
            synthetic_gemm_params(n, SHIFT).repeat(ids.len()),
        ));
        let count = ids.len() as u64;
        entries.push(SynthEntry::tensor(
            name("out_scales"),
            vec![count],
            &vec![OUT_SCALE; ids.len()],
        ));
        entries.push(SynthEntry::tensor(
            name("max_w_l2"),
            vec![count],
            &vec![700.0; ids.len()],
        ));
        groups.push(json!({
            "bits": bits,
            "template_n40": name("tmpl.n40"),
            "expert_ids": ids,
            "weg_entries": (0..4).map(|b| name(&format!("weg_b{b}"))).collect::<Vec<_>>(),
            "weg_per_expert_bytes": vec![per; 4],
            "prm_entry": name("prm"),
            "prm_per_expert_bytes": n / 64 * 512,
            "out_scales_entry": name("out_scales"),
            "out_scales_per_expert": 1,
            "max_w_l2_entry": name("max_w_l2"),
        }));
    }
    (json!({"k": k, "n": n, "groups": groups}), entries)
}

/// Parts of a Qwen4-MoE pack (by default two layers: layer 0 GDN + MoE, layer 1 Host PLE +
/// FullAttn + MoE).
struct Parts {
    config: Value,
    moe_meta: Vec<Value>,
    ple_meta: Value,
    ple_layers: Vec<usize>,
    entries: Vec<SynthEntry>,
}

fn parts_with(
    embed_ple: bool,
    ple_sidecar: &[u8],
    up_groups: &[(&[usize], u8)],
    down_groups: &[(&[usize], u8)],
) -> Parts {
    parts_with_layers(
        embed_ple,
        ple_sidecar,
        up_groups,
        down_groups,
        &["linear_attention", "full_attention"],
        &[2],
    )
}

fn parts_with_layers(
    embed_ple: bool,
    ple_sidecar: &[u8],
    up_groups: &[(&[usize], u8)],
    down_groups: &[(&[usize], u8)],
    layer_types: &[&str],
    ple_layer_ids: &[usize],
) -> Parts {
    let wave = |len: usize, f: f32, scale: f32| -> Vec<f32> {
        (0..len).map(|i| (i as f32 * f).sin() * scale).collect()
    };
    // Two parts: one `json!` with every key exceeds the macro recursion limit.
    let mut text_config = json!({
        "model_type": "qwen4_moe_text",
        "hidden_act": "silu",
        "attention_bias": false,
        "mlp_bias": false,
        "hidden_size": H,
        "num_hidden_layers": layer_types.len(),
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6,
        "hc_count": HC,
        "hc_lowrank": LR,
        "layer_types": layer_types,
        "linear_num_key_heads": HK,
        "linear_num_value_heads": HV,
        "linear_key_head_dim": DK,
        "linear_value_head_dim": DV,
        "linear_conv_kernel_dim": GDN_CK,
        "output_gate_type": "sigmoid",
        "num_attention_heads": ATTN_HEADS,
        "num_key_value_heads": ATTN_KV_HEADS,
        "head_dim": HEAD_DIM,
        "attn_output_gate": true,
        "partial_rotary_factor": 0.25,
        "rope_scaling": null,
        "rope_parameters": {
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000.0
        }
    });
    let mut moe_and_ple = json!({
        "num_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "moe_intermediate_size": MOE_INTER,
        "shared_expert_intermediate_size": SHARED_INTER,
        "routed_scaling_factor": 1.0,
        "norm_topk_prob": true,
        "ple_layer_ids": ple_layer_ids,
        "ple_embed_dim": PLE_EMBED_DIM,
        "ple_conv_kernel_size": PLE_CK,
        "ple_conv_dilation": PLE_CD,
        "ngram_size": NGRAM_SIZE,
        "heads_per_ngram": HEADS_PER_NGRAM,
        "bos_token_id": 0,
        "eos_token_id": [1, 511]
    });
    text_config
        .as_object_mut()
        .unwrap()
        .append(moe_and_ple.as_object_mut().unwrap());
    let config = json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": text_config
    });

    let ple_meta = json!({
        "version": 1,
        "layer_multipliers": [1_000_003i64, 1_000_033, 1_000_037],
        "ngram_heads_vocab_sizes": [31i64, 37, 41, 43],
        "ngram_heads_offsets": [0i64, 31, 68, 109],
        "ngram_size": NGRAM_SIZE,
        "heads_per_ngram": HEADS_PER_NGRAM,
        "ple_embed_dim": PLE_EMBED_DIM,
        "row_dim": PLE_ROW_DIM,
        "conv_kernel_size": PLE_CK,
        "conv_dilation": PLE_CD,
        "total_rows": PLE_TOTAL_ROWS as u64,
        "embedded_table": embed_ple,
    });

    let mut entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![VOCAB as u64, H as u64],
            &wave(VOCAB * H, 0.013, 0.5),
        ),
        gemm("lm_head.n40", H, VOCAB, 1),
    ];

    let push_hc = |entries: &mut Vec<SynthEntry>, prefix: &str, seed: usize, with_inj: bool| {
        let f = 0.017 + seed as f32 * 0.003;
        entries.push(SynthEntry::tensor(
            format!("{prefix}_norm"),
            vec![HC_H as u64],
            &vec![1.0f32; HC_H],
        ));
        entries.push(SynthEntry::tensor(
            format!("{prefix}_w_down"),
            vec![LR as u64, HC_H as u64],
            &wave(LR * HC_H, f, 0.03),
        ));
        entries.push(SynthEntry::tensor(
            format!("{prefix}_w_up"),
            vec![HC_H as u64, LR as u64],
            &wave(HC_H * LR, f + 0.011, 0.05),
        ));
        if with_inj {
            entries.push(SynthEntry::tensor(
                format!("{prefix}_block_inject"),
                vec![HC as u64, HC_H as u64],
                &wave(HC * HC_H, f + 0.023, 0.01),
            ));
        }
    };

    let mut moe_meta = vec![Value::Null; layer_types.len()];
    for (l, (layer_meta, &layer_type)) in moe_meta.iter_mut().zip(layer_types).enumerate() {
        let lp = format!("layer_{l:02}");
        if ple_layer_ids.contains(&(l + 1)) {
            let p = format!("{lp}_ple");
            if embed_ple {
                entries.push(SynthEntry::raw_bytes(
                    format!("{p}_ngram_int2"),
                    ple_sidecar.to_vec(),
                ));
            }
            let (f_key, f_val, f_conv) = if l == 1 {
                (0.031, 0.043, 0.057)
            } else {
                let d = l as f32 * 0.005;
                (0.031 + d, 0.043 + d, 0.057 + d)
            };
            entries.extend([
                SynthEntry::tensor(
                    format!("{p}_key_proj"),
                    vec![HC_H as u64, PLE_EMBED_DIM as u64],
                    &wave(HC_H * PLE_EMBED_DIM, f_key, 0.04),
                ),
                SynthEntry::tensor(
                    format!("{p}_value_proj"),
                    vec![H as u64, PLE_EMBED_DIM as u64],
                    &wave(H * PLE_EMBED_DIM, f_val, 0.05),
                ),
                SynthEntry::tensor(format!("{p}_norm_key"), vec![HC_H as u64], &vec![1.0; HC_H]),
                SynthEntry::tensor(
                    format!("{p}_norm_query"),
                    vec![HC_H as u64],
                    &vec![1.0; HC_H],
                ),
                SynthEntry::tensor(
                    format!("{p}_norm_conv"),
                    vec![HC_H as u64],
                    &vec![1.0; HC_H],
                ),
                SynthEntry::tensor(
                    format!("{p}_conv1d"),
                    vec![HC_H as u64, PLE_CK as u64],
                    &wave(HC_H * PLE_CK, f_conv, 0.05),
                ),
            ]);
        }

        push_hc(&mut entries, &format!("{lp}_attn_hc"), 10 + l * 10, true);
        if layer_type == "linear_attention" {
            let (f_a, f_b, f_conv) = if l == 0 {
                (0.071, 0.083, 0.097)
            } else {
                let d = l as f32 * 0.005;
                (0.071 + d, 0.083 + d, 0.097 + d)
            };
            entries.extend([
                gemm(&format!("{lp}_gdn_in_proj.n40"), H, GDN_IN_DIM, 10 + l * 2),
                SynthEntry::tensor(
                    format!("{lp}_gdn_in_proj_a"),
                    vec![HV as u64, H as u64],
                    &wave(HV * H, f_a, 0.03),
                ),
                SynthEntry::tensor(
                    format!("{lp}_gdn_in_proj_b"),
                    vec![HV as u64, H as u64],
                    &wave(HV * H, f_b, 0.03),
                ),
                SynthEntry::tensor(
                    format!("{lp}_gdn_conv1d"),
                    vec![GDN_CONV_DIM as u64, GDN_CK as u64],
                    &wave(GDN_CONV_DIM * GDN_CK, f_conv, 0.04),
                ),
                SynthEntry::tensor(format!("{lp}_gdn_a_log"), vec![HV as u64], &[-1.2; HV]),
                SynthEntry::tensor(format!("{lp}_gdn_dt_bias"), vec![HV as u64], &[-0.4; HV]),
                SynthEntry::tensor(format!("{lp}_gdn_norm"), vec![DV as u64], &[1.0; DV]),
                gemm(
                    &format!("{lp}_gdn_out_proj.n40"),
                    GDN_VAL_DIM,
                    H,
                    11 + l * 2,
                ),
            ]);
        } else {
            let seed = if l == 1 { 20 } else { 20 + l * 2 };
            entries.extend([
                gemm(&format!("{lp}_qkv_proj.n40"), H, QKV_DIM, seed),
                SynthEntry::tensor(
                    format!("{lp}_q_norm"),
                    vec![HEAD_DIM as u64],
                    &[1.0; HEAD_DIM],
                ),
                SynthEntry::tensor(
                    format!("{lp}_k_norm"),
                    vec![HEAD_DIM as u64],
                    &[1.0; HEAD_DIM],
                ),
                gemm(&format!("{lp}_o_proj.n40"), Q_DIM, H, seed + 1),
            ]);
        }

        push_hc(&mut entries, &format!("{lp}_mlp_hc"), 50 + l * 10, true);

        let (up_bank, up_entries) =
            expert_bank(l, "gate_up", H, 2 * MOE_INTER, up_groups, 100 + l * 40);
        let (down_bank, down_entries) =
            expert_bank(l, "down", MOE_INTER, H, down_groups, 200 + l * 40);
        *layer_meta = json!({
            "version": 1,
            "num_experts": EXPERTS,
            "top_k": TOP_K,
            "moe_intermediate_size": MOE_INTER,
            "shared_intermediate_size": SHARED_INTER,
            "routed_scaling_factor": 1.0,
            "norm_topk_prob": true,
            "scoring": "softmax_top_k",
            "activation": {"kind": "swiglu"},
            "up_bank": up_bank,
            "down_bank": down_bank,
        });
        entries.extend([
            SynthEntry::tensor(
                format!("{lp}_moe_router_w"),
                vec![EXPERTS as u64, H as u64],
                &wave(EXPERTS * H, 0.71 + l as f32 * 0.13, 0.1),
            ),
            SynthEntry::tensor(
                format!("{lp}_shared_expert_gate"),
                vec![H as u64],
                &wave(H, 0.37 + l as f32 * 0.11, 0.08),
            ),
            gemm(
                &format!("{lp}_shared_gate_up_proj.n40"),
                H,
                2 * SHARED_INTER,
                30 + l,
            ),
            gemm(
                &format!("{lp}_shared_down_proj.n40"),
                SHARED_INTER,
                H,
                40 + l,
            ),
        ]);
        entries.extend(up_entries);
        entries.extend(down_entries);
    }

    push_hc(&mut entries, "final_hc_mixer", 90, false);

    Parts {
        config,
        moe_meta,
        ple_meta,
        ple_layers: ple_layer_ids.iter().map(|&id| id - 1).collect(),
        entries,
    }
}

fn parts() -> Parts {
    let ple = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    parts_with(true, &ple, &[(&[0, 1, 2, 3], 8)], &[(&[0, 1, 2, 3], 8)])
}

fn write(p: Parts) -> TempPack {
    write_qwen4_prefill(p, false)
}

fn write_qwen4_prefill(mut p: Parts, wide: bool) -> TempPack {
    let mut features = vec![FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1];
    if wide {
        features.push(FEATURE_VARIANT_IO_V1);
        add_layer_prefill_programs(&mut p.entries);
    }
    for (l, meta) in p.moe_meta.into_iter().enumerate() {
        p.entries.push(SynthEntry::config_json(
            format!("layer_{l:02}_moe_meta.json"),
            &meta,
        ));
    }
    for l in p.ple_layers {
        p.entries.push(SynthEntry::config_json(
            format!("layer_{l:02}_ple_meta.json"),
            &p.ple_meta,
        ));
    }
    write_synthetic_pack_full(
        ArchFamily::Qwen4MoE,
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
    let pack = write(parts());
    let mut sim = cpu_sim(&pack);
    assert_eq!(sim.arch_family(), ArchFamily::Qwen4MoE);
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

        // Per token: layer 0 GDN (2) + shared (2) + 2 experts * 2 (4) = 8;
        // layer 1 FullAttn (2) + shared (2) + 2 experts * 2 (4) = 8; plus `lm_head` (1) = 17.
        let decode = report.dispatch.unwrap().decode;
        assert_eq!(decode.dispatches, 3 * 17);
        if poll {
            assert_eq!(decode.done_polls, Some(3 * 17));
            assert_eq!(decode.done_poll_fallbacks, Some(0));
            // 9 static projections and 4 expert groups (up + down across 2 layers).
            assert_eq!(runner.arena_mut().unwrap().done_poll_waves(), 13);
        }
        runner.shutdown().unwrap();
        drop(runner);
        assert_eq!(mock.active_ddr_allocations(), 0);
    }
}

#[test]
fn group_io_and_read_ahead_preserve_prompt_logits_and_decode_ids() {
    // Every pair occupies different lanes in at least one of the two banks.
    let ple = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    let pack = write(parts_with(
        true,
        &ple,
        &[(&[0, 2], 4), (&[1, 3], 8)],
        &[(&[0, 1], 8), (&[2, 3], 4)],
    ));
    let mut sim = cpu_sim(&pack);
    let logits = sim.eval_prompt_logits(&PROMPT).unwrap();
    let ids = sim.generate_ids(&PROMPT, 4, false).unwrap().generated_ids;
    let mock = Arc::new(MockDevice::new());
    mock.set_exec_model(Duration::from_micros(200), true);
    let mut runner = crate::moe_dispatch::with_group_io(true, || {
        load_on(&mock, &pack, PackLlmOptions::default())
    })
    .unwrap();
    let PackLlmRunner::Qwen4MoE(model) = &mut runner else {
        panic!("expected the MoE runner");
    };
    model.read_ahead = true;
    mock.set_compute_hook(weight_reading_gemm_hook());
    runner.arena_mut().unwrap().set_done_poll(true);
    assert_prefill_bits_eq(&logits, &runner.eval_prompt_logits(&PROMPT).unwrap());
    let report = runner.generate_ids(&PROMPT, 4, false).unwrap();
    assert_eq!(report.generated_ids, ids);
    assert_eq!(report.dispatch.unwrap().decode.dispatches, 3 * 17);
    runner.shutdown().unwrap();
    drop(runner);
    assert_eq!(mock.active_ddr_allocations(), 0);
}

/// A four-layer model where a PLE layer follows directly after a full-attention layer (layer 2
/// after layer 1) and two PLE layers follow each other (layers 2 and 3) matches `CpuSim` on a
/// mock device with polling on and off.
#[test]
fn ple_after_full_attention_and_consecutive_ple_match_cpu_sim() {
    let ple = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    let groups: &[(&[usize], u8)] = &[(&[0, 1, 2, 3], 8)];
    let pack = write(parts_with_layers(
        true,
        &ple,
        groups,
        groups,
        &[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
        &[3, 4],
    ));
    let mut sim = cpu_sim(&pack);
    let want = sim.eval_prompt_logits(&LONG_PROMPT).unwrap();
    assert_eq!(want.len(), LONG_PROMPT.len() * VOCAB);
    assert!(want.iter().all(|v| v.is_finite()));
    assert_ne!(want[..VOCAB], want[VOCAB..2 * VOCAB]);
    let want_ids = sim
        .generate_ids(&LONG_PROMPT, 4, false)
        .unwrap()
        .generated_ids;

    for poll in [false, true] {
        let mock = Arc::new(MockDevice::new());
        mock.set_exec_model(Duration::from_micros(200), true);
        let mut runner = load_on(&mock, &pack, PackLlmOptions::default()).unwrap();
        mock.set_compute_hook(weight_reading_gemm_hook());
        runner.arena_mut().unwrap().set_done_poll(poll);
        assert_eq!(runner.eval_prompt_logits(&LONG_PROMPT).unwrap(), want);
        let (last, _, _) = runner.eval_last_logits(&LONG_PROMPT).unwrap();
        assert_eq!(last, want[(LONG_PROMPT.len() - 1) * VOCAB..]);
        let report = runner.generate_ids(&LONG_PROMPT, 4, false).unwrap();
        assert_eq!(report.generated_ids, want_ids);

        // Per token: 4 layers * (2 attn/GDN + 2 shared + 2 experts * 2) + 1 `lm_head` = 33.
        let decode = report.dispatch.unwrap().decode;
        assert_eq!(decode.dispatches, 3 * 33);
        if poll {
            assert_eq!(decode.done_polls, Some(3 * 33));
            assert_eq!(decode.done_poll_fallbacks, Some(0));
            // 17 static projections and 8 expert groups (up + down across 4 layers).
            assert_eq!(runner.arena_mut().unwrap().done_poll_waves(), 25);
        }
        runner.shutdown().unwrap();
        drop(runner);
        assert_eq!(mock.active_ddr_allocations(), 0);
    }
}

/// Embedded vs external mmap `--ple-file` sidecar, `prefill_tokens`/`step_token`/`eval_prompt`
/// parity, and recurrent state evolution across repeated tokens on the 11-token prompt.
#[test]
fn prefill_step_eval_recurrent_state_and_external_ple_sidecar_match() {
    let ple_sidecar = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    let pack_emb = write(parts_with(
        true,
        &ple_sidecar,
        &[(&[0, 1, 2, 3], 8)],
        &[(&[0, 1, 2, 3], 8)],
    ));

    let mut direct = Qwen4MoEPackRunner::load(
        &pack_emb.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 32,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    assert!(direct.config().uses_sigmoid_gdn_gate());
    assert!(direct.layers[0].moe.has_shared_gate());

    let mut npu_ns = 0u64;
    let prefill_last = direct
        .prefill_tokens(&LONG_PROMPT, true, &mut npu_ns)
        .unwrap()
        .unwrap();
    assert_eq!(prefill_last.len(), VOCAB);
    assert!(prefill_last.iter().all(|v| v.is_finite()));

    direct.reset();
    let mut step_all = Vec::with_capacity(LONG_PROMPT.len() * VOCAB);
    for (pos, &tid) in LONG_PROMPT.iter().enumerate() {
        let row = direct
            .step_token(tid as usize, pos, true, &mut npu_ns)
            .unwrap()
            .unwrap();
        step_all.extend_from_slice(&row);
    }
    let step_last = &step_all[(LONG_PROMPT.len() - 1) * VOCAB..];
    for (&a, &b) in prefill_last.iter().zip(step_last.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let eval_all = direct.eval_prompt(&LONG_PROMPT).unwrap();
    assert_eq!(eval_all.len(), step_all.len());
    for (&a, &b) in eval_all.iter().zip(step_all.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Verify recurrent state (GDN + PLE dilated conv ring) evolves across repeated tokens.
    let repeat_logits = direct.eval_prompt(&[5, 5]).unwrap();
    let max_diff = repeat_logits[..VOCAB]
        .iter()
        .zip(repeat_logits[VOCAB..].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-6,
        "Qwen4-MoE GDN + PLE state must evolve across repeated tokens, max_diff={max_diff}"
    );

    // External mmap `--ple-file` sidecar via PackLlmRunner must match embedded PLE bit-for-bit.
    let pack_ext = write(parts_with(
        false,
        &ple_sidecar,
        &[(&[0, 1, 2, 3], 8)],
        &[(&[0, 1, 2, 3], 8)],
    ));
    let ple_path =
        std::env::temp_dir().join(format!("npu40_qwen4_ple_test_{}.bin", std::process::id()));
    std::fs::write(&ple_path, &ple_sidecar).unwrap();
    let _ple_guard = TempFileGuard(ple_path.clone());

    let mut ext_runner = PackLlmRunner::load(
        &pack_ext.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 32,
            ple_file: Some(ple_path),
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    assert_eq!(ext_runner.arch_family(), ArchFamily::Qwen4MoE);
    let ext_logits = ext_runner.eval_prompt_logits(&LONG_PROMPT).unwrap();
    assert_eq!(ext_logits.len(), step_all.len());
    for (&a, &b) in ext_logits.iter().zip(step_all.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let rep = ext_runner.generate_ids(&LONG_PROMPT, 3, false).unwrap();
    assert_eq!(rep.generated_tokens, 3);
}

fn make_ple_int4_sidecar_from_int2(int2: &[u8], row_dim: usize) -> Vec<u8> {
    let q = row_dim / 4;
    let mut int4 = int2[..PLE_INT2_SIDECAR_HEADER_BYTES].to_vec();
    int4[..8].copy_from_slice(&crate::PLE_INT4_SIDECAR_MAGIC);
    int4[24..28].copy_from_slice(&(ple_int4_row_bytes(row_dim) as u32).to_le_bytes());
    for row in int2[PLE_INT2_SIDECAR_HEADER_BYTES..].chunks_exact(ple_int2_row_bytes(row_dim)) {
        // INT2 code c stands for (2c - 3) / 2, so INT4 stores 2c - 3 with half the scale.
        let nibble = |c: u8| (2 * c).wrapping_sub(3) & 15;
        for &byte in &row[..q] {
            for pair in [byte & 15, byte >> 4] {
                int4.push(nibble(pair & 3) | (nibble(pair >> 2) << 4));
            }
        }
        for &scale in row[q..].as_chunks::<2>().0 {
            let half = u16::from_le_bytes(scale) - 0x80;
            int4.extend_from_slice(&half.to_le_bytes());
        }
    }
    int4
}

fn write_temp_ple(tag: &str, data: &[u8]) -> TempFileGuard {
    let path =
        std::env::temp_dir().join(format!("npu40_qwen4_ple_{tag}_{}.bin", std::process::id()));
    std::fs::write(&path, data).unwrap();
    TempFileGuard(path)
}

#[test]
fn ple_int4_nibbles_are_signed_and_use_their_block_scale() {
    let mut row = vec![0x78; 36];
    row[32..34].copy_from_slice(&0x3f00u16.to_le_bytes());
    row[34..].copy_from_slice(&0x3f80u16.to_le_bytes());
    let mut dst = [0.0f32; 64];
    dequant_ple_int4_b32_row(&row, 64, &mut dst).unwrap();
    assert!(
        dst[..32]
            .as_chunks::<2>()
            .0
            .iter()
            .all(|p| *p == [-4.0, 3.5])
    );
    assert!(
        dst[32..]
            .as_chunks::<2>()
            .0
            .iter()
            .all(|p| *p == [-8.0, 7.0])
    );
    assert!(dequant_ple_int4_b32_row(&row[..35], 64, &mut dst).is_err());
    row[34..].fill(0);
    dequant_ple_int4_b32_row(&row, 64, &mut dst).unwrap();
    assert!(dst[32..].iter().all(|&v| v == 0.0));
}

#[test]
fn ple_scales_allow_zero_and_refuse_negative_inf_nan_for_both_widths() {
    let mut dst = [0.0f32; 64];

    // INT4: 32 bytes codes + 2 * 2 bytes BF16 scales = 36 B.
    let mut row4 = vec![0x78u8; ple_int4_row_bytes(64)];
    row4[32..34].copy_from_slice(&0x3f80u16.to_le_bytes()); // +1.0
    row4[34..36].copy_from_slice(&0x0000u16.to_le_bytes()); // 0.0
    dequant_ple_int4_b32_row(&row4, 64, &mut dst).unwrap();
    assert!(dst[..32].iter().all(|&v| v != 0.0));
    assert!(dst[32..].iter().all(|&v| v == 0.0));

    // INT2: 16 bytes codes + 2 * 2 bytes BF16 scales = 20 B.
    let mut row2 = vec![0x00u8; ple_int2_row_bytes(64)];
    row2[16..18].copy_from_slice(&0x3f80u16.to_le_bytes()); // +1.0
    row2[18..20].copy_from_slice(&0x0000u16.to_le_bytes()); // 0.0
    dequant_ple_int2_b32_sym_row(&row2, 64, &mut dst).unwrap();
    assert!(dst[..32].iter().all(|&v| v == -1.5));
    assert!(dst[32..].iter().all(|&v| v == 0.0));

    // Negative (-1.0), +Inf, -Inf, and NaN scales are refused for both widths.
    for bad_bf16 in [0xbf80u16, 0x7f80, 0xff80, 0x7fc0] {
        row4[34..36].copy_from_slice(&bad_bf16.to_le_bytes());
        assert!(
            dequant_ple_int4_b32_row(&row4, 64, &mut dst).is_err(),
            "INT4 should refuse scale 0x{bad_bf16:04x}"
        );
        row2[18..20].copy_from_slice(&bad_bf16.to_le_bytes());
        assert!(
            dequant_ple_int2_b32_sym_row(&row2, 64, &mut dst).is_err(),
            "INT2 should refuse scale 0x{bad_bf16:04x}"
        );
    }
}

/// An INT4 `--ple-file` holding the INT2 table's values gives the same logits bit for bit.
#[test]
fn external_int4_ple_table_matches_the_same_values_in_int2() {
    let int2 = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    let int4 = make_ple_int4_sidecar_from_int2(&int2, PLE_ROW_DIM);
    let guard = write_temp_ple("ext_int4_match", &int4);

    let groups: &[(&[usize], u8)] = &[(&[0, 1, 2, 3], 8)];
    let embedded = write(parts_with(true, &int2, groups, groups));
    let mut parts = parts_with(false, &int2, groups, groups);
    parts.ple_meta["table_bits"] = json!(4);
    let external = write(parts);
    let expected = cpu_sim(&embedded).eval_prompt_logits(&LONG_PROMPT).unwrap();
    let got = load(
        &external,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            ple_file: Some(guard.0.clone()),
            ..PackLlmOptions::default()
        },
    )
    .unwrap()
    .eval_prompt_logits(&LONG_PROMPT)
    .unwrap();
    assert_eq!(expected.len(), got.len());
    assert!(
        expected
            .iter()
            .zip(&got)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
fn embedded_int4_ple_table_matches_int2() {
    let int2 = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    let int4 = make_ple_int4_sidecar_from_int2(&int2, PLE_ROW_DIM);
    let groups: &[(&[usize], u8)] = &[(&[0, 1, 2, 3], 8)];

    let pack_int2 = write(parts_with(true, &int2, groups, groups));
    let mut p4 = parts_with(false, &int2, groups, groups);
    p4.ple_meta["table_bits"] = json!(4);
    p4.ple_meta["embedded_table"] = json!(true);
    p4.entries
        .push(SynthEntry::raw_bytes("layer_01_ple_ngram_int4", int4));
    let pack_int4 = write(p4);

    let expected = cpu_sim(&pack_int2)
        .eval_prompt_logits(&LONG_PROMPT)
        .unwrap();
    let got = cpu_sim(&pack_int4)
        .eval_prompt_logits(&LONG_PROMPT)
        .unwrap();
    assert_eq!(expected.len(), got.len());
    assert!(
        expected
            .iter()
            .zip(&got)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

fn external_ple_pack(bits: u8, total_rows: usize) -> TempPack {
    let groups: &[(&[usize], u8)] = &[(&[0, 1, 2, 3], 8)];
    let mut p = parts_with(false, &[], groups, groups);
    p.ple_meta["table_bits"] = json!(bits);
    p.ple_meta["total_rows"] = json!(total_rows as u64);
    if total_rows < PLE_TOTAL_ROWS {
        p.ple_meta["ngram_heads_vocab_sizes"] = json!([1i64, 1, 1, 1]);
        p.ple_meta["ngram_heads_offsets"] = json!([0i64, 0, 0, 0]);
    }
    write(p)
}

fn load_external_ple_err(pack: &TempPack, tag: &str, bytes: &[u8]) -> String {
    let guard = write_temp_ple(tag, bytes);
    load(
        pack,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            ple_file: Some(guard.0.clone()),
            ..PackLlmOptions::default()
        },
    )
    .err()
    .unwrap_or_else(|| panic!("{tag}: unexpectedly accepted"))
    .to_string()
}

#[test]
fn ple_sidecar_shorter_than_header_is_refused() {
    // Also exercise the tiny-table case where `total_rows * row_bytes <= raw.len() < 64`.
    let tiny_int2 = make_ple_int2_sidecar(2, PLE_ROW_DIM);
    let tiny_int4 = make_ple_int4_sidecar_from_int2(&tiny_int2, PLE_ROW_DIM);
    let pack2 = external_ple_pack(2, 2);
    let pack4 = external_ple_pack(4, 2);

    for (tag, pack, bytes) in [
        ("short_int2_20b", &pack2, &tiny_int2[..20]),
        ("short_int2_63b", &pack2, &tiny_int2[..63]),
        ("short_int4_36b", &pack4, &tiny_int4[..36]),
        ("short_int4_63b", &pack4, &tiny_int4[..63]),
    ] {
        let err = load_external_ple_err(pack, tag, bytes);
        assert!(err.contains("shorter than 64-byte header"), "{tag}: {err}");
    }
}

#[test]
fn ple_sidecar_wrong_magic_is_refused() {
    let int2 = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    let int4 = make_ple_int4_sidecar_from_int2(&int2, PLE_ROW_DIM);
    let pack2 = external_ple_pack(2, PLE_TOTAL_ROWS);
    let pack4 = external_ple_pack(4, PLE_TOTAL_ROWS);

    for (tag, pack, base, magic) in [
        ("magic_int2_bad", &pack2, &int2, *b"BADMAGIC"),
        ("magic_int2_v1", &pack2, &int2, *b"Q4PLE2B1"),
        (
            "magic_int2_as4",
            &pack2,
            &int2,
            crate::PLE_INT4_SIDECAR_MAGIC,
        ),
        ("magic_int4_bad", &pack4, &int4, *b"BADMAGIC"),
        ("magic_int4_v1", &pack4, &int4, *b"Q4PLE4B1"),
        ("magic_int4_as2", &pack4, &int4, PLE_INT2_SIDECAR_MAGIC),
    ] {
        let mut raw = base.clone();
        raw[..8].copy_from_slice(&magic);
        let err = load_external_ple_err(pack, tag, &raw);
        assert!(err.contains("wrong magic"), "{tag}: {err}");
    }
}

#[test]
fn ple_sidecar_wrong_version_is_refused() {
    let int2 = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    let int4 = make_ple_int4_sidecar_from_int2(&int2, PLE_ROW_DIM);
    let pack2 = external_ple_pack(2, PLE_TOTAL_ROWS);
    let pack4 = external_ple_pack(4, PLE_TOTAL_ROWS);

    for (tag, pack, base, ver) in [
        ("ver_int2_0", &pack2, &int2, 0u32),
        ("ver_int2_2", &pack2, &int2, 2u32),
        ("ver_int4_0", &pack4, &int4, 0u32),
        ("ver_int4_2", &pack4, &int4, 2u32),
    ] {
        let mut raw = base.clone();
        raw[8..12].copy_from_slice(&ver.to_le_bytes());
        let err = load_external_ple_err(pack, tag, &raw);
        assert!(err.contains("PLE sidecar version"), "{tag}: {err}");
    }
}

#[test]
fn ple_sidecar_wrong_row_bytes_including_zero_is_refused() {
    let int2 = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    let int4 = make_ple_int4_sidecar_from_int2(&int2, PLE_ROW_DIM);
    let pack2 = external_ple_pack(2, PLE_TOTAL_ROWS);
    let pack4 = external_ple_pack(4, PLE_TOTAL_ROWS);

    for (tag, pack, base, row_bytes) in [
        ("rb_int2_zero", &pack2, &int2, 0u32),
        (
            "rb_int2_other",
            &pack2,
            &int2,
            ple_int2_row_bytes(PLE_ROW_DIM) as u32 + 4,
        ),
        ("rb_int4_zero", &pack4, &int4, 0u32),
        (
            "rb_int4_other",
            &pack4,
            &int4,
            ple_int4_row_bytes(PLE_ROW_DIM) as u32 + 4,
        ),
    ] {
        let mut raw = base.clone();
        raw[24..28].copy_from_slice(&row_bytes.to_le_bytes());
        let err = load_external_ple_err(pack, tag, &raw);
        assert!(err.contains("PLE sidecar row_bytes"), "{tag}: {err}");
    }
}

#[test]
fn ple_sidecar_wrong_row_count_is_refused() {
    let int2 = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    let int4 = make_ple_int4_sidecar_from_int2(&int2, PLE_ROW_DIM);
    let pack2 = external_ple_pack(2, PLE_TOTAL_ROWS);
    let pack4 = external_ple_pack(4, PLE_TOTAL_ROWS);

    for (tag, pack, base, rows) in [
        (
            "rows_int2_fewer",
            &pack2,
            &int2,
            (PLE_TOTAL_ROWS - 1) as u64,
        ),
        ("rows_int2_more", &pack2, &int2, (PLE_TOTAL_ROWS + 1) as u64),
        (
            "rows_int4_fewer",
            &pack4,
            &int4,
            (PLE_TOTAL_ROWS - 1) as u64,
        ),
        ("rows_int4_more", &pack4, &int4, (PLE_TOTAL_ROWS + 1) as u64),
    ] {
        let mut raw = base.clone();
        raw[16..24].copy_from_slice(&rows.to_le_bytes());
        let err = load_external_ple_err(pack, tag, &raw);
        assert!(err.contains("PLE sidecar total_rows"), "{tag}: {err}");
    }
}

#[test]
fn ple_headerless_int2_is_readable_only_at_exact_length() {
    let int2 = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    let int4 = make_ple_int4_sidecar_from_int2(&int2, PLE_ROW_DIM);
    let raw2 = &int2[PLE_INT2_SIDECAR_HEADER_BYTES..];
    let raw4 = &int4[PLE_INT2_SIDECAR_HEADER_BYTES..];

    let groups: &[(&[usize], u8)] = &[(&[0, 1, 2, 3], 8)];
    let embedded = write(parts_with(true, &int2, groups, groups));
    let expected = cpu_sim(&embedded).eval_prompt_logits(&LONG_PROMPT).unwrap();

    let pack2 = external_ple_pack(2, PLE_TOTAL_ROWS);
    let ok_guard = write_temp_ple("raw_int2_exact", raw2);
    let got = load(
        &pack2,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            ple_file: Some(ok_guard.0.clone()),
            ..PackLlmOptions::default()
        },
    )
    .unwrap()
    .eval_prompt_logits(&LONG_PROMPT)
    .unwrap();
    assert_eq!(expected.len(), got.len());
    assert!(
        expected
            .iter()
            .zip(&got)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );

    let err_short = load_external_ple_err(&pack2, "raw_int2_short", &raw2[..raw2.len() - 1]);
    assert!(err_short.contains("wrong magic"), "{err_short}");

    let mut raw2_long = raw2.to_vec();
    raw2_long.push(0);
    let err_long = load_external_ple_err(&pack2, "raw_int2_long", &raw2_long);
    assert!(err_long.contains("wrong magic"), "{err_long}");

    // Headerless INT4 is never accepted, even at exact `rows * row_bytes`.
    let pack4 = external_ple_pack(4, PLE_TOTAL_ROWS);
    let err_int4 = load_external_ple_err(&pack4, "raw_int4_exact", raw4);
    assert!(err_int4.contains("wrong magic"), "{err_int4}");
}

/// Heterogeneous bitwidth expert groups (W4 hot `[0, 2]` + W2 cold `[1, 3]` on `up_bank`, W4 on
/// `down_bank`) run on both `CpuSim` and 4-bank `Mock`.
#[test]
fn heterogeneous_w4_w2_groups_run_on_cpu_sim_and_mock() {
    let ple_sidecar = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    let pack = write(parts_with(
        true,
        &ple_sidecar,
        &[(&[0, 2], 4), (&[1, 3], 2)],
        &[(&[0, 1, 2, 3], 4)],
    ));
    let mut sim = cpu_sim(&pack);
    let logits = sim.eval_prompt_logits(&PROMPT).unwrap();
    assert_eq!(logits.len(), PROMPT.len() * VOCAB);
    assert!(logits.iter().all(|v| v.is_finite()));
    assert_ne!(logits[..VOCAB], logits[VOCAB..2 * VOCAB]);

    let mock = Arc::new(MockDevice::new());
    let mut mock_runner = load_on(&mock, &pack, PackLlmOptions::default()).unwrap();
    assert!(mock_runner.ddr_allocated_bytes() > 0);
    let (last, _, _) = mock_runner.eval_last_logits(&PROMPT).unwrap();
    assert_eq!(last.len(), VOCAB);
    mock_runner.shutdown().unwrap();
    drop(mock_runner);
    assert_eq!(mock.active_ddr_allocations(), 0);
}

/// A pack that cannot run is refused before the device is opened or sees any allocation.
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
        ("layer_00_gdn_qkv_proj", |p| {
            without(p, "layer_00_gdn_in_proj.n40");
        }),
        ("layer_00_gdn_out_proj", |p| {
            without(p, "layer_00_gdn_out_proj.n40");
        }),
        ("layer_01_o_proj", |p| without(p, "layer_01_o_proj.n40")),
        ("lm_head", |p| without(p, "lm_head.n40")),
        ("layer_00_shared_down_proj", |p| {
            without(p, "layer_00_shared_down_proj.n40");
        }),
        ("layer_00_attn_hc_norm", |p| {
            without(p, "layer_00_attn_hc_norm");
        }),
        ("layer_00_gdn_a_log", |p| without(p, "layer_00_gdn_a_log")),
        ("layer_01_ple_key_proj", |p| {
            without(p, "layer_01_ple_key_proj");
        }),
        ("final_hc_mixer_w_up", |p| without(p, "final_hc_mixer_w_up")),
        ("layer_00_moe_router_w", |p| {
            without(p, "layer_00_moe_router_w");
        }),
        ("layer_00_moe_down_g0_weg_b3", |p| {
            without(p, "layer_00_moe_down_g0_weg_b3");
        }),
        ("layer_00_shared_expert_gate", |p| {
            entry(p, "layer_00_shared_expert_gate").data.truncate(8);
        }),
        ("layer_00_moe_gate_up_g0_prm", |p| {
            entry(p, "layer_00_moe_gate_up_g0_prm").data.truncate(4096);
        }),
        ("layer_01_o_proj.n40: input shape", |p| {
            entry(p, "layer_01_o_proj.n40").data = gemm("x", MOE_INTER, H, 1).data;
        }),
        ("lm_head_smooth_inv: this runtime", |p| {
            let extra = SynthEntry::tensor("lm_head_smooth_inv", vec![1], &[1.0]);
            p.entries.push(extra);
        }),
        ("layer_00_moe_router_bias: this runtime", |p| {
            let bias = SynthEntry::tensor(
                "layer_00_moe_router_bias",
                vec![EXPERTS as u64],
                &[0.0; EXPERTS],
            );
            p.entries.push(bias);
        }),
        ("layer_00_moe_router_temperature: this runtime", |p| {
            let extra = SynthEntry::tensor("layer_00_moe_router_temperature", vec![1], &[1.0]);
            p.entries.push(extra);
        }),
        ("layer_02_attn_hc_norm: this runtime", |p| {
            let extra = SynthEntry::tensor("layer_02_attn_hc_norm", vec![1], &[1.0]);
            p.entries.push(extra);
        }),
        ("layer_00_ple_meta.json: this runtime", |p| {
            p.entries.push(SynthEntry::config_json(
                "layer_00_ple_meta.json",
                &p.ple_meta.clone(),
            ));
        }),
        ("PLE table is external", |p| {
            p.ple_meta["embedded_table"] = json!(false);
            without(p, "layer_01_ple_ngram_int2");
        }),
        ("embedded_table is true", |p| {
            without(p, "layer_01_ple_ngram_int2");
        }),
        ("embedded_table is false", |p| {
            p.ple_meta["embedded_table"] = json!(false);
        }),
        ("layer_01_ple_meta.json: this runtime", |p| {
            p.config["text_config"]["ple_layer_ids"] = json!([]);
        }),
        ("layer_01_ple_meta.json: this runtime", |p| {
            p.config["text_config"]
                .as_object_mut()
                .unwrap()
                .remove("ple_layer_ids");
        }),
        ("do not match the model config", |p| {
            p.ple_meta["conv_dilation"] = json!(2);
        }),
        ("ngram_heads_vocab_sizes[0]=0 must be positive", |p| {
            p.ple_meta["ngram_heads_vocab_sizes"][0] = json!(0);
        }),
        ("exceeds total_rows", |p| {
            p.ple_meta["ngram_heads_offsets"][3] = json!(140);
        }),
        ("unsupported version 2 or table_bits 2", |p| {
            p.ple_meta["version"] = json!(2);
        }),
        ("unsupported version 1 or table_bits 3", |p| {
            p.ple_meta["table_bits"] = json!(3);
        }),
        ("not the INT4 table", |p| {
            p.ple_meta["table_bits"] = json!(4);
            entry(p, "layer_01_ple_ngram_int2").name = "layer_01_ple_ngram_int4".to_string();
        }),
        ("not the INT2 table", |p| {
            entry(p, "layer_01_ple_ngram_int2").data[..8].copy_from_slice(&PLE_INT4_SIDECAR_MAGIC);
        }),
        ("PLE INT2 table too short", |p| {
            entry(p, "layer_01_ple_ngram_int2").data.truncate(128);
        }),
        ("expert 3 is missing", |p| {
            p.moe_meta[0]["up_bank"]["groups"][0]["expert_ids"] = json!([0, 1, 2]);
        }),
        ("does not match the model config", |p| {
            p.moe_meta[0]["top_k"] = json!(3);
        }),
        ("unsupported version 2", |p| {
            p.moe_meta[0]["version"] = json!(2);
        }),
        ("unknown variant `sigmoid_with_bias_top_k`", |p| {
            p.moe_meta[0]["scoring"] = json!("sigmoid_with_bias_top_k");
        }),
        ("unknown variant `relu2`", |p| {
            p.moe_meta[0]["activation"] = json!({"kind": "relu2"});
        }),
        ("rope_scaling", |p| {
            p.config["text_config"]["rope_scaling"] = json!({"type": "linear", "factor": 2.0});
        }),
        ("hidden_act", |p| {
            p.config["text_config"]["hidden_act"] = json!("gelu");
        }),
        ("attention_bias", |p| {
            p.config["text_config"]["attention_bias"] = json!(true);
        }),
        ("rope_type", |p| {
            p.config["text_config"]["rope_parameters"]["rope_type"] = json!("yarn");
        }),
        ("unsupported key 'factor'", |p| {
            p.config["text_config"]["rope_parameters"]["factor"] = json!(4.0);
        }),
        ("attn_output_gate must be a boolean", |p| {
            p.config["text_config"]["attn_output_gate"] = json!("false");
        }),
        ("unsupported layer_types", |p| {
            p.config["text_config"]["layer_types"][0] = json!("sliding_attention");
        }),
        ("unsupported output_gate_type", |p| {
            p.config["text_config"]["output_gate_type"] = json!("tanh");
        }),
        ("num_experts_per_tok must be positive", |p| {
            p.config["text_config"]["num_experts_per_tok"] = json!(0);
        }),
        ("does not match the model config", |p| {
            p.config["text_config"]["norm_topk_prob"] = json!(false);
        }),
        ("exceeds limit", |p| {
            p.config["text_config"]["num_hidden_layers"] = json!(1u64 << 60);
        }),
        ("exceeds the pack's", |p| {
            p.config["text_config"]["num_hidden_layers"] = json!(200);
            p.config["text_config"]
                .as_object_mut()
                .unwrap()
                .remove("layer_types");
        }),
        ("weight norms must be positive", |p| {
            entry(p, "layer_00_moe_down_g0_max_w_l2").data[..4].fill(0);
        }),
        ("'shared_expert_intermediate_size'", |p| {
            p.config["text_config"]
                .as_object_mut()
                .unwrap()
                .remove("shared_expert_intermediate_size");
        }),
    ];
    for (want, edit) in cases {
        let mut p = parts();
        edit(&mut p);
        let mock = Arc::new(MockDevice::new());
        let opens_before = TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get);
        let err = load_on(&mock, &write(p), PackLlmOptions::default())
            .err()
            .unwrap_or_else(|| panic!("{want}: accepted"))
            .to_string();
        assert!(err.contains(want), "want {want:?}, got {err:?}");
        assert_eq!(
            TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get),
            opens_before,
            "{want}: device was opened"
        );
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
    // The context holds 16 tokens: a 15-token prompt leaves room for one decode step.
    let ids = r.generate_ids(&long[..15], 8, false).unwrap().generated_ids;
    assert_eq!(ids.len(), 2);
}

/// The callback sees every ID in order, `Break` ends the run after that ID, and the runner then
/// resets its recurrent states and starts the next prompt cleanly.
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
    const HIGH: &str = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>";
    const OFF: &str = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>";

    for name in ["Qwen/Qwen4-35B-A3B", "qwen4_35b_a3b"] {
        let mut p = parts();
        p.config["model_name"] = json!(name);
        let pack = write(p);
        let runner = cpu_sim(&pack);
        assert_eq!(runner.format_chat_prompt("Hi", None), HIGH);
        assert_eq!(runner.format_chat_prompt("Hi", Some(false)), HIGH);
        assert_eq!(runner.format_chat_prompt("Hi", Some(true)), OFF);
        // The Qwen4 template keeps user whitespace verbatim.
        assert_eq!(
            runner.format_chat_prompt(" Hi ", None),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n Hi <|im_end|>\n<|im_start|>assistant\n<think>"
        );
        assert_eq!(
            PackLlmRunner::validate_chat_template_with_thought_stub(&pack.0, None).unwrap(),
            None
        );
        assert_eq!(
            PackLlmRunner::validate_chat_template_with_thought_stub(&pack.0, Some(true)).unwrap(),
            None
        );
        assert_eq!(
            PackLlmRunner::validate_chat_template_with_thought_stub(&pack.0, Some(false)).unwrap(),
            None
        );
    }

    // An unrecognized pack uses the Qwen4 family prompt with a note and refuses `--thought-stub false`.
    let unnamed = write(parts());
    let runner = cpu_sim(&unnamed);
    assert_eq!(runner.format_chat_prompt("Hi", None), HIGH);
    assert_eq!(runner.format_chat_prompt("Hi", Some(false)), HIGH);
    assert_eq!(runner.format_chat_prompt("Hi", Some(true)), OFF);
    let note = PackLlmRunner::validate_chat_template(&unnamed.0)
        .unwrap()
        .expect("unrecognized Qwen4 template should carry a note");
    assert!(note.contains("no known template"), "{note}");
    assert!(
        PackLlmRunner::validate_chat_template_with_thought_stub(&unnamed.0, Some(true))
            .unwrap()
            .is_some()
    );
    assert!(
        PackLlmRunner::validate_chat_template_with_thought_stub(&unnamed.0, Some(false)).is_err()
    );
}

#[test]
fn real_qwen4_config_json_is_accepted_and_unknown_rope_keys_are_refused() {
    // Exact `model/config.json` from Qwen4-35B-A3B.
    const REAL_CONFIG_JSON: &str = r#"{
  "architectures": [
    "Qwen4MoeForConditionalGeneration"
  ],
  "image_token_id": 248056,
  "language_model_only": false,
  "model_type": "qwen4_moe",
  "text_config": {
    "attention_bias": false,
    "attention_dropout": 0.0,
    "bos_token_id": 248044,
    "dtype": "bfloat16",
    "eos_token_id": 248044,
    "full_attention_interval": 4,
    "hc_count": 4,
    "hc_lowrank": 256,
    "head_dim": 256,
    "heads_per_ngram": 8,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 128,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 4,
    "initializer_range": 0.02,
    "layer_types": [
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention"
    ],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "make_ngram_vocab_size_divisible_by": 512,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 1048576,
    "model_type": "qwen4_moe_text",
    "moe_intermediate_size": 512,
    "mtp": {
      "hybrid": true,
      "layer_types": [
        "full_attention"
      ],
      "mtp_use_hidden_state_from_layer": null,
      "num_hidden_layers": 1,
      "rope_theta": 10000000
    },
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": false,
    "ngram_size": 3,
    "ngram_vocab_size_base": 10000000,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 40,
    "num_key_value_heads": 2,
    "output_gate_type": "sigmoid",
    "output_router_logits": false,
    "pad_token_id": null,
    "partial_rotary_factor": 0.25,
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 2048,
    "ple_layer_ids": [
      2
    ],
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
      "mrope_interleaved": true,
      "mrope_section": [
        11,
        11,
        10
      ],
      "partial_rotary_factor": 0.25,
      "rope_theta": 10000000,
      "rope_type": "default"
    },
    "router_aux_loss_coef": 0.001,
    "shared_expert_intermediate_size": 512,
    "split_ngram_parts": 128,
    "tie_word_embeddings": false,
    "use_cache": true,
    "vocab_size": 248320
  },
  "tie_word_embeddings": false,
  "transformers_version": "5.26.0.dev0",
  "video_token_id": 248057,
  "vision_config": {
    "deepstack_visual_indexes": [],
    "depth": 27,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 4304,
    "model_type": "qwen4_moe_vision",
    "num_heads": 16,
    "num_position_embeddings": 2304,
    "out_hidden_size": 2048,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2
  },
  "vision_end_token_id": 248054,
  "vision_start_token_id": 248053
}"#;
    const REAL_ROPE_PARAMETERS_JSON: &str = r#"{
      "mrope_interleaved": true,
      "mrope_section": [
        11,
        11,
        10
      ],
      "partial_rotary_factor": 0.25,
      "rope_theta": 10000000,
      "rope_type": "default"
    }"#;

    let real_cfg: Value = serde_json::from_str(REAL_CONFIG_JSON).unwrap();
    let pack = write_synthetic_pack_full(
        ArchFamily::Qwen4MoE,
        real_cfg.clone(),
        false,
        None,
        &[],
        &[FEATURE_A16_S8S8_V1],
        FLAG_HAS_A16_ACTIVATIONS,
    );
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let arch = reader.xylo_ext().xylo_arch.as_ref().unwrap();
    let cfg = Qwen4MoEPackConfig::from_pack(&reader, arch, None).unwrap();
    assert_eq!(cfg.hidden_size, 2048);
    assert_eq!(cfg.num_hidden_layers, 40);
    assert_eq!(cfg.vocab_size, 248_320);
    assert_eq!(cfg.rotary_dim, 64);
    assert_eq!(cfg.rope_theta, 10_000_000.0);
    assert_eq!(cfg.ple_layer_ids, vec![2]);
    assert_eq!(cfg.ple_embed_dim, 2048);
    assert_eq!(cfg.ple_conv_kernel_size, 4);
    assert_eq!(cfg.ple_conv_dilation, 3);
    assert_eq!(cfg.ngram_size, 3);
    assert_eq!(cfg.heads_per_ngram, 8);
    assert_eq!(
        text_arena_requirements(&reader).unwrap(),
        (4096 * 2, 248_320 * 2)
    );

    // A full runnable pack carrying the exact real `rope_parameters` block (and default `rope_scaling`) loads cleanly.
    let rope_block: Value = serde_json::from_str(REAL_ROPE_PARAMETERS_JSON).unwrap();
    let mut p = parts();
    p.config["text_config"]["rope_parameters"] = rope_block.clone();
    p.config["text_config"]["rope_scaling"] = rope_block;
    let _ = cpu_sim(&write(p));

    // Unknown keys inside `rope_parameters` (with or without `rope_type`) and invalid `rope_scaling` are refused.
    for (field, bad, want) in [
        (
            "rope_parameters",
            json!({"rope_type": "default", "factor": 4.0}),
            "unsupported key 'factor'",
        ),
        (
            "rope_parameters",
            json!({"factor": 4.0}),
            "unsupported key 'factor'",
        ),
        (
            "rope_parameters",
            json!({"rope_type": "default", "mrope_section": [11, 11, 10], "unexpected": true}),
            "unsupported key 'unexpected'",
        ),
        (
            "rope_parameters",
            json!("default"),
            "rope_parameters must be an object",
        ),
        (
            "rope_scaling",
            json!({"mrope_section": [11, 11, 10]}),
            "rope_scaling must specify rope_type or type",
        ),
        (
            "rope_scaling",
            json!({"rope_type": "default", "factor": 2.0}),
            "unsupported key 'factor'",
        ),
    ] {
        let mut cfg_val = real_cfg.clone();
        cfg_val["text_config"][field] = bad;
        let bad_pack = write_synthetic_pack_full(
            ArchFamily::Qwen4MoE,
            cfg_val,
            false,
            None,
            &[],
            &[FEATURE_A16_S8S8_V1],
            FLAG_HAS_A16_ACTIVATIONS,
        );
        let r = N40PackArchive::open(&bad_pack.0).unwrap();
        let err = text_arena_requirements(&r)
            .expect_err("bad RoPE config should be refused")
            .to_string();
        assert!(err.contains(want), "want {want:?}, got {err:?}");
    }
}

#[test]
fn arena_requirements_includes_hidden_size_in_output() {
    let cfg = json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "hidden_size": 4096,
            "num_hidden_layers": 2,
            "vocab_size": 512,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128
        }
    });
    let pack = write_synthetic_pack_full(
        ArchFamily::Qwen4MoE,
        cfg,
        false,
        None,
        &[],
        &[FEATURE_A16_S8S8_V1],
        FLAG_HAS_A16_ACTIVATIONS,
    );
    let reader = N40PackArchive::open(&pack.0).unwrap();
    assert_eq!(
        text_arena_requirements(&reader).unwrap(),
        (4096 * 2, 4096 * 2)
    );
}

#[test]
fn ple_meta_without_version_or_table_bits_defaults_to_v1_int2() {
    let baseline = write(parts());
    let mut p = parts();
    let obj = p.ple_meta.as_object_mut().unwrap();
    obj.remove("version");
    obj.remove("table_bits");
    let defaulted = write(p);

    let want = cpu_sim(&baseline).eval_prompt_logits(&LONG_PROMPT).unwrap();
    let got = cpu_sim(&defaulted)
        .eval_prompt_logits(&LONG_PROMPT)
        .unwrap();
    assert_eq!(want.len(), got.len());
    assert!(
        want.iter()
            .zip(&got)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

/// `text_arena_requirements` and `pack-probe --m1-stages` accept both a full Qwen4-MoE pack and
/// a reduced single-projection Qwen4-MoE pack.
#[test]
fn m1_probe_accepts_qwen4_moe_pack() {
    let full = write(parts());
    let reader = N40PackArchive::open(&full.0).unwrap();
    let (max_in, max_out) = text_arena_requirements(&reader).unwrap();
    // Max input: H/GDN_VAL_DIM/Q_DIM = 512 A16 elements = 1024 B; max output: GDN_IN_DIM/QKV_DIM = 1536 A16 = 3072 B.
    assert_eq!((max_in, max_out), (H * 2, GDN_IN_DIM * 2));

    let opts = crate::ProbeOptions {
        backend: PackBackend::Mock,
        rows: 1,
        m1_stages: true,
        timeout_ms: 1000,
        num_banks: 4,
        seed: 1,
        repeats: 2,
        dma_noise_bytes: 0,
        dma_noise_reps: 0,
        scratch_bank: None,
        modes: vec!["seq".into()],
        reference_dir: None,
        write_reference: false,
        dump_failed_dir: None,
        placement: None,
    };
    let report =
        crate::probe_pack_projections(&full.0, &["layer_01_o_proj".into()], &opts).unwrap();
    assert_eq!(report.stopped, None);
    assert_eq!(report.records.len(), 2);
    assert!(
        report
            .records
            .iter()
            .all(|r| r.exact && r.raw_mismatches == 0)
    );

    // Reduced pack with 40-layer config.json and only one projection entry.
    let mut cfg = parts().config;
    cfg["text_config"]["num_hidden_layers"] = json!(40);
    cfg["text_config"]
        .as_object_mut()
        .unwrap()
        .remove("layer_types");
    let reduced = write_synthetic_pack_full(
        ArchFamily::Qwen4MoE,
        cfg,
        false,
        None,
        &[gemm("layer_03_o_proj.n40", Q_DIM, H, 7)],
        &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    );
    let report =
        crate::probe_pack_projections(&reduced.0, &["layer_03_o_proj".into()], &opts).unwrap();
    assert_eq!(report.stopped, None);
    assert_eq!(report.records.len(), 2);
    assert!(
        report
            .records
            .iter()
            .all(|r| r.exact && r.raw_mismatches == 0)
    );
}

#[test]
fn host_matrix_q8_matches_scalar_and_threads_bit_exact() {
    use crate::host_simd::{SimdLevel, supported_simd_levels, with_simd_level};

    for &cols in &[1usize, 15, 16, 17, 255, 256, 8192] {
        let rows = if cols == 8192 { 17 } else { 13 };
        let data: Vec<i8> = (0..rows * cols)
            .map(|i| (((i.wrapping_mul(41).wrapping_add(11)) & 0xff) as u8) as i8)
            .collect();
        let scales: Vec<f32> = (0..rows).map(|r| 0.005 + (r as f32) * 0.003125).collect();
        let x: Vec<f32> = (0..cols)
            .map(|c| (((c.wrapping_mul(29) + 7) % 101) as f32 - 50.0) * 0.03125)
            .collect();
        let mat = HostMatrix::Q8 {
            data,
            scales,
            rows,
            cols,
        };

        let mut scalar_out = vec![0.0f32; rows];
        with_simd_level(SimdLevel::Scalar, || {
            mat.matvec_into_with_threads(&x, &mut scalar_out, 1);
        });
        for level in supported_simd_levels() {
            let mut got = vec![0.0f32; rows];
            with_simd_level(level, || {
                mat.matvec_into_with_threads(&x, &mut got, 1);
            });
            for (r, (&a, &b)) in got.iter().zip(&scalar_out).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "HostMatrix::Q8 {level:?} cols={cols} row={r}"
                );
            }
        }

        let mut out1 = vec![0.0f32; rows];
        let mut out4 = vec![0.0f32; rows];
        mat.matvec_into_with_threads(&x, &mut out1, 1);
        mat.matvec_into_with_threads(&x, &mut out4, 4);
        for (r, (&a, &b)) in out4.iter().zip(&out1).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "HostMatrix::Q8 threads 1 vs 4 cols={cols} row={r}"
            );
        }
    }
}

fn qwen35_moe_parts() -> Parts {
    let wave = |len: usize, f: f32, scale: f32| -> Vec<f32> {
        (0..len).map(|i| (i as f32 * f).sin() * scale).collect()
    };
    let layer_types = ["linear_attention", "full_attention"];
    let mut text_config = json!({
        "model_type": "qwen3_5_moe_text",
        "hidden_act": "silu",
        "attention_bias": false,
        "hidden_size": H,
        "num_hidden_layers": layer_types.len(),
        "vocab_size": VOCAB,
        "rms_norm_eps": 1e-6,
        "layer_types": layer_types,
        "linear_num_key_heads": HK,
        "linear_num_value_heads": HV,
        "linear_key_head_dim": DK,
        "linear_value_head_dim": DV,
        "linear_conv_kernel_dim": GDN_CK,
        "num_attention_heads": ATTN_HEADS,
        "num_key_value_heads": ATTN_KV_HEADS,
        "head_dim": HEAD_DIM,
        "attn_output_gate": true,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {
            "mrope_interleaved": true,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000.0,
            "rope_type": "default"
        }
    });
    let mut moe_cfg = json!({
        "num_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "moe_intermediate_size": MOE_INTER,
        "shared_expert_intermediate_size": SHARED_INTER,
        "bos_token_id": 0u32,
        "eos_token_id": 1u32
    });
    text_config
        .as_object_mut()
        .unwrap()
        .append(moe_cfg.as_object_mut().unwrap());
    let config = json!({
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": text_config
    });

    let groups: &[(&[usize], u8)] = &[(&[0usize, 1usize, 2usize, 3usize], 8u8)];
    let mut entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![VOCAB as u64, H as u64],
            &wave(VOCAB * H, 0.013, 0.5),
        ),
        gemm("lm_head.n40", H, VOCAB, 1),
    ];

    let mut moe_meta = vec![Value::Null; layer_types.len()];
    for (l, (layer_meta, layer_type)) in moe_meta.iter_mut().zip(layer_types).enumerate() {
        let lp = format!("layer_{l:02}");
        entries.push(SynthEntry::tensor(
            format!("{lp}_input_layernorm"),
            vec![H as u64],
            &[1.0f32; H],
        ));
        if layer_type == "linear_attention" {
            entries.extend([
                gemm(&format!("{lp}_gdn_in_proj.n40"), H, GDN_IN_DIM, 10 + l * 2),
                SynthEntry::tensor(
                    format!("{lp}_gdn_in_proj_a"),
                    vec![HV as u64, H as u64],
                    &wave(HV * H, 0.071, 0.03),
                ),
                SynthEntry::tensor(
                    format!("{lp}_gdn_in_proj_b"),
                    vec![HV as u64, H as u64],
                    &wave(HV * H, 0.083, 0.03),
                ),
                SynthEntry::tensor(
                    format!("{lp}_gdn_conv1d"),
                    vec![GDN_CONV_DIM as u64, GDN_CK as u64],
                    &wave(GDN_CONV_DIM * GDN_CK, 0.097, 0.04),
                ),
                SynthEntry::tensor(format!("{lp}_gdn_a_log"), vec![HV as u64], &[-1.2f32; HV]),
                SynthEntry::tensor(format!("{lp}_gdn_dt_bias"), vec![HV as u64], &[-0.4f32; HV]),
                SynthEntry::tensor(format!("{lp}_gdn_norm"), vec![DV as u64], &[1.0f32; DV]),
                gemm(
                    &format!("{lp}_gdn_out_proj.n40"),
                    GDN_VAL_DIM,
                    H,
                    11 + l * 2,
                ),
            ]);
        } else {
            entries.extend([
                gemm(&format!("{lp}_qkv_proj.n40"), H, QKV_DIM, 20),
                SynthEntry::tensor(
                    format!("{lp}_q_norm"),
                    vec![HEAD_DIM as u64],
                    &[1.0f32; HEAD_DIM],
                ),
                SynthEntry::tensor(
                    format!("{lp}_k_norm"),
                    vec![HEAD_DIM as u64],
                    &[1.0f32; HEAD_DIM],
                ),
                gemm(&format!("{lp}_o_proj.n40"), Q_DIM, H, 21),
            ]);
        }
        entries.push(SynthEntry::tensor(
            format!("{lp}_post_attention_layernorm"),
            vec![H as u64],
            &[1.0f32; H],
        ));

        let (up_bank, up_entries) =
            expert_bank(l, "gate_up", H, 2 * MOE_INTER, groups, 100 + l * 40);
        let (down_bank, down_entries) = expert_bank(l, "down", MOE_INTER, H, groups, 200 + l * 40);
        *layer_meta = json!({
            "version": 1u32,
            "num_experts": EXPERTS,
            "top_k": TOP_K,
            "moe_intermediate_size": MOE_INTER,
            "shared_intermediate_size": SHARED_INTER,
            "routed_scaling_factor": 1.0f32,
            "norm_topk_prob": true,
            "scoring": "softmax_top_k",
            "activation": {"kind": "swiglu"},
            "up_bank": up_bank,
            "down_bank": down_bank,
        });
        entries.extend([
            SynthEntry::tensor(
                format!("{lp}_moe_router_w"),
                vec![EXPERTS as u64, H as u64],
                &wave(EXPERTS * H, 0.71 + l as f32 * 0.13, 0.1),
            ),
            SynthEntry::tensor(
                format!("{lp}_shared_expert_gate"),
                vec![H as u64],
                &wave(H, 0.37 + l as f32 * 0.11, 0.08),
            ),
            gemm(
                &format!("{lp}_shared_gate_up_proj.n40"),
                H,
                2 * SHARED_INTER,
                30 + l,
            ),
            gemm(
                &format!("{lp}_shared_down_proj.n40"),
                SHARED_INTER,
                H,
                40 + l,
            ),
        ]);
        entries.extend(up_entries);
        entries.extend(down_entries);
    }

    entries.push(SynthEntry::tensor(
        "final_norm",
        vec![H as u64],
        &[1.0f32; H],
    ));

    Parts {
        config,
        moe_meta,
        ple_meta: Value::Null,
        ple_layers: Vec::new(),
        entries,
    }
}

fn write_qwen35_moe(p: Parts) -> TempPack {
    write_qwen35_prefill(p, false)
}

fn write_qwen35_prefill(mut p: Parts, wide: bool) -> TempPack {
    let mut features = vec![FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1];
    if wide {
        features.push(FEATURE_VARIANT_IO_V1);
        add_layer_prefill_programs(&mut p.entries);
    }
    for (l, meta) in p.moe_meta.into_iter().enumerate() {
        p.entries.push(SynthEntry::config_json(
            format!("layer_{l:02}_moe_meta.json"),
            &meta,
        ));
    }
    write_synthetic_pack_full(
        ArchFamily::Qwen35MoE,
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

#[test]
fn qwen35_moe_loads_and_matches_prefill_step_and_mock() {
    let pack = write_qwen35_moe(qwen35_moe_parts());
    let reader = N40PackArchive::open(&pack.0).unwrap();
    assert_eq!(
        text_arena_requirements(&reader).unwrap(),
        (H * 2, GDN_IN_DIM * 2)
    );

    let mut direct = Qwen4MoEPackRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 32,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    assert_eq!(direct.arch_family(), ArchFamily::Qwen35MoE);
    assert!(!direct.config().uses_hyper_connections());
    assert!(!direct.config().uses_sigmoid_gdn_gate());
    assert!(direct.config().ple_layer_ids.is_empty());

    let mut npu_ns = 0u64;
    let prefill_last = direct
        .prefill_tokens(&PROMPT, true, &mut npu_ns)
        .unwrap()
        .unwrap();
    assert_eq!(prefill_last.len(), VOCAB);
    assert!(prefill_last.iter().all(|v| v.is_finite()));

    direct.reset();
    let mut step_all = Vec::with_capacity(PROMPT.len() * VOCAB);
    for (pos, &tid) in PROMPT.iter().enumerate() {
        let row = direct
            .step_token(tid as usize, pos, true, &mut npu_ns)
            .unwrap()
            .unwrap();
        step_all.extend_from_slice(&row);
    }
    let step_last = &step_all[(PROMPT.len() - 1) * VOCAB..];
    for (&a, &b) in prefill_last.iter().zip(step_last.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let eval_all = direct.eval_prompt(&PROMPT).unwrap();
    assert_eq!(eval_all.len(), step_all.len());
    for (&a, &b) in eval_all.iter().zip(step_all.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // GDN recurrent state evolves across repeated tokens even without Host PLE.
    let repeat = direct.eval_prompt(&[5u32, 5u32]).unwrap();
    let max_diff = repeat[..VOCAB]
        .iter()
        .zip(&repeat[VOCAB..])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff > 1e-6, "GDN state did not evolve: {max_diff}");

    let mut sim = cpu_sim(&pack);
    assert_eq!(sim.arch_family(), ArchFamily::Qwen35MoE);
    let want_ids = sim.generate_ids(&PROMPT, 4, false).unwrap().generated_ids;

    let mock = Arc::new(MockDevice::new());
    mock.set_exec_model(Duration::from_micros(200), true);
    let mut runner = load_on(&mock, &pack, PackLlmOptions::default()).unwrap();
    assert_eq!(runner.arch_family(), ArchFamily::Qwen35MoE);
    mock.set_compute_hook(weight_reading_gemm_hook());
    assert_eq!(runner.eval_prompt_logits(&PROMPT).unwrap(), eval_all);
    let report = runner.generate_ids(&PROMPT, 4, false).unwrap();
    assert_eq!(report.arch_family, "Qwen35MoE");
    assert_eq!(report.generated_ids, want_ids);
    runner.shutdown().unwrap();
    drop(runner);
    assert_eq!(mock.active_ddr_allocations(), 0);
}

#[test]
fn qwen35_moe_rejects_ple_file_hc_and_missing_norms_while_qwen4_still_needs_ple() {
    let valid_q35 = write_qwen35_moe(qwen35_moe_parts());
    let ple_bytes = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    let ple_guard = write_temp_ple("q35_refused", &ple_bytes);

    let mock = Arc::new(MockDevice::new());
    let opens_before = TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get);
    let err = match load_on(
        &mock,
        &valid_q35,
        PackLlmOptions {
            ple_file: Some(ple_guard.0.clone()),
            ..PackLlmOptions::default()
        },
    ) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("Qwen35MoE must refuse --ple-file"),
    };
    assert!(err.contains("--ple-file"), "got {err:?}");
    assert_eq!(
        TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get),
        opens_before
    );

    fn without(p: &mut Parts, name: &str) {
        let n = p.entries.len();
        p.entries.retain(|e| e.name != name);
        assert_eq!(p.entries.len(), n - 1, "{name}");
    }
    type Edit = fn(&mut Parts);
    let bad_q35_cases: &[(&str, Edit)] = &[
        ("hc_count", |p| {
            p.config["text_config"]["hc_count"] = json!(4u32);
        }),
        ("ple_layer_ids", |p| {
            p.config["text_config"]["ple_layer_ids"] = json!([2u32]);
        }),
        ("layer_00_input_layernorm", |p| {
            without(p, "layer_00_input_layernorm");
        }),
        ("layer_00_post_attention_layernorm", |p| {
            without(p, "layer_00_post_attention_layernorm");
        }),
        ("final_norm", |p| {
            without(p, "final_norm");
        }),
        ("layer_00_attn_hc_norm", |p| {
            p.entries.push(SynthEntry::tensor(
                "layer_00_attn_hc_norm",
                vec![H as u64],
                &[1.0f32; H],
            ));
        }),
    ];
    for (want, edit) in bad_q35_cases {
        let mut p = qwen35_moe_parts();
        edit(&mut p);
        let mock = Arc::new(MockDevice::new());
        let opens = TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get);
        let msg = match load_on(&mock, &write_qwen35_moe(p), PackLlmOptions::default()) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{want}: unexpectedly accepted"),
        };
        assert!(msg.contains(want), "want {want:?}, got {msg:?}");
        assert_eq!(TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get), opens);
    }

    // A Qwen4-MoE pack with `ple_layer_ids = [2]` still requires its PLE table.
    let q4_ext = external_ple_pack(2u8, PLE_TOTAL_ROWS);
    let q4_err = match load(
        &q4_ext,
        PackLlmOptions {
            backend: PackBackend::CpuSim,
            ple_file: None,
            ..PackLlmOptions::default()
        },
    ) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("Qwen4MoE external PLE pack must require --ple-file"),
    };
    assert!(q4_err.contains("PLE table is external"), "got {q4_err:?}");
}

#[test]
fn real_qwen36_config_json_parses_with_silu_gdn_and_plain_residuals() {
    assert_eq!(
        serde_json::to_string(&ArchFamily::Qwen35MoE).unwrap(),
        "\"Qwen35MoE\""
    );
    const REAL_QWEN36_CONFIG_JSON: &str = r#"{
  "architectures": ["Qwen3_5MoeForConditionalGeneration"],
  "image_token_id": 248056,
  "model_type": "qwen3_5_moe",
  "text_config": {
    "attention_bias": false,
    "attention_dropout": 0.0,
    "attn_output_gate": true,
    "bos_token_id": 248044,
    "dtype": "bfloat16",
    "eos_token_id": 248044,
    "full_attention_interval": 4,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144,
    "model_type": "qwen3_5_moe_text",
    "moe_intermediate_size": 512,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 40,
    "num_key_value_heads": 2,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
      "mrope_interleaved": true,
      "mrope_section": [11, 11, 10],
      "partial_rotary_factor": 0.25,
      "rope_theta": 10000000,
      "rope_type": "default"
    },
    "shared_expert_intermediate_size": 512,
    "tie_word_embeddings": false,
    "vocab_size": 248320
  },
  "tie_word_embeddings": false
}"#;
    let real_cfg: Value = serde_json::from_str(REAL_QWEN36_CONFIG_JSON).unwrap();
    let pack = write_synthetic_pack_full(
        ArchFamily::Qwen35MoE,
        real_cfg,
        false,
        None,
        &[],
        &[FEATURE_A16_S8S8_V1],
        FLAG_HAS_A16_ACTIVATIONS,
    );
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let arch = reader.xylo_ext().xylo_arch.as_ref().unwrap();
    let cfg = Qwen4MoEPackConfig::from_pack(&reader, arch, None).unwrap();
    assert_eq!(cfg.arch_family, ArchFamily::Qwen35MoE);
    assert!(!cfg.uses_hyper_connections());
    assert!(!cfg.uses_sigmoid_gdn_gate());
    assert_eq!(cfg.hidden_size, 2048);
    assert_eq!(cfg.num_hidden_layers, 40);
    assert_eq!(cfg.vocab_size, 248_320);
    assert_eq!(cfg.rotary_dim, 64);
    assert_eq!(cfg.rope_theta, 10_000_000.0);
    assert!(cfg.attn_output_gate);
    assert!(cfg.ple_layer_ids.is_empty());
    assert_eq!(
        text_arena_requirements(&reader).unwrap(),
        (4096 * 2, 248_320 * 2)
    );
}

/// `--expert-budget-mib` on `MockDevice` (strict busy-DMA check + weight-reading GEMM hook) gives
/// bit-equal logits and generated tokens to `--cpu-sim` and no-budget `MockDevice`, across
/// multi-block (`> 64` rows) prompts and mixed width groups, and reports streaming counters.
#[test]
fn expert_budget_mib_matches_cpu_sim_and_no_budget_bit_exact() {
    let ple = make_ple_int2_sidecar(PLE_TOTAL_ROWS, PLE_ROW_DIM);
    // Mixed width groups: 8-bit and 4-bit experts; total fixed expert DDR is ~3.0 MiB across
    // 2 layers while a 2-slot pool needs ~0.81 MiB.
    let pack = write(parts_with(
        true,
        &ple,
        &[(&[0usize, 1usize], 8u8), (&[2usize, 3usize], 4u8)],
        &[(&[0usize, 1usize], 8u8), (&[2usize, 3usize], 4u8)],
    ));
    // 68 tokens (> 64 rows) exercises two prompt blocks (64 + 4 rows) and multi-round streaming.
    let prompt: Vec<u32> = (0usize..68usize)
        .map(|i| (2usize + (i * 19usize + 7usize) % (VOCAB - 4usize)) as u32)
        .collect();

    // Zero budget is refused before opening any device.
    let open_before = TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get);
    let err = PackLlmRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::Mock,
            max_seq_len: 96usize,
            expert_budget_mib: Some(0u64),
            ..PackLlmOptions::default()
        },
    )
    .map(|_| ())
    .expect_err("zero expert budget must be refused");
    assert!(err.to_string().contains("expert-budget-mib"), "{err}");
    assert_eq!(TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get), open_before);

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
        let rep = runner.generate_ids(&prompt, 3usize, false).unwrap();
        runner.shutdown().unwrap();
        drop(runner);
        assert_eq!(mock.active_ddr_allocations(), 0usize);
        (logits, rep)
    };

    let (no_budget_logits, no_budget_rep) = run_mock(None);
    assert!(no_budget_rep.expert_stream.is_none());
    for (i, (&g, &w)) in no_budget_logits.iter().zip(&want_logits).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "no-budget mock[{i}]: {g} != {w}");
    }
    assert_eq!(no_budget_rep.generated_ids, want_rep.generated_ids);

    // Budget 1 MiB (2 pool slots) and 2 MiB (4 pool slots): all experts live in one LRU pool.
    for budget_mib in [1u64, 2u64] {
        let (got_logits, rep) = run_mock(Some(budget_mib));
        for (i, (&g, &w)) in got_logits.iter().zip(&want_logits).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "budget={budget_mib} MiB logits[{i}]: {g} != {w}"
            );
        }
        assert_eq!(rep.generated_ids, want_rep.generated_ids);
        assert_eq!(rep.last_logits_top5, want_rep.last_logits_top5);
        assert!(
            rep.ddr_allocated_mib < no_budget_rep.ddr_allocated_mib,
            "budget={budget_mib} MiB should allocate less DDR ({:.2} vs {:.2} MiB)",
            rep.ddr_allocated_mib,
            no_budget_rep.ddr_allocated_mib
        );
        let stream = rep
            .expert_stream
            .as_ref()
            .expect("budgeted run must report expert_stream counters");
        assert!(
            stream.prefill.misses > 0u64,
            "budget={budget_mib}: expected prefill misses"
        );
        assert!(
            stream.prefill.bytes_streamed > 0u64,
            "budget={budget_mib}: expected prefill bytes_streamed"
        );
        assert!(stream.prefill.copy_ms_per_tok >= 0.0f64);
        assert_eq!(
            stream.decode.hits + stream.decode.misses,
            (rep.generated_tokens.saturating_sub(1usize) * 2usize * TOP_K) as u64
        );
        assert!(stream.decode.copy_ms_per_tok >= 0.0f64);
        if budget_mib == 1u64 {
            assert!(
                stream.decode.misses > 0u64 && stream.decode.bytes_streamed > 0u64,
                "budget=1 MiB (2 slots) must stream experts during decode"
            );
        }
        let json_val = serde_json::to_value(&rep).unwrap();
        let es = json_val
            .get("expert_stream")
            .expect("JSON must contain expert_stream");
        for (phase_name, phase) in [("prefill", &stream.prefill), ("decode", &stream.decode)] {
            let obj = &es[phase_name];
            assert_eq!(obj["hits"].as_u64(), Some(phase.hits));
            assert_eq!(obj["misses"].as_u64(), Some(phase.misses));
            assert_eq!(obj["bytes_streamed"].as_u64(), Some(phase.bytes_streamed));
            assert!(obj["copy_ms_per_tok"].as_f64().is_some());
        }
    }

    // Budget 4 MiB fits every expert (~3.0 MiB): stays on the unpooled fixed path.
    let (fit_logits, fit_rep) = run_mock(Some(4u64));
    for (i, (&g, &w)) in fit_logits.iter().zip(&want_logits).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "all-fit logits[{i}]: {g} != {w}");
    }
    assert!(fit_rep.expert_stream.is_none());
    assert_eq!(
        fit_rep.ddr_allocated_mib.to_bits(),
        no_budget_rep.ddr_allocated_mib.to_bits()
    );
}

fn prefill_prompt(len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| ((i * 29 + i / 7 + 3) % VOCAB) as u32)
        .collect()
}

fn assert_prefill_state_eq(a: &Qwen4MoEPackRunner, b: &Qwen4MoEPackRunner) {
    for (a, b) in a.kv_caches.iter().zip(&b.kv_caches) {
        a.assert_same_contents(b);
    }
    for (a, b) in a.gdn_states.iter().zip(&b.gdn_states) {
        assert_prefill_bits_eq(&a.state, &b.state);
        assert_prefill_bits_eq(&a.conv_hist, &b.conv_hist);
    }
    for (a, b) in a.ple_states.iter().zip(&b.ple_states) {
        assert_eq!(a.prev_context, b.prev_context);
        assert_prefill_bits_eq(&a.conv_ring, &b.conv_ring);
    }
}

fn load_prefill_mock(pack: &TempPack, mock: &Arc<MockDevice>) -> Qwen4MoEPackRunner {
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
    let loaded = Qwen4MoEPackRunner::load(
        &pack.0,
        PackLlmOptions {
            backend: PackBackend::Mock,
            dispatch_stats: true,
            max_seq_len: 134,
            kv_compact: true,
            ..PackLlmOptions::default()
        },
    );
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
    loaded.unwrap()
}

fn compare_prefill(
    plain: &mut Qwen4MoEPackRunner,
    wide: &mut Qwen4MoEPackRunner,
    ids: &[u32],
    prepare: impl Fn(),
) {
    let len = ids.len();
    let expected = plain.eval_prompt_logits(ids).unwrap();
    assert!(expected.iter().any(|&v| v != 0.0));
    prepare();
    assert_prefill_bits_eq(&expected, &wide.eval_prompt_logits(ids).unwrap());
    assert_prefill_state_eq(plain, wide);

    let expected_last = &expected[(len - 1) * VOCAB..];
    prepare();
    assert_prefill_bits_eq(expected_last, &wide.eval_last_logits(ids).unwrap().0);
    assert_prefill_state_eq(plain, wide);

    prepare();
    let last = wide.prefill_tokens(ids, true, &mut 0).unwrap().unwrap();
    assert_prefill_bits_eq(expected_last, &last);
    assert_prefill_state_eq(plain, wide);
    if wide.prefill_rows > 1 {
        for (a, b) in plain.layers.iter().zip(&wide.layers) {
            assert_eq!(decode_residents(&a.moe), decode_residents(&b.moe));
        }
    }

    let decode = |r: &mut Qwen4MoEPackRunner| r.step_token(17, len, true, &mut 0).unwrap().unwrap();
    assert_prefill_bits_eq(&decode(plain), &decode(wide));
    assert_prefill_state_eq(plain, wide);

    let a = plain.generate_ids(ids, 2, false).unwrap();
    prepare();
    let b = wide.generate_ids(ids, 2, false).unwrap();
    assert_eq!(a.generated_ids, b.generated_ids);
    assert!(a.moe_prefill.is_none());
    let blocks = ids.chunks(64).filter(|chunk| chunk.len() > 1).count();
    let chunks =
        (wide.prefill_rows > 1 && blocks > 0).then_some((blocks * wide.layers.len()) as u64);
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
            (routed * TOP_K * wide.layers.len()) as u64
        );
        if len >= 63 {
            assert!(stats.calls_m8 > 0);
        } else {
            assert!(stats.calls_m4 > 0);
        }
    }
    let (a_dispatch, b_dispatch) = (a.dispatch.unwrap(), b.dispatch.unwrap());
    assert_eq!(a_dispatch.decode.dispatches, b_dispatch.decode.dispatches);
    if wide.prefill_rows == 1 {
        assert_eq!(a_dispatch.prefill.dispatches, b_dispatch.prefill.dispatches);
    }
    let token = *a.generated_ids.last().unwrap() as usize;
    let pos = len + a.generated_ids.len() - 1;
    let continue_decode =
        |r: &mut Qwen4MoEPackRunner| r.step_token(token, pos, true, &mut 0).unwrap().unwrap();
    assert_prefill_bits_eq(&continue_decode(plain), &continue_decode(wide));
    assert_prefill_state_eq(plain, wide);
}

fn compare_prefill_packs(old: &TempPack, wide: &TempPack) {
    let old_mock = Arc::new(MockDevice::with_strict_dma());
    old_mock.set_compute_hook(weight_reading_gemm_hook());
    let mock = Arc::new(MockDevice::with_strict_dma());
    let (mut plain, mut wide) = with_program_limit(Some(0), || {
        (
            load_prefill_mock(old, &old_mock),
            load_prefill_mock(wide, &mock),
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
    for len in PREFILL_LENGTHS.into_iter().chain([1]) {
        let ids = prefill_prompt(len);
        compare_prefill(&mut plain, &mut wide, &ids, || {
            let mut pending = pending.lock().unwrap();
            assert!(pending.is_empty());
            pending.extend(
                ids.chunks(64)
                    .filter(|chunk| chunk.len() > 1)
                    .flat_map(|chunk| std::iter::repeat_n(chunk.len(), 8)),
            );
        });
        assert!(pending.lock().unwrap().is_empty());
    }
}

#[test]
fn qwen35_batched_prefill_matches_one_row() {
    let old = write_qwen35_moe(qwen35_moe_parts());
    let wide = write_qwen35_prefill(qwen35_moe_parts(), true);
    compare_prefill_packs(&old, &wide);
}

fn compare_prefill_fallback(old: &TempPack, wide: &TempPack) {
    let old_mock = Arc::new(MockDevice::with_strict_dma());
    old_mock.set_compute_hook(weight_reading_gemm_hook());
    let mock = Arc::new(MockDevice::with_strict_dma());
    limit_prefill_memory(&mock);
    mock.set_compute_hook(weight_reading_gemm_hook());
    let mut plain = load_prefill_mock(old, &old_mock);
    let mut limited = load_prefill_mock(wide, &mock);
    assert_eq!((plain.prefill_rows, limited.prefill_rows), (1, 1));
    compare_prefill(&mut plain, &mut limited, &prefill_prompt(65), || {});
}

#[test]
fn qwen35_batched_prefill_falls_back_when_card_memory_is_short() {
    let old = write_qwen35_moe(qwen35_moe_parts());
    let wide = write_qwen35_prefill(qwen35_moe_parts(), true);
    compare_prefill_fallback(&old, &wide);
}

fn assert_failed_prefill(pack: &TempPack) {
    let ids = prefill_prompt(65);
    for transfers in 1..16 {
        let mock = Arc::new(MockDevice::with_strict_dma());
        let mut runner = load_prefill_mock(pack, &mock);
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
        if error.contains("gdn_out_proj.n40") && error.contains("output DMA read failed") {
            assert_eq!(after - before, 2);
            return;
        }
    }
    panic!("no lost transfer reached the GDN output projection");
}

#[test]
fn qwen35_batched_prefill_dma_failure_stops_dispatch() {
    assert_failed_prefill(&write_qwen35_prefill(qwen35_moe_parts(), true));
}

#[test]
fn qwen4_batched_prefill_matches_one_row() {
    let old = write(parts());
    let wide = write_qwen4_prefill(parts(), true);
    compare_prefill_packs(&old, &wide);
}

#[test]
fn qwen4_batched_prefill_falls_back_when_card_memory_is_short() {
    let old = write(parts());
    let wide = write_qwen4_prefill(parts(), true);
    compare_prefill_fallback(&old, &wide);
}

#[test]
fn qwen4_batched_prefill_dma_failure_stops_dispatch() {
    assert_failed_prefill(&write_qwen4_prefill(parts(), true));
}
