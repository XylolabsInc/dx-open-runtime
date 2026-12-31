// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::collections::{BTreeSet, VecDeque};
use std::sync::Mutex;
use std::time::Duration;

use npu40_ioctl::{NPU40_DRAM_BANK_SIZE, MockDevice};
use npu40_n40::{NPU40_DRAM_BASE, BlobKind, N40_MAGIC, N40_SENTINEL, N40Archive, n40_byte_sum};
use npu40_rt::core_seq_to_imem_addr;
use serde_json::json;

use super::*;
use crate::archive::{
    FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1, FEATURE_W6_PLANES_V1, FLAG_HAS_A16_ACTIVATIONS,
    FLAG_HAS_BATCHED_PREFILL,
};
use crate::moe_dispatch::with_program_limit;
use crate::pack_llm::tests::{
    W6_FIXTURE_N40, add_synthetic_gemm_rows, dma_jobs_before_batched_output, synthetic_gemm_params,
    weight_reading_gemm_hook, weight_reading_gemm_hook_with_rows,
};
use crate::pack_llm::{
    PackLlmRunner, TEST_MOCK_DEVICE, mock_prefill, select_pack_exec_mode, text_arena_requirements,
    trace_pack_placement,
};
use crate::pack_minicpm5::tests::{EXPERTS, H, HADAMARD, INTER, PROMPT, VOCAB, expert_bank, gemm};
use crate::pack_qwen::tests::{
    SynthEntry, TempPack, build_synthetic_i8_n40, write_synthetic_pack, write_synthetic_pack_full,
};

const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const LAYERS: usize = 2;
const TOP_K: usize = 2;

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

fn positive_scale(len: usize, f: f32, base: f32, amp: f32) -> Vec<f32> {
    (0usize..len)
        .map(|i| base + (i as f32 * f).cos() * amp)
        .collect()
}

/// Two-layer Gemma 4 MoE pack:
/// - Layer 0: sliding attention (window 3, fused `qkv_proj`), fused dense `gate_up_proj`,
///   and MoE with tagged `{"kind": "gelu_tanh"}`.
/// - Layer 1: full attention (`attention_k_eq_v = true`, fused `qk_proj`, proportional RoPE
///   `partial_rotary_factor = 0.25`), separate dense `gate_proj` + `up_proj`, and MoE with
///   bare `"gelu_tanh"`.
fn parts() -> Parts {
    let config = json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "eos_token_id": [1u32, 106u32],
        "tie_word_embeddings": true,
        "text_config": {
            "model_type": "gemma4_text",
            "enable_moe_block": true,
            "attention_bias": false,
            "attention_k_eq_v": true,
            "bos_token_id": 2u32,
            "eos_token_id": 1u32,
            "final_logit_softcapping": 30.0f64,
            "head_dim": HEAD_DIM,
            "global_head_dim": HEAD_DIM,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": H,
            "hidden_size_per_layer_input": 0usize,
            "intermediate_size": INTER,
            "moe_intermediate_size": INTER,
            "num_experts": EXPERTS,
            "top_k_experts": TOP_K,
            "num_hidden_layers": LAYERS,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "num_global_key_value_heads": KV_HEADS,
            "num_kv_shared_layers": 0usize,
            "rms_norm_eps": 1e-6f64,
            "sliding_window": 3usize,
            "tie_word_embeddings": true,
            "use_double_wide_mlp": false,
            "vocab_size": VOCAB,
            "rope_parameters": {
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 10_000.0f64,
                },
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 1_000_000.0f64,
                    "partial_rotary_factor": 0.25f64,
                },
            },
        },
    });
    let h = H as u64;
    let e = EXPERTS as u64;
    let hd = HEAD_DIM as u64;
    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    let mut entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![VOCAB as u64, h],
            &wave(VOCAB * H, 0.013f32, 0.2f32),
        ),
        SynthEntry::tensor(
            "final_norm",
            vec![h],
            &positive_scale(H, 0.05f32, 1.0f32, 0.1f32),
        ),
        gemm("lm_head.n40", H, VOCAB, 1usize),
        SynthEntry::config_json(
            "generation_config.json",
            &json!({"eos_token_id": [1u32, 106u32, 511u32]}),
        ),
    ];
    let mut moe_meta = Vec::new();
    for l in 0usize..LAYERS {
        let name = |s: &str| format!("layer_{l:02}_{s}");
        let f = 0.23f32 + l as f32 * 0.19f32;
        let (up_bank, up) = expert_bank(l, "gate_up", H, 2usize * INTER, 100usize + 50usize * l);
        let (down_bank, down) = expert_bank(l, "down", INTER, H, 200usize + 50usize * l);
        entries.extend([
            SynthEntry::tensor(
                name("input_layernorm"),
                vec![h],
                &positive_scale(H, f, 1.0f32, 0.1f32),
            ),
            SynthEntry::tensor(
                name("q_norm"),
                vec![hd],
                &positive_scale(HEAD_DIM, f + 0.03f32, 1.0f32, 0.1f32),
            ),
            SynthEntry::tensor(
                name("k_norm"),
                vec![hd],
                &positive_scale(HEAD_DIM, f + 0.05f32, 1.0f32, 0.1f32),
            ),
            SynthEntry::tensor(
                name("post_attention_layernorm"),
                vec![h],
                &positive_scale(H, f + 0.07f32, 1.0f32, 0.1f32),
            ),
            SynthEntry::tensor(
                name("pre_feedforward_layernorm"),
                vec![h],
                &positive_scale(H, f + 0.09f32, 1.0f32, 0.1f32),
            ),
            SynthEntry::tensor(
                name("post_feedforward_layernorm_1"),
                vec![h],
                &positive_scale(H, f + 0.11f32, 1.0f32, 0.1f32),
            ),
            SynthEntry::tensor(
                name("pre_feedforward_layernorm_2"),
                vec![h],
                &positive_scale(H, f + 0.13f32, 1.0f32, 0.1f32),
            ),
            SynthEntry::tensor(
                name("post_feedforward_layernorm_2"),
                vec![h],
                &positive_scale(H, f + 0.15f32, 1.0f32, 0.1f32),
            ),
            SynthEntry::tensor(
                name("post_feedforward_layernorm"),
                vec![h],
                &positive_scale(H, f + 0.17f32, 1.0f32, 0.1f32),
            ),
            SynthEntry::tensor(
                name("layer_scalar"),
                vec![1u64],
                &[0.95f32 - 0.1f32 * l as f32],
            ),
            gemm(&name("o_proj.n40"), q_dim, H, 20usize + l),
            gemm(&name("down_proj.n40"), INTER, H, 40usize + l),
            SynthEntry::tensor(
                name("moe_router_w"),
                vec![e, h],
                &wave(EXPERTS * H, f + 0.4f32, 0.25f32),
            ),
            SynthEntry::tensor(
                name("moe_router_scale"),
                vec![h],
                &positive_scale(H, f + 0.5f32, 1.0f32, 0.2f32),
            ),
            SynthEntry::tensor(
                name("moe_per_expert_scale"),
                vec![e],
                &positive_scale(EXPERTS, f + 0.6f32, 1.1f32, 0.25f32),
            ),
        ]);
        if l == 0usize {
            // Sliding layer: fused QKV (`q_dim + 2*kv_dim = 1024`) and fused dense gate/up (`512`).
            entries.push(gemm(
                &name("qkv_proj.n40"),
                H,
                q_dim + 2usize * kv_dim,
                10usize,
            ));
            entries.push(gemm(&name("gate_up_proj.n40"), H, 2usize * INTER, 30usize));
        } else {
            // Full layer with `attention_k_eq_v`: fused `qk_proj` (`q_dim + kv_dim = 768`) and
            // separate dense `gate_proj` + `up_proj` (`INTER = 256` each).
            entries.push(gemm_any(&name("qk_proj.n40"), H, q_dim + kv_dim, 11usize));
            entries.push(gemm_any(&name("gate_proj.n40"), H, INTER, 31usize));
            entries.push(gemm_any(&name("up_proj.n40"), H, INTER, 32usize));
        }
        entries.extend(up);
        entries.extend(down);
        let activation = if l == 0usize {
            json!({"kind": "gelu_tanh"})
        } else {
            json!("gelu_tanh")
        };
        moe_meta.push(json!({
            "version": 1u32,
            "num_experts": EXPERTS,
            "top_k": TOP_K,
            "moe_intermediate_size": INTER,
            "shared_intermediate_size": 0usize,
            "routed_scaling_factor": 1.0f64,
            "norm_topk_prob": true,
            "scoring": "gemma4_softmax_topk",
            "activation": activation,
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

/// Global8 A16/O16 GEMM when `n` is a multiple of 512; Single A8/O8 GEMM for other multiples of 64.
fn gemm_any(name: &str, k: usize, n: usize, seed: usize) -> SynthEntry {
    if n.is_multiple_of(512usize) {
        return gemm(name, k, n, seed);
    }
    let mut s = seed as u64 * 0x9e37_79b9u64 + 1u64;
    let weg: Vec<u8> = (0usize..k * n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005u64)
                .wrapping_add(1_442_695_040_888_963_407u64);
            (((s >> 40usize) % 61u64) as i8 - 30i8) as u8
        })
        .collect();
    let prm = synthetic_gemm_params(n, 23u8);
    SynthEntry::n40(name, build_synthetic_i8_n40(k, n, &weg, &prm, &[0.08f32]))
}

/// Build a valid `CoreMode::Single` N40v8 A16/O16 W8 expert template for arbitrary multiples of 64.
fn synthetic_single_moe_n40(
    k: usize,
    n: usize,
    weights: &[u8],
    params: &[u8],
    out_scale: f32,
) -> Vec<u8> {
    assert!(k.is_multiple_of(64usize) && n.is_multiple_of(64usize));
    assert_eq!(weights.len(), k * n);
    assert_eq!(params.len(), (n / 64usize) * 512usize);

    let align4k = |v: u64| v.div_ceil(4096u64) * 4096u64;
    let in_addr = NPU40_DRAM_BASE;
    let out_addr = NPU40_DRAM_BASE + 0x1000u64;
    let w_addr = NPU40_DRAM_BASE + 0x2000u64;
    let w_span = align4k(weights.len() as u64);
    let p_addr = w_addr + w_span;
    let p_span = align4k(params.len() as u64);
    let laddr = p_addr + p_span;

    let mut out = Vec::new();
    out.extend_from_slice(&N40_MAGIC);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&8u16.to_le_bytes()); // N40v8
    out.extend_from_slice(&3u32.to_le_bytes()); // npu40-rb
    out.extend_from_slice(&0u16.to_le_bytes());
    out.push(4u8);
    out.push(1u8);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0x0102_0309u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(b"n40c");
    out.extend_from_slice(b"b32822b8");

    // @MMA: {"info": {...}, "n40c_sim": {"in_act_bits": 16, "out_act_bits": 16}}
    let mut mp = Vec::new();
    mp.push(0x82u8);
    mp.push(0xa4u8);
    mp.extend_from_slice(b"info");
    mp.push(0x84u8);
    mp.push(0xa6u8);
    mp.extend_from_slice(b"source");
    mp.push(0xa8u8);
    mp.extend_from_slice(b"n40c-llm");
    mp.push(0xaau8);
    mp.extend_from_slice(b"layerOrder");
    mp.push(0x91u8);
    mp.push(0xa3u8);
    mp.extend_from_slice(b"sg0");
    mp.push(0xaeu8);
    mp.extend_from_slice(b"modelInputList");
    mp.push(0x91u8);
    mp.push(0xa3u8);
    mp.extend_from_slice(b"in0");
    mp.push(0xafu8);
    mp.extend_from_slice(b"modelOutputList");
    mp.push(0x91u8);
    mp.push(0xa4u8);
    mp.extend_from_slice(b"out0");
    mp.push(0xa8u8);
    mp.extend_from_slice(b"n40c_sim");
    mp.push(0x82u8);
    mp.push(0xabu8);
    mp.extend_from_slice(b"in_act_bits");
    mp.push(16u8);
    mp.push(0xacu8);
    mp.extend_from_slice(b"out_act_bits");
    mp.push(16u8);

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
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);

    // @CRE (Single)
    out.extend_from_slice(b"@CRE");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&1i16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0x00u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(&N40_SENTINEL);

    let write_loc = |buf: &mut Vec<u8>, addr: u64| {
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&1i16.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&0x00u32.to_le_bytes());
        buf.extend_from_slice(&0x3fu32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&addr.to_le_bytes());
    };

    let out_scales = vec![out_scale; n];
    for (tag, tname, addr, ch, scales_opt) in [
        (b"@IPT", b"in0".as_slice(), in_addr, k as u32, None),
        (
            b"@OPT",
            b"out0".as_slice(),
            out_addr,
            n as u32,
            Some(out_scales.as_slice()),
        ),
    ] {
        out.extend_from_slice(tag);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(tname.len() as u32).to_le_bytes());
        out.extend_from_slice(tname);
        write_loc(&mut out, addr);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        let flags = scales_opt.map_or(0u32, |s| u32::from(s.len() > 1usize));
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [1u32, 1u32, ch, 1u32, 1u32, ch, 1u32, 1u32, ch * 2u32] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1i32, -1i32] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let mut sc_bytes = Vec::new();
        match scales_opt {
            None => sc_bytes.extend_from_slice(&(1.0f32 / 127.0f32).to_le_bytes()),
            Some(sc) => {
                for &s in sc {
                    sc_bytes.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
        out.extend_from_slice(&sc_bytes);
        out.extend_from_slice(&n40_byte_sum(&sc_bytes).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&N40_SENTINEL);
        out.extend_from_slice(&N40_SENTINEL);
    }

    out.extend_from_slice(b"@SQL");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);

    let write_blob_head = |buf: &mut Vec<u8>, kind: u32, addr: u64, data: &[u8]| {
        buf.extend_from_slice(&kind.to_le_bytes());
        write_loc(buf, addr);
        buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
        buf.extend_from_slice(data);
        buf.extend_from_slice(&n40_byte_sum(data).to_le_bytes());
        buf.extend_from_slice(&N40_SENTINEL);
    };

    out.extend_from_slice(b"@BIN");
    out.extend_from_slice(&2u32.to_le_bytes());
    write_blob_head(&mut out, 0xFF4Cu32, w_addr, weights);
    write_blob_head(&mut out, 0xFF44u32, p_addr, params);
    out.extend_from_slice(&N40_SENTINEL);

    out.extend_from_slice(b"@RMI");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(b"@CAD");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);

    let push_inst = |buf: &mut Vec<u8>, hi: u32, lo: u32| {
        buf.extend_from_slice(&lo.to_le_bytes());
        buf.extend_from_slice(&hi.to_le_bytes());
    };
    let enc_movi = |r: u8, imm: u32| (0x2000_0000u32 | (u32::from(r) & 0x3fu32), imm);
    let enc_dma2d =
        |u: u8, a: u8, b: u8, c: u8, d: u8, e: u8, f: u8, bs: u8, bd: u8| -> (u32, u32) {
            let hi = 0x0c00_0000u32
                | ((u32::from(u) & 7u32) << 21u32)
                | ((u32::from(a) & 0x3fu32) << 15u32)
                | ((u32::from(b) & 0x3fu32) << 9u32)
                | ((u32::from(c) & 0x3fu32) << 3u32)
                | ((u32::from(d) & 0x3fu32) >> 3u32);
            let lo = ((u32::from(d) & 7u32) << 29u32)
                | ((u32::from(e) & 0x3fu32) << 23u32)
                | ((u32::from(f) & 0x3fu32) << 17u32)
                | ((u32::from(bs) & 0xfu32) << 8u32)
                | (u32::from(bd) & 0xfu32);
            (hi, lo)
        };
    let push_patch = |buf: &mut Vec<u8>, base: u64, lists: [&[u32]; 3]| {
        buf.extend_from_slice(&base.to_le_bytes());
        for words in lists {
            buf.extend_from_slice(&(words.len() as u32).to_le_bytes());
            for &w in words {
                buf.extend_from_slice(&w.to_le_bytes());
            }
        }
        buf.extend_from_slice(&N40_SENTINEL);
    };

    let mut lbytes = Vec::with_capacity(4096usize);
    push_inst(&mut lbytes, 0x6800_0000u32, 0x40u32);
    for _ in 1usize..8usize {
        push_inst(&mut lbytes, 0u32, 0u32);
    }
    let (hi, lo) = enc_movi(8u8, 1u32);
    push_inst(&mut lbytes, hi, lo);
    let (hi, lo) = enc_movi(17u8, (in_addr - NPU40_DRAM_BASE) as u32);
    push_inst(&mut lbytes, hi, lo);
    let (hi, lo) = enc_movi(18u8, (k * 2usize) as u32);
    push_inst(&mut lbytes, hi, lo);
    let (hi, lo) = enc_movi(19u8, 1u32);
    push_inst(&mut lbytes, hi, lo);
    let (hi, lo) = enc_movi(21u8, 4096u32);
    push_inst(&mut lbytes, hi, lo);
    let (hi, lo) = enc_dma2d(0u8, 17u8, 18u8, 18u8, 19u8, 0u8, 18u8, 8u8, 0u8);
    push_inst(&mut lbytes, hi, lo);
    let mac = (0b00_0100u64 << 58u32) | (8u64 << 48u32);
    push_inst(&mut lbytes, (mac >> 32u32) as u32, mac as u32);
    let (hi, lo) = enc_movi(41u8, (out_addr - NPU40_DRAM_BASE) as u32);
    push_inst(&mut lbytes, hi, lo);
    let (hi, lo) = enc_movi(42u8, 128u32);
    push_inst(&mut lbytes, hi, lo);
    let (hi, lo) = enc_movi(43u8, (n / 64usize) as u32);
    push_inst(&mut lbytes, hi, lo);
    let (hi, lo) = enc_dma2d(5u8, 40u8, 42u8, 42u8, 43u8, 41u8, 42u8, 0u8, 8u8);
    push_inst(&mut lbytes, hi, lo);
    let (hi, lo) = enc_movi(17u8, (w_addr - NPU40_DRAM_BASE) as u32);
    push_inst(&mut lbytes, hi, lo);
    let (hi, lo) = enc_dma2d(1u8, 17u8, 18u8, 18u8, 19u8, 0u8, 18u8, 8u8, 0u8);
    push_inst(&mut lbytes, hi, lo);
    let (hi, lo) = enc_movi(17u8, (p_addr - NPU40_DRAM_BASE) as u32);
    push_inst(&mut lbytes, hi, lo);
    let (hi, lo) = enc_dma2d(1u8, 17u8, 18u8, 18u8, 19u8, 0u8, 18u8, 8u8, 0u8);
    push_inst(&mut lbytes, hi, lo);
    push_inst(&mut lbytes, 0x7c00_0000u32, 0u32);
    lbytes.resize(4096usize, 0u8);

    out.extend_from_slice(b"@INB");
    out.extend_from_slice(&2u32.to_le_bytes());
    write_blob_head(&mut out, 0xFF40u32, laddr, &lbytes);
    out.extend_from_slice(&5u32.to_le_bytes());
    for (addr, sz, kind) in [
        (in_addr, 4096u64, 1u32),
        (out_addr, 4096u64, 2u32),
        (w_addr, weights.len() as u64, 5u32),
        (p_addr, p_span, 6u32),
        (laddr, 4096u64, 3u32),
    ] {
        out.extend_from_slice(&addr.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&N40_SENTINEL);
    }
    out.extend_from_slice(&4u32.to_le_bytes());
    push_patch(&mut out, in_addr, [&[9u32], &[13u32], &[]]);
    push_patch(&mut out, out_addr, [&[15u32], &[], &[18u32]]);
    push_patch(&mut out, w_addr, [&[19u32], &[20u32], &[]]);
    push_patch(&mut out, p_addr, [&[21u32], &[22u32], &[]]);
    out.extend_from_slice(&0u32.to_le_bytes()); // variant_id = 0

    // Local core 1 IMEM bootstrap loading `laddr` into local IMEM (`0x0080_0000`).
    let mut boot: Vec<u8> = [
        (0x2400_0105u32, 0x1000_0001u32),
        (0x2000_0002u32, (laddr - NPU40_DRAM_BASE) as u32),
        (0x2000_0003u32, 0x0080_0000u32),
        (0x0400_0000u32, 0x0001_0000u32),
        (0x6800_0040u32, 0u32),
        (0x6800_0040u32, 0u32),
        (0x0c01_0820u32, 0xa188_0801u32),
        (0x6c00_0000u32, 0u32),
        (0x6800_0000u32, 0x40u32),
    ]
    .into_iter()
    .flat_map(|(hi, lo)| (u64::from(hi) << 32u32 | u64::from(lo)).to_le_bytes())
    .collect();
    boot.resize(128usize, 0u8);
    write_blob_head(
        &mut out,
        0xFF14u32,
        core_seq_to_imem_addr(1usize).unwrap(),
        &boot,
    );
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&laddr.to_le_bytes());
    out.extend_from_slice(&4096u64.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(&1u32.to_le_bytes());
    push_patch(&mut out, laddr, [&[1u32], &[6u32], &[]]);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);

    // @IVG: Single mode (0x80), 1 unconditional variant
    out.extend_from_slice(b"@IVG");
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0x80u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    let vname = b"default";
    out.extend_from_slice(&(vname.len() as u32).to_le_bytes());
    out.extend_from_slice(vname);
    out.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0usize..4usize {
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(&N40_SENTINEL);
    out.extend_from_slice(&N40_SENTINEL);
    out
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
        ArchFamily::Gemma4MoE,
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

/// Checks load, prompt vs step-by-step decoding, arena/placement accounting, and bit-exact parity
/// between `CpuSim` and `MockDevice` (blocking submit, done-poll, compact KV cache).
#[test]
fn device_path_matches_cpu_sim_and_step_by_step() {
    let pack = write(parts());
    let reader = N40PackArchive::open(&pack.0).unwrap();
    let (max_in, max_out) = text_arena_requirements(&reader).unwrap();
    assert!(max_in > 0usize && max_out > 0usize);
    let placement = trace_pack_placement(&pack.0, 4usize).unwrap();
    assert!(placement.arena.is_some());
    assert!(!placement.loads.is_empty());

    let mut sim = load(&pack, PackBackend::CpuSim, false).unwrap();
    assert_eq!(sim.arch_family(), ArchFamily::Gemma4MoE);
    assert_eq!(sim.bos_token_id(), Some(2u32));
    assert_eq!(sim.eos_token_ids(), &[1u32, 106u32, 511u32]);
    assert_eq!(
        sim.format_chat_prompt("Hi", None),
        "<bos><|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );

    let want = sim.eval_prompt_logits(&PROMPT).unwrap();
    assert_eq!(want.len(), PROMPT.len() * VOCAB);
    assert!(want.iter().all(|v| v.is_finite()));
    // Softcap 30.0 bounds every output logit strictly within [-30, 30].
    assert!(want.iter().all(|v| v.abs() <= 30.0f32));

    // Step-by-step decoding must match `eval_prompt_logits` bit-for-bit.
    let mut step_runner = Gemma4MoEPackRunner::load(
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
        let row = step_runner
            .step_token(tid as usize, pos, true, &mut npu_ns)
            .unwrap()
            .unwrap();
        step_logits.extend_from_slice(&row);
    }
    assert_eq!(step_logits, want);

    let (last_sim, _, _) = sim.eval_last_logits(&PROMPT).unwrap();
    assert_eq!(last_sim, want[(PROMPT.len() - 1usize) * VOCAB..]);
    let want_ids = sim
        .generate_ids(&PROMPT, 4usize, false)
        .unwrap()
        .generated_ids;

    // Layer 0 uses all Global8 projections, layer 1 uses Single A8/O8 for QK/gate/up.
    // On Mock with `weight_reading_gemm_hook` test an all-Global8 pack for bit-exact parity.
    let mut g8 = parts();
    // With `num_global_key_value_heads = 4` (kv_dim = 512) and a fused `gate_up_proj` (512) every
    // projection has N % 512 == 0 and runs under `weight_reading_gemm_hook`.
    g8.config["text_config"]["num_global_key_value_heads"] = json!(4usize);
    g8.entries.retain(|e| {
        !matches!(
            e.name.as_str(),
            "layer_01_qk_proj.n40" | "layer_01_gate_proj.n40" | "layer_01_up_proj.n40"
        )
    });
    g8.entries.push(gemm(
        "layer_01_qk_proj.n40",
        H,
        HEADS * HEAD_DIM + 4usize * HEAD_DIM,
        11usize,
    ));
    g8.entries.push(gemm(
        "layer_01_gate_up_proj.n40",
        H,
        2usize * INTER,
        31usize,
    ));
    let g8_pack = write(g8);
    let mut g8_sim = load(&g8_pack, PackBackend::CpuSim, false).unwrap();
    let g8_want = g8_sim.eval_prompt_logits(&PROMPT).unwrap();
    let g8_want_ids = g8_sim
        .generate_ids(&PROMPT, 4usize, false)
        .unwrap()
        .generated_ids;
    assert_eq!(g8_want_ids.len(), 4usize);

    for (poll, kv_compact) in [(false, false), (true, false), (false, true)] {
        let mock = Arc::new(MockDevice::new());
        mock.set_exec_model(Duration::from_micros(200u64), true);
        let mut runner = load_on(&mock, &g8_pack, kv_compact).unwrap();
        mock.set_compute_hook(weight_reading_gemm_hook());
        runner.arena_mut().unwrap().set_done_poll(poll);
        assert_eq!(runner.eval_prompt_logits(&PROMPT).unwrap(), g8_want);
        let (last, _, _) = runner.eval_last_logits(&PROMPT).unwrap();
        assert_eq!(last, g8_want[(PROMPT.len() - 1usize) * VOCAB..]);
        let report = runner.generate_ids(&PROMPT, 4usize, false).unwrap();
        if !kv_compact {
            assert_eq!(report.generated_ids, g8_want_ids);
        }
        // Per token: attention (2) + dense MLP (2) + 2 routed experts * 2 (4) = 8 per layer,
        // across 2 layers (16) + `lm_head` (1) = 17 dispatches per decode step.
        assert_eq!(report.dispatch.unwrap().decode.dispatches, 3u64 * 17u64);
        runner.shutdown().unwrap();
        drop(runner);
        assert_eq!(mock.active_ddr_allocations(), 0usize);
    }
    assert_eq!(want_ids.len(), 4usize);
}

/// Padded W6 `down` group: `moe_intermediate_size = 192` (3 x 64, Hadamard block 64) padded with
/// zero columns to `down_bank.k = 256` (`W6_FIXTURE_N40`, `k = 256, n = 128`) with `hidden_size = 128`.
#[test]
fn padded_w6_down_group_runs_on_cpu_sim_and_mock() {
    const W6_H: usize = 128;
    const W6_INTER: usize = 128;
    const W6_MOE_INTER: usize = 192;
    const W6_DOWN_K: usize = 256;
    const W6_VOCAB: usize = 128;
    const W6_EXPERTS: usize = 2;
    const W6_HEADS: usize = 2;
    const W6_KV_HEADS: usize = 1;
    const W6_HD: usize = 64;

    let archive = N40Archive::parse(W6_FIXTURE_N40).unwrap();
    let mode = select_pack_exec_mode(&archive);
    let blobs = &archive.bundles[0usize].static_blobs;
    let collect_blob = |kind: BlobKind| -> Vec<u8> {
        blobs
            .iter()
            .filter(|b| b.kind == kind && b.addr_for_mode(mode).is_some())
            .flat_map(|b| archive.blob_bytes(b).to_vec())
            .collect()
    };
    let (down_weg, down_prm) = (
        collect_blob(BlobKind::Weights),
        collect_blob(BlobKind::Descriptor),
    );
    let down_scales = &archive.bundles[0usize].outputs[0usize].scales;
    let twice = |b: &[u8]| [b, b].concat();
    let twice_f32 = |s: &[f32]| [s, s].concat();

    let up_n = 2usize * W6_MOE_INTER;
    let up_weights = |seed: usize| -> Vec<u8> {
        let mut s = seed as u64 * 0x9e37_79b9u64 + 7u64;
        (0usize..W6_H * up_n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005u64)
                    .wrapping_add(1_442_695_040_888_963_407u64);
                (((s >> 40usize) % 41u64) as i8 - 20i8) as u8
            })
            .collect()
    };
    let up_w0 = up_weights(0usize);
    let up_w1 = up_weights(1usize);
    let up_prm = synthetic_gemm_params(up_n, 28u8);
    let up_tmpl = synthetic_single_moe_n40(W6_H, up_n, &up_w0, &up_prm, 0.16f32);

    let config = json!({
        "model_type": "gemma4_text",
        "enable_moe_block": true,
        "attention_bias": false,
        "attention_k_eq_v": true,
        "bos_token_id": 2u32,
        "eos_token_id": [1u32, 106u32],
        "final_logit_softcapping": 30.0f64,
        "head_dim": W6_HD,
        "global_head_dim": W6_HD,
        "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size": W6_H,
        "hidden_size_per_layer_input": 0usize,
        "intermediate_size": W6_INTER,
        "moe_intermediate_size": W6_MOE_INTER,
        "num_experts": W6_EXPERTS,
        "top_k_experts": 2usize,
        "num_hidden_layers": 1usize,
        "layer_types": ["full_attention"],
        "num_attention_heads": W6_HEADS,
        "num_key_value_heads": W6_KV_HEADS,
        "num_global_key_value_heads": W6_KV_HEADS,
        "num_kv_shared_layers": 0usize,
        "rms_norm_eps": 1e-6f64,
        "sliding_window": 4usize,
        "tie_word_embeddings": true,
        "use_double_wide_mlp": false,
        "vocab_size": W6_VOCAB,
        "rope_parameters": {
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 1_000_000.0f64,
                "partial_rotary_factor": 0.25f64,
            },
        },
    });
    let h = W6_H as u64;
    let e = W6_EXPERTS as u64;
    let hd = W6_HD as u64;
    let q_dim = W6_HEADS * W6_HD;
    let kv_dim = W6_KV_HEADS * W6_HD;
    let moe_meta = json!({
        "version": 1u32,
        "num_experts": W6_EXPERTS,
        "top_k": 2usize,
        "moe_intermediate_size": W6_MOE_INTER,
        "shared_intermediate_size": 0usize,
        "routed_scaling_factor": 1.0f64,
        "norm_topk_prob": true,
        "scoring": "gemma4_softmax_topk",
        "activation": {"kind": "gelu_tanh"},
        "up_bank": {
            "k": W6_H,
            "n": up_n,
            "groups": [{
                "bits": 8u8,
                "template_n40": "layer_00_moe_gate_up_g0_tmpl.n40",
                "expert_ids": [0usize, 1usize],
                "weg_entries": ["layer_00_moe_gate_up_g0_weg_b0", null, null, null],
                "weg_per_expert_bytes": [up_w0.len(), 0usize, 0usize, 0usize],
                "prm_entry": "layer_00_moe_gate_up_g0_prm",
                "prm_per_expert_bytes": up_prm.len(),
                "out_scales_entry": "layer_00_moe_gate_up_g0_out_scales",
                "out_scales_per_expert": 1usize,
                "max_w_l2_entry": "layer_00_moe_gate_up_g0_max_w_l2",
            }],
        },
        "down_bank": {
            "k": W6_DOWN_K,
            "n": W6_H,
            "groups": [{
                "bits": 6u8,
                "template_n40": "layer_00_moe_down_g0_tmpl.n40",
                "expert_ids": [0usize, 1usize],
                "weg_entries": ["layer_00_moe_down_g0_weg_b0", null, null, null],
                "weg_per_expert_bytes": [down_weg.len(), 0usize, 0usize, 0usize],
                "prm_entry": "layer_00_moe_down_g0_prm",
                "prm_per_expert_bytes": down_prm.len(),
                "out_scales_entry": "layer_00_moe_down_g0_out_scales",
                "out_scales_per_expert": down_scales.len(),
                "max_w_l2_entry": "layer_00_moe_down_g0_max_w_l2",
            }],
        },
    });
    let entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![W6_VOCAB as u64, h],
            &wave(W6_VOCAB * W6_H, 0.017f32, 0.3f32),
        ),
        SynthEntry::tensor("final_norm", vec![h], &[1.0f32; W6_H]),
        gemm_any("lm_head.n40", W6_H, W6_VOCAB, 1usize),
        SynthEntry::tensor("layer_00_input_layernorm", vec![h], &[1.0f32; W6_H]),
        SynthEntry::tensor("layer_00_q_norm", vec![hd], &[1.0f32; W6_HD]),
        SynthEntry::tensor("layer_00_k_norm", vec![hd], &[1.0f32; W6_HD]),
        // Separate Q and K on `attention_k_eq_v = true`.
        gemm_any("layer_00_q_proj.n40", W6_H, q_dim, 10usize),
        gemm_any("layer_00_k_proj.n40", W6_H, kv_dim, 11usize),
        gemm_any("layer_00_o_proj.n40", q_dim, W6_H, 12usize),
        SynthEntry::tensor(
            "layer_00_post_attention_layernorm",
            vec![h],
            &[1.0f32; W6_H],
        ),
        SynthEntry::tensor(
            "layer_00_pre_feedforward_layernorm",
            vec![h],
            &[1.0f32; W6_H],
        ),
        gemm_any(
            "layer_00_gate_up_proj.n40",
            W6_H,
            2usize * W6_INTER,
            13usize,
        ),
        gemm_any("layer_00_down_proj.n40", W6_INTER, W6_H, 14usize),
        SynthEntry::tensor(
            "layer_00_post_feedforward_layernorm_1",
            vec![h],
            &[1.0f32; W6_H],
        ),
        SynthEntry::tensor(
            "layer_00_pre_feedforward_layernorm_2",
            vec![h],
            &[1.0f32; W6_H],
        ),
        SynthEntry::tensor(
            "layer_00_post_feedforward_layernorm_2",
            vec![h],
            &[1.0f32; W6_H],
        ),
        SynthEntry::tensor(
            "layer_00_post_feedforward_layernorm",
            vec![h],
            &[1.0f32; W6_H],
        ),
        SynthEntry::tensor("layer_00_layer_scalar", vec![1u64], &[1.0f32]),
        SynthEntry::tensor(
            "layer_00_moe_router_w",
            vec![e, h],
            &wave(W6_EXPERTS * W6_H, 0.29f32, 0.2f32),
        ),
        SynthEntry::tensor("layer_00_moe_router_scale", vec![h], &[1.0f32; W6_H]),
        SynthEntry::tensor(
            "layer_00_moe_per_expert_scale",
            vec![e],
            &[1.25f32, 0.75f32],
        ),
        SynthEntry::n40("layer_00_moe_gate_up_g0_tmpl.n40", up_tmpl),
        SynthEntry::raw_bytes("layer_00_moe_gate_up_g0_weg_b0", [up_w0, up_w1].concat()),
        SynthEntry::raw_bytes("layer_00_moe_gate_up_g0_prm", twice(&up_prm)),
        SynthEntry::tensor(
            "layer_00_moe_gate_up_g0_out_scales",
            vec![e],
            &[0.16f32; W6_EXPERTS],
        ),
        SynthEntry::tensor(
            "layer_00_moe_gate_up_g0_max_w_l2",
            vec![e],
            &[700.0f32; W6_EXPERTS],
        ),
        SynthEntry::n40("layer_00_moe_down_g0_tmpl.n40", W6_FIXTURE_N40.to_vec()),
        SynthEntry::raw_bytes("layer_00_moe_down_g0_weg_b0", twice(&down_weg)),
        SynthEntry::raw_bytes("layer_00_moe_down_g0_prm", twice(&down_prm)),
        SynthEntry::tensor(
            "layer_00_moe_down_g0_out_scales",
            vec![(W6_EXPERTS * down_scales.len()) as u64],
            &twice_f32(down_scales),
        ),
        SynthEntry::tensor(
            "layer_00_moe_down_g0_max_w_l2",
            vec![e],
            &[4000.0f32; W6_EXPERTS],
        ),
        SynthEntry::config_json("layer_00_moe_meta.json", &moe_meta),
    ];
    let pack = write_synthetic_pack_full(
        ArchFamily::Gemma4MoE,
        config,
        true,
        Some(&SynthEntry::tensor(
            "hadamard_max_block",
            vec![1u64],
            &[64.0f32],
        )),
        &entries,
        &[
            FEATURE_A16_S8S8_V1,
            FEATURE_BATCHED_GEMM_V1,
            FEATURE_W6_PLANES_V1,
        ],
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    );

    let reader = N40PackArchive::open(&pack.0).unwrap();
    let (max_in, max_out) = text_arena_requirements(&reader).unwrap();
    // Padded W6 down_bank has K = 256, 2 planes * 2 bytes = 1024 B input (plus batched M=4 -> 4096 B).
    assert!(max_in >= 1024usize && max_out >= 256usize);

    let prompt = [2u32, 11u32, 37u32];
    let mut sim = load(&pack, PackBackend::CpuSim, false).unwrap();
    let logits = sim.eval_prompt_logits(&prompt).unwrap();
    assert_eq!(logits.len(), prompt.len() * W6_VOCAB);
    assert!(logits.iter().all(|v| v.is_finite() && v.abs() <= 30.0f32));

    let mut step = Gemma4MoEPackRunner::load(
        &pack.0,
        PackLlmOptions {
            max_seq_len: 16usize,
            backend: PackBackend::CpuSim,
            ..PackLlmOptions::default()
        },
    )
    .unwrap();
    let mut step_logits = Vec::with_capacity(prompt.len() * W6_VOCAB);
    let mut npu_ns = 0u64;
    for (pos, &tid) in prompt.iter().enumerate() {
        step_logits.extend_from_slice(
            &step
                .step_token(tid as usize, pos, true, &mut npu_ns)
                .unwrap()
                .unwrap(),
        );
    }
    assert_eq!(step_logits, logits);

    let mock = Arc::new(MockDevice::new());
    let mut runner = load_on(&mock, &pack, false).unwrap();
    let mock_logits = runner.eval_prompt_logits(&prompt).unwrap();
    assert_eq!(mock_logits.len(), prompt.len() * W6_VOCAB);
    assert!(mock_logits.iter().all(|v| v.is_finite()));
    runner.shutdown().unwrap();
    drop(runner);
    assert_eq!(mock.active_ddr_allocations(), 0usize);
}

/// Every malformed or extra entry is refused before any device memory is allocated.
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
    fn shorten(p: &mut Parts, name: &str) {
        let entry = p.entries.iter_mut().find(|e| e.name == name).unwrap();
        entry.data.truncate(8usize);
    }
    fn replace(p: &mut Parts, entry: SynthEntry) {
        let slot = p.entries.iter_mut().find(|e| e.name == entry.name).unwrap();
        *slot = entry;
    }

    let cases: &[(&str, Edit)] = &[
        ("layer_00_post_feedforward_layernorm_1", |p| {
            without(p, "layer_00_post_feedforward_layernorm_1");
        }),
        ("layer_00_pre_feedforward_layernorm_2", |p| {
            without(p, "layer_00_pre_feedforward_layernorm_2");
        }),
        ("layer_01_post_feedforward_layernorm_2", |p| {
            without(p, "layer_01_post_feedforward_layernorm_2");
        }),
        ("layer_00_moe_router_scale", |p| {
            without(p, "layer_00_moe_router_scale");
        }),
        ("layer_01_moe_per_expert_scale", |p| {
            without(p, "layer_01_moe_per_expert_scale");
        }),
        ("layer_00_moe_router_scale", |p| {
            shorten(p, "layer_00_moe_router_scale");
        }),
        ("layer_00_moe_router_bias: this runtime", |p| {
            extra(p, "layer_00_moe_router_bias");
        }),
        ("layer_01_v_proj.n40: this runtime", |p| {
            p.entries.push(gemm_any(
                "layer_01_v_proj.n40",
                H,
                KV_HEADS * HEAD_DIM,
                99usize,
            ));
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
                    "layer_00_moe_router_w",
                    vec![H as u64, EXPERTS as u64],
                    &wave(EXPERTS * H, 0.5f32, 0.1f32),
                ),
            );
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "layer_00_moe_per_expert_scale",
                    vec![2u64, 3u64],
                    &[1.0f32; EXPERTS],
                ),
            );
        }),
        ("tensor shape", |p| {
            replace(
                p,
                SynthEntry::tensor(
                    "embed_tokens",
                    vec![(VOCAB * H) as u64],
                    &wave(VOCAB * H, 0.013f32, 0.2f32),
                ),
            );
        }),
        ("expected a host tensor", |p| {
            replace(
                p,
                SynthEntry::config_json("layer_00_moe_router_scale", &json!([1.0f32])),
            );
        }),
        ("enable_moe_block must be true", |p| {
            p.config["text_config"]["enable_moe_block"] = json!(false);
        }),
        ("model_type", |p| {
            p.config["text_config"]["model_type"] = json!("qwen3");
        }),
        ("hidden_size_per_layer_input", |p| {
            p.config["text_config"]["hidden_size_per_layer_input"] = json!(256usize);
        }),
        ("use_bidirectional_attention", |p| {
            p.config["text_config"]["use_bidirectional_attention"] = json!("all");
        }),
        ("num_kv_shared_layers", |p| {
            p.config["text_config"]["num_kv_shared_layers"] = json!(1usize);
        }),
        ("use_double_wide_mlp", |p| {
            p.config["text_config"]["use_double_wide_mlp"] = json!(true);
        }),
        ("attention_bias", |p| {
            p.config["text_config"]["attention_bias"] = json!(true);
        }),
        ("hidden_activation", |p| {
            p.config["text_config"]["hidden_activation"] = json!("silu");
        }),
        ("routed_scaling_factor 2", |p| {
            p.moe_meta[0usize]["routed_scaling_factor"] = json!(2.0f64);
        }),
        ("norm_topk_prob false", |p| {
            p.moe_meta[0usize]["norm_topk_prob"] = json!(false);
        }),
        ("does not match the model config", |p| {
            p.moe_meta[0usize]["shared_intermediate_size"] = json!(INTER);
        }),
        ("layer_00_moe_meta.json", |p| {
            p.moe_meta[0usize]["scoring"] = json!("softmax_top_k");
        }),
        ("layer_00_moe_meta.json", |p| {
            p.moe_meta[0usize]["activation"] = json!({"kind": "swiglu"});
        }),
    ];
    for (want, edit) in cases {
        let mut p = parts();
        edit(&mut p);
        let mock = Arc::new(MockDevice::new());
        let Err(err) = load_on(&mock, &write(p), false) else {
            panic!("{want}: accepted");
        };
        let err = err.to_string();
        assert!(err.contains(want), "want {want:?}, got {err:?}");
        let stats = mock.stats();
        assert_eq!(
            (stats.ddr_alloc_count, stats.dma_writes),
            (0u64, 0u64),
            "{want}"
        );
    }
}

/// Verifies `gemma4_config.json` works for `Gemma4MoE` and a dense `Gemma4` pack still loads and
/// runs identically to before.
#[test]
fn gemma4_config_json_and_dense_gemma4_pack_still_load() {
    // 1. Gemma4MoE with flat `gemma4_config.json` matches HF `config.json` bit-for-bit.
    let mut sim_hf = load(&write(parts()), PackBackend::CpuSim, false).unwrap();
    let want = sim_hf.eval_prompt_logits(&PROMPT).unwrap();

    let mut flat = parts();
    flat.config = json!({
        "model_name": "synthetic-gemma4-moe",
        "model_type": "gemma4_text",
        "enable_moe_block": true,
        "hidden_size": H,
        "intermediate_size": INTER,
        "moe_intermediate_size": INTER,
        "num_experts": EXPERTS,
        "top_k_experts": TOP_K,
        "num_hidden_layers": LAYERS,
        "layer_types": ["sliding_attention", "full_attention"],
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "num_global_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "global_head_dim": HEAD_DIM,
        "attention_k_eq_v": true,
        "sliding_window": 3usize,
        "vocab_size": VOCAB,
        "sliding_rope_theta": 10_000.0f64,
        "full_rope_theta": 1_000_000.0f64,
        "full_partial_rotary_factor": 0.25f64,
        "rms_norm_eps": 1e-6f64,
        "final_logit_softcapping": 30.0f64,
        "bos_token_id": 2u32,
        "eos_token_ids": [1u32, 106u32],
    });
    let mut flat_entries = flat.entries;
    for (l, meta) in flat.moe_meta.iter().enumerate() {
        flat_entries.push(SynthEntry::config_json(
            format!("layer_{l:02}_moe_meta.json"),
            meta,
        ));
    }
    flat_entries.push(SynthEntry::config_json("gemma4_config.json", &flat.config));
    // Also keeps flat `gemma4_text` `config.json` alongside `gemma4_config.json`.
    let flat_pack = write_synthetic_pack_full(
        ArchFamily::Gemma4MoE,
        flat.config,
        true,
        Some(&SynthEntry::tensor(
            "hadamard_max_block",
            vec![1u64],
            &[HADAMARD as f32],
        )),
        &flat_entries,
        &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    );
    let mut sim_flat = load(&flat_pack, PackBackend::CpuSim, false).unwrap();
    assert_eq!(sim_flat.eval_prompt_logits(&PROMPT).unwrap(), want);

    // 2. Dense `ArchFamily::Gemma4` pack still loads and runs unchanged.
    let dh = 64usize;
    let dinter = 64usize;
    let dvocab = 64usize;
    let dhd = 64usize;
    let dense_cfg = json!({
        "model_name": "synthetic-gemma4-dense",
        "hidden_size": dh,
        "intermediate_size": dinter,
        "vocab_size": dvocab,
        "num_hidden_layers": 1usize,
        "layer_types": ["full_attention"],
        "num_attention_heads": 2usize,
        "num_key_value_heads": 1usize,
        "num_global_key_value_heads": 1usize,
        "head_dim": dhd,
        "global_head_dim": dhd,
        "attention_k_eq_v": true,
        "sliding_window": 4usize,
        "sliding_rope_theta": 10_000.0f64,
        "full_rope_theta": 1_000_000.0f64,
        "full_partial_rotary_factor": 0.25f64,
        "rms_norm_eps": 1e-6f64,
        "final_logit_softcapping": 30.0f64,
        "bos_token_id": 2u32,
        "eos_token_ids": [1u32, 106u32],
    });
    let ones = |n: usize| vec![1.0f32; n];
    let dense_entries = vec![
        SynthEntry::tensor(
            "embed_tokens",
            vec![dvocab as u64, dh as u64],
            &wave(dvocab * dh, 0.02f32, 0.3f32),
        ),
        SynthEntry::tensor("final_norm", vec![dh as u64], &ones(dh)),
        gemm_any("lm_head.n40", dh, dvocab, 1usize),
        SynthEntry::tensor("layer_00_input_layernorm", vec![dh as u64], &ones(dh)),
        SynthEntry::tensor("layer_00_q_norm", vec![dhd as u64], &ones(dhd)),
        SynthEntry::tensor("layer_00_k_norm", vec![dhd as u64], &ones(dhd)),
        gemm_any("layer_00_qk_proj.n40", dh, 2usize * dhd + dhd, 2usize),
        gemm_any("layer_00_o_proj.n40", 2usize * dhd, dh, 3usize),
        SynthEntry::tensor(
            "layer_00_post_attention_layernorm",
            vec![dh as u64],
            &ones(dh),
        ),
        SynthEntry::tensor(
            "layer_00_pre_feedforward_layernorm",
            vec![dh as u64],
            &ones(dh),
        ),
        gemm_any("layer_00_gate_up_proj.n40", dh, 2usize * dinter, 4usize),
        gemm_any("layer_00_down_proj.n40", dinter, dh, 5usize),
        SynthEntry::tensor(
            "layer_00_post_feedforward_layernorm",
            vec![dh as u64],
            &ones(dh),
        ),
        SynthEntry::tensor("layer_00_layer_scalar", vec![1u64], &[1.0f32]),
    ];
    let dense_pack = write_synthetic_pack(ArchFamily::Gemma4, dense_cfg, 0usize, &dense_entries);
    let dense_reader = N40PackArchive::open(&dense_pack.0).unwrap();
    assert!(text_arena_requirements(&dense_reader).is_ok());
    let mut dense = load(&dense_pack, PackBackend::CpuSim, false).unwrap();
    assert_eq!(dense.arch_family(), ArchFamily::Gemma4);
    let dense_logits = dense.eval_prompt_logits(&[2u32, 5u32, 9u32]).unwrap();
    assert_eq!(dense_logits.len(), 3usize * dvocab);
    assert!(dense_logits.iter().all(|v| v.is_finite()));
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
        panic!("Gemma4MoE must refuse --expert-budget-mib");
    };
    assert!(err.to_string().contains("--expert-budget-mib"), "{err}");
}

fn prefill_parts() -> Parts {
    let mut p = parts();
    let inter = 512;
    let q_dim = HEADS * HEAD_DIM;
    let text = &mut p.config["text_config"];
    text["num_global_key_value_heads"] = json!(HEADS);
    text["intermediate_size"] = json!(inter);
    p.entries.retain(|e| {
        ![
            "layer_00_gate_up_proj.n40",
            "layer_00_down_proj.n40",
            "layer_01_qk_proj.n40",
            "layer_01_gate_proj.n40",
            "layer_01_up_proj.n40",
            "layer_01_down_proj.n40",
        ]
        .contains(&e.name.as_str())
    });
    p.entries.extend([
        gemm("layer_00_gate_up_proj.n40", H, 2 * inter, 30),
        gemm("layer_00_down_proj.n40", inter, H, 40),
        gemm("layer_01_qk_proj.n40", H, 2 * q_dim, 11),
        gemm("layer_01_gate_proj.n40", H, inter, 31),
        gemm("layer_01_up_proj.n40", H, inter, 32),
        gemm("layer_01_down_proj.n40", inter, H, 41),
        SynthEntry::tensor(
            "layer_00_o_smooth_inv",
            vec![q_dim as u64],
            &positive_scale(q_dim, 0.7, 1.0, 0.2),
        ),
        SynthEntry::tensor(
            "layer_01_down_smooth_inv",
            vec![inter as u64],
            &positive_scale(inter, 0.6, 1.0, 0.2),
        ),
    ]);
    p
}

fn write_prefill_pack(wide: bool, omit_output: bool) -> TempPack {
    let mut p = prefill_parts();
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

fn assert_kv_eq(a: &Gemma4MoEPackRunner, b: &Gemma4MoEPackRunner) {
    for (a, b) in a.kv_caches.iter().zip(&b.kv_caches) {
        a.assert_same_contents(b);
    }
}

fn compare_prompt(
    plain: &mut Gemma4MoEPackRunner,
    batched: &mut Gemma4MoEPackRunner,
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
        |r: &mut Gemma4MoEPackRunner| r.step_token(17, len, true, &mut 0).unwrap().unwrap();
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
        |r: &mut Gemma4MoEPackRunner| r.step_token(token, pos, true, &mut 0).unwrap().unwrap();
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
    let mut plain = Gemma4MoEPackRunner::load(&plain.0, opts.clone()).unwrap();
    let mut batched = Gemma4MoEPackRunner::load(&batched.0, opts).unwrap();
    assert_eq!((plain.prefill_rows, batched.prefill_rows), (1, 64));
    for len in PREFILL_LENGTHS {
        compare_prompt(&mut plain, &mut batched, &prompt(len), || {});
    }
    let stats = batched.scratch.moe.prefill_stats;
    assert!(stats.calls_m4 > 0 && stats.calls_m8 > 0);
}

fn load_prefill_mock(pack: &TempPack, mock: &Arc<MockDevice>) -> Gemma4MoEPackRunner {
    TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
    let loaded = Gemma4MoEPackRunner::load(&pack.0, prefill_options(PackBackend::Mock));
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
                    .flat_map(|ids| std::iter::repeat_n(ids.len(), 9)),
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
    let Gemma4MoEAttnProj::FusedQkv(qkv) = &layer.attn_proj else {
        panic!("expected fused QKV");
    };
    let jobs = dma_jobs_before_batched_output(
        &[qkv, &layer.o_proj],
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
