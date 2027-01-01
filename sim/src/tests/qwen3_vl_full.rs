// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{PathBuf, register};
use dx_llm::resident::qwen3_vl_full::{ModelManifest, ReferenceRun, fnv1a_64};
use std::path::Path;

fn load_optional_ref_hidden(path: &Path, steps: usize, width: usize) -> Option<Vec<f32>> {
    let raw = match std::fs::read(path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => panic!("read {}: {e}", path.display()),
    };
    assert_eq!(raw.len(), steps * width * 4, "wrong reference hidden size for {}", path.display());
    Some(raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

fn hidden_metrics(actual_bytes: &[u8], ref_row: &[f32]) -> (f64, f64) {
    let (mut dot, mut na, mut nb, mut err_sq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (chunk, &r) in actual_bytes.chunks_exact(4).zip(ref_row) {
        let a = f64::from(f32::from_le_bytes(chunk.try_into().unwrap()));
        let b = f64::from(r);
        let d = a - b;
        err_sq += d * d;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    let cosine = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
    let rel_l2 = (err_sq / nb.max(1e-30)).sqrt();
    (cosine, rel_l2)
}

#[test]
#[ignore = "requires DEVICE_QWEN3VL_FULL_KIT from device_core_qwen3vl_full.py and matching reference.json"]
fn qwen3_vl_2b_full_greedy_text_decode_matches_fp32_reference() {
    register();
    let kit = PathBuf::from(std::env::var_os("DEVICE_QWEN3VL_FULL_KIT").expect("set DEVICE_QWEN3VL_FULL_KIT"));
    let ref_path =
        std::env::var_os("DEVICE_QWEN3VL_FULL_REF").map(PathBuf::from).unwrap_or_else(|| kit.join("reference.json"));

    let manifest = ModelManifest::load(&kit).expect("load Qwen3-VL full manifest");
    let reference = ReferenceRun::load(&ref_path).expect("load FP32 reference.json");
    let width = manifest.config.width;
    let ref_hidden = load_optional_ref_hidden(&ref_path.with_file_name("ref_hidden.f32"), reference.steps.len(), width);

    let guard_fill = 0x27u8;
    let (mut model, mut session) =
        manifest.load_session(Some(guard_fill), true, 0).expect("load Qwen3-VL full session");

    let mem = model.memory();
    eprintln!(
        "qwen3_vl_full device_bytes={} ({:.2} MiB) [graphs_session={} B, arena={} B, kv_slabs={} B] calls_per_token: decode={} prefill={}",
        mem.total_device_bytes,
        mem.total_device_bytes as f64 / (1024.0 * 1024.0),
        mem.graph_and_session_bytes,
        mem.arena_bytes,
        mem.kv_slab_bytes,
        model.calls_per_token(true),
        model.calls_per_token(false),
    );
    eprintln!(
        "qwen3_vl_full config: layers={} width={} heads={}/{} head_dim={} vocab={} capacity={} deepstack_layers={:?}",
        manifest.config.num_layers,
        manifest.config.width,
        manifest.config.heads,
        manifest.config.kv_heads,
        manifest.config.head_dim,
        manifest.config.vocab,
        manifest.config.capacity,
        manifest.config.deepstack_layers,
    );

    // 1. Prefill prompt prefix (all tokens except the last, which produces step 0's prediction).
    let prompt_len = reference.prompt.len();
    for (pos, &tok) in reference.prompt[..prompt_len - 1].iter().enumerate() {
        let out = model.step(&mut session, tok, pos, false).unwrap_or_else(|e| panic!("prefill pos {pos}: {e}"));
        assert_eq!(out.predicted_token, None);
        assert_eq!(out.calls, model.calls_per_token(false));
    }

    // 2. Teacher-forced decode uses the FP32 token after every prediction.
    let mut cur_tok = reference.prompt[prompt_len - 1];
    let mut step0_fnv = 0u64;
    let mut step0_pred = 0usize;
    let mut device_tokens = Vec::with_capacity(reference.steps.len());
    let mut mismatches = Vec::new();

    for (idx, ref_step) in reference.steps.iter().enumerate() {
        assert_eq!(ref_step.step, idx);
        assert_eq!(ref_step.pos, prompt_len - 1 + idx);
        assert_eq!(cur_tok, ref_step.input_token, "step {idx}: input token diverged from FP32 reference");

        let out = model.step(&mut session, cur_tok, ref_step.pos, true).unwrap_or_else(|e| panic!("step {idx}: {e}"));
        let pred_tok = out.predicted_token.expect("predict=true must return a token id");
        assert_eq!(out.calls, model.calls_per_token(true));

        let hidden_bytes = model.read_hidden_bytes(&mut session).expect("read diagnostic final hidden row");
        for (lane, chunk) in hidden_bytes.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes(chunk.try_into().unwrap());
            assert!(v.is_finite(), "step {idx} final hidden lane {lane} is non-finite ({v})");
        }
        let hidden_fnv = fnv1a_64(&hidden_bytes);
        if idx == 0 {
            step0_fnv = hidden_fnv;
            step0_pred = pred_tok;
        }

        if let Some(ref rows) = ref_hidden {
            let (cos, rel_l2) = hidden_metrics(&hidden_bytes, &rows[idx * width..(idx + 1) * width]);
            eprintln!(
                "qwen3_vl_full step={idx:2} pos={:3} in_tok={cur_tok:6} pred_tok={pred_tok:6} ref_tok={:6} margin={:.4} hidden_fnv={hidden_fnv:016x} ref_hidden_fnv={} cosine={cos:.6} rel_l2={rel_l2:.5} calls={}",
                ref_step.pos, ref_step.predicted_token, ref_step.margin, ref_step.hidden_fnv, out.calls,
            );
        } else {
            eprintln!(
                "qwen3_vl_full step={idx:2} pos={:3} in_tok={cur_tok:6} pred_tok={pred_tok:6} ref_tok={:6} margin={:.4} hidden_fnv={hidden_fnv:016x} ref_hidden_fnv={} calls={}",
                ref_step.pos, ref_step.predicted_token, ref_step.margin, ref_step.hidden_fnv, out.calls,
            );
        }

        // Every step runs with the reference token, so one near tie does not hide the later steps.
        if pred_tok != ref_step.predicted_token {
            mismatches.push((idx, pred_tok, ref_step.predicted_token, ref_step.margin));
        }
        device_tokens.push(pred_tok);
        cur_tok = ref_step.predicted_token;
    }

    // 3. Verify every arena guard survived untouched across all layers and head shards.
    model.check_guards(&mut session, guard_fill).expect("guard check after greedy decode");

    // 4. Verify reset clears all KV slabs and reproduces step 0 bit-for-bit.
    model.reset(&mut session).expect("reset full model");
    assert_eq!(model.next(), 0);
    for (pos, &tok) in reference.prompt[..prompt_len - 1].iter().enumerate() {
        model.step(&mut session, tok, pos, false).unwrap();
    }
    let replay = model.step(&mut session, reference.prompt[prompt_len - 1], prompt_len - 1, true).unwrap();
    let replay_hidden = model.read_hidden_bytes(&mut session).unwrap();
    let replay_fnv = fnv1a_64(&replay_hidden);
    assert_eq!(replay.predicted_token, Some(step0_pred), "reset changed step 0 greedy token");
    assert_eq!(replay_fnv, step0_fnv, "reset did not restore bit-exact step 0 final hidden row");
    model.check_guards(&mut session, guard_fill).expect("guard check after reset replay");

    eprintln!("qwen3_vl_full teacher_forced_top1={}/{}", device_tokens.len() - mismatches.len(), device_tokens.len());
    assert!(mismatches.is_empty(), "(step, device, reference, margin) differ: {mismatches:?}");
    eprintln!("qwen3_vl_full greedy_tokens={device_tokens:?} step0_hidden_fnv={step0_fnv:016x} status=OK");
}
