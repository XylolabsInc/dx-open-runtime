// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{
    super::{
        ENV_WHISPER_SIMD, LN_EPS, SimdCap, WhisperAttention, WhisperBackend, WhisperDims, WhisperInputMode,
        WhisperLayerAux, WhisperPack, WhisperSessionBackend, WhisperTiming, detect_whisper_simd, encode_with_host,
        fast_host_level, fast_host_supported, hadamard128_row, layernorm_rows_whisper, pool,
    },
    TiledAttention,
};
use dx_uapi::whisper_simd::WhisperSimd;
use std::{ffi::OsStr, hint::black_box, path::Path, process::Command, time::Instant};

const ROWS: usize = 1500;
const WIDTH: usize = 1280;
const HEADS: usize = 20;
const DIM: usize = 64;

fn read(root: &Path, name: &str) -> Vec<f32> {
    let path = root.join(name);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    words.iter().copied().map(f32::from_le_bytes).collect()
}

fn available_levels() -> Vec<WhisperSimd> {
    [WhisperSimd::detect_avx512(), WhisperSimd::detect_avx2()].into_iter().flatten().collect()
}

#[test]
#[ignore = "requires real Whisper Turbo Q/K/V and calibration fixtures"]
fn tiled_attention_whisper_replay() {
    let root = std::env::var_os("DX_WHISPER_REPLAY").expect("DX_WHISPER_REPLAY");
    let root = Path::new(&root);
    let workers = pool(6).unwrap();
    let pool = workers.as_ref();
    let mut old = WhisperAttention::new(ROWS, HEADS, DIM).unwrap();
    let mut new = TiledAttention::new(ROWS, HEADS, DIM, pool).expect("AVX-512F or AVX2+FMA required for this replay");
    let scale = read(root, "turbo/source/l00/out.input-scale.f32");
    let clips = ["en", "ko"].map(|lang| {
        ["q", "k", "v"].map(|tensor| read(&root.join("probe").join(lang), &format!("attention.{tensor}.f32")))
    });
    let mut a = vec![0.0; ROWS * WIDTH];
    let mut b = vec![0.0; ROWS * WIDTH];
    let run_old = |old: &mut WhisperAttention, [q, k, v]: &[Vec<f32>; 3], out: &mut [f32]| {
        use rayon::prelude::*;
        old.run(pool, q, k, v, out).unwrap();
        pool.unwrap().install(|| {
            out.par_chunks_exact_mut(WIDTH).for_each(|row| {
                for (v, &s) in row.iter_mut().zip(&scale) {
                    *v *= s;
                }
                hadamard128_row(row);
            })
        });
    };
    let run_new = |new: &mut TiledAttention, [q, k, v]: &[Vec<f32>; 3], out: &mut [f32]| {
        new.run(pool, [q, k, v], [&[]; 3], out, Some(&scale));
    };
    for clip in &clips {
        run_old(&mut old, clip, &mut a);
        run_new(&mut new, clip, &mut b);
        for (i, (&a, &b)) in a.iter().zip(&b).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "real attention with output rotation at value {i}: {a} vs {b}");
        }
    }
    println!("real_attention_bit_equal values={} workers=6", clips.len() * a.len());
    for (i, fast) in [false, true, false, true, false, true].into_iter().enumerate() {
        let start = Instant::now();
        for clip in clips.iter().cycle().take(32) {
            if fast {
                run_new(&mut new, clip, &mut b);
                black_box(&b);
            } else {
                run_old(&mut old, clip, &mut a);
                black_box(&a);
            }
        }
        println!(
            "attention_replay trial={} fast={} layers=32 ms={:.3}",
            i + 1,
            fast,
            start.elapsed().as_secs_f64() * 1000.0
        );
    }
}

#[test]
fn tiled_rotation_matches_the_scalar_butterfly() {
    for simd in available_levels() {
        let mut data = std::array::from_fn(|i| (i as f32 - 64.0) / 128.0);
        let scale = std::array::from_fn(|i| 1.0 + (i % 11) as f32 / 16.0);
        let mut reference = data;
        for (x, s) in reference.iter_mut().zip(scale) {
            *x *= s;
        }
        simd.rotate(&mut data, Some(&scale));
        hadamard128_row(&mut reference);
        assert_eq!(data.map(f32::to_bits), reference.map(f32::to_bits), "level={}", simd.level());
    }
}

#[test]
fn tiled_layer_norm_preserves_fp64_order() {
    let rows = 18;
    let x: Vec<_> = (0..rows * WIDTH).map(|i| ((i * 3571 % 1039) as f32 - 519.0) / 113.0).collect();
    let weights: Vec<_> = (0..WIDTH).map(|i| 1.0 + (i % 31) as f32 / 113.0).collect();
    let bias: Vec<_> = (0..WIDTH).map(|i| (i % 29) as f32 / 127.0).collect();
    let scale: Vec<_> = (0..WIDTH).map(|i| 1.0 + (i % 11) as f32 / 16.0).collect();
    let mut want = vec![0.0; x.len()];
    let mut got = want.clone();
    for simd in available_levels() {
        for sc in [&[][..], &scale] {
            layernorm_rows_whisper(None, &x, &weights, &bias, sc, rows, false, &mut want).unwrap();
            simd.layer_norm_band(&x, &weights, &bias, sc, LN_EPS, &mut got);
            assert!(
                want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()),
                "level={} scaled={}",
                simd.level(),
                !sc.is_empty()
            );
        }
    }
}

#[test]
fn tiled_zero_offset_grid_matches_reference_bytes_and_gains() {
    let rows = 125;
    let mut x: Vec<_> = (0..rows * WIDTH).map(|i| ((i * 3571 % 64_993) as f32 - 32_000.0) / 31_937.0).collect();
    for (row, value) in
        [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, f32::from_bits(0x3ff3_e500)].into_iter().enumerate()
    {
        x[row * WIDTH] = value;
    }
    let mut hi = vec![0; x.len()];
    let mut got = hi.clone();
    let mut want_gain = vec![0.0; rows];
    let mut got_gain = want_gain.clone();
    for simd in available_levels() {
        for (inv, dynamic) in [(127.0, true), (127.0, false), (127.589_4, false), (34.375, false)] {
            let mode = if dynamic {
                WhisperInputMode::DynamicOnePlane { inv, off: 0.0 }
            } else {
                WhisperInputMode::StaticOnePlane { inv_x: inv, off_x: 0.0 }
            };
            WhisperSessionBackend::encode_chunk_into(
                None,
                &mut Vec::new(),
                &x,
                rows,
                rows,
                WIDTH,
                &[],
                mode,
                &mut want_gain,
                &mut hi,
            );
            simd.pack_zero_offset(&x, WIDTH, &mut got_gain, &mut got, inv, dynamic);
            assert_eq!(hi, got, "level={} dynamic={dynamic} inv={inv}", simd.level());
            assert_eq!(want_gain, got_gain, "level={} dynamic={dynamic} inv={inv}", simd.level());
        }
    }
}

#[test]
fn tiled_attention_avx2_matches_avx512_and_reference() {
    let Some(avx2) = WhisperSimd::detect_avx2() else { return };
    let heads = 2usize;
    let d = heads * DIM;
    let sample = |seed: usize| -> Vec<f32> {
        (0..ROWS * d).map(|i| (((i * 31 + seed * 17) % 199) as f32 - 99.0) * 0.025).collect()
    };
    let (q, k, v) = (sample(1), sample(2), sample(3));
    let bq: Vec<f32> = (0..d).map(|i| ((i % 13) as f32 - 6.0) * 0.03).collect();
    let bk: Vec<f32> = (0..d).map(|i| ((i % 17) as f32 - 8.0) * 0.02).collect();
    let bv: Vec<f32> = (0..d).map(|i| ((i % 19) as f32 - 9.0) * 0.02).collect();
    let scale: Vec<f32> = (0..d).map(|i| 0.75 + (i % 11) as f32 * 0.05).collect();

    let p2 = pool(2).unwrap();
    let mut tiled_avx2 = TiledAttention::new_with_simd(ROWS, heads, DIM, p2.as_ref(), avx2).unwrap();
    let mut out_avx2 = vec![0.0_f32; ROWS * d];
    tiled_avx2.run(p2.as_ref(), [&q, &k, &v], [&bq, &bk, &bv], &mut out_avx2, Some(&scale));

    if let Some(avx512) = WhisperSimd::detect_avx512() {
        let mut tiled_avx512 = TiledAttention::new_with_simd(ROWS, heads, DIM, p2.as_ref(), avx512).unwrap();
        let mut out_avx512 = vec![0.0_f32; ROWS * d];
        tiled_avx512.run(p2.as_ref(), [&q, &k, &v], [&bq, &bk, &bv], &mut out_avx512, Some(&scale));
        assert_eq!(
            out_avx2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out_avx512.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    // Compare against the reference attention + SmoothQuant + Hadamard rotation path.
    let add_bias = |src: &[f32], bias: &[f32]| -> Vec<f32> {
        src.chunks_exact(d).flat_map(|row| row.iter().zip(bias).map(|(&x, &b)| x + b)).collect()
    };
    let (qb, kb, vb) = (add_bias(&q, &bq), add_bias(&k, &bk), add_bias(&v, &bv));
    let mut ref_attn = WhisperAttention::new(ROWS, heads, DIM).unwrap();
    let mut out_ref = vec![0.0_f32; ROWS * d];
    ref_attn.run(p2.as_ref(), &qb, &kb, &vb, &mut out_ref).unwrap();
    for row in out_ref.chunks_exact_mut(d) {
        for (x, &s) in row.iter_mut().zip(&scale) {
            *x *= s;
        }
        hadamard128_row(row);
    }
    assert_eq!(
        out_avx2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        out_ref.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}

fn encoder_block_fixture() -> (WhisperPack, Vec<f32>) {
    let dims = WhisperDims {
        enc_layers: 1,
        dec_layers: 1,
        d_model: 128,
        f_model: 256,
        heads: 2,
        head_dim: 64,
        mel_bins: 16,
        enc_frames: ROWS,
        chunk_rows: 125,
    };
    let d = dims.d_model;
    let conv1_w: Vec<f32> = (0..d * dims.mel_bins * 3).map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.01).collect();
    let conv2_w: Vec<f32> = (0..d * d * 3).map(|i| (((i * 17 + 3) % 31) as f32 - 15.0) * 0.005).collect();
    let lay = WhisperLayerAux {
        ln1_w: (0..d).map(|i| 0.9 + (i % 13) as f32 * 0.02).collect(),
        ln1_b: (0..d).map(|i| ((i % 11) as f32 - 5.0) * 0.01).collect(),
        ln2_w: (0..d).map(|i| 1.1 - (i % 17) as f32 * 0.015).collect(),
        ln2_b: (0..d).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect(),
        qkv_in_scale: (0..d).map(|i| 0.5 + (i % 16) as f32 * 0.06).collect(),
        o_in_scale: (0..d).map(|i| 0.6 + ((i * 3) % 16) as f32 * 0.05).collect(),
        mlp_in_scale: (0..d).map(|i| 0.4 + ((i * 5) % 16) as f32 * 0.07).collect(),
        b_q: (0..d).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect(),
        b_k: (0..d).map(|i| ((i % 15) as f32 - 7.0) * 0.02).collect(),
        b_v: (0..d).map(|i| ((i % 17) as f32 - 8.0) * 0.02).collect(),
        b_o: (0..d).map(|i| ((i % 19) as f32 - 9.0) * 0.015).collect(),
        b_mlp: (0..d).map(|i| ((i % 21) as f32 - 10.0) * 0.01).collect(),
        hadamard_qkv: true,
        hadamard_o: true,
        hadamard_mlp: true,
        qkv_mode: WhisperInputMode::DynamicOnePlane { inv: 127.0, off: 0.0 },
        o_mode: WhisperInputMode::DynamicOnePlane { inv: 127.0, off: 0.0 },
        mlp_mode: WhisperInputMode::StaticOnePlane { inv_x: 32.0, off_x: 0.0 },
    };
    let pack = WhisperPack {
        dims,
        conv1_w,
        conv1_b: vec![0.01; d],
        conv2_w,
        conv2_b: vec![-0.01; d],
        pos_emb: (0..dims.enc_frames * d).map(|i| ((i % 23) as f32 - 11.0) * 0.02).collect(),
        layers: vec![lay],
        ln_post_w: (0..d).map(|i| 1.0 + (i % 9) as f32 * 0.01).collect(),
        ln_post_b: (0..d).map(|i| ((i % 5) as f32 - 2.0) * 0.005).collect(),
    };
    let mel: Vec<f32> = (0..dims.enc_frames * 2 * dims.mel_bins).map(|i| ((i % 19) as f32 - 9.0) * 0.08).collect();
    (pack, mel)
}

#[derive(Default)]
struct DeterministicBackend {
    fast_host: bool,
}

impl WhisperBackend for DeterministicBackend {
    fn set_fast_host(&mut self, enabled: bool) {
        self.fast_host = enabled;
    }

    fn project_qkv(
        &mut self,
        _layer: usize,
        x: &[f32],
        rows: usize,
        d: usize,
        _in_scale: &[f32],
        mode: WhisperInputMode,
        q: &mut [f32],
        k: &mut [f32],
        v: &mut [f32],
        _timing: &mut WhisperTiming,
    ) -> crate::Result<()> {
        if self.fast_host
            && let (Some(simd), WhisperInputMode::DynamicOnePlane { inv, off: 0.0 }) = (detect_whisper_simd(), mode)
        {
            let chunk = 125.min(rows);
            let mut gains_simd = vec![0.0_f32; chunk];
            let mut bytes_simd = vec![0_u8; chunk * d];
            let mut gains_ref = vec![0.0_f32; chunk];
            let mut bytes_ref = vec![0_u8; chunk * d];
            simd.pack_zero_offset(&x[..chunk * d], d, &mut gains_simd, &mut bytes_simd, inv, true);
            WhisperSessionBackend::encode_chunk_into(
                None,
                &mut Vec::new(),
                &x[..chunk * d],
                chunk,
                chunk,
                d,
                &[],
                mode,
                &mut gains_ref,
                &mut bytes_ref,
            );
            assert_eq!(bytes_simd, bytes_ref);
            assert_eq!(gains_simd, gains_ref);
        }
        for r in 0..rows {
            let xr = &x[r * d..(r + 1) * d];
            let qr = &mut q[r * d..(r + 1) * d];
            let kr = &mut k[r * d..(r + 1) * d];
            let vr = &mut v[r * d..(r + 1) * d];
            for c in 0..d {
                qr[c] = xr[c] * 0.5 + xr[(c + 1) % d] * 0.25;
                kr[c] = xr[(c + 7) % d] * 0.5 - xr[(c + 13) % d] * 0.25;
                vr[c] = xr[(c + 3) % d] * 0.75 + 0.05;
            }
        }
        Ok(())
    }

    fn project_rows(
        &mut self,
        _graph_id: usize,
        is_mlp: bool,
        x: &[f32],
        rows: usize,
        d: usize,
        _in_scale: &[f32],
        _mode: WhisperInputMode,
        out: &mut [f32],
        _timing: &mut WhisperTiming,
    ) -> crate::Result<()> {
        let shift = if is_mlp { 5 } else { 11 };
        for r in 0..rows {
            let xr = &x[r * d..(r + 1) * d];
            let or = &mut out[r * d..(r + 1) * d];
            for c in 0..d {
                or[c] = xr[(c + shift) % d] * 0.4 - xr[(c + 2) % d] * 0.15;
            }
        }
        Ok(())
    }
}

#[test]
fn simd_cap_parses_known_and_unknown_values() {
    assert_eq!(SimdCap::parse(None), SimdCap::Default);
    assert_eq!(SimdCap::parse(Some(OsStr::new("avx2"))), SimdCap::Avx2);
    assert_eq!(SimdCap::parse(Some(OsStr::new(" AVX2 "))), SimdCap::Avx2);
    assert_eq!(SimdCap::parse(Some(OsStr::new("avx512"))), SimdCap::Avx512);
    assert_eq!(SimdCap::parse(Some(OsStr::new("auto"))), SimdCap::Avx512);
    assert_eq!(SimdCap::parse(Some(OsStr::new("bogus"))), SimdCap::Invalid);
    assert_eq!(SimdCap::parse(Some(OsStr::new(""))), SimdCap::Invalid);
}

#[test]
fn dx_whisper_simd_avx2_encoder_block_child() {
    let Some(out_path) = std::env::var_os("DX_TEST_WHISPER_SIMD_OUT") else { return };
    let (pack, mel) = encoder_block_fixture();
    assert!(fast_host_supported(&pack.dims));
    assert_eq!(fast_host_level(&pack.dims), Some("avx2"));
    assert_eq!(detect_whisper_simd().map(WhisperSimd::level), Some("avx2"));
    let mut backend = DeterministicBackend::default();
    let (out, _) = encode_with_host(&pack, &mut backend, &mel, 1, true).unwrap();
    assert!(backend.fast_host);
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&out_path, bytes).unwrap();
}

#[test]
fn dx_whisper_simd_avx2_gives_same_encoder_block_as_default() {
    if WhisperSimd::detect().is_none() {
        return;
    }
    let (pack, mel) = encoder_block_fixture();
    let mut default_backend = DeterministicBackend::default();
    let (default_out, _) = encode_with_host(&pack, &mut default_backend, &mel, 1, true).unwrap();
    assert!(default_backend.fast_host);

    let mut ref_backend = DeterministicBackend::default();
    let (ref_out, _) = encode_with_host(&pack, &mut ref_backend, &mel, 1, false).unwrap();
    assert!(!ref_backend.fast_host);
    assert_eq!(
        default_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ref_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    let dir = crate::TestPack::new("whisper-simd-avx2-parity");
    let out_path = dir.0.join("avx2_encoder_out.f32");
    let status = Command::new(std::env::current_exe().expect("test executable"))
        .arg("dx_whisper_simd_avx2_encoder_block_child")
        .env(ENV_WHISPER_SIMD, "avx2")
        .env("DX_TEST_WHISPER_SIMD_OUT", &out_path)
        .status()
        .expect("spawn DX_WHISPER_SIMD=avx2 child test");
    assert!(status.success(), "DX_WHISPER_SIMD=avx2 child test failed: {status}");
    let avx2_out = read(&dir.0, "avx2_encoder_out.f32");
    assert_eq!(
        avx2_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        default_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "DX_WHISPER_SIMD=avx2 encoder block diverged from default"
    );
}
