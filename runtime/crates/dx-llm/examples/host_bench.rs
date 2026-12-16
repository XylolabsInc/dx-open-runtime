// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Release-mode microbenchmark comparing exact reference vs fast SIMD host kernels,
//! precomputed RoPE tables, fused zero-copy head argmax, and Mel spectrogram extraction
//! on Qwen3-VL-2B / Gemma-4-E2B / Qwen3-ASR host shapes.

use dx_llm::host_simd::{dot_bf16_fast, geglu_fast, rms_fast, shard_argmax_scaled, silu_in_place_fast};
use dx_llm::kernels::{argmax, attend as dense_attend, swiglu, swiglu_lfm3};
use dx_llm::vlm::math::{
    Rope, RopeTable, attend as vlm_attend, attend_fast as vlm_attend_fast, dot_bf, gelu_tanh, rms, silu,
};
use dx_pack::prepost::PrePostProcessor;
use dx_pack::schema::AudioMelHint;
use std::hint::black_box;
use std::time::Instant;

fn synth(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / 8_388_608.0 - 1.0) * scale
        })
        .collect()
}

fn bench_ms(reps: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    let start = Instant::now();
    for _ in 0..reps {
        f();
    }
    start.elapsed().as_secs_f64() * 1000.0 / reps as f64
}

fn main() {
    println!("dx-open-runtime host microbenchmark ({})\n", dx_llm::build_info::summary());
    println!(
        "{:<42} {:>10} {:>10} {:>9} {:>12}",
        "Kernel (1-token shape)", "Base (ms)", "Opt (ms)", "Speedup", "MaxAbsErr"
    );
    println!("{}", "-".repeat(87));

    // 1. VLM ring attention (28 layers x 16 Q / 8 KV heads, hd=128, pos=256)
    {
        let (layers, heads, kv, hd, ctx, pos) = (28usize, 16usize, 8usize, 128usize, 512usize, 256usize);
        let q = synth(11, heads * hd, 0.8);
        let k = synth(17, ctx * kv * hd, 0.5);
        let v = synth(23, ctx * kv * hd, 0.8);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut probs = vec![0.0f32; ctx];
        let (mut out_base, mut out_opt) = (vec![0.0f32; heads * hd], vec![0.0f32; heads * hd]);
        let base = bench_ms(40, || {
            for _ in 0..layers {
                for h in 0..heads {
                    let g = h / (heads / kv) * hd;
                    vlm_attend(
                        &q[h * hd..(h + 1) * hd],
                        &k[g..],
                        &v[g..],
                        kv * hd,
                        ctx,
                        pos,
                        ctx,
                        scale,
                        &mut probs,
                        &mut out_base[h * hd..(h + 1) * hd],
                    );
                }
            }
            black_box(out_base[0]);
        });
        let opt = bench_ms(40, || {
            for _ in 0..layers {
                for h in 0..heads {
                    let g = h / (heads / kv) * hd;
                    vlm_attend_fast(
                        &q[h * hd..(h + 1) * hd],
                        &k[g..],
                        &v[g..],
                        kv * hd,
                        ctx,
                        pos,
                        ctx,
                        scale,
                        &mut probs,
                        &mut out_opt[h * hd..(h + 1) * hd],
                    );
                }
            }
            black_box(out_opt[0]);
        });
        let err = out_base.iter().zip(&out_opt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!(
            "{:<42} {:>10.4} {:>10.4} {:>8.2}x {:>12.2e}",
            "VLM Attention 28L 16H hd128 p256",
            base,
            opt,
            base / opt,
            err
        );
    }

    // 2. Dense attention (28 layers x 16 Q / 8 KV heads, hd=128, pos=256)
    {
        let (layers, heads, kv, hd, ctx, pos) = (28usize, 16usize, 8usize, 128usize, 512usize, 256usize);
        let q = synth(29, heads * hd, 0.8);
        let k = synth(31, ctx * kv * hd, 0.5);
        let v = synth(37, ctx * kv * hd, 0.8);
        let mut probs = vec![0.0f32; pos + 1];
        let (mut out_base, mut out_opt) = (vec![0.0f32; heads * hd], vec![0.0f32; heads * hd]);
        let base = bench_ms(40, || {
            for _ in 0..layers {
                dense_attend(&q, &k, &v, &mut probs, &mut out_base, kv, hd, false);
            }
            black_box(out_base[0]);
        });
        let opt = bench_ms(40, || {
            for _ in 0..layers {
                dense_attend(&q, &k, &v, &mut probs, &mut out_opt, kv, hd, true);
            }
            black_box(out_opt[0]);
        });
        let err = out_base.iter().zip(&out_opt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!(
            "{:<42} {:>10.4} {:>10.4} {:>8.2}x {:>12.2e}",
            "Dense Attention 28L 16H hd128 p256",
            base,
            opt,
            base / opt,
            err
        );
    }

    // 3. RMSNorm (57 norms/token, d=2048)
    {
        let (norms, d) = (57usize, 2048usize);
        let x = synth(41, d, 2.0);
        let w = synth(43, d, 1.0);
        let (mut out_base, mut out_opt) = (vec![0.0f32; d], vec![0.0f32; d]);
        let base = bench_ms(400, || {
            for _ in 0..norms {
                rms(&x, Some(&w), &mut out_base, 1e-6);
            }
            black_box(out_base[0]);
        });
        let opt = bench_ms(400, || {
            for _ in 0..norms {
                rms_fast(&x, Some(&w), &mut out_opt, 1e-6);
            }
            black_box(out_opt[0]);
        });
        let err = out_base.iter().zip(&out_opt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("{:<42} {:>10.4} {:>10.4} {:>8.2}x {:>12.2e}", "VLM RMSNorm 57x d2048", base, opt, base / opt, err);
    }

    // 4. SwiGLU (28 layers x ffn=6144)
    {
        let (layers, f) = (28usize, 6144usize);
        let g = synth(47, f, 4.0);
        let u = synth(53, f, 2.0);
        let (mut out_base, mut out_opt) = (vec![0.0f32; f], vec![0.0f32; f]);
        let base = bench_ms(100, || {
            for _ in 0..layers {
                swiglu(&g, &u, &mut out_base);
            }
            black_box(out_base[0]);
        });
        let opt = bench_ms(100, || {
            for _ in 0..layers {
                swiglu_lfm3(&g, &u, &mut out_opt);
            }
            black_box(out_opt[0]);
        });
        let err = out_base.iter().zip(&out_opt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("{:<42} {:>10.4} {:>10.4} {:>8.2}x {:>12.2e}", "SwiGLU 28L ffn6144", base, opt, base / opt, err);
    }

    // 5. GeGLU (35 layers x ffn=6144, Gemma-4)
    {
        let (layers, f) = (35usize, 6144usize);
        let g = synth(59, f, 4.0);
        let u = synth(61, f, 2.0);
        let (mut out_base, mut out_opt) = (vec![0.0f32; f], vec![0.0f32; f]);
        let base = bench_ms(80, || {
            for _ in 0..layers {
                for i in 0..f {
                    out_base[i] = gelu_tanh(g[i]) * u[i];
                }
            }
            black_box(out_base[0]);
        });
        let opt = bench_ms(80, || {
            for _ in 0..layers {
                geglu_fast(&g, &u, &mut out_opt);
            }
            black_box(out_opt[0]);
        });
        let err = out_base.iter().zip(&out_opt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!(
            "{:<42} {:>10.4} {:>10.4} {:>8.2}x {:>12.2e}",
            "GeGLU 35L ffn6144 (Gemma-4)",
            base,
            opt,
            base / opt,
            err
        );
    }

    // 6. SiLU in-place (18 DeltaNet layers x conv_dim=6144, Qwen3.5)
    {
        let (layers, cd) = (18usize, 6144usize);
        let src = synth(67, cd, 4.0);
        let (mut out_base, mut out_opt) = (src.clone(), src.clone());
        let base = bench_ms(120, || {
            for _ in 0..layers {
                out_base.copy_from_slice(&src);
                for v in &mut out_base {
                    *v = silu(*v);
                }
            }
            black_box(out_base[0]);
        });
        let opt = bench_ms(120, || {
            for _ in 0..layers {
                out_opt.copy_from_slice(&src);
                silu_in_place_fast(&mut out_opt);
            }
            black_box(out_opt[0]);
        });
        let err = out_base.iter().zip(&out_opt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!(
            "{:<42} {:>10.4} {:>10.4} {:>8.2}x {:>12.2e}",
            "SiLU in-place 18L cd6144 (Qwen3.5)",
            base,
            opt,
            base / opt,
            err
        );
    }

    // 7. Precomputed RoPE table vs dynamic sincosf (128 prompt rows, hd=128)
    {
        let inv: Vec<f32> = (0..64).map(|i| 1.0 / 1_000_000.0f32.powf(2.0 * i as f32 / 128.0)).collect();
        let table = RopeTable::new(&inv, 1024);
        let (mut r_base, mut r_opt) = (Rope::default(), Rope::default());
        let base = bench_ms(400, || {
            for p in 0..128 {
                r_base.set(&inv, p);
            }
            black_box(r_base.cos[0]);
        });
        let opt = bench_ms(400, || {
            for p in 0..128 {
                table.fill(p, &inv, &mut r_opt);
            }
            black_box(r_opt.cos[0]);
        });
        let err = r_base.cos.iter().zip(&r_opt.cos).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!(
            "{:<42} {:>10.4} {:>10.4} {:>8.2}x {:>12.2e}",
            "RoPE table fill 128 rows hd128",
            base,
            opt,
            base / opt,
            err
        );
    }

    // 8. Fused zero-copy LM-head rescale+argmax vs materialized logits+argmax (vocab=262,144 Gemma-4)
    {
        let vocab = 262_144usize;
        let raw = synth(71, vocab, 12.0);
        let out_s = synth(73, vocab, 1.5);
        let gain = 2.5f32;
        let mut logits = vec![0.0f32; vocab];
        let (mut idx_base, mut idx_opt) = (0usize, 0usize);
        let base = bench_ms(400, || {
            for ((d, &r), &s) in logits.iter_mut().zip(&raw).zip(&out_s) {
                *d = r * (s * gain);
            }
            idx_base = argmax(&logits);
            black_box(idx_base);
        });
        let opt = bench_ms(400, || {
            let (i, v) = shard_argmax_scaled(&raw, &[], &out_s, gain);
            idx_opt = i;
            black_box(v);
        });
        assert_eq!(idx_base, idx_opt);
        println!(
            "{:<42} {:>10.4} {:>10.4} {:>8.2}x {:>12}",
            "LM-Head rescale+argmax vocab 262k",
            base,
            opt,
            base / opt,
            "0 (exact)"
        );
    }

    // 9. BF16 dense dot product (2048x2048 projection for host verification)
    {
        let (rows, k) = (2048usize, 2048usize);
        let x = synth(79, k, 1.0);
        let wf = synth(83, rows * k, 0.25);
        let wb: Vec<u16> = wf.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let (mut y_base, mut y_opt) = (vec![0.0f32; rows], vec![0.0f32; rows]);
        let base = bench_ms(40, || {
            for r in 0..rows {
                y_base[r] = dot_bf(&x, &wb[r * k..(r + 1) * k]);
            }
            black_box(y_base[0]);
        });
        let opt = bench_ms(40, || {
            for r in 0..rows {
                y_opt[r] = dot_bf16_fast(&x, &wb[r * k..(r + 1) * k]);
            }
            black_box(y_opt[0]);
        });
        let err = y_base.iter().zip(&y_opt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!(
            "{:<42} {:>10.4} {:>10.4} {:>8.2}x {:>12.2e}",
            "BF16 dot 2048x2048 (host verify)",
            base,
            opt,
            base / opt,
            err
        );
    }

    // 10. Audio Mel spectrogram (5s @ 16 kHz, Qwen3-ASR 128 mels)
    {
        let pcm: Vec<f32> =
            (0..80_000).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin()).collect();
        let hint = AudioMelHint {
            sample_rate: 16_000,
            n_fft: 400,
            hop_length: 160,
            win_length: 400,
            n_mels: 128,
            f_min: 0.0,
            f_max: 8_000.0,
            log_floor: 1e-10,
            center: true,
        };
        let mel_ms = bench_ms(10, || {
            let mel = PrePostProcessor::audio_mel_spectrogram(&pcm, &hint).unwrap();
            black_box(mel[0]);
        });
        println!(
            "\nAudio Mel spectrogram (5s 16kHz, n_fft=400, 128 mels): {mel_ms:.2} ms (precomputed basis + sparse spans)"
        );
    }
}
