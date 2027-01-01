// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::math::{FAST_ATTN_ENV, split_duration};
use super::pack::read_graphs;
use super::*;
use crate::test_dxnn::{write_dxnn, write_vla_row_dxnn};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const CONFIG: &str = r#"{"vision_config":{"hidden_activation":"gelu_pytorch_tanh","standardize":false}}"#;
const HOST: &str = "g4vit 1 4 8 1 4 8 2 3 2 4 1e-6\n\
    pos 32\ncos 32\nsin 32\nv00_in_ln 4\nv00_q_ln 4\nv00_k_ln 4\n\
    v00_post_attn_ln 4\nv00_pre_ffn_ln 4\nv00_post_ffn_ln 4\n";
const GRAPHS: &str = "patch 768 4 3 -1e30 1e30 -1e30 1e30\n\
    v00_q 4 4 3 -0.25 0.25 -0.5 0.5\nv00_k 4 4 3 -1e30 1e30 -1e30 1e30\n\
    v00_v 4 4 3 -1e30 1e30 -1e30 1e30\nv00_o 4 4 3 -1e30 1e30 -1e30 1e30\n\
    v00_gate 4 8 3 -1e30 1e30 -1e30 1e30\nv00_up 4 8 3 -1e30 1e30 -1e30 1e30\n\
    v00_down 8 4 3 -1e30 1e30 -1e30 1e30\nembed_proj 4 3 3 -1e30 1e30 -1e30 1e30\n";
const SCALE_COUNT: usize = PATCH_WIDTH + 4 + 4 * 8 + 3 * 12 + 7;

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("dx-vision-{}-{id}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let fixture = Self(dir);
        fixture.write("config.json", CONFIG);
        fixture.write("g4vit.txt", HOST);
        fixture.write("vit_graphs.txt", GRAPHS);
        fixture.write_host();
        fixture.write("scales.f32", 1.25f32.to_le_bytes().repeat(SCALE_COUNT));
        fixture
    }

    fn write(&self, name: &str, data: impl AsRef<[u8]>) {
        fs::write(self.0.join(name), data).unwrap();
    }

    fn write_host(&self) {
        let positions =
            [(2f32, 0f32), (0.0, 1.0), (1.0, 1.0), (3.0, 0.0), (0.0, 0.0), (3.0, 1.0), (1.0, 0.0), (2.0, 1.0)];
        let mut host = vec![0.25f32; 32];
        for f in [f32::cos, f32::sin] {
            for (x, y) in positions {
                host.extend([f(x), f(x), f(y), f(y)]);
            }
        }
        host.extend([1.0; 24]);
        self.write("vit_host.f32", host.iter().flat_map(|&v| v.to_le_bytes()).collect::<Vec<_>>());
    }

    fn load(&self, threads: usize) -> Result<VisionEncoder> {
        VisionEncoder::load(&self.0, None, threads)
    }

    fn pixels() -> Vec<f32> {
        let mut data = vec![0.0; PIXEL_ROWS * PATCH_WIDTH];
        data[..8 * PATCH_WIDTH].fill(100.0);
        for (r, row) in data.as_chunks_mut::<PATCH_WIDTH>().0.iter_mut().take(8).enumerate() {
            row[..4].copy_from_slice(&[r as f32 / 8.0, 0.5, 0.25, 0.75]);
        }
        data
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= 2e-6 * w.abs().max(1.0), "{i}: got {g}, expected {w}");
    }
}

#[test]
fn rms_norm_with_and_without_weights() {
    let x = [1.0, -2.0, 3.0, -4.0, 0.0, 0.0, 0.0, 0.0];
    let weights = [2.0, 1.0, -0.5, 0.0];
    let mut y = [0.0; 8];
    let eps = 0.125;
    let inverse = 1.0 / (30.0f32 / 4.0 + eps).sqrt();
    norm_into(None, &x, &weights, eps, &mut y).unwrap();
    close(&y, &[2.0 * inverse, -2.0 * inverse, -1.5 * inverse, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let mut v = x;
    norm_in_place(None, &mut v, 4, None, eps).unwrap();
    close(&v, &x.map(|e| e * inverse));
}

#[test]
fn rotary_uses_two_independent_axes() {
    let mut x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let c = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0];
    let s = [1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, -1.0];
    rotary(None, &mut x, 8, 8, &c, &s).unwrap();
    assert_eq!(x, [-3.0, 2.0, 1.0, 4.0, 5.0, 8.0, 7.0, -6.0]);
}

#[test]
fn attention_matches_plain_bidirectional_reference() {
    // the second case fills more than one block of queries, two panels of value channels and short tails
    for (rows, heads, kv_heads, hd) in [(35, 4, 2, 8), (53, 4, 2, 20)] {
        let mut attention = Attention::new(rows, heads, hd, kv_heads * hd).unwrap();
        // the second round has other inputs: nothing may be left from the first
        for round in [0.0f32, 0.37] {
            attention_round(&mut attention, (rows, heads, kv_heads, hd), round);
        }
    }
}

fn attention_round(attention: &mut Attention, (rows, heads, kv_heads, hd): (usize, usize, usize, usize), round: f32) {
    let (qw, kvw) = (heads * hd, kv_heads * hd);
    let q: Vec<_> = (0..rows * qw).map(|i| (i as f32 + 1.0 + round).sin()).collect();
    let k: Vec<_> = (0..rows * kvw).map(|i| (i as f32 * 0.7 + round).cos()).collect();
    let v: Vec<_> = (0..rows * kvw).map(|i| (i % 700) as f32 / 100.0 - 1.0 + round).collect();
    let mut want = vec![0.0; q.len()];
    for r in 0..rows {
        for h in 0..heads {
            let (q_at, kv_at) = (r * qw + h * hd, (h / (heads / kv_heads)) * hd);
            let scores: Vec<f32> =
                (0..rows).map(|j| (0..hd).map(|e| q[q_at + e] * k[j * kvw + kv_at + e]).sum()).collect();
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<_> = scores.iter().map(|s| (s - peak).exp()).collect();
            let sum: f32 = weights.iter().sum();
            for e in 0..hd {
                want[q_at + e] = weights.iter().enumerate().map(|(j, w)| w / sum * v[j * kvw + kv_at + e]).sum();
            }
        }
    }
    let mut got = vec![0.0; want.len()];
    let pool = crate::pool(2).unwrap();
    attention.run(pool.as_ref(), [&q, &k, &v], &mut got, &mut VisionTiming::default()).unwrap();
    close(&got, &want);
    let mut serial = vec![0.0; want.len()];
    attention.run(None, [&q, &k, &v], &mut serial, &mut VisionTiming::default()).unwrap();
    assert_eq!(got, serial);
}

#[test]
fn vision_receipt_matches_allocated_attention_path() {
    use dx_rt::PathSwitch;
    for (request, simd, mode, level, reason) in [
        (PathSwitch::Unset, Some("avx512"), "fast", "avx512", None),
        (PathSwitch::Unset, None, "default", "reference", Some("simd_unavailable")),
        (PathSwitch::Off, Some("avx512"), "default", "reference", None),
        (PathSwitch::On, Some("avx512"), "fast", "avx512", None),
        (PathSwitch::On, Some("avx2"), "fast", "avx2", None),
        (PathSwitch::On, None, "default", "reference", Some("simd_unavailable")),
        (PathSwitch::Invalid, Some("avx512"), "fast", "avx512", Some("invalid_value")),
    ] {
        let path = math::attention_path(request, simd);
        let attn = Attention::with_fast(8, 2, 4, 8, path.mode == "fast").unwrap();
        assert_eq!((path.mode, path.level, path.reason), (mode, level, reason));
        assert_eq!(attn.uses_fast_buffers(), mode == "fast");
        assert_eq!(attn.uses_default_buffers(), mode == "default");
    }
}

#[test]
fn attention_new_follows_env_flag() {
    let attn = Attention::new(8, 2, 4, 8).unwrap();
    if dx_rt::PathSwitch::read(FAST_ATTN_ENV).enabled(true) && crate::host_simd::simd_level(true).is_some() {
        assert!(attn.uses_fast_buffers(), "{FAST_ATTN_ENV}=1 must omit full scores/context buffers");
    } else {
        assert!(attn.uses_default_buffers(), "reference Attention::new must allocate full scores/context buffers");
    }
}

#[test]
fn fast_attention_is_bit_exact_with_default_across_shapes_and_threads() {
    let pool2 = crate::pool(2).unwrap();
    let pool6 = crate::pool(6).unwrap();
    for (rows, heads, kv_heads, hd) in
        [(1, 1, 1, 4), (5, 2, 1, 16), (6, 2, 2, 17), (35, 4, 2, 8), (53, 4, 2, 20), (100, 4, 2, 33), (192, 12, 12, 64)]
    {
        let mut default = Attention::with_fast(rows, heads, hd, kv_heads * hd, false).unwrap();
        let mut fast = Attention::with_fast(rows, heads, hd, kv_heads * hd, true).unwrap();
        assert!(default.uses_default_buffers(), "default mode must allocate scores/context");
        assert!(fast.uses_fast_buffers(), "fast mode must omit full scores/context buffers");

        let (qw, kvw) = (heads * hd, kv_heads * hd);
        for (round_idx, (round, amp)) in [(0.0f32, 1.0f32), (0.37, 1.0), (1.13, 12.0)].into_iter().enumerate() {
            let q: Vec<_> = (0..rows * qw).map(|i| (i as f32 + 1.0 + round).sin() * amp).collect();
            let k: Vec<_> = (0..rows * kvw).map(|i| (i as f32 * 0.7 + round).cos() * amp).collect();
            let v: Vec<_> = (0..rows * kvw).map(|i| (i % 700) as f32 / 100.0 - 1.0 + round).collect();

            let mut want = vec![0.0f32; q.len()];
            let mut default_timing = VisionTiming::default();
            default.run(pool2.as_ref(), [&q, &k, &v], &mut want, &mut default_timing).unwrap();

            for (label, pool) in [("serial", None), ("2t", pool2.as_ref()), ("6t", pool6.as_ref())] {
                let mut got = vec![f32::NAN; q.len()];
                let mut timing = VisionTiming::default();
                let start = Instant::now();
                fast.run(pool, [&q, &k, &v], &mut got, &mut timing).unwrap();
                let elapsed = start.elapsed();
                for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        w.to_bits(),
                        "shape=({rows},{heads},{kv_heads},{hd}) round={round_idx} {label} idx={i}: got {g} != want {w}"
                    );
                }
                timing.finish(elapsed.max(timing.attention()), ProjectionTiming::default()).unwrap();
                assert_total(timing);
            }
        }
    }
}

#[test]
fn split_duration_always_sums_to_wall() {
    let us = Duration::from_micros;
    for (wall, a, b, c) in [
        (Duration::ZERO, 0, 0, 0),
        (us(1000), 0, 0, 0),
        (us(1000), 1, 1, 1),
        (Duration::from_nanos(17), 3, 5, 7),
        (us(522_000), 210_000_000, 170_000_000, 142_000_000),
    ] {
        let (da, db, dc) = split_duration(wall, a, b, c);
        assert_eq!(da + db + dc, wall, "wall={wall:?} ({a},{b},{c})");
    }
}

#[test]
fn pooling_uses_positions_and_scales_by_root_width() {
    let fixture = Fixture::new();
    let encoder = fixture.load(1).unwrap();
    assert_eq!(encoder.pack.pool_members, [1, 2, 4, 6, 0, 3, 5, 7]);
    let x: Vec<_> = (0..8).flat_map(|r| [r as f32, 1.0, 0.0, -1.0]).collect();
    let mut y = [0.0; 8];
    spatial_pool(None, &x, 4, 4, &encoder.pack.pool_members, &mut y).unwrap();
    assert_eq!(y, [6.5, 2.0, 0.0, -2.0, 7.5, 2.0, 0.0, -2.0]);
}

#[test]
fn row_gain_covers_the_calibrated_grid() {
    let scales = [2.0, 0.25, 1.0];
    let mut packed = [0.0; 3];
    for row in [[1.0, -6.0, 0.0], [-2.0, 12.0, 0.0], [0.0; 3]] {
        let gain = crate::kernels::normalize(&row, &scales, &mut packed);
        assert!(packed.iter().all(|p| (-128.0 / 127.0..=1.0).contains(p)));
        assert_eq!(gain, (row[0] * scales[0]).abs().max(1e-8));
        close(&packed.map(|u| u * gain), &[row[0] * 2.0, row[1] * 0.25, 0.0]);
    }
}

#[test]
fn clipping_wraps_the_projection() {
    struct Probe;
    impl LinearBackend for Probe {
        fn project(&mut self, op: ProjectOp<'_>, out: &mut [f32], _: &mut Timing) -> Result<()> {
            assert_eq!(op.x, [0.25, -0.25, 0.125, 0.0]);
            out.copy_from_slice(&[10.0, -10.0, 0.125, 0.0]);
            Ok(())
        }
    }
    let encoder = Fixture::new().load(1).unwrap();
    let mut probe = Probe;
    let mut project = Projector::new(&mut probe, &encoder.pack, None);
    let x = [1.0, -2.0, 0.125, 0.0];
    let mut out = [0.0; 4];
    let mut pack_time = Duration::ZERO;
    project.run(1, &x, &mut [&mut out], &mut pack_time).unwrap();
    assert_eq!(out, [0.5, -0.5, 0.125, 0.0]);
    assert_eq!(x, [1.0, -2.0, 0.125, 0.0]);
}

fn expected_embeddings() -> Vec<f32> {
    [3.25f32, 3.75]
        .into_iter()
        .flat_map(|mean| {
            let x = [2.0 * (mean / 4.0 - 0.75), 0.5, -0.5, 1.5];
            let rms = (x.iter().map(|v| v * v).sum::<f32>() / 4.0 + 1e-6).sqrt();
            [x[0] / rms, x[1] / rms, x[2] / rms]
        })
        .collect()
}

#[test]
fn tiny_pack_runs_end_to_end_on_mock_and_bf16_backends() {
    #[derive(Default)]
    struct Mock(Vec<usize>);
    impl LinearBackend for Mock {
        fn project(&mut self, op: ProjectOp<'_>, out: &mut [f32], _: &mut Timing) -> Result<()> {
            self.0.push(op.graph_id);
            out.fill(0.0);
            if matches!(op.graph_id, 0 | 8) {
                for (x, y) in op.x.chunks_exact(op.k).zip(out.chunks_exact_mut(op.n)) {
                    y.copy_from_slice(&x[..op.n]);
                }
            }
            Ok(())
        }
    }
    let fixture = Fixture::new();
    let encoder = fixture.load(2).unwrap();
    let pixels = Fixture::pixels();
    let mut mock = Mock::default();
    let (tokens, timing) = encoder.encode_with_backend(&mut mock, &pixels).unwrap();
    assert_eq!(mock.0, (0..9).collect::<Vec<_>>());
    assert_eq!((tokens.rows, tokens.width), (2, 3));
    close(&tokens.data, &expected_embeddings());
    assert_total(timing);

    let mut weights = vec![0u16; encoder.pack.weight_count];
    for g in [&encoder.pack.graphs[0], &encoder.pack.graphs[8]] {
        for o in 0..g.output {
            weights[g.weights.start + o * g.input + o] = 0x3f80;
        }
    }
    let write_weights =
        |w: &[u16]| fixture.write("dense.bf16", w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    write_weights(&weights);
    {
        let mut dense = encoder.fp32_backend(&fixture.0.join("dense.bf16")).unwrap();
        let (dense, timing) = encoder.encode_with_backend(&mut dense, &pixels).unwrap();
        assert_eq!(timing.calls, 0);
        assert_total(timing);
        assert_eq!(tokens, dense);
    }
    weights[0] = 0x7f80;
    write_weights(&weights);
    let err = encoder.fp32_backend(&fixture.0.join("dense.bf16")).err().unwrap();
    assert!(err.to_string().contains("non-finite BF16"));
}

/// One graph for `q`, `k`, `v` and one for `gate`, `up` hold the rows of the separate graphs, so the CPU path must
/// give the same bytes with the same weight file. Each part keeps its own clip bounds.
#[test]
fn shared_graphs_match_separate_ones() {
    let fixture = Fixture::new();
    let separate = fixture.load(2).unwrap();
    let weights: Vec<f32> =
        (0..separate.pack.weight_count).map(|i| ((i * 37 + 11) % 29) as f32 / 16.0 - 0.875).collect();
    fixture.write(
        "dense.bf16",
        weights.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect::<Vec<_>>(),
    );
    let dense = fixture.0.join("dense.bf16");
    let run = |encoder: &VisionEncoder| {
        encoder.encode_with_backend(&mut encoder.fp32_backend(&dense).unwrap(), &Fixture::pixels()).unwrap().0
    };
    let bounds = |line: &str| line.split_whitespace().skip(4).map(str::to_owned).collect::<Vec<_>>();
    let set_input = |line: &str, from: &str| {
        let (mut words, from) = (line.split_whitespace().map(str::to_owned).collect::<Vec<_>>(), bounds(from));
        words[4..6].clone_from_slice(&from[..2]);
        words.join(" ")
    };
    // parts of one graph share the input clip of its first projection
    let mut lines: Vec<String> = GRAPHS.lines().map(str::to_owned).collect();
    for (to, from) in [(2, 1), (3, 1), (6, 5)] {
        lines[to] = set_input(&lines[to], &lines[from].clone());
    }
    fixture.write("vit_graphs.txt", lines.join("\n") + "\n");
    let loose = run(&fixture.load(2).unwrap());
    // different and tight output bounds: a part with the bounds of its neighbour would show
    for (line, bound) in [(1, "0.2"), (2, "0.1"), (3, "0.15"), (5, "0.3"), (6, "0.05")] {
        let words: Vec<_> = lines[line].split_whitespace().take(6).map(str::to_owned).collect();
        lines[line] = format!("{} -{bound} {bound}", words.join(" "));
    }
    fixture.write("vit_graphs.txt", lines.join("\n") + "\n");
    let want = run(&fixture.load(2).unwrap());
    let merge = |name: &str, ids: &[usize]| {
        let words: Vec<Vec<&str>> = ids.iter().map(|&i| lines[i].split_whitespace().collect()).collect();
        let total: usize = words.iter().map(|w| w[2].parse::<usize>().unwrap()).sum();
        let parts: Vec<_> = words.iter().map(|w| format!("{} {} {}", w[2], w[6], w[7])).collect();
        let first = &words[0];
        format!("{name} {} {total} {} {} {} {} {}", first[1], first[3], first[4], first[5], ids.len(), parts.join(" "))
    };
    let shared = [
        merge("patch", &[0]),
        merge("v00_qkv", &[1, 2, 3]),
        merge("v00_o", &[4]),
        merge("v00_mlp_in", &[5, 6]),
        merge("v00_down", &[7]),
        merge("embed_proj", &[8]),
    ];
    fixture.write("vit_graphs.txt", shared.join("\n") + "\n");
    // the two shared inputs appear once each instead of three times and twice
    fixture.write("scales.f32", 1.25f32.to_le_bytes().repeat(SCALE_COUNT - 3 * 4));
    let encoder = fixture.load(2).unwrap();
    assert_eq!((encoder.pack.layout, encoder.pack.graphs.len()), (Layout::Shared, 6));
    let got = run(&encoder);
    assert!(want.data.iter().any(|v| v.abs() > 0.1), "a reference of zeros proves nothing");
    assert_eq!(got, want);
    assert_ne!(want, loose, "the output bounds must act");

    let good = shared.join("\n") + "\n";
    for (from, to) in [("v00_qkv", "v00_q"), (" 0.25 3 4 ", " 0.25 2 4 "), ("v00_down", "v00_up")] {
        fixture.write("vit_graphs.txt", good.replacen(from, to, 1));
        assert!(fixture.load(1).is_err(), "{from} -> {to}");
    }
}

/// The CPU path and a mock card with FP32 graphs, on the same weights.
#[test]
fn device_backend_on_a_mock_card_matches_the_cpu_path() {
    let fixture = CardFixture::new(GRAPHS, SCALE_COUNT);
    let mut dense = fixture.encoder.fp32_backend(&fixture.files.0.join("dense.bf16")).unwrap();
    let (want, _) = fixture.encoder.encode_with_backend(&mut dense, &Fixture::pixels()).unwrap();
    let (got, timing) = fixture.run(&[], false);
    assert!(want.data.iter().any(|v| v.abs() > 0.1), "a reference of zeros proves nothing");
    let peak = want.data.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    for (g, w) in got.data.iter().zip(&want.data) {
        assert!((g - w).abs() <= 2e-5 * peak, "device {g}, CPU {w}");
    }
    // Eight graphs over 8 rows take three calls each; the last graph has two pooled rows.
    assert_eq!(timing.calls, 8 * 3 + 1);
    assert_total(timing);
}

/// INT8 rows from the host against the same codes made on the card from FP32 rows, in a pack with shared graphs.
#[test]
fn int8_rows_give_what_the_card_makes_of_fp32_rows() {
    let fixture = CardFixture::new(SHARED_GRAPHS, SCALE_COUNT - 3 * 4);
    let (want, timing) = fixture.run(&[], true);
    assert_eq!(timing.calls, 5 * 3 + 1);
    assert!(want.data.iter().any(|v| v.abs() > 0.1), "a reference of zeros proves nothing");
    for int8 in [&[0, 1, 2, 3, 4, 5][..], &[1, 3]] {
        let (got, timing) = fixture.run(int8, true);
        assert_eq!(got, want, "INT8 graphs {int8:?}");
        assert_total(timing);
    }
}

const SHARED_GRAPHS: &str = "patch 768 4 3 -1e30 1e30 1 4 -1e30 1e30\n\
    v00_qkv 4 12 3 -2 2 3 4 -1 1 4 -0.5 0.5 4 -0.75 0.75\nv00_o 4 4 3 -1e30 1e30 1 4 -1e30 1e30\n\
    v00_mlp_in 4 16 3 -1e30 1e30 2 8 -1 1 8 -0.5 0.5\nv00_down 8 4 3 -1e30 1e30 1 4 -1e30 1e30\n\
    embed_proj 4 3 3 -1e30 1e30 1 3 -1e30 1e30\n";

/// A pack with uneven scales and weights that are exact in BF16, for the production session on a mock card.
struct CardFixture {
    files: Fixture,
    encoder: VisionEncoder,
    weights: Vec<f32>,
}

impl CardFixture {
    const SEQ: usize = 3;

    fn new(graphs: &str, scale_count: usize) -> Self {
        let files = Fixture::new();
        files.write("vit_graphs.txt", graphs);
        let scales: Vec<f32> = (0..scale_count).map(|i| 0.5 + 0.25 * (i * 7 % 11) as f32).collect();
        files.write("scales.f32", scales.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let encoder = files.load(2).unwrap();
        // Multiples of 1/16 up to 14/16 are exact in BF16.
        let weights: Vec<f32> =
            (0..encoder.pack.weight_count).map(|i| ((i * 37 + 11) % 29) as f32 / 16.0 - 0.875).collect();
        let bf16 = weights.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes());
        files.write("dense.bf16", bf16.collect::<Vec<_>>());
        Self { files, encoder, weights }
    }

    /// Encode with the graphs in `int8` taking INT8 rows. `quantize`: the card rounds FP32 rows to the INT8 grid.
    /// Padded outputs hold junk, and the last block is short (8 rows in graphs of 3).
    fn run(&self, int8: &[usize], quantize: bool) -> (SoftTokens, VisionTiming) {
        use dx_rt_test::{MockCard, SessionPlan as MockPlan, Submission as MockSubmission};

        const SEQ: usize = CardFixture::SEQ;
        let graphs = &self.encoder.pack.graphs;
        let dir = self.files.0.join(format!("graphs-{}", int8.len()));
        fs::create_dir_all(&dir).unwrap();
        let paths: Vec<_> = graphs.iter().map(|g| dir.join(format!("{}.dxnn", g.name))).collect();
        for (i, (g, path)) in graphs.iter().zip(&paths).enumerate() {
            assert_eq!(g.seq, SEQ);
            let padded = g.output.next_multiple_of(64);
            if int8.contains(&i) {
                write_vla_row_dxnn(path, SEQ, g.input, padded, "single", 127.0, 0.0, 0.0, b"w", 960);
            } else {
                write_dxnn(path, SEQ, g.input, padded, b"w", 960);
            }
        }
        let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        let shapes: Vec<_> = graphs.iter().map(|g| (g.input, g.output, g.weights.clone(), g.scales.clone())).collect();
        let (weights, scales, int8) = (self.weights.clone(), self.encoder.pack.scales.clone(), int8.to_vec());
        let grid = dx_rt::RowInputConversion { inv: 127.0, off: 0.0, radius: 1.0 };
        {
            let mut card = card.lock().unwrap();
            card.exec_inf_us = Some(10);
            card.eval = Some(Box::new(move |slot, input, output| {
                let (k, n, w, s) = &shapes[slot as usize];
                let (stride, padded) = (k.next_multiple_of(16), n.next_multiple_of(64));
                for r in 0..SEQ {
                    let value = |i: usize| {
                        if int8.contains(&(slot as usize)) {
                            return f32::from(input[(i / 64 * SEQ + r) * 64 + i % 64] as i8) / 127.0;
                        }
                        let v = f32::from_le_bytes(input[(r * stride + i) * 4..][..4].try_into().unwrap());
                        if quantize {
                            f32::from(crate::quant::device_input_q_on_grid(v, grid) as i8) / 127.0
                        } else {
                            v
                        }
                    };
                    let x: Vec<f32> = (0..*k).map(value).collect();
                    assert!(x.iter().all(|v| v.abs() <= 1.0), "input outside the calibrated grid");
                    for o in 0..padded {
                        // The graph holds W / (input scale * output scale). Padding channels hold junk.
                        let y = if o < *n {
                            let row = &weights[w.start + o * k..][..*k];
                            x.iter().zip(row).zip(&scales[s.start..]).map(|((x, w), s)| x * w / s).sum::<f32>()
                                / scales[s.start + k + o]
                        } else {
                            1e6
                        };
                        output[(r * padded + o) * 4..][..4].copy_from_slice(&y.to_le_bytes());
                    }
                }
            }));
        }
        let checked = self.encoder.pack.check_models(&paths).unwrap();
        let session = MockPlan::open(&paths).unwrap().load(MockSubmission::Fast, 0).unwrap();
        let encodings = checked.into_iter().map(|(_, encoding)| encoding).collect();
        let mut device = DeviceBackend::new(session, &self.encoder.pack, self.encoder.pool.as_ref(), encodings);
        self.encoder.encode_with_backend(&mut device, &Fixture::pixels()).unwrap()
    }
}

/// The simulator must get the bytes that the device gets, and be told their order.
#[test]
fn simulator_gets_int8_rows_in_device_order() {
    use std::os::unix::fs::PermissionsExt;

    let dir = Fixture::new();
    dir.write(
        "fake-sim",
        "#!/bin/sh\necho \"$*\" > \"$0.args\"\nfor last; do :; done\nhead -c 1024 /dev/zero > \"$last\"\n",
    );
    let sim = dir.0.join("fake-sim");
    fs::set_permissions(&sim, fs::Permissions::from_mode(0o755)).unwrap();
    let work = dir.0.join("work");
    let encoding = VlaRowInput::Single(dx_rt::RowInputConversion { inv: 127.0, off: 0.0, radius: 1.0 });
    let mut backend = SimBackend::new(&sim, vec![dir.0.join("unused.dxnn")], 2, &work)
        .unwrap()
        .with_padded_outputs(vec![vec![1.0]])
        .with_encodings(vec![Some(encoding)]);
    // 3 rows of 66 channels in frames of 2 rows: blocks of 64 channels, then rows
    let x: Vec<f32> = (0..3 * 66).map(|i| if i % 66 == 0 { 2.0 } else { (i % 66) as f32 / 64.0 - 0.5 }).collect();
    let op = ProjectOp { graph_id: 0, x: &x, k: 66, n: 1, rows: 3, in_scale: &[1.0; 66] };
    backend.project_profiled(op, &mut [1.0; 3], &mut ProjectionTiming::default()).unwrap();
    let args = fs::read_to_string(dir.0.join("fake-sim.args")).unwrap();
    assert!(args.starts_with("run --frames 2 --input-order blocked "), "{args}");
    let bytes = fs::read(work.join("in.bin")).unwrap();
    assert_eq!(bytes.len(), 2 * 2 * 128);
    for frame in 0..2 {
        for r in 0..2 {
            for c in 0..128 {
                let row = frame * 2 + r;
                let v = if row < 3 && c < 66 { x[row * 66 + c] / 2.0 } else { 0.0 };
                let got = bytes[frame * 256 + (c / 64 * 2 + r) * 64 + c % 64] as i8;
                assert_eq!(got, (v * 127.0).round_ties_even() as i8, "frame {frame} row {r} channel {c}");
            }
        }
    }
}

#[test]
fn shared_graph_lists_are_checked() {
    let fixture = Fixture::new();
    let path = fixture.0.join("vit_graphs.txt");
    let mut dims = fixture.load(1).unwrap().pack.dims;
    dims.depth = 2;
    let lines: Vec<&str> = SHARED_GRAPHS.lines().collect();
    let second: Vec<_> = lines[1..5].iter().map(|l| l.replace("v00", "v01")).collect();
    let good =
        [&lines[..5], &second.iter().map(String::as_str).collect::<Vec<_>>(), &lines[5..]].concat().join("\n") + "\n";
    fixture.write("vit_graphs.txt", &good);
    let (layout, graphs, _, weights) = read_graphs(&path, &dims).unwrap();
    assert_eq!((layout, graphs.len(), graphs[5].parts.len()), (Layout::Shared, 10, 3));
    assert_eq!(weights, graphs.iter().map(|g| g.input * g.output).sum::<usize>());
    for (from, to) in [
        ("v00_mlp_in 4 16 3 -1e30 1e30 2 8", "v00_mlp_in 4 16 3 -1e30 1e30 2 9"),
        ("v00_mlp_in 4 16 3 -1e30 1e30 2", "v00_mlp_in 4 16 3 -1e30 1e30 3"),
        ("v00_mlp_in 4 16 3 -1e30 1e30 2", "v00_mlp_in 4 16 3 -1e30 1e30 18446744073709551615"),
        ("v01_down", "v00_down"),
        ("8 -0.5 0.5\nv00_down", "8 0.5 -0.5\nv00_down"),
        ("8 -0.5 0.5\nv00_down", "8 nan 0.5\nv00_down"),
    ] {
        assert!(good.contains(from), "{from}");
        fixture.write("vit_graphs.txt", good.replacen(from, to, 1));
        assert!(read_graphs(&path, &dims).is_err(), "{from} -> {to}");
    }

    // two query heads of 4: key/value widths of 4 and 8 are both legal, but all layers need the same one
    dims.heads = 2;
    let list = |kv: [usize; 2]| {
        let layer = |l: usize| {
            let (kv, q) = (kv[l], 8);
            format!(
                "v0{l}_qkv 4 {} 3 -1 1 3 {q} -1 1 {kv} -1 1 {kv} -1 1\nv0{l}_o {q} 4 3 -1 1 1 4 -1 1\n\
                 v0{l}_mlp_in 4 16 3 -1 1 2 8 -1 1 8 -1 1\nv0{l}_down 8 4 3 -1 1 1 4 -1 1\n",
                q + 2 * kv
            )
        };
        format!("{}\n{}{}{}\n", lines[0], layer(0), layer(1), lines[5])
    };
    for (kv, good) in [([4, 4], true), ([8, 8], true), ([4, 8], false), ([8, 4], false), ([3, 3], false)] {
        fixture.write("vit_graphs.txt", list(kv));
        assert_eq!(read_graphs(&path, &dims).is_ok(), good, "key/value widths {kv:?}");
    }
}

#[test]
fn changed_graph_files_are_noticed() {
    let fixture = Fixture::new();
    let encoder = fixture.load(1).unwrap();
    let graphs = fixture.0.join("graphs");
    let write = |inv: f32, output: usize| -> Vec<Checked> {
        for g in &encoder.pack.graphs {
            let path = graphs.join(format!("{}.dxnn", g.name));
            write_vla_row_dxnn(&path, g.seq, g.input, output, "single", inv, 0.0, 0.0, b"w", 960);
        }
        let paths = encoder.pack.graph_paths(&graphs).unwrap();
        paths.iter().zip(&encoder.pack.graphs).map(|(p, g)| dx_rt::inspect_vla_row(p, g.input).unwrap()).collect()
    };
    let models = |files: &[Checked]| files.iter().map(|(model, _)| model.clone()).collect::<Vec<_>>();
    fs::create_dir_all(&graphs).unwrap();
    let (checked, grid, shape) = (write(127.0, 64), write(126.5, 64), write(127.0, 128));
    assert!(same_files(&checked, &models(&checked), &checked));
    assert!(!same_files(&checked, &models(&grid), &grid), "another INT8 grid");
    assert!(!same_files(&checked, &models(&shape), &checked), "another shape in the plan");
    assert!(!same_files(&checked, &models(&checked)[..checked.len() - 1], &checked), "a missing graph");
}

#[test]
fn int8_graph_files_are_checked() {
    let fixture = Fixture::new();
    let encoder = fixture.load(1).unwrap();
    let graphs = fixture.0.join("graphs");
    for g in &encoder.pack.graphs {
        write_dxnn(&graphs.join(format!("{}.dxnn", g.name)), g.seq, g.input, 64, b"w", 960);
    }
    let paths = encoder.pack.graph_paths(&graphs).unwrap();
    let q = graphs.join("v00_q.dxnn");
    write_vla_row_dxnn(&q, 3, 4, 64, "single", 127.0, 0.0, 0.0, b"w", 960);
    assert!(encoder.pack.check_models(&paths).unwrap()[1].1.is_some());
    for (rows, input, output, kind, inv) in [
        (4, 4, 64, "single", 127.0),      // rows
        (3, 5, 64, "single", 127.0),      // inputs
        (3, 4, 128, "single", 127.0),     // outputs
        (3, 4, 64, "single", 254.0),      // the grid ends at 0.5
        (3, 4, 64, "single", 1.0),        // three codes
        (3, 4, 64, "projection2", 127.0), // two planes
    ] {
        let low_gain = if kind == "single" { 0.0 } else { 33.0 / 8192.0 };
        write_vla_row_dxnn(&q, rows, input, output, kind, inv, 0.0, low_gain, b"w", 960);
        let err = encoder.pack.check_models(&paths).unwrap_err().to_string();
        assert!(err.contains("v00_q.dxnn"), "{rows} {input} {output} {kind} {inv}: {err}");
        assert_eq!(err.contains("INT8 input grid"), inv != 127.0, "{err}");
    }
}

#[test]
fn non_finite_rows_stop_every_projection() {
    struct Probe(f32);
    impl LinearBackend for Probe {
        fn project(&mut self, _: ProjectOp<'_>, out: &mut [f32], _: &mut Timing) -> Result<()> {
            out.fill(0.25);
            *out.last_mut().unwrap() = self.0;
            Ok(())
        }
    }
    let fixture = Fixture::new();
    fixture.write("vit_graphs.txt", SHARED_GRAPHS);
    fixture.write("scales.f32", 1.25f32.to_le_bytes().repeat(SCALE_COUNT - 3 * 4));
    let encoder = fixture.load(2).unwrap();
    for pool in [None, encoder.pool.as_ref()] {
        // graph 1 has bounds and three parts, graph 2 neither
        for (id, widths) in [(1, &[4usize, 4, 4][..]), (2, &[4])] {
            let run = |x: &[f32], last: f32| {
                let mut outs: Vec<_> = widths.iter().map(|w| vec![0.0f32; 2 * w]).collect();
                let mut outs: Vec<_> = outs.iter_mut().map(Vec::as_mut_slice).collect();
                let mut probe = Probe(last);
                let mut project = Projector::new(&mut probe, &encoder.pack, pool);
                project.run(id, x, &mut outs, &mut Duration::default()).map_err(|e| e.to_string())
            };
            run(&[0.5; 8], 0.25).unwrap();
            for bad in [f32::NAN, f32::INFINITY] {
                let mut x = [0.5; 8];
                x[7] = bad;
                assert!(run(&x, 0.25).unwrap_err().contains("non-finite input"), "graph {id}");
                assert!(run(&[0.5; 8], bad).unwrap_err().contains("non-finite output"), "graph {id}");
            }
        }
    }
}

#[test]
fn simulator_handles_padded_channels_scales_and_short_tail() {
    use std::os::unix::fs::PermissionsExt;

    let dir = Fixture::new();
    dir.write("fake-sim", "#!/bin/sh\ncp \"$5\" \"$6\"\n");
    let sim = dir.0.join("fake-sim");
    fs::set_permissions(&sim, fs::Permissions::from_mode(0o755)).unwrap();
    let work = dir.0.join("work");
    // Copy the input to the output so the sim sends back all 64 channels.
    let mut backend = SimBackend::new(&sim, vec![dir.0.join("unused.dxnn")], 2, &work)
        .unwrap()
        .with_padded_outputs(vec![vec![3.0, 0.5, 7.0]]);
    let mut x = vec![0.0f32; 3 * 64];
    x[..3].copy_from_slice(&[2.0, -4.0, 0.25]);
    x[64..67].copy_from_slice(&[-8.0, 4.0, 0.5]);
    let mut in_scale = [1.0; 64];
    in_scale[..3].copy_from_slice(&[2.0, 0.5, 4.0]);
    let op = ProjectOp { graph_id: 0, x: &x, k: 64, n: 3, rows: 3, in_scale: &in_scale };
    let mut out = [0.0; 9];
    let mut timing = ProjectionTiming::default();
    backend.project_profiled(op, &mut out, &mut timing).unwrap();
    assert_eq!((backend.calls(), timing.calls, timing.firmware), (1, 1, Duration::ZERO));
    close(&out, &[12.0, -1.0, 7.0, -48.0, 1.0, 14.0, 0.0, 0.0, 0.0]);
    let packed = read_f32(&work.join("in.bin"), 2 * 64 * 2).unwrap();
    assert_eq!(&packed[..6], &[1.0, -1.0, -0.5, 0.125, 0.25, 0.125]);
    assert!(packed[128..].iter().all(|&v| v == 0.0));
}

#[test]
fn published_configs_load_from_the_text_pack() {
    let root = std::env::temp_dir().join(format!("dx-vision-root-{}", std::process::id()));
    let dir = root.join("vision/pack");
    let fixture = Fixture::new();
    fs::create_dir_all(&dir).unwrap();
    fs::create_dir_all(root.join("pack")).unwrap();
    for name in ["g4vit.txt", "vit_graphs.txt", "vit_host.f32", "scales.f32"] {
        fs::copy(fixture.0.join(name), dir.join(name)).unwrap();
    }
    assert!(VisionEncoder::load(&dir, None, 1).unwrap_err().to_string().contains("pass --model-config"));
    for (kind, ok) in [("default", true), ("axial", true), ("linear", false)] {
        let rope = format!(r#""standardize":false,"rope_parameters":{{"rope_type":"{kind}"}}"#);
        fs::write(root.join("pack/config.json"), CONFIG.replace(r#""standardize":false"#, &rope)).unwrap();
        assert_eq!(VisionEncoder::load(&dir, None, 1).is_ok(), ok, "{kind}");
    }
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn malformed_pack_files_return_errors() {
    let fixture = Fixture::new();
    for (name, data, expected) in [
        ("g4vit.txt", HOST.replacen("g4vit 1", "g4vit 18446744073709551615", 1), "number of host tensors"),
        ("g4vit.txt", HOST.replace("pos 32", "pos 31"), "expected pos 32"),
        ("g4vit.txt", HOST.replace("1e-6", "NaN"), "invalid float NaN"),
        ("vit_graphs.txt", GRAPHS.replace("v00_v 4 4", "v00_v 4 5"), "expected v00_v 4 4"),
        ("vit_graphs.txt", GRAPHS.replace("-0.25 0.25", "0.25 -0.25"), "reversed clip bounds"),
        ("vit_graphs.txt", GRAPHS.replace("4 4 3", "4 4 0"), "invalid size 0"),
        ("config.json", CONFIG.replace("false", "true"), "requires std_bias and std_scale"),
        ("config.json", CONFIG.replace("gelu_pytorch_tanh", "silu"), "must be gelu_pytorch_tanh"),
    ] {
        fixture.write(name, data);
        let err = fixture.load(1).unwrap_err().to_string();
        assert!(err.contains(expected), "got {err}, expected {expected}");
        let original = match name {
            "g4vit.txt" => HOST,
            "vit_graphs.txt" => GRAPHS,
            _ => CONFIG,
        };
        fixture.write(name, original);
    }
    fixture.write("scales.f32", 0.0f32.to_le_bytes().repeat(SCALE_COUNT));
    assert!(fixture.load(1).unwrap_err().to_string().contains("scales must be positive"));
    fixture.write("vit_host.f32", f32::NAN.to_le_bytes().repeat(120));
    assert!(fixture.load(1).unwrap_err().to_string().contains("finite FP32"));
    fixture.write("vit_host.f32", [0; 4]);
    assert!(fixture.load(1).unwrap_err().to_string().contains("expected 480 bytes"));
}

#[test]
fn packs_that_need_too_much_memory_are_refused() {
    let fixture = Fixture::new();
    // 16 padded rows x 4 buffers of `ffn` values reach the limit of 2^30 at 2^24; below it the short scale file stops it
    for (ffn, expected) in [(1usize << 23, "scales.f32: expected"), (1 << 24, "4 GiB"), (1 << 50, "4 GiB")] {
        let graphs = GRAPHS
            .replace("v00_gate 4 8", &format!("v00_gate 4 {ffn}"))
            .replace("v00_up 4 8", &format!("v00_up 4 {ffn}"))
            .replace("v00_down 8", &format!("v00_down {ffn}"));
        fixture.write("vit_graphs.txt", graphs);
        fixture.write("g4vit.txt", HOST.replacen("g4vit 1 4 8", &format!("g4vit 1 4 {ffn}"), 1));
        let err = fixture.load(1).unwrap_err().to_string();
        assert!(err.contains(expected), "ffn {ffn}: got {err}, expected {expected}");
    }
    // a 128-row graph takes 128 rows for 8 patches: more than the limit, although 16 padded rows would fit
    fixture.write("g4vit.txt", HOST.replacen("g4vit 1 4 8", &format!("g4vit 1 4 {}", 1 << 22), 1));
    for (rows, expected) in [(3, "scales.f32: expected"), (128, "4 GiB")] {
        let graphs = GRAPHS
            .replace("v00_gate 4 8 3", &format!("v00_gate 4 {} {rows}", 1 << 22))
            .replace("v00_up 4 8", &format!("v00_up 4 {}", 1 << 22))
            .replace("v00_down 8", &format!("v00_down {}", 1 << 22));
        fixture.write("vit_graphs.txt", graphs);
        let err = fixture.load(1).unwrap_err().to_string();
        assert!(err.contains(expected), "{rows} rows: got {err}, expected {expected}");
    }
    // 40 layers of width 2^23 on 4 patches: the buffers fit, the RMSNorm weights of all layers do not
    let (width, depth) = (1usize << 23, 40);
    let mut host = format!("g4vit {depth} {width} 8 1 4 4 2 3 2 2 1e-6\npos {}\ncos 16\nsin 16\n", 4 * width);
    let clips = "3 -1e30 1e30 -1e30 1e30\n";
    let mut graphs = format!("patch 768 {width} {clips}");
    for l in 0..depth {
        for (name, size) in
            [("in", width), ("q", 4), ("k", 4), ("post_attn", width), ("pre_ffn", width), ("post_ffn", width)]
        {
            host += &format!("v{l:02}_{name}_ln {size}\n");
        }
        for (name, input, output) in [
            ("q", width, 4),
            ("k", width, 4),
            ("v", width, 4),
            ("o", 4, width),
            ("gate", width, 8),
            ("up", width, 8),
            ("down", 8, width),
        ] {
            graphs += &format!("v{l:02}_{name} {input} {output} {clips}");
        }
    }
    fixture.write("g4vit.txt", host);
    fixture.write("vit_graphs.txt", graphs + &format!("embed_proj {width} 3 {clips}"));
    let err = fixture.load(1).unwrap_err().to_string();
    assert!(err.contains("host tables or scales are larger than 4 GiB"), "got {err}");
}

#[test]
fn simulator_validates_every_graph_shape_before_running() {
    let fixture = Fixture::new();
    let encoder = fixture.load(1).unwrap();
    let graphs = fixture.0.join("graphs");
    for g in &encoder.pack.graphs {
        crate::test_dxnn::write_dxnn(&graphs.join(format!("{}.dxnn", g.name)), g.seq, g.input, 64, b"w", 960);
    }
    let sim = fixture.0.join("fake-sim");
    fixture.write("fake-sim", "unused");
    assert!(encoder.sim_backend(&sim, &graphs, &fixture.0.join("work")).is_ok());
    crate::test_dxnn::write_dxnn(&graphs.join("embed_proj.dxnn"), 3, 4, 16, b"w", 960);
    let err = encoder.sim_backend(&sim, &graphs, &fixture.0.join("work")).unwrap_err().to_string();
    assert!(err.contains("embed_proj.dxnn") && err.contains("3 rows of 4 -> 64"), "{err}");
}

#[test]
fn pixel_files_must_be_complete_and_fit_the_grid() {
    let fixture = Fixture::new();
    let encoder = fixture.load(1).unwrap();
    let path = fixture.0.join("photo.f32");
    let error = || encoder.read_pixels(&path).unwrap_err().to_string();
    let mut values = Fixture::pixels();
    values[8 * PATCH_WIDTH..].fill(0.0);
    let write = |v: &[f32]| fixture.write("photo.f32", v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    write(&values);
    assert!(error().contains("export_gemma4_pixels.py"), "a missing grid file");
    for (grid, ok) in [("2 4\n", true), ("4 2", false), ("8 1", false), ("2", false), ("2 4 1", false), ("2 x", false)]
    {
        fixture.write("photo.grid", grid);
        assert_eq!(encoder.read_pixels(&path).is_ok(), ok, "{grid}");
    }
    assert!(error().contains("grid of 2 x 4 patches"));
    fixture.write("photo.grid", "2 4\n");
    // A black last patch is a valid picture, not padding.
    values[7 * PATCH_WIDTH..].fill(0.0);
    write(&values);
    assert_eq!(encoder.read_pixels(&path).unwrap(), values);
    values[8 * PATCH_WIDTH] = 0.5;
    write(&values);
    assert!(error().contains("more than 8 patches"));
    assert!(encoder.encode_with_backend(&mut Unreachable, &values).unwrap_err().to_string().contains("more than 8"));
    values[8 * PATCH_WIDTH] = f32::NAN;
    write(&values);
    assert!(error().contains("finite FP32"));
    write(&values[1..]);
    assert!(error().contains("expected"));
}

struct Unreachable;

impl LinearBackend for Unreachable {
    fn project(&mut self, _: ProjectOp<'_>, _: &mut [f32], _: &mut Timing) -> Result<()> {
        unreachable!("the pixels are refused first")
    }
}

fn assert_total(t: VisionTiming) {
    assert_eq!(t.wall, t.npu_fw + t.npu_rt + t.attention() + t.norm + t.act + t.pack + t.pool + t.other);
    assert_eq!(t.attention(), t.qk + t.softmax + t.pv);
}

#[test]
fn timing_charges_firmware_and_io_once() {
    let us = Duration::from_micros;
    let mut graph = ProjectionTiming::default();
    graph.record(us(20), us(9), us(4), us(12));
    graph.record(us(20), us(9), us(4), us(5));
    let mut timing = VisionTiming { qk: us(2), softmax: us(3), pv: us(4), norm: us(1), ..VisionTiming::default() };
    timing.finish(us(60), graph).unwrap();
    assert_eq!(
        (timing.npu_fw, timing.npu_rt, timing.pack, timing.other, timing.calls),
        (us(16), us(6), us(26), us(2), 2)
    );
    assert_total(timing);
}

#[test]
fn step_a_graph_validation_checks_flat_rank2_shapes() {
    let fixture = Fixture::new();
    let encoder = fixture.load(1).unwrap();
    let graphs = fixture.0.join("step_a_graphs");
    fs::create_dir_all(&graphs).unwrap();
    for (id, g) in encoder.pack.graphs.iter().enumerate() {
        let k_pad = g.input.next_multiple_of(64);
        let extra_pad = encoder.pack.step_a_extra_width(id).next_multiple_of(64);
        let out_pad = g.output.next_multiple_of(64);
        write_dxnn(
            &graphs.join(format!("{}.dxnn", g.name)),
            1,
            g.seq * (k_pad + extra_pad),
            g.seq * out_pad,
            b"w",
            960,
        );
    }
    let paths = encoder.pack.graph_paths(&graphs).unwrap();
    assert_eq!(encoder.pack.check_step_a_models(&paths).unwrap().len(), encoder.pack.graphs.len());

    // Dropping the concatenated pos_embed slice from patch must be rejected before opening a session.
    let patch_g = &encoder.pack.graphs[0];
    write_dxnn(
        &graphs.join("patch.dxnn"),
        1,
        patch_g.seq * patch_g.input.next_multiple_of(64),
        patch_g.seq * patch_g.output.next_multiple_of(64),
        b"w",
        960,
    );
    let err = encoder.pack.check_step_a_models(&paths).unwrap_err().to_string();
    assert!(err.contains("patch.dxnn") && err.contains("Step-A graph"), "{err}");
}

#[test]
fn step_a_encoder_matches_reference_with_zero_extra_launches() {
    #[derive(Default)]
    struct MockStepA {
        called: Vec<usize>,
        saw_raw_pixels: bool,
        saw_pos: bool,
        saw_o_res: bool,
        saw_down_res: bool,
    }
    impl StepABackend for MockStepA {
        fn run_step_a(&mut self, op: StepAOp<'_>, out: &mut [f32], timing: &mut ProjectionTiming) -> Result<()> {
            self.called.push(op.graph_id);
            timing.record(Duration::ZERO, Duration::ZERO, Duration::ZERO, Duration::ZERO);
            match op.graph_id {
                0 => {
                    // Patch must receive raw [0, 1] pixels (row 0 lane 0 == 0.0, not -1.0) and pos_embed.
                    self.saw_raw_pixels = (op.x[0] - 0.0).abs() < 1e-6 && (op.x[1] - 0.5).abs() < 1e-6;
                    let pos = op.extra.expect("patch must receive pos_embed");
                    self.saw_pos = pos.len() == op.rows * op.n;
                    for r in 0..op.rows {
                        for c in 0..op.n {
                            out[r * op.n + c] = 2.0 * (op.x[r * op.k + c] - 0.5) + pos[r * op.n + c];
                        }
                    }
                }
                4 | 7 => {
                    // o_proj / down_proj receive residual hidden in `extra`; zero linear -> output = residual.
                    let res = op.extra.expect("residual graph must receive hidden");
                    if op.graph_id == 4 {
                        self.saw_o_res = true;
                    } else {
                        self.saw_down_res = true;
                    }
                    out.copy_from_slice(res);
                }
                8 => {
                    // embed_proj fuses unweighted RMSNorm + identity projection.
                    assert!(op.extra.is_none());
                    let mut normed = op.x.to_vec();
                    norm_in_place(None, &mut normed, op.k, None, 1e-6)?;
                    for r in 0..op.rows {
                        out[r * op.n..(r + 1) * op.n].copy_from_slice(&normed[r * op.k..r * op.k + op.n]);
                    }
                }
                _ => {
                    assert!(op.extra.is_none());
                    out.fill(0.0);
                }
            }
            Ok(())
        }
    }

    let fixture = Fixture::new();
    let encoder = fixture.load(1).unwrap();
    let pixels = Fixture::pixels();
    let mut mock = MockStepA::default();
    let (tokens, timing) = encoder.encode_step_a_with_backend(&mut mock, &pixels).unwrap();
    assert_eq!(mock.called, (0..9).collect::<Vec<_>>());
    assert!(mock.saw_raw_pixels && mock.saw_pos && mock.saw_o_res && mock.saw_down_res);
    assert_eq!(timing.calls, 9);
    assert_eq!((tokens.rows, tokens.width), (2, 3));
    close(&tokens.data, &expected_embeddings());
    assert_total(timing);
}
