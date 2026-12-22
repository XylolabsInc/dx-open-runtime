// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::*;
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
    let (rows, heads, kv_heads, hd) = (35, 4, 2, 8);
    let (qw, kvw) = (heads * hd, kv_heads * hd);
    let q: Vec<_> = (0..rows * qw).map(|i| (i as f32 + 1.0).sin()).collect();
    let k: Vec<_> = (0..rows * kvw).map(|i| (i as f32 * 0.7).cos()).collect();
    let v: Vec<_> = (0..rows * kvw).map(|i| i as f32 / 100.0 - 1.0).collect();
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
    let mut attention = Attention::new(rows, heads, hd, kvw).unwrap();
    attention.run(pool.as_ref(), [&q, &k, &v], &mut got, &mut VisionTiming::default()).unwrap();
    close(&got, &want);
    let mut serial = vec![0.0; want.len()];
    attention.run(None, [&q, &k, &v], &mut serial, &mut VisionTiming::default()).unwrap();
    assert_eq!(got, serial);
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

    let good = shared.join("\n") + "\n";
    for (from, to) in [("v00_qkv", "v00_q"), (" 0.25 3 4 ", " 0.25 2 4 "), ("v00_down", "v00_up")] {
        fixture.write("vit_graphs.txt", good.replacen(from, to, 1));
        assert!(fixture.load(1).is_err(), "{from} -> {to}");
    }
}

/// The device path through the production session on a mock card: padded outputs, uneven scales and a
/// short last block (8 rows in graphs of 3) must give what the CPU path gives with the same weights.
#[test]
fn device_backend_on_a_mock_card_matches_the_cpu_path() {
    use dx_rt_test::{MockCard, SessionPlan as MockPlan, Submission as MockSubmission};

    const SEQ: usize = 3;
    let fixture = Fixture::new();
    let scales: Vec<f32> = (0..SCALE_COUNT).map(|i| 0.5 + 0.25 * (i * 7 % 11) as f32).collect();
    fixture.write("scales.f32", scales.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    let encoder = fixture.load(2).unwrap();
    // Multiples of 1/16 up to 14/16 are exact in BF16.
    let weights: Vec<f32> =
        (0..encoder.pack.weight_count).map(|i| ((i * 37 + 11) % 29) as f32 / 16.0 - 0.875).collect();
    fixture.write(
        "dense.bf16",
        weights.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect::<Vec<_>>(),
    );
    let pixels = Fixture::pixels();
    let mut dense = encoder.fp32_backend(&fixture.0.join("dense.bf16")).unwrap();
    let (want, _) = encoder.encode_with_backend(&mut dense, &pixels).unwrap();

    let graphs = &encoder.pack.graphs;
    let paths: Vec<_> = graphs.iter().map(|g| fixture.0.join(format!("{}.dxnn", g.name))).collect();
    for (g, path) in graphs.iter().zip(&paths) {
        assert_eq!(g.seq, SEQ);
        crate::test_dxnn::write_dxnn(path, SEQ, g.input, g.output.next_multiple_of(64), b"w", 960);
    }
    let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
    let shapes: Vec<_> = graphs.iter().map(|g| (g.input, g.output, g.weights.clone(), g.scales.clone())).collect();
    {
        let mut card = card.lock().unwrap();
        card.exec_inf_us = Some(10);
        card.eval = Some(Box::new(move |slot, input, output| {
            let (k, n, w, s) = &shapes[slot as usize];
            let (stride, padded) = (k.next_multiple_of(16), n.next_multiple_of(64));
            for r in 0..SEQ {
                let x: Vec<f32> = (0..*k)
                    .map(|i| f32::from_le_bytes(input[(r * stride + i) * 4..][..4].try_into().unwrap()))
                    .collect();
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
    let plan = MockPlan::open(&paths).unwrap();
    let encodings = encoder.pack.check_models(&paths).unwrap();
    let session = plan.load(MockSubmission::Fast, 0).unwrap();
    let mut device = DeviceBackend::new(session, &encoder.pack, encoder.pool.as_ref(), encodings);
    let (got, timing) = encoder.encode_with_backend(&mut device, &pixels).unwrap();
    assert!(want.data.iter().any(|v| v.abs() > 0.1), "a reference of zeros proves nothing");
    let peak = want.data.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    for (g, w) in got.data.iter().zip(&want.data) {
        assert!((g - w).abs() <= 2e-5 * peak, "device {g}, CPU {w}");
    }
    // Eight graphs over 8 rows take three calls each; the last graph has two pooled rows.
    assert_eq!(timing.calls, 8 * 3 + 1);
    assert_total(timing);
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
