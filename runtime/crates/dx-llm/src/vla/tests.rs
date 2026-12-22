// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::file_sums::{FILE_SUMS, sha256_hex};
use super::score::{RunIdentity, compare_chunk, score_directory};
use super::*;
use crate::vla::pack::Op;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub(super) const TINY: &str = "\
vla 1
model smolvla
image 4 1 2 1
vision 4 2 1 6 64 1e-6
prefix 4 2 6 64 1e-5
expert 2 2 4 1e-5
attention 2 1 2 10000 2
features 8 2 2 4 2 4
embedding 2 2
flow 10 0.004 4
";

const BASE: &str = "\
vla 1
model smolvla
image 512 16 4 3
vision 768 12 12 3072 128 1e-6
prefix 960 16 2560 128 1e-5
expert 720 16 2048 1e-5
attention 15 5 64 10000 2
features 49280 48 6 32 6 32
embedding 30.98386677 30.98386677
flow 10 0.004 4
";

pub(super) struct TestDir(pub(super) PathBuf);

impl TestDir {
    pub(super) fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "dx-vla-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(super) fn tensor_file(path: &Path, blocks: &[(String, Vec<f32>)]) {
    let mut bytes = b"DXVLAF32".to_vec();
    bytes.extend_from_slice(&(blocks.len() as u64).to_le_bytes());
    for (id, data) in blocks {
        let mut name = [0u8; 64];
        name[..id.len()].copy_from_slice(id.as_bytes());
        bytes.extend(name);
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
    }
    for (_, data) in blocks {
        bytes.extend(data.iter().flat_map(|v| v.to_le_bytes()));
    }
    std::fs::write(path, bytes).unwrap();
}

fn fixture(pack: &Path, config: &str) -> Layout {
    let config = Config::parse(config).unwrap();
    let layout = Layout::new(&config);
    let data = layout
        .host
        .iter()
        .rev()
        .map(|(name, len)| {
            let value =
                if name.ends_with("_weight") || name == "state_divisor" || name == "action_scale" { 1.0 } else { 0.0 };
            (name.clone(), vec![value; *len])
        })
        .collect::<Vec<_>>();
    tensor_file(&pack.join("host.f32"), &data);
    layout
}

fn image() -> Image {
    Image { height: 4, width: 4, pixels: (0..48).map(|i| i * 5).collect() }
}

fn observation(noise: Option<Vec<f32>>) -> Observation {
    Observation { cameras: vec![image()], tokens: vec![3, 4], state: vec![0.25, -0.5], noise }
}

#[test]
fn large_residual_adds_match_scalar() {
    let src = seeded_noise(10, 768 * 1024);
    let delta = seeded_noise(11, src.len());
    let want: Vec<_> = src.iter().zip(&delta).map(|(x, d)| (x + d).to_bits()).collect();
    let mut got = src;
    add_residual(&mut got, &delta, None);
    assert!(got.iter().map(|x| x.to_bits()).eq(want));
}

#[test]
fn config_checks_checkpoint_geometry_and_limits() {
    let config = Config::parse(BASE).unwrap();
    assert_eq!(config.max_prefix(), 241);
    assert_eq!(config.grid().pow(2), 1024);
    assert_eq!(config.heads.query(), 960);
    assert_eq!(config.heads.key_value(), 320);
    assert_eq!(config.steps, 10);
    let layout = Layout::new(&config);
    let op = |name: &str| layout.ops.iter().find(|op| op.name == name).unwrap();
    assert_eq!(op("vision_connector").input, 12288);
    assert_eq!(op("prefix_00_qkv").output, 1600);
    assert_eq!(op("expert_00_o").input, 960);
    assert_eq!(op("expert_01_k").input, 320);
    assert_eq!(op("expert_01_k").rows, 128);
    assert_eq!(op("expert_01_q").rows, 64);
    assert!(op("state_proj").host_allowed);
    assert!(!op("time_in").host_allowed && !op("action_in").host_allowed);
    for bad in [
        format!("{BASE}\nflow 10 .004 4"),
        BASE.replace("vision 768 12", "vision 768 11"),
        BASE.replace("prefix 960 16 2560 128", "prefix 960 16 2560 64"),
        BASE.replace("expert 720 16", "expert 720 8"),
        BASE.replace("features 49280", "features 0"),
    ] {
        assert!(Config::parse(&bad).is_err(), "{bad}");
    }
}

#[test]
fn observation_decodes_le_payload_and_rejects_trailing_bytes() {
    let obs = observation(Some(seeded_noise(7, CHUNK_ROWS * 4)));
    let img = &obs.cameras[0];
    let mut bytes = b"DXVLAOB1".to_vec();
    for word in [1, 2, 2, (CHUNK_ROWS * 4) as u32, img.height as u32, img.width as u32] {
        bytes.extend(word.to_le_bytes());
    }
    bytes.extend_from_slice(&img.pixels);
    bytes.extend(obs.tokens.iter().flat_map(|v| v.to_le_bytes()));
    bytes.extend(obs.state.iter().chain(obs.noise.as_ref().unwrap()).flat_map(|v| v.to_le_bytes()));
    let result = Observation::decode(&bytes).unwrap();
    assert_eq!(result.cameras[0].pixels, img.pixels);
    assert_eq!(result.tokens, obs.tokens);
    assert_eq!(result.state, obs.state);
    assert_eq!(result.noise, obs.noise);
    assert!(Observation::decode(&bytes[..bytes.len() - 1]).is_err());
    bytes.push(0);
    assert!(Observation::decode(&bytes).is_err());
}

#[test]
fn euler_and_time_embedding_match_scalar_references() {
    let steps = 10;
    let mut x = [0.25f32, 0.5];
    let initial = x;
    let mut times = Vec::new();
    let mut completed = Vec::new();
    euler(
        &mut x,
        steps,
        |t, x, _| {
            times.push(t);
            Ok(x.iter().map(|v| v + t).collect())
        },
        |i, _| completed.push(i),
    )
    .unwrap();
    for (&y, start) in x.iter().zip(initial) {
        let mut reference = f64::from(start);
        for (i, &actual) in times.iter().enumerate() {
            let t = (10 - i) as f64 / 10.0;
            reference -= (reference + t) / 10.0;
            assert_eq!(actual, t as f32);
        }
        assert!((f64::from(y) - reference).abs() < 1e-6);
    }
    assert_eq!(completed, (0..10).collect::<Vec<_>>());
    for (k, period) in [0.004, 0.04, 0.4, 4.0].into_iter().enumerate() {
        let angle = 2.0 * std::f64::consts::PI * 0.375 / period;
        let e = time_embedding(0.375, 8, 0.004, 4.0);
        assert!((f64::from(e[k]) - angle.sin()).abs() < 5e-8);
        assert!((f64::from(e[k + 4]) - angle.cos()).abs() < 5e-8);
    }
    assert_eq!(time_embedding(0.0, 4, 0.004, 4.0), [0.0, 0.0, 1.0, 1.0]);
}

#[test]
fn seeded_noise_restarts_and_preserves_odd_prefixes() {
    let first = seeded_noise(9001, 101);
    assert_eq!(first, seeded_noise(9001, 101));
    assert_eq!(first, seeded_noise(9001, 102)[..101]);
    assert_ne!(first, seeded_noise(9000, 101));
    assert!(first.iter().all(|x| x.is_finite()));
    assert!(seeded_noise(9001, 0).is_empty());
}

#[test]
fn state_mask_and_joint_causal_mask_match_scalar_attention() {
    let h = Heads { q: 1, kv: 1, dim: 1 };
    let prefix = Kv::new(&[0.0; 3], &[1.0, 3.0, 8.0], h);
    assert_eq!(attend(&[0.0; 3], h, None, &prefix, Mask::StateLast, false), [2.0, 2.0, 4.0]);
    let suffix = Kv::new(&[0.0; 2], &[4.0, 14.0], h);
    assert_eq!(attend(&[0.0; 2], h, Some(&prefix), &suffix, Mask::Causal, false), [4.0, 6.0]);
    assert_eq!(attend(&[0.0; 2], h, Some(&prefix), &suffix, Mask::Full, false), [6.0, 6.0]);
}

#[test]
fn camera_patch_order_and_pixel_shuffle_match_scalar_indexing() {
    let config = Config::parse(TINY).unwrap();
    let image = Image { height: 1, width: 2, pixels: vec![0, 128, 255, 255, 128, 0] };
    let p = patches(&image, &config);
    assert_eq!(p[..24], [-1.0; 24]);
    assert_eq!([p[24], p[30], p[33]], [-1.0, 0.5, 1.0]);
    assert_eq!(
        shuffle((0..16).map(|i| i as f32).collect(), 4, 1, 2),
        [0., 1., 4., 5., 2., 3., 6., 7., 8., 9., 12., 13., 10., 11., 14., 15.]
    );
}

#[derive(Debug)]
struct MockProjections {
    calls: Arc<Mutex<Vec<(String, usize)>>>,
}

impl Projections for MockProjections {
    fn fused(&self, _id: OpId) -> bool {
        false
    }

    fn run(&mut self, _id: OpId, op: &Op, x: &[f32], _t: &mut Timing) -> Result<Vec<f32>> {
        let rows = x.len() / op.input;
        self.calls.lock().unwrap().push((op.name.clone(), rows));
        let mut values = Vec::new();
        for row in x.chunks_exact(op.input) {
            values.extend((0..op.output).map(|i| row[i % op.input] / 10.0 + 0.01 * i as f32));
        }
        Ok(values)
    }
}

#[test]
fn prefix_and_cross_kv_are_computed_once_per_observation() {
    let dir = TestDir::new();
    let layout = fixture(&dir.0, TINY);
    let host = Tensors::open(&dir.0.join("host.f32"), layout.host.iter().map(|(n, c)| (n.as_str(), *c))).unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut model = Vla {
        config: Config::parse(TINY).unwrap(),
        layout,
        host,
        token_embed: None,
        projections: Box::new(MockProjections { calls: Arc::clone(&calls) }),
        exact_host_math: false,
    };
    let obs = observation(None);
    let first = model.infer(&obs, InferenceOptions::default()).unwrap();
    assert_eq!(first.timings.len(), 13);
    let entries = calls.lock().unwrap();
    let count = |name, rows| entries.iter().filter(|(n, r)| n == name && *r == rows).count();
    assert_eq!(count("vision_patch", 16), 1);
    assert_eq!(count("prefix_00_qkv", 7), 1);
    assert_eq!(count("prefix_01_qkv", 7), 1);
    assert_eq!(count("expert_01_k", 7), 1);
    assert_eq!(count("expert_01_v", 7), 1);
    assert_eq!(count("expert_00_qkv", 50), 10);
    assert_eq!(count("expert_01_q", 50), 10);
    assert_eq!(count("action_out", 50), 10);
    drop(entries);
    let second = model.infer(&obs, InferenceOptions::default()).unwrap();
    assert_eq!(first.actions, second.actions);
    assert_eq!(first.noise_fingerprint, second.noise_fingerprint);
    assert_eq!(calls.lock().unwrap().iter().filter(|(n, _)| n == "prefix_00_qkv").count(), 2);
}

#[test]
fn host_fp32_and_pi05_run_without_graph_files() {
    for config in [
        TINY.to_owned(),
        TINY.replace("smolvla", "pi05")
            .replace("image 4 1 2", "image 4 1 1")
            .replace("attention 2 1 2 10000 2", "attention 2 1 2 10000 1")
            .replace("features 8 2 2 4", "features 8 2 2 0"),
    ] {
        let dir = TestDir::new();
        let layout = fixture(&dir.0, &config);
        std::fs::write(dir.0.join("vla.txt"), &config).unwrap();
        let file = dir.0.join("linear.f32");
        let blocks = layout
            .ops
            .iter()
            .filter(|op| !op.fused)
            .map(|op| (op.name.clone(), vec![0.0; op.input * op.output]))
            .collect::<Vec<_>>();
        tensor_file(&file, &blocks);
        let mut model = Vla::open(&dir.0, Weights::HostFp32(&file)).unwrap();
        let noise = seeded_noise(1, 4 * CHUNK_ROWS);
        let obs = observation(Some(noise.clone()));
        let (chunk, profile) = model.infer_profiled(&obs, InferenceOptions { seed: 42, steps: Some(3) }).unwrap();
        let expected: Vec<_> = noise.as_chunks::<4>().0.iter().flat_map(|r| r[..2].iter().copied()).collect();
        assert_eq!(chunk.actions, expected);
        assert!(profile.to_string().ends_with("graph_rows,,,0,0,0\n"));
        assert_eq!(
            chunk.timings.iter().map(|t| t.stage).collect::<Vec<_>>(),
            [Stage::Vision, Stage::Prefix, Stage::Denoise(1), Stage::Denoise(2), Stage::Denoise(3), Stage::Total]
        );
        assert!(chunk.timings.iter().all(|t| t.time.device == 0.0));
        drop(model);
        tensor_file(&file, &[(blocks[0].0.clone(), vec![0.0])]);
        assert!(Vla::open(&dir.0, Weights::HostFp32(&file)).is_err());
    }
}

#[test]
fn bf16_token_embedding_matches_the_same_values_in_fp32() {
    let dir = TestDir::new();
    let config = Config::parse(TINY).unwrap();
    let layout = fixture(&dir.0, TINY);
    std::fs::write(dir.0.join("vla.txt"), TINY).unwrap();
    let file = dir.0.join("linear.f32");
    let blocks = (layout.ops.iter().filter(|op| !op.fused).enumerate())
        .map(|(i, op)| {
            let w = seeded_noise(100 + i as u64, op.input * op.output);
            (op.name.clone(), w.iter().map(|v| v * 0.25).collect::<Vec<_>>())
        })
        .collect::<Vec<_>>();
    tensor_file(&file, &blocks);
    let embed_bits = |seed| -> Vec<u16> {
        seeded_noise(seed, config.vocab * config.prefix.width).iter().map(|v| (v.to_bits() >> 16) as u16).collect()
    };
    let mut host = (layout.host.iter())
        .map(|(name, len)| {
            let value =
                if name.ends_with("_weight") || name == "state_divisor" || name == "action_scale" { 1.0 } else { 0.0 };
            (name.clone(), vec![value; *len])
        })
        .collect::<Vec<_>>();
    host[layout.token_embed].1 = embed_bits(7).into_iter().map(bf16).collect();
    tensor_file(&dir.0.join("host.f32"), &host);
    let obs = observation(Some(seeded_noise(1, 4 * CHUNK_ROWS)));
    let options = InferenceOptions { seed: 42, steps: Some(2) };
    let run =
        || Vla::open(&dir.0, Weights::HostFp32(&file)).and_then(|mut m| m.infer(&obs, options)).map(|c| c.actions);
    let fp32 = run().unwrap();

    host[layout.token_embed].1.clear();
    tensor_file(&dir.0.join("host.f32"), &host);
    let write_bf16 = |bits: &[u16]| {
        std::fs::write(dir.0.join("token_embed.bf16"), bits.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<_>>())
            .unwrap()
    };
    write_bf16(&embed_bits(7));
    assert_eq!(run().unwrap(), fp32);
    write_bf16(&embed_bits(8));
    assert_ne!(run().unwrap(), fp32);
    write_bf16(&embed_bits(7)[1..]);
    assert!(run().is_err());
}

#[test]
fn file_sums_verify_pack_files_missing_optionals_and_host_fp32() {
    let root = TestDir::new();
    let pack = root.0.join("pack");
    let external = TestDir::new();
    std::fs::create_dir(&pack).unwrap();
    let config = Config::parse(TINY).unwrap();
    let layout = Layout::new(&config);
    let mut host: Vec<_> = layout
        .host
        .iter()
        .map(|(name, len)| {
            let value =
                if name.ends_with("_weight") || name == "state_divisor" || name == "action_scale" { 1.0 } else { 0.0 };
            (name.clone(), vec![value; *len])
        })
        .collect();
    host[layout.token_embed].1.clear();
    tensor_file(&pack.join("host.f32"), &host);
    std::fs::write(pack.join("vla.txt"), TINY).unwrap();
    let embed: Vec<u16> =
        seeded_noise(7, config.vocab * config.prefix.width).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    std::fs::write(pack.join("token_embed.bf16"), bytemuck::cast_slice::<u16, u8>(&embed)).unwrap();
    let blocks: Vec<_> =
        layout.ops.iter().filter(|op| !op.fused).map(|op| (op.name.clone(), vec![0.0; op.input * op.output])).collect();
    let listed_fp32 = pack.join("linear.f32");
    let external_fp32 = external.0.join("outside.f32");
    tensor_file(&listed_fp32, &blocks);
    tensor_file(&external_fp32, &blocks);

    let sum_of = |p: &Path| sha256_hex(&std::fs::read(p).unwrap());
    let manifest = format!(
        "{}  pack/vla.txt\n{}  pack/host.f32\n{}  pack/token_embed.bf16\n{}  pack/linear.f32\n",
        sum_of(&pack.join("vla.txt")),
        sum_of(&pack.join("host.f32")),
        sum_of(&pack.join("token_embed.bf16")),
        sum_of(&listed_fp32),
    );
    std::fs::write(root.0.join(FILE_SUMS), &manifest).unwrap();

    // Valid parent manifest with normal path, trailing slash, and external unlisted host-fp32.
    let with_slash = PathBuf::from(format!("{}/", pack.display()));
    Vla::open(&pack, Weights::HostFp32(&listed_fp32)).unwrap();
    Vla::open(&with_slash, Weights::HostFp32(&listed_fp32)).unwrap();
    Vla::open(&pack, Weights::HostFp32(&external_fp32)).unwrap();

    // Flipping one bit in each pack file or in a listed host-fp32 file is refused.
    for path in [pack.join("vla.txt"), pack.join("host.f32"), pack.join("token_embed.bf16"), listed_fp32.clone()] {
        let orig = std::fs::read(&path).unwrap();
        let mut damaged = orig.clone();
        damaged[orig.len() - 1] ^= 1;
        std::fs::write(&path, &damaged).unwrap();
        let err = Vla::open(&pack, Weights::HostFp32(&listed_fp32)).unwrap_err().to_string();
        std::fs::write(&path, &orig).unwrap();
        assert!(err.contains("SHA-256 differs"), "{}: {err}", path.display());
    }

    // Removing a listed optional file (token_embed.bf16) is refused.
    let bf16_path = pack.join("token_embed.bf16");
    let bf16_bytes = std::fs::read(&bf16_path).unwrap();
    std::fs::remove_file(&bf16_path).unwrap();
    let err = Vla::open(&pack, Weights::HostFp32(&listed_fp32)).unwrap_err().to_string();
    assert!(err.contains("is listed in") && err.contains("missing"), "{err}");
    std::fs::write(&bf16_path, &bf16_bytes).unwrap();

    // Without any manifest, loading still succeeds.
    std::fs::remove_file(root.0.join(FILE_SUMS)).unwrap();
    Vla::open(&pack, Weights::HostFp32(&listed_fp32)).unwrap();
}

#[test]
fn observations_are_checked_without_weights_or_a_device() {
    let dir = TestDir::new();
    std::fs::write(dir.0.join("vla.txt"), TINY).unwrap(); // No weights and no graphs in this pack.
    let encode = |cameras: u32, tokens: &[u32], state: &[f32], noise: usize| {
        let mut bytes = b"DXVLAOB1".to_vec();
        for word in [cameras, tokens.len() as u32, state.len() as u32, noise as u32] {
            bytes.extend(word.to_le_bytes());
        }
        for _ in 0..cameras {
            bytes.extend([4u32, 4].iter().flat_map(|v| v.to_le_bytes()));
            bytes.extend([7; 48]);
        }
        bytes.extend(tokens.iter().flat_map(|v| v.to_le_bytes()));
        bytes.extend(state.iter().copied().chain(vec![0.5; noise]).flat_map(|v| v.to_le_bytes()));
        bytes
    };
    let good = dir.0.join("good.obs");
    std::fs::write(&good, encode(1, &[3, 4], &[0.25, -0.5], 4 * CHUNK_ROWS)).unwrap();
    let check = |files: &[PathBuf], steps| Vla::check_observations(&dir.0, files, steps);
    check(std::slice::from_ref(&good), None).unwrap();
    assert!(check(std::slice::from_ref(&good), Some(0)).is_err());
    assert!(check(std::slice::from_ref(&good), Some(MAX_STEPS + 1)).is_err());
    for (name, bytes) in [
        ("cameras", encode(3, &[3], &[0.25, -0.5], 0)),
        ("token", encode(1, &[9999], &[0.25, -0.5], 0)),
        ("joints", encode(1, &[3], &[0.25], 0)),
        ("nan", encode(1, &[3], &[f32::NAN, 0.0], 0)),
        ("noise", encode(1, &[3], &[0.25, -0.5], 7)),
        ("short", encode(1, &[3], &[0.25, -0.5], 0)[..60].to_vec()),
    ] {
        let bad = dir.0.join(name);
        std::fs::write(&bad, bytes).unwrap();
        // The bad file is the second one: a run must not start and stop halfway.
        let e = check(&[good.clone(), bad], None).unwrap_err().to_string();
        assert!(e.contains(name), "{e}");
    }
}

#[test]
fn score_checks_normalized_error_dimension_maxima_and_first_k() {
    let mut y = vec![1.0f32; 2 * CHUNK_ROWS];
    let reference = y.clone();
    y[0] += 0.125;
    y[3] -= 0.5;
    y[CHUNK_ROWS * 2 - 2] += 1.0;
    let m = compare_chunk(&reference, &y, 1, &[0.125, 0.5]).unwrap();
    assert_eq!(m.max_abs, [1.0, 0.5]);
    assert!((m.normalized_l2 - (1.0f64 + 0.25 + 0.015625).sqrt() / 10.0).abs() < 1e-14);
    assert!(m.success);
    assert!(!compare_chunk(&reference, &y, 2, &[0.125, 0.49]).unwrap().success);
    assert!(compare_chunk(&reference, &y, 51, &[0.125, 0.5]).is_err());
    assert!(compare_chunk(&reference, &y, 50, &[0.125]).is_err());
    let zero = vec![0.0; CHUNK_ROWS];
    assert_eq!(compare_chunk(&zero, &zero, 1, &[0.0]).unwrap().normalized_l2, 0.0);
}

#[test]
fn score_directory_gates_both_metrics_and_checks_input_identity() {
    let dir = TestDir::new();
    let outputs = dir.0.join("produced");
    let rtn = dir.0.join("rtn4");
    for path in [&outputs, &rtn] {
        std::fs::create_dir(path).unwrap();
    }
    std::fs::write(dir.0.join("score.json"), r#"{"cases":["sample"],"first_k":1,"tolerances":[0.25]}"#).unwrap();
    let write = |path: &Path, steps, last, first| {
        let mut actions = [1.0f32; CHUNK_ROWS];
        actions[0] = first;
        actions[CHUNK_ROWS - 1] = last;
        let bytes: Vec<_> = actions.iter().flat_map(|v| v.to_le_bytes()).collect();
        let run = RunIdentity { observation: 33, noise: 44, steps };
        std::fs::write(path.join("sample.run.txt"), run.sidecar(&bytes)).unwrap();
        std::fs::write(path.join("sample.actions.f32"), bytes).unwrap();
    };
    write(&dir.0, 10, 1.0, 1.0);
    write(&rtn, 10, 2.0, 1.0);
    write(&outputs, 10, 1.5, 1.0);
    assert!(score_directory(&dir.0, &outputs).unwrap().passes());
    write(&outputs, 10, 3.0, 1.0);
    assert!(!score_directory(&dir.0, &outputs).unwrap().passes());
    write(&outputs, 10, 1.0, 1.5);
    assert!(!score_directory(&dir.0, &outputs).unwrap().passes());
    write(&outputs, 9, 1.0, 1.0);
    assert!(score_directory(&dir.0, &outputs).is_err());
}
