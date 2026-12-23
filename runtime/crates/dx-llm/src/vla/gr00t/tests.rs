// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::super::tests::{TestDir, tensor_file};
use super::pack::{Config, Layout};
use super::{Gr00t, Gr00tObservation};
use crate::vla::pack::{Op, OpId};
use crate::vla::projection::{Matrices, Projections};
use crate::vla::{InferenceOptions, Stage, Weights, seeded_noise};
use crate::{Result, Timing};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const TINY: &str = "\
vla 1
model gr00t-n1.7
image 16 4 2 2
vision 8 2 2 16 3 1e-6
deepstack 0
text 16 2 24 64 1e-6
text_heads 2 1 8 5000000
mrope 2 1 1
tokens 63 32
vl 16 1 2 8 32 1e-5
dit 8 2 2 4 16 6 1e-5
flow 4 1000 8 2
action 3 5 4 6
embodiments 2 7
";

fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    seeded_noise(seed, n).into_iter().map(|v| v * scale).collect()
}

/// Write vla.txt, host.f32 and linear.f32: zeros, or seeded values with unit norm weights.
fn pack(dir: &Path, random: bool, bias: Option<(&str, Vec<f32>)>) -> Layout {
    std::fs::write(dir.join("vla.txt"), TINY).unwrap();
    let layout = Layout::new(&Config::parse(TINY).unwrap());
    let host: Vec<_> = layout
        .host
        .iter()
        .enumerate()
        .map(|(i, (name, n))| {
            let data = match &bias {
                Some((b, v)) if name == b => v.clone(),
                _ if !random => vec![0.0; *n],
                _ if name.ends_with(".weight") || name.ends_with("_norm") || name == "l.norm" => vec![1.0; *n],
                _ => values(100 + i as u64, *n, 0.1),
            };
            (name.clone(), data)
        })
        .collect();
    tensor_file(&dir.join("host.f32"), &host);
    let linear: Vec<_> = layout
        .ops
        .iter()
        .enumerate()
        .map(|(i, op)| {
            let n = op.input * op.output;
            let data = if random { values(1000 + i as u64, n, 1.0 / (op.input as f32).sqrt()) } else { vec![0.0; n] };
            (op.name.clone(), data)
        })
        .collect();
    tensor_file(&dir.join("linear.f32"), &linear);
    layout
}

fn observation(embodiment: u32, noise: Option<Vec<f32>>) -> Gr00tObservation {
    Gr00tObservation {
        patches: values(7, 16 * 96, 0.5),
        grids: vec![[4, 4]],
        tokens: vec![1, 2, 63, 63, 63, 63, 3, 9],
        state: values(8, 4, 0.5),
        embodiment,
        noise,
    }
}

#[test]
fn config_matches_the_projection_groups_of_the_graph_builder() {
    let c = Config::parse(TINY).unwrap();
    let layout = Layout::new(&c);
    let names: Vec<_> = layout.ops.iter().map(|op| op.name.as_str()).collect();
    assert_eq!(&names[..6], ["v.patch", "v00.qkv", "v00.proj", "v00.fc1", "v00.fc2", "v01.qkv"]);
    for name in ["vm0.fc1", "vm1.fc2", "l01.gu", "s0.ff2", "t.ada", "d.kv", "d00.q", "d01.qkv", "d.po2", "e07.ad2"] {
        assert!(names.contains(&name), "{name}");
    }
    assert!(layout.ops.iter().all(|op| op.rows == 128), "every GR00T graph has 128 rows");
    let op = |name: &str| layout.ops.iter().find(|op| op.name == name).unwrap();
    assert_eq!((op("t.ada").input, op("t.ada").output), (8, 2 * 8 * 3));
    assert_eq!((op("d.kv").input, op("d.kv").output), (16, 2 * 8));
    assert_eq!((op("l00.qkv").output, op("l00.gu").output, op("e02.ae2").input), (32, 48, 16));
    assert!(op("l00.qkv").bias.is_none() && op("e02.ad2").bias.is_some());
    for (bad, good) in
        [("mrope 2 1 1", "mrope 2 1 2"), ("embodiments 2 7", "embodiments 2 2"), ("deepstack 0", "deepstack 2")]
    {
        assert!(Config::parse(&TINY.replace(bad, good)).is_err(), "{good}");
    }
    assert_eq!(c.bucket(3, 4), 750.0);
}

#[test]
fn host_fp32_zero_weights_return_the_noise_and_every_stage() {
    let dir = TestDir::new();
    pack(&dir.0, false, None);
    let mut model = Gr00t::open(&dir.0, Weights::HostFp32(&dir.0.join("linear.f32"))).unwrap();
    let noise = seeded_noise(3, 3 * 5);
    let chunk =
        model.infer(&observation(7, Some(noise.clone())), InferenceOptions { steps: Some(3), seed: 1 }).unwrap();
    assert_eq!(chunk.actions, noise);
    // Nothing to record without graphs; the model stays usable.
    let calls = dir.0.join("calls");
    let err = model.infer_recorded(&observation(7, None), InferenceOptions::default(), &calls).unwrap_err();
    assert!(err.to_string().contains("run as graphs") && !calls.exists(), "{err}");
    assert_eq!(
        chunk.timings.iter().map(|t| t.stage).collect::<Vec<_>>(),
        [Stage::Vision, Stage::Prefix, Stage::Denoise(1), Stage::Denoise(2), Stage::Denoise(3), Stage::Total]
    );
    assert!(model.infer(&observation(5, None), InferenceOptions::default()).is_err());
    let mut wrong = observation(2, None);
    wrong.tokens.retain(|&t| t != 63);
    assert!(model.infer(&wrong, InferenceOptions::default()).is_err());
    let err = Gr00t::open(&dir.0, Weights::Graphs(&dir.0)).unwrap_err().to_string();
    assert!(err.contains("prefill.txt"), "{err}");
}

#[test]
fn euler_steps_add_the_decoded_velocity_of_the_action_rows() {
    let dir = TestDir::new();
    let velocity = vec![1.0, -2.0, 0.5, 4.0, -0.25];
    pack(&dir.0, false, Some(("e02.ad2.bias", velocity.clone())));
    let mut model = Gr00t::open(&dir.0, Weights::HostFp32(&dir.0.join("linear.f32"))).unwrap();
    let noise = seeded_noise(4, 3 * 5);
    let chunk = model.infer(&observation(2, Some(noise.clone())), InferenceOptions::default()).unwrap();
    let expected: Vec<f32> =
        noise.iter().zip(velocity.iter().cycle()).map(|(&x, &v)| (0..4).fold(x, |x, _| x + 0.25 * v)).collect();
    assert_eq!(chunk.actions, expected);
    assert_eq!(chunk.steps, 4);
}

#[test]
fn seeded_weights_give_finite_repeatable_chunks_per_embodiment() {
    let dir = TestDir::new();
    pack(&dir.0, true, None);
    let mut model = Gr00t::open(&dir.0, Weights::HostFp32(&dir.0.join("linear.f32"))).unwrap();
    let run =
        |model: &mut Gr00t, e| model.infer(&observation(e, None), InferenceOptions { steps: None, seed: 9 }).unwrap();
    let (a, b, c) = (run(&mut model, 2), run(&mut model, 2), run(&mut model, 7));
    assert!(a.actions.iter().all(|v| v.is_finite()));
    assert_eq!(a.actions, b.actions);
    assert_eq!(a.noise_fingerprint, c.noise_fingerprint);
    assert_ne!(a.actions, c.actions);
    let noise = seeded_noise(9, 15);
    assert!(a.actions.iter().zip(&noise).any(|(x, n)| (x - n).abs() > 1e-3));
}

#[test]
fn several_wide_images_are_seen_one_by_one() {
    let dir = TestDir::new();
    pack(&dir.0, true, None);
    let mut model = Gr00t::open(&dir.0, Weights::HostFp32(&dir.0.join("linear.f32"))).unwrap();
    // a 2x4 and a 4x4 patch image: 2 and 4 merged patches
    let mut obs = observation(2, None);
    obs.patches = values(7, 24 * 96, 0.5);
    obs.grids = vec![[2, 4], [4, 4]];
    obs.tokens = vec![1, 63, 63, 2, 63, 63, 63, 63, 3];
    let run = |model: &mut Gr00t, o: &Gr00tObservation| model.infer(o, InferenceOptions { steps: None, seed: 9 });
    let a = run(&mut model, &obs).unwrap().actions;
    assert!(a.iter().all(|v| v.is_finite()));
    let mut other = obs.clone();
    other.patches[20 * 96] += 1.0;
    assert_ne!(run(&mut model, &other).unwrap().actions, a, "the second image must count");
    for wrong in [
        Gr00tObservation { grids: vec![[4, 4], [2, 4]], ..obs.clone() },
        Gr00tObservation { grids: vec![[2, 4]], ..obs.clone() },
        Gr00tObservation { grids: vec![[3, 4], [4, 4]], ..obs.clone() },
        Gr00tObservation { grids: vec![[2, usize::MAX - 1], [4, 4]], ..obs.clone() },
        Gr00tObservation { patches: vec![0.0; 23 * 96], ..obs.clone() },
    ] {
        assert!(run(&mut model, &wrong).is_err(), "{:?}", wrong.grids);
    }
    let pixels = values(3, 3 * 8 * 16, 1.0);
    let (patches, grid) = model.patches(&pixels, [8, 16]).unwrap();
    assert_eq!((patches.len(), grid), (8 * 96, [2, 4]));
    assert!(model.patches(&pixels, [16, 9]).is_err());
}

/// Puts one bad value into the output of one projection.
#[derive(Debug)]
struct Fault {
    inner: Box<dyn Projections>,
    at: OpId,
    value: f32,
    hits: Arc<AtomicUsize>,
}

impl Projections for Fault {
    fn fused(&self, id: OpId) -> bool {
        self.inner.fused(id)
    }

    fn run(&mut self, id: OpId, op: &Op, x: &[f32], timing: &mut Timing) -> Result<Vec<f32>> {
        let mut y = self.inner.run(id, op, x, timing)?;
        if id == self.at {
            *y.last_mut().unwrap() = self.value;
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        Ok(y)
    }
}

#[test]
fn a_bad_layer_output_always_stops_the_policy() {
    let dir = TestDir::new();
    let layout = pack(&dir.0, true, None);
    let run = |at: OpId, value: f32| {
        let mut model = Gr00t::open(&dir.0, Weights::HostFp32(&dir.0.join("linear.f32"))).unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let none = Box::new(Matrices::open(Path::new(""), &[], |_, _| false).unwrap());
        let inner = std::mem::replace(&mut model.projections, none);
        model.projections = Box::new(Fault { inner, at, value, hits: hits.clone() });
        let result = model.infer(&observation(2, None), InferenceOptions::default());
        (hits.load(Ordering::Relaxed), result.map(|chunk| chunk.actions))
    };
    let mut layers = 0;
    for (id, op) in layout.ops.iter().enumerate().filter(|(_, op)| !op.name.starts_with("e07")) {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30, -1e30] {
            let (hits, result) = run(id, value);
            assert_eq!(hits, 1, "{} must run once and stop the policy", op.name);
            let err = result.unwrap_err().to_string();
            assert!(err.contains(&format!("output of {} ", op.name)), "{value} in {}: {err}", op.name);
        }
        layers += 1;
    }
    assert!(layers >= 38, "{layers}");
    let (hits, clean) = run(layout.ops.len(), 0.0);
    assert!(hits == 0 && clean.is_ok());
}

#[test]
fn a_nan_never_becomes_finite_actions() {
    let dir = TestDir::new();
    let layout = pack(&dir.0, true, None);
    let host = std::fs::read(dir.0.join("host.f32")).unwrap();
    let linear = std::fs::read(dir.0.join("linear.f32")).unwrap();
    // Both files hold their values, in layout order, after the header.
    let with_nan = |file: &str, bytes: &[u8], sizes: &[usize], index: usize| {
        let values: usize = sizes.iter().sum();
        let at = bytes.len() - 4 * values + 4 * sizes[..index].iter().sum::<usize>();
        let mut bad = bytes.to_vec();
        bad[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(dir.0.join(file), bad).unwrap();
        let linear = dir.0.join("linear.f32");
        let run = Gr00t::open(&dir.0, Weights::HostFp32(&linear))
            .and_then(|mut m| m.infer(&observation(2, None), InferenceOptions::default()));
        std::fs::write(dir.0.join(file), bytes).unwrap();
        run.map(|chunk| chunk.actions)
    };
    // Tensors of the other embodiment and unused token rows do not take part.
    let used = |name: &str| !name.starts_with("e07") && name != "l.embed_tokens";
    let sizes: Vec<_> = layout.ops.iter().map(|op| op.input * op.output).collect();
    for (i, op) in layout.ops.iter().enumerate().filter(|(_, op)| used(&op.name)) {
        assert!(with_nan("linear.f32", &linear, &sizes, i).is_err(), "{}", op.name);
    }
    let sizes: Vec<_> = layout.host.iter().map(|(_, n)| *n).collect();
    for (i, (name, _)) in layout.host.iter().enumerate().filter(|(_, (name, _))| used(name)) {
        assert!(with_nan("host.f32", &host, &sizes, i).is_err(), "{name}");
    }
    let table = vec![0x3f80u16; 64 * 16];
    let write = |t: &[u16]| {
        std::fs::write(dir.0.join("token_embed.bf16"), t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
    };
    for bad in [0x7fc0, 0xff80] {
        let mut t = table.clone();
        t[700] = bad;
        write(&t).unwrap();
        let err = Gr00t::open(&dir.0, Weights::HostFp32(&dir.0.join("linear.f32"))).unwrap_err().to_string();
        assert!(err.contains("not finite"), "{err}");
    }
}

fn case_file(obs: &Gr00tObservation) -> Vec<u8> {
    let mut b = b"DXG17OB2".to_vec();
    let ints = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    b.extend(ints(&[obs.grids.len() as u32]));
    b.extend(ints(&obs.grids.iter().flatten().map(|&s| s as u32).collect::<Vec<_>>()));
    b.extend(obs.patches.iter().flat_map(|x| x.to_le_bytes()));
    b.extend(ints(&[obs.tokens.len() as u32]));
    b.extend(ints(&obs.tokens));
    b.extend(ints(&[obs.state.len() as u32]));
    b.extend(obs.state.iter().flat_map(|x| x.to_le_bytes()));
    let noise = obs.noise.as_deref().unwrap_or_default();
    b.extend(ints(&[obs.embodiment, noise.len() as u32]));
    b.extend(noise.iter().flat_map(|x| x.to_le_bytes()));
    b
}

#[test]
fn observation_files_are_read_exactly_and_refused_when_damaged() {
    let dir = TestDir::new();
    pack(&dir.0, false, None);
    assert!(Gr00t::is_pack(&dir.0).unwrap());
    let mut model = Gr00t::open(&dir.0, Weights::HostFp32(&dir.0.join("linear.f32"))).unwrap();
    for noise in [None, Some(seeded_noise(3, 3 * 5))] {
        let want = observation(7, noise);
        let bytes = case_file(&want);
        let path = dir.0.join("a.g17obs");
        std::fs::write(&path, &bytes).unwrap();
        let (got, id) = model.observation(&path).unwrap();
        assert_eq!((&got.patches, &got.grids, &got.tokens), (&want.patches, &want.grids, &want.tokens));
        assert_eq!((&got.state, got.embodiment, &got.noise), (&want.state, want.embodiment, &want.noise));
        let options = InferenceOptions { steps: Some(2), seed: 5 };
        assert_eq!(model.infer(&got, options).unwrap().actions, model.infer(&want, options).unwrap().actions);
        for cut in 0..bytes.len() {
            assert!(model.decode(&bytes[..cut]).is_none(), "{cut}");
        }
        assert!(model.decode(&[&bytes[..], &[0]].concat()).is_none());
        let mut bad = bytes.clone();
        bad[8 + 4 + 8 * want.grids.len()..][..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(model.decode(&bad).is_none());
        bad = bytes.clone();
        bad[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(model.decode(&bad).is_none());
        bad = bytes;
        bad[7] = b'3';
        std::fs::write(&path, &bad).unwrap();
        assert!(model.observation(&path).unwrap_err().to_string().contains("a.g17obs"));
        assert_ne!(id, 0);
    }
    std::fs::write(dir.0.join("vla.txt"), "vla 1\nmodel gr00t-n1.7 # geometry below\n").unwrap();
    assert!(Gr00t::is_pack(&dir.0).unwrap());
    std::fs::write(dir.0.join("vla.txt"), "vla 1\n# model gr00t-n1.7\nmodel smolvla\n").unwrap();
    assert!(!Gr00t::is_pack(&dir.0).unwrap());
    std::fs::remove_file(dir.0.join("vla.txt")).unwrap();
    assert!(Gr00t::is_pack(&dir.0).is_err());
}
