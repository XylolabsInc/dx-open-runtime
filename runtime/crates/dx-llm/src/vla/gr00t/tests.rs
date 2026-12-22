// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::super::tests::{TestDir, tensor_file};
use super::pack::{Config, Layout};
use super::{Gr00t, Gr00tObservation};
use crate::vla::{InferenceOptions, Stage, Weights, seeded_noise};
use std::path::Path;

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
