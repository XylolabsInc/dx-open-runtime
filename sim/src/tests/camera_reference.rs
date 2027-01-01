// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
use super::register;
use dx_llm::vla::{Observation, Vla, Weights};
use dxcc_sim::Graph;
use std::{fs, path::PathBuf};

fn relative(got: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let mut d = 0.;
    let mut n = 0.;
    for (&x, &y) in got.iter().zip(expected) {
        assert!(x.is_finite() && y.is_finite());
        d += f64::from(x - y).powi(2);
        n += f64::from(y).powi(2);
    }
    (d / n.max(1e-20)).sqrt()
}

#[test]
#[ignore = "requires the SmolVLA Step A pack and held-out RGB observations"]
fn smolvla_camera_reference() {
    register();
    let root = PathBuf::from(std::env::var_os("SMOLVLA_SOURCE").unwrap());
    let dir = PathBuf::from(std::env::var_os("SMOLVLA_CAMERA").unwrap());
    let graphs = root.join("export/graphs");
    let policy = Vla::open(&root.join("export/pack"), Weights::GraphsStepA(&graphs)).unwrap();
    let prep = Graph::read(dir.join("prep.dxnn")).unwrap();
    let patch = Graph::read(graphs.join("vision_patch.dxnn")).unwrap();
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let mut inputs = vec![];
    let mut oracle = vec![];
    for episode in ["00", "02", "04", "06"] {
        let (obs, _) = Observation::open(&root.join(format!("reference/episode{episode}_frame000.obs"))).unwrap();
        assert_eq!(obs.cameras.len(), 2);
        for (index, image) in obs.cameras.iter().enumerate() {
            assert_eq!((image.width, image.height), (640, 480));
            let (reference, position) = policy.camera_reference(image).unwrap();
            assert_eq!((reference.len(), position.len()), (1024 * 768, 1024 * 768));
            if inputs.is_empty() {
                fs::write(dir.join("position.bin"), bytes(position)).unwrap();
            }
            inputs.extend_from_slice(&image.pixels);
            let raw = prep.run_bytes(&image.pixels, 1).unwrap();
            let rows: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
            let error = relative(&rows, &reference);
            let max = rows.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!("RGB episode={episode} camera={index} patches relative_l2={error} max={max}");
            assert!(rows[..256 * 768].iter().all(|&x| x == 0.));
            assert!(error < 0.0001 && max < 0.05);
            let mut expected = vec![];
            let mut output = vec![];
            for ((x, r), pos) in
                rows.chunks_exact(98304).zip(reference.chunks_exact(98304)).zip(position.chunks_exact(98304))
            {
                let y = patch.run(&[x, pos].concat()).unwrap();
                if x == r {
                    expected.extend_from_slice(&y);
                } else {
                    expected.extend(patch.run(&[r, pos].concat()).unwrap());
                }
                output.extend(y);
            }
            let error = relative(&output, &expected);
            println!("RGB episode={episode} camera={index} embeddings relative_l2={error}");
            assert!(error < 0.002);
            oracle.extend(bytes(&output));
        }
    }
    fs::write(dir.join("rgb.bin"), inputs).unwrap();
    fs::write(dir.join("reference.bin"), oracle).unwrap();
}
