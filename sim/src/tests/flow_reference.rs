// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use dxcc_sim::Graph;
use std::{fs, path::PathBuf};

fn relative(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut err = 0.;
    let mut norm = 0.;
    for (&x, &y) in a.iter().zip(b) {
        err += (f64::from(x) - f64::from(y)).powi(2);
        norm += f64::from(y).powi(2);
    }
    (err / norm.max(1e-12)).sqrt()
}

#[test]
#[ignore = "requires four SmolVLA simulator traces and flow graphs"]
fn smolvla_flow_reference() {
    let root = PathBuf::from(std::env::var_os("SMOLVLA_FLOW").unwrap());
    let read = |name: &str| -> Vec<f32> {
        let raw = fs::read(root.join(format!("{name}.bin"))).unwrap();
        assert!(raw.len().is_multiple_of(4));
        raw.as_chunks::<4>().0.iter().map(|&w| f32::from_le_bytes(w)).collect()
    };
    let join = Graph::read(root.join("join.dxnn")).unwrap();
    let update = Graph::read(root.join("update.dxnn")).unwrap();
    let actions = Graph::read(root.join("actions.dxnn")).unwrap();
    let times = read("00-times");
    let affine = read("00-affine");
    let mut rows = Vec::new();
    let mut reference = Vec::new();
    for t in times.chunks_exact(720) {
        rows.extend_from_slice(t);
        rows.extend_from_slice(&[0.; 48]);
    }
    let mut total = 0.;
    for episode in ["00", "02", "04", "06"] {
        let load = |s: &str| read(&format!("{episode}-{s}"));
        assert_eq!(times, load("times"));
        assert_eq!(affine, load("affine"));
        let trace = load("data");
        let (x, rest) = trace.split_at(1600);
        let (velocity, projected) = rest.split_at(16000);
        rows.extend_from_slice(x);
        rows.extend_from_slice(velocity);
        let mut fp = x.to_vec();
        let mut state = fp.clone();
        let mut peak: f64 = 0.;
        for step in 0..10 {
            let p = &projected[step * 36000..][..36000];
            let mut input = p.to_vec();
            input.resize(36096, 0.);
            rows.extend_from_slice(&input);
            let t = &times[step * 720..][..720];
            input.extend_from_slice(t);
            input.resize(36864, 0.);
            let joined = join.run(&input).unwrap();
            assert_eq!(joined.len(), 72000);
            for (pair, row) in joined.chunks_exact(1440).zip(p.chunks_exact(720)) {
                assert_eq!(pair[..720], *row);
                assert_eq!(pair[720..], *t);
            }
            reference.extend_from_slice(&joined);
            let v = &velocity[step * 1600..][..1600];
            state.extend_from_slice(v);
            state = update.run(&state).unwrap();
            assert_eq!(state.len(), 1600);
            reference.extend_from_slice(&state);
            for (x, d) in fp.iter_mut().zip(v) {
                *x -= 0.1 * d;
            }
            let err = relative(&state, &fp);
            assert!(err < 0.001, "{episode} update {step} relative L2 {err}");
            peak = peak.max(err);
        }
        let y = actions.run(&state).unwrap();
        assert_eq!(y.len(), 320);
        assert_eq!(y[300..], [0.; 20]);
        let err = relative(&y[..300], &load("actions"));
        let held = relative(&y[..300], &load("held"));
        println!("episode={episode} worst_update={peak:.8} actions={err:.8} held_out={held:.8}");
        assert!(err < 0.001 && held < 0.02);
        total += held;
        reference.extend_from_slice(&y);
    }
    println!("mean held-out relative L2 with frozen velocities = {:.8}", total / 4.);
    for (file, data) in [("rows.bin", rows), ("reference.bin", reference)] {
        let bytes: Vec<_> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(root.join(file), bytes).unwrap();
    }
}
