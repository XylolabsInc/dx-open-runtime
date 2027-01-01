// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use super::register;
use dx_llm::vla::{Observation, Vla, Weights};
use std::{fs, path::PathBuf};

#[test]
#[ignore = "requires the calibrated SmolVLA pack and held-out observations"]
fn smolvla_trace_flow() {
    register();
    let root = PathBuf::from(std::env::var_os("SMOLVLA_SOURCE").unwrap());
    let out = PathBuf::from(std::env::var_os("SMOLVLA_FLOW").unwrap());
    let episode = std::env::var("SMOLVLA_EPISODE").unwrap();
    assert!(matches!(episode.as_str(), "00" | "02" | "04" | "06"));
    let prefix = format!("reference/episode{episode}_frame000");
    let mut policy = Vla::open(&root.join("export/pack"), Weights::GraphsStepA(&root.join("export/graphs"))).unwrap();
    let (obs, _) = Observation::open(&root.join(format!("{prefix}.obs"))).unwrap();
    let (chunk, trace) = policy.trace_flow(&obs, Default::default()).unwrap();
    assert_eq!(chunk.steps, 10);
    assert_eq!(trace.projected.len(), 10 * 50 * 720);
    assert_eq!(trace.time_rows.len(), 10 * 720);
    assert_eq!(trace.velocity.len(), 10 * 50 * 32);
    assert_eq!(trace.noise.len(), 50 * 32);
    let write = |name: &str, data: &[f32]| {
        let bytes: Vec<_> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(out.join(format!("{episode}-{name}.bin")), bytes).unwrap();
    };
    write("actions", &chunk.actions);
    write("affine", &[trace.scale, trace.offset].concat());
    write("times", &trace.time_rows);
    write("data", &[trace.noise, trace.velocity, trace.projected].concat());
    let target = fs::read(root.join(format!("{prefix}.actions.f32"))).unwrap();
    fs::write(out.join(format!("{episode}-held.bin")), target).unwrap();
}
