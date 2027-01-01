// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
use super::register;
use dx_llm::vla::{Observation, Vla, Weights};
use std::{fs, path::PathBuf};

#[test]
#[ignore = "requires calibrated SmolVLA pack and held-out episode 00"]
fn smolvla_capture_attention() {
    register();
    let root = PathBuf::from(std::env::var_os("SMOLVLA_SOURCE").unwrap());
    let dir = PathBuf::from(std::env::var_os("SMOLVLA_ATTN").unwrap());
    let graphs = root.join("export/graphs");
    let mut model = Vla::open(&root.join("export/pack"), Weights::GraphsStepA(&graphs)).unwrap();
    let (obs, _) = Observation::open(&root.join("reference/episode00_frame000.obs")).unwrap();
    let (_, trace) = model.trace_flow(&obs, Default::default()).unwrap();
    let mut data = vec![];
    for (name, n) in [
        ("vision_00_qkv", 1024 * 2304),
        ("prefix_00_qkv", 141 * 1600),
        ("expert_00_qkv", 50 * 1600),
        ("expert_01_q", 50 * 960),
        ("expert_01_k", 141 * 320),
        ("expert_01_v", 141 * 320),
    ] {
        let rows = &trace.attention[name];
        println!("captured {name} words={}", rows.len());
        assert_eq!(rows.len(), n);
        data.extend_from_slice(rows);
    }
    let (reference, table) = trace.attention_reference();
    let mut masks = vec![1.; 1024];
    for count in 140..=191 {
        masks.extend((0..192).map(|i| if i < count { 1. } else { 0. }));
    }
    for (name, v) in [("input", data), ("rope", table), ("mask", masks), ("host", reference)] {
        fs::write(dir.join(format!("{name}.bin")), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    }
}
