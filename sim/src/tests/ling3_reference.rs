// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

//! Independent oracle using the original dense routers and combine. This
//! diagnostic path deliberately materializes intermediate tensors on the host.
use dx_llm::ling3::device::expert_offsets;
use dxcc_sim::Graph;
use std::{fs, path::PathBuf};

fn floats(path: PathBuf) -> Vec<f32> {
    fs::read(path).unwrap().as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

#[test]
#[ignore = "requires the calibrated Ling kit, W4 banks and dispatch overlay"]
fn ling3_dense_reference() {
    let path = |var| PathBuf::from(std::env::var_os(var).unwrap());
    let base = path("LING3_KIT");
    let kit = path("LING3_DISPATCH");
    let tables = path("LING3_TABLES");
    let encode = Graph::read(base.join("export/graphs/ling3_two_plane.dxnn")).unwrap();
    let g = base.join("base/graphs");
    let combine = Graph::read(g.join("moe_combine.dxnn")).unwrap();
    let mut packet = Vec::new();
    let mut active = 0;
    for i in 1..=23 {
        let name = format!("l{i:02}");
        let router = Graph::read(g.join(format!("{name}_router.dxnn"))).unwrap();
        let dir = g.join(format!("{name}_experts"));
        let mut expert = Graph::read(dir.join("experts.dxnn")).unwrap();
        let table = fs::read(tables.join(format!("{i:02}.bin"))).unwrap();
        let (offsets, shared) = expert_offsets(&fs::read_to_string(dir.join("index.json")).unwrap(), 128).unwrap();
        let params = floats(kit.join(format!("{name}.params")));
        let rows = floats(kit.join(format!("{name}.rows")));
        assert_eq!(rows.len(), 8 * 1536);
        for x in rows.chunks_exact(1536) {
            let planes = encode.run(&[x, params.as_slice()].concat()).unwrap();
            let weights = router.run(x).unwrap();
            assert_eq!(weights.len(), 128);
            let mut ids = [0f32; 16];
            let mut data = vec![0.; 64];
            let mut bank = [0; 9];
            for (j, (id, &w)) in weights.iter().enumerate().filter(|&(_, w)| *w != 0.).enumerate() {
                assert!(j < 8 && w.is_finite() && w > 0.);
                ids[j] = id as f32;
                data[j] = w;
                bank[j] = offsets[id];
                active += 1;
            }
            assert!((data.iter().sum::<f32>() - 2.5).abs() < 0.01);
            bank[8] = shared;
            for offset in bank {
                let start = offset as usize;
                expert.bind_weights(&table[start..start + expert.weight_bytes()]).unwrap();
                data.extend(expert.run(&planes).unwrap());
            }
            let result = combine.run(&data).unwrap();
            assert!(result.iter().all(|v| v.is_finite()) && result.iter().any(|v| *v != 0.));
            packet.extend(ids.into_iter().chain(result).flat_map(f32::to_le_bytes));
        }
        println!("dense reference layer={i} cumulative_active={active}");
    }
    assert_eq!(packet.len(), 23 * 8 * (64 + 6144));
    fs::write(kit.join("dense.bin"), packet).unwrap();
}
