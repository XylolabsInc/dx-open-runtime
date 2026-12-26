// SPDX-License-Identifier: Apache-2.0
//! dynamic plan-slot allocation in `Session` must anchor at
//! `self.fast_count`, not `self.graphs.len()`, when `Session::with_fast_graphs` is used with
//! more total graphs than `FAST_MAX_PLANS`.

use dx_rt_test::{COMMAND_BYTES, MockCard, Session, Submission};
use dx_uapi::FAST_MAX_PLANS;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Fixture(PathBuf);

impl Fixture {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "dx-rt-fault08-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_graph(path: &Path, channels: [u32; 2]) {
    let weights = vec![1u8; 64];
    let commands = vec![0u8; COMMAND_BYTES as usize];
    let memory = |name: &str, bytes| format!(r#"{{"name":"{name}","type":"DRAM","offset":0,"size":{bytes}}}"#);
    let tensor = |name: &str, ch, region: &str| {
        format!(
            r#"{{"name":"{name}","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":16,"scale":null,"bias":null,"transpose":"CHANNEL_FIRST_TO_LAST","memory":{region},"shape":[1,{ch},1,1],"shape_encoded":[1,1,1,{ch}]}}"#
        )
    };
    let in_bytes = channels[0] as usize * 4;
    let out_bytes = channels[1] as usize * 4;
    let input = memory("INPUT", in_bytes);
    let output = memory("OUTPUT", out_bytes);
    let weight = memory("WEIGHT", weights.len());
    let rmap = memory("RMAP", commands.len());
    let temp = memory("TEMP", 0);
    let graph =
        r#"{"graphs":[{"name":"linear","device":"NPU"}],"toposort_order":["linear"],"inputs":["x"],"outputs":["y"]}"#;
    let info = format!(
        r#"{{"name":"linear","version":{{"npu":"M1A_4K"}},"counts":{{"cmd":1}},"memory":[{rmap},{weight},{input},{output},{temp}],"inputs":[{}],"outputs":[{}]}}"#,
        tensor("x", channels[0], &input),
        tensor("y", channels[1], &output),
    );
    let mut size = 0;
    let mut section = |kind: &str, len| {
        let offset = size;
        size += len;
        format!(r#"{{"type":"{kind}","offset":{offset},"size":{len}}}"#)
    };
    let graph_meta = section("str", graph.len());
    let info_meta = section("str", info.len());
    let weight_blob = section("bytes", weights.len());
    let rmap_blob = section("bytes", commands.len());
    let mut offset = 32;
    let header = loop {
        let text = format!(
            r#"{{"version":9,"schema_version":1,"payload_offset":{offset},"payload_size":{size},"hw_config":{{"chip_version":"M1A","mac":4}},"data":{{"graph_info":{graph_meta},"compiled_data":{{"M1A_4K":{{"linear":{{"rmap_info":{info_meta},"rmap":{rmap_blob},"weight":{weight_blob}}}}}}}}}}}"#
        );
        if offset == 32 + text.len() {
            break text;
        }
        offset = 32 + text.len();
    };
    let mut file = fs::File::create(path).unwrap();
    for word in [u32::from_le_bytes(*b"DXNN"), 9, header.len() as u32, 0, dxnn::crc32(header.as_bytes()), 0, 0, 0] {
        file.write_all(&word.to_le_bytes()).unwrap();
    }
    for bytes in [header.as_bytes(), graph.as_bytes(), info.as_bytes(), &weights, &commands] {
        file.write_all(bytes).unwrap();
    }
}

#[test]
fn with_fast_graphs_uses_fast_count_for_dynamic_plan_slots() {
    let dir = Fixture::new("slots");
    let g = dir.0.join("g.dxnn");
    write_graph(&g, [16, 16]);

    // 1025 total graphs (> FAST_MAX_PLANS = 1024), only 4 installed on the fast path.
    let total_graphs = FAST_MAX_PLANS as usize + 1;
    let paths = vec![g; total_graphs];

    let (card, _guard) = MockCard::install(16 << 20, 0);
    card.lock().unwrap().exec_inf_us = Some(10);

    let mut session = Session::with_fast_graphs(&paths, Submission::Automatic, 0, 4).unwrap();
    assert_eq!(session.len(), total_graphs);
    assert_eq!(session.fast_count(), 4);

    let input = vec![1.0f32; 16];
    let mut shared_out = vec![0.0f32; 32];

    // 1. Shared-input batch paths must use slot `fast_count` (4), never `graphs.len()` (1025 >= FAST_MAX_PLANS).
    session.run_shared_f32(0, 2, &input, &mut shared_out).unwrap();
    let shared_slot = *card.lock().unwrap().executed_slots.last().unwrap();
    assert!(
        shared_slot < FAST_MAX_PLANS && shared_slot == 4,
        "run_shared_f32 used invalid slot {shared_slot} (FAST_MAX_PLANS={FAST_MAX_PLANS})",
    );

    session.run_shared_f32_with(0, 2, |dst| dst.copy_from_slice(&input), |_, _| {}).unwrap();
    let shared_with_slot = *card.lock().unwrap().executed_slots.last().unwrap();
    assert_eq!(shared_with_slot, 4);

    session.run_shared_f32_argmax(0, 2, &input, 16).unwrap();
    let argmax_slot = *card.lock().unwrap().executed_slots.last().unwrap();
    assert_eq!(argmax_slot, 4);

    // 2. Chained pair, raw batch, device-resident chain, and output check all have ~1020 free slots.
    session
        .run_f32_pair_chained(0, 1, |dst| dst.copy_from_slice(&input), |y| y.len())
        .expect("run_f32_pair_chained must allocate from free slots above fast_count");

    session
        .run_batch_raw_with(0, 2, |dst| dst.fill(0), |out| out.len())
        .expect("run_batch_raw_with must allocate from free slots above fast_count");

    let in_raw = vec![0u8; 64];
    let mut out_raw = vec![0u8; 64];
    let chain = session.run_chain(&[0, 1], &in_raw, &mut out_raw).unwrap();
    assert!(chain.device_resident, "run_chain must stay device-resident when fast_count=4 leaves >1000 free slots");

    session.check_outputs(true).expect("check_outputs(true) must allocate from free slots above fast_count");
}
