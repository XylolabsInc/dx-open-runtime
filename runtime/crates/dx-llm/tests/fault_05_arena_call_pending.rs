// SPDX-License-Identifier: Apache-2.0
//! a failed `Session::arena_call` / `arena_call_bound` must leave
//! `is_in_flight() == true` and refuse subsequent non-arena calls and direct DMA access.

use dx_rt_test::{Arena, ArenaCall, COMMAND_BYTES, MockCard, SessionPlan, Submission};
use dx_uapi::PAGE;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Fixture(PathBuf);

impl Fixture {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "dx-rt-fault05-{tag}-{}-{}",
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
fn failed_arena_call_result_blocks_subsequent_non_arena_calls() {
    let dir = Fixture::new("bad-result");
    let g = dir.0.join("g0.dxnn");
    write_graph(&g, [16, 16]);

    let (card, _guard) = MockCard::install(256 * PAGE, 0);
    let mut session = SessionPlan::open(&[g])
        .unwrap()
        .with_arena(Arena { bytes: 4 * PAGE, ..Arena::default() })
        .load(Submission::Fast, 0)
        .unwrap();

    {
        let mut c = card.lock().unwrap();
        c.exec_inf_us = Some(10);
        c.bad_member = Some(0);
    }

    let in_bytes = vec![0u8; 64];
    let mut out_bytes = vec![0u8; 64];
    let call = ArenaCall { graph: 0, input: 0, row: None };
    assert!(session.arena_call(call, Some(&in_bytes), Some(&mut out_bytes)).is_err());

    card.lock().unwrap().bad_member = None;

    assert!(session.is_in_flight(), "failed arena_call must leave session in_flight/poisoned");
    assert!(session.direct_input_f32_mut(0).is_none(), "DMA window must be inaccessible after failed arena_call");
    let mut y = vec![0.0f32; 16];
    assert!(
        session.run_f32(0, &[1.0f32; 16], &mut y).is_err(),
        "non-arena run_f32 must be refused after failed arena_call",
    );
}

#[test]
fn failed_arena_call_execute_blocks_subsequent_non_arena_calls() {
    let dir = Fixture::new("exec-err");
    let g = dir.0.join("g0.dxnn");
    write_graph(&g, [16, 16]);

    let (card, _guard) = MockCard::install(256 * PAGE, 0);
    let mut session = SessionPlan::open(&[g])
        .unwrap()
        .with_arena(Arena { bytes: 4 * PAGE, ..Arena::default() })
        .load(Submission::Fast, 0)
        .unwrap();

    // `exec_inf_us == None` causes `execute` itself to fail before completion.
    let in_bytes = vec![0u8; 64];
    let mut out_bytes = vec![0u8; 64];
    let call = ArenaCall { graph: 0, input: 0, row: None };
    assert!(session.arena_call(call, Some(&in_bytes), Some(&mut out_bytes)).is_err());

    card.lock().unwrap().exec_inf_us = Some(10);

    assert!(session.is_in_flight(), "failed arena execute must leave session in_flight/poisoned");
    assert!(session.direct_input_f32_mut(0).is_none());
    let mut y = vec![0.0f32; 16];
    assert!(session.run_f32(0, &[1.0f32; 16], &mut y).is_err());
}
