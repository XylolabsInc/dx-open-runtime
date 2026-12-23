// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::COMMAND_BYTES;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) struct Fixture(pub(super) PathBuf);

impl Fixture {
    pub(super) fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "dx-rt-weights-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

pub(super) fn write_graph_with_commands(
    path: &Path,
    weights: &[u8],
    rows: u32,
    channels: [u32; 2],
    commands: &[u8],
    scratch: usize,
) {
    let memory = |name: &str, bytes| format!(r#"{{"name":"{name}","type":"DRAM","offset":0,"size":{bytes}}}"#);
    let tensor = |name: &str, channels, region: &str| {
        format!(
            r#"{{"name":"{name}","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":16,"scale":null,"bias":null,"transpose":"CHANNEL_FIRST_TO_LAST","memory":{region},"shape":[1,{channels},1,{rows}],"shape_encoded":[1,1,{rows},{channels}]}}"#
        )
    };
    let input = memory("INPUT", rows as usize * channels[0] as usize * 4);
    let out_bytes = rows as usize * channels[1] as usize * 4;
    let output = memory("OUTPUT", out_bytes);
    let arena = memory("OUTPUT", out_bytes + scratch);
    let weight = memory("WEIGHT", weights.len());
    let rmap = memory("RMAP", commands.len());
    let temp = memory("TEMP", 0);
    let graph =
        r#"{"graphs":[{"name":"linear","device":"NPU"}],"toposort_order":["linear"],"inputs":["x"],"outputs":["y"]}"#;
    let info = format!(
        r#"{{"name":"linear","version":{{"npu":"M1A_4K"}},"counts":{{"cmd":{}}},"memory":[{rmap},{weight},{input},{arena},{temp}],"inputs":[{}],"outputs":[{}]}}"#,
        commands.len() / COMMAND_BYTES as usize,
        tensor("x", channels[0], &input),
        tensor("y", channels[1], &output)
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
    for bytes in [header.as_bytes(), graph.as_bytes(), info.as_bytes(), weights, commands] {
        file.write_all(bytes).unwrap();
    }
}
