// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::io::Write as _;
use std::path::Path;

/// Synthetic DXNN metadata and weight bytes with a sparse command section.
pub(crate) fn write_dxnn(path: &Path, rows: usize, inputs: usize, outputs: usize, weights: &[u8], command_bytes: u32) {
    let memory = |region: &str, bytes| format!(r#"{{"name":"{region}","type":"DRAM","offset":0,"size":{bytes}}}"#);
    let tensor = |name: &str, channels, memory: &str| {
        format!(
            r#"{{"name":"{name}","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":16,"scale":null,"bias":null,"transpose":"CHANNEL_FIRST_TO_LAST","memory":{memory},"shape":[1,{channels},1,{rows}],"shape_encoded":[1,1,{rows},{channels}]}}"#
        )
    };
    let input = memory("INPUT", 4 * rows * inputs.next_multiple_of(16));
    let output = memory("OUTPUT", 4 * rows * outputs.next_multiple_of(16));
    let rmap = memory("RMAP", command_bytes as usize);
    let weight = memory("WEIGHT", weights.len());
    let temp = memory("TEMP", 0);
    let graph =
        r#"{"graphs":[{"name":"linear","device":"NPU"}],"toposort_order":["linear"],"inputs":["x"],"outputs":["y"]}"#;
    let info = format!(
        r#"{{"name":"linear","version":{{"npu":"M1A_4K"}},"counts":{{"cmd":{}}},"memory":[{rmap},{weight},{input},{output},{temp}],"inputs":[{}],"outputs":[{}]}}"#,
        command_bytes / 960,
        tensor("x", inputs, &input),
        tensor("y", outputs, &output)
    );
    let mut payload_size = 0;
    let mut section = |kind: &str, size| {
        let offset = payload_size;
        payload_size += size;
        format!(r#"{{"type":"{kind}","offset":{offset},"size":{size}}}"#)
    };
    let graph_section = section("str", graph.len());
    let info_section = section("str", info.len());
    let weight_section = section("bytes", weights.len());
    let rmap_section = section("bytes", command_bytes as usize);
    let mut offset = 32;
    let header = loop {
        let header = format!(
            r#"{{"version":9,"schema_version":1,"payload_offset":{offset},"payload_size":{payload_size},"hw_config":{{"chip_version":"M1A","mac":4}},"data":{{"graph_info":{graph_section},"compiled_data":{{"M1A_4K":{{"linear":{{"rmap_info":{info_section},"rmap":{rmap_section},"weight":{weight_section}}}}}}}}}}}"#
        );
        if offset == 32 + header.len() {
            break header;
        }
        offset = 32 + header.len();
    };
    let crc = !header.bytes().fold(!0u32, |mut crc, byte| {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb8_8320 } else { 0 };
        }
        crc
    });
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut file = std::fs::File::create(path).unwrap();
    for word in [u32::from_le_bytes(*b"DXNN"), 9, header.len() as u32, 0, crc, 0, 0, 0] {
        file.write_all(&word.to_le_bytes()).unwrap();
    }
    for data in [header.as_bytes(), graph.as_bytes(), info.as_bytes(), weights] {
        file.write_all(data).unwrap();
    }
    file.set_len((offset + payload_size) as u64).unwrap();
}
