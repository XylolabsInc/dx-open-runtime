// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::io::Write as _;
use std::path::Path;

/// Synthetic DXNN metadata and weight bytes with a sparse command section.
pub(crate) fn write_dxnn(path: &Path, rows: usize, inputs: usize, outputs: usize, weights: &[u8], command_bytes: u32) {
    write_dxnn_tensors(path, rows, &[inputs], &[outputs], weights, command_bytes);
}

pub(crate) fn write_dxnn_tensors(
    path: &Path,
    rows: usize,
    inputs: &[usize],
    outputs: &[usize],
    weights: &[u8],
    command_bytes: u32,
) {
    write_dxnn_regions(path, rows, inputs, outputs, 0, weights, command_bytes, &[]);
}

/// A graph of one FP32 row in and one out, `scratch` bytes behind the output, and two real command records: load INPUT
/// and store the scratch, then store the output. All three sizes in bytes must be multiples of 64.
pub(crate) fn write_scratch_dxnn(path: &Path, input: usize, output: usize, scratch: usize, weights: &[u8]) {
    let unit = |bytes: usize| (bytes / 64) as u32;
    let one = |bytes: usize| 0x4001_0000 | unit(bytes);
    let records: [&[(usize, u32)]; 2] = [
        &[
            (0, 0x820),
            (134, one(input)),
            (135, unit(input)),
            (139, one(scratch)),
            (140, unit(scratch)),
            (141, unit(output)),
        ],
        &[(0, 0x2008), (139, one(output)), (140, unit(output))],
    ];
    let commands: Vec<u8> = records
        .iter()
        .flat_map(|set| {
            let mut words = [0u32; 240];
            set.iter().for_each(|&(i, v)| words[i] = v);
            words[237] = words[..237].iter().fold(0, |a, b| a ^ b);
            words.into_iter().flat_map(u32::to_le_bytes)
        })
        .collect();
    write_dxnn_regions(path, 1, &[input / 4], &[output / 4], scratch, weights, commands.len() as u32, &commands);
}

/// `scratch`: bytes of the OUTPUT region behind the output tensors. `commands`: the start of the command section.
#[allow(clippy::too_many_arguments)]
fn write_dxnn_regions(
    path: &Path,
    rows: usize,
    inputs: &[usize],
    outputs: &[usize],
    scratch: usize,
    weights: &[u8],
    command_bytes: u32,
    commands: &[u8],
) {
    let memory = |region: &str, offset, bytes| {
        format!(r#"{{"name":"{region}","type":"DRAM","offset":{offset},"size":{bytes}}}"#)
    };
    let tensor = |name: &str, channels, memory: &str| {
        format!(
            r#"{{"name":"{name}","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":16,"scale":null,"bias":null,"transpose":"CHANNEL_FIRST_TO_LAST","memory":{memory},"shape":[1,{channels},1,{rows}],"shape_encoded":[1,1,{rows},{channels}]}}"#
        )
    };
    let tensors = |prefix: &str, region, widths: &[usize], behind: usize| {
        let mut offset = 0;
        let mut names = Vec::new();
        let mut list = Vec::new();
        for (i, &width) in widths.iter().enumerate() {
            let name = if widths.len() == 1 { prefix.to_owned() } else { format!("{prefix}{i}") };
            let bytes = rows * width.next_multiple_of(16) * 4;
            names.push(format!("\"{name}\""));
            list.push(tensor(&name, width, &memory(region, offset, bytes)));
            offset += bytes;
        }
        (names.join(","), list.join(","), memory(region, 0, offset + behind))
    };
    let (input_names, inputs, input) = tensors("x", "INPUT", inputs, 0);
    let (output_names, outputs, output) = tensors("y", "OUTPUT", outputs, scratch);
    let rmap = memory("RMAP", 0, command_bytes as usize);
    let weight = memory("WEIGHT", 0, weights.len());
    let temp = memory("TEMP", 0, 0);
    let graph = format!(
        r#"{{"graphs":[{{"name":"linear","device":"NPU"}}],"toposort_order":["linear"],"inputs":[{input_names}],"outputs":[{output_names}]}}"#
    );
    let info = format!(
        r#"{{"name":"linear","version":{{"npu":"M1A_4K"}},"counts":{{"cmd":{}}},"memory":[{rmap},{weight},{input},{output},{temp}],"inputs":[{inputs}],"outputs":[{outputs}]}}"#,
        command_bytes / 960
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
    for data in [header.as_bytes(), graph.as_bytes(), info.as_bytes(), weights, commands] {
        file.write_all(data).unwrap();
    }
    file.set_len((offset + payload_size) as u64).unwrap();
}

/// Synthetic FORMATTED INT8 VLA row graph (`kind` = `"projection2"` or `"single"`) with a valid
/// command-0 blocked-linear header so both [`dxnn::inspect`] and [`dxnn::inspect_vla_row`] accept it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_vla_row_dxnn(
    path: &Path,
    rows: usize,
    logical_input: usize,
    outputs: usize,
    kind: &str,
    inv: f32,
    off: f32,
    low_gain: f32,
    weights: &[u8],
    command_bytes: u32,
) {
    let planes = if kind == "projection2" { 2usize } else { 1usize };
    let padded_in = logical_input.next_multiple_of(64);
    let out_channels = outputs.next_multiple_of(16);
    let in_bytes = padded_in * planes * rows;
    let out_bytes = 4 * rows * out_channels;
    let memory = |region: &str, bytes| format!(r#"{{"name":"{region}","type":"DRAM","offset":0,"size":{bytes}}}"#);
    let input_mem = memory("INPUT", in_bytes);
    let output_mem = memory("OUTPUT", out_bytes);
    let rmap_mem = memory("RMAP", command_bytes as usize);
    let weight_mem = memory("WEIGHT", weights.len());
    let temp_mem = memory("TEMP", 0);
    let in_tensor = format!(
        r#"{{"name":"x","dtype":"FLOAT32","dtype_encoded":"INT8","layout":"FORMATTED","align_unit":64,"scale":1.0,"bias":-128.0,"transpose":"CHANNEL_FIRST_TO_LAST","memory":{input_mem},"shape":[1,{padded_in},{planes},{rows}],"shape_encoded":[1,{planes},{rows},{padded_in}]}}"#
    );
    let out_tensor = format!(
        r#"{{"name":"y","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":16,"scale":null,"bias":null,"transpose":"CHANNEL_FIRST_TO_LAST","memory":{output_mem},"shape":[1,{out_channels},1,{rows}],"shape_encoded":[1,1,{rows},{out_channels}]}}"#
    );
    let vla_input = if kind == "projection2" {
        format!(
            r#"{{"version":1,"kind":"{kind}","logical_input":{logical_input},"inv_bits":{},"off_bits":{},"low_gain_bits":{}}}"#,
            inv.to_bits(),
            off.to_bits(),
            low_gain.to_bits()
        )
    } else {
        format!(
            r#"{{"version":1,"kind":"{kind}","logical_input":{logical_input},"inv_bits":{},"off_bits":{}}}"#,
            inv.to_bits(),
            off.to_bits()
        )
    };
    let graph =
        r#"{"graphs":[{"name":"linear","device":"NPU"}],"toposort_order":["linear"],"inputs":["x"],"outputs":["y"]}"#;
    let info = format!(
        r#"{{"name":"linear","version":{{"npu":"M1A_4K"}},"counts":{{"cmd":{}}},"memory":[{rmap_mem},{weight_mem},{input_mem},{output_mem},{temp_mem}],"inputs":[{in_tensor}],"outputs":[{out_tensor}],"vla_input":{vla_input}}}"#,
        command_bytes / 960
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
    let mut rmap = vec![0u8; command_bytes as usize];
    if rmap.len() >= 960 {
        let mut words = [0u32; 240];
        words[0] = 0x2008;
        words[134] = 1u32 << 30;
        words[237] = words[..237].iter().fold(0u32, |sum, &w| sum ^ w);
        for (dst, w) in rmap[..960].as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *dst = w.to_le_bytes();
        }
    }
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut file = std::fs::File::create(path).unwrap();
    for word in [u32::from_le_bytes(*b"DXNN"), 9, header.len() as u32, 0, crc, 0, 0, 0] {
        file.write_all(&word.to_le_bytes()).unwrap();
    }
    for data in [header.as_bytes(), graph.as_bytes(), info.as_bytes(), weights, &rmap] {
        file.write_all(data).unwrap();
    }
    file.set_len((offset + payload_size) as u64).unwrap();
}

/// Synthetic `dxcc vla-row --two-plane` (`Projection2`) graph using `low_gain = 33/8192`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_projection2_dxnn(
    path: &Path,
    rows: usize,
    logical_input: usize,
    outputs: usize,
    inv: f32,
    off: f32,
    weights: &[u8],
    command_bytes: u32,
) {
    write_vla_row_dxnn(
        path,
        rows,
        logical_input,
        outputs,
        "projection2",
        inv,
        off,
        33.0 / 8192.0,
        weights,
        command_bytes,
    );
}
