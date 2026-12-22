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
    let info = format!(
        r#"{{"name":"linear","version":{{"npu":"M1A_4K"}},"counts":{{"cmd":{}}},"memory":[{rmap},{weight},{input},{output},{temp}],"inputs":[{}],"outputs":[{}]}}"#,
        command_bytes / 960,
        tensor("x", inputs, &input),
        tensor("y", outputs, &output)
    );
    write_container(path, &info, weights, command_bytes, &[]);
}

/// A graph file from its `rmap_info`, weights and commands; `rmap` may be shorter than its size.
fn write_container(path: &Path, info: &str, weights: &[u8], command_bytes: u32, rmap: &[u8]) {
    let graph =
        r#"{"graphs":[{"name":"linear","device":"NPU"}],"toposort_order":["linear"],"inputs":["x"],"outputs":["y"]}"#;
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
    for data in [header.as_bytes(), graph.as_bytes(), info.as_bytes(), weights, rmap] {
        file.write_all(data).unwrap();
    }
    file.set_len((offset + payload_size) as u64).unwrap();
}

/// A row graph with host-encoded INT8 inputs, `planes` input planes and weights of `bits`, in the
/// layout `dxcc vla-row` writes. `weights` are `outputs` rows of `inputs`; both are multiples of 64.
pub(crate) struct RowGraphFile<'a> {
    pub rows: usize,
    pub inputs: usize,
    /// Input width before rounding up to 64.
    pub logical_input: usize,
    pub outputs: usize,
    pub planes: usize,
    /// Weight width of the fetch by each of the two engines; 0 for no fetch.
    pub bits: [u32; 2],
    pub weights: &'a [i8],
    pub scale: &'a [f32],
    pub bias: &'a [f32],
    pub grid: (f32, f32),
}

impl RowGraphFile<'_> {
    pub(crate) fn write(&self, path: &Path) {
        let Self { rows, inputs, logical_input, outputs, planes, bits, .. } = *self;
        let mut data: Vec<u8> = self.scale.iter().chain(self.bias).flat_map(|v| v.to_le_bytes()).collect();
        for tile in self.weights.chunks_exact(64 * inputs) {
            data.extend((0..inputs).flat_map(|i| (0..64).map(move |o| tile[o * inputs + i] as u8)));
        }
        let mut words = [0u32; 240];
        (words[0], words[134]) = (0x2008, 0x4001_0040);
        for (bits, [fetch, length, control, n, k]) in
            bits.into_iter().zip([[130, 131, 125, 94, 99], [215, 216, 210, 179, 184]]).filter(|(bits, _)| *bits > 0)
        {
            let units = (outputs * inputs * bits as usize / 512) as u32;
            words[fetch] = 0x4001;
            words[length] = units << 16 | units;
            words[control] = 1 | bits << 3;
            words[n] = outputs as u32;
            words[k] = (inputs as u32) << 16;
        }
        words[237] = words[..237].iter().fold(0, |sum, w| sum ^ w);
        let rmap: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let memory = |name: &str, size| format!(r#"{{"name":"{name}","type":"DRAM","offset":0,"size":{size}}}"#);
        let (input, output) = (memory("INPUT", planes * rows * inputs), memory("OUTPUT", 4 * rows * outputs));
        let kind = if planes == 2 {
            format!(r#""kind":"projection2","low_gain_bits":{}"#, (33.0f32 / 8192.0).to_bits())
        } else {
            r#""kind":"single""#.into()
        };
        let info = format!(
            r#"{{"name":"linear","version":{{"npu":"M1A_4K"}},"counts":{{"cmd":1}},"memory":[{},{},{input},{output},{}],"inputs":[{{"name":"x","dtype":"FLOAT32","shape":[1,{inputs},{planes},{rows}],"dtype_encoded":"INT8","shape_encoded":[1,{planes},{rows},{inputs}],"layout":"FORMATTED","align_unit":64,"transpose":"CHANNEL_FIRST_TO_LAST","scale":0.9999847412109375,"bias":-128.0,"memory":{input}}}],"outputs":[{{"name":"y","dtype":"FLOAT32","shape":[1,{outputs},1,{rows}],"dtype_encoded":"FLOAT32","shape_encoded":[1,1,{rows},{outputs}],"layout":"ALIGNED","align_unit":64,"transpose":"CHANNEL_LAST_TO_FIRST","scale":null,"bias":null,"memory":{output}}}],"vla_input":{{{kind},"version":1,"logical_input":{logical_input},"inv_bits":{},"off_bits":{}}}}}"#,
            memory("RMAP", 960),
            memory("WEIGHT", data.len()),
            memory("TEMP", 0),
            self.grid.0.to_bits(),
            self.grid.1.to_bits()
        );
        write_container(path, &info, &data, 960, &rmap);
    }
}
