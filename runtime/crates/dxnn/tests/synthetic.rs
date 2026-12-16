// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Whole-container parsing on synthetic DXNN v9 files: our own JSON and zero-filled
//! sections laid out like a DX-COM single-linear graph.

use dxnn::{DType, crc32};
use std::path::PathBuf;

struct Section {
    kind: &'static str,
    data: Vec<u8>,
}

/// Build a DXNN v9 file for `x[1,k] -> y[1,n]` with the given output alignment.
fn linear(k: u32, n: u32, out_align: u32) -> Vec<u8> {
    linear_with_output_encoding(k, n, out_align, ("FLOAT32", "null"))
}

fn linear_with_output_encoding(k: u32, n: u32, out_align: u32, output_encoding: (&str, &str)) -> Vec<u8> {
    let out_stride = n.div_ceil(out_align) * out_align * 4;
    let tensor = |name: &str, region: &str, ch: u32, align: u32, size: u32, transpose: &str| {
        let (dtype_encoded, scale) = if region == "OUTPUT" { output_encoding } else { ("FLOAT32", "null") };
        format!(
            r#"{{"name":"{name}","dtype":"FLOAT32","dtype_encoded":"{dtype_encoded}","layout":"ALIGNED","align_unit":{align},"scale":{scale},"bias":null,"transpose":"{transpose}","memory":{{"name":"{region}","type":"DRAM","offset":0,"size":{size}}},"shape":[1,{ch},1,1],"shape_encoded":[1,1,1,{ch}]}}"#
        )
    };
    let input_bytes = k.div_ceil(64) * 64 * 4;
    let output_arena = out_stride.div_ceil(128) * 128;
    let rmap = vec![0u8; 960 * 2];
    let weight = vec![0u8; (8 * n.div_ceil(64) * 64 + n.div_ceil(64) * 64 * k) as usize];
    let info = format!(
        r#"{{"name":"npu_0","version":{{"npu":"M1A_4K"}},"counts":{{"cmd":2}},"memory":[{{"name":"RMAP","type":"DRAM","offset":0,"size":{}}},{{"name":"WEIGHT","type":"DRAM","offset":0,"size":{}}},{{"name":"INPUT","type":"DRAM","offset":0,"size":{input_bytes}}},{{"name":"OUTPUT","type":"DRAM","offset":0,"size":{output_arena}}},{{"name":"TEMP","type":"DRAM","offset":0,"size":0}}],"inputs":[{}],"outputs":[{}]}}"#,
        rmap.len(),
        weight.len(),
        tensor("x", "INPUT", k, 64, input_bytes, "CHANNEL_FIRST_TO_LAST"),
        tensor("y", "OUTPUT", n, out_align, out_stride, "CHANNEL_LAST_TO_FIRST"),
    );
    let graph =
        r#"{"graphs":[{"name":"npu_0","device":"NPU"}],"toposort_order":["npu_0"],"inputs":["x"],"outputs":["y"]}"#;
    let sections = [
        Section { kind: "str", data: graph.as_bytes().to_vec() },
        Section { kind: "str", data: info.into_bytes() },
        Section { kind: "bytes", data: rmap },
        Section { kind: "bytes", data: weight },
    ];
    let mut payload = Vec::new();
    let mut refs = Vec::new();
    for s in &sections {
        refs.push(format!(r#"{{"type":"{}","offset":{},"size":{}}}"#, s.kind, payload.len(), s.data.len()));
        payload.extend_from_slice(&s.data);
    }
    let body = |offset: usize| {
        format!(
            r#"{{"version":9,"schema_version":1,"payload_offset":{offset},"payload_size":{},"hw_config":{{"chip_version":"M1A","mac":4}},"data":{{"graph_info":{},"compiled_data":{{"M1A_4K":{{"npu_0":{{"rmap_info":{},"rmap":{},"weight":{}}}}}}}}}}}"#,
            payload.len(),
            refs[0],
            refs[1],
            refs[2],
            refs[3]
        )
    };
    let mut offset = 32;
    let header = loop {
        let h = body(offset);
        if 32 + h.len() == offset {
            break h;
        }
        offset = 32 + h.len();
    };
    let mut file = Vec::new();
    for word in [u32::from_le_bytes(*b"DXNN"), 9, header.len() as u32, 0, crc32(header.as_bytes()), 0, 0, 0] {
        file.extend_from_slice(&word.to_le_bytes());
    }
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&payload);
    file
}

fn write(name: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("dxnn-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn sixty_four_output_linear_with_align_16() {
    let path = write("k128_n64.dxnn", &linear(128, 64, 16));
    let m = dxnn::inspect(&path).unwrap();
    assert_eq!((m.commands, m.input_bytes, m.output_bytes, m.output_arena), (2, 512, 256, 256));
    let (x, y) = (&m.inputs[0], &m.outputs[0]);
    assert_eq!((x.dtype, x.channels, x.stride, x.transpose), (DType::F32, 128, 512, true));
    assert_eq!((y.channels, y.stride, y.bytes, y.logical_bytes()), (64, 256, 256, 256));
    // The layout equals the align_unit 64 encoding for 64 channels.
    let twin = dxnn::inspect(&write("k128_n64_a64.dxnn", &linear(128, 64, 64))).unwrap();
    assert_eq!(twin.outputs[0].stride, y.stride);
}

#[test]
fn sixteen_output_linear_with_align_16() {
    let m = dxnn::inspect(&write("k256_n16.dxnn", &linear(256, 16, 16))).unwrap();
    let y = &m.outputs[0];
    assert_eq!((y.channels, y.stride, y.bytes), (16, 64, 64));
    let raw: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let mut dma = vec![0u8; m.output_arena as usize];
    y.pack_f32(&raw, &mut dma).unwrap();
    let mut back = vec![0f32; 16];
    y.unpack_f32(&dma, &mut back).unwrap();
    assert_eq!(back, raw);
}

#[test]
fn corrupted_header_is_rejected() {
    let mut bytes = linear(128, 64, 16);
    bytes[40] ^= 1;
    let e = dxnn::inspect(&write("bad_crc.dxnn", &bytes)).unwrap_err();
    assert_eq!(e.to_string(), "DXNN v9: header CRC mismatch");
    let mut bytes = linear(128, 64, 16);
    bytes.push(0);
    let e = dxnn::inspect(&write("bad_extent.dxnn", &bytes)).unwrap_err();
    assert_eq!(e.to_string(), "DXNN v9: invalid version or payload extent");
}

#[test]
fn row_conversion_reads_only_command_zero_and_validates_the_range() {
    let mut bytes = linear(128, 64, 16);
    let path = write("conversion.dxnn", &bytes);
    let model = dxnn::inspect(&path).unwrap();
    let rmap = model.rmap.offset as usize;
    let set = |bytes: &mut [u8], command: usize, inv: f32, off: f32| {
        let start = rmap + 960 * command;
        bytes[start + 68..start + 72].copy_from_slice(&inv.to_le_bytes());
        bytes[start + 72..start + 76].copy_from_slice(&off.to_le_bytes());
    };
    set(&mut bytes, 1, 127.498_05, -0.501_937_87);
    let (inv, off) = (151.847_66, -24.851_563);
    set(&mut bytes, 0, inv, off);
    std::fs::write(&path, &bytes).unwrap();
    let (parsed, conversion) = dxnn::inspect_row_conversion(&path).unwrap();
    assert_eq!(parsed, model);
    assert_eq!((conversion.inv, conversion.off), (inv, off));
    assert!((0.678..0.680).contains(&conversion.radius));

    for (inv, off) in [
        (0.0, 0.0),
        (-128.0, 0.0),
        (f32::NAN, 0.0),
        (f32::INFINITY, 0.0),
        (128.0, f32::NAN),
        (128.0, 127.0),
        (128.0, -128.0),
        (f32::MIN_POSITIVE / 2.0, 0.0),
    ] {
        set(&mut bytes, 0, inv, off);
        std::fs::write(&path, &bytes).unwrap();
        assert!(dxnn::inspect_row_conversion(&path).unwrap_err().message.contains("rmap command 0"));
    }

    let count = bytes.windows(7).position(|w| w == b"\"cmd\":2").unwrap();
    bytes[count + 6] = b'1';
    std::fs::write(&path, &bytes).unwrap();
    assert_eq!(dxnn::inspect_row_conversion(&path).unwrap_err().message, "command count");
}

#[test]
fn row_conversion_refuses_quantized_outputs() {
    for (i, encoding) in [("INT8", "null"), ("FLOAT32", "0.5")].into_iter().enumerate() {
        let bytes = linear_with_output_encoding(128, 64, 16, encoding);
        let path = write(&format!("quantized_output_{i}.dxnn"), &bytes);
        assert_eq!(dxnn::inspect_row_conversion(&path).unwrap_err().message, "encoding y");
    }
}

#[test]
fn rank_one_tensor_parses_as_one_row() {
    // Rank 1, as C++ 3.0 accepts it: batch 1, one row, all elements as channels.
    let j = dxnn::Json::parse(
        r#"{"name":"y","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":64,
            "scale":null,"bias":null,"transpose":null,
            "memory":{"name":"OUTPUT","type":"DRAM","offset":0,"size":256},
            "shape":[64],"shape_encoded":[64]}"#,
    )
    .unwrap();
    let t = dxnn::tensor::tensor(&j, "OUTPUT", 256).unwrap();
    assert_eq!((t.batch, t.rows, t.channels, t.stride), (1, 1, 64, 256));
}
