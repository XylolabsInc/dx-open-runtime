// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! INT8 `FORMATTED` inputs (the 64-channel block layout) hold one batch item.

use dxnn::{DType, Json, tensor::tensor};

fn formatted(shape: &str, size: u32) -> Json {
    Json::parse(&format!(
        r#"{{"name":"x","dtype":"FLOAT32","dtype_encoded":"INT8","layout":"FORMATTED","align_unit":64,
            "scale":1.0,"bias":-128.0,"transpose":null,
            "memory":{{"name":"INPUT","type":"DRAM","offset":0,"size":{size}}},
            "shape":[{shape}],"shape_encoded":[{shape}]}}"#
    ))
    .unwrap()
}

#[test]
fn formatted_batch_one_round_trips() {
    let t = tensor(&formatted("1,8,64", 512), "INPUT", 512).unwrap();
    assert_eq!((t.dtype, t.batch, t.rows, t.channels, t.blocked), (DType::I8, 1, 8, 64, true));
    let raw: Vec<u8> = (0..512).map(|i| (i % 251) as u8).collect();
    let mut dma = vec![0xAAu8; 512];
    t.pack(&raw, &mut dma).unwrap();
    let mut back = vec![0u8; 512];
    t.unpack(&dma, &mut back).unwrap();
    assert_eq!(back, raw);
}

#[test]
fn formatted_batch_two_is_rejected() {
    // Packing would fill batch 0 only and leave the device stale bytes for batch 1.
    assert!(tensor(&formatted("2,4,64", 512), "INPUT", 512).is_err());
}
