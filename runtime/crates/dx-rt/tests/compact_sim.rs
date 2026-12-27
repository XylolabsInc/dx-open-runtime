// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! End-to-end grouped-prefill compaction tests through `Session` and the real host simulator
//! (`device/sim.rs`), verifying checksum validation, scratch write/read-back across slot 1 and
//! slot 2 (primary, second-operand, strided, and SRAM-skip forms), `merge_output` overlap
//! detection, coherent window (`window < arena`) vs registered-buffer selection, fallback paths,
//! and switch-off parity.

#![cfg(feature = "sim")]

use dx_rt::sim::{self, InputKind, Layout, Output, Program};
use dx_rt::{COMMAND_BYTES, SessionPlan, Submission};
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};

const UNIT: usize = 64;
const WORDS: usize = COMMAND_BYTES as usize / 4;
const CHECKSUM: usize = 237;
const PAGE: u64 = 4096;

#[derive(Debug)]
enum Op {
    LoadInput { count: usize, len: usize, stride: usize, addr: usize },
    LoadOutput { count: usize, len: usize, stride: usize, addr: usize },
    StoreOutput { base: usize, count: usize, len: usize, stride: usize, addr: usize },
}

#[derive(Debug)]
struct DecodedRecord {
    ops: Vec<Op>,
}

/// Simulator program that decodes and executes DX-M1 command records directly against the
/// simulator's `Layout`, checking XOR checksums, SRAM address preservation, known-unit scratch
/// read-back, and producing exact `Output::unknown` masks so `device/sim.rs::merge_output`
/// catches any cross-member output or scratch overlap.
#[derive(Debug)]
struct CommandSimProgram {
    layout: Layout,
    records: Vec<DecodedRecord>,
}

fn check_span(addr: usize, count: usize, len: usize, stride: usize, limit: usize, what: &str) -> io::Result<()> {
    if count == 0 || len == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{what}: zero count or len")));
    }
    let span = (count - 1)
        .checked_mul(stride)
        .and_then(|s| s.checked_add(len))
        .and_then(|u| addr.checked_add(u))
        .and_then(|end| end.checked_mul(UNIT))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("{what}: overflow")))?;
    if span > limit {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{what}: {span} exceeds {limit}")));
    }
    Ok(())
}

impl Program for CommandSimProgram {
    fn decode(commands: &[u8], layout: Layout) -> io::Result<Self> {
        if commands.is_empty() || !commands.len().is_multiple_of(COMMAND_BYTES as usize) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid command stream length"));
        }
        if layout.input_kind != InputKind::F32 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "expected F32 input"));
        }
        let mut records = Vec::with_capacity(commands.len() / COMMAND_BYTES as usize);
        for (idx, chunk) in commands.as_chunks::<{ COMMAND_BYTES as usize }>().0.iter().enumerate() {
            let mut w = [0u32; WORDS];
            for (dst, b) in w.iter_mut().zip(chunk.as_chunks::<4>().0) {
                *dst = u32::from_le_bytes(*b);
            }
            let xor = w[..CHECKSUM].iter().fold(0u32, |a, &b| a ^ b);
            if xor != w[CHECKSUM] {
                return Err(io::Error::other(format!(
                    "record {idx}: bad checksum {:#010x} != {:#010x}",
                    w[CHECKSUM], xor
                )));
            }
            let mut ops = Vec::new();
            for base in [134usize, 219] {
                if w[base] == 0 {
                    continue;
                }
                let h = w[base] >> 16;
                let len = (w[base] & 0xFFFF) as usize;
                let stride = w[base + 1] as usize;
                let addr = w[base + 2] as usize;
                match h >> 12 {
                    0x4 => {
                        let count = (h & 0x0FFF) as usize;
                        check_span(addr, count, len, stride, layout.input_bytes, "INPUT load")?;
                        ops.push(Op::LoadInput { count, len, stride, addr });
                    }
                    0xC => {
                        let count = (h & 0x0FFF) as usize;
                        check_span(addr, count, len, stride, layout.output_bytes, "OUTPUT load")?;
                        ops.push(Op::LoadOutput { count, len, stride, addr });
                    }
                    0xD if h >> 8 == 0xD0 && h & 0xFF != 0 && len != 0 => {
                        // Verify SRAM copy address words were never relocated.
                        let expected = if base == 134 { 77 } else { 91 };
                        if addr != expected {
                            return Err(io::Error::other(format!(
                                "record {idx}: word {base} SRAM address changed to {addr} (expected {expected})"
                            )));
                        }
                    }
                    _ => return Err(io::Error::other(format!("record {idx}: unknown load {base}={:#010x}", w[base]))),
                }
            }
            for base in [126usize, 211] {
                if w[base] == 0 {
                    continue;
                }
                let h = w[base] >> 16;
                let len = (w[base] & 0xFFFF) as usize;
                let stride = w[base + 1] as usize;
                let addr = w[base + 2] as usize;
                if (0x0301..=0x03FF).contains(&h) {
                    let count = (h & 0xFF) as usize;
                    check_span(addr, count, len, stride, layout.output_bytes, "2nd-op OUTPUT load")?;
                    ops.push(Op::LoadOutput { count, len, stride, addr });
                } else if (0x0101..=0x01FF).contains(&h) {
                    // Valid INPUT 2nd-op form that packed_commands refuses (used to test plain fallback).
                    let count = (h & 0xFF) as usize;
                    check_span(addr, count, len, stride, layout.input_bytes, "2nd-op INPUT load")?;
                    ops.push(Op::LoadInput { count, len, stride, addr });
                } else {
                    return Err(io::Error::other(format!("record {idx}: unknown 2nd-op {base}={:#010x}", w[base])));
                }
            }
            for base in [139usize, 224] {
                if w[base] == 0 {
                    continue;
                }
                let h = w[base] >> 16;
                let len = (w[base] & 0xFFFF) as usize;
                let stride = w[base + 1] as usize;
                let addr = w[base + 2] as usize;
                if h >> 12 != 0x4 {
                    return Err(io::Error::other(format!("record {idx}: unknown store {base}={:#010x}", w[base])));
                }
                let count = (h & 0x0FFF) as usize;
                check_span(addr, count, len, stride, layout.output_bytes, "OUTPUT store")?;
                ops.push(Op::StoreOutput { base, count, len, stride, addr });
            }
            records.push(DecodedRecord { ops });
        }
        Ok(Self { layout, records })
    }

    fn run(&self, weights: &[u8], input: &[u8], unknown: &[u64]) -> io::Result<Output> {
        let w_bias = f32::from(u16::from_le_bytes([weights[0], weights.get(1).copied().unwrap_or(0)]));
        let mut bytes = vec![0u8; self.layout.output_bytes];
        let mut out_unknown = vec![u64::MAX; self.layout.output_bytes / UNIT];
        let mut x: Option<f32> = None;

        for (rec_idx, rec) in self.records.iter().enumerate() {
            let mut scratch_acc = 0.0f32;
            let mut loaded_scratch = false;
            for op in &rec.ops {
                match *op {
                    Op::LoadInput { count, len, stride, addr } => {
                        for k in 0..count {
                            for u in 0..len {
                                let unit = addr + k * stride + u;
                                if unknown.get(unit).copied().unwrap_or(0) != 0 {
                                    return Err(io::Error::other(format!(
                                        "record {rec_idx}: unknown INPUT unit {unit}"
                                    )));
                                }
                            }
                            if k == 0 {
                                let off = addr * UNIT;
                                x = Some(f32::from_le_bytes(input[off..off + 4].try_into().unwrap()));
                            }
                        }
                    }
                    Op::LoadOutput { count, len, stride, addr } => {
                        for k in 0..count {
                            for u in 0..len {
                                let unit = addr + k * stride + u;
                                if out_unknown[unit] != 0 {
                                    return Err(io::Error::other(format!(
                                        "record {rec_idx}: OUTPUT load read unwritten unit {unit}"
                                    )));
                                }
                                let off = unit * UNIT;
                                scratch_acc += f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                            }
                        }
                        loaded_scratch = true;
                    }
                    Op::StoreOutput { base, count, len, stride, addr } => {
                        let x_val = x.ok_or_else(|| io::Error::other("store before INPUT load"))?;
                        for k in 0..count {
                            let tag = (rec_idx as f32) * 3.0 + (base as f32) * 0.01 + (k as f32) * 10.0;
                            let base_val = x_val + w_bias + tag + if loaded_scratch { scratch_acc } else { 0.0 };
                            let start = (addr + k * stride) * UNIT;
                            let seg_len = len * UNIT;
                            for (i, dst) in bytes[start..start + seg_len].as_chunks_mut::<4>().0.iter_mut().enumerate()
                            {
                                *dst = (base_val + (i as f32) * 0.25).to_le_bytes();
                            }
                            for u in 0..len {
                                out_unknown[addr + k * stride + u] = 0;
                            }
                        }
                    }
                }
            }
        }
        Ok(Output { bytes, unknown: out_unknown })
    }

    fn estimated_us(&self) -> u32 {
        (self.records.len() as u32) * 10
    }
}

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "dx-rt-compact-sim-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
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

fn write_graph(path: &Path, weights: &[u8], rows: u32, channels: [u32; 2], commands: &[u8], scratch: usize) {
    let memory = |name: &str, bytes| format!(r#"{{"name":"{name}","type":"DRAM","offset":0,"size":{bytes}}}"#);
    let tensor = |name: &str, ch, region: &str| {
        format!(
            r#"{{"name":"{name}","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":16,"scale":null,"bias":null,"transpose":"CHANNEL_FIRST_TO_LAST","memory":{region},"shape":[1,{ch},1,{rows}],"shape_encoded":[1,1,{rows},{ch}]}}"#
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

fn record(set: &[(usize, u32)]) -> Vec<u8> {
    let mut w = [0u32; WORDS];
    w[0] = 0x2008;
    for &(i, v) in set {
        w[i] = v;
    }
    w[CHECKSUM] = w[..CHECKSUM].iter().fold(0, |a, b| a ^ b);
    w.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn full_scratch_list(in_units: u32, out_units: u32) -> Vec<u8> {
    [
        record(&[
            (134, 0x4001_0000 | in_units),
            (136, 0),
            (139, 0x4002_0001),
            (140, 2),
            (141, out_units),
            (224, 0x4001_0002),
            (226, out_units + 4),
        ]),
        record(&[
            (134, 0xD001_0004),
            (136, 77),
            (219, 0xD001_0002),
            (221, 91),
            (126, 0x0301_0001),
            (128, out_units + 4),
            (211, 0x0301_0001),
            (213, out_units + 2),
            (139, 0x4001_0001),
            (141, out_units + 6),
        ]),
        record(&[
            (134, 0xC002_0001),
            (135, 2),
            (136, out_units),
            (219, 0xC001_0002),
            (221, out_units + 4),
            (126, 0x0301_0001),
            (128, out_units + 6),
            (211, 0x0301_0001),
            (213, out_units + 5),
            (139, 0x4001_0001),
            (141, 0),
            (224, 0x4001_0000 | (out_units - 1)),
            (226, 1),
        ]),
    ]
    .concat()
}

fn run_case_on_sim(files: &[PathBuf], out_bytes: usize, x: f32) -> (usize, usize, usize, u64, Vec<u32>, Vec<u32>) {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| sim::register::<CommandSimProgram>().unwrap());
    let plan = SessionPlan::open(files).unwrap();
    let mut s = plan.load_with_groups(Submission::Fast, 0, &[(0, 3)]).unwrap();
    let res = s.residency();
    let (_, (readback, vals)) = s
        .run_group_with(
            0,
            |_, input| {
                input.fill(0);
                input[..4].copy_from_slice(&x.to_le_bytes());
                Ok(())
            },
            |_, data, offsets| {
                let vals = offsets
                    .iter()
                    .flat_map(|&at| {
                        data[at..at + out_bytes]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(|b| f32::from_le_bytes(b).to_bits())
                    })
                    .collect::<Vec<_>>();
                Ok((data.len(), vals))
            },
        )
        .unwrap();
    let in_rows = vec![x; out_bytes / 4];
    let mut out_rows = vec![0.0f32; 3 * (out_bytes / 4)];
    s.run_group_f32_rows(0, &in_rows, &mut out_rows).unwrap();
    let row_bits: Vec<u32> = out_rows.into_iter().map(f32::to_bits).collect();
    (readback, res.mapped_bytes, res.dma_buffers, res.device_bytes, vals, row_bits)
}

#[test]
fn session_compact_prefill_end_to_end_in_simulator() {
    const MARKER: &str = "DX_TEST_SIM_COMPACT";
    const DIR: &str = "DX_TEST_SIM_DIR";
    if let Some(mode) = std::env::var_os(MARKER) {
        let dir = PathBuf::from(std::env::var_os(DIR).unwrap());
        let mode = mode.to_string_lossy();
        let small: Vec<PathBuf> = [11u8, 23, 45].into_iter().map(|w| dir.join(format!("small-{w}.dxnn"))).collect();
        let (rb1, map1, dma1, dev1, v1, r1) = run_case_on_sim(&small, 128, 1.25);

        let large: Vec<PathBuf> = [11u8, 23, 45].into_iter().map(|w| dir.join(format!("large-{w}.dxnn"))).collect();
        let mut win_less_arena = large.clone();
        win_less_arena.push(dir.join("sizer.dxnn"));
        let (rb2, map2, dma2, dev2, v2, r2) = run_case_on_sim(&win_less_arena, 16384, -0.5);

        let (rb3, map3, dma3, dev3, v3, r3) = run_case_on_sim(&large, 16384, 2.75);

        let fallback = [small[0].clone(), dir.join("fallback-2nd-in.dxnn"), small[2].clone()];
        let (rb4, _map4, _dma4, _dev4, v4, _r4) = run_case_on_sim(&fallback, 128, 0.5);

        println!("SMALL={rb1}|{map1}|{dma1}|{dev1}|{v1:?}|{r1:?}");
        println!("WIN_LT_ARENA={rb2}|{map2}|{dma2}|{dev2}|{v2:?}|{r2:?}");
        println!("REG_BUF={rb3}|{map3}|{dma3}|{dev3}|{v3:?}|{r3:?}");
        println!("FALLBACK={rb4}|{v4:?}");
        if mode == "on" {
            assert_eq!(rb1, 3 * 128);
            assert_eq!((rb2, map2, dma2), (3 * 16384, 69632, 0));
            assert_eq!((rb3, map3), (3 * 16384, 36864));
            assert!(dma3 >= 2, "registered-buffer compact group must allocate DMA buffers");
            assert_eq!(rb4, 2 * 640 + 128, "unsupported 2nd-op INPUT load must keep group plain");
        } else {
            assert_eq!(rb1, 2 * 640 + 128);
            assert_eq!(rb2, 2 * (16384 + (4 << 20)) + 16384);
            assert!(dma2 >= 2, "plain group exceeding window must use registered buffers");
            assert_eq!(rb3, 2 * (16384 + (4 << 20)) + 16384);
            assert_eq!(rb4, 2 * 640 + 128);
        }
        return;
    }

    let f = Fixture::new();
    let list_small = full_scratch_list(2, 2);
    for w in [11u8, 23, 45] {
        write_graph(&f.0.join(format!("small-{w}.dxnn")), &[w, 0], 2, [16, 16], &list_small, 512);
    }
    let list_large = full_scratch_list(256, 256);
    for w in [11u8, 23, 45] {
        write_graph(&f.0.join(format!("large-{w}.dxnn")), &[w, 0], 256, [16, 16], &list_large, 4 << 20);
    }
    let sizer_list = record(&[(134, 0x4001_0200), (139, 0x4001_0200)]);
    write_graph(&f.0.join("sizer.dxnn"), &[99, 0], 512, [16, 16], &sizer_list, 0);
    // Valid command record using 0x0101 (2nd-op INPUT load), which packed_commands refuses.
    let fb_list = record(&[(134, 0x4001_0002), (126, 0x0101_0001), (139, 0x4001_0002)]);
    write_graph(&f.0.join("fallback-2nd-in.dxnn"), &[23, 0], 2, [16, 16], &fb_list, 512);

    let exe = std::env::current_exe().unwrap();
    let run = |mode: &str, compact_env: Option<&str>| {
        let mut cmd = Command::new(&exe);
        cmd.args(["--exact", "session_compact_prefill_end_to_end_in_simulator", "--nocapture"])
            .env(MARKER, mode)
            .env(DIR, &f.0)
            .env("DX_SIM_THREADS", "2")
            .env_remove("DX_COMPACT_PREFILL_GROUPS")
            .env_remove("DX_COMPACT_DECODE_GROUPS")
            .env_remove("DX_CHECK_OUTPUTS");
        if let Some(v) = compact_env {
            cmd.env("DX_COMPACT_PREFILL_GROUPS", v);
        }
        let out = cmd.output().unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(out.status.success() && stdout.contains("1 passed"), "mode={mode}\n{stdout}\n{stderr}");
        let pick = |prefix: &str| stdout.lines().find_map(|l| l.strip_prefix(prefix)).unwrap().to_owned();
        (pick("SMALL="), pick("WIN_LT_ARENA="), pick("REG_BUF="), pick("FALLBACK="), stderr)
    };

    let (s_unset, w_unset, b_unset, fb_unset, err_unset) = run("unset", None);
    let (s_zero, w_zero, b_zero, fb_zero, err_zero) = run("zero", Some("0"));
    let (s_on, w_on, b_on, fb_on, err_on) = run("on", Some("1"));

    // Switch off means nothing changes.
    assert_eq!((&s_unset, &w_unset, &b_unset, &fb_unset), (&s_zero, &w_zero, &b_zero, &fb_zero));
    assert!(!err_unset.contains("compact_prefill_groups="));
    assert!(!err_zero.contains("compact_prefill_groups="));
    assert!(err_on.contains("compact_prefill_groups=1"));

    // Compact outputs and row outputs match plain bit-for-bit across window, window<arena, and registered-buffer cases.
    let tail = |s: &str| s.splitn(5, '|').nth(4).unwrap().to_owned();
    assert_eq!(tail(&s_on), tail(&s_unset), "small coherent group outputs differ");
    assert_eq!(tail(&w_on), tail(&w_unset), "window<arena compact group outputs differ");
    assert_eq!(tail(&b_on), tail(&b_unset), "registered-buffer compact group outputs differ");
    assert_eq!(fb_on, fb_unset, "fallback group must match plain identically");
    let dev = |s: &str| s.split('|').nth(3).unwrap().parse::<u64>().unwrap();
    assert_eq!(dev(&s_on), dev(&s_unset) + 3 * PAGE);
}
