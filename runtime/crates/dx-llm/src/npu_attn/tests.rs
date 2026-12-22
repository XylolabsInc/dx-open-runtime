// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::*;
use crate::{TestPack, test_dxnn::write_dxnn};

const DIMS: &str = "2 128 256 4 2 128 192 128 64 1 1e-6 1 0";
const CAP: usize = 64;

fn pack(dir: &TestPack) -> Dimensions {
    dir.write("dims.txt", DIMS);
    dir.write("zoo.txt", "0 0 0");
    Dimensions::load(&dir.0, CAP).unwrap()
}

fn causal() -> Vec<u8> {
    (0..CAP * CAP).flat_map(|i| if i % CAP <= i / CAP { 0f32 } else { -1e6f32 }.to_le_bytes()).collect()
}

fn fakes(dir: &TestPack) {
    dir.write("npu-attn.txt", format!("QWEN3-A1 {CAP} {DIMS}"));
    dir.write("causal.f32", causal());
    let fake = |name: &str, input: usize, output: usize, weight: usize| {
        write_dxnn(&dir.0.join(format!("{name}.dxnn")), 1, input, output, &vec![0; weight], 960)
    };
    fake("stage-1024", 1024, 128, 512);
    for n in [64, 128, 256] {
        fake(&format!("move-{n}"), 64, n, 4 * n);
    }
    let kv = CAP + 2 * CAP * HD;
    fake("attention", HD + kv, HD, 64);
    fake("attention-g2", 2 * HD + kv, 2 * HD, 64);
    fake("attention-layer", 1024 + HD + CAP + 2 * 2 * CAP * HD, 4 * HD, 64);
}

/// Run one layer's schedule on a byte arena. Moves and the staging upload
/// copy bytes; `attend` returns the output of an attention call.
fn run(
    c: &Companion,
    mem: &mut [u8],
    layer: usize,
    pos: usize,
    staging: &[f32],
    mut attend: impl FnMut(&Op, &[u8]) -> Vec<u8>,
) -> Vec<f32> {
    let mut out = vec![f32::NAN; c.heads * HD];
    for op in c.ops(layer, pos) {
        let m = &c.models[op.call.graph];
        let at = op.call.input as usize;
        let end = at + m.input_bytes as usize;
        match op.io {
            Io::Upload => mem[at..end].copy_from_slice(bytemuck::cast_slice(staging)),
            Io::None => {
                let src = op.call.row.unwrap() as usize;
                let n = m.output_bytes as usize;
                mem.copy_within(src..src + n, end);
            }
            Io::Read(h) => {
                let y = attend(&op, &mem[at..end]);
                assert_eq!(y.len(), m.output_bytes as usize);
                mem[end..end + y.len()].copy_from_slice(&y);
                for (o, b) in out[h..h + c.group * HD].iter_mut().zip(y.as_chunks::<4>().0) {
                    *o = f32::from_le_bytes(*b);
                }
            }
        }
    }
    out
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect()
}

struct History {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

// FP64 attention over the rows written since the prompt start.
fn reference(q: &[f32], h: &History, kv: usize) -> Vec<f32> {
    let live = h.keys.len();
    let s: Vec<f64> = (0..live)
        .map(|j| (0..HD).map(|d| f64::from(q[d]) * f64::from(h.keys[j][kv * HD + d])).sum::<f64>() / (HD as f64).sqrt())
        .collect();
    let m = s.iter().cloned().fold(f64::MIN, f64::max);
    let p: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
    let z: f64 = p.iter().sum();
    (0..HD).map(|d| ((0..live).map(|j| p[j] * f64::from(h.values[j][kv * HD + d])).sum::<f64>() / z) as f32).collect()
}

struct Lcg(u64);
impl Lcg {
    fn normal(&mut self) -> f32 {
        let mut u = || {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        ((-2. * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos()) as f32
    }
}

/// Prompt positions, including a restart that must mask the stale rows.
const STEPS: [usize; 6] = [0, 1, 2, 3, 0, 1];

fn replay(c: &Companion, mut attend: impl FnMut(&Op, &[u8]) -> Vec<u8>) -> f32 {
    let mut mem = vec![0u8; c.arena_bytes() as usize];
    for (at, data) in c.arena().tables {
        mem[at as usize..at as usize + data.len()].copy_from_slice(&data);
    }
    let mut rng = Lcg(7);
    let mut history: Vec<History> = (0..c.layers).map(|_| History { keys: vec![], values: vec![] }).collect();
    let (qw, kw) = (c.heads * HD, c.kv_heads * HD);
    let mut worst = 0f32;
    for pos in STEPS {
        for (layer, h) in history.iter_mut().enumerate() {
            if pos == 0 {
                h.keys.clear();
                h.values.clear();
            }
            let staging: Vec<f32> = (0..qw + 2 * kw).map(|_| rng.normal()).collect();
            h.keys.push(staging[qw..qw + kw].to_vec());
            h.values.push(staging[qw + kw..].to_vec());
            let out = run(c, &mut mem, layer, pos, &staging, &mut attend);
            for head in 0..c.heads {
                let want = reference(&staging[head * HD..(head + 1) * HD], h, head / (c.heads / c.kv_heads));
                for (a, b) in out[head * HD..(head + 1) * HD].iter().zip(&want) {
                    assert!((a - b).abs() <= 5e-4 + 5e-4 * b.abs(), "layer {layer} pos {pos} head {head}: {a} vs {b}");
                    worst = worst.max((a - b).abs());
                }
            }
        }
    }
    worst
}

#[test]
fn schedule_places_rows_and_masks_stale_positions() {
    let p = TestPack::new("na-pack");
    let aux = TestPack::new("na-aux");
    let d = pack(&p);
    fakes(&aux);
    for (mode, group, calls) in
        [(Attn::Head, 1, 1 + 2 * 7), (Attn::Group, 2, 1 + 2 * 5), (Attn::Layer, 4, 1 + 1 + 4 + 1)]
    {
        let c = Companion::open(&aux.0, &p.0, &d, mode).unwrap();
        assert_eq!(c.group, group);
        // Per layer: one upload. Per KV head a mask row, a K row, a V row, then
        // Q moves and attention; per layer one mask row, K and V rows and one call.
        assert_eq!(c.calls_per_token(), 2 * calls);
        let attend = |op: &Op, input: &[u8]| {
            // A host stand-in for the attention graph over the slab layout.
            let x = floats(input);
            let (g, kv) = (c.group, CAP * HD);
            let at = if mode == Attn::Layer { 1024 + HD } else { g * HD };
            assert_eq!(op.call.graph, c.g_attention);
            let mut y = vec![];
            for (h, q) in x[..g * HD].chunks(HD).enumerate() {
                let slab = at + CAP + if mode == Attn::Layer { h / 2 * 2 * kv } else { 0 };
                let (mask, k, v) = (&x[at..at + CAP], &x[slab..slab + kv], &x[slab + kv..slab + 2 * kv]);
                let s: Vec<f64> = (0..CAP)
                    .map(|j| {
                        let dot: f64 = (0..HD).map(|d| f64::from(q[d]) * f64::from(k[j * HD + d])).sum();
                        dot / (HD as f64).sqrt() + f64::from(mask[j])
                    })
                    .collect();
                let m = s.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|a| (a - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..HD {
                    y.push(((0..CAP).map(|j| e[j] * f64::from(v[j * HD + d])).sum::<f64>() / z) as f32);
                }
            }
            bytemuck::cast_slice::<f32, u8>(&y).to_vec()
        };
        assert!(replay(&c, attend) < 1e-5);
    }
    // A staging output region of more than its one row would reach the mask and the K rows.
    let mut stage = dx_rt::inspect(&aux.0.join("stage-1024.dxnn")).unwrap();
    assert!(check_stage(&stage).is_ok());
    stage.output_arena += 64;
    assert!(check_stage(&stage).is_err());
    // Capacity below the context, a dims mismatch, or a missing graph fail before any device.
    assert!(Companion::open(&aux.0, &p.0, &Dimensions::load(&p.0, CAP + 1).unwrap(), Attn::Head).is_err());
    aux.write("npu-attn.txt", format!("QWEN3-A1 {CAP} 3 128"));
    assert!(Companion::open(&aux.0, &p.0, &d, Attn::Head).is_err());
    aux.write("npu-attn.txt", format!("QWEN3-A1 {CAP} {DIMS}"));
    std::fs::remove_file(aux.0.join("attention-g2.dxnn")).unwrap();
    assert!(Companion::open(&aux.0, &p.0, &d, Attn::Group).is_err());
    assert!(Companion::open(&aux.0, &p.0, &d, Attn::Head).is_ok());
}

#[test]
fn keys_upload_relative_to_the_prompt_start() {
    let p = TestPack::new("na-center");
    let aux = TestPack::new("na-center-aux");
    let d = pack(&p);
    fakes(&aux);
    let mut n = NpuAttention::new(Companion::open(&aux.0, &p.0, &d, Attn::Head).unwrap(), 0).unwrap();
    let (qw, kw) = (4 * HD, 2 * HD);
    let q = vec![1.; qw];
    let row = |x: f32| -> Vec<f32> { (0..kw).map(|i| x + i as f32).collect() };
    n.stage_rows(1, 0, &q, &row(10.), &row(5.));
    assert!(n.staging[qw..qw + kw].iter().all(|&x| x == 0.));
    assert_eq!(n.staging[qw + kw..], row(5.)[..]);
    n.stage_rows(1, 1, &q, &row(12.5), &row(6.));
    assert!(n.staging[qw..qw + kw].iter().all(|&x| x == 2.5));
    // Other layers keep their own reference; a new prompt resets it.
    n.stage_rows(0, 0, &q, &row(-3.), &row(0.));
    n.stage_rows(1, 2, &q, &row(11.), &row(6.));
    assert!(n.staging[qw..qw + kw].iter().all(|&x| x == 1.));
    n.stage_rows(1, 0, &q, &row(11.), &row(6.));
    assert!(n.staging[qw..qw + kw].iter().all(|&x| x == 0.));
}

// Optional cross-repository test. DXCC_BIN is an absolute directory with
// dxcc and dxcc-sim. Every call of the schedule, moves and staging included,
// runs in dxcc-sim against one byte arena; no device session is opened.
#[test]
#[ignore = "requires dxcc and dxcc-sim"]
fn replay_in_dxcc_sim() {
    use std::process::Command;
    let bin = PathBuf::from(std::env::var_os("DXCC_BIN").unwrap());
    let p = TestPack::new("na-sim");
    let d = pack(&p);
    let dir = &p.0;
    let r = Command::new(bin.join("dxcc"))
        .args(["npu-attn", "--pack", ".", "--context", &CAP.to_string(), "-o", "aux"])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let sim = |graph: &Path, input: &[u8], row: Option<&[u8]>| {
        p.write("in", input);
        let mut cmd = Command::new(bin.join("dxcc-sim"));
        cmd.current_dir(dir).arg("run").arg(graph).args(["in", "out"]);
        if let Some(w) = row {
            p.write("row", w);
            cmd.args(["--weights", "row"]);
        }
        assert!(cmd.status().unwrap().success(), "{}", graph.display());
        fs::read(dir.join("out")).unwrap()
    };
    for mode in [Attn::Head, Attn::Group, Attn::Layer] {
        let c = Companion::open(&dir.join("aux"), dir, &d, mode).unwrap();
        // Row moves and the staging graph through the simulator as well.
        let mut mem = vec![0u8; c.arena_bytes() as usize];
        for (at, data) in c.arena().tables {
            mem[at as usize..at as usize + data.len()].copy_from_slice(&data);
        }
        let staging: Vec<f32> = (0..(c.heads + 2 * c.kv_heads) * HD).map(|i| i as f32 * 0.25 - 100.).collect();
        for op in c.ops(1, 5) {
            let m = &c.models[op.call.graph];
            let at = op.call.input as usize;
            let end = at + m.input_bytes as usize;
            if op.io == Io::Upload {
                mem[at..end].copy_from_slice(bytemuck::cast_slice(&staging));
            }
            let row = op.call.row.map(|r| mem[r as usize..r as usize + m.weight.size as usize].to_vec());
            let y = sim(&c.paths[op.call.graph], &mem[at..end], row.as_deref());
            if let Some(src) = op.call.row {
                assert_eq!(y, mem[src as usize..src as usize + y.len()], "row move");
            }
            mem[end..end + y.len()].copy_from_slice(&y);
        }
        let (qw, kw) = (c.heads * HD, c.kv_heads * HD);
        let (q, mask, k) = if mode == Attn::Layer {
            let (at, mask, k) = c.layer_slab(1);
            (at, mask, k + 2 * CAP * HD)
        } else {
            c.slab(1, 1)
        };
        assert_eq!(floats(&mem[4 * (k + 5 * HD)..4 * (k + 6 * HD)]), staging[qw + HD..qw + 2 * HD]);
        assert_eq!(
            floats(&mem[4 * (k + (CAP + 5) * HD)..4 * (k + (CAP + 6) * HD)]),
            staging[qw + kw + HD..qw + kw + 2 * HD]
        );
        assert_eq!(&mem[4 * mask..4 * (mask + CAP)], &causal()[4 * 5 * CAP..4 * 6 * CAP]);
        // KV head 1 serves query heads 2 and 3; the last Q written is head 3, or both,
        // or the layer slab holds every head.
        let first = if mode == Attn::Layer { 0 } else { 4 - c.group };
        assert_eq!(floats(&mem[4 * q..4 * (q + c.group * HD)]), staging[first * HD..(first + c.group) * HD]);
        let worst = replay(&c, |op, input| sim(&c.paths[op.call.graph], input, None));
        eprintln!("npu-attn replay {mode:?} calls/token={} max_abs={worst:.3e}", c.calls_per_token());
    }
}

// Optional offline check of a device run made with DX_NPU_ATTN_DUMP. Replays
// the recorded layer steps through the same schedule (row moves as byte
// copies, attention in dxcc-sim) and compares the device's attention rows.
// DX_NPU_ATTN_REPLAY=dump file, DX_NPU_ATTN_AUX=companion, DX_NPU_ATTN_PACK=pack,
// DX_NPU_ATTN_CTX=context, DX_NPU_ATTN_MODE=head|group|layer, DXCC_BIN.
#[test]
#[ignore = "requires a DX_NPU_ATTN_DUMP file and dxcc-sim"]
fn replay_device_dump() {
    use std::process::Command;
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from).unwrap_or_else(|| panic!("{k}"));
    let (dump, aux, pack_dir, bin) =
        (var("DX_NPU_ATTN_REPLAY"), var("DX_NPU_ATTN_AUX"), var("DX_NPU_ATTN_PACK"), var("DXCC_BIN"));
    let ctx: usize = std::env::var("DX_NPU_ATTN_CTX").map_or(256, |v| v.parse().unwrap());
    let mode = match std::env::var("DX_NPU_ATTN_MODE").as_deref() {
        Ok("group") => Attn::Group,
        Ok("layer") => Attn::Layer,
        _ => Attn::Head,
    };
    let d = Dimensions::load(&pack_dir, ctx).unwrap();
    let c = Companion::open(&aux, &pack_dir, &d, mode).unwrap();
    let work = TestPack::new("na-dump");
    let mut mem = vec![0u8; c.arena_bytes() as usize];
    for (at, data) in c.arena().tables {
        mem[at as usize..at as usize + data.len()].copy_from_slice(&data);
    }
    let (qw, n) = (c.heads * HD, (c.heads + 2 * c.kv_heads) * HD);
    let bytes = fs::read(&dump).unwrap();
    let size = 12 + 4 * (n + qw);
    assert!(!bytes.is_empty() && bytes.len().is_multiple_of(size), "dump size");
    let (mut exact, mut total, mut worst, mut rel) = (0usize, 0usize, 0f32, 0f32);
    for rec in bytes.chunks(size) {
        assert_eq!(&rec[..4], DUMP_TAG);
        let layer = u32::from_le_bytes(rec[4..8].try_into().unwrap()) as usize;
        let pos = u32::from_le_bytes(rec[8..12].try_into().unwrap()) as usize;
        let staging = floats(&rec[12..12 + 4 * n]);
        let device = floats(&rec[12 + 4 * n..]);
        let out = run(&c, &mut mem, layer, pos, &staging, |op, input| {
            work.write("in", input);
            let ok = Command::new(bin.join("dxcc-sim"))
                .current_dir(&work.0)
                .arg("run")
                .arg(&c.paths[op.call.graph])
                .args(["in", "out"])
                .status()
                .unwrap()
                .success();
            assert!(ok);
            fs::read(work.0.join("out")).unwrap()
        });
        for (d, o) in device.chunks(HD).zip(out.chunks(HD)) {
            let peak = o.iter().fold(1f32, |m, x| m.max(x.abs()));
            for (a, b) in d.iter().zip(o) {
                exact += usize::from(a.to_bits() == b.to_bits());
                worst = worst.max((a - b).abs());
                rel = rel.max((a - b).abs() / peak);
                total += 1;
            }
        }
    }
    eprintln!(
        "npu-attn dump replay: steps={} values={total} exact={exact} max_abs={worst:.3e} max_rel={rel:.3e}",
        bytes.len() / size
    );
    // FP24 reduction order is not modelled; allow 1e-3 of the row's largest value.
    assert!(rel <= 1e-3, "device attention differs from dxcc-sim beyond 1e-3 of the row maximum");
}

// Optional: on a DX_NPU_ATTN_DUMP of uncentred keys, replay the steps in dxcc-sim with keys as
// recorded and relative to each prompt's first row, and compare both with FP64 attention.
// Same variables as replay_device_dump.
#[test]
#[ignore = "requires a DX_NPU_ATTN_DUMP file and dxcc-sim"]
fn centred_keys_on_a_device_dump() {
    use std::process::Command;
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from).unwrap_or_else(|| panic!("{k}"));
    let (dump, aux, pack_dir, bin) =
        (var("DX_NPU_ATTN_REPLAY"), var("DX_NPU_ATTN_AUX"), var("DX_NPU_ATTN_PACK"), var("DXCC_BIN"));
    let ctx: usize = std::env::var("DX_NPU_ATTN_CTX").map_or(256, |v| v.parse().unwrap());
    let d = Dimensions::load(&pack_dir, ctx).unwrap();
    let work = TestPack::new("na-centre");
    let bytes = fs::read(&dump).unwrap();
    let mut worst = [0f32; 2];
    for (case, centred) in [false, true].into_iter().enumerate() {
        let c = Companion::open(&aux, &pack_dir, &d, Attn::Head).unwrap();
        let (qw, kw, n) = (c.heads * HD, c.kv_heads * HD, (c.heads + 2 * c.kv_heads) * HD);
        let size = 12 + 4 * (n + qw);
        let mut mem = vec![0u8; c.arena_bytes() as usize];
        for (at, data) in c.arena().tables {
            mem[at as usize..at as usize + data.len()].copy_from_slice(&data);
        }
        let mut na = NpuAttention::new(Companion::open(&aux, &pack_dir, &d, Attn::Head).unwrap(), 0).unwrap();
        let mut history: Vec<History> = (0..c.layers).map(|_| History { keys: vec![], values: vec![] }).collect();
        for rec in bytes.chunks(size) {
            let layer = u32::from_le_bytes(rec[4..8].try_into().unwrap()) as usize;
            let pos = u32::from_le_bytes(rec[8..12].try_into().unwrap()) as usize;
            let raw = floats(&rec[12..12 + 4 * n]);
            let h = &mut history[layer];
            if pos == 0 {
                h.keys.clear();
                h.values.clear();
            }
            h.keys.push(raw[qw..qw + kw].to_vec());
            h.values.push(raw[qw + kw..].to_vec());
            let staging = if centred {
                na.stage_rows(layer, pos, &raw[..qw], &raw[qw..qw + kw], &raw[qw + kw..]);
                na.staging.clone()
            } else {
                raw.clone()
            };
            let out = run(&c, &mut mem, layer, pos, &staging, |op, input| {
                work.write("in", input);
                let ok = Command::new(bin.join("dxcc-sim"))
                    .current_dir(&work.0)
                    .arg("run")
                    .arg(&c.paths[op.call.graph])
                    .args(["in", "out"])
                    .status()
                    .unwrap()
                    .success();
                assert!(ok);
                fs::read(work.0.join("out")).unwrap()
            });
            for head in 0..c.heads {
                let want = reference(&raw[head * HD..(head + 1) * HD], h, head / (c.heads / c.kv_heads));
                for (a, b) in out[head * HD..(head + 1) * HD].iter().zip(&want) {
                    worst[case] = worst[case].max((a - b).abs());
                }
            }
        }
    }
    eprintln!(
        "dxcc-sim vs FP64 on the dump: keys as recorded max_abs={:.3e}, centred max_abs={:.3e}",
        worst[0], worst[1]
    );
    assert!(worst[1] < worst[0]);
}
