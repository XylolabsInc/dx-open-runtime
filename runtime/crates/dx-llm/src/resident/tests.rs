// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::*;
use crate::{TestPack, test_dxnn::write_dxnn};

#[test]
fn controls_and_codes_are_bounded() {
    for id in [0, 65535, 65537, 151935] {
        assert_eq!(token(0x4000_0000 - (id << 8), 151936).unwrap(), id as usize);
    }
    for word in [0, 1, 0x4000_0001, 0x4000_0000 - (151936 << 8)] {
        assert!(token(word, 151936).is_err());
    }
    assert!(indices(42, 0, 100, 64, 28).is_ok());
    assert!(indices(42, 28, 100, 64, 28).is_ok());
    for (id, pos) in [(-1, 0), (100, 0), (42, -1), (42, 64), (42, 29)] {
        assert!(indices(id, pos, 100, 64, 28).is_err());
    }
    let mut planes = [0; 4];
    encode_row(&[0, 60, 0xff, 0xfb], &mut planes).unwrap();
    assert_eq!(planes, [61, 132, 128, 127]);
    assert!(encode_row(&[0, 124], &mut [0; 2]).is_err());
}

const DIMS: &str = "1 128 256 2 1 128 192 128 64 1 1e-6 1 0";
const PROJECTIONS: [(&str, usize, usize); 6] = [
    ("l00_qkv", 128, 512),
    ("l00_o", 256, 128),
    ("l00_mlp_in", 128, 512),
    ("l00_mlp_out", 256, 128),
    ("head00", 128, 128),
    ("head01", 128, 64),
];

fn tables(dir: &TestPack) {
    dir.write("dims.txt", DIMS);
    dir.write("zoo.txt", "0 0");
    let d = Dimensions::load(&dir.0, 64).unwrap();
    for (name, n) in [("norms", d.norm_count()), ("balanced", d.scale_count(false)), ("head_scale", 128)] {
        dir.write(&format!("{name}.f32"), bytemuck::cast_slice::<_, u8>(&vec![1f32; n]));
    }
    let rotary: Vec<f32> = (0..8192).map(|i| if (i / 128 + i / 64) % 2 == 0 { 1. } else { 0. }).collect();
    dir.write("rotary.f32", bytemuck::cast_slice::<_, u8>(&rotary));
    let fp16: Vec<u16> = (0..192 * 128).map(|i| 0x3000 + (i * 53 % 4096) as u16).collect();
    dir.write("embed_head.f16", bytemuck::cast_slice::<_, u8>(&fp16));
}

fn fake(dir: &Path, name: &str, input: usize, output: usize, weight: usize) {
    write_dxnn(&dir.join(format!("{name}.dxnn")), 1, input, output, &vec![0; weight], 960);
}

fn auxiliary(dir: &TestPack) {
    dir.write("resident.txt", format!("QWEN3-R1 64 {DIMS}"));
    dir.write("causal.f32", [0; 64 * 64 * 4]);
    for n in [64, 128, 256, 512] {
        fake(&dir.0, &format!("move-{n}"), 64, n, 4 * n);
    }
    fake(&dir.0, "embed", 64, 128, 256);
    for (name, n, m) in [
        ("attention", 128 + 64 + 2 * 64 * 128, 128),
        ("norm", 256, 128),
        ("add", 256, 128),
        ("winner", 192, 64),
        ("rotate", 896, 512),
        ("swiglu", 512, 256),
        ("balance-128", 256, 192),
        ("balance-256", 512, 320),
        ("post-128", 320, 128),
        ("post-512", 1088, 512),
        ("product-128", 256, 128),
        ("product-256", 512, 256),
    ] {
        fake(&dir.0, name, n, m, 64);
    }
}

#[test]
fn plan_has_two_kv_writes_one_id_and_no_prefill_readbacks() {
    let pack = TestPack::new("r-pack");
    let aux = TestPack::new("r-aux");
    let graphs = TestPack::new("r-graphs");
    tables(&pack);
    auxiliary(&aux);
    for (name, n, m) in PROJECTIONS {
        fake(&graphs.0, name, n, m, 64);
    }
    let open = |cap| Plan::open(&pack.0, &graphs.0, &aux.0, cap);
    assert!(open(65).is_err());
    let plan = open(64).unwrap();
    let p = &plan.program;
    assert_eq!(plan.kv_bytes, 2 * 64 * 128 * 4);
    assert_eq!(p.steps.iter().filter(|s| s.call.return_word).count(), 1);
    assert!(p.steps.last().unwrap().call.return_word);
    assert!(!p.steps[..p.head].iter().any(|s| s.call.return_word));
    let row = p.steps[0].bind(191, 63, 0).row.unwrap();
    assert_eq!(row, bytes(p.embedding) + 191 * 256);
    let mut writes = 0;
    for step in &p.steps {
        if matches!(step.index, Index::WritePosition) {
            let first = step.bind(0, 0, 0).input + bytes(GUARD);
            let last = step.bind(191, 63, 0).input + bytes(GUARD);
            assert_eq!(first, bytes(p.kv.start + HD + 64 + writes * 64 * HD));
            assert_eq!(last + bytes(HD), first + bytes(64 * HD));
            writes += 1;
        }
    }
    assert_eq!(writes, 2);
    pack.write("outlier_k.txt", "8");
    assert!(open(64).is_err());
    fake(&graphs.0, "l00_ffn", 128, 128, 64);
    assert!(open(64).is_ok());
    fake(&graphs.0, "l00_mega", 384, 128, 64);
    assert!(open(64).is_ok());
    let sample = |draws| {
        Plan::with_sampling(&pack.0, &graphs.0, &aux.0, 64, Some(Sampling { temperature: 0.8, seed: 9, draws }))
    };
    assert!(sample(1).is_err());
    fake(&aux.0, "draw-128", 256, 128, 512);
    fake(&aux.0, "draw-64", 192, 64, 256);
    aux.write("gumbel-9.f32", [0; 192 * 2 * 4]);
    assert!(sample(3).is_err());
    let sampled = sample(2).unwrap();
    let draws: Vec<_> = sampled.program.steps.iter().filter(|s| matches!(s.index, Index::Draw(_))).collect();
    assert_eq!(draws.len(), 2);
    let noise = |shard: usize, row| draws[shard].bind(0, 0, row).row.unwrap();
    assert_eq!(noise(1, 0) - noise(0, 0), 128 * 4);
    assert_eq!(noise(0, 1) - noise(1, 0), 64 * 4);
    fake(&aux.0, "winner", 128, 64, 64);
    assert!(open(64).is_err());
}

// Optional cross-repository test. Use an absolute DXCC_BIN pointing to a
// directory containing both dxcc and dxcc-sim. No device session is opened.
#[test]
#[ignore = "requires dxcc and dxcc-sim"]
fn replay_w6_schedule() {
    use std::process::Command;
    let bin = PathBuf::from(std::env::var_os("DXCC_BIN").unwrap());
    let work = TestPack::new("r-replay");
    let dir = &work.0;
    let aux = dir.join("resident");
    let graphs = dir.join("graphs");
    fs::create_dir(&graphs).unwrap();
    tables(&work);
    let compile = |args: &[&str]| {
        let r = Command::new(bin.join("dxcc")).args(args).current_dir(dir).output().unwrap();
        assert!(r.status.success(), "{args:?}: {}", String::from_utf8_lossy(&r.stderr));
    };
    compile(&["resident", "--pack", ".", "--context", "64", "--draws", "3", "-o", "resident"]);
    for (i, (name, n, m)) in PROJECTIONS.into_iter().enumerate() {
        let fixture = format!("gen{i}");
        compile(&[
            "testgen",
            "--flat",
            "--seed",
            &i.to_string(),
            "--k",
            &n.to_string(),
            "--n",
            &m.to_string(),
            "-o",
            &fixture,
        ]);
        compile(&[
            "compile",
            &format!("{fixture}/model.onnx"),
            "--calib",
            &format!("{fixture}/calib.npy"),
            "--plus",
            "rtn",
            "--bits",
            "6",
            "--scales",
            &format!("{fixture}/scales.json"),
            "-o",
            &format!("graphs/{name}.dxnn"),
        ]);
    }
    for sampling in [None, Some(Sampling { temperature: 1., seed: 0, draws: 3 })] {
        let plan = Plan::with_sampling(dir, &graphs, &aux, 64, sampling).unwrap();
        let p = &plan.program;
        let mut mem = vec![0u8; p.arena * 4];
        p.upload(&plan.file, &mut |at, b| {
            mem[at as usize..at as usize + b.len()].copy_from_slice(b);
            Ok(())
        })
        .unwrap();
        let mut outputs = vec![];
        for (id, pos, predict) in [(191, 0, true), (2, 1, false), (64, 2, true), (191, 0, true)] {
            let end = if predict { p.steps.len() } else { p.head };
            let mut ids = vec![];
            let mut kv = vec![];
            for step in &p.steps[..end] {
                let c = step.bind(id, pos, outputs.len());
                let g = &plan.plan.models()[c.graph];
                let path = &p.paths[c.graph];
                let off = c.input as usize;
                let dst = off + g.input_bytes as usize;
                let mut sim = Command::new(bin.join("dxcc-sim"));
                sim.current_dir(dir).arg("run").arg(path).args(["in", "out"]);
                work.write("in", &mem[off..dst]);
                if let Some(row) = c.row {
                    work.write("row", &mem[row as usize..row as usize + g.weight.size as usize]);
                    sim.args(["--weights", "row"]);
                }
                assert!(sim.status().unwrap().success(), "replay {}", path.display());
                let out = fs::read(dir.join("out")).unwrap();
                assert_eq!(out.len(), g.output_bytes as usize);
                if matches!(step.index, Index::WritePosition) {
                    assert!(out.iter().any(|&x| x != 0));
                    kv.push(out.clone());
                }
                if path.file_stem().unwrap() == "attention" {
                    assert_eq!(kv.len(), 2);
                    for (i, row) in kv.iter().enumerate() {
                        let start = off + 4 * (HD + 64 + (i * 64 + pos) * HD);
                        assert_eq!(&mem[start..start + 4 * HD], row);
                    }
                    assert_eq!(mem[off + 4 * HD..off + 4 * (HD + pos + 1)], vec![0; 4 * (pos + 1)]);
                }
                if c.return_word {
                    let logits: Vec<_> =
                        mem[off..dst].as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
                    let winner = token(u32::from_le_bytes(out[..4].try_into().unwrap()), p.dims.vocab).unwrap();
                    assert_eq!(winner, crate::kernels::argmax(&logits));
                    ids.push(winner);
                }
                mem[dst..dst + out.len()].copy_from_slice(&out);
            }
            assert_eq!(ids.len(), usize::from(predict));
            outputs.extend(ids);
        }
        if sampling.is_none() {
            assert_eq!(outputs[0], outputs[2], "stale KV changed the restarted prompt");
        }
        eprintln!("W6 replay calls={} commands={} ids={outputs:?}", plan.calls, plan.commands);
    }
}

// Budget only the new storage. The sparse embedding has the exact file
// length and the synthetic projections have the right I/O but no real MACs.
#[test]
#[ignore = "requires dxcc"]
fn plan_both_qwen3_shapes() {
    let dxcc = PathBuf::from(std::env::var_os("DXCC_BIN").unwrap()).join("dxcc");
    for (dims, mega) in [
        ("28 2048 6144 16 8 128 151936 8192 1024 1 1e-06 2 151645 151643", false),
        ("36 2560 9728 32 8 128 151936 8192 256 1 1e-06 2 151645 151643", true),
    ] {
        let dir = TestPack::new("r-shape");
        let graphs = dir.0.join("graphs");
        let aux = dir.0.join("resident");
        dir.write("dims.txt", dims);
        dir.write("zoo.txt", "0 ".repeat(if mega { 37 } else { 29 }));
        let d = Dimensions::load(&dir.0, 256).unwrap();
        let (w, q, n, f) = (d.width, d.query_width(), d.qkv_width(), d.ffn);
        File::create(dir.0.join("embed_head.f16")).unwrap().set_len((2 * w * d.vocab) as u64).unwrap();
        for (name, count) in [
            ("norms", d.norm_count()),
            ("rotary", d.rotary_rows * HD),
            ("head_scale", w),
            ("balanced", if mega { w + n } else { d.scale_count(false) }),
        ] {
            dir.write(&format!("{name}.f32"), bytemuck::cast_slice::<_, u8>(&vec![1f32; count]));
        }
        if mega {
            dir.write("mega_o_scales.f32", bytemuck::cast_slice::<_, u8>(&vec![1f32; q * d.layers]));
        }
        for i in 0..d.layers {
            let op = |kind: &str, a, b| fake(&graphs, &format!("l{i:02}_{kind}"), a, b, 64);
            if !mega || i == 0 {
                op("qkv", w, n);
            }
            if mega {
                op("mega", q + w, if i + 1 == d.layers { w } else { w + n });
            } else {
                op("o", q, w);
                op("mlp_in", w, 2 * f);
                op("mlp_out", f, w);
            }
        }
        for i in 0..d.head_shards() {
            fake(&graphs, &format!("head{i:02}"), w, d.shard.min(d.vocab - i * d.shard), 64);
        }
        let r = std::process::Command::new(&dxcc)
            .args(["resident", "--pack", ".", "--context", "256", "-o", "resident"])
            .current_dir(&dir.0)
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let plan = Plan::open(&dir.0, &graphs, &aux, 256).unwrap();
        let projections = if mega { 1 + d.layers } else { 4 * d.layers } + d.head_shards();
        let count = |name: &str| {
            plan.program.steps.iter().filter(|s| plan.program.paths[s.call.graph].file_stem().unwrap() == name).count()
        };
        assert_eq!(count("attention"), d.heads * d.layers);
        assert_eq!(count("rotate"), d.layers);
        assert_eq!(count("winner"), 1);
        assert_eq!(plan.kv_bytes, bytes(2 * d.layers * d.kv_width() * 256));
        // Each placeholder uses a command page, all share a single weight page.
        eprintln!(
            "width={w} calls={} projections={projections} auxiliary_commands={} kv_bytes={} extra_bytes={}",
            plan.calls,
            plan.commands - projections as u64,
            plan.kv_bytes,
            plan.device_bytes - (1 + projections as u64) * 4096
        );
    }
}

// Optional golden generator for a real pack: replays the resident schedule submission by
// submission through dxcc-sim against a byte arena, without a device or host model math.
//   DXCC_BIN=DIR (with dxcc-sim) DX_REPLAY_PACK=PACK DX_REPLAY_GRAPHS=GRAPHS DX_REPLAY_AUX=RESIDENT
//   DX_REPLAY_IDS=a.ids,b.ids DX_REPLAY_OUT=DIR [DX_REPLAY_MAX_NEW=4] [DX_REPLAY_TRACE=1] [DX_REPLAY_CTX=N]
//   [DX_REPLAY_WORK=DIR (scratch, default the output)]
// Prompts run in order in one arena, as one dx_open_llm session does. Greedy mode ignores EOS
// and writes <stem>.tokens; trace mode teacher-forces the second line and writes <stem>.argmax.
#[test]
#[ignore = "requires dxcc-sim and a pack"]
fn replay_pack() {
    use std::process::Command;
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let opt = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let sim = PathBuf::from(var("DXCC_BIN")).join("dxcc-sim");
    let (pack, graphs, aux) = (
        PathBuf::from(var("DX_REPLAY_PACK")),
        PathBuf::from(var("DX_REPLAY_GRAPHS")),
        PathBuf::from(var("DX_REPLAY_AUX")),
    );
    let out_dir = PathBuf::from(var("DX_REPLAY_OUT"));
    let work = opt("DX_REPLAY_WORK").map(PathBuf::from).unwrap_or_else(|| out_dir.clone());
    fs::create_dir_all(&out_dir).unwrap();
    fs::create_dir_all(&work).unwrap();
    let max_new: usize = opt("DX_REPLAY_MAX_NEW").map_or(4, |v| v.parse().unwrap());
    let trace = opt("DX_REPLAY_TRACE").is_some_and(|v| v == "1");
    let ctx = opt("DX_REPLAY_CTX").map_or_else(|| capacity(&aux).unwrap(), |v| v.parse().unwrap());
    let plan = Plan::open(&pack, &graphs, &aux, ctx).unwrap();
    let p = &plan.program;
    let mut mem = vec![0u8; p.arena * 4];
    p.upload(&plan.file, &mut |at, b| {
        mem[at as usize..at as usize + b.len()].copy_from_slice(b);
        Ok(())
    })
    .unwrap();
    let (input, output, row) = (work.join("replay.in"), work.join("replay.out"), work.join("replay.row"));
    // Row moves copy their WEIGHT span byte for byte (checked in dxcc-sim by
    // test_resident.py); DX_REPLAY_SIM_MOVES=1 runs them through dxcc-sim too.
    let sim_moves = opt("DX_REPLAY_SIM_MOVES").is_some_and(|v| v == "1");
    let step = |mem: &mut Vec<u8>, id: usize, pos: usize, predict: bool| -> Option<usize> {
        let end = if predict { p.steps.len() } else { p.head };
        let mut result = None;
        for s in &p.steps[..end] {
            let c = s.bind(id, pos, 0);
            let g = &plan.plan.models()[c.graph];
            let off = c.input as usize;
            let dst = off + g.input_bytes as usize;
            let stem = p.paths[c.graph].file_stem().unwrap().to_string_lossy();
            if !sim_moves && stem.starts_with("move-") && !c.return_word {
                let (r, n) = (c.row.unwrap() as usize, g.output_bytes as usize);
                assert_eq!(g.weight.size as usize, n);
                mem.copy_within(r..r + n, dst);
                continue;
            }
            fs::write(&input, &mem[off..dst]).unwrap();
            let mut cmd = Command::new(&sim);
            cmd.arg("run").arg(&p.paths[c.graph]).arg(&input).arg(&output);
            if let Some(r) = c.row {
                fs::write(&row, &mem[r as usize..r as usize + g.weight.size as usize]).unwrap();
                cmd.arg("--weights").arg(&row);
            }
            let r = cmd.output().unwrap();
            assert!(
                r.status.success(),
                "dxcc-sim {}: {}",
                p.paths[c.graph].display(),
                String::from_utf8_lossy(&r.stderr)
            );
            let y = fs::read(&output).unwrap();
            assert_eq!(y.len(), g.output_bytes as usize);
            if c.return_word {
                result = Some(token(u32::from_le_bytes(y[..4].try_into().unwrap()), p.dims.vocab).unwrap());
            }
            mem[dst..dst + y.len()].copy_from_slice(&y);
        }
        assert_eq!(result.is_some(), predict);
        result
    };
    for ids in var("DX_REPLAY_IDS").split(',') {
        let path = PathBuf::from(ids);
        let text = fs::read_to_string(&path).unwrap();
        let mut lines = text.lines();
        let parse = |l: Option<&str>| -> Vec<usize> {
            l.unwrap_or("").split_whitespace().map(|t| t.parse().unwrap()).collect()
        };
        let mut prompt = parse(lines.next());
        let truth = parse(lines.next());
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let start = Instant::now();
        let mut got = vec![];
        if trace {
            assert!(!truth.is_empty(), "trace needs a continuation line");
            prompt.extend_from_slice(&truth[..truth.len() - 1]);
            assert!(prompt.len() <= ctx);
            for (pos, &id) in prompt.iter().enumerate() {
                got.push(step(&mut mem, id, pos, true).unwrap());
                eprintln!("replay {stem} pos {pos} id {} at {:.1} s", got[pos], start.elapsed().as_secs_f64());
            }
        } else {
            assert!(prompt.len() + max_new - 1 <= ctx);
            let mut next = 0;
            for (pos, &id) in prompt.iter().enumerate() {
                if let Some(t) = step(&mut mem, id, pos, pos + 1 == prompt.len()) {
                    next = t;
                }
            }
            for i in 0..max_new {
                got.push(next);
                if i + 1 == max_new {
                    break;
                }
                next = step(&mut mem, next, prompt.len() + i, true).unwrap();
            }
        }
        let body: String = got.iter().map(|t| format!("{t}\n")).collect();
        fs::write(out_dir.join(format!("{stem}.{}", if trace { "argmax" } else { "tokens" })), body).unwrap();
        eprintln!("replay {stem}: {} ids in {:.1} s: {got:?}", got.len(), start.elapsed().as_secs_f64());
    }
}
