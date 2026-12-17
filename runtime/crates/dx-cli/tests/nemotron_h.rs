// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use dx_llm::vlm::math::{argmax, dot};
use serde_json::Value;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

const PATTERN: &str = "M-*M-M*";
const WIDTH: usize = 128;
const VOCAB: usize = 256;
const PROMPT: usize = 37;
const DECODE: usize = 6;
const LIMIT: f32 = 2e-5;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn little_endian<T>(bytes: &[u8], decode: impl Fn([u8; 4]) -> T) -> Vec<T> {
    let (rows, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    rows.iter().map(|&row| decode(row)).collect()
}

fn pack(fixture: &Path, pack: &Path) -> Vec<f32> {
    let manifest: Vec<Value> = serde_json::from_slice(&fs::read(fixture.join("weights.json")).unwrap()).unwrap();
    let shapes: HashMap<_, _> = manifest.iter().map(|v| (v["name"].as_str().unwrap(), &v["shape"])).collect();
    let weight = |name: &str, shape: &[usize]| {
        assert_eq!(shapes[name], &serde_json::json!(shape), "{name}");
        let data = fs::read(fixture.join("weights").join(format!("{name}.f32"))).unwrap();
        assert_eq!(data.len(), 4 * shape.iter().product::<usize>(), "{name}");
        data
    };
    fs::write(pack.join("embed.f32"), weight("model.embeddings.weight", &[VOCAB, WIDTH])).unwrap();
    let mut projections = BufWriter::new(File::create(pack.join("projections.f32")).unwrap());
    let mut graphs = String::new();
    let mut projection = |name, input, output, matrices: &[Vec<u8>]| {
        writeln!(graphs, "{name} {input} {output}").unwrap();
        for matrix in matrices {
            projections.write_all(matrix).unwrap();
        }
    };
    let mut host = Vec::new();
    for (i, block) in PATTERN.bytes().enumerate() {
        host.extend(weight(&format!("model.layers.{i}.norm.weight"), &[WIDTH]));
        let mixer = |name, shape: &[usize]| weight(&format!("model.layers.{i}.mixer.{name}"), shape);
        match block {
            b'M' => {
                host.extend(mixer("conv1d.weight", &[192, 1, 4]));
                host.extend(mixer("conv1d.bias", &[192]));
                host.extend(mixer("A_log", &[8]));
                host.extend(mixer("D", &[8]));
                host.extend(mixer("dt_bias", &[8]));
                host.extend(mixer("norm.weight", &[128]));
                projection(format!("l{i:02}_in"), WIDTH, 328, &[mixer("in_proj.weight", &[328, WIDTH])]);
                projection(format!("l{i:02}_out"), 128, WIDTH, &[mixer("out_proj.weight", &[WIDTH, 128])]);
            }
            b'-' => {
                projection(format!("l{i:02}_up"), WIDTH, 256, &[mixer("up_proj.weight", &[256, WIDTH])]);
                projection(format!("l{i:02}_down"), 256, WIDTH, &[mixer("down_proj.weight", &[WIDTH, 256])]);
            }
            b'*' => {
                let q = mixer("q_proj.weight", &[128, WIDTH]);
                let k = mixer("k_proj.weight", &[64, WIDTH]);
                let v = mixer("v_proj.weight", &[64, WIDTH]);
                projection(format!("l{i:02}_qkv"), WIDTH, 256, &[q, k, v]);
                projection(format!("l{i:02}_o"), 128, WIDTH, &[mixer("o_proj.weight", &[WIDTH, 128])]);
            }
            _ => unreachable!(),
        }
    }
    host.extend(weight("model.norm_f.weight", &[WIDTH]));
    let head = weight("lm_head.weight", &[VOCAB, WIDTH]);
    for (shard, rows) in head.as_chunks::<{ VOCAB / 2 * WIDTH * 4 }>().0.iter().enumerate() {
        projection(format!("head{shard:02}"), WIDTH, VOCAB / 2, &[rows.to_vec()]);
    }
    projections.flush().unwrap();
    fs::write(pack.join("graphs.txt"), graphs).unwrap();
    fs::write(pack.join("host.f32"), &host).unwrap();
    fs::write(
        pack.join("dims.txt"),
        format!(
            "kind nemotron_h\nlayers 7\nwidth {WIDTH}\nffn 256\nheads 4\nkv_heads 2\nhead_dim 32\n\
             mamba_heads 8\nmamba_head_dim 16\nstate_dim 16\nmamba_groups 2\nconv_kernel 4\nchunk_size 8\n\
             eps 0.00001\nposition_encoding none\nvocab {VOCAB}\neos 1 2\nlayer_types {PATTERN}\nhost_floats {}\n",
            host.len() / 4
        ),
    )
    .unwrap();
    little_endian(&head, f32::from_le_bytes)
}

fn check(path: &str, start: usize, actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len(), "{path}");
    let mut max = 0.0f32;
    let (actual, tail) = actual.as_chunks::<VOCAB>();
    assert!(tail.is_empty(), "{path}");
    for (row, (a, b)) in actual.iter().zip(expected.as_chunks::<VOCAB>().0).enumerate() {
        let pos = start + row;
        assert!(a.iter().chain(b).all(|v| v.is_finite()), "{path} row {pos}");
        let abs = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(abs <= LIMIT, "{path} row {pos} max_abs={abs:.9e}");
        assert_eq!(argmax(a), argmax(b), "{path} row {pos} argmax");
        max = max.max(abs);
    }
    max
}

#[test]
fn native_nemotron_h_fixture() {
    let Some(fixture) = std::env::var_os("DX_NEMOTRON_H_FIXTURE") else {
        eprintln!("skipped: DX_NEMOTRON_H_FIXTURE is unset");
        return;
    };
    let fixture = Path::new(&fixture);
    let scratch = std::env::temp_dir().join(format!("nemotron-h-fixture-{}", std::process::id()));
    fs::create_dir(&scratch).unwrap();
    let scratch = Scratch(scratch);
    let dir = &scratch.0;
    let head = pack(fixture, dir);
    let f32_file = |name| little_endian(&fs::read(fixture.join(name)).unwrap(), f32::from_le_bytes);
    let cached = f32_file("logits_cached.f32");
    let full = f32_file("logits_full.f32");
    let hidden = f32_file("hidden_prefill.f32");
    assert_eq!(hidden.len(), 8 * PROMPT * WIDTH);
    let head_rows = head.as_chunks::<WIDTH>().0;
    let projected: Vec<_> = hidden[7 * PROMPT * WIDTH..]
        .as_chunks::<WIDTH>()
        .0
        .iter()
        .flat_map(|row| head_rows.iter().map(move |weights| dot(row, weights)))
        .collect();
    let norm_error = check("reference final hidden state through LM head", 0, &projected, &cached[..PROMPT * VOCAB]);
    println!("reference final hidden state through LM head max_abs={norm_error:.9e}");

    let ids = little_endian(&fs::read(fixture.join("ids.i32")).unwrap(), i32::from_le_bytes);
    assert_eq!(ids.len(), PROMPT + DECODE);
    assert_eq!(cached.len(), ids.len() * VOCAB);
    assert_eq!(full.len(), cached.len());
    for (i, &id) in ids.iter().enumerate().skip(PROMPT) {
        assert_eq!(id as usize, argmax(&cached[(i - 1) * VOCAB..i * VOCAB]));
    }
    let join = |ids: &[i32]| ids.iter().map(i32::to_string).collect::<Vec<_>>().join(" ");
    // The final label is a target only. The trace evaluates every fixture input.
    let last = argmax(&cached[cached.len() - VOCAB..]);
    let ids_file = dir.join("sequence.ids");
    fs::write(&ids_file, format!("{}\n{} {last}\n", join(&ids[..PROMPT]), join(&ids[PROMPT..]))).unwrap();

    for (name, flags) in [
        ("token-by-token", &[][..]),
        ("p16", &["--prefill", "--prefill-seq", "16"][..]),
        ("p128", &["--prefill", "--prefill-seq", "128"][..]),
        ("p16+p128", &["--prefill"][..]),
        ("p16-recurrence", &["--prefill", "--prefill-seq", "16", "--mamba-naive"][..]),
    ] {
        let output = dir.join(name);
        let mut command = Command::new(env!("CARGO_BIN_EXE_dx_open_vlm"));
        command.env_remove("DX_VERIFY_SHARED_WEIGHTS");
        match name {
            "p16" => {
                command.arg("--verify-shared-weights");
            }
            "p128" => {
                command.env("DX_VERIFY_SHARED_WEIGHTS", "1");
            }
            _ => {}
        }
        let result = command
            .arg("--pack")
            .arg(dir)
            .arg("--host-fp32")
            .arg(dir.join("projections.f32"))
            .arg("--ids")
            .arg(&ids_file)
            .arg("--output")
            .arg(&output)
            .args(["--ctx", "64", "--threads", "3", "--trace"])
            .args(flags)
            .output()
            .unwrap();
        assert!(result.status.success(), "{name}: {}", String::from_utf8_lossy(&result.stderr));
        let text = String::from_utf8(result.stdout).unwrap();
        let checkpoints: Vec<_> = text.lines().filter(|line| line.starts_with("shared_weights ")).collect();
        if matches!(name, "p16" | "p128") {
            assert_eq!(
                checkpoints,
                [
                    "shared_weights stage=post_load regions=0 bytes=0 matches=0 mismatches=0",
                    "shared_weights stage=post_run regions=0 bytes=0 matches=0 mismatches=0",
                    "shared_weights stage=exit regions=0 bytes=0 matches=0 mismatches=0",
                ]
            );
        } else {
            assert!(checkpoints.is_empty());
        }
        let budgets: Vec<_> = text.lines().filter(|line| line.starts_with("nemotron_h_budget ")).collect();
        assert_eq!(budgets.len(), 1);
        assert_eq!(
            budgets[0],
            "nemotron_h_budget ctx=64 device_graph_bytes=0 device_shared_weight_bytes=0 device_io_bytes=0 device_reserved_bytes=0 \
            device_total_bytes=0 device_margin_bytes=3758096384 device_limit_bytes=3758096384 host_kv_bytes=65536 \
            host_mamba_state_bytes=31488 host_embedding_bytes=131072 host_f32_bytes=17440 host_outlier_bytes=0"
        );
        let actual = little_endian(&fs::read(output.join("sequence.logits.f32")).unwrap(), f32::from_le_bytes);
        assert_eq!(actual.len(), cached.len(), "{name}");
        let csv = fs::read_to_string(output.join("sequence.csv")).unwrap();
        assert_eq!(
            csv.lines().filter(|line| line.contains(",prefill_batch,")).count(),
            if flags.is_empty() { 0 } else { PROMPT }
        );
        for (stage, start, end) in [("prompt", 0, PROMPT), ("cached decode", PROMPT, ids.len())] {
            let values = start * VOCAB..end * VOCAB;
            let label = format!("{name} {stage}");
            let cached_err = check(&label, start, &actual[values.clone()], &cached[values.clone()]);
            let full_err = check(&label, start, &actual[values.clone()], &full[values]);
            println!("{label} max_abs_cached={cached_err:.9e} max_abs_full={full_err:.9e}");
        }
    }
}
