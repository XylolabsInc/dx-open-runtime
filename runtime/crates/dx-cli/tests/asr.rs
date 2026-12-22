// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

#[allow(dead_code)] // shared with dx-llm; this test needs only write_dxnn
#[path = "../../dx-llm/src/test_dxnn.rs"]
mod test_dxnn;

const RNNT: &str = env!("CARGO_BIN_EXE_dx_open_rnnt");
const CTC: &str = env!("CARGO_BIN_EXE_dx_open_ctc");

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("dx-asr-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn asr_rejects_duplicate_feature_stems_before_loading() {
    for program in [RNNT, CTC] {
        let result = Command::new(program)
            .args([
                "--allow-generic-build",
                "--pack",
                "unused-pack",
                "--graphs",
                "unused-graphs",
                "--feats",
                "first/clip.f32",
                "second/clip.bin",
                "--output",
                "unused-output",
            ])
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(1), "{program}");
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(error.contains("distinct filename stem"), "{program}: {error}");
    }
}

fn write_floats(path: &Path, value: f32, count: usize) {
    fs::write(path, value.to_le_bytes().repeat(count)).unwrap();
}

fn write_rnnt_pack(dir: &Path) {
    fs::write(dir.join("dims.txt"), "rnnt-v1 1 2 2 1 1 1 1 1 1 0 1 1 2 0 0 1 1 0 1 1 2\n").unwrap();
    write_floats(&dir.join("subsampling.f32"), 0.0, 30);
    write_floats(&dir.join("layers.f32"), 0.0, 34);
    write_floats(&dir.join("predictor.f32"), 0.0, 20);
    let graphs = [
        ("sub_pw0", 1, 1),
        ("sub_pw1", 1, 1),
        ("sub_linear", 1, 2),
        ("l00_ff1_1", 2, 2),
        ("l00_ff1_2", 2, 2),
        ("l00_qkv", 2, 6),
        ("l00_o", 2, 2),
        ("l00_pw1", 2, 4),
        ("l00_pw2", 2, 2),
        ("l00_ff2_1", 2, 2),
        ("l00_ff2_2", 2, 2),
        ("prompt_1", 3, 1),
        ("prompt_2", 1, 2),
        ("enc_proj", 2, 1),
        ("joint", 1, 2),
    ];
    for (name, k, n) in graphs {
        test_dxnn::write_dxnn(&dir.join(format!("{name}.dxnn")), 1, k, n, b"w", 960);
    }
    write_floats(&dir.join("biases.f32"), 0.0, graphs.iter().map(|(_, _, n)| n).sum());
    write_floats(&dir.join("scales.f32"), 1.0, graphs.iter().map(|(_, k, _)| k).sum());
}

fn write_ctc_pack(dir: &Path) {
    fs::write(dir.join("dims.txt"), "2 1 1 1 1 1 1 2 2 1 0\n").unwrap();
    write_floats(&dir.join("io_aux.f32"), 0.0, 4);
    write_floats(&dir.join("layers.f32"), 0.0, 78);
    write_floats(&dir.join("scales.f32"), 1.0, 341);
}

fn check_stale_outputs(program: &str, dir: &Path, suffixes: &[&str], short: usize, valid: usize) {
    let out = dir.join("out");
    fs::create_dir(&out).unwrap();
    let [skip, failed, later] = ["skip.clip", "failed", "later"].map(|stem| {
        for suffix in suffixes {
            fs::write(out.join(format!("{stem}{suffix}")), b"old").unwrap();
        }
        dir.join(format!("{stem}.f32"))
    });
    fs::write(out.join("unrelated.tokens"), b"keep").unwrap();
    write_floats(&skip, 0.0, short);
    write_floats(&failed, 0.0, valid);
    write_floats(&later, 0.0, valid);
    let sim = dir.join("sim");
    fs::write(
        &sim,
        r#"#!/bin/sh
for path in "${0%/*}/out/"skip.clip.* "${0%/*}/out/"failed.* "${0%/*}/out/"later.*; do
    if [ -e "$path" ]; then
        echo "stale output before projection" >&2
        exit 1
    fi
done
echo "intentional projection failure" >&2
exit 1
"#,
    )
    .unwrap();
    fs::set_permissions(&sim, fs::Permissions::from_mode(0o755)).unwrap();

    let result = Command::new(program)
        .args(["--allow-generic-build", "--pack"])
        .arg(dir)
        .arg("--graphs")
        .arg(dir)
        .arg("--sim")
        .arg(sim)
        .arg("--feats")
        .args([skip, failed, later])
        .arg("--output")
        .arg(&out)
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1), "{program}");
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(error.contains("skipped") && error.contains("skip.clip"), "{program}: {error}");
    assert!(error.contains("intentional projection failure"), "{program}: {error}");
    for stem in ["skip.clip", "failed", "later"] {
        for suffix in suffixes {
            assert!(!out.join(format!("{stem}{suffix}")).exists(), "{program}: {stem}{suffix}");
        }
    }
    assert_eq!(fs::read(out.join("unrelated.tokens")).unwrap(), b"keep");
}

#[test]
fn rnnt_clears_stale_outputs_for_skipped_failed_and_unrun_clips() {
    let dir = Scratch::new("rnnt");
    write_rnnt_pack(&dir.0);
    check_stale_outputs(RNNT, &dir.0, &[".tokens"], 0, 1);
}

#[test]
fn ctc_clears_stale_outputs_for_skipped_failed_and_unrun_clips() {
    let dir = Scratch::new("ctc");
    write_ctc_pack(&dir.0);
    check_stale_outputs(CTC, &dir.0, &[".tokens", ".logits.f32"], 320, 640);
}

#[test]
fn asr_keeps_an_input_that_overlaps_an_output_path() {
    let dir = Scratch::new("overlap");
    let source = dir.0.join("clip.tokens");
    let other = dir.0.join("other.tokens");
    fs::write(&source, b"features").unwrap();
    fs::write(&other, b"old").unwrap();
    for program in [RNNT, CTC] {
        let result = Command::new(program)
            .current_dir(&dir.0)
            .args([
                "--allow-generic-build",
                "--pack",
                ".",
                "--graphs",
                ".",
                "--sim",
                "unused-sim",
                "--feats",
                "other.f32",
                "clip.tokens",
                "--output",
                ".",
            ])
            .output()
            .unwrap();
        assert_eq!(result.status.code(), Some(1), "{program}");
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(error.contains("also an input file"), "{program}: {error}");
        assert_eq!(fs::read(&source).unwrap(), b"features");
        assert_eq!(fs::read(&other).unwrap(), b"old");
    }
}
