// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::fs;
use std::process::Command;

const PACK: &str = "\
vla 1
model smolvla
image 4 1 2 1
vision 4 2 1 6 64 1e-6
prefix 4 2 6 64 1e-5
expert 2 2 4 1e-5
attention 2 1 2 10000 2
features 8 2 2 4 2 4
embedding 2 2
flow 10 0.004 4
";

#[test]
fn a_refused_observation_stops_before_the_weights_and_leaves_no_old_actions() {
    let dir = std::env::temp_dir().join(format!("dx-vla-cli-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("vla.txt"), PACK).unwrap(); // No weights: getting that far would give another error.
    fs::write(dir.join("a.obs"), b"DXVLAOB1 cut short").unwrap();
    for kind in ["actions.f32", "run.txt", "timings.csv", "vision.csv"] {
        fs::write(dir.join(format!("a.{kind}")), b"old").unwrap();
    }
    fs::write(dir.join("b.actions.f32"), b"another observation").unwrap();
    let path = |name: &str| dir.join(name).into_os_string();
    let result = Command::new(env!("CARGO_BIN_EXE_dx_open_vla"))
        .arg("--allow-generic-build")
        .args(["--pack".into(), path(""), "--graphs".into(), path("")])
        .args(["--obs".into(), path("a.obs"), "--out".into(), path("")])
        .output()
        .unwrap();
    let mut left: Vec<_> = fs::read_dir(&dir).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
    left.sort();
    fs::remove_dir_all(&dir).unwrap();
    let error = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(2), "{error}");
    assert!(error.contains("a.obs: invalid or incomplete VLA observation"), "{error}");
    assert_eq!(left, ["a.obs", "b.actions.f32", "vla.txt"]);
}
