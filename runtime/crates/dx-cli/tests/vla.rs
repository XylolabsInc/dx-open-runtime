// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use dx_llm::vla::file_sums::{FILE_SUMS, sha256_hex};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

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

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "dx-vla-cli-{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_tensor_file(path: &Path, blocks: &[(&str, Vec<f32>)]) {
    let mut bytes = b"DXVLAF32".to_vec();
    bytes.extend_from_slice(&(blocks.len() as u64).to_le_bytes());
    for (id, data) in blocks {
        let mut name = [0u8; 64];
        name[..id.len()].copy_from_slice(id.as_bytes());
        bytes.extend(name);
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
    }
    for (_, data) in blocks {
        bytes.extend(data.iter().flat_map(|v| v.to_le_bytes()));
    }
    fs::write(path, bytes).unwrap();
}

fn write_tiny_pack(pack: &Path, linear: &Path) {
    fs::write(pack.join("vla.txt"), PACK).unwrap();
    let host_specs: [(&str, usize); 31] = [
        ("vision_patch_bias", 4),
        ("vision_pos", 64),
        ("vision_00_qkv_bias", 12),
        ("vision_00_o_bias", 4),
        ("vision_00_attn_norm_weight", 4),
        ("vision_00_attn_norm_bias", 4),
        ("vision_00_ffn_norm_weight", 4),
        ("vision_00_ffn_norm_bias", 4),
        ("vision_00_up_bias", 6),
        ("vision_00_down_bias", 4),
        ("vision_final_norm_weight", 4),
        ("vision_final_norm_bias", 4),
        ("token_embed", 32),
        ("state_mean", 2),
        ("state_divisor", 2),
        ("state_proj_bias", 4),
        ("prefix_00_attn_norm_weight", 4),
        ("prefix_00_ffn_norm_weight", 4),
        ("prefix_01_attn_norm_weight", 4),
        ("prefix_01_ffn_norm_weight", 4),
        ("expert_00_attn_norm_weight", 2),
        ("expert_00_ffn_norm_weight", 2),
        ("expert_01_attn_norm_weight", 2),
        ("expert_01_ffn_norm_weight", 2),
        ("expert_final_norm_weight", 2),
        ("action_in_bias", 2),
        ("time_in_bias", 2),
        ("time_out_bias", 2),
        ("action_out_bias", 4),
        ("action_scale", 2),
        ("action_offset", 2),
    ];
    let host_blocks: Vec<_> = host_specs
        .iter()
        .map(|&(name, len)| {
            let value =
                if name.ends_with("_weight") || name == "state_divisor" || name == "action_scale" { 1.0 } else { 0.0 };
            (name, vec![value; len])
        })
        .collect();
    write_tensor_file(&pack.join("host.f32"), &host_blocks);

    let op_specs: [(&str, usize); 29] = [
        ("vision_patch", 12),
        ("vision_00_qkv", 48),
        ("vision_00_o", 16),
        ("vision_00_up", 24),
        ("vision_00_down", 24),
        ("vision_connector", 64),
        ("state_proj", 16),
        ("prefix_00_qkv", 32),
        ("prefix_00_o", 16),
        ("prefix_00_up", 48),
        ("prefix_00_down", 24),
        ("prefix_01_qkv", 32),
        ("prefix_01_o", 16),
        ("prefix_01_up", 48),
        ("prefix_01_down", 24),
        ("expert_00_qkv", 16),
        ("expert_00_o", 8),
        ("expert_00_up", 16),
        ("expert_00_down", 8),
        ("expert_01_q", 8),
        ("expert_01_k", 4),
        ("expert_01_v", 4),
        ("expert_01_o", 8),
        ("expert_01_up", 16),
        ("expert_01_down", 8),
        ("action_in", 8),
        ("time_in", 8),
        ("time_out", 4),
        ("action_out", 8),
    ];
    let linear_blocks: Vec<_> = op_specs.iter().map(|&(name, len)| (name, vec![0.0; len])).collect();
    write_tensor_file(linear, &linear_blocks);
}

fn write_valid_obs(path: &Path) {
    let mut bytes = b"DXVLAOB1".to_vec();
    for word in [1u32, 2, 2, 0, 4, 4] {
        bytes.extend(word.to_le_bytes());
    }
    bytes.extend([7u8; 48]);
    for tok in [3u32, 4] {
        bytes.extend(tok.to_le_bytes());
    }
    for val in [0.25f32, -0.5] {
        bytes.extend(val.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

#[test]
fn a_refused_observation_stops_before_the_weights_and_leaves_no_old_actions() {
    let dir = TempDir::new("refused");
    fs::write(dir.0.join("vla.txt"), PACK).unwrap(); // No weights: getting that far would give another error.
    fs::write(dir.0.join("a.obs"), b"DXVLAOB1 cut short").unwrap();
    for kind in ["actions.f32", "run.txt", "timings.csv", "vision.csv"] {
        fs::write(dir.0.join(format!("a.{kind}")), b"old").unwrap();
    }
    fs::write(dir.0.join("b.actions.f32"), b"another observation").unwrap();
    let path = |name: &str| dir.0.join(name).into_os_string();
    let result = Command::new(env!("CARGO_BIN_EXE_dx_open_vla"))
        .arg("--allow-generic-build")
        .args(["--pack".into(), path(""), "--graphs".into(), path("")])
        .args(["--obs".into(), path("a.obs"), "--out".into(), path("")])
        .output()
        .unwrap();
    let mut left: Vec<_> =
        fs::read_dir(&dir.0).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).collect();
    left.sort();
    let error = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(2), "{error}");
    assert!(error.contains("a.obs: invalid or incomplete VLA observation"), "{error}");
    assert_eq!(left, ["a.obs", "b.actions.f32", "vla.txt"]);
}

#[test]
fn no_manifest_warns_once_and_parent_manifest_works_with_dot_and_slash() {
    let root = TempDir::new("sums");
    let pack = root.0.join("pack");
    let out = root.0.join("out");
    fs::create_dir(&pack).unwrap();
    let linear = root.0.join("linear.f32");
    let obs = root.0.join("a.obs");
    write_tiny_pack(&pack, &linear);
    write_valid_obs(&obs);

    // Without SHA256SUMS: one warning on stderr and the run completes.
    let res = Command::new(env!("CARGO_BIN_EXE_dx_open_vla"))
        .arg("--allow-generic-build")
        .args(["--pack", pack.to_str().unwrap(), "--host-fp32", linear.to_str().unwrap()])
        .args(["--obs", obs.to_str().unwrap(), "--out", out.to_str().unwrap(), "--steps", "1"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(res.status.success(), "{stderr}");
    assert_eq!(stderr.matches(FILE_SUMS).count(), 1, "{stderr}");
    assert!(out.join("a.actions.f32").exists());

    // With SHA256SUMS in the pack's parent: normal path, trailing slash, and `--pack .` all pass quietly.
    let manifest = format!(
        "{}  pack/vla.txt\n{}  pack/host.f32\n{}  linear.f32\n",
        sha256_hex(&fs::read(pack.join("vla.txt")).unwrap()),
        sha256_hex(&fs::read(pack.join("host.f32")).unwrap()),
        sha256_hex(&fs::read(&linear).unwrap()),
    );
    fs::write(root.0.join(FILE_SUMS), &manifest).unwrap();

    let slash = format!("{}/", pack.display());
    for (cwd, pack_arg) in [(None, pack.to_str().unwrap()), (None, slash.as_str()), (Some(&pack), ".")] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dx_open_vla"));
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        let res = cmd
            .arg("--allow-generic-build")
            .args(["--pack", pack_arg, "--host-fp32", linear.to_str().unwrap()])
            .args(["--obs", obs.to_str().unwrap(), "--out", out.to_str().unwrap(), "--steps", "1"])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(res.status.success(), "{pack_arg}: {stderr}");
        assert!(!stderr.contains("warning"), "{pack_arg}: {stderr}");
    }

    // Flipping one bit in host.f32 is refused before running.
    let host_path = pack.join("host.f32");
    let mut host = fs::read(&host_path).unwrap();
    host[0] ^= 1;
    fs::write(&host_path, &host).unwrap();
    let res = Command::new(env!("CARGO_BIN_EXE_dx_open_vla"))
        .arg("--allow-generic-build")
        .args(["--pack", pack.to_str().unwrap(), "--host-fp32", linear.to_str().unwrap()])
        .args(["--obs", obs.to_str().unwrap(), "--out", out.to_str().unwrap(), "--steps", "1"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert_eq!(res.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("SHA-256 differs"), "{stderr}");
}
