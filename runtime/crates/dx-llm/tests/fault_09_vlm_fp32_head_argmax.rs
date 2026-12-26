// SPDX-License-Identifier: Apache-2.0
//! `dx_llm::vlm::Projector::head_argmax` must work in
//! `--host-fp32` mode instead of panicking on empty device tables.

use dx_llm::vlm::{Projector, ProjectorOptions};
use dx_llm::{Submission, Timing};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "dx-llm-fault09-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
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

#[test]
fn host_fp32_projector_head_argmax_matches_head() {
    let dir = TempDir::new("fp32-head");
    fs::write(dir.0.join("dims.txt"), "kind nemotron_h\nvocab 6\nwidth 4\n").unwrap();
    // One body graph (4 -> 4) followed by two untied head shards (4 -> 3 each, total vocab = 6).
    fs::write(dir.0.join("graphs.txt"), "l00_in 4 4\nhead00 4 3\nhead01 4 3\n").unwrap();

    // Little-endian f32 weights in graphs.txt order:
    //   l00_in: 4x4 zeros
    //   head00: 3x4 rows -> dot with [1, 1, 1, 1] gives [1.0, 2.0, -3.0]
    //   head01: 3x4 rows -> dot with [1, 1, 1, 1] gives [0.5, 9.0, 4.0]  (winner = global token 4)
    let mut weights = vec![0.0f32; 16];
    weights.extend_from_slice(&[
        0.25, 0.25, 0.25, 0.25, // token 0 -> 1.0
        0.50, 0.50, 0.50, 0.50, // token 1 -> 2.0
        -1.0, -1.0, -0.5, -0.5, // token 2 -> -3.0
        0.25, 0.25, 0.00, 0.00, // token 3 -> 0.5
        2.00, 2.00, 2.50, 2.50, // token 4 -> 9.0 (winner)
        1.00, 1.00, 1.00, 1.00, // token 5 -> 4.0
    ]);
    let fp32_path = dir.0.join("weights.f32");
    fs::write(&fp32_path, bytemuck::cast_slice::<f32, u8>(&weights)).unwrap();

    let options = ProjectorOptions {
        graphs: None,
        dense: None,
        host_fp32: Some(fp32_path),
        submission: Submission::Automatic,
        spin_us: 0,
        batch: false,
        prefill: false,
        prefill_size: None,
        outliers: false,
        fused_ffn: false,
        async_reap: false,
    };

    let mut proj = Projector::open(&dir.0, 6, 4, &options).unwrap();
    let x = [1.0f32; 4];
    let mut logits = vec![0.0f32; 6];
    let mut t = Timing::default();
    proj.head(&x, &mut logits, &mut t).unwrap();
    assert_eq!(logits, vec![1.0, 2.0, -3.0, 0.5, 9.0, 4.0]);

    let winner = proj.head_argmax(&x, &mut t).unwrap();
    assert_eq!(winner, 4);
}
