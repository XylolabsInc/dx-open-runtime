// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::process::Command;

#[test]
fn asr_rejects_duplicate_feature_stems_before_loading() {
    for program in [env!("CARGO_BIN_EXE_dx_open_rnnt"), env!("CARGO_BIN_EXE_dx_open_ctc")] {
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
