// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#[test]
fn simulator_reports_runtime_release() {
    for flag in ["--version", "-V"] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_dx_open_pack_sim"))
            .arg(flag)
            .output()
            .unwrap();
        assert!(output.status.success());
        assert_eq!(
            String::from_utf8(output.stdout).unwrap().trim(),
            format!("dx_open_pack_sim, dx-open-runtime {}", include_str!("../../VERSION").trim())
        );
        assert!(output.stderr.is_empty());
    }
}
