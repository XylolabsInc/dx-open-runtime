// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Every tool answers `--version` with one line that names the commit.

use std::process::Command;

#[test]
fn every_tool_prints_its_release_and_commit() {
    for (tool, path) in [
        ("dx_open_ctc", env!("CARGO_BIN_EXE_dx_open_ctc")),
        ("dx_open_llm", env!("CARGO_BIN_EXE_dx_open_llm")),
        ("dx_open_pack", env!("CARGO_BIN_EXE_dx_open_pack")),
        ("dx_open_prof", env!("CARGO_BIN_EXE_dx_open_prof")),
        ("dx_open_rnnt", env!("CARGO_BIN_EXE_dx_open_rnnt")),
        ("dx_open_rt", env!("CARGO_BIN_EXE_dx_open_rt")),
        ("dx_open_tts", env!("CARGO_BIN_EXE_dx_open_tts")),
        ("dx_open_vision", env!("CARGO_BIN_EXE_dx_open_vision")),
        ("dx_open_vla", env!("CARGO_BIN_EXE_dx_open_vla")),
        ("dx_open_vlm", env!("CARGO_BIN_EXE_dx_open_vlm")),
        ("dx_open_whisper", env!("CARGO_BIN_EXE_dx_open_whisper")),
    ] {
        for flag in ["--version", "-V"] {
            let out = Command::new(path).arg(flag).output().unwrap();
            let text = String::from_utf8(out.stdout).unwrap();
            assert!(out.status.success() && out.stderr.is_empty(), "{tool} {flag}");
            assert_eq!(text, format!("{tool}, dx-open-runtime {}\n", env!("DX_OPEN_BUILD")), "{tool} {flag}");
        }
    }
    // "<tag or 'not a release'> (commit <12 hex digits, or 'unknown' without git>)", and nothing else.
    let (release, commit) = env!("DX_OPEN_BUILD").split_once(" (commit ").unwrap();
    let commit = commit.strip_suffix(')').unwrap();
    assert!(release == "not a release" || release.starts_with('v') && !release.contains(' '), "{release}");
    assert!(commit == "unknown" || commit.len() == 12 && commit.bytes().all(|c| c.is_ascii_hexdigit()), "{commit}");
    let head = Command::new("git").args(["rev-parse", "HEAD"]).current_dir(env!("CARGO_MANIFEST_DIR")).output();
    if commit != "unknown"
        && let Ok(head) = head
    {
        assert!(String::from_utf8_lossy(&head.stdout).starts_with(commit), "not the commit of this checkout");
    }
}
