// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Hands the release tag and the commit to the tools, for `--version`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn git(root: &Path, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new("git");
    for var in ["GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"] {
        cmd.env_remove(var);
    }
    let out = cmd.arg("-C").arg(root).args(args).output().ok().filter(|o| o.status.success())?;
    let text = String::from_utf8(out.stdout).ok()?.trim().to_owned();
    (!text.is_empty()).then_some(text)
}

/// The repository root, if it is a git checkout of its own. A source archive unpacked inside
/// another repository is not, and must not report that repository's commit.
fn checkout(root: &Path) -> Option<PathBuf> {
    let root = root.canonicalize().ok()?;
    let top = PathBuf::from(git(&root, &["rev-parse", "--show-toplevel"])?).canonicalize().ok()?;
    (top == root).then_some(root)
}

pub fn emit(root: &Path, release_by_default: bool) {
    println!("cargo:rerun-if-env-changed=DX_OPEN_RELEASE");
    let version = root.join("VERSION");
    println!("cargo:rerun-if-changed={}", version.display());
    let candidate = if release_by_default || std::env::var("DX_OPEN_RELEASE").as_deref() == Ok("1") {
        Some(std::fs::read_to_string(version).expect("read VERSION for release build"))
    } else {
        None
    };
    let release = candidate.as_deref().map(str::trim).unwrap_or("not a release");
    let mut build = format!("{release} (commit unknown)");
    if let Some(root) = checkout(root) {
        let commit = git(&root, &["rev-parse", "HEAD"]).filter(|c| c.len() >= 12);
        let tags = git(&root, &["tag", "--points-at", "HEAD", "--list", "v[0-9]*", "--sort=-v:refname"]);
        let tag = tags.as_deref().and_then(|t| t.lines().next()).unwrap_or(release);
        build = format!("{tag} (commit {})", commit.as_deref().map_or("unknown", |c| &c[..12]));
        let branch = git(&root, &["symbolic-ref", "-q", "HEAD"]);
        for name in ["HEAD", "logs/HEAD", "packed-refs", "refs/tags"].into_iter().chain(branch.as_deref()) {
            if let Some(path) = git(&root, &["rev-parse", "--git-path", name]) {
                let path = root.join(path);
                if path.exists() {
                    println!("cargo:rerun-if-changed={}", path.display());
                }
            }
        }
    }
    println!("cargo:rustc-env=DX_OPEN_BUILD={build}");
}
