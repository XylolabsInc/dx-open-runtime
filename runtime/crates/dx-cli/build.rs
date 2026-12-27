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
fn checkout() -> Option<PathBuf> {
    let root = Path::new(&std::env::var_os("CARGO_MANIFEST_DIR")?).join("../../..").canonicalize().ok()?;
    let top = PathBuf::from(git(&root, &["rev-parse", "--show-toplevel"])?).canonicalize().ok()?;
    (top == root).then_some(root)
}

/// Stops an x86-64 build without AVX2 and FMA: every tool that runs model math on the host would refuse to start. Cargo reads
/// the setting from `.cargo/config.toml` of the working directory, so a build from another folder misses it, and a `RUSTFLAGS`
/// variable replaces it. `DX_ALLOW_GENERIC_BUILD=1` allows such a build, as it does at startup.
fn require_avx2() {
    println!("cargo::rerun-if-env-changed=DX_ALLOW_GENERIC_BUILD");
    let var = |name| std::env::var(name).unwrap_or_default();
    let features = var("CARGO_CFG_TARGET_FEATURE");
    let has = |f| features.split(',').any(|x| x == f);
    if var("CARGO_CFG_TARGET_ARCH") == "x86_64" && !(has("avx2") && has("fma")) && var("DX_ALLOW_GENERIC_BUILD") != "1"
    {
        println!(
            "cargo::error=the dx-open-runtime tools need AVX2 and FMA. Run cargo from the root of the dx-open-runtime \
             repository, or set RUSTFLAGS=\"-C target-cpu=x86-64-v3\"."
        );
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DX_OPEN_RELEASE");
    require_avx2();
    let mut build = "not a release (commit unknown)".to_owned();
    if let Some(root) = checkout() {
        let commit = git(&root, &["rev-parse", "HEAD"]).filter(|c| c.len() >= 12);
        let tags = git(&root, &["tag", "--points-at", "HEAD", "--list", "v[0-9]*", "--sort=-v:refname"]);
        let version = root.join("VERSION");
        println!("cargo:rerun-if-changed={}", version.display());
        let candidate = if std::env::var("DX_OPEN_RELEASE").as_deref() == Ok("1") {
            Some(std::fs::read_to_string(version).expect("read VERSION for release build"))
        } else {
            None
        };
        let tag = tags
            .as_deref()
            .and_then(|t| t.lines().next())
            .or(candidate.as_deref().map(str::trim))
            .unwrap_or("not a release");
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
