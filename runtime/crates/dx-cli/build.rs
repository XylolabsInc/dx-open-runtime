// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Hands the release tag and the commit to the tools, for `--version`.

mod build_version;

use std::path::PathBuf;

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
    println!("cargo:rerun-if-changed=build_version.rs");
    require_avx2();
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    build_version::emit(&root.join("../../.."), false);
}
