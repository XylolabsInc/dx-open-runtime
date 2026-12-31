// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `include/dx_open.h` must match what cbindgen generates from the crate.
//! Regenerate with `DX_BLESS=1 cargo test -p dx-capi --test header`.

#[test]
fn header_is_current() {
    let dir = env!("CARGO_MANIFEST_DIR");
    let config = cbindgen::Config::from_file(format!("{dir}/cbindgen.toml")).expect("cbindgen.toml");
    let mut generated = Vec::new();
    cbindgen::Builder::new().with_crate(dir).with_config(config).generate().expect("cbindgen").write(&mut generated);
    let path = format!("{dir}/include/dx_open.h");
    if std::env::var_os("DX_BLESS").is_some() {
        std::fs::write(&path, &generated).expect("write header");
    }
    let committed = std::fs::read(&path).unwrap_or_default();
    assert!(committed == generated, "include/dx_open.h is stale; run DX_BLESS=1 cargo test -p dx-capi --test header");
    let header = std::str::from_utf8(&generated).expect("utf8 header");
    for needle in
        ["typedef enum DxNumerics", "DX_NUMERICS_DEFAULT = 0", "DX_NUMERICS_COMPAT30 = 1", "DX_NUMERICS_FAST = 2"]
    {
        assert!(header.contains(needle), "missing {needle:?} in dx_open.h");
    }
}
