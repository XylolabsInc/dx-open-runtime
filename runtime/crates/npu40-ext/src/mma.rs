// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! `@MMA` `"xylo_ext"` extractor working directly on `npu40-n40`'s parsed MessagePack metadata.

use std::path::Path;

use npu40_n40::{N40Archive, N40File, msgpack};

use crate::error::Result;
use crate::schema::{XYLO_EXT_MMA_KEY, XyloExt};

/// Extract `@MMA["xylo_ext"]` directly from an `npu40_n40::N40Archive`.
pub fn extract_xylo_ext_from_archive(archive: &N40Archive<'_>) -> Result<Option<XyloExt>> {
    let mma_raw = archive.mma_bytes();
    if mma_raw.is_empty() {
        return Ok(None);
    }
    let (mp_val, _consumed) = msgpack::decode(mma_raw)?;
    let Some(ext_mp) = mp_val.get(XYLO_EXT_MMA_KEY) else {
        return Ok(None);
    };
    let ext_json = ext_mp.to_json();
    let ext: XyloExt = serde_json::from_value(ext_json)?;
    Ok(Some(ext))
}

/// Parse an `.n40` byte slice via `npu40-n40` and extract `@MMA["xylo_ext"]`.
pub fn extract_xylo_ext_from_bytes(raw: &[u8]) -> Result<Option<XyloExt>> {
    let archive = N40Archive::parse(raw)?;
    extract_xylo_ext_from_archive(&archive)
}

/// Memory-map an `.n40` file via `npu40-n40` and extract `@MMA["xylo_ext"]`.
pub fn extract_xylo_ext_from_file<P: AsRef<Path>>(path: P) -> Result<Option<XyloExt>> {
    let file = N40File::open(path)?;
    let archive = file.parse()?;
    extract_xylo_ext_from_archive(&archive)
}
