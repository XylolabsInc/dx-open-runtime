// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Read optional `xylo_ext` JSON extensions from standard `.dxnn` v9 containers.

use crate::schema::{XYLO_EXT_VERSION, XyloExt};
use crate::{Error, Result};
use dxnn::{Container, Json};
use std::path::Path;

/// Read the optional `xylo_ext` section from an opened [`dxnn::Container`].
///
/// Works on standard `.dxnn` v9 files without interfering with [`dxnn::parse`].
pub fn read_xylo_ext(file: &mut Container) -> Result<Option<XyloExt>> {
    let (header, text) = file.header_with_text().map_err(|e| Error::format(e.to_string()))?;
    xylo_ext_from_header(file, &header, &text)
}

/// [`read_xylo_ext`] for a header already read with [`Container::header_with_text`].
pub(crate) fn xylo_ext_from_header(file: &mut Container, header: &Json, text: &str) -> Result<Option<XyloExt>> {
    let data = header.get("data").map_err(|e| Error::format(e.to_string()))?;
    let entry = data.field("xylo_ext");
    if entry.is_null() {
        return Ok(None);
    }

    // Canonical form: DXNN v9 "str" section descriptor {"type":"str","offset":..,"size":..}.
    if entry.get("type").is_ok() && entry.get("offset").is_ok() && entry.get("size").is_ok() {
        let blob = file.section(entry, "str").map_err(|e| Error::format(e.to_string()))?;
        let mut raw = vec![0u8; blob.size as usize];
        file.read(blob, &mut raw).map_err(|e| Error::format(e.to_string()))?;
        let ext: XyloExt = serde_json::from_slice(&raw).map_err(|e| Error::format(format!("xylo_ext JSON: {e}")))?;
        if ext.version == 0 || ext.version > XYLO_EXT_VERSION {
            return Err(Error::format(format!("unsupported xylo_ext version {}", ext.version)));
        }
        return Ok(Some(ext));
    }

    // Fallback: inline JSON object under header.data.xylo_ext.
    #[derive(serde::Deserialize)]
    struct Header {
        data: Data,
    }

    #[derive(serde::Deserialize)]
    struct Data {
        xylo_ext: XyloExt,
    }

    let ext = serde_json::from_str::<Header>(text)
        .map_err(|e| Error::format(format!("inline xylo_ext JSON: {e}")))?
        .data
        .xylo_ext;
    if ext.version == 0 || ext.version > XYLO_EXT_VERSION {
        return Err(Error::format(format!("unsupported xylo_ext version {}", ext.version)));
    }
    Ok(Some(ext))
}

/// Open a `.dxnn` v9 file and read its optional `xylo_ext` section.
pub fn read_xylo_ext_path(path: &Path) -> Result<Option<XyloExt>> {
    let mut container = Container::open(path).map_err(|e| Error::io(e.to_string()))?;
    read_xylo_ext(&mut container)
}
