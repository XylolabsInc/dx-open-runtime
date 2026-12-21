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
    let header = file.header().map_err(|e| Error::format(e.to_string()))?;
    xylo_ext_from_header(file, &header)
}

/// [`read_xylo_ext`] for a header the caller has already read with [`Container::header`].
pub(crate) fn xylo_ext_from_header(file: &mut Container, header: &Json) -> Result<Option<XyloExt>> {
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
    let val = json_to_serde(entry)?;
    let ext: XyloExt = serde_json::from_value(val).map_err(|e| Error::format(format!("inline xylo_ext JSON: {e}")))?;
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

fn json_to_serde(j: &Json) -> Result<serde_json::Value> {
    match j {
        Json::Null => Ok(serde_json::Value::Null),
        Json::Boolean => Ok(serde_json::Value::Bool(true)),
        Json::String(s) => Ok(serde_json::Value::String(s.clone())),
        Json::Number(n) => {
            if let Ok(u) = n.parse::<u64>() {
                Ok(serde_json::Value::Number(u.into()))
            } else if let Ok(i) = n.parse::<i64>() {
                Ok(serde_json::Value::Number(i.into()))
            } else {
                let f: f64 = n.parse().map_err(|_| Error::format(format!("invalid number {n}")))?;
                serde_json::Number::from_f64(f)
                    .map(serde_json::Value::Number)
                    .ok_or_else(|| Error::format(format!("non-finite number {n}")))
            }
        }
        Json::Array(items) => {
            Ok(serde_json::Value::Array(items.iter().map(json_to_serde).collect::<Result<Vec<_>>>()?))
        }
        Json::Object(map) => {
            let mut obj = serde_json::Map::new();
            for (k, v) in map {
                obj.insert(k.clone(), json_to_serde(v)?);
            }
            Ok(serde_json::Value::Object(obj))
        }
    }
}
