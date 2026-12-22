// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Readers for model pack files.

use crate::{Error, Result};
use dx_uapi::MappedFile;
use std::path::Path;

pub(crate) fn invalid(path: &Path) -> Error {
    Error::runtime(format!("invalid data in {}", path.display()))
}

/// Exactly `count` finite little-endian f32 values.
pub(crate) fn floats(path: &Path, count: usize) -> Result<Vec<f32>> {
    floats_checked(path, count, |_| Ok(()))
}

/// [`floats`], running `check` on the raw file bytes before decoding.
pub(crate) fn floats_checked(path: &Path, count: usize, check: impl FnOnce(&[u8]) -> Result<()>) -> Result<Vec<f32>> {
    let need = count
        .checked_mul(4)
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| Error::invalid("float table byte size overflow"))?;
    let meta = std::fs::metadata(path).map_err(|_| invalid(path))?;
    if meta.len() != need as u64 {
        return Err(invalid(path));
    }
    let bytes = std::fs::read(path).map_err(|_| invalid(path))?;
    if bytes.len() != need {
        return Err(invalid(path));
    }
    check(&bytes)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Error::runtime(format!("failed to allocate float table ({need} B)")))?;
    for &c in bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(c);
        if !v.is_finite() {
            return Err(invalid(path));
        }
        values.push(v);
    }
    Ok(values)
}

/// [`floats`] that must also be strictly positive.
pub(crate) fn positive(path: &Path, count: usize) -> Result<Vec<f32>> {
    positive_checked(path, count, |_| Ok(()))
}

/// [`positive`], running `check` on the raw file bytes before decoding.
pub(crate) fn positive_checked(path: &Path, count: usize, check: impl FnOnce(&[u8]) -> Result<()>) -> Result<Vec<f32>> {
    let values = floats_checked(path, count, check)?;
    if values.iter().any(|&v| v <= 0.0) {
        return Err(invalid(path));
    }
    Ok(values)
}

/// Memory-mapped table of 16-bit values (`rows` x `width`).
#[derive(Debug)]
pub(crate) struct Table16 {
    map: MappedFile,
    pub width: usize,
}

impl Table16 {
    pub fn open(path: &Path, rows: usize, width: usize) -> Result<Self> {
        let bytes = rows
            .checked_mul(width)
            .and_then(|n| n.checked_mul(2))
            .filter(|&b| b <= isize::MAX as usize)
            .ok_or_else(|| Error::invalid("embedding table byte size overflow"))?;
        let map = MappedFile::open(path, bytes).map_err(|_| invalid(path))?;
        if map.as_bytes().as_ptr().align_offset(2) != 0 {
            return Err(invalid(path));
        }
        Ok(Self { map, width })
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.map.as_bytes()
    }

    pub fn row(&self, index: usize) -> &[u16] {
        &self.all()[index * self.width..(index + 1) * self.width]
    }

    /// Every row, back to back.
    pub fn all(&self) -> &[u16] {
        bytemuck::cast_slice(self.map.as_bytes())
    }

    pub fn rows(&self) -> usize {
        self.all().len() / self.width.max(1)
    }
}

/// Memory-mapped f32 values.
#[derive(Debug)]
pub(crate) struct MappedFloats {
    map: MappedFile,
}

impl MappedFloats {
    pub fn open(path: &Path, count: usize) -> Result<Self> {
        let bytes = count
            .checked_mul(4)
            .filter(|&b| b <= isize::MAX as usize)
            .ok_or_else(|| Error::invalid("mapped float table byte size overflow"))?;
        let map = MappedFile::open(path, bytes).map_err(|_| invalid(path))?;
        Ok(Self { map })
    }

    pub fn values(&self) -> &[f32] {
        bytemuck::cast_slice(self.map.as_bytes())
    }
}

/// Whitespace-separated tokens of a small text file.
pub(crate) fn words(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path).map_err(|_| invalid(path))?;
    Ok(text.split_whitespace().map(str::to_owned).collect())
}
