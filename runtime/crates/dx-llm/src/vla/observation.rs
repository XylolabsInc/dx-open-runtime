// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::pack::file_error;
use crate::{Error, Result};
use std::path::Path;

/// One RGB camera frame. Pixels are row-major HWC.
#[derive(Clone, Debug)]
pub struct Image {
    pub height: usize,
    pub width: usize,
    pub pixels: Vec<u8>,
}

impl Image {
    pub(super) fn size(&self) -> Option<usize> {
        image_bytes(self.height, self.width)
    }
}

fn image_bytes(height: usize, width: usize) -> Option<usize> {
    (height > 0 && width > 0).then_some(())?;
    height.checked_mul(width)?.checked_mul(3)
}

/// Policy inputs for one observation. Masked cameras and prompt padding are omitted.
#[derive(Clone, Debug)]
pub struct Observation {
    pub cameras: Vec<Image>,
    pub tokens: Vec<u32>,
    pub state: Vec<f32>,
    /// Optional fixed noise, row-major with the model's padded action dimension.
    pub noise: Option<Vec<f32>>,
}

impl Observation {
    /// Read a `DXVLAOB1` file and return its content fingerprint with the decoded input.
    pub fn open(path: &Path) -> Result<(Self, u64)> {
        let bytes = std::fs::read(path).map_err(|e| file_error(path, &e))?;
        let obs = Self::decode(&bytes).map_err(|e| Error::invalid(format!("{}: {e}", path.display())))?;
        Ok((obs, fingerprint(bytes.iter().copied())))
    }

    pub fn decode(mut bytes: &[u8]) -> Result<Self> {
        let bad = || Error::invalid("invalid or incomplete VLA observation");
        let mut take = |n| -> Result<&[u8]> {
            let (data, rest) = bytes.split_at_checked(n).ok_or_else(bad)?;
            bytes = rest;
            Ok(data)
        };
        if take(8)? != b"DXVLAOB1" {
            return Err(bad());
        }
        let header = ints(take(16)?);
        let [cameras, tokens, state, noise] = header.as_slice() else { unreachable!() };
        // Packs also enforce tighter model-specific limits.
        if !(1..=16).contains(cameras) || *tokens > 1024 || *state > 256 || *noise as usize > 256 * super::CHUNK_ROWS {
            return Err(bad());
        }
        let mut images = Vec::with_capacity(*cameras as usize);
        for _ in 0..*cameras {
            let shape = take(8)?;
            let height = u32::from_le_bytes(shape[..4].try_into().unwrap()) as usize;
            let width = u32::from_le_bytes(shape[4..].try_into().unwrap()) as usize;
            let pixels = take(image_bytes(height, width).ok_or_else(bad)?)?.to_vec();
            images.push(Image { height, width, pixels });
        }
        let tokens = ints(take(*tokens as usize * 4)?);
        let state = float_bytes(take(*state as usize * 4)?)?;
        let noise = (*noise != 0).then(|| float_bytes(take(*noise as usize * 4)?)).transpose()?;
        if !bytes.is_empty() {
            return Err(bad());
        }
        Ok(Self { cameras: images, tokens, state, noise })
    }
}

fn ints(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

pub(super) fn float_bytes(bytes: &[u8]) -> Result<Vec<f32>> {
    let (words, tail) = bytes.as_chunks::<4>();
    let values: Vec<f32> = words.iter().map(|b| f32::from_le_bytes(*b)).collect();
    if !tail.is_empty() || values.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("expected finite little-endian f32 values"));
    }
    Ok(values)
}

/// FNV-1a for matching cases across independent exporters and runtime invocations.
pub(super) fn fingerprint(bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}
