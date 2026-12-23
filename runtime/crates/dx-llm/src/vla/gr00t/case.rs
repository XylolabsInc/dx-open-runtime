// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! GR00T observation files.
//!
//! `DXG17OB1`, little-endian: u32 image side, normalized CHW pixels [3, side, side] (f32), u32
//! token count and u32 tokens, u32 state width and f32 state, u32 embodiment, u32 noise count and
//! f32 noise. In `DXG17OB2` the images come as a u32 count, u32 patch rows and columns of each, and
//! the f32 patch rows of all, as Qwen3-VL's processor returns them.

use super::super::observation::{fingerprint, float_bytes};
use super::super::pack::file_error;
use super::{Gr00t, Gr00tObservation};
use crate::{Error, Result};
use std::path::Path;

struct Cursor<'a>(&'a [u8]);

impl<'a> Cursor<'a> {
    fn words(&mut self, n: usize) -> Option<&'a [u8]> {
        let (data, rest) = self.0.split_at_checked(n.checked_mul(4)?)?;
        self.0 = rest;
        Some(data)
    }

    fn u32s(&mut self, n: usize) -> Option<Vec<u32>> {
        Some(self.words(n)?.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect())
    }

    fn f32s(&mut self, n: usize) -> Option<Vec<f32>> {
        float_bytes(self.words(n)?).ok()
    }

    fn count(&mut self) -> Option<usize> {
        Some(self.u32s(1)?[0] as usize)
    }
}

impl Gr00t {
    /// Read a `DXG17OB1` or `DXG17OB2` file and return its content fingerprint with the decoded
    /// input. [`Self::infer`] checks the values against the pack.
    pub fn observation(&self, path: &Path) -> Result<(Gr00tObservation, u64)> {
        let bytes = std::fs::read(path).map_err(|e| file_error(path, &e))?;
        let obs = self.decode(&bytes).ok_or_else(|| {
            Error::invalid(format!("{}: invalid or incomplete DXG17OB1 or DXG17OB2 observation", path.display()))
        })?;
        Ok((obs, fingerprint(bytes.iter().copied())))
    }

    pub(super) fn decode(&self, bytes: &[u8]) -> Option<Gr00tObservation> {
        let (magic, rest) = bytes.split_at_checked(8)?;
        let mut c = Cursor(rest);
        let (patches, grids) = match magic {
            b"DXG17OB1" => {
                let side = c.count()?;
                let pixels = c.f32s(side.checked_mul(side)?.checked_mul(3)?)?;
                let (patches, grid) = self.patches(&pixels, [side; 2]).ok()?;
                (patches, vec![grid])
            }
            b"DXG17OB2" => {
                let n = c.count()?;
                let sizes = c.u32s(n.checked_mul(2)?)?;
                let grids: Vec<_> = sizes.as_chunks::<2>().0.iter().map(|g| g.map(|s| s as usize)).collect();
                let rows = grids.iter().try_fold(0usize, |sum, g| sum.checked_add(g[0].checked_mul(g[1])?))?;
                (c.f32s(rows.checked_mul(self.patch_features())?)?, grids)
            }
            _ => return None,
        };
        let n = c.count()?;
        let tokens = c.u32s(n)?;
        let n = c.count()?;
        let state = c.f32s(n)?;
        let embodiment = c.u32s(1)?[0];
        let n = c.count()?;
        let noise = if n > 0 { Some(c.f32s(n)?) } else { None };
        c.0.is_empty().then_some(Gr00tObservation { patches, grids, tokens, state, embodiment, noise })
    }
}
