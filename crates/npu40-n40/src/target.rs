// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use crate::{N40_MAGIC, N40Error, Result};

/// Known N40 identities. A matching ID is a prerequisite for execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArtifactTarget {
    Npu40Rb,
    Npu40uRbUsb,
}

impl ArtifactTarget {
    pub const PREFIX_BYTES: usize = 12;

    pub const fn from_wire(wire_id: u32) -> Option<Self> {
        match wire_id {
            3 => Some(Self::Npu40Rb),
            7 => Some(Self::Npu40uRbUsb),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Npu40Rb => "npu40-rb",
            Self::Npu40uRbUsb => "npu40u-rb-usb",
        }
    }

    pub fn require(self, wire_id: u32, version: u16) -> Result<()> {
        if !matches!(version, 7 | 8) {
            return Err(N40Error::UnsupportedVersion(version));
        }
        if Self::from_wire(wire_id) != Some(self) {
            return Err(N40Error::InvalidFormat(format!(
                "target mismatch: {} cannot execute wire ID {wire_id}",
                self.name()
            )));
        }
        Ok(())
    }

    pub fn require_prefix(self, raw: &[u8]) -> Result<()> {
        let bytes = raw
            .get(..Self::PREFIX_BYTES)
            .ok_or_else(|| N40Error::InvalidFormat("truncated executable N40 header".into()))?;
        let magic = bytes[..4].try_into().unwrap();
        if magic != N40_MAGIC {
            return Err(N40Error::InvalidMagic(magic));
        }
        self.require(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            u16::from_le_bytes(bytes[6..8].try_into().unwrap()),
        )
    }
}
