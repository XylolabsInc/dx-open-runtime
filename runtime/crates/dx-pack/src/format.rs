// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Binary wire codec for `.dxpack` (`DXPK` v1) headers, TOC entries, and decompression.

use crate::{Error, Result};
use sha2::{Digest, Sha256};

pub const DXPK_MAGIC: &[u8; 4] = b"DXPK";
pub const DXPK_VERSION: u16 = 1;
pub const HEADER_SIZE: usize = 64;
pub const TOC_ENTRY_SIZE: usize = 96;
pub const PAGE_ALIGN: u64 = 4096;

pub const FLAG_HAS_SHA256: u16 = 1 << 0;
pub const FLAG_HAS_COMPRESSION: u16 = 1 << 1;
pub const FLAG_HAS_SHARED_WEIGHT_POOL: u16 = 1 << 2;
pub const TOC_FLAG_PAGE_ALIGNED: u8 = 1 << 0;

pub const fn align_up(n: u64, align: u64) -> u64 {
    n.saturating_add(align - 1) & !(align - 1)
}

#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SectionKind {
    WeightPool = 1,
    GraphRmap = 2,
    GraphMeta = 3,
    HostTensor = 4,
    Tokenizer = 5,
    ChatTemplate = 6,
    XyloExt = 7,
    Custom = 8,
}

impl SectionKind {
    pub fn from_u16(v: u16) -> Result<Self> {
        match v {
            1 => Ok(Self::WeightPool),
            2 => Ok(Self::GraphRmap),
            3 => Ok(Self::GraphMeta),
            4 => Ok(Self::HostTensor),
            5 => Ok(Self::Tokenizer),
            6 => Ok(Self::ChatTemplate),
            7 => Ok(Self::XyloExt),
            8 => Ok(Self::Custom),
            _ => Err(Error::format(format!("unknown DXPK section kind {v}"))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::WeightPool => "weight_pool",
            Self::GraphRmap => "graph_rmap",
            Self::GraphMeta => "graph_meta",
            Self::HostTensor => "host_tensor",
            Self::Tokenizer => "tokenizer",
            Self::ChatTemplate => "chat_template",
            Self::XyloExt => "xylo_ext",
            Self::Custom => "custom",
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Compression {
    #[default]
    None = 0,
    Lz4 = 1,
    Zstd = 2,
}

impl Compression {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::Lz4),
            2 => Ok(Self::Zstd),
            _ => Err(Error::format(format!("unknown DXPK compression codec {v}"))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Lz4 => "lz4",
            Self::Zstd => "zstd",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DxPackHeader {
    pub version: u16,
    pub flags: u16,
    pub manifest_offset: u64,
    pub manifest_size: u64,
    pub manifest_crc32: u32,
    pub toc_count: u32,
    pub toc_offset: u64,
    pub payload_offset: u64,
    pub total_size: u64,
    pub header_crc32: u32,
    pub toc_crc32: u32,
}

impl DxPackHeader {
    pub fn decode(raw: &[u8]) -> Result<Self> {
        if raw.len() < HEADER_SIZE {
            return Err(Error::format("file shorter than 64-byte DXPK header"));
        }
        if &raw[0..4] != DXPK_MAGIC {
            return Err(Error::format("invalid DXPK magic"));
        }
        let u16_at = |o: usize| u16::from_le_bytes([raw[o], raw[o + 1]]);
        let u32_at = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        let u64_at = |o: usize| {
            u64::from_le_bytes([
                raw[o],
                raw[o + 1],
                raw[o + 2],
                raw[o + 3],
                raw[o + 4],
                raw[o + 5],
                raw[o + 6],
                raw[o + 7],
            ])
        };

        let version = u16_at(4);
        if version != DXPK_VERSION {
            return Err(Error::format(format!("unsupported DXPK version {version}")));
        }
        let header_crc32 = u32_at(56);
        let computed = crc32fast::hash(&raw[0..56]);
        if header_crc32 != computed {
            return Err(Error::checksum(format!(
                "header CRC-32 mismatch: stored {header_crc32:#010x}, computed {computed:#010x}"
            )));
        }
        Ok(Self {
            version,
            flags: u16_at(6),
            manifest_offset: u64_at(8),
            manifest_size: u64_at(16),
            manifest_crc32: u32_at(24),
            toc_count: u32_at(28),
            toc_offset: u64_at(32),
            payload_offset: u64_at(40),
            total_size: u64_at(48),
            header_crc32,
            toc_crc32: u32_at(60),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TocEntry {
    pub section_id: u32,
    pub kind: SectionKind,
    pub compression: Compression,
    pub flags: u8,
    pub file_offset: u64,
    pub stored_size: u64,
    pub uncompressed_size: u64,
    pub stored_crc32: u32,
    pub uncompressed_crc32: u32,
    pub sha256: [u8; 32],
}

impl TocEntry {
    pub fn decode(raw: &[u8]) -> Result<Self> {
        if raw.len() < TOC_ENTRY_SIZE {
            return Err(Error::format("truncated DXPK TOC entry"));
        }
        let u16_at = |o: usize| u16::from_le_bytes([raw[o], raw[o + 1]]);
        let u32_at = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
        let u64_at = |o: usize| {
            u64::from_le_bytes([
                raw[o],
                raw[o + 1],
                raw[o + 2],
                raw[o + 3],
                raw[o + 4],
                raw[o + 5],
                raw[o + 6],
                raw[o + 7],
            ])
        };

        if raw[72..96].iter().any(|&b| b != 0) {
            return Err(Error::format("non-zero reserved bytes in DXPK TOC entry"));
        }
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&raw[40..72]);
        Ok(Self {
            section_id: u32_at(0),
            kind: SectionKind::from_u16(u16_at(4))?,
            compression: Compression::from_u8(raw[6])?,
            flags: raw[7],
            file_offset: u64_at(8),
            stored_size: u64_at(16),
            uncompressed_size: u64_at(24),
            stored_crc32: u32_at(32),
            uncompressed_crc32: u32_at(36),
            sha256,
        })
    }
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    let out = h.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    arr
}

pub fn decompress_bytes(stored: &[u8], codec: Compression, uncompressed_size: usize) -> Result<Vec<u8>> {
    match codec {
        Compression::None => {
            if stored.len() != uncompressed_size {
                return Err(Error::format(format!(
                    "raw section size mismatch: {} vs {uncompressed_size}",
                    stored.len()
                )));
            }
            Ok(stored.to_vec())
        }
        Compression::Lz4 => {
            // An LZ4 block expands at most 255 times; a larger declared size is not allocated.
            if uncompressed_size > stored.len().saturating_mul(255) {
                return Err(Error::format(format!(
                    "lz4 size {uncompressed_size} is impossible for {} B",
                    stored.len()
                )));
            }
            let out = lz4_flex::block::decompress(stored, uncompressed_size)
                .map_err(|e| Error::format(format!("lz4 decompress: {e}")))?;
            if out.len() != uncompressed_size {
                return Err(Error::format(format!("lz4 size mismatch: {} vs {uncompressed_size}", out.len())));
            }
            Ok(out)
        }
        Compression::Zstd => {
            use std::io::Read;
            let decoder = ruzstd::decoding::StreamingDecoder::new(stored)
                .map_err(|e| Error::format(format!("zstd header: {e}")))?;
            // Stop one byte past the declared size; the size comes from the file.
            let mut out = Vec::new();
            decoder
                .take((uncompressed_size as u64).saturating_add(1))
                .read_to_end(&mut out)
                .map_err(|e| Error::format(format!("zstd decompress: {e}")))?;
            if out.len() != uncompressed_size {
                return Err(Error::format(format!("zstd size mismatch: {} vs {uncompressed_size}", out.len())));
            }
            Ok(out)
        }
    }
}
