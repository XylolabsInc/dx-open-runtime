// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Zero-copy `mmap` reader and integrity verifier for `.dxpack` (`DXPK` v1) archives.

use crate::format::{Compression, DxPackHeader, PAGE_ALIGN, TOC_ENTRY_SIZE, TocEntry, decompress_bytes, sha256_bytes};
use crate::schema::{DXPACK_MANIFEST_VERSION, DxPackManifest, HostDType};
use crate::{Error, Result};
use std::borrow::Cow;
use std::collections::{BTreeMap, btree_map::Entry};
use std::ops::Range;
use std::path::Path;

fn checked_range(offset: u64, len: u64, limit: usize) -> Option<Range<usize>> {
    let start = usize::try_from(offset).ok()?;
    let end = usize::try_from(offset.checked_add(len)?).ok()?;
    (end <= limit).then_some(start..end)
}

#[derive(Debug)]
enum ArchiveBacking {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    Mapped(dx_uapi::MappedFile),
    Owned(Vec<u8>),
}

impl ArchiveBacking {
    fn as_bytes(&self) -> &[u8] {
        match self {
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Self::Mapped(m) => m.as_bytes(),
            Self::Owned(v) => v.as_slice(),
        }
    }

    fn is_mmap(&self) -> bool {
        match self {
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Self::Mapped(_) => true,
            Self::Owned(_) => false,
        }
    }
}

/// Summary returned by [`DxPackArchive::verify`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyReport {
    pub ok: bool,
    pub sections_checked: usize,
    pub sha256_verified: bool,
    pub issues: Vec<String>,
}

/// Zero-copy `mmap`-backed reader for unified `.dxpack` (`DXPK` v1) bundles.
///
/// On 64-bit Linux, [`DxPackArchive::open`] maps the file read-only through `dx-uapi::MappedFile`
/// with zero `unsafe` code in `dx-pack`, yielding direct `Cow::Borrowed` slices into 4 KiB-aligned
/// uncompressed sections and transparent decompression for LZ4/Zstd sections.
#[derive(Debug)]
pub struct DxPackArchive {
    backing: ArchiveBacking,
    header: DxPackHeader,
    toc: Vec<TocEntry>,
    manifest: DxPackManifest,
}

impl DxPackArchive {
    /// Open a `.dxpack` bundle from disk (zero-copy `mmap` on 64-bit Linux).
    pub fn open(path: &Path) -> Result<Self> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            let meta = std::fs::metadata(path).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
            let len = usize::try_from(meta.len()).map_err(|_| Error::format("bundle file exceeds address space"))?;
            let mapped =
                dx_uapi::MappedFile::open(path, len).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
            Self::from_backing(ArchiveBacking::Mapped(mapped))
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let bytes = std::fs::read(path).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
            Self::from_backing(ArchiveBacking::Owned(bytes))
        }
    }

    /// Open a `.dxpack` bundle from an in-memory byte vector.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_backing(ArchiveBacking::Owned(bytes))
    }

    fn from_backing(backing: ArchiveBacking) -> Result<Self> {
        let raw = backing.as_bytes();
        let header = DxPackHeader::decode(raw)?;
        if header.total_size != raw.len() as u64 {
            return Err(Error::format(format!(
                "DXPK total_size {} does not match file length {}",
                header.total_size,
                raw.len()
            )));
        }
        let toc_bytes = u64::from(header.toc_count)
            .checked_mul(TOC_ENTRY_SIZE as u64)
            .ok_or_else(|| Error::format("TOC size overflow"))?;
        let toc_end = header
            .toc_offset
            .checked_add(toc_bytes)
            .filter(|&e| e <= raw.len() as u64)
            .ok_or_else(|| Error::format("TOC extends past end of file"))?;
        let toc_slice = &raw[header.toc_offset as usize..toc_end as usize];
        let toc_crc = crc32fast::hash(toc_slice);
        if toc_crc != header.toc_crc32 {
            return Err(Error::checksum(format!(
                "TOC CRC-32 mismatch: stored {:#010x}, computed {toc_crc:#010x}",
                header.toc_crc32
            )));
        }
        let mut toc = Vec::with_capacity(header.toc_count as usize);
        for i in 0..header.toc_count as usize {
            let entry = TocEntry::decode(&toc_slice[i * TOC_ENTRY_SIZE..(i + 1) * TOC_ENTRY_SIZE])?;
            if entry.section_id != i as u32 {
                return Err(Error::format(format!("TOC entry {i} has mismatched section_id {}", entry.section_id)));
            }
            toc.push(entry);
        }

        let m_end = header
            .manifest_offset
            .checked_add(header.manifest_size)
            .filter(|&e| e <= raw.len() as u64)
            .ok_or_else(|| Error::format("manifest extends past end of file"))?;
        let m_slice = &raw[header.manifest_offset as usize..m_end as usize];
        let m_crc = crc32fast::hash(m_slice);
        if m_crc != header.manifest_crc32 {
            return Err(Error::checksum(format!(
                "manifest CRC-32 mismatch: stored {:#010x}, computed {m_crc:#010x}",
                header.manifest_crc32
            )));
        }
        let manifest: DxPackManifest =
            serde_json::from_slice(m_slice).map_err(|e| Error::format(format!("manifest JSON: {e}")))?;
        if manifest.format_version != DXPACK_MANIFEST_VERSION {
            return Err(Error::format(format!("unsupported manifest format_version {}", manifest.format_version)));
        }
        Ok(Self { backing, header, toc, manifest })
    }

    pub fn is_mmap(&self) -> bool {
        self.backing.is_mmap()
    }

    pub fn header(&self) -> &DxPackHeader {
        &self.header
    }

    pub fn toc(&self) -> &[TocEntry] {
        &self.toc
    }

    pub fn manifest(&self) -> &DxPackManifest {
        &self.manifest
    }

    /// Borrow stored section bytes directly from the underlying mapping (zero-copy).
    pub fn raw_section_bytes(&self, section_id: u32) -> Result<&[u8]> {
        let entry = self
            .toc
            .get(section_id as usize)
            .ok_or_else(|| Error::format(format!("unknown section_id {section_id}")))?;
        let start = usize::try_from(entry.file_offset).map_err(|_| Error::format("section offset overflow"))?;
        let len = usize::try_from(entry.stored_size).map_err(|_| Error::format("section size overflow"))?;
        let raw = self.backing.as_bytes();
        let end = start
            .checked_add(len)
            .filter(|&e| e <= raw.len())
            .ok_or_else(|| Error::format(format!("section {section_id} exceeds archive length")))?;
        Ok(&raw[start..end])
    }

    /// Read logical section bytes: zero-copy `Cow::Borrowed` when uncompressed, or transparently
    /// decompressed for LZ4/Zstd. Verifies CRC-32 on every read.
    pub fn section_bytes(&self, section_id: u32) -> Result<Cow<'_, [u8]>> {
        let entry = self
            .toc
            .get(section_id as usize)
            .ok_or_else(|| Error::format(format!("unknown section_id {section_id}")))?;
        let stored = self.raw_section_bytes(section_id)?;
        let stored_crc = crc32fast::hash(stored);
        if stored_crc != entry.stored_crc32 {
            return Err(Error::checksum(format!(
                "section {section_id} stored CRC-32 mismatch: stored {:#010x}, computed {stored_crc:#010x}",
                entry.stored_crc32
            )));
        }
        if entry.compression == Compression::None {
            if stored.len() as u64 != entry.uncompressed_size {
                return Err(Error::format(format!("section {section_id} size mismatch")));
            }
            return Ok(Cow::Borrowed(stored));
        }
        let uncomp_len =
            usize::try_from(entry.uncompressed_size).map_err(|_| Error::format("uncompressed size overflow"))?;
        let out = decompress_bytes(stored, entry.compression, uncomp_len)?;
        let uncomp_crc = crc32fast::hash(&out);
        if uncomp_crc != entry.uncompressed_crc32 {
            return Err(Error::checksum(format!(
                "section {section_id} uncompressed CRC-32 mismatch: stored {:#010x}, computed {uncomp_crc:#010x}",
                entry.uncompressed_crc32
            )));
        }
        Ok(Cow::Owned(out))
    }

    /// Verify 4 KiB alignments, CRC-32 checksums, optional SHA-256 digests, and manifest indices.
    pub fn verify(&self, verify_sha256: bool) -> VerifyReport {
        let mut issues = Vec::new();
        if !self.header.manifest_offset.is_multiple_of(PAGE_ALIGN) {
            issues.push(format!("manifest_offset {} not 4 KiB aligned", self.header.manifest_offset));
        }
        if !self.header.payload_offset.is_multiple_of(PAGE_ALIGN) {
            issues.push(format!("payload_offset {} not 4 KiB aligned", self.header.payload_offset));
        }
        let mut prev_end = self.header.payload_offset;
        for entry in &self.toc {
            if !entry.file_offset.is_multiple_of(PAGE_ALIGN) {
                issues.push(format!("section {} not 4 KiB aligned", entry.section_id));
            }
            if entry.file_offset < prev_end {
                issues.push(format!("section {} overlaps previous section", entry.section_id));
            }
            prev_end = entry.file_offset.saturating_add(entry.stored_size);
            match self.section_bytes(entry.section_id) {
                Ok(data) => {
                    if verify_sha256 && sha256_bytes(&data) != entry.sha256 {
                        issues.push(format!("section {} SHA-256 mismatch", entry.section_id));
                    }
                }
                Err(e) => issues.push(format!("section {}: {e}", entry.section_id)),
            }
        }
        VerifyReport { ok: issues.is_empty(), sections_checked: self.toc.len(), sha256_verified: verify_sha256, issues }
    }

    /// Borrow or decompress a host tensor by name.
    pub fn host_tensor_bytes(&self, name: &str) -> Result<Cow<'_, [u8]>> {
        let entry = self
            .manifest
            .host_tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| Error::invalid(format!("host tensor '{name}' not found")))?;
        let sec = self.section_bytes(entry.section_id)?;
        let range = checked_range(entry.offset_in_section, entry.byte_len, sec.len())
            .ok_or_else(|| Error::format(format!("host tensor '{name}' exceeds section bounds")))?;
        match sec {
            Cow::Borrowed(b) => Ok(Cow::Borrowed(&b[range])),
            Cow::Owned(v) => Ok(Cow::Owned(v[range].to_vec())),
        }
    }

    /// Read a numeric host tensor (`F32`, `BF16`, or `F16`) as `Vec<f32>`.
    pub fn host_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let entry = self
            .manifest
            .host_tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| Error::invalid(format!("host tensor '{name}' not found")))?;
        let raw = self.host_tensor_bytes(name)?;
        match entry.dtype {
            HostDType::F32 => {
                if !raw.len().is_multiple_of(4) {
                    return Err(Error::format(format!("host tensor '{name}' byte len not multiple of 4")));
                }
                Ok(raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
            }
            HostDType::Bf16 => {
                if !raw.len().is_multiple_of(2) {
                    return Err(Error::format(format!("host tensor '{name}' byte len not multiple of 2")));
                }
                Ok(raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
                    .collect())
            }
            HostDType::F16 => {
                if !raw.len().is_multiple_of(2) {
                    return Err(Error::format(format!("host tensor '{name}' byte len not multiple of 2")));
                }
                Ok(raw.as_chunks::<2>().0.iter().map(|&c| f16_to_f32(u16::from_le_bytes(c))).collect())
            }
            other => Err(Error::invalid(format!("host tensor '{name}' dtype {other:?} cannot convert to f32"))),
        }
    }

    /// Read the command stream (`rmap`) of a bundled graph by name.
    pub fn graph_rmap_bytes(&self, graph_name: &str) -> Result<Cow<'_, [u8]>> {
        let g = self
            .manifest
            .graphs
            .iter()
            .find(|g| g.name == graph_name)
            .ok_or_else(|| Error::invalid(format!("graph '{graph_name}' not found")))?;
        self.section_bytes(g.rmap_section_id)
    }

    /// Reconstruct the exact packed weight blob for a bundled graph from its shared weight pool.
    pub fn graph_weight_bytes(&self, graph_name: &str) -> Result<Vec<u8>> {
        let g = self
            .manifest
            .graphs
            .iter()
            .find(|g| g.name == graph_name)
            .ok_or_else(|| Error::invalid(format!("graph '{graph_name}' not found")))?;
        if g.weight_bytes == 0 {
            if g.weight_refs.iter().any(|r| r.byte_len != 0 || r.graph_weight_offset != 0) {
                return Err(Error::format(format!("graph '{graph_name}' has slices outside its empty weights")));
            }
            return Ok(Vec::new());
        }
        let total = g.weight_bytes as usize;
        let mut refs: Vec<_> = g.weight_refs.iter().collect();
        refs.sort_unstable_by_key(|r| r.graph_weight_offset);
        let mut pools = BTreeMap::new();
        let mut pieces = Vec::with_capacity(refs.len());
        let mut cursor = 0;
        let out_of_bounds = || Error::format(format!("graph '{graph_name}' weight slice out of bounds"));
        for r in refs {
            let dst = checked_range(r.graph_weight_offset, r.byte_len, total).ok_or_else(out_of_bounds)?;
            if dst.is_empty() {
                continue;
            }
            if dst.start != cursor {
                return Err(Error::format(format!(
                    "graph '{graph_name}' weight slices overlap or leave a gap at byte {cursor}"
                )));
            }
            let pool_bytes = match pools.entry(r.pool_id) {
                Entry::Occupied(e) => e.into_mut(),
                Entry::Vacant(e) => {
                    let pool = self
                        .manifest
                        .weight_pools
                        .iter()
                        .find(|p| p.pool_id == r.pool_id)
                        .ok_or_else(|| Error::format(format!("missing weight pool {}", r.pool_id)))?;
                    e.insert(self.section_bytes(pool.section_id)?)
                }
            };
            let src = checked_range(r.pool_offset, r.byte_len, pool_bytes.len()).ok_or_else(out_of_bounds)?;
            pieces.push((r.pool_id, src));
            cursor = dst.end;
        }
        if cursor != total {
            return Err(Error::format(format!("graph '{graph_name}' weight bytes {cursor} != {total}")));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(total).map_err(|e| Error::runtime(format!("graph '{graph_name}' weights: {e}")))?;
        for (id, range) in pieces {
            out.extend_from_slice(&pools[&id][range]);
        }
        Ok(out)
    }

    pub fn tokenizer_bytes(&self) -> Result<Option<Cow<'_, [u8]>>> {
        self.manifest.tokenizer_section_id.map(|id| self.section_bytes(id)).transpose()
    }

    pub fn chat_template_bytes(&self) -> Result<Option<Cow<'_, [u8]>>> {
        self.manifest.chat_template_section_id.map(|id| self.section_bytes(id)).transpose()
    }
}

/// IEEE 754 binary16 -> binary32 conversion.
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((f & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}
