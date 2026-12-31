// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Zero-copy `mmap` reader and integrity verifier for `.dxpack` (`DXPK` v1) and XyloQ 1.0 archives.

use crate::format::{
    Compression, DXPK_VERSION, DxPackHeader, FLAG_HAS_SHA256, FLAG_HAS_SHARED_WEIGHT_POOL, PAGE_ALIGN, SectionKind,
    TOC_ENTRY_SIZE, TOC_FLAG_PAGE_ALIGNED, TocEntry, decompress_bytes, sha256_bytes,
};
use crate::schema::{DXPACK_MANIFEST_VERSION, DxPackManifest, HostDType};
use crate::xyloq_layout::{MAX_MANIFEST_BYTES, XYLOQ_MAGIC, has_xyloq_magic, parse_extra_metadata};
use crate::{Error, Result};
use std::borrow::Cow;
use std::collections::{BTreeMap, btree_map::Entry};
use std::fmt;
use std::io::Read;
use std::ops::Range;
use std::path::Path;

fn checked_range(offset: u64, len: u64, limit: usize) -> Option<Range<usize>> {
    let start = usize::try_from(offset).ok()?;
    let end = usize::try_from(offset.checked_add(len)?).ok()?;
    (end <= limit).then_some(start..end)
}

fn map_xyloq_err(err: xyloq::Error) -> Error {
    match err {
        xyloq::Error::Invalid(msg) => {
            if msg.contains("digest") || msg.contains("padding") {
                Error::checksum(format!("xyloq: {msg}"))
            } else {
                Error::format(format!("xyloq: {msg}"))
            }
        }
        xyloq::Error::Unsupported(msg) => Error::format(format!("xyloq unsupported: {msg}")),
        xyloq::Error::Policy(msg) => Error::invalid(format!("xyloq policy: {msg}")),
        xyloq::Error::Limit(msg) => Error::runtime(format!("xyloq limit: {msg}")),
        xyloq::Error::Io(e) => Error::io(format!("xyloq io: {e}")),
    }
}

fn file_has_xyloq_magic(path: &Path) -> Result<bool> {
    let mut file = std::fs::File::open(path).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
    let mut magic = [0u8; XYLOQ_MAGIC.len()];
    let mut read = 0usize;
    while read < magic.len() {
        match file.read(&mut magic[read..]) {
            Ok(0) => return Ok(false),
            Ok(n) => read += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(Error::io(format!("{}: {e}", path.display()))),
        }
    }
    Ok(has_xyloq_magic(&magic))
}

#[derive(Clone, Debug)]
struct XyloqSection {
    row_name: Option<String>,
    byte_len: u64,
}

struct XyloqBacking {
    reader: xyloq::Reader,
    sections: Vec<XyloqSection>,
}

impl fmt::Debug for XyloqBacking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("XyloqBacking")
            .field("file_bytes", &self.reader.file_bytes())
            .field("rows", &self.reader.rows().len())
            .field("sections", &self.sections.len())
            .finish()
    }
}

impl XyloqBacking {
    fn section(&self, section_id: u32) -> Result<&XyloqSection> {
        self.sections
            .get(section_id as usize)
            .ok_or_else(|| Error::format(format!("unknown section_id {section_id}")))
    }

    fn read_section_range(&self, section_id: u32, offset: u64, dst: &mut [u8]) -> Result<()> {
        let sec = self.section(section_id)?;
        if offset.checked_add(dst.len() as u64).is_none_or(|e| e > sec.byte_len) {
            return Err(Error::format(format!("section {section_id} range exceeds section bounds")));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let row = sec
            .row_name
            .as_deref()
            .ok_or_else(|| Error::format(format!("section {section_id} missing backing XyloQ row")))?;
        self.reader.read_range(row, offset, dst).map_err(map_xyloq_err)
    }

    fn read_section_all(&self, section_id: u32) -> Result<Cow<'_, [u8]>> {
        let sec = self.section(section_id)?;
        if sec.byte_len == 0 {
            return Ok(Cow::Borrowed(&[]));
        }
        let len = usize::try_from(sec.byte_len)
            .map_err(|_| Error::format(format!("section {section_id} size exceeds address space")))?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|e| Error::runtime(format!("section {section_id} allocation ({len} B): {e}")))?;
        buf.resize(len, 0);
        self.read_section_range(section_id, 0, &mut buf)?;
        Ok(Cow::Owned(buf))
    }
}

#[derive(Debug)]
enum ArchiveBacking {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    Mapped(dx_uapi::MappedFile),
    Owned(Vec<u8>),
    Xyloq(Box<XyloqBacking>),
}

impl ArchiveBacking {
    fn as_native_bytes(&self) -> Option<&[u8]> {
        match self {
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Self::Mapped(m) => Some(m.as_bytes()),
            Self::Owned(v) => Some(v.as_slice()),
            Self::Xyloq(_) => None,
        }
    }

    fn is_mmap(&self) -> bool {
        match self {
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Self::Mapped(_) => true,
            Self::Owned(_) | Self::Xyloq(_) => false,
        }
    }

    fn as_xyloq(&self) -> Option<&XyloqBacking> {
        match self {
            Self::Xyloq(xq) => Some(xq),
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Self::Mapped(_) => None,
            Self::Owned(_) => None,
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

/// Reader for unified `.dxpack` (`DXPK` v1) and XyloQ 1.0 bundles.
///
/// Format detection uses the file's magic bytes rather than its filename extension.
/// On 64-bit Linux, native `.dxpack` files are mapped read-only through `dx-uapi::MappedFile`
/// with zero `unsafe` code in `dx-pack`, yielding direct `Cow::Borrowed` slices into 4 KiB-aligned
/// uncompressed sections. XyloQ 1.0 files are opened through [`xyloq::Reader`] and served via
/// block-verified positional ranged reads without copying the whole file into memory or creating
/// temporary files.
#[derive(Debug)]
pub struct DxPackArchive {
    backing: ArchiveBacking,
    header: DxPackHeader,
    toc: Vec<TocEntry>,
    manifest: DxPackManifest,
}

impl DxPackArchive {
    /// Open a `.dxpack` or `.xyloq` bundle from disk, detecting the container format by magic.
    pub fn open(path: &Path) -> Result<Self> {
        if file_has_xyloq_magic(path)? {
            return Self::open_xyloq(path);
        }
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            let meta = std::fs::metadata(path).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
            let len = usize::try_from(meta.len()).map_err(|_| Error::format("bundle file exceeds address space"))?;
            let mapped =
                dx_uapi::MappedFile::open(path, len).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
            Self::from_native_backing(ArchiveBacking::Mapped(mapped))
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let bytes = std::fs::read(path).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
            Self::from_native_backing(ArchiveBacking::Owned(bytes))
        }
    }

    /// Open a native `.dxpack` bundle from an in-memory byte vector.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        if has_xyloq_magic(&bytes) {
            return Err(Error::invalid("XyloQ archives must be opened from a file path via DxPackArchive::open"));
        }
        Self::from_native_backing(ArchiveBacking::Owned(bytes))
    }

    fn open_xyloq(path: &Path) -> Result<Self> {
        let reader = xyloq::Reader::open(path).map_err(map_xyloq_err)?;
        let meta = parse_extra_metadata(reader.manifest()).map_err(Error::format)?;

        let manifest_row = reader
            .row(&meta.manifest_row)
            .filter(|r| r.dtype == "blob")
            .ok_or_else(|| Error::format(format!("XyloQ archive missing blob row '{}'", meta.manifest_row)))?;
        if manifest_row.len > MAX_MANIFEST_BYTES {
            return Err(Error::format(format!(
                "XyloQ embedded manifest {} B exceeds limit {} B",
                manifest_row.len, MAX_MANIFEST_BYTES
            )));
        }
        let manifest_len = usize::try_from(manifest_row.len)
            .map_err(|_| Error::format("XyloQ embedded manifest size overflow"))?;
        let mut manifest_bytes = Vec::new();
        manifest_bytes
            .try_reserve_exact(manifest_len)
            .map_err(|e| Error::runtime(format!("XyloQ manifest allocation: {e}")))?;
        manifest_bytes.resize(manifest_len, 0);
        reader.read_range(&meta.manifest_row, 0, &mut manifest_bytes).map_err(map_xyloq_err)?;
        let manifest: DxPackManifest =
            serde_json::from_slice(&manifest_bytes).map_err(|e| Error::format(format!("manifest JSON: {e}")))?;
        if manifest.format_version != DXPACK_MANIFEST_VERSION {
            return Err(Error::format(format!("unsupported manifest format_version {}", manifest.format_version)));
        }

        let mut sections = Vec::with_capacity(meta.sections.len());
        let mut toc = Vec::with_capacity(meta.sections.len());
        for sec in meta.sections {
            let kind = SectionKind::from_u16(sec.kind_u16)?;
            let row_offset = if let Some(ref row_name) = sec.row_name {
                let row = reader
                    .row(row_name)
                    .ok_or_else(|| Error::format(format!("XyloQ archive missing section row '{row_name}'")))?;
                if row.len != sec.byte_len {
                    return Err(Error::format(format!(
                        "XyloQ row '{row_name}' length {} != declared {}",
                        row.len, sec.byte_len
                    )));
                }
                row.offset
            } else {
                0
            };
            toc.push(TocEntry {
                section_id: sec.section_id,
                kind,
                compression: Compression::None,
                flags: TOC_FLAG_PAGE_ALIGNED,
                file_offset: row_offset,
                stored_size: sec.byte_len,
                uncompressed_size: sec.byte_len,
                stored_crc32: 0,
                uncompressed_crc32: 0,
                sha256: [0u8; 32],
            });
            sections.push(XyloqSection { row_name: sec.row_name, byte_len: sec.byte_len });
        }

        let mut flags = FLAG_HAS_SHA256;
        if !manifest.weight_pools.is_empty() {
            flags |= FLAG_HAS_SHARED_WEIGHT_POOL;
        }
        let header = DxPackHeader {
            version: DXPK_VERSION,
            flags,
            manifest_offset: manifest_row.offset,
            manifest_size: manifest_row.len,
            manifest_crc32: crc32fast::hash(&manifest_bytes),
            toc_count: toc.len() as u32,
            toc_offset: 0,
            payload_offset: 0,
            total_size: reader.file_bytes(),
            header_crc32: 0,
            toc_crc32: 0,
        };

        Ok(Self { backing: ArchiveBacking::Xyloq(Box::new(XyloqBacking { reader, sections })), header, toc, manifest })
    }

    fn from_native_backing(backing: ArchiveBacking) -> Result<Self> {
        let raw = backing.as_native_bytes().ok_or_else(|| Error::format("expected native DXPK backing"))?;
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

    /// Returns `true` when this archive is backed by a XyloQ 1.0 file.
    pub fn is_xyloq(&self) -> bool {
        self.backing.as_xyloq().is_some()
    }

    /// Borrow the underlying [`xyloq::Reader`] when this archive is backed by a XyloQ 1.0 file.
    pub fn xyloq_reader(&self) -> Option<&xyloq::Reader> {
        self.backing.as_xyloq().map(|xq| &xq.reader)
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

    /// Borrow stored section bytes directly from a native DXPK mapping (zero-copy).
    ///
    /// Returns an error for XyloQ-backed archives; use [`Self::section_bytes`] instead.
    pub fn raw_section_bytes(&self, section_id: u32) -> Result<&[u8]> {
        let raw = self.backing.as_native_bytes().ok_or_else(|| {
            Error::invalid("raw_section_bytes is only available for native DXPK archives; use section_bytes")
        })?;
        let entry = self
            .toc
            .get(section_id as usize)
            .ok_or_else(|| Error::format(format!("unknown section_id {section_id}")))?;
        let start = usize::try_from(entry.file_offset).map_err(|_| Error::format("section offset overflow"))?;
        let len = usize::try_from(entry.stored_size).map_err(|_| Error::format("section size overflow"))?;
        let end = start
            .checked_add(len)
            .filter(|&e| e <= raw.len())
            .ok_or_else(|| Error::format(format!("section {section_id} exceeds archive length")))?;
        Ok(&raw[start..end])
    }

    /// Read logical section bytes: zero-copy `Cow::Borrowed` for uncompressed native DXPK,
    /// transparently decompressed for LZ4/Zstd, or block-verified via `xyloq::Reader` for XyloQ.
    pub fn section_bytes(&self, section_id: u32) -> Result<Cow<'_, [u8]>> {
        if let Some(xq) = self.backing.as_xyloq() {
            return xq.read_section_all(section_id);
        }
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

    /// Verify container integrity, checksums/block digests, and manifest section bounds.
    pub fn verify(&self, verify_sha256: bool) -> VerifyReport {
        if let Some(xq) = self.backing.as_xyloq() {
            let mut issues = Vec::new();
            if let Err(e) = xq.reader.verify() {
                issues.push(format!("xyloq verification failed: {e}"));
            }
            let num_sections = self.toc.len() as u32;
            for p in &self.manifest.weight_pools {
                if p.section_id >= num_sections {
                    issues.push(format!("weight pool {} references invalid section {}", p.pool_id, p.section_id));
                } else if self.toc[p.section_id as usize].uncompressed_size != p.total_bytes {
                    issues.push(format!(
                        "weight pool {} total_bytes {} != section size {}",
                        p.pool_id, p.total_bytes, self.toc[p.section_id as usize].uncompressed_size
                    ));
                }
            }
            for g in &self.manifest.graphs {
                if g.rmap_section_id >= num_sections {
                    issues.push(format!("graph '{}' invalid rmap_section_id {}", g.name, g.rmap_section_id));
                }
                if g.meta_section_id >= num_sections {
                    issues.push(format!("graph '{}' invalid meta_section_id {}", g.name, g.meta_section_id));
                }
            }
            for t in &self.manifest.host_tensors {
                if t.section_id >= num_sections {
                    issues.push(format!("host tensor '{}' invalid section_id {}", t.name, t.section_id));
                } else {
                    let sz = self.toc[t.section_id as usize].uncompressed_size;
                    if t.offset_in_section.checked_add(t.byte_len).is_none_or(|end| end > sz) {
                        issues.push(format!("host tensor '{}' exceeds section {} size", t.name, t.section_id));
                    }
                }
            }
            if let Some(id) = self.manifest.tokenizer_section_id
                && id >= num_sections
            {
                issues.push(format!("invalid tokenizer_section_id {id}"));
            }
            if let Some(id) = self.manifest.chat_template_section_id
                && id >= num_sections
            {
                issues.push(format!("invalid chat_template_section_id {id}"));
            }
            return VerifyReport { ok: issues.is_empty(), sections_checked: self.toc.len(), sha256_verified: true, issues };
        }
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

    /// Borrow, decompress, or ranged-read a host tensor by name.
    pub fn host_tensor_bytes(&self, name: &str) -> Result<Cow<'_, [u8]>> {
        let entry = self
            .manifest
            .host_tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| Error::invalid(format!("host tensor '{name}' not found")))?;
        if let Some(xq) = self.backing.as_xyloq() {
            let sec = xq.section(entry.section_id)?;
            if entry.offset_in_section.checked_add(entry.byte_len).is_none_or(|end| end > sec.byte_len) {
                return Err(Error::format(format!("host tensor '{name}' exceeds section bounds")));
            }
            if entry.byte_len == 0 {
                return Ok(Cow::Borrowed(&[]));
            }
            let len = usize::try_from(entry.byte_len)
                .map_err(|_| Error::format(format!("host tensor '{name}' size overflow")))?;
            let mut buf = Vec::new();
            buf.try_reserve_exact(len).map_err(|e| Error::runtime(format!("host tensor '{name}': {e}")))?;
            buf.resize(len, 0);
            xq.read_section_range(entry.section_id, entry.offset_in_section, &mut buf)?;
            return Ok(Cow::Owned(buf));
        }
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
        if let Some(xq) = self.backing.as_xyloq() {
            let mut pieces = Vec::with_capacity(refs.len());
            let mut cursor = 0usize;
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
                let pool = self
                    .manifest
                    .weight_pools
                    .iter()
                    .find(|p| p.pool_id == r.pool_id)
                    .ok_or_else(|| Error::format(format!("missing weight pool {}", r.pool_id)))?;
                let sec = xq.section(pool.section_id)?;
                if r.pool_offset.checked_add(r.byte_len).is_none_or(|end| end > sec.byte_len) {
                    return Err(out_of_bounds());
                }
                let end = dst.end;
                pieces.push((pool.section_id, r.pool_offset, dst));
                cursor = end;
            }
            if cursor != total {
                return Err(Error::format(format!("graph '{graph_name}' weight bytes {cursor} != {total}")));
            }
            let mut out = Vec::new();
            out.try_reserve_exact(total)
                .map_err(|e| Error::runtime(format!("graph '{graph_name}' weights: {e}")))?;
            out.resize(total, 0);
            for (section_id, pool_offset, dst) in pieces {
                xq.read_section_range(section_id, pool_offset, &mut out[dst])?;
            }
            return Ok(out);
        }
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
