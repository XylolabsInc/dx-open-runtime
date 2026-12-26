// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! DXNN v9 file container: a 32-byte preamble, a CRC-protected JSON header and a payload
//! of typed sections.

use crate::json::Json;
use crate::{Error, Result, require};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const MAX_HEADER_BYTES: u32 = 16 << 20;
const MAX_METADATA_BYTES: u32 = 4 << 20;

/// Reflected CRC-32 (polynomial 0xedb88320), as used for the header text.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb8_8320 } else { 0 };
        }
    }
    !crc
}

/// Absolute file extent of one payload section.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Blob {
    pub offset: u64,
    pub size: u32,
}

#[derive(Debug)]
pub struct Container {
    file: File,
    path: PathBuf,
    base: u64,
    length: u64,
}

impl Container {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|_| Error::new(format!("cannot open {}", path.display())))?;
        Ok(Self { file, path: path.to_owned(), base: 0, length: 0 })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Read a whole blob into `dst`, which must be exactly `blob.size` bytes.
    pub fn read(&mut self, blob: Blob, dst: &mut [u8]) -> Result<()> {
        require(dst.len() == blob.size as usize, "read size")?;
        let fail = |_| Error::new(format!("cannot read {}", self.path.display()));
        self.file.seek(SeekFrom::Start(blob.offset)).map_err(fail)?;
        self.file.read_exact(dst).map_err(|_| Error::new(format!("cannot read {}", self.path.display())))
    }

    fn text(&mut self, blob: Blob, limit: u32) -> Result<String> {
        require(blob.size > 0 && blob.size <= limit, "metadata size")?;
        let mut raw = vec![0u8; blob.size as usize];
        self.read(blob, &mut raw)?;
        String::from_utf8(raw).map_err(|_| Error::new("metadata encoding"))
    }

    /// Validate the preamble, header CRC, version, payload extent and target NPU.
    pub fn header(&mut self) -> Result<Json> {
        self.header_with_text().map(|(header, _)| header)
    }

    /// Validate the header and return its parsed fields together with the original JSON.
    pub fn header_with_text(&mut self) -> Result<(Json, String)> {
        let mut prefix = [0u8; 32];
        self.read(Blob { offset: 0, size: 32 }, &mut prefix)?;
        let word =
            |i: usize| u32::from_le_bytes([prefix[4 * i], prefix[4 * i + 1], prefix[4 * i + 2], prefix[4 * i + 3]]);
        require(&prefix[..4] == b"DXNN" && word(1) == 9 && word(3) == 0, "invalid preamble")?;
        let raw = self.text(Blob { offset: 32, size: word(2) }, MAX_HEADER_BYTES)?;
        require(crc32(raw.as_bytes()) == word(4), "header CRC mismatch")?;
        let j = Json::parse(&raw)?;
        self.base = u64::from(j.get("payload_offset")?.u32()?);
        self.length = u64::from(j.get("payload_size")?.u32()?);
        let size = self.file.metadata().map_err(|_| Error::new("cannot stat model"))?.len();
        require(
            j.get("version")?.u32()? == 9
                && j.get("schema_version")?.u32()? == 1
                && self.base == 32 + raw.len() as u64
                && self.base + self.length == size,
            "invalid version or payload extent",
        )?;
        let hw = j.get("hw_config")?;
        require(hw.get("chip_version")?.str()? == "M1A" && hw.get("mac")?.u32()? == 4, "expected M1A 4K")?;
        Ok((j, raw))
    }

    pub fn section(&self, j: &Json, kind: &str) -> Result<Blob> {
        let offset = u64::from(j.get("offset")?.u32()?);
        let size = j.get("size")?.u32()?;
        require(j.get("type")?.str()? == kind && size != 0 && offset + u64::from(size) <= self.length, "bad section")?;
        Ok(Blob { offset: self.base + offset, size })
    }

    pub fn metadata(&mut self, j: &Json) -> Result<Json> {
        let blob = self.section(j, "str")?;
        Json::parse(&self.text(blob, MAX_METADATA_BYTES)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_limit_is_independent_of_section_limit() {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!("dxnn-header-{}", std::process::id()));
        let mut file = File::options().write(true).create_new(true).open(&path).unwrap();
        let mut c = Container::open(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let size = 16 << 20;
        let mut raw = format!(
            r#"{{"version":9,"schema_version":1,"payload_offset":{},"payload_size":0,"hw_config":{{"mac":4,"chip_version":"M1A"}}}}"#,
            size + 32
        ).into_bytes();
        raw.resize(size, b' ');
        let mut prefix = [0; 32];
        prefix[..4].copy_from_slice(b"DXNN");
        prefix[4] = 9;
        prefix[8..12].copy_from_slice(&(size as u32).to_le_bytes());
        prefix[16..20].copy_from_slice(&crc32(&raw).to_le_bytes());
        file.write_all(&prefix).unwrap();
        file.write_all(&raw).unwrap();
        c.header().unwrap();
        let blob = Blob { offset: 32, size: (4 << 20) + 1 };
        assert!(c.text(blob, MAX_METADATA_BYTES).is_err());
        file.seek(SeekFrom::Start(8)).unwrap();
        file.write_all(&(size as u64 + 1).to_le_bytes()).unwrap();
        assert_eq!(c.header().unwrap_err().message, "metadata size");
    }

    #[test]
    fn crc_check_value() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);
    }
}
