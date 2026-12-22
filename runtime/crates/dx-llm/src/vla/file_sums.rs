// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `SHA256SUMS` beside a pack: finds a damaged file whose values still look normal.

use super::pack::file_error;
use crate::{Error, Result};
use dx_pack::sha256_bytes;
use dx_uapi::MappedFile;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

/// Name of the manifest, in the format of `sha256sum`.
pub const FILE_SUMS: &str = "SHA256SUMS";

/// Lowercase hexadecimal SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha256_bytes(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// True unless `path` is definitely absent; a broken symlink counts as present.
pub(super) fn exists_or_broken(path: &Path) -> bool {
    !matches!(path.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound)
}

/// The folder resolved, the name kept: a cache may link names to files elsewhere.
fn resolve(path: &Path) -> std::io::Result<PathBuf> {
    let path = std::path::absolute(path)?;
    match (path.parent(), path.file_name()) {
        (Some(dir), Some(name)) => Ok(dir.canonicalize()?.join(name)),
        _ => path.canonicalize(),
    }
}

/// Whether a line of `manifest`, even a broken one, names a file in the folder `dir` beside it.
fn names_folder(manifest: &Path, dir: &Path) -> Result<bool> {
    let text = std::fs::read(manifest).map_err(|e| file_error(manifest, &e))?;
    let Some(name) = dir.file_name() else { return Ok(false) };
    let name = name.to_string_lossy();
    let folder = format!("{name}/");
    Ok(String::from_utf8_lossy(&text).lines().any(|line| {
        let entry = line.split_at_checked(64).filter(|(hash, _)| hash.bytes().all(|b| b.is_ascii_hexdigit()));
        if let Some(path) = entry.and_then(|(_, rest)| rest.strip_prefix("  ").or_else(|| rest.strip_prefix(" *"))) {
            return path.strip_prefix("./").unwrap_or(path).starts_with(&folder);
        }
        line.match_indices(&folder)
            .any(|(at, _)| line[..at].is_empty() || line[..at].ends_with([' ', '*']) || line[..at].ends_with(" ./"))
    }))
}

/// Locate `SHA256SUMS` inside `pack`, else in its parent folder. One in the parent counts only if it
/// names files of the pack, because it may belong to something else.
pub fn manifest_for(pack: &Path) -> Result<Option<PathBuf>> {
    let dir = match pack.canonicalize() {
        Ok(dir) => dir,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(file_error(pack, &e)),
    };
    if !dir.is_dir() {
        return Ok(None);
    }
    let inside = dir.join(FILE_SUMS);
    if exists_or_broken(&inside) {
        return Ok(Some(inside));
    }
    if let Some(parent) = dir.parent() {
        let above = parent.join(FILE_SUMS);
        if exists_or_broken(&above) && names_folder(&above, &dir)? {
            return Ok(Some(above));
        }
    }
    Ok(None)
}

/// The hashes of a pack's files, by path.
#[derive(Debug)]
pub struct FileSums {
    manifest: PathBuf,
    sums: BTreeMap<PathBuf, String>,
}

impl FileSums {
    /// Read `SHA256SUMS` inside `pack`, else in its parent folder. `None` if there is none;
    /// a manifest that cannot be read or has a bad line is an error.
    pub fn for_pack(pack: &Path) -> Result<Option<Self>> {
        match manifest_for(pack)? {
            Some(manifest) => Self::open(&manifest).map(Some),
            None => Ok(None),
        }
    }

    /// Parse a manifest file at `manifest`.
    pub fn open(manifest: &Path) -> Result<Self> {
        let bad = |what: String| Error::invalid(format!("{}: {what}", manifest.display()));
        let text = std::fs::read_to_string(manifest).map_err(|e| bad(e.to_string()))?;
        let mut sums = BTreeMap::new();
        for (i, line) in text.lines().enumerate() {
            let entry = line.split_at_checked(64).and_then(|(hash, rest)| {
                let name = rest.strip_prefix("  ").or_else(|| rest.strip_prefix(" *"))?;
                let path = Path::new(name.strip_prefix("./").unwrap_or(name));
                let inside = path.components().all(|c| matches!(c, Component::Normal(_)));
                (hash.bytes().all(|b| b.is_ascii_hexdigit()) && !path.as_os_str().is_empty() && inside)
                    .then(|| (path, hash.to_ascii_lowercase()))
            });
            let (path, hash) = entry.ok_or_else(|| bad(format!("line {} is not a hash and a path", i + 1)))?;
            let path = manifest.with_file_name(path);
            let path = resolve(&path).unwrap_or(path);
            if sums.insert(path, hash).is_some() {
                return Err(bad(format!("line {} repeats a path", i + 1)));
            }
        }
        if sums.is_empty() {
            return Err(bad("no hashes".into()));
        }
        Ok(Self { manifest: manifest.to_owned(), sums })
    }

    /// Path of the loaded manifest.
    pub fn manifest(&self) -> &Path {
        &self.manifest
    }

    /// Whether the manifest has a hash for `path`.
    pub fn lists(&self, path: &Path) -> bool {
        resolve(path).is_ok_and(|p| self.sums.contains_key(&p))
    }

    /// Error for an optional file listed in the manifest but missing on disk.
    pub fn missing(&self, path: &Path) -> Error {
        Error::invalid(format!("{} is listed in {} but missing", path.display(), self.manifest.display()))
    }

    fn expected(&self, path: &Path) -> Result<&str> {
        resolve(path)
            .ok()
            .and_then(|p| self.sums.get(&p))
            .map(String::as_str)
            .ok_or_else(|| Error::invalid(format!("{} is not listed in {}", path.display(), self.manifest.display())))
    }

    fn verify(&self, path: &Path, want: &str, bytes: &[u8]) -> Result<()> {
        if want == sha256_hex(bytes) {
            Ok(())
        } else {
            Err(Error::invalid(format!(
                "{} is damaged or was changed: its SHA-256 differs from {}",
                path.display(),
                self.manifest.display()
            )))
        }
    }

    /// Compare `bytes`, the content of `path` as the caller uses it, with the manifest.
    pub fn check(&self, path: &Path, bytes: &[u8]) -> Result<()> {
        self.verify(path, self.expected(path)?, bytes)
    }

    /// Map or read `path` once and compare its bytes with the manifest.
    pub fn check_file(&self, path: &Path) -> Result<()> {
        let meta = std::fs::metadata(path).map_err(|e| file_error(path, &e))?;
        let want = self.expected(path)?;
        let len = meta.len();
        if len == 0 {
            let bytes = std::fs::read(path).map_err(|e| file_error(path, &e))?;
            return self.verify(path, want, &bytes);
        }
        if let Ok(size) = usize::try_from(len)
            && let Ok(map) = MappedFile::open(path, size)
        {
            return self.verify(path, want, map.as_bytes());
        }
        let bytes = std::fs::read(path).map_err(|e| file_error(path, &e))?;
        self.verify(path, want, &bytes)
    }

    /// Check `paths` in parallel with rayon.
    pub fn check_files_par(&self, paths: &[&Path]) -> Result<()> {
        paths.par_iter().try_for_each(|path| self.check_file(path))
    }

    /// Check an optional file: error if present with wrong hash or if listed but missing.
    pub fn check_optional_file(&self, path: &Path) -> Result<()> {
        if exists_or_broken(path) {
            self.check_file(path)
        } else if self.lists(path) {
            Err(self.missing(path))
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vla::tests::TestDir;

    fn write_sums(dir: &Path, text: impl AsRef<[u8]>) -> Result<Option<FileSums>> {
        std::fs::write(dir.join(FILE_SUMS), text).unwrap();
        FileSums::for_pack(dir)
    }

    #[test]
    fn every_flipped_bit_and_every_missing_entry_is_found() {
        let dir = TestDir::new();
        std::fs::create_dir_all(dir.0.join("sub")).unwrap();
        let data = *b"weights";
        let sum = sha256_hex(&data);
        let text = format!("{sum}  vla.txt\n{} *./sub/host\n", sum.to_uppercase());
        let sums = write_sums(&dir.0, text).unwrap().unwrap();
        for file in ["vla.txt", "sub/host", "sub/../vla.txt"] {
            let path = dir.0.join(file);
            assert!(sums.lists(&path), "{file}");
            sums.check(&path, &data).unwrap();
            for bit in 0..8 * data.len() {
                let mut other = data;
                other[bit / 8] ^= 1 << (bit % 8);
                let error = sums.check(&path, &other).unwrap_err().to_string();
                assert!(error.contains("SHA-256 differs"), "{error}");
            }
        }
        for file in ["other", "sub/vla.txt", "../vla.txt"] {
            let path = dir.0.join(file);
            assert!(!sums.lists(&path), "{file}");
            let error = sums.check(&path, &data).unwrap_err().to_string();
            assert!(error.contains("is not listed in"), "{error}");
        }
    }

    #[test]
    fn a_broken_manifest_is_not_a_missing_one() {
        let dir = TestDir::new();
        assert!(FileSums::for_pack(&dir.0).unwrap().is_none());
        let sum = sha256_hex(b"");
        for text in [
            String::new(),
            "\n".into(),
            format!("{sum}\n"),
            format!("{sum}  \n"),
            format!("{sum}  ./\n"),
            format!("{sum} m\n"),
            format!("{}  m\n", &sum[1..]),
            format!("g{}  m\n", &sum[1..]),
            format!("{sum}  ../m\n"),
            format!("{sum}  /m\n"),
            format!("{sum}  m\n\n"),
            format!("{sum}  m\n{sum}  ./m\n"),
            format!("é{}  m\n", &sum[2..]),
        ] {
            assert!(write_sums(&dir.0, &text).is_err(), "{text:?}");
        }
        assert!(write_sums(&dir.0, b"\xff\xfe").is_err());
        let manifest = dir.0.join(FILE_SUMS);
        std::fs::remove_file(&manifest).unwrap();
        std::fs::create_dir(&manifest).unwrap();
        assert!(FileSums::for_pack(&dir.0).is_err());
        #[cfg(unix)]
        {
            std::fs::remove_dir(&manifest).unwrap();
            std::os::unix::fs::symlink("nowhere", &manifest).unwrap();
            assert!(FileSums::for_pack(&dir.0).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_file_counts_by_its_name() {
        let dir = TestDir::new();
        std::fs::create_dir_all(dir.0.join("sub")).unwrap();
        std::fs::write(dir.0.join("sub/blob"), b"weights").unwrap();
        std::os::unix::fs::symlink("sub/blob", dir.0.join("host.f32")).unwrap();
        let sums = write_sums(&dir.0, format!("{}  host.f32\n", sha256_hex(b"weights"))).unwrap().unwrap();
        sums.check(&dir.0.join("host.f32"), b"weights").unwrap();
        sums.check_file(&dir.0.join("host.f32")).unwrap();
        assert!(!sums.lists(&dir.0.join("sub/blob")));
    }

    #[test]
    fn finds_manifest_in_pack_or_parent_with_trailing_slash_and_dot() {
        let root = TestDir::new();
        let pack = root.0.join("pack");
        let graphs = root.0.join("graphs");
        std::fs::create_dir_all(&pack).unwrap();
        std::fs::create_dir_all(&graphs).unwrap();
        std::fs::write(pack.join("vla.txt"), b"cfg").unwrap();
        std::fs::write(graphs.join("g0.dxnn"), b"graph0").unwrap();
        std::fs::write(graphs.join("g1.dxnn"), b"graph1").unwrap();
        let manifest_text = format!(
            "{}  pack/vla.txt\n{}  graphs/g0.dxnn\n{}  graphs/g1.dxnn\n",
            sha256_hex(b"cfg"),
            sha256_hex(b"graph0"),
            sha256_hex(b"graph1"),
        );
        std::fs::write(root.0.join(FILE_SUMS), &manifest_text).unwrap();

        let with_slash = PathBuf::from(format!("{}/", pack.display()));
        let with_dot = pack.join(".");
        for candidate in [&pack, &with_slash, &with_dot] {
            let sums = FileSums::for_pack(candidate).unwrap().unwrap();
            assert_eq!(sums.manifest(), root.0.canonicalize().unwrap().join(FILE_SUMS));
            sums.check(&candidate.join("vla.txt"), b"cfg").unwrap();
            let g0 = graphs.join("g0.dxnn");
            let g1 = graphs.join("g1.dxnn");
            sums.check_files_par(&[g0.as_path(), g1.as_path()]).unwrap();
        }

        // Manifest inside the pack takes precedence over the parent.
        let inner_text = format!("{}  vla.txt\n", sha256_hex(b"cfg"));
        std::fs::write(pack.join(FILE_SUMS), &inner_text).unwrap();
        let sums = FileSums::for_pack(&pack).unwrap().unwrap();
        assert_eq!(sums.manifest(), pack.canonicalize().unwrap().join(FILE_SUMS));
        assert!(!sums.lists(&graphs.join("g0.dxnn")));

        // A broken manifest inside the pack is an error, not a fallback to the parent.
        std::fs::write(pack.join(FILE_SUMS), "not a manifest\n").unwrap();
        assert!(FileSums::for_pack(&pack).is_err());
    }

    #[test]
    fn a_manifest_above_counts_only_if_it_names_the_pack() {
        let root = TestDir::new();
        let pack = root.0.join("pack");
        std::fs::create_dir(&pack).unwrap();
        let above = root.0.join(FILE_SUMS);
        let sum = sha256_hex(b"cfg");
        for other in ["", "no manifest\n", "SHA256 (a.zip) = 00\n"] {
            std::fs::write(&above, other).unwrap();
            assert!(FileSums::for_pack(&pack).unwrap().is_none(), "{other}");
        }
        for name in ["a.zip", "mypack/vla.txt", "old pack/vla.txt", "other/pack/vla.txt", "pack.zip"] {
            std::fs::write(&above, format!("{sum}  {name}\n")).unwrap();
            assert!(FileSums::for_pack(&pack).unwrap().is_none(), "{name}");
        }
        for name in ["  pack/vla.txt", " *pack/vla.txt", "  ./pack/vla.txt"] {
            std::fs::write(&above, format!("{sum}{name}\n")).unwrap();
            assert!(FileSums::for_pack(&pack).unwrap().unwrap().lists(&pack.join("vla.txt")), "{name}");
            // The same line with a damaged hash still belongs to the pack: refused, not ignored.
            std::fs::write(&above, format!("{}{name}\n", &sum[1..])).unwrap();
            assert!(FileSums::for_pack(&pack).is_err(), "{name}");
        }
    }

    #[test]
    fn listed_missing_optional_file_is_refused() {
        let dir = TestDir::new();
        let opt = dir.0.join("quant.json");
        let sums = write_sums(&dir.0, format!("{}  quant.json\n", sha256_hex(b"{}"))).unwrap().unwrap();
        let err = sums.check_optional_file(&opt).unwrap_err().to_string();
        assert!(err.contains("is listed in") && err.contains("missing"), "{err}");
        std::fs::write(&opt, b"{}").unwrap();
        sums.check_optional_file(&opt).unwrap();
        std::fs::write(&opt, b"{ }").unwrap();
        let err = sums.check_optional_file(&opt).unwrap_err().to_string();
        assert!(err.contains("SHA-256 differs"), "{err}");
    }
}
