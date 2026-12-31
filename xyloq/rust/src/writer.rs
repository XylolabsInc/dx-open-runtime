use crate::{
    OpenOptions, Reader, SigningKey, TrustPolicy,
    dispatch::Schedule,
    reader::{
        BLOCK, HEADER, MAGIC, ROOT_DOMAIN, ROW, Rows, SIGN_DOMAIN, directory, hex, index, padded,
        program_subject, regular, values,
    },
    schema::*,
};
use ed25519_dalek::Signer;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions as FsOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug)]
pub struct RowSpec<'a> {
    pub name: &'a str,
    pub dtype: Type,
    pub shape: &'a [u32],
    pub part: u16,
    pub length: u64,
}

struct Stage(PathBuf);

impl Stage {
    fn create(parent: &Path) -> io::Result<Self> {
        static ID: AtomicU64 = AtomicU64::new(0);
        loop {
            let path = parent.join(format!(
                ".xyloq-{}-{}",
                std::process::id(),
                ID.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
    }

    fn spool(&self, part: u16) -> PathBuf {
        self.0.join(format!("payload-{part}"))
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Write rows in strict ASCII order. Payloads are spooled beside the destination.
/// A failed row aborts the writer. Dropping it removes its temporary files.
pub struct Writer {
    dest: PathBuf,
    parent: File,
    stage: Stage,
    budget: usize,
    rows: Vec<u8>,
    names: Vec<u8>,
    hashes: Vec<u8>,
    lengths: BTreeMap<u16, u64>,
    last: String,
    active: Option<(u16, File)>,
    buffer: Vec<u8>,
    failed: bool,
}

impl Writer {
    pub fn new(dest: impl AsRef<Path>, metadata_budget: usize) -> Result<Self> {
        let dest = dest.as_ref();
        check(dest.file_name().is_some(), "output file name")?;
        let root = dest.parent().ok_or(Invalid("output directory"))?;
        let parent = directory(root)?;
        let stage = Stage::create(root)?;
        Ok(Self {
            dest: dest.to_owned(),
            parent,
            stage,
            budget: metadata_budget,
            rows: Vec::new(),
            names: Vec::new(),
            hashes: Vec::new(),
            lengths: BTreeMap::new(),
            last: String::new(),
            active: None,
            buffer: vec![0; BLOCK as usize],
            failed: false,
        })
    }

    /// Consume exactly the declared bytes from an EOF-terminated source.
    pub fn add_row(&mut self, spec: RowSpec<'_>, mut source: impl Read) -> Result<()> {
        check(!self.failed, "writer already failed")?;
        let result = self.append(spec, &mut source);
        self.failed = result.is_err();
        result
    }

    fn append(&mut self, spec: RowSpec<'_>, source: &mut impl Read) -> Result<()> {
        let RowSpec {
            name,
            dtype,
            shape,
            part,
            length,
        } = spec;
        let code = TYPES
            .iter()
            .position(|&t| t == dtype)
            .ok_or(Invalid("row dtype"))? as u8;
        check(
            is_row(name) && name > self.last.as_str(),
            "row name or order",
        )?;
        check(
            shape.len() <= 8 && shape.iter().all(|&n| (1..=2147483647).contains(&n)),
            "row shape",
        )?;
        check((1..=1 << 40).contains(&length), "row length")?;
        if dtype == "blob" {
            check(shape.is_empty(), "blob shape")?;
        } else {
            let dims: Vec<_> = shape.iter().copied().map(u64::from).collect();
            check(size(dtype, &dims)? == length, "row size")?;
        }
        let offset = self.lengths.get(&part).copied().unwrap_or(0);
        let end = offset
            .checked_add(padded(length))
            .ok_or(Invalid("payload extent"))?;
        let n = self.rows.len() / ROW;
        let l = self.hashes.len() / 32;
        let blocks = length.div_ceil(BLOCK);
        if n >= u32::MAX as usize
            || blocks + l as u64 > u32::MAX as u64
            || (self.rows.len() as u64
                + ROW as u64
                + self.names.len() as u64
                + name.len() as u64
                + self.hashes.len() as u64
                + 32 * blocks)
                > self.budget as u64
        {
            return Err(Limit("writer index budget"));
        }

        if self.active.as_ref().is_none_or(|(p, _)| *p != part) {
            let file = FsOptions::new()
                .create(true)
                .append(true)
                .open(self.stage.spool(part))?;
            self.active = Some((part, file));
        }
        let (_, spool) = self.active.as_mut().expect("selected spool");
        let mut left = length;
        while left != 0 {
            let len = left.min(BLOCK) as usize;
            let block = &mut self.buffer[..padded(len as u64) as usize];
            source.read_exact(&mut block[..len])?;
            values(dtype, &block[..len])?;
            block[len..].fill(0);
            self.hashes.extend_from_slice(&Sha256::digest(&*block));
            spool.write_all(block)?;
            left -= len as u64;
        }
        let mut extra = [0u8; 1];
        loop {
            match source.read(&mut extra) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                result => {
                    check(result? == 0, "long row source")?;
                    break;
                }
            }
        }
        self.rows
            .extend_from_slice(&(self.names.len() as u64).to_le_bytes());
        self.rows.extend_from_slice(&[code, shape.len() as u8]);
        self.rows.extend_from_slice(&part.to_le_bytes());
        let dims = shape.iter().copied().chain(std::iter::repeat(0)).take(8);
        for dim in dims {
            self.rows.extend_from_slice(&dim.to_le_bytes());
        }
        self.rows.extend_from_slice(&offset.to_le_bytes());
        self.rows.extend_from_slice(&length.to_le_bytes());
        self.rows.extend_from_slice(&(l as u32).to_le_bytes());
        self.names.extend_from_slice(name.as_bytes());
        self.last.clear();
        self.last.push_str(name);
        self.lengths.insert(part, end);
        Ok(())
    }

    fn index_data(&self) -> Vec<u8> {
        let mut data = Vec::with_capacity(self.rows.len() + self.names.len() + self.hashes.len());
        for bytes in [&self.rows, &self.names, &self.hashes] {
            data.extend_from_slice(bytes);
        }
        data
    }

    fn parts(&self) -> usize {
        self.lengths
            .last_key_value()
            .map_or(0, |(&p, _)| usize::from(p))
    }

    /// Compute the subject after adding rows, for binding program declarations.
    pub fn subject(&self, graph: &Value) -> Result<String> {
        check(!self.failed, "writer already failed")?;
        Ok(index(
            &self.index_data(),
            self.rows.len() / ROW,
            self.names.len(),
            self.parts(),
            graph,
        )?
        .subject)
    }

    /// Bind a program to its function closure and captured tensors.
    pub fn program_subject(&self, graph: &Value, function: &str) -> Result<String> {
        check(!self.failed, "writer already failed")?;
        let data = self.index_data();
        let n = self.rows.len() / ROW;
        let names = self.names.len();
        index(&data, n, names, self.parts(), graph)?;
        let rows = Rows {
            data: &data,
            n,
            names,
        };
        program_subject(graph, &rows, function)
    }

    /// Verify the staged model and publish the primary via atomic rename.
    /// External parts are immutable and may be shared by earlier primaries.
    pub fn finish(mut self, mut manifest: Value, signer: Option<&SigningKey>) -> Result<Reader> {
        check(!self.failed, "writer already failed")?;
        fields(
            &manifest,
            &[
                "requires", "optional", "graph", "assets", "programs", "extra",
            ],
        )?;
        self.active.take();
        let data = self.index_data();
        let (n, l, names, parts) = (
            self.rows.len() / ROW,
            self.hashes.len() / 32,
            self.names.len(),
            self.parts(),
        );
        drop(std::mem::take(&mut self.rows));
        drop(std::mem::take(&mut self.names));
        drop(std::mem::take(&mut self.hashes));
        let directory = index(&data, n, names, parts, &manifest["graph"])?;
        manifest["index"] = json!([n, l, parts, hex(&Sha256::digest(&data)), names]);
        let json = canonical_bytes(&manifest)?;
        if json.len() > self.budget - data.len() {
            return Err(Limit("writer metadata budget"));
        }
        crate::schema::manifest(&json)?;
        let inline = self.lengths.get(&0).copied().unwrap_or(0);
        let primary = self.stage.0.join("primary");
        let mut output = File::create_new(&primary)?;
        write_header(&mut output, &json, &data, inline, signer)?;
        drop(data);
        if inline != 0 {
            let copied = io::copy(&mut File::open(self.stage.spool(0))?, &mut output)?;
            check(copied == inline, "staged payload length")?;
        }
        output.sync_all()?;
        drop(output);

        let mut external = Vec::new();
        for (p, part) in directory.parts.iter().enumerate().skip(1) {
            let name = part.basename();
            let spool = self.stage.spool(p as u16);
            let target = self.stage.0.join(&name);
            fs::rename(spool, &target)?;
            File::open(&target)?.sync_all()?;
            external.push((name, target));
        }
        drop(directory);
        let mut options = OpenOptions {
            metadata_budget: self.budget,
            trust: TrustPolicy::default(),
        };
        if let Some(key) = signer {
            options
                .trust
                .public_keys
                .push(key.verifying_key().to_bytes());
        }
        let mut reader = Reader::open_with(&primary, &options)?;
        reader.verify()?;
        reader.replace_part_directory(self.parent.try_clone()?);

        for (name, staged) in external {
            let dest = self.dest.with_file_name(&name);
            match fs::hard_link(&staged, &dest) {
                Ok(()) => (),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    equal_files(File::open(&staged)?, regular(&self.parent, name.as_ref())?)?;
                }
                Err(e) => return Err(e.into()),
            }
        }
        self.parent.sync_all()?;
        fs::rename(&primary, &self.dest)?;
        self.parent.sync_all()?;
        Ok(reader)
    }
}

fn equal_files(mut staged: File, mut existing: File) -> Result<()> {
    let mut left = staged.metadata()?.len();
    check(existing.metadata()?.len() == left, "existing part length")?;
    let mut a = vec![0; BLOCK as usize];
    let mut b = vec![0; BLOCK as usize];
    while left != 0 {
        let n = left.min(BLOCK) as usize;
        staged.read_exact(&mut a[..n])?;
        existing.read_exact(&mut b[..n])?;
        check(a[..n] == b[..n], "existing part differs")?;
        left -= n as u64;
    }
    Ok(())
}

fn write_header(
    out: &mut File,
    json: &[u8],
    index: &[u8],
    inline: u64,
    signer: Option<&SigningKey>,
) -> Result<()> {
    let signed = signer.is_some();
    let key_id = signer.map(|s| Sha256::digest(s.verifying_key().to_bytes()));
    let key = key_id.as_ref().map_or(&[][..], |k| &k[..]);
    let end =
        HEADER as u64 + 32 + if signed { 96 } else { 0 } + json.len() as u64 + index.len() as u64;
    let base = end
        .checked_next_multiple_of(4096)
        .ok_or(Invalid("primary extent"))?;
    let length = base.checked_add(inline).ok_or(Invalid("primary length"))?;
    let mut h = [0; HEADER];
    h[..8].copy_from_slice(MAGIC);
    h[8..10].copy_from_slice(&1u16.to_le_bytes());
    h[12] = 1;
    h[13] = u8::from(signed);
    h[16..24].copy_from_slice(&(json.len() as u64).to_le_bytes());
    h[24..32].copy_from_slice(&length.to_le_bytes());
    h[32..34].copy_from_slice(&32u16.to_le_bytes());
    h[34..36].copy_from_slice(&(key.len() as u16).to_le_bytes());
    h[36..40].copy_from_slice(&(if signed { 64u32 } else { 0 }).to_le_bytes());
    let root = Sha256::new()
        .chain_update(ROOT_DOMAIN)
        .chain_update(h)
        .chain_update(key)
        .chain_update(json)
        .finalize();
    out.write_all(&h)?;
    out.write_all(&root)?;
    out.write_all(key)?;
    if let Some(signer) = signer {
        let signature = signer.sign(&[SIGN_DOMAIN, &root[..]].concat());
        out.write_all(&signature.to_bytes())?;
    }
    out.write_all(json)?;
    out.write_all(index)?;
    out.write_all(&[0; 4096][..(base - end) as usize])?;
    Ok(())
}

/// Pack an unsigned version 1.0 file from its text form.
pub fn pack_text(dest: impl AsRef<Path>, mut doc: Value, metadata_budget: usize) -> Result<Reader> {
    fields(
        &doc,
        &[
            "requires", "optional", "graph", "assets", "programs", "extra", "rows",
        ],
    )?;
    let schedule_names = object(&doc["programs"])?
        .values()
        .map(|p| text(&p["schedule"]))
        .collect::<Result<BTreeSet<_>>>()?;
    let mut writer = Writer::new(dest, metadata_budget)?;
    let mut rows: Vec<_> = object(&doc["rows"])?.iter().collect();
    rows.sort_unstable_by_key(|(key, _)| *key);
    for (name, row) in rows {
        let [dtype, dims, part, value] = tuple(row)?;
        let ty = TYPES
            .iter()
            .copied()
            .find(|&t| dtype.as_str() == Some(t))
            .ok_or(Invalid("row dtype"))?;
        check(list(dims)?.len() <= 8, "row rank")?;
        let shape: Vec<u32> = list(dims)?
            .iter()
            .map(|n| uint(n, 2147483647).map(|n| n as u32))
            .collect::<Result<_>>()?;
        let part = uint(part, 65535)? as u16;
        let mut spec = RowSpec {
            name,
            dtype: ty,
            shape: &shape,
            part,
            length: 0,
        };
        if schedule_names.contains(name.as_str()) {
            let bytes = Schedule::from_text(value)?.encode()?;
            spec.length = bytes.len() as u64;
            writer.add_row(spec, bytes.as_slice())?;
        } else {
            let raw = text(value)?.as_bytes();
            check(raw.len().is_multiple_of(2), "hex row length")?;
            spec.length = (raw.len() / 2) as u64;
            writer.add_row(spec, Hex(raw))?;
        }
    }
    doc.as_object_mut()
        .expect("checked document")
        .remove("rows");
    writer.finish(doc, None)
}

struct Hex<'a>(&'a [u8]);

impl Read for Hex<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        fn digit(b: u8) -> io::Result<u8> {
            match b {
                b'0'..=b'9' => Ok(b - b'0'),
                b'a'..=b'f' => Ok(b - b'a' + 10),
                _ => Err(io::Error::new(io::ErrorKind::InvalidData, "hex row digit")),
            }
        }
        let len = out.len().min(self.0.len() / 2);
        for (byte, &[a, b]) in out.iter_mut().take(len).zip(self.0.as_chunks::<2>().0) {
            *byte = (digit(a)? << 4) | digit(b)?;
        }
        self.0 = &self.0[2 * len..];
        Ok(len)
    }
}
