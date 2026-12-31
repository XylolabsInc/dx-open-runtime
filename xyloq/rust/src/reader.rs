use crate::{dispatch, graph, programs, schema::*};
use ed25519_dalek::{Signature, VerifyingKey};
use rustix::fs::{self, CWD, Mode, OFlags};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Write};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::{Duration, Instant};

pub(crate) const HEADER: usize = 40;
pub(crate) const BLOCK: u64 = 1 << 20;
pub(crate) const ROW: usize = 64;
pub(crate) const MAGIC: &[u8; 8] = b"XYLOQ\r\n\x1a";
pub(crate) const ROOT_DOMAIN: &[u8] = b"XyloQ/root/1\0";
pub(crate) const SIGN_DOMAIN: &[u8] = b"XyloQ/sign/1\0";
pub const DEFAULT_BUDGET: usize = 512 << 20;

pub(crate) fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(2 * bytes.len());
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 15) as usize] as char);
    }
    out
}

/// File authenticity requirements supplied by the caller.
#[derive(Clone, Default)]
pub struct TrustPolicy {
    pub require_signature: bool,
    pub expected_root: Option<[u8; 32]>,
    pub public_keys: Vec<[u8; 32]>,
}

#[derive(Clone)]
pub struct OpenOptions {
    /// Combined encoded manifest, index and schedule bytes. Also bounds
    /// implicit schedule references and JSON tokens at one per 32 bytes.
    pub metadata_budget: usize,
    pub trust: TrustPolicy,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            metadata_budget: DEFAULT_BUDGET,
            trust: TrustPolicy::default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Row<'a> {
    pub name: &'a str,
    pub dtype: Type,
    pub len: u64,
    pub part: usize,
    pub offset: u64,
    dims: &'a [u8],
    hashes: &'a [u8],
}

impl Row<'_> {
    pub fn shape(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        self.dims
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&d| u32::from_le_bytes(d))
    }

    /// Digests of the padded row's consecutive blocks, in file order.
    pub fn block_hashes(&self) -> &[[u8; 32]] {
        self.hashes.as_chunks::<32>().0
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Rows<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) n: usize,
    pub(crate) names: usize,
}

impl<'a> Rows<'a> {
    fn record(self, j: usize) -> &'a [u8] {
        &self.data[j * ROW..(j + 1) * ROW]
    }

    fn name(self, j: usize) -> &'a str {
        let start = u64::from_le_bytes(at(self.record(j), 0)) as usize;
        let end = if j + 1 == self.n {
            self.names
        } else {
            u64::from_le_bytes(at(self.record(j + 1), 0)) as usize
        };
        let pool = self.n * ROW;
        // Row names and all extents are checked before constructing this view.
        std::str::from_utf8(&self.data[pool + start..pool + end]).expect("validated name")
    }

    fn at(self, j: usize) -> Row<'a> {
        let entry = self.record(j);
        let len = u64::from_le_bytes(at(entry, 52));
        let hash = self.n * ROW + self.names + u32::from_le_bytes(at(entry, 60)) as usize * 32;
        Row {
            name: self.name(j),
            dtype: TYPES[usize::from(entry[8])],
            len,
            part: u16::from_le_bytes(at(entry, 10)) as usize,
            offset: u64::from_le_bytes(at(entry, 44)),
            dims: &entry[12..12 + 4 * usize::from(entry[9])],
            hashes: &self.data[hash..hash + len.div_ceil(BLOCK) as usize * 32],
        }
    }

    pub(crate) fn get(self, name: &str) -> Option<Row<'a>> {
        let (mut lo, mut hi) = (0, self.n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.name(mid).cmp(name) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(self.at(mid)),
            }
        }
        None
    }
}

pub(crate) fn tensor<'a>(rows: &Rows<'a>, id: &str) -> Result<Row<'a>> {
    rows.get(id)
        .filter(|r| r.dtype != "blob")
        .ok_or(Invalid("missing tensor"))
}

pub(crate) fn blob<'a>(rows: &Rows<'a>, id: &str) -> Result<Row<'a>> {
    rows.get(id)
        .filter(|r| r.dtype == "blob")
        .ok_or(Invalid("missing blob"))
}

#[derive(Default)]
pub(crate) struct Part {
    ids: Vec<u32>,
    length: u64,
    name: Sha256,
}

impl Part {
    pub(crate) fn basename(&self) -> String {
        format!("{}.xqp", hex(&self.name.clone().finalize()))
    }
}

pub(crate) struct Index {
    pub(crate) parts: Vec<Part>,
    pub(crate) subject: String,
}

pub(crate) fn open_primary(path: &Path) -> Result<(File, File)> {
    let dir = directory(path.parent().ok_or(Invalid("file path"))?)?;
    let source = regular(&dir, path.file_name().ok_or(Invalid("file name"))?)?;
    Ok((dir, source))
}

pub(crate) fn directory(path: &Path) -> Result<File> {
    // Anchor sibling lookup to the same directory even if the path is renamed.
    let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC;
    let mut dir = fs::openat(CWD, ".", flags, Mode::empty()).map_err(std::io::Error::from)?;
    for component in path.components() {
        dir = fs::openat(&dir, component.as_os_str(), flags, Mode::empty())
            .map_err(std::io::Error::from)?;
    }
    Ok(File::from(dir))
}

pub(crate) fn regular(dir: &File, name: &std::ffi::OsStr) -> Result<File> {
    let stat = fs::statat(dir, name, fs::AtFlags::empty()).map_err(std::io::Error::from)?;
    if !fs::FileType::from_raw_mode(stat.st_mode).is_file() {
        return Err(Policy("expected regular file"));
    }
    let flags = OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NONBLOCK;
    let file =
        File::from(fs::openat(dir, name, flags, Mode::empty()).map_err(std::io::Error::from)?);
    if !file.metadata()?.is_file() {
        return Err(Policy("expected regular file"));
    }
    Ok(file)
}

fn read_bytes(source: &mut File, n: usize) -> Result<Vec<u8>> {
    let mut data = vec![];
    data.try_reserve_exact(n).map_err(|_| Limit("allocation"))?;
    data.resize(n, 0);
    source.read_exact(&mut data)?;
    Ok(data)
}

// All offsets passed here are constants within a complete fixed-size record.
fn at<const N: usize>(bytes: &[u8], index: usize) -> [u8; N] {
    bytes[index..index + N]
        .try_into()
        .expect("fixed-size field")
}

pub(crate) fn padded(length: u64) -> u64 {
    // Metadata must fit the measured file. Row lengths are at most 2^40.
    length.next_multiple_of(4096)
}

pub(crate) fn program_subject<'a>(g: &'a Value, rows: &Rows<'_>, key: &'a str) -> Result<String> {
    let mut functions = BTreeMap::new();
    let mut sets = BTreeMap::new();
    let mut names = BTreeSet::new();
    let mut pending = vec![key];
    while let Some(k) = pending.pop() {
        if functions.contains_key(k) {
            continue;
        }
        let f = g["functions"].get(k).ok_or(Invalid("closure function"))?;
        functions.insert(k, f);
        if let Some(v) = g["sets"].get(k) {
            sets.insert(k, v);
        }
        let mut capture = |refs: &'a Value| -> Result<()> {
            for v in list(refs)? {
                if let Some(name) = text(v)?.strip_prefix('$') {
                    names.insert(name);
                }
            }
            Ok(())
        };
        capture(&f["out"])?;
        for node in list(&f["body"])? {
            let [_, op, refs, attrs] = tuple(node)?;
            capture(refs)?;
            match text(op)? {
                "call" | "loop" => pending.push(text(&attrs[0])?),
                "if" => {
                    pending.push(text(&attrs[0])?);
                    pending.push(text(&attrs[1])?);
                }
                q if qualified(q) => pending.push(q),
                _ => (),
            }
        }
    }
    let mut h = Sha256::new();
    let closure =
        serde_json::to_value((key, functions, sets)).map_err(|_| Invalid("closure JSON"))?;
    h.update(canonical_bytes(&closure)?);
    for name in names {
        let r = tensor(rows, name)?;
        let code = TYPES
            .iter()
            .position(|&t| t == r.dtype)
            .ok_or(Invalid("row dtype"))?;
        h.update((name.len() as u16).to_le_bytes());
        h.update(name.as_bytes());
        h.update([code as u8, (r.dims.len() / 4) as u8]);
        h.update(r.dims);
        h.update(&[0u8; 32][r.dims.len()..]);
        h.update(r.len.to_le_bytes());
        h.update(r.hashes);
    }
    Ok(hex(&h.finalize()))
}

pub(crate) fn index(
    data: &[u8],
    n: usize,
    names: usize,
    parts: usize,
    graph: &Value,
) -> Result<Index> {
    let (directory, tail) = data.split_at(n * ROW);
    let (pool, hashes) = tail.split_at(names);
    let mut out = Index {
        parts: (0..=parts).map(|_| Part::default()).collect(),
        subject: String::new(),
    };
    let mut subject = Sha256::new();
    subject.update(canonical_bytes(graph)?);
    let mut next_hash = 0usize;
    let mut last = "";
    for (j, entry) in directory.as_chunks::<ROW>().0.iter().enumerate() {
        let start = usize::try_from(u64::from_le_bytes(at(entry, 0)))
            .map_err(|_| Invalid("row name extent"))?;
        let end = if j + 1 < n {
            usize::try_from(u64::from_le_bytes(at(directory, (j + 1) * ROW)))
                .map_err(|_| Invalid("row name extent"))?
        } else {
            names
        };
        check(
            (j != 0 || start == 0) && start < end && end <= names && end - start <= 511,
            "row name extent",
        )?;
        let name = std::str::from_utf8(&pool[start..end]).map_err(|_| Invalid("row encoding"))?;
        check(is_row(name) && name > last, "row name or order")?;
        last = name;
        let dtype = *TYPES.get(entry[8] as usize).ok_or(Invalid("row type"))?;
        let rank = entry[9] as usize;
        check(rank <= 8 && (dtype != "blob" || rank == 0), "rank")?;
        let dims = &entry[12..12 + 4 * rank];
        let mut bytes = if dtype == "blob" {
            0
        } else {
            size(dtype, &[])?
        };
        for d in dims.as_chunks::<4>().0 {
            let dim = u32::from_le_bytes(*d);
            check((1..=2147483647).contains(&dim), "dimension")?;
            bytes = bytes
                .checked_mul(dim as u64)
                .ok_or(Invalid("tensor product"))?;
        }
        check(
            entry[12 + 4 * rank..44].iter().all(|&b| b == 0),
            "unused dimensions",
        )?;
        let len = u64::from_le_bytes(at(entry, 52));
        check(
            (1..=1 << 40).contains(&len) && (dtype == "blob" || bytes == len),
            "row length",
        )?;
        let number = u16::from_le_bytes(at(entry, 10)) as usize;
        let part = out.parts.get_mut(number).ok_or(Invalid("part number"))?;
        check(
            part.length == u64::from_le_bytes(at(entry, 44)),
            "row offset",
        )?;
        part.length = part
            .length
            .checked_add(padded(len))
            .ok_or(Invalid("part length overflow"))?;
        part.ids.push(j as u32);

        check(
            next_hash == u32::from_le_bytes(at(entry, 60)) as usize,
            "first hash",
        )?;
        let end_hash = next_hash
            .checked_add(len.div_ceil(BLOCK) as usize)
            .filter(|&x| x <= hashes.len() / 32)
            .ok_or(Invalid("hash count"))?;
        let row_hashes = hashes
            .get(next_hash * 32..end_hash * 32)
            .ok_or(Invalid("hash range"))?;
        next_hash = end_hash;
        let width = (name.len() as u16).to_le_bytes();
        if number != 0 {
            part.name.update(width);
            part.name.update(name.as_bytes());
            part.name.update(&entry[8..10]);
            part.name.update(&entry[12..60]);
            part.name.update(row_hashes);
        }
        if dtype != "blob" {
            subject.update(width);
            subject.update(name.as_bytes());
            subject.update(&entry[8..10]);
            subject.update(&entry[12..44]);
            subject.update(&entry[52..60]);
            subject.update(row_hashes);
        }
    }
    check(next_hash * 32 == hashes.len(), "hash count")?;
    check(
        out.parts[1..].iter().all(|p| !p.ids.is_empty()),
        "empty external part",
    )?;
    out.subject = hex(&subject.finalize());
    Ok(out)
}

pub(crate) fn values(dtype: Type, data: &[u8]) -> Result<()> {
    let valid = match dtype {
        "bool" => data.iter().all(|&b| b <= 1),
        "f16" | "bf16" => {
            let mask = if dtype == "f16" { 0x7c00 } else { 0x7f80 };
            data.as_chunks::<2>()
                .0
                .iter()
                .all(|&b| u16::from_le_bytes(b) & mask != mask)
        }
        "f32" => data
            .as_chunks::<4>()
            .0
            .iter()
            .all(|&b| f32::from_le_bytes(b).is_finite()),
        "f64" => data
            .as_chunks::<8>()
            .0
            .iter()
            .all(|&b| f64::from_le_bytes(b).is_finite()),
        _ => true,
    };
    check(valid, "tensor value")
}

/// Validated manifest data for an attached program.
#[derive(Clone, Copy, Debug)]
pub struct Program<'a> {
    pub name: &'a str,
    pub function: &'a str,
    pub backend: &'a str,
    pub version: u32,
    pub devices: u32,
    pub schedule: &'a str,
    pub requirements: &'a Value,
    pub promise: dispatch::Promise<'a>,
    plan: &'a dispatch::Schedule,
}

impl<'a> Program<'a> {
    fn new(name: &'a str, p: &'a Value, plan: &'a dispatch::Schedule) -> Self {
        let string = |v: &'a Value| v.as_str().expect("validated program string");
        let integer = |v: &Value| v.as_u64().expect("validated target integer") as u32;
        Self {
            name,
            plan,
            function: string(&p["fn"]),
            backend: string(&p["target"][0]),
            version: integer(&p["target"][1]),
            devices: integer(&p["target"][2]),
            schedule: string(&p["schedule"]),
            promise: dispatch::Promise::from_value(&p["promise"]),
            requirements: &p["needs"],
        }
    }
}

impl<'a> Program<'a> {
    /// The typed schedule verified during Open.
    pub fn plan(&self) -> &'a dispatch::Schedule {
        self.plan
    }
}

/// Validated metadata and a pinned primary file. Shared references are safe to
/// use on multiple threads. Every read verifies blocks from the pinned index.
pub struct Reader {
    source: File,
    dir: File,
    index: Index,
    data: Vec<u8>,
    n: usize,
    names: usize,
    doc: Value,
    sites: programs::Sites,
    plans: BTreeMap<String, dispatch::Plan>,
    base: u64,
    actual: u64,
    budget: usize,
    root: [u8; 32],
    signer: Option<[u8; 32]>,
    minor: u16,
    manifest_bytes: u64,
    dispatch_bytes: usize,
    open_time: Duration,
}

impl Reader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, &OpenOptions::default())
    }

    pub fn open_with(path: impl AsRef<Path>, options: &OpenOptions) -> Result<Self> {
        let start = Instant::now();
        let (dir, mut source) = open_primary(path.as_ref())?;
        let actual = source.metadata()?.len();
        let h = read_bytes(&mut source, actual.min(HEADER as u64) as usize)?;
        check(h.len() >= MAGIC.len(), "short magic")?;
        check(&h[..8] == MAGIC, "magic")?;
        check(h.len() >= 10, "short major version")?;
        let major = u16::from_le_bytes(at(&h, 8));
        if major != 1 {
            return Err(Unsupported(format!("major version {major}")));
        }
        check(h.len() >= 13, "short hash algorithm")?;
        if h[12] != 1 {
            return Err(Unsupported(format!("hash algorithm {}", h[12])));
        }
        if let Some(&algorithm) = h.get(13)
            && algorithm > 1
        {
            return Err(Unsupported(format!("signature algorithm {algorithm}")));
        }
        check(h.len() == HEADER, "short header")?;
        check(h[14..16] == [0, 0], "flags")?;
        let minor = u16::from_le_bytes(at(&h, 10));
        let signed = h[13] == 1;
        let m = u64::from_le_bytes(at(&h, 16));
        let (dl, kl, sl) = (
            u16::from_le_bytes(at(&h, 32)),
            u16::from_le_bytes(at(&h, 34)),
            u32::from_le_bytes(at(&h, 36)),
        );
        check(
            (dl, kl, sl) == if signed { (32, 32, 64) } else { (32, 0, 0) },
            "algorithm lengths",
        )?;
        let header = HEADER as u64 + dl as u64 + kl as u64 + sl as u64;
        check(
            actual == u64::from_le_bytes(at(&h, 24)) && m > 0 && m <= actual.saturating_sub(header),
            "header length",
        )?;
        let budget = options.metadata_budget;
        if m > budget as u64 {
            return Err(Limit("manifest budget"));
        }
        let expected = read_bytes(&mut source, dl as usize)?;
        let key_id = read_bytes(&mut source, kl as usize)?;
        let signature = read_bytes(&mut source, sl as usize)?;
        let j = read_bytes(&mut source, m as usize)?;
        let root: [u8; 32] = Sha256::new()
            .chain_update(ROOT_DOMAIN)
            .chain_update(&h)
            .chain_update(&key_id)
            .chain_update(&j)
            .finalize()
            .into();
        check(root[..] == expected, "root digest")?;
        let signer = check_trust(&options.trust, &root, &key_id, &signature)?;
        if j.iter().filter(|&&b| b == b',' || b == b':').count() > budget / 32 {
            return Err(Limit("JSON budget"));
        }
        let doc = manifest(&j)?;
        drop(j);

        let [n, l, p, digest, names] = tuple(&doc["index"])?;
        let n = uint(n, u32::MAX.into())?;
        let l = uint(l, u32::MAX.into())?;
        let p = uint(p, n.min(65535))? as usize;
        let names = uint(names, 511 * n)?;
        check(l >= n && names >= n, "index counts")?;
        let span = ROW as u64 * n + names + u64::from(dl) * l;
        let end = (header + m)
            .checked_add(span)
            .ok_or(Invalid("index extent"))?;
        let base = end
            .checked_next_multiple_of(4096)
            .ok_or(Invalid("index extent"))?;
        check(base <= actual, "truncated index")?;
        if span > budget as u64 - m {
            return Err(Limit("index budget"));
        }
        let (n, names) = (n as usize, names as usize);
        let data = read_bytes(&mut source, span as usize)?;
        check(hex(&Sha256::digest(&data)) == text(digest)?, "index digest")?;
        check(
            read_bytes(&mut source, (base - end) as usize)?
                .iter()
                .all(|&b| b == 0),
            "index padding",
        )?;
        let index = index(&data, n, names, p, &doc["graph"])?;
        check(index.parts[0].length == actual - base, "inline length")?;
        let mut result = Self {
            source,
            dir,
            index,
            data,
            n,
            names,
            doc,
            base,
            actual,
            budget,
            root,
            signer,
            minor,
            sites: programs::Sites::new(),
            plans: BTreeMap::new(),
            manifest_bytes: m,
            dispatch_bytes: 0,
            open_time: Duration::ZERO,
        };
        result.validate()?;
        result.open_time = start.elapsed();
        Ok(result)
    }

    pub(crate) fn replace_part_directory(&mut self, directory: File) {
        self.dir = directory;
    }

    fn validate(&mut self) -> Result<()> {
        let rows = self.row_table();
        let functions = self.functions()?;
        let mut sites = programs::validate(&self.doc, &rows, &functions)?;
        let mut counts = dispatch::Counts {
            credits: self.budget / 32,
            ..dispatch::Counts::default()
        };
        let remaining = self.budget - self.manifest_bytes as usize - self.data.len();
        let mut plans = BTreeMap::new();
        for (name, prog) in object(&self.doc["programs"])? {
            let row = blob(&rows, text(&prog["schedule"])?)?;
            if row.len > (remaining - counts.bytes) as u64 {
                return Err(Limit("aggregate schedules"));
            }
            let bytes = self.schedule_bytes(row)?;
            let plan = dispatch::parse(
                &bytes,
                &rows,
                &functions,
                &functions[text(&prog["fn"])?],
                uint(&prog["target"][2], 65536)? as u32,
                &mut sites,
                &mut counts,
            )?;
            plans.insert(name.clone(), plan);
        }
        for positions in sites.values_mut() {
            positions.sort_unstable();
        }
        self.sites = sites;
        self.plans = plans;
        self.dispatch_bytes = counts.bytes;
        Ok(())
    }

    fn functions(&self) -> Result<graph::Functions<'_>> {
        graph::validate(
            &self.doc["graph"],
            &self.row_table(),
            self.doc["requires"].get("xyloq/state-bounds").is_some(),
        )
    }

    fn row_table(&self) -> Rows<'_> {
        Rows {
            data: &self.data,
            n: self.n,
            names: self.names,
        }
    }

    fn part(&self, number: usize) -> Result<(Option<File>, u64)> {
        if number == 0 {
            check(
                self.source.metadata()?.len() == self.actual,
                "primary length changed",
            )?;
            return Ok((None, self.base));
        }
        let part = &self.index.parts[number];
        let file = regular(&self.dir, part.basename().as_ref())?;
        check(
            file.metadata()?.len() == part.length,
            "external part length",
        )?;
        Ok((Some(file), 0))
    }

    /// Check every payload block and each original patch field.
    pub fn verify(&self) -> Result<()> {
        let mut buffer = vec![0; BLOCK as usize];
        for (p, part) in self.index.parts.iter().enumerate() {
            let (external, base) = self.part(p)?;
            let source = external.as_ref().unwrap_or(&self.source);
            for &j in &part.ids {
                let row = self.row_table().at(j as usize);
                let mut patches = self.sites.get(row.name).map_or(&[][..], Vec::as_slice);
                for i in 0..row.block_hashes().len() {
                    let offset = i as u64 * BLOCK;
                    let block = checked_block(source, base, row, i, &mut buffer)?;
                    while let Some(site) = patches.first() {
                        if site.at >= offset + block.len() as u64 {
                            break;
                        }
                        let start = (site.at - offset) as usize;
                        let mut word = [0u8; 8];
                        word[..site.bytes].copy_from_slice(&block[start..start + site.bytes]);
                        check(
                            u64::from_le_bytes(word) & site.mask == site.expected,
                            "patch expected value",
                        )?;
                        patches = &patches[1..];
                    }
                }
                check(patches.is_empty(), "unverified patch")?;
            }
            check(
                source.metadata()?.len() == base + part.length,
                "payload length changed",
            )?;
        }
        Ok(())
    }

    fn schedule_bytes(&self, row: Row<'_>) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(row.len as usize)
            .map_err(|_| Limit("schedule allocation"))?;
        self.copy_range(row.name, 0..row.len, &mut bytes)?;
        Ok(bytes)
    }

    /// Stream a half-open byte range from a row through a one-block buffer.
    /// On error, the destination may already contain a verified prefix.
    pub fn copy_range(&self, name: &str, range: Range<u64>, mut output: impl Write) -> Result<()> {
        let row = self.range_row(name, &range)?;
        if range.is_empty() {
            return Ok(());
        }
        let (external, base) = self.part(row.part)?;
        let source = external.as_ref().unwrap_or(&self.source);
        let mut buf = vec![0; padded(row.len).min(BLOCK) as usize];
        for i in range.start / BLOCK..=(range.end - 1) / BLOCK {
            let data = checked_block(source, base, row, i as usize, &mut buf)?;
            let offset = i * BLOCK;
            let start = range.start.saturating_sub(offset) as usize;
            let end = (range.end - offset).min(data.len() as u64) as usize;
            output.write_all(&data[start..end])?;
        }
        Ok(())
    }

    pub(crate) fn range_row(&self, name: &str, range: &Range<u64>) -> Result<Row<'_>> {
        let row = self.row(name).ok_or(Invalid("missing row"))?;
        check(
            range.start <= range.end && range.end <= row.len,
            "row range",
        )?;
        Ok(row)
    }

    pub(crate) fn mapping_file(&self, row: Row<'_>) -> Result<(File, u64, u64)> {
        let (external, base) = self.part(row.part)?;
        let file = match external {
            Some(file) => file,
            None => self.source.try_clone()?,
        };
        Ok((
            file,
            base + row.offset,
            base + self.index.parts[row.part].length,
        ))
    }

    // Read the image directly into the caller's buffer. Only the final block's
    // padding lies outside that buffer and needs separate storage.
    pub(crate) fn read_image(&self, name: &str, output: &mut [u8]) -> Result<()> {
        let row = self.row(name).ok_or(Invalid("missing image row"))?;
        check(output.len() as u64 == row.len, "image buffer length")?;
        let (external, base) = self.part(row.part)?;
        let source = external.as_ref().unwrap_or(&self.source);
        let mut padding = [0; 4096];
        for (block, raw) in output.chunks_mut(BLOCK as usize).enumerate() {
            let offset = base + row.offset + block as u64 * BLOCK;
            source.read_exact_at(raw, offset)?;
            let gap = padded(raw.len() as u64) as usize - raw.len();
            let pad = &mut padding[..gap];
            if gap != 0 {
                source.read_exact_at(pad, offset + raw.len() as u64)?;
            }
            verify_block(row, block, raw, pad)?;
        }
        Ok(())
    }

    /// Read a checked byte range into caller-owned memory.
    pub fn read_range(&self, name: &str, offset: u64, output: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(output.len() as u64)
            .ok_or(Invalid("row range"))?;
        self.copy_range(name, offset..end, output)
    }

    pub fn row(&self, name: &str) -> Option<Row<'_>> {
        self.row_table().get(name)
    }

    /// Iterate in on-disk row name order.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = Row<'_>> {
        (0..self.n).map(|i| self.row_table().at(i))
    }

    pub fn manifest(&self) -> &Value {
        &self.doc
    }
    pub fn root(&self) -> [u8; 32] {
        self.root
    }
    pub fn signer(&self) -> Option<[u8; 32]> {
        self.signer
    }
    pub fn program_subject(&self, function: &str) -> Result<String> {
        program_subject(&self.doc["graph"], &self.row_table(), function)
    }

    pub fn subject(&self) -> &str {
        &self.index.subject
    }
    pub fn minor(&self) -> u16 {
        self.minor
    }
    pub fn file_bytes(&self) -> u64 {
        self.actual
    }
    pub fn manifest_bytes(&self) -> u64 {
        self.manifest_bytes
    }
    pub fn index_bytes(&self) -> usize {
        self.data.len()
    }
    pub fn dispatch_bytes(&self) -> usize {
        self.dispatch_bytes
    }
    pub fn external_parts(&self) -> usize {
        self.index.parts.len() - 1
    }
    pub fn open_time(&self) -> Duration {
        self.open_time
    }

    /// Iterate over attached programs and their verified schedules.
    pub fn programs(&self) -> impl ExactSizeIterator<Item = Program<'_>> + Send + Sync + '_ {
        self.plans
            .iter()
            .map(|(name, plan)| Program::new(name, &self.doc["programs"][name], &plan.schedule))
    }

    pub fn program(&self, name: &str) -> Option<Program<'_>> {
        let (name, plan) = self.plans.get_key_value(name)?;
        Some(Program::new(
            name,
            &self.doc["programs"][name],
            &plan.schedule,
        ))
    }

    fn plan(&self, name: &str) -> Result<&dispatch::Plan> {
        self.plans
            .get(name)
            .ok_or(Invalid("unknown dispatch program"))
    }

    /// Borrow the typed schedule verified during Open.
    pub fn schedule(&self, name: &str) -> Result<&dispatch::Schedule> {
        Ok(&self.plan(name)?.schedule)
    }

    /// Borrow state and port metadata for a portable entry.
    pub fn entry(&self, name: &str) -> Option<graph::Entry<'_>> {
        graph::Entry::new(&self.doc["graph"], name)
    }

    /// Bind an entry's states to a selected program variant.
    pub fn bind_entry(&self, name: &str, program: &str, variant: u32) -> Result<graph::Entry<'_>> {
        let prog = self
            .program(program)
            .ok_or(Invalid("unknown dispatch program"))?;
        self.entry(name)
            .ok_or(Invalid("unknown entry"))?
            .bind(prog.function, prog.plan(), variant)
    }

    /// Check a structural conformance request. Backend authorization is a caller decision.
    pub fn check_request(&self, request: &Value) -> Result<()> {
        if request.get("reset").is_some() {
            graph::reset(&self.doc["graph"], request)
        } else if request.get("state").is_some() {
            graph::replacement(&self.doc["graph"], request)
        } else {
            let name = text(&request["program"])?;
            self.plan(name)?
                .admit(request, &self.doc["programs"][name], &self.doc["graph"])
        }
    }

    /// Read, verify and relocate one image directly into caller-owned storage.
    /// Discard the output on error. Placement lookup must be stable for the call.
    pub fn relocate_into(
        &self,
        program: &str,
        variant: u32,
        image: u32,
        placed: impl Fn(u32) -> Option<u64>,
        output: &mut [u8],
    ) -> Result<()> {
        self.plan(program)?
            .relocate_into(self, variant, image, &placed, output)
    }

    /// Relocate the patched images for one variant, into private host buffers.
    pub fn relocate(
        &self,
        program: &str,
        variant: u32,
        placed: &BTreeMap<u32, u64>,
        image_budget: usize,
    ) -> Result<BTreeMap<u32, Vec<u8>>> {
        self.plan(program)?
            .relocate(self, variant, placed, image_budget)
    }
}

fn checked_block<'a>(
    source: &File,
    base: u64,
    row: Row<'_>,
    block: usize,
    buf: &'a mut [u8],
) -> Result<&'a [u8]> {
    let offset = block as u64 * BLOCK;
    let raw = (row.len - offset).min(BLOCK) as usize;
    let bytes = &mut buf[..padded(raw as u64) as usize];
    source.read_exact_at(bytes, base + row.offset + offset)?;
    let (raw, pad) = bytes.split_at(raw);
    verify_block(row, block, raw, pad)?;
    Ok(raw)
}

pub(crate) fn verify_block(row: Row<'_>, block: usize, raw: &[u8], pad: &[u8]) -> Result<()> {
    let digest = Sha256::new().chain_update(raw).chain_update(pad).finalize();
    check(digest[..] == row.block_hashes()[block][..], "block digest")?;
    check(pad.iter().all(|&b| b == 0), "block padding")?;
    values(row.dtype, raw)
}

fn check_trust(
    policy: &TrustPolicy,
    root: &[u8; 32],
    key_id: &[u8],
    signature: &[u8],
) -> Result<Option<[u8; 32]>> {
    if policy
        .expected_root
        .is_some_and(|expected| &expected != root)
    {
        return Err(Policy("unexpected root"));
    }
    if key_id.is_empty() {
        return if policy.require_signature {
            Err(Policy("unsigned"))
        } else {
            Ok(None)
        };
    }
    let public = policy
        .public_keys
        .iter()
        .find(|&&key| &Sha256::digest(key)[..] == key_id)
        .ok_or(Policy("unknown signer"))?;
    let point = |p: &[u8; 32]| -> Result<VerifyingKey> {
        let key = VerifyingKey::from_bytes(p).map_err(|_| Policy("strict Ed25519 point"))?;
        let a = key.to_edwards();
        if key.is_weak() || !a.is_torsion_free() || a.compress().as_bytes() != p {
            return Err(Policy("strict Ed25519 point"));
        }
        Ok(key)
    };
    let verifier = point(public)?;
    point(&at(signature, 0))?;

    let sig = Signature::from_slice(signature).map_err(|_| Policy("signature"))?;
    verifier
        .verify_strict(&[SIGN_DOMAIN, root].concat(), &sig)
        .map_err(|_| Policy("signature"))?;
    Ok(Some(key_id.try_into().expect("checked signer length")))
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
