// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Recorder, strict reader, and replay verifier for accelerator call lists.

use crate::{Error, Result};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const HEADER: &str = "call-list v1";
const CALLS_FILE: &str = "calls.txt";
const INPUTS_FILE: &str = "inputs.bin";
const HEX: &[u8; 16] = b"0123456789abcdef";

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Part {
    Vision,
    Lm,
    Vl,
    Dit,
    Head,
}

impl Part {
    pub const ALL: [Self; 5] = [Self::Vision, Self::Lm, Self::Vl, Self::Dit, Self::Head];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vision => "vision",
            Self::Lm => "lm",
            Self::Vl => "vl",
            Self::Dit => "dit",
            Self::Head => "head",
        }
    }

    pub const fn index(self) -> usize {
        match self {
            Self::Vision => 0,
            Self::Lm => 1,
            Self::Vl => 2,
            Self::Dit => 3,
            Self::Head => 4,
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "vision" => Ok(Self::Vision),
            "lm" => Ok(Self::Lm),
            "vl" => Ok(Self::Vl),
            "dit" => Ok(Self::Dit),
            "head" => Ok(Self::Head),
            _ => Err(Error::invalid(format!("unknown call-list part: {s:?}"))),
        }
    }
}

impl fmt::Display for Part {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Part {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Graph {
    pub name: String,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

impl Graph {
    pub fn from_file(name: impl Into<String>, path: impl AsRef<Path>) -> Result<Self> {
        let name = name.into();
        validate_name(&name)?;
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| io_err(path, e))?;
        let mut reader = BufReader::new(file);
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        let mut bytes = 0u64;
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    hasher.update(&buf[..n]);
                    bytes += n as u64;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io_err(path, e)),
            }
        }
        Ok(Self { name, bytes, sha256: hasher.finalize().into() })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    pub index: usize,
    pub part: Part,
    pub step: usize,
    pub first_graph: usize,
    pub tiles: usize,
    pub input_offset: u64,
    pub input_bytes: usize,
    pub live_rows: usize,
    /// Bytes of each tile's output.
    pub output_bytes: Vec<usize>,
    pub output_sha256: Vec<[u8; 32]>,
}

#[derive(Debug)]
pub struct Recorder {
    dir: PathBuf,
    graphs: Vec<Graph>,
    calls: Vec<Call>,
    seen_inputs: HashMap<([u8; 32], usize), u64>,
    next_offset: u64,
    inputs_hash: Sha256,
    tmp_inputs: Option<PathBuf>,
    tmp_calls: Option<PathBuf>,
    inputs_writer: Option<BufWriter<File>>,
}

impl Recorder {
    pub fn create(dir: impl AsRef<Path>, graphs: impl IntoIterator<Item = Graph>) -> Result<Self> {
        let graphs: Vec<Graph> = graphs.into_iter().collect();
        for g in &graphs {
            validate_name(&g.name)?;
        }
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(|e| io_err(&dir, e))?;
        // An earlier recording must not stay valid beside a new one that fails.
        let old = dir.join(CALLS_FILE);
        match fs::remove_file(&old) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(io_err(&old, e)),
            _ => {}
        }
        let (tmp_inputs, file) = create_temp_file(&dir, INPUTS_FILE)?;
        Ok(Self {
            dir,
            graphs,
            calls: Vec::new(),
            seen_inputs: HashMap::new(),
            next_offset: 0,
            inputs_hash: Sha256::new(),
            tmp_inputs: Some(tmp_inputs),
            tmp_calls: None,
            inputs_writer: Some(BufWriter::new(file)),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &mut self,
        part: Part,
        step: usize,
        first: usize,
        tiles: usize,
        live_rows: usize,
        input: &[u8],
        outputs: &[&[u8]],
    ) -> Result<()> {
        if tiles == 0 {
            return Err(Error::invalid("call must target at least one tile"));
        }
        if first.checked_add(tiles).is_none_or(|end| end > self.graphs.len()) {
            return Err(Error::invalid(format!(
                "graph range {first}..+{tiles} exceeds graph count {}",
                self.graphs.len()
            )));
        }
        if outputs.len() != tiles {
            return Err(Error::invalid(format!("expected {tiles} tile outputs, got {}", outputs.len())));
        }
        if outputs.iter().any(|out| out.is_empty()) {
            return Err(Error::invalid("a tile output is empty"));
        }
        if self.inputs_writer.is_none() {
            return Err(Error::runtime("recorder is closed after a previous I/O error"));
        }

        let key = (sha256(input), input.len());
        let input_offset = if let Some(&offset) = self.seen_inputs.get(&key) {
            offset
        } else {
            let offset = self.next_offset;
            let end =
                offset.checked_add(input.len() as u64).ok_or_else(|| Error::invalid("inputs.bin size overflow"))?;
            let write_res = self.inputs_writer.as_mut().expect("checked above").write_all(input);
            if let Err(e) = write_res {
                let path = self.tmp_inputs.as_deref().unwrap_or(self.dir.as_path());
                let err = io_err(path, e);
                self.inputs_writer = None;
                return Err(err);
            }
            self.inputs_hash.update(input);
            self.seen_inputs.insert(key, offset);
            self.next_offset = end;
            offset
        };

        let output_sha256 = outputs.iter().map(|out| sha256(out)).collect();
        self.calls.push(Call {
            index: self.calls.len(),
            part,
            step,
            first_graph: first,
            tiles,
            input_offset,
            input_bytes: input.len(),
            live_rows,
            output_bytes: outputs.iter().map(|out| out.len()).collect(),
            output_sha256,
        });
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        if self.calls.is_empty() {
            return Err(Error::invalid("a recording needs at least one call"));
        }
        let Some(mut inputs_writer) = self.inputs_writer.take() else {
            return Err(Error::runtime("recorder is closed after a previous I/O error"));
        };
        if let Err(e) = inputs_writer.flush() {
            let path = self.tmp_inputs.as_deref().unwrap_or(self.dir.as_path());
            return Err(io_err(path, e));
        }
        drop(inputs_writer);

        let inputs_sha256 = std::mem::take(&mut self.inputs_hash).finalize().into();
        let text = format_calls(&self.graphs, &self.calls, self.next_offset, &inputs_sha256);
        let (tmp_calls, calls_file) = create_temp_file(&self.dir, CALLS_FILE)?;
        self.tmp_calls = Some(tmp_calls.clone());
        let mut calls_writer = BufWriter::new(calls_file);
        calls_writer.write_all(text.as_bytes()).map_err(|e| io_err(&tmp_calls, e))?;
        calls_writer.flush().map_err(|e| io_err(&tmp_calls, e))?;
        drop(calls_writer);

        // Publish inputs.bin before calls.txt so calls.txt never points to a missing inputs file.
        if let Some(tmp_inputs) = self.tmp_inputs.as_deref() {
            let inputs_dst = self.dir.join(INPUTS_FILE);
            fs::rename(tmp_inputs, &inputs_dst).map_err(|e| io_err(&inputs_dst, e))?;
            self.tmp_inputs = None;
        }
        let calls_dst = self.dir.join(CALLS_FILE);
        fs::rename(&tmp_calls, &calls_dst).map_err(|e| io_err(&calls_dst, e))?;
        self.tmp_calls = None;
        Ok(())
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.inputs_writer = None;
        if let Some(path) = self.tmp_inputs.take() {
            let _ = fs::remove_file(path);
        }
        if let Some(path) = self.tmp_calls.take() {
            let _ = fs::remove_file(path);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallList {
    graphs: Vec<Graph>,
    calls: Vec<Call>,
    inputs: Vec<u8>,
}

impl CallList {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let calls_path = dir.join(CALLS_FILE);
        let inputs_path = dir.join(INPUTS_FILE);

        let raw = fs::read(&calls_path).map_err(|e| io_err(&calls_path, e))?;
        let text =
            String::from_utf8(raw).map_err(|_| Error::invalid(format!("{}: not valid UTF-8", calls_path.display())))?;
        let inputs = fs::read(&inputs_path).map_err(|e| io_err(&inputs_path, e))?;

        parse_call_list(&text, inputs)
    }

    pub fn graphs(&self) -> &[Graph] {
        &self.graphs
    }

    pub fn calls(&self) -> &[Call] {
        &self.calls
    }

    pub fn input(&self, call: &Call) -> &[u8] {
        let start = usize::try_from(call.input_offset).expect("input offset exceeds usize");
        &self.inputs[start..start + call.input_bytes]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Check {
    #[default]
    All,
    FirstAndLast,
    None,
}

impl Check {
    const fn should_check(self, chunk: usize, chunks: usize) -> bool {
        match self {
            Self::All => true,
            Self::FirstAndLast => chunk == 0 || chunk + 1 == chunks,
            Self::None => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayOptions {
    pub check: Check,
    pub chunks: usize,
}

impl Default for ReplayOptions {
    fn default() -> Self {
        Self { check: Check::All, chunks: 1 }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TimeSum {
    pub wall: Duration,
    pub device_us: u64,
}

impl TimeSum {
    fn add(&mut self, wall: Duration, device_us: u64) -> Result<()> {
        self.wall =
            self.wall.checked_add(wall).ok_or_else(|| Error::runtime("wall duration overflow during replay"))?;
        self.device_us = self
            .device_us
            .checked_add(device_us)
            .ok_or_else(|| Error::runtime("device time overflow during replay"))?;
        Ok(())
    }

    pub fn wall_ms(self) -> f64 {
        self.wall.as_secs_f64() * 1000.0
    }

    pub fn device_ms(self) -> f64 {
        self.device_us as f64 / 1000.0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayReport {
    /// Whether the output hashes of each chunk were compared.
    pub checked: Vec<bool>,
    /// Wall time per chunk without the output checks.
    pub chunk_wall: Vec<Duration>,
    pub by_part: [TimeSum; Part::ALL.len()],
    pub by_call: Vec<TimeSum>,
}

impl ReplayReport {
    pub fn part(&self, part: Part) -> TimeSum {
        self.by_part[part.index()]
    }

    pub fn total(&self) -> TimeSum {
        let mut sum = TimeSum::default();
        for t in self.by_part {
            sum.wall = sum.wall.saturating_add(t.wall);
            sum.device_us = sum.device_us.saturating_add(t.device_us);
        }
        sum
    }
}

/// Replay `list` for `options.chunks` chunks using `run`. `graphs` are the graphs in use; they must be
/// the recorded ones. The number and size of the outputs are checked after every call, their hashes
/// in the chunks that `options.check` names.
///
/// Before each call (outside call timing), `outputs` is prepared with `call.tiles` cleared
/// reusable buffers; `run` may fill them in place or replace `outputs`.
pub fn replay(
    list: &CallList,
    graphs: &[Graph],
    mut run: impl FnMut(&Call, &[u8], &mut Vec<Vec<u8>>) -> Result<u64>,
    options: ReplayOptions,
) -> Result<ReplayReport> {
    if options.chunks == 0 {
        return Err(Error::invalid("replay chunks must be at least 1"));
    }

    if let Some(i) = (0..graphs.len().max(list.graphs.len())).find(|&i| graphs.get(i) != list.graphs.get(i)) {
        let name = |g: Option<&Graph>| g.map_or("none".into(), |g| g.name.clone());
        return Err(Error::invalid(format!(
            "graph {i} is not the recorded one: {} in use, {} recorded",
            name(graphs.get(i)),
            name(list.graphs.get(i))
        )));
    }
    let calls = list.calls();
    let mut checked = Vec::with_capacity(options.chunks);
    let mut chunk_wall = Vec::with_capacity(options.chunks);
    let mut by_part = [TimeSum::default(); Part::ALL.len()];
    let mut by_call = vec![TimeSum::default(); calls.len()];
    let mut outputs: Vec<Vec<u8>> = Vec::new();
    let mut spare: Vec<Vec<u8>> = Vec::new();

    for chunk in 0..options.chunks {
        let check_chunk = options.check.should_check(chunk, options.chunks);
        let chunk_start = Instant::now();
        let mut checking = Duration::ZERO;
        for call in calls {
            prepare_outputs(&mut outputs, &mut spare, call.tiles);
            let input = list.input(call);

            let call_start = Instant::now();
            let device_us = run(call, input, &mut outputs)?;
            let wall = call_start.elapsed();

            by_call[call.index].add(wall, device_us)?;
            by_part[call.part.index()].add(wall, device_us)?;

            let check_start = Instant::now();
            let sizes = outputs.iter().map(Vec::len);
            if !sizes.eq(call.output_bytes.iter().copied()) {
                return Err(Error::runtime(format!(
                    "chunk {chunk} call {} ({}): the runner returned outputs of {:?} bytes, expected {:?}",
                    call.index,
                    graphs[call.first_graph].name,
                    outputs.iter().map(Vec::len).collect::<Vec<_>>(),
                    call.output_bytes
                )));
            }
            if check_chunk {
                for (tile, (buf, expected)) in outputs.iter().zip(&call.output_sha256).enumerate() {
                    let got = sha256(buf);
                    if got != *expected {
                        let graph_name = &graphs[call.first_graph + tile].name;
                        return Err(Error::runtime(format!(
                            "chunk {chunk} call {} ({graph_name}): output hash mismatch (expected {}, got {})",
                            call.index,
                            format_hex(expected),
                            format_hex(&got)
                        )));
                    }
                }
            }
            checking += check_start.elapsed();
        }
        checked.push(check_chunk);
        chunk_wall.push(chunk_start.elapsed().saturating_sub(checking));
    }

    Ok(ReplayReport { checked, chunk_wall, by_part, by_call })
}

pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

pub fn format_hex(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    push_hex(&mut out, bytes);
    out
}

pub fn parse_hex(s: &str) -> Result<[u8; 32]> {
    let bytes = s.as_bytes();
    if bytes.len() != 64 {
        return Err(Error::invalid(format!("expected 64-character lowercase SHA-256 hex, got {} bytes", bytes.len())));
    }
    let mut out = [0u8; 32];
    for (dst, pair) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
        let (Some(hi), Some(lo)) = (hex_nibble(pair[0]), hex_nibble(pair[1])) else {
            return Err(Error::invalid(format!("invalid lowercase SHA-256 hex: {s:?}")));
        };
        *dst = (hi << 4) | lo;
    }
    Ok(out)
}

fn push_hex(dst: &mut String, bytes: &[u8; 32]) {
    for &b in bytes {
        dst.push(HEX[(b >> 4) as usize] as char);
        dst.push(HEX[(b & 0x0f) as usize] as char);
    }
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

fn prepare_outputs(outputs: &mut Vec<Vec<u8>>, spare: &mut Vec<Vec<u8>>, tiles: usize) {
    if outputs.len() > tiles {
        spare.extend(outputs.drain(tiles..));
    } else {
        while outputs.len() < tiles {
            outputs.push(spare.pop().unwrap_or_default());
        }
    }
    for buf in outputs {
        buf.clear();
    }
}

fn format_calls(graphs: &[Graph], calls: &[Call], input_bytes: u64, inputs_sha256: &[u8; 32]) -> String {
    use std::fmt::Write as _;

    let mut text = String::new();
    let _ = writeln!(text, "{HEADER}");
    let _ = writeln!(text, "graphs {}", graphs.len());
    for (i, g) in graphs.iter().enumerate() {
        let _ = writeln!(text, "graph {i} {} {} {}", g.name, g.bytes, format_hex(&g.sha256));
    }
    let _ = writeln!(text, "calls {}", calls.len());
    for c in calls {
        let _ = write!(
            text,
            "call {} {} {} {} {} {} {} {} ",
            c.index, c.part, c.step, c.first_graph, c.tiles, c.input_offset, c.input_bytes, c.live_rows
        );
        for (t, (bytes, hash)) in c.output_bytes.iter().zip(&c.output_sha256).enumerate() {
            let _ = write!(text, "{}{bytes}:", if t > 0 { "," } else { "" });
            push_hex(&mut text, hash);
        }
        text.push('\n');
    }
    let _ = writeln!(text, "inputs {input_bytes} {}", format_hex(inputs_sha256));
    let end_hash = sha256(text.as_bytes());
    let _ = writeln!(text, "end {}", format_hex(&end_hash));
    text
}

struct LineCursor<'a> {
    text: &'a str,
    pos: usize,
    line_no: usize,
}

impl<'a> LineCursor<'a> {
    fn new(text: &'a str) -> Self {
        Self { text, pos: 0, line_no: 0 }
    }

    fn next_line(&mut self) -> Option<(usize, usize, &'a str)> {
        if self.pos >= self.text.len() {
            return None;
        }
        let start = self.pos;
        let rest = &self.text[start..];
        let nl = rest.find('\n')?;
        let line = &rest[..nl];
        self.pos = start + nl + 1;
        self.line_no += 1;
        Some((self.line_no, start, line))
    }

    fn has_remaining(&self) -> bool {
        self.pos < self.text.len()
    }
}

fn split_exact<const N: usize>(line: &str) -> Option<[&str; N]> {
    let mut out = [""; N];
    let mut iter = line.split(' ');
    for slot in &mut out {
        *slot = iter.next()?;
    }
    if iter.next().is_some() {
        return None;
    }
    Some(out)
}

fn is_canonical_decimal(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) && (s.len() == 1 || !s.starts_with('0'))
}

fn parse_usize(s: &str, line_no: usize, label: &str) -> Result<usize> {
    if !is_canonical_decimal(s) {
        return Err(Error::invalid(format!("line {line_no}: invalid {label}: {s:?}")));
    }
    s.parse::<usize>().map_err(|_| Error::invalid(format!("line {line_no}: {label} out of range: {s:?}")))
}

fn parse_u64(s: &str, line_no: usize, label: &str) -> Result<u64> {
    if !is_canonical_decimal(s) {
        return Err(Error::invalid(format!("line {line_no}: invalid {label}: {s:?}")));
    }
    s.parse::<u64>().map_err(|_| Error::invalid(format!("line {line_no}: {label} out of range: {s:?}")))
}

fn parse_count_line(line_no: usize, line: &str, tag: &str) -> Result<usize> {
    let Some([got_tag, count_s]) = split_exact::<2>(line) else {
        return Err(Error::invalid(format!("line {line_no}: invalid {tag} count line")));
    };
    if got_tag != tag {
        return Err(Error::invalid(format!("line {line_no}: expected {tag:?}, got {got_tag:?}")));
    }
    parse_usize(count_s, line_no, &format!("{tag} count"))
}

fn validate_name(name: &str) -> Result<()> {
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')) {
        return Err(Error::invalid(format!("invalid graph name: {name:?}")));
    }
    Ok(())
}

fn parse_call_list(text: &str, inputs: Vec<u8>) -> Result<CallList> {
    if text.is_empty() {
        return Err(Error::invalid("empty calls.txt"));
    }
    if !text.ends_with('\n') {
        return Err(Error::invalid("calls.txt must end with a newline"));
    }
    if text.contains('\r') {
        return Err(Error::invalid("calls.txt must use LF line endings"));
    }

    let mut cursor = LineCursor::new(text);
    let (line_no, _, header) = cursor.next_line().ok_or_else(|| Error::invalid("missing header line"))?;
    if header != HEADER {
        return Err(Error::invalid(format!("line {line_no}: expected header {HEADER:?}, got {header:?}")));
    }

    let (line_no, _, line) = cursor.next_line().ok_or_else(|| Error::invalid("missing graphs count line"))?;
    let graph_count = parse_count_line(line_no, line, "graphs")?;
    let mut graphs = Vec::with_capacity(graph_count.min(4096));
    for expected_index in 0..graph_count {
        let (line_no, _, line) = cursor
            .next_line()
            .ok_or_else(|| Error::invalid(format!("expected {graph_count} graph lines, found {expected_index}")))?;
        let Some([tag, index_s, name, bytes_s, hash_s]) = split_exact::<5>(line) else {
            return Err(Error::invalid(format!("line {line_no}: invalid graph line")));
        };
        if tag != "graph" {
            return Err(Error::invalid(format!("line {line_no}: expected \"graph\", got {tag:?}")));
        }
        let index = parse_usize(index_s, line_no, "graph index")?;
        if index != expected_index {
            return Err(Error::invalid(format!(
                "line {line_no}: graph index {index} out of order, expected {expected_index}"
            )));
        }
        validate_name(name).map_err(|e| Error::invalid(format!("line {line_no}: {e}")))?;
        let bytes = parse_u64(bytes_s, line_no, "graph bytes")?;
        let sha256 = parse_hex(hash_s).map_err(|e| Error::invalid(format!("line {line_no}: {e}")))?;
        graphs.push(Graph { name: name.to_owned(), bytes, sha256 });
    }

    let (line_no, _, line) = cursor.next_line().ok_or_else(|| Error::invalid("missing calls count line"))?;
    let call_count = parse_count_line(line_no, line, "calls")?;
    if call_count == 0 {
        return Err(Error::invalid("the list has no calls"));
    }
    let inputs_len = inputs.len() as u64;
    let mut calls = Vec::with_capacity(call_count.min(4096));
    let mut seen_ranges: HashSet<(u64, usize)> = HashSet::new();
    let mut next_offset = 0u64;

    for expected_index in 0..call_count {
        let (line_no, _, line) = cursor
            .next_line()
            .ok_or_else(|| Error::invalid(format!("expected {call_count} call lines, found {expected_index}")))?;
        let Some([tag, index_s, part_s, step_s, first_s, tiles_s, offset_s, bytes_s, live_s, hashes_s]) =
            split_exact::<10>(line)
        else {
            return Err(Error::invalid(format!("line {line_no}: invalid call line")));
        };
        if tag != "call" {
            return Err(Error::invalid(format!("line {line_no}: expected \"call\", got {tag:?}")));
        }
        let index = parse_usize(index_s, line_no, "call index")?;
        if index != expected_index {
            return Err(Error::invalid(format!(
                "line {line_no}: call index {index} out of order, expected {expected_index}"
            )));
        }
        let part = Part::parse(part_s).map_err(|e| Error::invalid(format!("line {line_no}: {e}")))?;
        let step = parse_usize(step_s, line_no, "step")?;
        let first_graph = parse_usize(first_s, line_no, "first graph")?;
        let tiles = parse_usize(tiles_s, line_no, "tiles")?;
        if tiles == 0 {
            return Err(Error::invalid(format!("line {line_no}: tiles must be at least 1")));
        }
        if first_graph.checked_add(tiles).is_none_or(|end| end > graphs.len()) {
            return Err(Error::invalid(format!(
                "line {line_no}: graph range {first_graph}..+{tiles} exceeds graph count {}",
                graphs.len()
            )));
        }
        let input_offset = parse_u64(offset_s, line_no, "input offset")?;
        let input_bytes = parse_usize(bytes_s, line_no, "input bytes")?;
        let live_rows = parse_usize(live_s, line_no, "live rows")?;

        let end = input_offset
            .checked_add(input_bytes as u64)
            .ok_or_else(|| Error::invalid(format!("line {line_no}: input range overflow")))?;
        if end > inputs_len {
            return Err(Error::invalid(format!(
                "line {line_no}: input range {input_offset}..{end} exceeds inputs.bin size {inputs_len}"
            )));
        }
        // New inputs must pack contiguously from offset 0; identical inputs may reuse an earlier range.
        if !seen_ranges.contains(&(input_offset, input_bytes)) {
            if input_offset < next_offset {
                return Err(Error::invalid(format!(
                    "line {line_no}: overlapping unequal input range {input_offset}..{end}"
                )));
            }
            if input_offset > next_offset {
                return Err(Error::invalid(format!(
                    "line {line_no}: non-contiguous input offset {input_offset}, expected {next_offset}"
                )));
            }
            seen_ranges.insert((input_offset, input_bytes));
            next_offset = end;
        }

        let mut output_bytes = Vec::with_capacity(tiles);
        let mut output_sha256 = Vec::with_capacity(tiles);
        for output in hashes_s.split(',') {
            let (bytes_s, hash_s) = output
                .split_once(':')
                .ok_or_else(|| Error::invalid(format!("line {line_no}: expected BYTES:SHA256, got {output:?}")))?;
            let bytes = parse_usize(bytes_s, line_no, "output bytes")?;
            if bytes == 0 {
                return Err(Error::invalid(format!("line {line_no}: empty output")));
            }
            output_bytes.push(bytes);
            output_sha256.push(parse_hex(hash_s).map_err(|e| Error::invalid(format!("line {line_no}: {e}")))?);
        }
        if output_sha256.len() != tiles {
            return Err(Error::invalid(format!(
                "line {line_no}: expected {tiles} output hashes, got {}",
                output_sha256.len()
            )));
        }

        calls.push(Call {
            index,
            part,
            step,
            first_graph,
            tiles,
            input_offset,
            input_bytes,
            live_rows,
            output_bytes,
            output_sha256,
        });
    }

    let (line_no, _, line) = cursor.next_line().ok_or_else(|| Error::invalid("missing inputs line"))?;
    let Some(["inputs", bytes_s, hash_s]) = split_exact::<3>(line) else {
        return Err(Error::invalid(format!("line {line_no}: invalid inputs line")));
    };
    let recorded_bytes = parse_u64(bytes_s, line_no, "input bytes")?;
    let recorded_hash = parse_hex(hash_s).map_err(|e| Error::invalid(format!("line {line_no}: {e}")))?;

    let (end_line_no, end_start, end_line) = cursor.next_line().ok_or_else(|| Error::invalid("missing end line"))?;
    let Some(["end", end_hash_s]) = split_exact::<2>(end_line) else {
        return Err(Error::invalid(format!("line {end_line_no}: invalid end line")));
    };
    let expected_end = parse_hex(end_hash_s).map_err(|e| Error::invalid(format!("line {end_line_no}: {e}")))?;
    if cursor.has_remaining() {
        return Err(Error::invalid(format!("trailing data after end line {end_line_no}")));
    }

    let actual_end = sha256(&text.as_bytes()[..end_start]);
    if actual_end != expected_end {
        return Err(Error::invalid(format!(
            "calls.txt end hash mismatch: expected {}, got {}",
            format_hex(&expected_end),
            format_hex(&actual_end)
        )));
    }
    if next_offset != inputs_len {
        return Err(Error::invalid(format!(
            "inputs.bin size mismatch: expected {next_offset} bytes, got {inputs_len}"
        )));
    }
    if recorded_bytes != inputs_len || sha256(&inputs) != recorded_hash {
        return Err(Error::invalid("inputs.bin is not the recorded one (size or hash)"));
    }

    Ok(CallList { graphs, calls, inputs })
}

fn create_temp_file(dir: &Path, stem: &str) -> Result<(PathBuf, File)> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!(".{stem}.tmp.{pid}.{seq}"));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io_err(&path, e)),
        }
    }
    Err(Error::runtime(format!("could not create temporary file for {stem} in {}", dir.display())))
}

fn io_err(path: &Path, err: std::io::Error) -> Error {
    Error::runtime(format!("{}: {err}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("dx-llm-call-list-{tag}-{}-{seq}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn fake_tile_output(graph_index: usize, input: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity((input.len() + 1) * 4);
        for (i, &b) in input.iter().enumerate() {
            let v = (f32::from(b as i8) + (graph_index as f32) * 0.5) * (1.0 + i as f32 * 0.01);
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(graph_index as f32).to_le_bytes());
        out
    }

    fn sample_graphs() -> Vec<Graph> {
        vec![
            Graph { name: "vision_patch.0".into(), bytes: 1024, sha256: sha256(b"g0") },
            Graph { name: "lm-qkv_0".into(), bytes: 2048, sha256: sha256(b"g1") },
            Graph { name: "lm-qkv_1".into(), bytes: 2048, sha256: sha256(b"g2") },
            Graph { name: "head.out".into(), bytes: 512, sha256: sha256(b"g3") },
        ]
    }

    fn record_sample(dir: &Path) {
        let graphs = sample_graphs();
        let mut rec = Recorder::create(dir, graphs).unwrap();

        let in0 = b"vision-input-00";
        let out0 = fake_tile_output(0, in0);
        rec.call(Part::Vision, 0, 0, 1, 16, in0, &[&out0]).unwrap();

        let in1 = b"lm-shared-tiles-input";
        let out1a = fake_tile_output(1, in1);
        let out1b = fake_tile_output(2, in1);
        rec.call(Part::Lm, 1, 1, 2, 50, in1, &[&out1a, &out1b]).unwrap();

        let in2 = b"head-input";
        let out2 = fake_tile_output(3, in2);
        rec.call(Part::Head, 2, 3, 1, 1, in2, &[&out2]).unwrap();

        rec.finish().unwrap();
    }

    fn rehash_calls(text: &str) -> String {
        let end_pos = text.rfind("\nend ").map(|i| i + 1).expect("end line present");
        let body = &text[..end_pos];
        format!("{body}end {}\n", format_hex(&sha256(body.as_bytes())))
    }

    fn run_deterministic(call: &Call, input: &[u8], outputs: &mut Vec<Vec<u8>>) -> Result<u64> {
        outputs.clear();
        for tile in 0..call.tiles {
            outputs.push(fake_tile_output(call.first_graph + tile, input));
        }
        Ok(10)
    }

    #[test]
    fn round_trip() {
        let dir = TempDir::new("round-trip");
        let graph_file = dir.path().join("disk.dxnn");
        fs::write(&graph_file, b"compiled-graph-bytes").unwrap();
        let g0 = Graph::from_file("vision_0.dxnn", &graph_file).unwrap();
        let g1 = Graph { name: "lm-0".into(), bytes: 64, sha256: sha256(b"lm0") };
        let g2 = Graph { name: "vl_1".into(), bytes: 64, sha256: sha256(b"vl1") };
        let g3 = Graph { name: "dit.2".into(), bytes: 128, sha256: sha256(b"dit2") };
        let g4 = Graph { name: "head_0".into(), bytes: 32, sha256: sha256(b"head0") };
        let graphs = vec![g0, g1, g2, g3, g4];

        let rec_dir = dir.path().join("rec");
        let mut rec = Recorder::create(&rec_dir, graphs.clone()).unwrap();

        let in_a = b"shared-activation-bytes";
        let in_b = b"distinct-activation";
        let out_a0 = fake_tile_output(0, in_a);
        let out_a1 = fake_tile_output(1, in_a);
        let out_b2 = fake_tile_output(2, in_b);
        let out_a3 = fake_tile_output(3, in_a);
        let out_b4 = fake_tile_output(4, in_b);

        rec.call(Part::Vision, 0, 0, 2, 64, in_a, &[&out_a0, &out_a1]).unwrap();
        rec.call(Part::Lm, 1, 2, 1, 32, in_b, &[&out_b2]).unwrap();
        rec.call(Part::Vl, 2, 3, 1, 16, in_a, &[&out_a3]).unwrap();
        rec.call(Part::Dit, 3, 3, 1, 50, in_a, &[&out_a3]).unwrap();
        rec.call(Part::Head, 4, 4, 1, 1, in_b, &[&out_b4]).unwrap();
        rec.finish().unwrap();

        let entries: Vec<_> = fs::read_dir(&rec_dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(entries.len(), 2);
        assert_eq!(fs::metadata(rec_dir.join(INPUTS_FILE)).unwrap().len(), (in_a.len() + in_b.len()) as u64);

        let list = CallList::open(&rec_dir).unwrap();
        assert_eq!(list.graphs(), graphs.as_slice());
        assert_eq!(list.calls().len(), 5);
        assert_eq!(list.calls()[0].input_offset, 0);
        assert_eq!(list.calls()[2].input_offset, 0);
        assert_eq!(list.calls()[3].input_offset, 0);
        assert_eq!(list.calls()[1].input_offset, in_a.len() as u64);
        assert_eq!(list.calls()[4].input_offset, in_a.len() as u64);
        assert_eq!(list.input(&list.calls()[0]), in_a);
        assert_eq!(list.input(&list.calls()[1]), in_b);
        assert_eq!(list.input(&list.calls()[2]), in_a);
        assert_eq!(list.input(&list.calls()[4]), in_b);

        let report = replay(&list, &graphs, run_deterministic, ReplayOptions::default()).unwrap();
        assert_eq!(report.chunk_wall.len(), 1);
        assert_eq!(report.total().device_us, 50);
    }

    #[test]
    fn one_changed_input_byte() {
        let dir = TempDir::new("changed-input");
        record_sample(dir.path());

        let clean = CallList::open(dir.path()).unwrap();
        replay(&clean, clean.graphs(), run_deterministic, ReplayOptions::default()).unwrap();

        let inputs_path = dir.path().join(INPUTS_FILE);
        let mut raw = fs::read(&inputs_path).unwrap();
        let target_offset = clean.calls()[1].input_offset as usize + 3;
        raw[target_offset] ^= 0x01;
        fs::write(&inputs_path, &raw).unwrap();

        let err = CallList::open(dir.path()).unwrap_err().to_string();
        assert!(err.contains("not the recorded one"), "{err}");
    }

    #[test]
    fn one_changed_output_hash() {
        let dir = TempDir::new("changed-output-hash");
        record_sample(dir.path());

        let calls_path = dir.path().join(CALLS_FILE);
        let original = fs::read_to_string(&calls_path).unwrap();
        let list = CallList::open(dir.path()).unwrap();
        let old_hash = format_hex(&list.calls()[1].output_sha256[1]);
        let mut bad_hash = old_hash.clone();
        let flipped = if bad_hash.ends_with('0') { '1' } else { '0' };
        bad_hash.pop();
        bad_hash.push(flipped);

        // Tampering without updating the end hash is rejected at open time.
        let tampered = original.replacen(&old_hash, &bad_hash, 1);
        fs::write(&calls_path, &tampered).unwrap();
        let err = CallList::open(dir.path()).unwrap_err().to_string();
        assert!(err.contains("end hash mismatch"), "{err}");

        // With a recomputed end hash, replay catches the mismatched output hash on tile 1.
        fs::write(&calls_path, rehash_calls(&tampered)).unwrap();
        let reopened = CallList::open(dir.path()).unwrap();
        let err =
            replay(&reopened, reopened.graphs(), run_deterministic, ReplayOptions::default()).unwrap_err().to_string();
        assert!(err.contains("call 1 (lm-qkv_1)"), "{err}");
        assert!(err.contains(&bad_hash), "{err}");
        assert!(err.contains(&old_hash), "{err}");
    }

    #[test]
    fn missing_call() {
        let dir = TempDir::new("missing-call");
        record_sample(dir.path());

        let calls_path = dir.path().join(CALLS_FILE);
        let original = fs::read_to_string(&calls_path).unwrap();
        let lines: Vec<&str> = original.lines().collect();

        // Drop middle call while keeping `calls 3`, even with a recomputed end hash.
        let without_middle: String =
            lines.iter().copied().filter(|l| !l.starts_with("call 1 ")).map(|l| format!("{l}\n")).collect();
        fs::write(&calls_path, rehash_calls(&without_middle)).unwrap();
        assert!(CallList::open(dir.path()).is_err());

        // Also decrement `calls 3` -> `calls 2`: index 2 is now out of order at position 1.
        let decremented = without_middle.replacen("calls 3\n", "calls 2\n", 1);
        fs::write(&calls_path, rehash_calls(&decremented)).unwrap();
        let err = CallList::open(dir.path()).unwrap_err().to_string();
        assert!(err.contains("out of order"), "{err}");

        // Drop last call and decrement count: inputs.bin now has unreferenced trailing bytes.
        let without_last: String = lines
            .iter()
            .copied()
            .filter(|l| !l.starts_with("call 2 "))
            .map(|l| format!("{l}\n"))
            .collect::<String>()
            .replacen("calls 3\n", "calls 2\n", 1);
        fs::write(&calls_path, rehash_calls(&without_last)).unwrap();
        let err = CallList::open(dir.path()).unwrap_err().to_string();
        assert!(err.contains("inputs.bin size mismatch"), "{err}");
    }

    #[test]
    fn two_calls_swapped() {
        let dir = TempDir::new("swapped-calls");
        record_sample(dir.path());

        let calls_path = dir.path().join(CALLS_FILE);
        let original = fs::read_to_string(&calls_path).unwrap();
        let mut lines: Vec<String> = original.lines().map(str::to_owned).collect();
        let c0 = lines.iter().position(|l| l.starts_with("call 0 ")).unwrap();
        let c1 = lines.iter().position(|l| l.starts_with("call 1 ")).unwrap();
        lines.swap(c0, c1);

        let swapped = format!("{}\n", lines.join("\n"));
        fs::write(&calls_path, rehash_calls(&swapped)).unwrap();
        let err = CallList::open(dir.path()).unwrap_err().to_string();
        assert!(err.contains("out of order"), "{err}");

        // Even if indices are renumbered after swapping, input offsets are no longer sequential.
        lines[c0] = lines[c0].replacen("call 1 ", "call 0 ", 1);
        lines[c1] = lines[c1].replacen("call 0 ", "call 1 ", 1);
        let renumbered = format!("{}\n", lines.join("\n"));
        fs::write(&calls_path, rehash_calls(&renumbered)).unwrap();
        let err = CallList::open(dir.path()).unwrap_err().to_string();
        assert!(err.contains("non-contiguous input offset"), "{err}");
    }

    #[test]
    fn truncated_inputs_bin() {
        let dir = TempDir::new("truncated-inputs");
        record_sample(dir.path());

        let inputs_path = dir.path().join(INPUTS_FILE);
        let original = fs::read(&inputs_path).unwrap();

        fs::write(&inputs_path, &original[..original.len() - 1]).unwrap();
        let err = CallList::open(dir.path()).unwrap_err().to_string();
        assert!(err.contains("exceeds inputs.bin size"), "{err}");

        let mut extended = original;
        extended.push(0);
        fs::write(&inputs_path, &extended).unwrap();
        let err = CallList::open(dir.path()).unwrap_err().to_string();
        assert!(err.contains("inputs.bin size mismatch"), "{err}");
    }

    #[test]
    fn stop_at_first_difference() {
        let dir = TempDir::new("stop-first-diff");
        record_sample(dir.path());
        let list = CallList::open(dir.path()).unwrap();

        let mut executed = Vec::new();
        let err = replay(
            &list,
            list.graphs(),
            |call, input, outputs| {
                executed.push(call.index);
                for (tile, dst) in outputs.iter_mut().enumerate() {
                    let mut out = fake_tile_output(call.first_graph + tile, input);
                    if (call.index == 1 && tile == 1) || call.index == 2 {
                        out[0] ^= 0xff;
                    }
                    *dst = out;
                }
                Ok(5)
            },
            ReplayOptions::default(),
        )
        .unwrap_err()
        .to_string();

        assert_eq!(executed, [0, 1]);
        assert!(err.contains("call 1 (lm-qkv_1)"), "{err}");
        assert!(err.contains(&format_hex(&list.calls()[1].output_sha256[1])), "{err}");

        let mut bad = fake_tile_output(2, list.input(&list.calls()[1]));
        bad[0] ^= 0xff;
        assert!(err.contains(&format_hex(&sha256(&bad))), "{err}");
    }

    #[test]
    fn timing_sums_with_fake_runner() {
        let dir = TempDir::new("timing-sums");
        let graphs = sample_graphs();
        let mut rec = Recorder::create(dir.path(), graphs).unwrap();
        let inputs: [&[u8]; 4] = [b"in-0", b"in-1", b"in-2", b"in-3"];
        let parts = [Part::Vision, Part::Lm, Part::Vision, Part::Head];
        for (i, (&part, &input)) in parts.iter().zip(&inputs).enumerate() {
            let out = fake_tile_output(i, input);
            rec.call(part, i, i, 1, 8, input, &[&out]).unwrap();
        }
        rec.finish().unwrap();

        let list = CallList::open(dir.path()).unwrap();
        let device_us = [100u64, 250, 400, 50];
        let report = replay(
            &list,
            list.graphs(),
            |call, input, outputs| {
                if call.index == 0 {
                    std::thread::sleep(Duration::from_millis(2));
                }
                outputs[0] = fake_tile_output(call.first_graph, input);
                Ok(device_us[call.index])
            },
            ReplayOptions { check: Check::FirstAndLast, chunks: 3 },
        )
        .unwrap();

        assert_eq!(report.chunk_wall.len(), 3);
        assert_eq!(report.checked, [true, false, true]);
        assert_eq!(report.by_call.len(), 4);
        assert_eq!(report.by_call.iter().map(|t| t.device_us).collect::<Vec<_>>(), [300, 750, 1200, 150]);
        assert_eq!(report.part(Part::Vision).device_us, 1500);
        assert_eq!(report.part(Part::Lm).device_us, 750);
        assert_eq!(report.part(Part::Head).device_us, 150);
        assert_eq!(report.part(Part::Vl).device_us, 0);
        assert_eq!(report.part(Part::Dit).device_us, 0);
        assert_eq!(report.total().device_us, 2400);
        assert!((report.total().device_ms() - 2.4).abs() < 1e-12);
        assert!(report.total().wall_ms() >= 0.0);

        let sum_calls_wall: Duration = report.by_call.iter().map(|t| t.wall).sum();
        let sum_parts_wall: Duration = report.by_part.iter().map(|t| t.wall).sum();
        let sum_chunks_wall: Duration = report.chunk_wall.iter().copied().sum();
        assert_eq!(sum_calls_wall, sum_parts_wall);
        assert_eq!(report.total().wall, sum_calls_wall);
        assert_eq!(report.part(Part::Vision).wall, report.by_call[0].wall + report.by_call[2].wall);
        assert_eq!(report.part(Part::Lm).wall, report.by_call[1].wall);
        assert_eq!(report.part(Part::Head).wall, report.by_call[3].wall);
        assert!(sum_chunks_wall >= sum_calls_wall);

        // Middle chunk skips hashing under FirstAndLast and None, but fails under All.
        let run_corrupt_chunk = |bad_chunk: usize, check: Check| {
            let mut seen = 0usize;
            replay(
                &list,
                list.graphs(),
                |call, input, outputs| {
                    let chunk = seen / list.calls().len();
                    seen += 1;
                    let mut out = fake_tile_output(call.first_graph, input);
                    if chunk == bad_chunk && call.index == 0 {
                        out[0] ^= 1;
                    }
                    outputs[0] = out;
                    Ok(1)
                },
                ReplayOptions { check, chunks: 3 },
            )
        };
        assert!(run_corrupt_chunk(1, Check::FirstAndLast).is_ok());
        assert!(run_corrupt_chunk(1, Check::None).is_ok());
        assert!(run_corrupt_chunk(1, Check::All).is_err());
        assert!(run_corrupt_chunk(2, Check::FirstAndLast).is_err());
        assert!(run_corrupt_chunk(2, Check::None).is_ok());
    }

    #[test]
    fn strict_reader_rejects_malformed_inputs() {
        let dir = TempDir::new("strict-reader");
        record_sample(dir.path());
        let calls_path = dir.path().join(CALLS_FILE);
        let original = fs::read_to_string(&calls_path).unwrap();

        // Wrong header.
        let wrong_header = original.replacen("call-list v1\n", "call-list v2\n", 1);
        fs::write(&calls_path, rehash_calls(&wrong_header)).unwrap();
        assert!(CallList::open(dir.path()).is_err());

        // Unknown part.
        let unknown_part = original.replacen(" vision ", " mlp ", 1);
        fs::write(&calls_path, rehash_calls(&unknown_part)).unwrap();
        assert!(CallList::open(dir.path()).is_err());

        // Invalid graph name.
        let bad_name = original.replacen("vision_patch.0", "vision/patch", 1);
        fs::write(&calls_path, rehash_calls(&bad_name)).unwrap();
        assert!(CallList::open(dir.path()).is_err());

        // Trailing data after end line.
        fs::write(&calls_path, format!("{original}extra\n")).unwrap();
        assert!(CallList::open(dir.path()).is_err());
        fs::write(&calls_path, format!("{original}\n")).unwrap();
        assert!(CallList::open(dir.path()).is_err());

        let h = format_hex(&sha256(b"x"));
        let list = |graph: &str, calls: &str, inputs: usize| {
            let zeros = vec![0u8; inputs];
            let text = format!(
                "call-list v1\ngraphs 1\n{graph}\n{calls}\ninputs {inputs} {}\nend {h}\n",
                format_hex(&sha256(&zeros))
            );
            parse_call_list(&rehash_calls(&text), zeros)
        };
        let graph = format!("graph 0 g0 1 {h}");
        let two =
            |a: &str, b: &str| format!("calls 2\ncall 0 vision 0 0 1 {a} 1 4:{h}\ncall 1 vision 1 0 1 {b} 1 4:{h}");
        let good = list(&graph, &two("0 8", "8 4"), 12).unwrap();
        assert!(
            replay(&good, good.graphs(), run_deterministic, ReplayOptions { check: Check::All, chunks: 0 }).is_err()
        );
        let one = |output: &str| format!("calls 1\ncall 0 vision 0 0 1 0 4 1 {output}");
        for (graph, calls, inputs, message) in [
            (graph.clone(), two("0 8", "0 4"), 8, "overlapping unequal"),
            (graph.clone(), two("0 8", "4 4"), 8, "overlapping unequal"),
            (graph.clone(), two("0 4", "8 4"), 12, "non-contiguous"),
            (graph.clone(), "calls 0".into(), 0, "no calls"),
            (graph.clone(), one(&h), 4, "expected BYTES:SHA256"),
            (graph.clone(), one(&format!("04:{h}")), 4, "invalid output bytes"),
            (graph.clone(), one(&format!("0:{h}")), 4, "empty output"),
            (format!("graph 1 g0 1 {h}"), one(&format!("4:{h}")), 4, "out of order"),
            (format!("graph 0 g0 1 {}", h.to_ascii_uppercase()), one(&format!("4:{h}")), 4, "lowercase"),
        ] {
            let err = list(&graph, &calls, inputs).unwrap_err().to_string();
            assert!(err.contains(message), "{message}: {err}");
        }

        // Dropped recorder leaves no final or temporary files.
        let drop_dir = TempDir::new("drop-recorder");
        {
            let mut rec = Recorder::create(drop_dir.path(), sample_graphs()).unwrap();
            rec.call(Part::Vision, 0, 0, 1, 1, b"abc", &[b"out"]).unwrap();
        }
        assert_eq!(fs::read_dir(drop_dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn a_runner_that_returns_too_little_is_refused_even_without_hash_checks() {
        let dir = TempDir::new("short-runner");
        record_sample(dir.path());
        let list = CallList::open(dir.path()).unwrap();
        for check in [Check::None, Check::FirstAndLast, Check::All] {
            // the middle chunk, the one without hash checks, does nothing
            for damage in ["no outputs", "empty outputs", "one byte short", "one output too many"] {
                let mut seen = 0;
                let result = replay(
                    &list,
                    list.graphs(),
                    |call, input, outputs| {
                        run_deterministic(call, input, outputs)?;
                        if seen / list.calls().len() == 1 {
                            match damage {
                                "no outputs" => outputs.clear(),
                                "empty outputs" => outputs.iter_mut().for_each(Vec::clear),
                                "one byte short" => drop(outputs[0].pop()),
                                _ => outputs.push(Vec::new()),
                            }
                        }
                        seen += 1;
                        Ok(1)
                    },
                    ReplayOptions { check, chunks: 3 },
                );
                let err = result.unwrap_err().to_string();
                assert!(
                    err.contains("chunk 1 call 0") && err.contains("the runner returned"),
                    "{check:?} {damage}: {err}"
                );
            }
        }
    }

    #[test]
    fn other_graphs_than_the_recorded_ones_are_refused() {
        let dir = TempDir::new("other-graphs");
        record_sample(dir.path());
        let list = CallList::open(dir.path()).unwrap();
        let mut changed = sample_graphs();
        changed[2].sha256[0] ^= 1;
        for graphs in [changed, sample_graphs()[..3].to_vec(), [sample_graphs(), sample_graphs()].concat()] {
            let run = |_: &Call, _: &[u8], _: &mut Vec<Vec<u8>>| panic!("nothing may run");
            let err = replay(&list, &graphs, run, ReplayOptions::default()).unwrap_err().to_string();
            assert!(err.contains("is not the recorded one"), "{err}");
        }
    }

    #[test]
    fn a_failed_recording_leaves_no_valid_old_one() {
        let dir = TempDir::new("old-recording");
        record_sample(dir.path());
        assert!(Recorder::create(dir.path(), sample_graphs()).unwrap().finish().is_err(), "a recording without calls");
        let mut rec = Recorder::create(dir.path(), sample_graphs()).unwrap();
        assert!(rec.call(Part::Lm, 0, 1, 2, 1, b"x", &[b"y", b""]).unwrap_err().to_string().contains("empty"));
        drop(rec);
        assert!(CallList::open(dir.path()).is_err());
    }
}
