// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Reader for DX-COM DXNN v9 single-NPU-graph models (M1A, 4K MAC). A model may also start
//! with CPU graphs that only feed the NPU graph (a `Cast` of a uint8 input); only the NPU
//! graph is described and the host supplies its inputs directly.

pub mod container;
pub mod json;
pub mod tensor;

pub use container::{Blob, Container, crc32};
pub use json::Json;
pub use tensor::{DType, Tensor};

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

/// A rejected or unreadable model. `invalid_argument` errors come from size checks on
/// caller buffers rather than from the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub message: String,
    pub invalid_argument: bool,
}

impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into(), invalid_argument: false }
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        Self { message: message.into(), invalid_argument: true }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.invalid_argument { f.write_str(&self.message) } else { write!(f, "DXNN v9: {}", self.message) }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn require(ok: bool, what: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(Error::new(what)) }
}

const COMMAND_BYTES: u32 = 960;

/// One compiled NPU graph: command and weight sections plus activation layout.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Model {
    pub rmap: Blob,
    pub weight: Blob,
    pub commands: u32,
    pub input_bytes: u32,
    pub output_bytes: u32,
    pub output_arena: u32,
    pub inputs: Vec<Tensor>,
    pub outputs: Vec<Tensor>,
}

/// Parse the model description of an opened container.
pub fn parse(file: &mut Container) -> Result<Model> {
    Ok(parse_with_info(file)?.0)
}

fn parse_with_info(file: &mut Container) -> Result<(Model, Json)> {
    let header = file.header()?;
    let data = header.get("data")?;
    let graph = file.metadata(data.get("graph_info")?)?;
    let nodes = graph.get("graphs")?.list()?;
    let order = graph.get("toposort_order")?.list()?;
    require(!nodes.is_empty() && nodes.len() == order.len(), "graph order")?;
    let mut devices = Vec::with_capacity(nodes.len());
    for n in nodes {
        devices.push(n.get("device")?.str()?);
    }
    let npu = nodes.len() - 1;
    require(
        devices[npu] == "NPU"
            && devices[..npu].iter().all(|&d| d == "CPU")
            && nodes[npu].get("name")?.str()? == order[npu].str()?,
        "expected one NPU graph",
    )?;
    let name = order[npu].str()?;
    let compiled = data.get("compiled_data")?.get("M1A_4K")?.get(name)?;
    let info = file.metadata(compiled.get("rmap_info")?)?;
    require(
        info.get("name")?.str()? == name && info.get("version")?.get("npu")?.str()? == "M1A_4K",
        "incompatible rmap",
    )?;
    let mut m = Model {
        rmap: file.section(compiled.get("rmap")?, "bytes")?,
        weight: file.section(compiled.get("weight")?, "bytes")?,
        commands: info.get("counts")?.get("cmd")?.u32()?,
        ..Model::default()
    };
    require(
        m.commands != 0 && u64::from(m.commands) * u64::from(COMMAND_BYTES) == u64::from(m.rmap.size),
        "command count",
    )?;
    let mut sizes = BTreeMap::new();
    for mem in info.get("memory")?.list()? {
        require(
            mem.get("type")?.str()? == "DRAM"
                && mem.get("offset")?.u32()? == 0
                && sizes.insert(mem.get("name")?.str()?.to_owned(), mem.get("size")?.u32()?).is_none(),
            "memory map",
        )?;
    }
    let size = |k: &str| sizes.get(k).copied().ok_or_else(|| Error::new("memory regions"));
    require(
        sizes.len() == 5 && size("RMAP")? == m.rmap.size && size("WEIGHT")? == m.weight.size && size("TEMP")? == 0,
        "memory regions",
    )?;
    m.input_bytes = size("INPUT")?;
    m.output_arena = size("OUTPUT")?;
    require(m.input_bytes.is_multiple_of(64) && m.output_arena.is_multiple_of(64), "arena alignment")?;
    let tensors = |key: &str, region: &str, limit: u32| -> Result<Vec<Tensor>> {
        // The NPU graph's own tensor names (the model's when it has no CPU graphs).
        let mut names = Vec::new();
        if npu == 0 {
            for n in graph.get(key)?.list()? {
                names.push(n.str()?);
            }
        } else {
            for n in nodes[npu].get(key)?.list()? {
                names.push(n.get("name")?.str()?);
            }
        }
        let mut result: Vec<Tensor> = Vec::new();
        for j in info.get(key)?.list()? {
            let t = tensor::tensor(j, region, limit)?;
            let count = names.iter().filter(|&&n| n == t.name).count();
            require(count == 1, &format!("graph tensor {}", t.name))?;
            for prev in &result {
                require(
                    prev.name != t.name && (prev.offset + prev.bytes <= t.offset || t.offset + t.bytes <= prev.offset),
                    "duplicate or overlapping tensor",
                )?;
            }
            result.push(t);
        }
        require(!result.is_empty() && result.len() == names.len(), "graph tensor count")?;
        Ok(result)
    };
    m.inputs = tensors("inputs", "INPUT", m.input_bytes)?;
    m.outputs = tensors("outputs", "OUTPUT", m.output_arena)?;
    m.output_bytes = m.outputs.iter().map(|t| t.offset + t.bytes).max().unwrap_or(0);
    Ok((m, info))
}

/// Open and parse a model file.
pub fn inspect(path: &Path) -> Result<Model> {
    parse(&mut Container::open(path)?)
}

/// The internal INT8 conversion of a DX-COM 2.5.1 FP32 row graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowInputConversion {
    pub inv: f32,
    pub off: f32,
    /// Radius of the largest symmetric interval inside the representable input range.
    pub radius: f32,
}

impl RowInputConversion {
    fn checked(inv: f32, off: f32) -> Result<Self> {
        let lo = (-128.0 - off) / inv;
        let hi = (127.0 - off) / inv;
        require(
            inv.is_finite() && inv > 0.0 && off.is_finite() && lo.is_finite() && hi.is_finite() && lo < 0.0 && hi > 0.0,
            "invalid INT8 input conversion",
        )?;
        Ok(Self { inv, off, radius: (-lo).min(hi) })
    }
}

/// Host encoder for a VLA FORMATTED row tensor. Values in rmap_info.vla_input are FP32 bit patterns.
#[derive(Clone, Debug, PartialEq)]
pub enum VlaRowInput {
    Single(RowInputConversion),
    Projection2 { grid: RowInputConversion, low_gain: f32 },
}

impl VlaRowInput {
    pub fn planes(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Projection2 { .. } => 2,
        }
    }
}

/// Inspect the VLA INT8 encoder contract and its tensor without opening a device.
/// Legacy FP32 row graphs have no host encoder metadata.
pub fn inspect_vla_row(path: &Path, logical_input: usize) -> Result<(Model, Option<VlaRowInput>)> {
    let mut file = Container::open(path)?;
    let (model, info) = parse_with_info(&mut file)?;
    let meta = info.field("vla_input");
    if !model.inputs.iter().any(|t| t.dtype == DType::I8) {
        require(meta.is_null(), "VLA host encoder requires a FORMATTED INT8 input")?;
        return Ok((model, None));
    }
    let ([t], [out]) = (model.inputs.as_slice(), model.outputs.as_slice()) else {
        return Err(Error::new("VLA FORMATTED graphs require one input and one output"));
    };
    require(
        meta.get("version")?.u32()? == 1 && meta.get("logical_input")?.u32()? as usize == logical_input,
        "VLA input metadata version or logical width",
    )?;
    let word = |key| meta.get(key)?.u32().map(f32::from_bits);
    let inv = word("inv_bits")?;
    let encoding = match meta.get("kind")?.str()? {
        "single" => VlaRowInput::Single(RowInputConversion::checked(inv, word("off_bits")?)?),
        "projection2" => {
            let grid = RowInputConversion::checked(inv, word("off_bits")?)?;
            let low_gain = word("low_gain_bits")?;
            require(
                grid.radius >= 1.0 && grid.inv * grid.radius >= 126.0 && low_gain == 33.0 / 8192.0,
                "invalid VLA projection plane grid or low-plane gain",
            )?;
            VlaRowInput::Projection2 { grid, low_gain }
        }
        _ => return Err(Error::new("unknown VLA input encoder kind")),
    };
    let planes = encoding.planes();
    require(
        t.dtype == DType::I8
            && t.blocked
            && t.transpose
            && t.batch == 1
            && t.channels == logical_input.next_multiple_of(64)
            && t.shape == [1, t.channels as u32, planes as u32, out.rows as u32]
            && t.rows == planes * out.rows
            && t.stride == t.channels
            && t.offset == 0
            && t.bytes == model.input_bytes
            && out.dtype == DType::F32
            && out.batch == 1
            && out.offset == 0
            && out.stride == out.channels * 4,
        "invalid VLA FORMATTED row tensor or FP32 output",
    )?;
    // The first command of each supported host-encoded graph is a blocked linear
    // reading the INPUT region at offset zero. Refuse an internal FP32 converter.
    let mut bytes = [0; COMMAND_BYTES as usize];
    file.read(Blob { offset: model.rmap.offset, size: COMMAND_BYTES }, &mut bytes)?;
    let words = bytes.as_chunks::<4>().0;
    let get = |i| u32::from_le_bytes(words[i]);
    require(
        get(0) == 0x2008
            && get(2) == 0
            && get(136) == 0
            && get(134) >> 30 == 1
            && words[..237].iter().fold(0, |sum, b| sum ^ u32::from_le_bytes(*b)) == get(237)
            && get(238) == 0
            && get(239) == 0,
        "invalid VLA FORMATTED input command",
    )?;
    Ok((model, Some(encoding)))
}

/// Inspect an FP32 row graph and read its internal conversion. The caller supplies a graph
/// compiled for the row projection contract, with input conversion in rmap command zero.
pub fn inspect_row_conversion(path: &Path) -> Result<(Model, RowInputConversion)> {
    let mut file = Container::open(path)?;
    let model = parse(&mut file)?;
    // `parse` only accepts an FP32 output with FLOAT32 encoding and null scale/bias.
    let fp32 = |tensors: &[Tensor]| matches!(tensors, [t] if t.dtype == DType::F32);
    require(fp32(&model.inputs) && fp32(&model.outputs), "expected one unquantized FP32 input and output")?;

    // M1A commands are 960 bytes each. Words 17 and 18 of command zero (zero-based)
    // are little-endian FP32 INV and OFF, at byte offsets 68 and 72 in the rmap.
    const INV_WORD: u64 = 17;
    let mut words = [0; 8];
    file.read(Blob { offset: model.rmap.offset + 4 * INV_WORD, size: 8 }, &mut words)?;
    let (words, _) = words.as_chunks::<4>();
    let (inv, off) = (f32::from_le_bytes(words[0]), f32::from_le_bytes(words[1]));
    let lo = (-128.0 - off) / inv;
    let hi = (127.0 - off) / inv;
    require(
        inv.is_finite() && inv > 0.0 && off.is_finite() && lo.is_finite() && hi.is_finite() && lo < 0.0 && hi > 0.0,
        "invalid INT8 input conversion in rmap command 0 words 17/18",
    )?;
    Ok((model, RowInputConversion { inv, off, radius: (-lo).min(hi) }))
}
