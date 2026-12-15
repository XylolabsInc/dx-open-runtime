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
    require(m.commands != 0 && u64::from(m.commands) * 960 == u64::from(m.rmap.size), "command count")?;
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
    Ok(m)
}

/// Open and parse a model file.
pub fn inspect(path: &Path) -> Result<Model> {
    parse(&mut Container::open(path)?)
}
