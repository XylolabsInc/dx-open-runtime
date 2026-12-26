// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Weight widths of DX-M1 command streams, checked against `xylo_ext` quantization metadata and
//! against a pack's `quant.json`.
//!
//! A command stream (the `rmap` section of a DXNN v9 graph) is a sequence of 240-word commands of
//! little-endian 32-bit words. A command fetches weights on PE0 when word 130 is `0x4001` and word
//! 131 is not zero, and on PE1 when word 215 is `0x4001` and word 216 is not zero. Bits 7:3 of word
//! 125 (PE0) or 210 (PE1) hold the width of that fetch in bits: 8 for INT8, and 7, 6, 5, 4 and 2 for
//! packed weights; for even widths this equals width / 2 in bits 4-7 (dx-open-compiler `FORMAT.md`
//! section 3a). Widths 3 and 1 do not decode on DX-M1 and are refused.
//!
//! Only weight tiles are held to the metadata, counted by the compiler packer's rule (`m1a_pack`
//! `Tile::ok`): the two halves of the length word are equal, the tile's output channels `n` (low half
//! of word 94 / 179) are a positive multiple of 64, and `n x K x bits == 8 x 64 x length` with `K`
//! the input rows (high half of word 99 / 184). An INT8 tile whose graph stores fewer than 64 outputs
//! names 16, 32 or 48 of them in bits 12:11 of the control word (1, 2 or 3) and loads only those rows. Other fetches, raw loads such as RMSNorm gamma, stay
//! INT8 and are not counted. A fetch with a packed width (W2 to W7) that is not a weight tile is
//! an inconsistent weight fetch and an error, as `dxcc validate` reports it.

use crate::schema::{ImatrixRef, QuantExt, WeightBits};
use crate::xylo_ext::xylo_ext_from_header;
use crate::{Error, Result};
use dxnn::Container;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};

/// Words per command.
pub const COMMAND_WORDS: usize = 240;
/// Weight widths DX-M1 decodes, in bits.
pub const WIDTHS: [u8; 6] = [2, 4, 5, 6, 7, 8];
/// Bytes per command.
pub const COMMAND_BYTES: usize = COMMAND_WORDS * 4;
/// File name of a pack's projection-group widths.
pub const QUANT_FILE: &str = "quant.json";
/// `quant.json` version of packs without an on-NPU rotation.
pub const QUANT_FILE_VERSION: u32 = 1;
/// `quant.json` version of packs that rotate the `down` input on the NPU ([`DownRotation`]). Only
/// loaders that run the rotation graphs accept it ([`verify_load_file`]); [`verify_load`] refuses it.
pub const QUANT_FILE_VERSION_DOWN_ROTATION: u32 = 3;

/// Descriptor class of a weight fetch (words 130 and 215).
const FETCH: u32 = 0x4001;
/// Fetch lengths count 64-byte units.
const FETCH_UNIT: u32 = 64;
/// Per PE: the fetch descriptor, length and width control words, then the words holding a tile's
/// output channels (low half) and input rows (high half).
const SLOTS: [(usize, usize, usize, usize, usize); 2] = [(130, 131, 125, 94, 99), (215, 216, 210, 179, 184)];
/// Output channels per tile group.
const LANES: u64 = 64;
/// Outputs per count in a control word's bits 12:11 (words 125 and 210): a tile that loads part of
/// an output group.
const PARTIAL: u64 = 16;
const GIB: f64 = (1u64 << 30) as f64;

/// One weight fetch of one command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightFetch {
    /// Index of the command in the graph's command stream.
    pub command: usize,
    /// 0 for PE0 (words 125, 130, 131), 1 for PE1 (words 210, 215, 216).
    pub pe: u8,
    /// Weight width in bits: 2, 4, 5, 6, 7 or 8.
    pub bits: u8,
    /// Bytes the fetch loads: the high half of the length word, in 64-byte units.
    pub bytes: u32,
    /// A weight tile by the packer's rule (see the module documentation); only tiles are checked.
    pub tile: bool,
}

impl WeightFetch {
    /// Weights in the fetched bytes.
    pub fn weights(&self) -> u64 {
        u64::from(self.bytes) * 8 / u64::from(self.bits)
    }
}

/// Every weight fetch of a command stream, in command order, PE0 before PE1.
///
/// Fails when the stream is not a whole number of 960-byte commands, when a fetching command's width
/// field is not 2, 4, 5, 6, 7 or 8, or when a fetch with a packed width (not INT8) is not a weight
/// tile.
pub fn weight_fetches(rmap: &[u8]) -> Result<Vec<WeightFetch>> {
    if !rmap.len().is_multiple_of(COMMAND_BYTES) {
        return Err(Error::format(format!(
            "command stream of {} bytes is not a multiple of {COMMAND_BYTES}",
            rmap.len()
        )));
    }
    let mut fetches = Vec::new();
    for (command, bytes) in rmap.as_chunks::<COMMAND_BYTES>().0.iter().enumerate() {
        let words = bytes.as_chunks::<4>().0;
        let word = |i: usize| u32::from_le_bytes(words[i]);
        for (pe, &(fetch, len, ctrl, outputs, rows)) in SLOTS.iter().enumerate() {
            if word(fetch) != FETCH || word(len) == 0 {
                continue;
            }
            // Bits 7:3 hold the width. Bits 10:8 are read too, so a graph that sets one is refused.
            let field = (word(ctrl) >> 3) & 0xFF;
            let Some(bits) = WIDTHS.into_iter().find(|&b| u32::from(b) == field) else {
                return Err(Error::format(format!(
                    "command {command} PE{pe}: weight width field {field} in word {ctrl} (2, 4, 5, 6, 7 or 8 bits)"
                )));
            };
            let (high, low) = (word(len) >> 16, word(len) & 0xFFFF);
            let (n, k) = (u64::from(word(outputs) & 0xFFFF), u64::from(word(rows) >> 16));
            let loaded = u64::from(FETCH_UNIT) * u64::from(high);
            let part = PARTIAL * u64::from((word(ctrl) >> 11) & 3);
            let partial = bits == 8 && part != 0 && n == LANES && k > 0 && loaded == part * k;
            let tile =
                high == low && n > 0 && n.is_multiple_of(LANES) && (n * k * u64::from(bits) == 8 * loaded || partial);
            if bits != 8 && !tile {
                return Err(Error::format(format!(
                    "command {command} PE{pe}: inconsistent weight fetch: W{bits} width field, but not a weight tile \
                     (length halves {high} and {low} units, {n} outputs x {k} input rows)"
                )));
            }
            fetches.push(WeightFetch { command, pe: pe as u8, bits, bytes: high * FETCH_UNIT, tile });
        }
    }
    Ok(fetches)
}

/// The distinct widths of a graph's weight tiles, in bits.
pub fn tile_widths(fetches: &[WeightFetch]) -> BTreeSet<u8> {
    fetches.iter().filter(|f| f.tile).map(|f| f.bits).collect()
}

/// `W4,W6`, narrowest first; `-` for a graph without weight tiles.
pub fn format_widths(widths: &BTreeSet<u8>) -> String {
    if widths.is_empty() {
        return "-".to_owned();
    }
    widths.iter().map(|b| format!("W{b}")).collect::<Vec<_>>().join(",")
}

fn mismatch(f: &WeightFetch, want: WeightBits, source: &str) -> Error {
    Error::invalid(format!(
        "command {} PE{} fetches W{} weights; {source} declares W{}",
        f.command,
        f.pe,
        f.bits,
        want.bits()
    ))
}

/// Check a graph's weight tiles against its `xylo_ext` quantization section. Fetches that are not
/// weight tiles are not counted.
///
/// - Each block with `cmd_range = Some([a, b])` requires every tile of commands `a..=b` to have
///   the block's `weight_bits`; `tile_indices` index the graph's tiles in command order, PE0 before
///   PE1; a block with neither covers the whole graph.
/// - Tiles no block covers must have `default_bits` when it is set. Without blocks, every tile
///   must have `default_bits`.
/// - A section that names a width (a block or `default_bits`) on a graph without weight tiles is an
///   error.
///
/// Also runs [`QuantExt::validate`]. Errors name the command, the PE and both widths.
pub fn verify_quant(ext: &QuantExt, fetches: &[WeightFetch]) -> Result<()> {
    ext.validate()?;
    if ext.blocks.is_empty() && ext.default_bits.is_none() {
        return Ok(());
    }
    let fetches: Vec<&WeightFetch> = fetches.iter().filter(|f| f.tile).collect();
    if fetches.is_empty() {
        return Err(Error::invalid("the quant section names weight widths, but the graph has no weight tiles"));
    }
    let mut covered = vec![false; fetches.len()];
    for block in &ext.blocks {
        let want = block.weight_bits;
        let source = format!("quant block {}", block.name);
        let mut check = |i: usize| -> Result<()> {
            covered[i] = true;
            if fetches[i].bits == want.bits() { Ok(()) } else { Err(mismatch(fetches[i], want, &source)) }
        };
        if let Some([first, last]) = block.cmd_range {
            let range = first as usize..=last as usize;
            for i in (0..fetches.len()).filter(|&i| range.contains(&fetches[i].command)) {
                check(i)?;
            }
        }
        for &tile in &block.tile_indices {
            if tile as usize >= fetches.len() {
                return Err(Error::invalid(format!(
                    "{source}: tile index {tile} is past the graph's {} weight tiles",
                    fetches.len()
                )));
            }
            check(tile as usize)?;
        }
        if block.cmd_range.is_none() && block.tile_indices.is_empty() {
            for i in 0..fetches.len() {
                check(i)?;
            }
        }
    }
    if let Some(want) = ext.default_bits {
        for (f, _) in fetches.iter().zip(&covered).filter(|(_, c)| !**c) {
            if f.bits != want.bits() {
                return Err(mismatch(f, want, "default_bits"));
            }
        }
    }
    Ok(())
}

fn at(path: &Path, e: Error) -> Error {
    Error { kind: e.kind, message: format!("{}: {}", path.display(), e.message) }
}

fn read_fetches(file: &mut Container, path: &Path) -> Result<(dxnn::Model, Vec<WeightFetch>)> {
    let model = dxnn::parse(file).map_err(|e| at(path, Error::format(e.to_string())))?;
    let mut rmap = vec![0; model.rmap.size as usize];
    file.read(model.rmap, &mut rmap).map_err(|e| at(path, Error::io(e.to_string())))?;
    let fetches = weight_fetches(&rmap).map_err(|e| at(path, e))?;
    Ok((model, fetches))
}

/// Weight fetches, section sizes and `xylo_ext` quantization section of one `.dxnn` graph.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphQuant {
    pub path: PathBuf,
    pub commands: u32,
    pub rmap_bytes: u32,
    /// The weight section: packed weights plus FP32 scales and biases.
    pub weight_bytes: u32,
    pub fetches: Vec<WeightFetch>,
    pub quant: Option<QuantExt>,
}

impl GraphQuant {
    /// Read a graph's command stream and `xylo_ext` quantization section.
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = Container::open(path).map_err(|e| Error::io(e.to_string()))?;
        let (header, text) = file.header_with_text().map_err(|e| at(path, Error::format(e.to_string())))?;
        let quant = xylo_ext_from_header(&mut file, &header, &text).map_err(|e| at(path, e))?.and_then(|x| x.quant);
        let (model, fetches) = read_fetches(&mut file, path)?;
        Ok(Self {
            path: path.to_owned(),
            commands: model.commands,
            rmap_bytes: model.rmap.size,
            weight_bytes: model.weight.size,
            fetches,
            quant,
        })
    }

    /// Widths of the weight tiles.
    pub fn widths(&self) -> BTreeSet<u8> {
        tile_widths(&self.fetches)
    }

    /// Number of weight tiles among the fetches.
    pub fn tiles(&self) -> usize {
        self.fetches.iter().filter(|f| f.tile).count()
    }

    /// [`verify_quant`] when the graph has a quantization section; errors name the file.
    pub fn verify(&self) -> Result<()> {
        match &self.quant {
            Some(q) => verify_quant(q, &self.fetches).map_err(|e| at(&self.path, e)),
            None => Ok(()),
        }
    }
}

/// Check the `xylo_ext` quantization section of each graph a loader is about to upload against the
/// graph's command stream; returns how many graphs had one. A graph without `xylo_ext` or without
/// `quant` costs one header read. Files that do not open or whose header is invalid are skipped:
/// the loader reports those itself, as it does without this check.
pub fn verify_graphs<I>(graphs: I) -> Result<usize>
where
    I: IntoIterator,
    I::Item: AsRef<Path>,
{
    let mut seen = BTreeSet::new();
    let mut checked = 0;
    for graph in graphs {
        let path = graph.as_ref();
        if !seen.insert(path.to_owned()) {
            continue;
        }
        let Ok(mut file) = Container::open(path) else { continue };
        let Ok((header, text)) = file.header_with_text() else { continue };
        let Some(quant) =
            xylo_ext_from_header(&mut file, &header, &text).map_err(|e| at(path, e))?.and_then(|x| x.quant)
        else {
            continue;
        };
        let (_, fetches) = read_fetches(&mut file, path)?;
        verify_quant(&quant, &fetches).map_err(|e| at(path, e))?;
        checked += 1;
    }
    Ok(checked)
}

/// The checks a loader runs before it opens the device: [`verify_graphs`] on `graphs`, then, when
/// `pack` holds [`QUANT_FILE`], [`QuantFile::verify`] with group names resolved in `graph_dirs`
/// (the graph directory, then for example a separate prefill directory). Returns the `quant.json`
/// summary when there is one.
pub fn verify_load<I, P>(pack: &Path, graph_dirs: &[P], graphs: I) -> Result<Option<QuantSummary>>
where
    I: IntoIterator,
    I::Item: AsRef<Path>,
    P: AsRef<Path>,
{
    match verify_load_file(pack, graph_dirs, graphs)? {
        Some((_, q)) if q.down_rotation.is_some() => Err(Error::invalid(format!(
            "{QUANT_FILE} version {QUANT_FILE_VERSION_DOWN_ROTATION}: the pack rotates the down input on the NPU, \
             which this loader does not run"
        ))),
        loaded => Ok(loaded.map(|(summary, _)| summary)),
    }
}

/// [`verify_load`] for loaders that run a [`DownRotation`]: also accepts a version-3 pack, and returns
/// the parsed file with the summary.
pub fn verify_load_file<I, P>(pack: &Path, graph_dirs: &[P], graphs: I) -> Result<Option<(QuantSummary, QuantFile)>>
where
    I: IntoIterator,
    I::Item: AsRef<Path>,
    P: AsRef<Path>,
{
    verify_graphs(graphs)?;
    let file = pack.join(QUANT_FILE);
    if !file.is_file() {
        return Ok(None);
    }
    let q = QuantFile::read(&file)?;
    let summary = q.verify(graph_dirs)?;
    Ok(Some((summary, q)))
}

/// A pack's `quant.json`: the weight width of every projection group, as the compiler's
/// `tools/llm/qwen3_plus.py` writes it. Unknown keys are ignored.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantFile {
    pub version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// Group name to weight width in bits (see [`group_graphs`] for the files of a group).
    pub bits: BTreeMap<String, u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imatrix: Option<ImatrixRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<String>,
    /// The on-NPU `down` rotation (version 3 only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub down_rotation: Option<DownRotation>,
}

/// The on-NPU `down` rotation of a version-3 pack (dx-open-compiler `qwen3_plus.py build --rotate-down`).
/// Per layer the host splits the SwiGLU product into two INT8 planes, `hi = rint(v)` and
/// `lo = rint(plane_scale * (v - hi))` with `v = x * 127 / max|x|`, runs each plane through W2 graphs that
/// hold Walsh-Hadamard blocks exactly, and feeds `mlp_out` the combined result. The signs of the
/// rotation are folded into the `up` rows, so the host applies none.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DownRotation {
    pub version: u32,
    pub planes: u32,
    pub plane_scale: f64,
    /// The rotation graphs' input conversion (`q = rint(x * inv + off)`).
    pub inv: f64,
    pub off: f64,
    /// Rotation graph file stem to its width (input and output channels).
    pub graph_widths: BTreeMap<String, usize>,
    /// One entry per decoder layer.
    pub layers: Vec<DownRotationLayer>,
}

/// One layer of a [`DownRotation`]: the Hadamard block size and the graphs that cover the FFN
/// channels in order (block 0 and no graphs: the layer is not rotated).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DownRotationLayer {
    pub block: usize,
    pub graphs: Vec<String>,
}

impl DownRotation {
    /// Version 1, two planes at scale 256, a finite conversion, plain file stems declared as W2 groups,
    /// power-of-two blocks dividing every graph of their layer.
    pub fn validate(&self, bits: &BTreeMap<String, u8>) -> Result<()> {
        let bad = |what: String| Err(Error::invalid(format!("{QUANT_FILE} down_rotation: {what}")));
        if self.version != 1 || self.planes != 2 || self.plane_scale != 256.0 {
            return bad(format!(
                "version {}, {} planes at scale {} (this runtime runs version 1, 2 planes at scale 256)",
                self.version, self.planes, self.plane_scale
            ));
        }
        if !(self.inv.is_finite() && self.inv > 0.0 && self.off.is_finite()) {
            return bad(format!("input conversion inv {} off {}", self.inv, self.off));
        }
        for (name, &width) in &self.graph_widths {
            if name.is_empty() || name.starts_with('.') || name.contains(['/', '\\']) {
                return bad(format!("graph name {name:?} is not a file stem"));
            }
            if width == 0 || bits.get(name) != Some(&2) {
                return bad(format!("graph {name}: width {width}, declared {:?} bits (W2 expected)", bits.get(name)));
            }
        }
        for (i, layer) in self.layers.iter().enumerate() {
            if (layer.block == 0) != layer.graphs.is_empty() || (layer.block != 0 && !layer.block.is_power_of_two()) {
                return bad(format!("layer {i}: block {} with {} graphs", layer.block, layer.graphs.len()));
            }
            for g in &layer.graphs {
                match self.graph_widths.get(g) {
                    Some(&w) if w % layer.block == 0 => {}
                    w => {
                        return bad(format!(
                            "layer {i}: graph {g} (width {w:?}) does not hold blocks of {}",
                            layer.block
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Layers that rotate.
    pub fn rotated_layers(&self) -> usize {
        self.layers.iter().filter(|l| l.block != 0).count()
    }
}

impl QuantFile {
    pub fn parse(text: &str) -> Result<Self> {
        let q: Self = serde_json::from_str(text).map_err(|e| Error::format(format!("{QUANT_FILE}: {e}")))?;
        q.validate()?;
        Ok(q)
    }

    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
        Self::parse(&text).map_err(|e| at(path, e))
    }

    /// The version is 1, or 3 with a valid [`DownRotation`]; group names are plain file stems, widths are 2, 4, 5, 6, 7 or 8 bits, and the
    /// importance matrix reference is valid.
    pub fn validate(&self) -> Result<()> {
        match (self.version, &self.down_rotation) {
            (QUANT_FILE_VERSION, None) => {}
            (QUANT_FILE_VERSION_DOWN_ROTATION, Some(rotation)) => rotation.validate(&self.bits)?,
            (QUANT_FILE_VERSION_DOWN_ROTATION, None) => {
                return Err(Error::invalid(format!(
                    "{QUANT_FILE} version {QUANT_FILE_VERSION_DOWN_ROTATION} without down_rotation"
                )));
            }
            (QUANT_FILE_VERSION, Some(_)) => {
                return Err(Error::invalid(format!(
                    "{QUANT_FILE} down_rotation needs version {QUANT_FILE_VERSION_DOWN_ROTATION}"
                )));
            }
            (version, _) => {
                return Err(Error::format(format!(
                    "{QUANT_FILE} version {version} (this runtime reads {QUANT_FILE_VERSION}, or \
                     {QUANT_FILE_VERSION_DOWN_ROTATION} with a down rotation)"
                )));
            }
        }
        for (name, &bits) in &self.bits {
            if name.is_empty() || name.starts_with('.') || name.contains(['/', '\\']) {
                return Err(Error::invalid(format!("{QUANT_FILE} group name {name:?} is not a file stem")));
            }
            if WeightBits::from_bits(bits).is_none() {
                return Err(Error::invalid(format!("{QUANT_FILE} group {name}: {bits} bits (2, 4, 5, 6, 7 or 8)")));
            }
        }
        if let Some(imatrix) = &self.imatrix {
            imatrix.validate()?;
        }
        Ok(())
    }

    /// Check every group: each of its graphs must exist in one of `graph_dirs` (see
    /// [`group_graphs`]) and hold only weight tiles of the group's width. Returns the summary over the
    /// groups and every problem found, in group order.
    pub fn check<P: AsRef<Path>>(&self, graph_dirs: &[P]) -> (QuantSummary, Vec<Error>) {
        self.check_with(|name| group_graphs(graph_dirs, name))
    }

    /// Like [`QuantFile::check`], resolving each logical group name through `resolve`. Callers that
    /// load sharded replacements (such as `<name>_s0.._sN.dxnn`) pass those exact shard paths so the
    /// loaded shards are checked even if an unused `<name>.dxnn` sits beside them or is absent.
    pub fn check_with(&self, mut resolve: impl FnMut(&str) -> Result<Vec<PathBuf>>) -> (QuantSummary, Vec<Error>) {
        let mut s = QuantSummary {
            method: self.method.clone(),
            imatrix: self.imatrix.as_ref().map(|i| i.sha256.clone()),
            down_rotation: self.down_rotation.as_ref().map(DownRotation::rotated_layers),
            ..QuantSummary::default()
        };
        let mut errors = Vec::new();
        for (name, &bits) in &self.bits {
            s.groups += 1;
            *s.groups_by_bits.entry(bits).or_default() += 1;
            let paths = match resolve(name) {
                Ok(paths) => paths,
                Err(e) => {
                    errors.push(e);
                    continue;
                }
            };
            for path in paths {
                let g = match GraphQuant::open(&path) {
                    Ok(g) => g,
                    Err(e) => {
                        errors.push(e);
                        continue;
                    }
                };
                s.graphs += 1;
                s.weight_bytes += u64::from(g.weight_bytes);
                s.rmap_bytes += u64::from(g.rmap_bytes);
                let tiles: Vec<&WeightFetch> = g.fetches.iter().filter(|f| f.tile).collect();
                s.fetched_bytes += tiles.iter().map(|f| u64::from(f.bytes)).sum::<u64>();
                s.weights += tiles.iter().map(|f| f.weights()).sum::<u64>();
                let problem = if tiles.is_empty() {
                    Some(format!("has no weight tiles; {QUANT_FILE} declares W{bits}"))
                } else {
                    tiles.iter().find(|f| f.bits != bits).map(|f| {
                        format!(
                            "command {} PE{} fetches W{} weights; {QUANT_FILE} declares W{bits}",
                            f.command, f.pe, f.bits
                        )
                    })
                };
                if let Some(problem) = problem {
                    errors.push(Error::invalid(format!("{QUANT_FILE} group {name}: {}: {problem}", path.display())));
                }
            }
        }
        (s, errors)
    }

    /// [`QuantFile::check`] that fails on the first problem (and counts the rest).
    pub fn verify<P: AsRef<Path>>(&self, graph_dirs: &[P]) -> Result<QuantSummary> {
        self.verify_with(|name| group_graphs(graph_dirs, name))
    }

    /// [`QuantFile::check_with`] that fails on the first problem (and counts the rest).
    pub fn verify_with(&self, resolve: impl FnMut(&str) -> Result<Vec<PathBuf>>) -> Result<QuantSummary> {
        let (summary, errors) = self.check_with(resolve);
        let mut errors = errors.into_iter();
        let Some(first) = errors.next() else { return Ok(summary) };
        let more = errors.count();
        if more == 0 {
            return Err(first);
        }
        Err(Error { kind: first.kind, message: format!("{} (and {more} more)", first.message) })
    }
}

/// Graph files of one `quant.json` group: `<name>.dxnn`, or when that file does not exist the
/// shards `<name>00.dxnn`, `<name>01.dxnn`, ... up to the first missing index (the LM head is
/// `head00.dxnn` ... `head18.dxnn`), from the first of `graph_dirs` that holds either. A group no
/// directory holds is an error.
pub fn group_graphs<P: AsRef<Path>>(graph_dirs: &[P], name: &str) -> Result<Vec<PathBuf>> {
    for dir in graph_dirs.iter().map(AsRef::as_ref) {
        let single = dir.join(format!("{name}.dxnn"));
        if single.is_file() {
            return Ok(vec![single]);
        }
        let shards: Vec<PathBuf> =
            (0usize..).map(|i| dir.join(format!("{name}{i:02}.dxnn"))).take_while(|p| p.is_file()).collect();
        if !shards.is_empty() {
            return Ok(shards);
        }
    }
    let dirs: Vec<String> = graph_dirs.iter().map(|d| d.as_ref().display().to_string()).collect();
    Err(Error::invalid(format!(
        "{QUANT_FILE} group {name}: neither {name}.dxnn nor {name}00.dxnn is in {}",
        if dirs.is_empty() { "any graph directory".to_owned() } else { dirs.join(" or ") }
    )))
}

/// Totals of a [`QuantFile::check`], printed by loaders as one line.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QuantSummary {
    pub method: Option<String>,
    pub groups: usize,
    /// Groups per weight width in bits.
    pub groups_by_bits: BTreeMap<u8, usize>,
    pub graphs: usize,
    /// Sum of the graphs' weight sections (packed weights plus FP32 scales and biases).
    pub weight_bytes: u64,
    pub rmap_bytes: u64,
    /// Bytes the graphs' weight tiles load, and the weights in them.
    pub fetched_bytes: u64,
    pub weights: u64,
    /// SHA-256 of the importance matrix, when `quant.json` names one.
    pub imatrix: Option<String>,
    /// Layers whose `down` input the NPU rotates (version 3).
    pub down_rotation: Option<usize>,
}

impl QuantSummary {
    /// Mean width of the weight tiles.
    pub fn bits_per_weight(&self) -> Option<f64> {
        (self.weights > 0).then_some(self.fetched_bytes as f64 * 8.0 / self.weights as f64)
    }
}

impl fmt::Display for QuantSummary {
    /// `quant: plus, 113 groups in 131 graphs, W8 12 / W6 61 / W4 40, 5.48 bits/weight,
    /// 1.13 GiB weights; imatrix 1a2b3c4d...`
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("quant: ")?;
        if let Some(method) = &self.method {
            write!(f, "{method}, ")?;
        }
        let count = |n: usize, what: &str| if n == 1 { format!("1 {what}") } else { format!("{n} {what}s") };
        write!(f, "{} in {}", count(self.groups, "group"), count(self.graphs, "graph"))?;
        let widths: Vec<String> = self.groups_by_bits.iter().rev().map(|(b, n)| format!("W{b} {n}")).collect();
        if !widths.is_empty() {
            write!(f, ", {}", widths.join(" / "))?;
        }
        if let Some(bpw) = self.bits_per_weight() {
            write!(f, ", {bpw:.2} bits/weight")?;
        }
        write!(f, ", {:.2} GiB weights", self.weight_bytes as f64 / GIB)?;
        if let Some(sha) = &self.imatrix {
            write!(f, "; imatrix {}...", sha.get(..8).unwrap_or(sha))?;
        }
        if let Some(layers) = self.down_rotation {
            write!(f, "; down rotation on the NPU in {} (two planes)", count(layers, "layer"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{QuantBlock, XyloExt};

    const SHA: &str = "1a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f809";

    /// A command with weight tiles `(pe, width field, 64-byte units)`: 64 output channels and the
    /// input rows that fill the length at that width.
    fn command(fetches: &[(usize, u32, u32)]) -> Vec<u8> {
        command_with(fetches, &[])
    }

    /// [`command`] plus raw loads `(pe, width field, 64-byte units)`: no tile shape.
    fn command_with(tiles: &[(usize, u32, u32)], raw: &[(usize, u32, u32)]) -> Vec<u8> {
        let mut words = [0u32; COMMAND_WORDS];
        words[0] = 0x2008;
        for (&(pe, field, units), tile) in tiles.iter().map(|t| (t, true)).chain(raw.iter().map(|r| (r, false))) {
            let (fetch, len, ctrl, outputs, rows) = SLOTS[pe];
            words[fetch] = FETCH;
            words[len] = (units << 16) | units;
            words[ctrl] = 0x01 | (field << 4);
            if tile && (1..=4).contains(&field) {
                words[outputs] = 64;
                words[rows] = (8 * units / (2 * field)) << 16;
            }
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// A command with weight tiles `(pe, width in bits, 64-byte units)` written at word 125/210
    /// bits 7:3: 64 output channels and the input rows that fill the length at that width.
    fn command_bits(tiles: &[(usize, u32, u32)]) -> Vec<u8> {
        let mut words = [0u32; COMMAND_WORDS];
        words[0] = 0x2008;
        for &(pe, bits, units) in tiles {
            let (fetch, len, ctrl, outputs, rows) = SLOTS[pe];
            words[fetch] = FETCH;
            words[len] = (units << 16) | units;
            words[ctrl] = 0x01 | (bits << 3);
            if bits > 0 && (8 * units).is_multiple_of(bits) {
                words[outputs] = 64;
                words[rows] = (8 * units / bits) << 16;
            }
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn stream(commands: &[&[(usize, u32, u32)]]) -> Vec<u8> {
        commands.iter().flat_map(|c| command(c)).collect()
    }

    fn fetch(command: usize, pe: u8, bits: u8) -> WeightFetch {
        WeightFetch { command, pe, bits, bytes: 64 * u32::from(bits), tile: true }
    }

    fn raw(command: usize, pe: u8, bits: u8) -> WeightFetch {
        WeightFetch { tile: false, ..fetch(command, pe, bits) }
    }

    fn block(name: &str, cmd_range: Option<[u32; 2]>, tile_indices: &[u32], bits: WeightBits) -> QuantBlock {
        QuantBlock {
            name: name.to_owned(),
            cmd_range,
            tile_indices: tile_indices.to_vec(),
            weight_bits: bits,
            act_bits: None,
            two_plane_residual: false,
            group_size: None,
            scales: Vec::new(),
            zero_points: Vec::new(),
        }
    }

    fn quant(default_bits: Option<WeightBits>, blocks: Vec<QuantBlock>) -> QuantExt {
        QuantExt { default_bits, blocks, ..QuantExt::default() }
    }

    #[test]
    fn scanner_reads_widths_lengths_and_both_pes() {
        // Command 0 loads nothing; a descriptor with a zero length and a length without the fetch
        // descriptor are not fetches.
        let mut rmap = stream(&[&[], &[(0, 3, 96), (1, 2, 64)], &[(1, 4, 128)], &[(0, 1, 16)]]);
        let mut extra = command(&[]);
        extra[4 * 130..4 * 131].copy_from_slice(&FETCH.to_le_bytes());
        extra[4 * 216..4 * 217].copy_from_slice(&0x0010_0010u32.to_le_bytes());
        rmap.extend_from_slice(&extra);
        // A raw INT8 load (no tile shape) next to a tile, and a tile whose length halves differ.
        rmap.extend_from_slice(&command_with(&[(1, 3, 48)], &[(0, 4, 12)]));
        let mut uneven = command(&[(0, 4, 8)]);
        uneven[4 * 131..4 * 132].copy_from_slice(&((8u32 << 16) | 4).to_le_bytes());
        rmap.extend_from_slice(&uneven);
        let fetches = weight_fetches(&rmap).unwrap();
        let tile = |command, pe, bits, units: u32| WeightFetch { command, pe, bits, bytes: units * 64, tile: true };
        assert_eq!(
            fetches,
            vec![
                tile(1, 0, 6, 96),
                tile(1, 1, 4, 64),
                tile(2, 1, 8, 128),
                tile(3, 0, 2, 16),
                WeightFetch { command: 5, pe: 0, bits: 8, bytes: 12 * 64, tile: false },
                tile(5, 1, 6, 48),
                WeightFetch { command: 6, pe: 0, bits: 8, bytes: 8 * 64, tile: false },
            ]
        );
        assert_eq!(fetches[0].weights(), 96 * 64 * 8 / 6);
        assert_eq!(tile_widths(&fetches), BTreeSet::from([2, 4, 6, 8]));
        assert_eq!(format_widths(&tile_widths(&fetches[..2])), "W4,W6");
        assert_eq!(tile_widths(&fetches[4..5]), BTreeSet::new());
        assert_eq!(format_widths(&BTreeSet::new()), "-");
        assert_eq!(weight_fetches(&[]).unwrap(), vec![]);
    }

    #[test]
    fn scanner_rejects_partial_commands_and_bad_width_fields() {
        let rmap = stream(&[&[(0, 4, 8)]]);
        let err = weight_fetches(&rmap[..959]).unwrap_err();
        assert!(err.message.contains("959 bytes is not a multiple of 960"), "{}", err.message);
        let err = weight_fetches(&[rmap.as_slice(), &[0; 4]].concat()).unwrap_err();
        assert!(err.message.contains("964 bytes"), "{}", err.message);
        // 3 and 1 bits do not decode on DX-M1; 0 and widths above 8 are not widths
        for field in [0, 1, 3, 9, 10, 30] {
            let rmap = [command_bits(&[]), command_bits(&[(1, field, 24)])].concat();
            let err = weight_fetches(&rmap).unwrap_err();
            assert!(
                err.message.contains(&format!("command 1 PE1: weight width field {field} in word 210")),
                "{}",
                err.message
            );
        }
        // An invalid field on a command that does not fetch weights is not an error.
        let mut idle = command(&[]);
        idle[4 * 125..4 * 126].copy_from_slice(&0xF1u32.to_le_bytes());
        assert_eq!(weight_fetches(&idle).unwrap(), vec![]);
    }

    #[test]
    fn scanner_reads_odd_widths() {
        // W5 and W7 tiles decode bit-exact on DX-M1 (width in bits at word 125/210 bits 7:3)
        let rmap = [command_bits(&[(0, 5, 40), (1, 7, 56)]), command_bits(&[(0, 8, 64), (1, 2, 16)])].concat();
        let tile = |command, pe, bits, units: u32| WeightFetch { command, pe, bits, bytes: units * 64, tile: true };
        let fetches = weight_fetches(&rmap).unwrap();
        assert_eq!(fetches, vec![tile(0, 0, 5, 40), tile(0, 1, 7, 56), tile(1, 0, 8, 64), tile(1, 1, 2, 16)]);
        assert_eq!(fetches[0].weights(), 40 * 64 * 8 / 5);
        assert_eq!(format_widths(&tile_widths(&fetches)), "W2,W5,W7,W8");
        // the even widths read the same as the old width / 2 field in bits 4-7
        assert_eq!(
            weight_fetches(&command(&[(0, 3, 96)])).unwrap(),
            weight_fetches(&command_bits(&[(0, 6, 96)])).unwrap()
        );
        // a W5 tile whose length does not match its shape is an inconsistent fetch
        let mut bad = command_bits(&[(0, 5, 40)]);
        bad[4 * 131..4 * 132].copy_from_slice(&((48u32 << 16) | 48).to_le_bytes());
        assert!(weight_fetches(&bad).unwrap_err().message.contains("inconsistent weight fetch: W5"));
        let q = quant(Some(WeightBits::W5), vec![]);
        assert!(verify_quant(&q, &fetches[..1]).is_ok());
        assert!(verify_quant(&q, &fetches[1..2]).is_err());
        assert_eq!(
            (WeightBits::from_bits(5), WeightBits::from_bits(7), WeightBits::from_bits(3)),
            (Some(WeightBits::W5), Some(WeightBits::W7), None)
        );
    }

    #[test]
    fn verify_default_bits_without_blocks() {
        let f = [fetch(3, 0, 6), fetch(3, 1, 6), fetch(9, 0, 6)];
        assert!(verify_quant(&quant(Some(WeightBits::W6), vec![]), &f).is_ok());
        let bad = [fetch(3, 0, 6), fetch(9, 1, 8)];
        let err = verify_quant(&quant(Some(WeightBits::W6), vec![]), &bad).unwrap_err();
        assert_eq!(err.message, "command 9 PE1 fetches W8 weights; default_bits declares W6");
        // Nothing to check without widths, even on a graph without fetches.
        assert!(verify_quant(&QuantExt::default(), &[]).is_ok());
        assert!(verify_quant(&QuantExt { two_plane_residual: true, ..QuantExt::default() }, &bad).is_ok());
    }

    #[test]
    fn verify_cmd_range_blocks() {
        let f = [fetch(2, 0, 6), fetch(2, 1, 6), fetch(5, 0, 8), fetch(11, 0, 4)];
        let ext = quant(
            None,
            vec![block("qkv", Some([0, 4]), &[], WeightBits::W6), block("o", Some([5, 5]), &[], WeightBits::W8)],
        );
        // Command 11 is outside every block and there is no default: not checked.
        assert!(verify_quant(&ext, &f).is_ok());
        let ext = quant(None, vec![block("qkv", Some([0, 5]), &[], WeightBits::W6)]);
        let err = verify_quant(&ext, &f).unwrap_err();
        assert_eq!(err.message, "command 5 PE0 fetches W8 weights; quant block qkv declares W6");
        // Range ends are inclusive.
        let ext = quant(None, vec![block("ffn", Some([11, 11]), &[], WeightBits::W8)]);
        let err = verify_quant(&ext, &f).unwrap_err();
        assert!(err.message.starts_with("command 11 PE0 fetches W4"), "{}", err.message);
        let ext = quant(None, vec![block("rev", Some([5, 2]), &[], WeightBits::W8)]);
        assert!(verify_quant(&ext, &f).unwrap_err().message.contains("ends before it starts"));
    }

    #[test]
    fn verify_tile_index_blocks() {
        let f = [fetch(2, 0, 4), fetch(2, 1, 4), fetch(7, 0, 6)];
        let ext = quant(None, vec![block("t", None, &[0, 1], WeightBits::W4)]);
        assert!(verify_quant(&ext, &f).is_ok());
        let ext = quant(None, vec![block("t", None, &[2], WeightBits::W4)]);
        assert_eq!(
            verify_quant(&ext, &f).unwrap_err().message,
            "command 7 PE0 fetches W6 weights; quant block t declares W4"
        );
        let ext = quant(None, vec![block("t", None, &[3], WeightBits::W4)]);
        assert_eq!(
            verify_quant(&ext, &f).unwrap_err().message,
            "quant block t: tile index 3 is past the graph's 3 weight tiles"
        );
    }

    #[test]
    fn verify_whole_graph_block_and_default_for_uncovered() {
        let f = [fetch(2, 0, 6), fetch(4, 0, 6), fetch(8, 1, 8)];
        let ext = quant(None, vec![block("all", None, &[], WeightBits::W6)]);
        assert_eq!(
            verify_quant(&ext, &f).unwrap_err().message,
            "command 8 PE1 fetches W8 weights; quant block all declares W6"
        );
        assert!(verify_quant(&ext, &f[..2]).is_ok());
        // The block covers command 8; the default applies to the rest.
        let ext = quant(Some(WeightBits::W6), vec![block("head", Some([8, 8]), &[], WeightBits::W8)]);
        assert!(verify_quant(&ext, &f).is_ok());
        let ext = quant(Some(WeightBits::W4), vec![block("head", Some([8, 8]), &[], WeightBits::W8)]);
        assert_eq!(
            verify_quant(&ext, &f).unwrap_err().message,
            "command 2 PE0 fetches W6 weights; default_bits declares W4"
        );
        // A whole-graph block leaves nothing for the default.
        let ext = quant(Some(WeightBits::W2), vec![block("all", None, &[], WeightBits::W6)]);
        assert!(verify_quant(&ext, &f[..2]).is_ok());
    }

    #[test]
    fn scanner_refuses_a_packed_width_off_a_weight_tile() {
        // A W6 tile with only its width field changed to W4: the length no longer fits the tile.
        let mut cmd = command(&[(0, 3, 96)]);
        cmd[4 * 125..4 * 126].copy_from_slice(&(0x01u32 | (2 << 4)).to_le_bytes());
        let err = weight_fetches(&stream(&[&[], &[]]).into_iter().chain(cmd).collect::<Vec<_>>()).unwrap_err();
        assert_eq!(
            err.message,
            "command 2 PE0: inconsistent weight fetch: W4 width field, but not a weight tile \
             (length halves 96 and 96 units, 64 outputs x 128 input rows)"
        );
        // Packed widths on raw loads (no tile shape) and on uneven length halves are refused too.
        for field in [1, 2, 3] {
            assert!(
                weight_fetches(&command_with(&[], &[(1, field, 12)])).unwrap_err().message.contains("inconsistent")
            );
        }
        let mut uneven = command(&[(1, 3, 96)]);
        uneven[4 * 216..4 * 217].copy_from_slice(&((96u32 << 16) | 48).to_le_bytes());
        assert!(weight_fetches(&uneven).unwrap_err().message.contains("command 0 PE1: inconsistent weight fetch"));
        // The INT8 code on a fetch that is not a tile is a raw load, not an error.
        assert!(!weight_fetches(&command_with(&[], &[(0, 4, 12)])).unwrap()[0].tile);
    }

    #[test]
    fn partial_output_groups_are_weight_tiles() {
        // The words of a 1536 -> 16 INT8 linear: 384 units hold 16 of the group's 64 rows.
        let words = |ctrl: u32, units: u32| {
            let mut w = [0u32; COMMAND_WORDS];
            w[0] = 0x2008;
            (w[94], w[99]) = (0x0040_0040, 0x0600_0840);
            (w[125], w[130], w[131]) = (ctrl, FETCH, units << 16 | units);
            w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()
        };
        let f = weight_fetches(&words(0x841, 384)).unwrap();
        assert_eq!(f, [WeightFetch { command: 0, pe: 0, bits: 8, bytes: 24_576, tile: true }]);
        assert!(verify_quant(&quant(Some(WeightBits::W8), vec![]), &f).is_ok());
        assert!(verify_quant(&quant(Some(WeightBits::W4), vec![]), &f).is_err());
        // 32 and 48 stored outputs.
        assert!(weight_fetches(&words(0x1041, 768)).unwrap()[0].tile);
        assert!(weight_fetches(&words(0x1841, 1152)).unwrap()[0].tile);
        // Without the count, with another count's length, or at a packed width it is no partial tile.
        assert!(!weight_fetches(&words(0x1041, 384)).unwrap()[0].tile);
        assert!(!weight_fetches(&words(0x041, 384)).unwrap()[0].tile);
        assert!(!weight_fetches(&words(0x841, 385)).unwrap()[0].tile);
        assert!(weight_fetches(&words(0x821, 192)).is_err());
    }

    #[test]
    fn verify_counts_weight_tiles_only() {
        // Raw INT8 loads (RMSNorm gamma and similar) next to W6 tiles.
        let f = [raw(1, 0, 8), fetch(2, 0, 6), raw(2, 1, 8), fetch(4, 1, 6)];
        assert!(verify_quant(&quant(Some(WeightBits::W6), vec![]), &f).is_ok());
        let ext = quant(None, vec![block("all", None, &[], WeightBits::W6)]);
        assert!(verify_quant(&ext, &f).is_ok());
        // tile_indices count tiles, not fetches: tile 1 is command 4.
        let ext = quant(None, vec![block("t", None, &[1], WeightBits::W4)]);
        assert_eq!(
            verify_quant(&ext, &f).unwrap_err().message,
            "command 4 PE1 fetches W6 weights; quant block t declares W4"
        );
        let ext = quant(None, vec![block("t", None, &[2], WeightBits::W6)]);
        assert!(
            verify_quant(&ext, &f).unwrap_err().message.contains("tile index 2 is past the graph's 2 weight tiles")
        );
        // Only raw loads: no tiles to hold to a width.
        let msg = "the quant section names weight widths, but the graph has no weight tiles";
        assert_eq!(verify_quant(&quant(Some(WeightBits::W8), vec![]), &[raw(0, 0, 8)]).unwrap_err().message, msg);
    }

    #[test]
    fn verify_widths_on_a_graph_without_fetches() {
        let msg = "the quant section names weight widths, but the graph has no weight tiles";
        assert_eq!(verify_quant(&quant(Some(WeightBits::W8), vec![]), &[]).unwrap_err().message, msg);
        let ext = quant(None, vec![block("b", Some([0, 3]), &[], WeightBits::W4)]);
        assert_eq!(verify_quant(&ext, &[]).unwrap_err().message, msg);
    }

    #[test]
    fn verify_validates_the_imatrix_reference() {
        let mut ext = quant(Some(WeightBits::W6), vec![]);
        ext.imatrix = Some(ImatrixRef {
            sha256: SHA.to_owned(),
            format: "gguf".to_owned(),
            datasets: Vec::new(),
            chunk_count: None,
            chunk_size: None,
            entries: Vec::new(),
        });
        let f = [fetch(0, 0, 6)];
        assert!(verify_quant(&ext, &f).is_ok());
        ext.imatrix.as_mut().unwrap().sha256 = "abc".to_owned();
        assert!(verify_quant(&ext, &f).unwrap_err().message.contains("64 lowercase hex"));
    }

    /// A temporary directory removed on drop.
    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("dx_pack_quant_{}_{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A DXNN v9 graph with `rmap`, a 64-byte weight section and an optional `xylo_ext`.
    fn write_graph(path: &Path, rmap: &[u8], ext: Option<&XyloExt>) {
        let commands = rmap.len() / COMMAND_BYTES;
        let graph_info =
            br#"{"inputs":["x"],"outputs":["y"],"toposort_order":["npu_0"],"graphs":[{"name":"npu_0","device":"NPU"}]}"#;
        let tensor = |name: &str, region: &str, size: u32, align: u32| {
            serde_json::json!({"name": name, "dtype": "FLOAT32", "dtype_encoded": "FLOAT32", "layout": "ALIGNED",
                "align_unit": align, "scale": null, "bias": null, "transpose": null, "shape": [1, 16],
                "shape_encoded": [1, 16], "memory": {"name": region, "type": "DRAM", "offset": 0, "size": size}})
        };
        let region =
            |name: &str, size: usize| serde_json::json!({"name": name, "type": "DRAM", "offset": 0, "size": size});
        let rmap_info = serde_json::to_vec(&serde_json::json!({
            "name": "npu_0", "version": {"npu": "M1A_4K"}, "counts": {"cmd": commands},
            "memory": [region("RMAP", rmap.len()), region("WEIGHT", 64), region("INPUT", 256), region("OUTPUT", 64), region("TEMP", 0)],
            "inputs": [tensor("x", "INPUT", 256, 64)], "outputs": [tensor("y", "OUTPUT", 64, 16)]
        }))
        .unwrap();
        let ext = ext.map(|e| serde_json::to_vec(e).unwrap()).unwrap_or_default();
        let mut payload = Vec::new();
        let mut section = |kind: &str, bytes: &[u8]| {
            let offset = payload.len();
            payload.extend_from_slice(bytes);
            serde_json::json!({"type": kind, "offset": offset, "size": bytes.len()})
        };
        let graph_section = section("str", graph_info);
        let rmap_section = section("bytes", rmap);
        let weight_section = section("bytes", &[1; 64]);
        let info_section = section("str", &rmap_info);
        let ext_section = (!ext.is_empty()).then(|| section("str", &ext));
        let mut data = serde_json::json!({
            "graph_info": graph_section,
            "compiled_data": {"M1A_4K": {"npu_0": {"rmap": rmap_section, "weight": weight_section, "rmap_info": info_section}}}
        });
        if let Some(s) = ext_section {
            data["xylo_ext"] = s;
        }
        let mut header = serde_json::json!({"schema_version": 1, "version": 9, "payload_offset": 32,
            "payload_size": payload.len(), "hw_config": {"chip_version": "M1A", "mac": 4}, "data": data});
        let mut text = serde_json::to_string(&header).unwrap();
        while header["payload_offset"].as_u64() != Some(32 + text.len() as u64) {
            header["payload_offset"] = serde_json::json!(32 + text.len());
            text = serde_json::to_string(&header).unwrap();
        }
        let mut raw = b"DXNN".to_vec();
        raw.extend_from_slice(&9u32.to_le_bytes());
        raw.extend_from_slice(&(text.len() as u64).to_le_bytes());
        raw.extend_from_slice(&dxnn::crc32(text.as_bytes()).to_le_bytes());
        raw.extend_from_slice(&[0; 12]);
        raw.extend_from_slice(text.as_bytes());
        raw.extend_from_slice(&payload);
        std::fs::write(path, raw).unwrap();
    }

    fn ext(q: QuantExt) -> XyloExt {
        XyloExt { quant: Some(q), ..XyloExt::default() }
    }

    #[test]
    fn graph_quant_reads_fetches_and_xylo_ext() {
        let dir = Dir::new("graph");
        let path = dir.0.join("l00_qkv.dxnn");
        let rmap = stream(&[&[(0, 3, 96), (1, 3, 96)], &[], &[(0, 3, 48)]]);
        write_graph(&path, &rmap, Some(&ext(quant(Some(WeightBits::W6), vec![]))));
        let g = GraphQuant::open(&path).unwrap();
        assert_eq!((g.commands, g.rmap_bytes, g.weight_bytes), (3, 2880, 64));
        assert_eq!(g.fetches.len(), 3);
        assert_eq!(g.widths(), BTreeSet::from([6]));
        assert!(g.verify().is_ok());
        assert_eq!(verify_graphs([&path]).unwrap(), 1);

        write_graph(&path, &rmap, Some(&ext(quant(Some(WeightBits::W8), vec![]))));
        let err = GraphQuant::open(&path).unwrap().verify().unwrap_err();
        assert_eq!(
            err.message,
            format!("{}: command 0 PE0 fetches W6 weights; default_bits declares W8", path.display())
        );
        assert_eq!(verify_graphs([&path, &path]).unwrap_err(), err);

        // No xylo_ext, or one without quant: nothing to check.
        write_graph(&path, &rmap, None);
        assert_eq!(GraphQuant::open(&path).unwrap().quant, None);
        assert_eq!(verify_graphs([&path]).unwrap(), 0);
        write_graph(&path, &rmap, Some(&XyloExt::default()));
        assert_eq!(verify_graphs([&path]).unwrap(), 0);
    }

    #[test]
    fn verify_graphs_leaves_unreadable_files_to_the_loader() {
        let dir = Dir::new("unreadable");
        let empty = dir.0.join("empty.dxnn");
        std::fs::write(&empty, []).unwrap();
        assert_eq!(verify_graphs([dir.0.join("missing.dxnn"), empty.clone()]).unwrap(), 0);
        assert!(GraphQuant::open(&empty).is_err());
        assert!(GraphQuant::open(&dir.0.join("missing.dxnn")).is_err());
    }

    fn quant_json(bits: &str, extra: &str) -> String {
        format!(r#"{{"version": 1, "method": "plus", "bits": {{{bits}}}{extra}}}"#)
    }

    #[test]
    fn quant_file_parses_and_validates() {
        let text = quant_json(
            r#""l00_qkv": 6, "l00_o": 8, "head": 6"#,
            &format!(
                r#", "imatrix": {{"sha256": "{SHA}", "format": "gguf", "datasets": ["wiki.train.raw"], "chunk_count": 100, "chunk_size": 512}}, "calibration": "WikiText-2 train", "notes": {{"ignored": true}}"#
            ),
        );
        let q = QuantFile::parse(&text).unwrap();
        assert_eq!(q.method.as_deref(), Some("plus"));
        assert_eq!(
            q.bits,
            BTreeMap::from([("head".to_owned(), 6), ("l00_o".to_owned(), 8), ("l00_qkv".to_owned(), 6)])
        );
        let im = q.imatrix.as_ref().unwrap();
        assert_eq!((im.format.as_str(), im.chunk_count, im.chunk_size), ("gguf", Some(100), Some(512)));
        assert_eq!(q.calibration.as_deref(), Some("WikiText-2 train"));
        // Without the optional keys.
        let q = QuantFile::parse(r#"{"version": 1, "bits": {"head": 4}}"#).unwrap();
        assert_eq!((q.method, q.imatrix, q.calibration), (None, None, None));

        let bad = |text: &str| QuantFile::parse(text).unwrap_err().message;
        assert!(bad(r#"{"version": 2, "bits": {}}"#).contains("version 2"));
        assert!(bad(r#"{"bits": {}}"#).contains("version"));
        assert!(bad(r#"{"version": 1}"#).contains("bits"));
        assert!(bad(&quant_json(r#""l00_o": 3"#, "")).contains("l00_o: 3 bits"));
        assert!(QuantFile::parse(&quant_json(r#""l00_o": 5, "head": 7"#, "")).is_ok());
        assert!(bad(&quant_json(r#""l00_o": 6.5"#, "")).contains("quant.json"));
        assert!(bad(&quant_json(r#""../l00_o": 6"#, "")).contains("not a file stem"));
        assert!(bad(&quant_json(r#""a/b": 6"#, "")).contains("not a file stem"));
        assert!(bad(&quant_json(r#""": 6"#, "")).contains("not a file stem"));
        assert!(
            bad(&quant_json(r#""head": 6"#, r#", "imatrix": {"sha256": "00", "format": "gguf"}"#)).contains("sha256")
        );
        assert!(
            bad(&quant_json(r#""head": 6"#, &format!(r#", "imatrix": {{"sha256": "{SHA}", "format": "bin"}}"#)))
                .contains("format")
        );
    }

    #[test]
    fn quant_file_resolves_single_graphs_and_head_shards() {
        let dir = Dir::new("shards");
        let w6 = stream(&[&[(0, 3, 96), (1, 3, 96)]]);
        let w8 = stream(&[&[(0, 4, 128)], &[(1, 4, 64)]]);
        write_graph(&dir.0.join("l00_qkv.dxnn"), &w6, None);
        write_graph(&dir.0.join("l00_o.dxnn"), &w8, None);
        for s in 0..19 {
            write_graph(&dir.0.join(format!("head{s:02}.dxnn")), &w6, None);
        }
        // Not named in quant.json: not checked.
        write_graph(&dir.0.join("l01_qkv.dxnn"), &w8, None);
        assert_eq!(group_graphs(&[&dir.0], "l00_qkv").unwrap(), vec![dir.0.join("l00_qkv.dxnn")]);
        let head = group_graphs(&[&dir.0], "head").unwrap();
        assert_eq!(head.len(), 19);
        assert!(head[0].ends_with("head00.dxnn") && head[18].ends_with("head18.dxnn"));

        let q = QuantFile::parse(&quant_json(
            r#""l00_qkv": 6, "l00_o": 8, "head": 6"#,
            &format!(r#", "imatrix": {{"sha256": "{SHA}", "format": "dat"}}"#),
        ))
        .unwrap();
        let s = q.verify(&[&dir.0]).unwrap();
        assert_eq!((s.groups, s.graphs), (3, 21));
        assert_eq!(s.groups_by_bits, BTreeMap::from([(6, 2), (8, 1)]));
        assert_eq!(s.weight_bytes, 21 * 64);
        assert_eq!(s.rmap_bytes, 20 * 960 + 2 * 960);
        // 20 W6 graphs of 2 x 96 units, one W8 graph of 128 + 64 units.
        assert_eq!(s.fetched_bytes, (20 * 192 + 192) * 64);
        assert_eq!(s.weights, 20 * 192 * 64 * 8 / 6 + 192 * 64);
        let bpw = s.bits_per_weight().unwrap();
        assert!((bpw - (21.0 * 192.0 * 8.0) / (20.0 * 192.0 * 8.0 / 6.0 + 192.0)).abs() < 1e-9, "{bpw}");
        assert_eq!(
            s.to_string(),
            format!(
                "quant: plus, 3 groups in 21 graphs, W8 1 / W6 2, {bpw:.2} bits/weight, 0.00 GiB weights; imatrix 1a2b3c4d..."
            )
        );

        // Wrong width for one shard, a missing group, and a graph without fetches.
        write_graph(&dir.0.join("head07.dxnn"), &w8, None);
        write_graph(&dir.0.join("l00_norm.dxnn"), &stream(&[&[]]), None);
        let q =
            QuantFile::parse(&quant_json(r#""l00_qkv": 6, "head": 6, "l00_mlp_in": 4, "l00_norm": 8"#, "")).unwrap();
        let (s, errors) = q.check(&[&dir.0]);
        assert_eq!((s.groups, s.graphs), (4, 21));
        let messages: Vec<&str> = errors.iter().map(|e| e.message.as_str()).collect();
        assert_eq!(messages.len(), 3, "{messages:?}");
        assert_eq!(
            messages[0],
            format!(
                "quant.json group head: {}: command 0 PE0 fetches W8 weights; quant.json declares W6",
                dir.0.join("head07.dxnn").display()
            )
        );
        assert_eq!(
            messages[1],
            format!(
                "quant.json group l00_mlp_in: neither l00_mlp_in.dxnn nor l00_mlp_in00.dxnn is in {}",
                dir.0.display()
            )
        );
        assert!(messages[2].ends_with("l00_norm.dxnn: has no weight tiles; quant.json declares W8"), "{}", messages[2]);
        let err = q.verify(&[&dir.0]).unwrap_err();
        assert_eq!(err.message, format!("{} (and 2 more)", messages[0]));
    }

    #[test]
    fn quant_file_groups_resolve_in_the_first_directory_that_holds_them() {
        let graphs = Dir::new("dirs_graphs");
        let prefill = Dir::new("dirs_prefill");
        let w6 = stream(&[&[(0, 3, 96)]]);
        let w8 = stream(&[&[(0, 4, 96)]]);
        write_graph(&graphs.0.join("l00_qkv.dxnn"), &w6, None);
        write_graph(&graphs.0.join("head00.dxnn"), &w6, None);
        // Prefill graphs live only in the second directory; its head shards are never reached.
        write_graph(&prefill.0.join("p00_qkv.dxnn"), &w8, None);
        write_graph(&prefill.0.join("head00.dxnn"), &w8, None);
        write_graph(&prefill.0.join("head01.dxnn"), &w8, None);
        let dirs = [&graphs.0, &prefill.0];
        assert_eq!(group_graphs(&dirs, "p00_qkv").unwrap(), vec![prefill.0.join("p00_qkv.dxnn")]);
        assert_eq!(group_graphs(&dirs, "head").unwrap(), vec![graphs.0.join("head00.dxnn")]);
        let q = QuantFile::parse(&quant_json(r#""l00_qkv": 6, "p00_qkv": 8, "head": 6"#, "")).unwrap();
        let s = q.verify(&dirs).unwrap();
        assert_eq!((s.groups, s.graphs), (3, 3));
        // With the graph directory alone, the prefill group is missing.
        let err = q.verify(&dirs[..1]).unwrap_err();
        assert_eq!(
            err.message,
            format!("quant.json group p00_qkv: neither p00_qkv.dxnn nor p00_qkv00.dxnn is in {}", graphs.0.display())
        );
        let q = QuantFile::parse(&quant_json(r#""p00_o": 8"#, "")).unwrap();
        assert_eq!(
            q.verify(&dirs).unwrap_err().message,
            format!(
                "quant.json group p00_o: neither p00_o.dxnn nor p00_o00.dxnn is in {} or {}",
                graphs.0.display(),
                prefill.0.display()
            )
        );
        let none: [&Path; 0] = [];
        assert!(group_graphs(&none, "x").unwrap_err().message.ends_with("is in any graph directory"));
        // verify_load passes the directories through.
        let pack = Dir::new("dirs_pack");
        std::fs::write(pack.0.join(QUANT_FILE), quant_json(r#""p00_qkv": 6"#, "")).unwrap();
        let err = verify_load(&pack.0, &dirs, [graphs.0.join("l00_qkv.dxnn")]).unwrap_err();
        assert!(
            err.message.ends_with("p00_qkv.dxnn: command 0 PE0 fetches W8 weights; quant.json declares W6"),
            "{}",
            err.message
        );
    }

    #[test]
    fn quant_file_verify_with_checks_sharded_overrides_instead_of_unused_whole_graph() {
        let dir = Dir::new("sharded_overrides");
        let w6 = stream(&[&[(0, 3, 96)]]);
        let w4 = stream(&[&[(0, 2, 64)]]);
        let shards: Vec<PathBuf> = (0..3).map(|s| dir.0.join(format!("l00_ffn_s{s}.dxnn"))).collect();
        for p in &shards {
            write_graph(p, &w6, None);
        }
        let q = QuantFile::parse(&quant_json(r#""l00_ffn": 6"#, "")).unwrap();
        // Standard group_graphs stays strict (unchanged) when only _sN shards exist.
        assert!(q.verify(&[&dir.0]).is_err());
        let summary = q
            .verify_with(|name| if name == "l00_ffn" { Ok(shards.clone()) } else { group_graphs(&[&dir.0], name) })
            .unwrap();
        assert_eq!((summary.groups, summary.graphs), (1, 3));

        // Even when an unused whole graph with matching W6 sits on disk, verify_with must inspect
        // the overridden shards that are actually loaded and catch a W4 mismatch in shard 1.
        write_graph(&dir.0.join("l00_ffn.dxnn"), &w6, None);
        write_graph(&shards[1], &w4, None);
        assert!(q.verify(&[&dir.0]).is_ok());
        let err = q
            .verify_with(|name| if name == "l00_ffn" { Ok(shards.clone()) } else { group_graphs(&[&dir.0], name) })
            .unwrap_err();
        assert!(
            err.message.contains("l00_ffn_s1.dxnn")
                && err.message.ends_with("fetches W4 weights; quant.json declares W6"),
            "{}",
            err.message
        );
    }

    fn down_json(version: u32, rotation: &str) -> String {
        format!(
            r#"{{"version": {version}, "method": "plus", "bits": {{"l00_mlp_out": 6, "rot2048_b0512": 2}}{rotation}}}"#
        )
    }

    const ROTATION: &str = r#", "down_rotation": {"version": 1, "planes": 2, "plane_scale": 256, "plane_range": [[-127, 127], [-128, 127]], "inv": 127.498046875, "off": -0.5019378662109375, "graph_widths": {"rot2048_b0512": 2048}, "layers": [{"block": 512, "graphs": ["rot2048_b0512", "rot2048_b0512", "rot2048_b0512"]}, {"block": 0, "graphs": []}]}"#;

    #[test]
    fn down_rotation_needs_version_3_and_w2_graphs() {
        let q = QuantFile::parse(&down_json(3, ROTATION)).unwrap();
        let r = q.down_rotation.as_ref().unwrap();
        assert_eq!((r.rotated_layers(), r.layers[0].graphs.len(), r.graph_widths["rot2048_b0512"]), (1, 3, 2048));
        assert_eq!((r.inv, r.off), (127.498046875, -0.5019378662109375));
        let bad = |text: &str| QuantFile::parse(text).unwrap_err().message;
        assert!(bad(&down_json(1, ROTATION)).contains("down_rotation needs version 3"));
        assert!(bad(&down_json(3, "")).contains("version 3 without down_rotation"));
        assert!(bad(&down_json(2, ROTATION)).contains("version 2"));
        assert!(bad(&down_json(3, &ROTATION.replace(r#""planes": 2"#, r#""planes": 1"#))).contains("1 planes"));
        assert!(bad(&down_json(3, &ROTATION.replace(r#""block": 512"#, r#""block": 768"#))).contains("layer 0"));
        assert!(bad(&down_json(3, &ROTATION.replace(r#""graphs": []"#, r#""graphs": ["x"]"#))).contains("layer 1"));
        let w4 = down_json(3, ROTATION).replace(r#""rot2048_b0512": 2}"#, r#""rot2048_b0512": 4}"#);
        assert!(bad(&w4).contains("W2 expected"), "{}", bad(&w4));
    }

    #[test]
    fn only_verify_load_file_accepts_a_down_rotation() {
        let pack = Dir::new("rot_pack");
        let graphs = Dir::new("rot_graphs");
        write_graph(&graphs.0.join("l00_mlp_out.dxnn"), &stream(&[&[(0, 3, 96)]]), None);
        write_graph(&graphs.0.join("rot2048_b0512.dxnn"), &stream(&[&[(0, 1, 32)]]), None);
        std::fs::write(pack.0.join(QUANT_FILE), down_json(3, ROTATION)).unwrap();
        let files = [graphs.0.join("l00_mlp_out.dxnn")];
        let err = verify_load(&pack.0, &[&graphs.0], &files).unwrap_err();
        assert!(err.message.contains("rotates the down input on the NPU"), "{}", err.message);
        let (s, q) = verify_load_file(&pack.0, &[&graphs.0], &files).unwrap().unwrap();
        assert_eq!((s.groups, s.graphs, s.down_rotation), (2, 2, Some(1)));
        assert!(s.to_string().ends_with("; down rotation on the NPU in 1 layer (two planes)"), "{s}");
        assert!(q.down_rotation.is_some());
        // A version-1 pack loads through both.
        std::fs::write(pack.0.join(QUANT_FILE), quant_json(r#""l00_mlp_out": 6"#, "")).unwrap();
        assert!(verify_load(&pack.0, &[&graphs.0], &files).unwrap().is_some());
        assert!(verify_load_file(&pack.0, &[&graphs.0], &files).unwrap().unwrap().1.down_rotation.is_none());
    }

    #[test]
    fn verify_load_checks_xylo_ext_then_quant_json() {
        let pack = Dir::new("load_pack");
        let graphs = Dir::new("load_graphs");
        let qkv = graphs.0.join("l00_qkv.dxnn");
        let w6 = stream(&[&[(0, 3, 96)]]);
        write_graph(&qkv, &w6, None);
        // No quant.json and no xylo_ext: nothing to report.
        assert_eq!(verify_load(&pack.0, &[&graphs.0], [&qkv]).unwrap(), None);

        std::fs::write(pack.0.join(QUANT_FILE), quant_json(r#""l00_qkv": 6"#, "")).unwrap();
        let s = verify_load(&pack.0, &[&graphs.0], [&qkv]).unwrap().unwrap();
        assert_eq!((s.groups, s.graphs, s.method.as_deref()), (1, 1, Some("plus")));
        assert_eq!(s.to_string(), "quant: plus, 1 group in 1 graph, W6 1, 6.00 bits/weight, 0.00 GiB weights");

        std::fs::write(pack.0.join(QUANT_FILE), quant_json(r#""l00_qkv": 4"#, "")).unwrap();
        assert!(verify_load(&pack.0, &[&graphs.0], [&qkv]).unwrap_err().message.contains("quant.json declares W4"));

        // xylo_ext is checked first, on the graphs the loader names.
        write_graph(&qkv, &w6, Some(&ext(quant(Some(WeightBits::W2), vec![]))));
        let err = verify_load(&pack.0, &[&graphs.0], [&qkv]).unwrap_err();
        assert!(err.message.ends_with("default_bits declares W2"), "{}", err.message);

        std::fs::write(pack.0.join(QUANT_FILE), "{").unwrap();
        write_graph(&qkv, &w6, None);
        assert!(verify_load(&pack.0, &[&graphs.0], [&qkv]).unwrap_err().message.contains("quant.json"));
    }
}
