// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Ling-3.0 on DX-M1 graphs: a pack manifest, one session whose arena holds every layer's expert
//! table, routed experts called by rebinding the expert graph's WEIGHT region to an expert's
//! table row (`Session::arena_call`, one synchronous call per expert).
//!
//! # Pack manifest (`ling3.json`, version 1)
//!
//! Paths are relative to the manifest's folder.
//!
//! ```json
//! {
//!   "version": 1,
//!   "checkpoint": "hf",
//!   "layers": [
//!     {"kda_in": P, "out": P, "dense": F},
//!     {"kda_in": P, "out": P, "experts": E},
//!     {"mla_a": P, "mla_q": P, "out": P, "experts": E}
//!   ],
//!   "head": [P, P]
//! }
//! ```
//!
//! - `checkpoint`: the publisher's folder (`config.json` and safetensors) for the host tensors:
//!   embedding, norms, KDA convolution and gate weights, MLA norms and `kv_b_proj` (for `W_UV`),
//!   router weights and expert bias.
//! - One object per layer, in order. `kda_in` is `q | k | v | f | g | b` (hidden -> `5 * 2048 +
//!   16`), `mla_a` is `q_a | kv_a | g` (hidden -> `256 + 576 + 16`), `mla_q` is `q_b` with `W_UK`
//!   folded in (`256 -> 16 x (512 + 64)`, per head the 512 latent rows then the 64 rope rows),
//!   `out` is `o_proj` or `dense`. KDA layers have `kda_in`, MLA layers `mla_a` and `mla_q`, every
//!   layer `out`. Dense layers have `dense`; MoE layers have `experts`.
//! - `head`: the LM head's row shards, outputs in vocabulary order. Any projection may likewise
//!   be an array of row shards (each a `P`), for graphs that cap their output width.
//! - `P`, a projection built by `dxcc compile --plus`: `{"graph": "l00_kda_in.dxnn", "scales":
//!   "l00_kda_in.json", "bits": 6}`. The host multiplies the input by the scales file's
//!   per-channel `in_scale`, divides it by its largest magnitude (the per-token gain) and
//!   multiplies the output by that gain.
//! - `F`, a two-plane SwiGLU graph (`dxcc ffn2`): `{"graph": "l00_ffn.dxnn", "inv_x": 21.3,
//!   "k": 256, "bits": 6}`. The host sends `[x_hi, k (x - x_hi)]`, `x_hi` being `x` rounded to
//!   the grid of `1 / inv_x` (codes clipped to +-127), and reads the first `hidden` outputs.
//! - `E`, one layer's routed experts from `dxcc expert-table`: `{"graph": "l01_experts.dxnn",
//!   "table": "l01_table.bin", "index": "l01_index.json", "inv_x": 18.7, "k": 256, "bits": 4}`.
//!   The input is encoded as for `F`. The index's `experts` entries give each expert's
//!   `offset` in the table; their `source` folder names (`e000` ... `e127`, `shared`) say which
//!   expert an entry is. The shared expert is the `shared` entry, called like the routed ones.
//!
//! The session loads, in order, each layer's projections (`kda_in`, `mla_a`, `mla_q`, `out`,
//! `dense`), its expert graph, then the head shards. The arena holds every table at a 4 KiB
//! boundary, then the expert calls' input and output.

use super::host::load_host;
use super::runner::{HostWeights, Ling3Npu, Proj};
use super::{Config, Mixer, mla};
use crate::{Error, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const ALIGN: u64 = 4096;

/// How the host feeds a graph.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    /// `dxcc compile --plus`: per-channel scales from this JSON file's `in_scale`, per-token gain.
    Plus { scales: PathBuf },
    /// A two-plane FFN graph: `[x_hi, k (x - x_hi)]`.
    TwoPlane { inv_x: f32, k: f32 },
}

/// One graph of the pack.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphEntry {
    pub graph: PathBuf,
    pub input: Input,
    pub bits: Option<u8>,
}

/// One layer's expert table.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertEntry {
    pub graph: PathBuf,
    pub table: PathBuf,
    pub index: PathBuf,
    pub inv_x: f32,
    pub k: f32,
    pub bits: Option<u8>,
}

/// One layer of the manifest.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerEntry {
    /// Each projection's row shards, outputs in order.
    pub proj: Vec<(Proj, Vec<GraphEntry>)>,
    pub experts: Option<ExpertEntry>,
}

/// A parsed `ling3.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub dir: PathBuf,
    pub checkpoint: PathBuf,
    pub layers: Vec<LayerEntry>,
    pub head: Vec<GraphEntry>,
}

/// Session order of a layer's projections.
const ORDER: [(Proj, &str); 5] =
    [(Proj::KdaIn, "kda_in"), (Proj::MlaA, "mla_a"), (Proj::MlaQ, "mla_q"), (Proj::Out, "out"), (Proj::Dense, "dense")];

fn bad(what: impl std::fmt::Display) -> Error {
    Error::invalid(format!("ling3 manifest: {what}"))
}

fn num(v: &Value, key: &str, at: &str) -> Result<f32> {
    v[key].as_f64().map(|x| x as f32).ok_or_else(|| bad(format!("{at}: {key} must be a number")))
}

fn bits(v: &Value) -> Option<u8> {
    v["bits"].as_u64().and_then(|b| u8::try_from(b).ok())
}

impl Manifest {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::system(&path.display().to_string(), &e))?;
        Self::parse(&text, path.parent().unwrap_or(Path::new(".")))
    }

    pub fn parse(text: &str, dir: &Path) -> Result<Self> {
        let v: Value = serde_json::from_str(text).map_err(bad)?;
        if v["version"].as_u64() != Some(1) {
            return Err(bad("version must be 1"));
        }
        let path = |v: &Value, key: &str, at: &str| -> Result<PathBuf> {
            v[key].as_str().map(|p| dir.join(p)).ok_or_else(|| bad(format!("{at}: missing {key}")))
        };
        let graph = |g: &Value, at: &str| -> Result<GraphEntry> {
            let input = if g.get("scales").is_some() {
                Input::Plus { scales: path(g, "scales", at)? }
            } else {
                Input::TwoPlane { inv_x: num(g, "inv_x", at)?, k: num(g, "k", at)? }
            };
            Ok(GraphEntry { graph: path(g, "graph", at)?, input, bits: bits(g) })
        };
        let mut layers = Vec::new();
        for (i, l) in v["layers"].as_array().ok_or_else(|| bad("missing layers"))?.iter().enumerate() {
            let mut entry = LayerEntry::default();
            for (p, key) in ORDER {
                let at = format!("layer {i} {key}");
                match l.get(key) {
                    None => {}
                    Some(Value::Array(shards)) if !shards.is_empty() => {
                        entry.proj.push((p, shards.iter().map(|g| graph(g, &at)).collect::<Result<_>>()?));
                    }
                    Some(g @ Value::Object(_)) => entry.proj.push((p, vec![graph(g, &at)?])),
                    Some(_) => return Err(bad(format!("{at}: a graph object or a non-empty array"))),
                }
            }
            if let Some(e) = l.get("experts") {
                let at = format!("layer {i} experts");
                entry.experts = Some(ExpertEntry {
                    graph: path(e, "graph", &at)?,
                    table: path(e, "table", &at)?,
                    index: path(e, "index", &at)?,
                    inv_x: num(e, "inv_x", &at)?,
                    k: num(e, "k", &at)?,
                    bits: bits(e),
                });
            }
            layers.push(entry);
        }
        let head = v["head"]
            .as_array()
            .ok_or_else(|| bad("missing head"))?
            .iter()
            .enumerate()
            .map(|(i, g)| graph(g, &format!("head shard {i}")))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { dir: dir.to_path_buf(), checkpoint: path(&v, "checkpoint", "manifest")?, layers, head })
    }

    /// Refuse a manifest whose layers do not follow `cfg`'s schedule.
    pub fn check(&self, cfg: &Config) -> Result<()> {
        if self.layers.len() != cfg.num_hidden_layers {
            return Err(bad(format!("{} layers, want {}", self.layers.len(), cfg.num_hidden_layers)));
        }
        if self.head.is_empty() {
            return Err(bad("no head shards"));
        }
        for (i, l) in self.layers.iter().enumerate() {
            let has = |p: Proj| l.proj.iter().any(|(q, _)| *q == p);
            let mixer_ok = match cfg.mixer(i) {
                Mixer::Kda => has(Proj::KdaIn) && !has(Proj::MlaA) && !has(Proj::MlaQ),
                Mixer::Mla => has(Proj::MlaA) && has(Proj::MlaQ) && !has(Proj::KdaIn),
            };
            let ffn_ok = if cfg.is_moe(i) { l.experts.is_some() && !has(Proj::Dense) } else { has(Proj::Dense) };
            if !(mixer_ok && has(Proj::Out) && ffn_ok) {
                return Err(bad(format!("layer {i} does not match the {:?} schedule", cfg.mixer(i))));
            }
        }
        Ok(())
    }

    /// Graph files in session order.
    pub fn graphs(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for l in &self.layers {
            out.extend(l.proj.iter().flat_map(|(_, g)| g.iter().map(|g| g.graph.clone())));
            out.extend(l.experts.iter().map(|e| e.graph.clone()));
        }
        out.extend(self.head.iter().map(|g| g.graph.clone()));
        out
    }
}

/// Expert row offsets inside one table, from `dxcc expert-table`'s index: `(routed, shared)`.
pub fn expert_offsets(index: &str, experts: usize) -> Result<(Vec<u64>, u64)> {
    let v: Value = serde_json::from_str(index).map_err(bad)?;
    let (mut routed, mut shared) = (vec![None; experts], None);
    for e in v["experts"].as_array().ok_or_else(|| bad("expert index has no experts"))? {
        let off = e["offset"].as_u64().ok_or_else(|| bad("expert index entry without an offset"))?;
        if !off.is_multiple_of(64) {
            return Err(bad(format!("expert offset {off} is not 64-byte aligned")));
        }
        let name = e["source"].as_str().and_then(|s| Path::new(s).file_name()?.to_str()).unwrap_or("");
        if name == "shared" {
            shared = Some(off);
        } else if let Some(id) = name.strip_prefix('e').and_then(|n| n.parse::<usize>().ok()).filter(|&id| id < experts)
        {
            routed[id] = Some(off);
        } else {
            return Err(bad(format!("expert index entry {name:?}")));
        }
    }
    let routed = routed
        .into_iter()
        .enumerate()
        .map(|(i, o)| o.ok_or_else(|| bad(format!("expert {i} missing"))))
        .collect::<Result<_>>()?;
    Ok((routed, shared.ok_or_else(|| bad("the expert index has no shared expert"))?))
}

/// What [`DeviceNpu`] needs from a session.
pub trait Device {
    /// `(input, output)` bytes of a graph.
    fn io_bytes(&self, graph: usize) -> Result<(usize, usize)>;
    /// One input row; `out` receives the first `out.len()` output values.
    fn run(&mut self, graph: usize, input: &[f32], out: &mut [f32]) -> Result<()>;
    /// The same with the graph's WEIGHT region rebound to the arena row at `row`.
    fn run_rebound(&mut self, graph: usize, row: u64, input: &[f32], out: &mut [f32]) -> Result<()>;
}

/// A loaded session; expert calls place their input and output at arena offset `io`.
pub struct SessionDevice {
    pub session: dx_rt::Session,
    pub io: u64,
    input: Vec<u8>,
    output: Vec<u8>,
}

impl std::fmt::Debug for SessionDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionDevice").field("io", &self.io).finish_non_exhaustive()
    }
}

impl Device for SessionDevice {
    fn io_bytes(&self, graph: usize) -> Result<(usize, usize)> {
        let m = self.session.model(graph)?;
        Ok((m.input_bytes as usize, m.output_bytes as usize))
    }

    fn run(&mut self, graph: usize, input: &[f32], out: &mut [f32]) -> Result<()> {
        self.session.run_f32_with(
            graph,
            |dst| {
                dst[..input.len()].copy_from_slice(input);
                dst[input.len()..].fill(0.0);
            },
            |y| out.copy_from_slice(&y[..out.len()]),
        )?;
        Ok(())
    }

    fn run_rebound(&mut self, graph: usize, row: u64, input: &[f32], out: &mut [f32]) -> Result<()> {
        let (i, o) = self.io_bytes(graph)?;
        self.input.resize(i, 0);
        self.output.resize(o, 0);
        self.input.fill(0);
        for (d, v) in self.input.as_chunks_mut::<4>().0.iter_mut().zip(input) {
            *d = v.to_le_bytes();
        }
        let call = dx_rt::ArenaCall { graph, input: self.io, row: Some(row) };
        self.session.arena_call(call, Some(&self.input), Some(&mut self.output))?;
        for (v, b) in out.iter_mut().zip(self.output.as_chunks::<4>().0) {
            *v = f32::from_le_bytes(*b);
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum Enc {
    Plus(Vec<f32>),
    TwoPlane { inv_x: f32, k: f32 },
}

#[derive(Clone, Debug)]
struct Bound {
    graph: usize,
    enc: Enc,
}

#[derive(Clone, Debug)]
struct Table {
    graph: usize,
    enc: Enc,
    rows: Vec<u64>,
    shared: u64,
}

/// [`Ling3Npu`] on a [`Device`]: the pack's graphs and expert tables.
#[derive(Debug)]
pub struct DeviceNpu<D> {
    dev: D,
    proj: Vec<HashMap<Proj, Vec<(Bound, usize)>>>,
    tables: Vec<Option<Table>>,
    head: Vec<(Bound, usize)>,
    xin: Vec<f32>,
    yout: Vec<f32>,
}

fn in_scale(path: &Path) -> Result<Vec<f32>> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::system(&path.display().to_string(), &e))?;
    let v: Value = serde_json::from_str(&text).map_err(bad)?;
    v["in_scale"]
        .as_array()
        .ok_or_else(|| bad(format!("{}: no in_scale", path.display())))?
        .iter()
        .map(|x| x.as_f64().map(|x| x as f32).ok_or_else(|| bad("in_scale holds a non-number")))
        .collect()
}

impl<D: Device> DeviceNpu<D> {
    /// Bind `m`'s graphs (in [`Manifest::graphs`] order) on `dev`; `table_base[i]` is layer `i`'s
    /// table offset in the arena. Checks every graph's input and output bytes against `cfg`.
    pub fn new(m: &Manifest, cfg: &Config, dev: D, table_base: &[Option<u64>]) -> Result<Self> {
        m.check(cfg)?;
        let h = cfg.hidden_size;
        let enc = |input: &Input| -> Result<Enc> {
            Ok(match input {
                Input::Plus { scales } => Enc::Plus(in_scale(scales)?),
                Input::TwoPlane { inv_x, k } => Enc::TwoPlane { inv_x: *inv_x, k: *k },
            })
        };
        let check = |dev: &D, graph: usize, e: &Enc, (k, n): (usize, usize), at: &str| -> Result<()> {
            let (i, o) = dev.io_bytes(graph)?;
            let ok = match e {
                Enc::Plus(s) => s.len() == k && i == 4 * k && o == 4 * n,
                Enc::TwoPlane { .. } => i == 8 * k && o >= 4 * n,
            };
            if ok { Ok(()) } else { Err(bad(format!("{at}: graph I/O {i} -> {o} bytes does not fit {k} -> {n}"))) }
        };
        // Row shards of one output: a plus graph's rows come from its output bytes.
        let shards = |dev: &D,
                      first: usize,
                      gs: &[GraphEntry],
                      (k, n): (usize, usize),
                      at: &str|
         -> Result<Vec<(Bound, usize)>> {
            let mut out = Vec::new();
            for (j, g) in gs.iter().enumerate() {
                let e = enc(&g.input)?;
                let rows = if gs.len() == 1 { n } else { dev.io_bytes(first + j)?.1 / 4 };
                check(dev, first + j, &e, (k, rows), &format!("{at} shard {j}"))?;
                out.push((Bound { graph: first + j, enc: e }, rows));
            }
            let total: usize = out.iter().map(|(_, r)| r).sum();
            if total != n || out.iter().any(|(_, r)| *r == 0) {
                return Err(bad(format!("{at}: shards cover {total} rows, want {n}")));
            }
            Ok(out)
        };
        let (mut next, mut proj, mut tables) = (0usize, Vec::new(), Vec::new());
        for (li, l) in m.layers.iter().enumerate() {
            let mut map = HashMap::new();
            for (p, gs) in &l.proj {
                map.insert(*p, shards(&dev, next, gs, p.widths(cfg), &format!("layer {li} {p:?}"))?);
                next += gs.len();
            }
            proj.push(map);
            tables.push(match &l.experts {
                None => None,
                Some(x) => {
                    let base = table_base
                        .get(li)
                        .copied()
                        .flatten()
                        .ok_or_else(|| bad(format!("layer {li}: no table base")))?;
                    let index = std::fs::read_to_string(&x.index)
                        .map_err(|e| Error::system(&x.index.display().to_string(), &e))?;
                    let (rows, shared) = expert_offsets(&index, cfg.num_experts)?;
                    let e = Enc::TwoPlane { inv_x: x.inv_x, k: x.k };
                    check(&dev, next, &e, (h, h), &format!("layer {li} experts"))?;
                    let t = Table {
                        graph: next,
                        enc: e,
                        rows: rows.iter().map(|r| base + r).collect(),
                        shared: base + shared,
                    };
                    next += 1;
                    Some(t)
                }
            });
        }
        let head = shards(&dev, next, &m.head, (h, cfg.vocab_size), "head")?;
        Ok(Self { dev, proj, tables, head, xin: Vec::new(), yout: Vec::new() })
    }

    pub fn device(&self) -> &D {
        &self.dev
    }

    /// Encode `x`, run the graph (rebound to `row` when given) and decode into `out`.
    fn call(&mut self, b: Bound, row: Option<u64>, x: &[f32], out: &mut [f32]) -> Result<()> {
        let gain = match &b.enc {
            Enc::Plus(s) => {
                self.xin.clear();
                self.xin.extend(x.iter().zip(s).map(|(v, s)| v * s));
                let g = self.xin.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-8);
                let inv = 1.0 / g;
                self.xin.iter_mut().for_each(|v| *v *= inv);
                g
            }
            Enc::TwoPlane { inv_x, k } => {
                self.xin.resize(2 * x.len(), 0.0);
                let (hi, lo) = self.xin.split_at_mut(x.len());
                for ((h, l), &v) in hi.iter_mut().zip(lo.iter_mut()).zip(x) {
                    *h = (v * inv_x).round().clamp(-127.0, 127.0) / inv_x;
                    *l = k * (v - *h);
                }
                1.0
            }
        };
        self.yout.resize(out.len(), 0.0);
        match row {
            None => self.dev.run(b.graph, &self.xin, &mut self.yout)?,
            Some(r) => self.dev.run_rebound(b.graph, r, &self.xin, &mut self.yout)?,
        }
        for (o, &y) in out.iter_mut().zip(&self.yout) {
            *o = y * gain;
        }
        Ok(())
    }
}

impl<D: Device> Ling3Npu for DeviceNpu<D> {
    fn proj(&mut self, layer: usize, p: Proj, x: &[f32], out: &mut [f32]) -> Result<()> {
        if p == Proj::Shared {
            let t = self
                .tables
                .get(layer)
                .cloned()
                .flatten()
                .ok_or_else(|| bad(format!("layer {layer} has no experts")))?;
            return self.call(Bound { graph: t.graph, enc: t.enc }, Some(t.shared), x, out);
        }
        let shards = self.proj.get(layer).and_then(|m| m.get(&p)).cloned();
        let shards = shards.ok_or_else(|| bad(format!("layer {layer} has no {p:?} graph")))?;
        let mut at = 0;
        for (b, n) in shards {
            self.call(b, None, x, &mut out[at..at + n])?;
            at += n;
        }
        Ok(())
    }

    fn experts(&mut self, layer: usize, ids: &[usize], x: &[f32], out: &mut [f32]) -> Result<()> {
        let t =
            self.tables.get(layer).cloned().flatten().ok_or_else(|| bad(format!("layer {layer} has no experts")))?;
        for (&e, o) in ids.iter().zip(out.chunks_exact_mut(x.len())) {
            let row = *t.rows.get(e).ok_or_else(|| Error::range(format!("expert {e} out of range")))?;
            self.call(Bound { graph: t.graph, enc: t.enc.clone() }, Some(row), x, o)?;
        }
        Ok(())
    }

    fn head(&mut self, x: &[f32], logits: &mut [f32]) -> Result<()> {
        let mut at = 0;
        for (b, n) in self.head.clone() {
            self.call(b, None, x, &mut logits[at..at + n])?;
            at += n;
        }
        Ok(())
    }
}

/// Where the expert tables sit in the arena.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ArenaLayout {
    /// `(offset, bytes)` of each table, as [`dx_rt::Arena::tables`] takes them.
    pub tables: Vec<(u64, Vec<u8>)>,
    /// Each layer's table offset (`None` for dense layers).
    pub bases: Vec<Option<u64>>,
    /// The first byte after the tables: the expert calls' input and output.
    pub io: u64,
}

/// The arena for `m`'s expert tables, every table and the I/O region at a 4 KiB boundary.
/// Reads each table file.
pub fn arena_tables(m: &Manifest) -> Result<ArenaLayout> {
    let (mut tables, mut bases, mut at) = (Vec::new(), Vec::new(), 0u64);
    for l in &m.layers {
        match &l.experts {
            None => bases.push(None),
            Some(e) => {
                let bytes =
                    std::fs::read(&e.table).map_err(|err| Error::system(&e.table.display().to_string(), &err))?;
                bases.push(Some(at));
                let len = bytes.len() as u64;
                tables.push((at, bytes));
                at = (at + len).next_multiple_of(ALIGN);
            }
        }
    }
    Ok(ArenaLayout { tables, bases, io: at })
}

/// Open a pack on the device: host weights from the manifest's checkpoint, every graph in one
/// session, the expert tables in its arena (plus `io_bytes` for the expert calls' I/O).
pub fn open(manifest: &Path, spin_us: u32, io_bytes: u64) -> Result<(Config, HostWeights, DeviceNpu<SessionDevice>)> {
    let m = Manifest::load(manifest)?;
    let (cfg, w) = load_host(&m.checkpoint)?;
    m.check(&cfg)?;
    for g in m.graphs() {
        if !g.exists() {
            return Err(bad(format!("{} is missing", g.display())));
        }
    }
    let ArenaLayout { tables, bases, io } = arena_tables(&m)?;
    let arena = dx_rt::Arena { bytes: io + io_bytes.next_multiple_of(ALIGN), tables };
    let session = dx_rt::SessionPlan::open(&m.graphs())?.with_arena(arena).load(dx_rt::Submission::Fast, spin_us)?;
    let dev = SessionDevice { session, io, input: Vec::new(), output: Vec::new() };
    let npu = DeviceNpu::new(&m, &cfg, dev, &bases)?;
    Ok((cfg, w, npu))
}

/// `true` when `fold` is the layout [`DeviceNpu`] expects of MLA: `W_UK` in `mla_q`, `W_UV` on
/// the host.
pub fn expects(fold: mla::Fold) -> bool {
    fold == mla::Fold { uk: true, uv: false }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ling3::runner::Runner;
    use crate::ling3::runner::tests::{tiny_config, tiny_weights};

    fn values(seed: u32, n: usize, scale: f32, offset: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 8_388_608.0 - 1.0) * scale + offset
            })
            .collect()
    }

    /// A projection (`[n][k]`) or a SwiGLU in plain FP32.
    #[derive(Clone, Debug)]
    enum Op {
        Lin { k: usize, w: Vec<f32> },
        Glu { d: usize, f: usize, gu: Vec<f32>, down: Vec<f32> },
    }

    impl Op {
        fn lin(seed: u32, n: usize, k: usize) -> Self {
            Self::Lin { k, w: values(seed, n * k, 0.4, 0.0) }
        }
        fn glu(seed: u32, d: usize, f: usize) -> Self {
            Self::Glu { d, f, gu: values(seed, 2 * f * d, 0.4, 0.0), down: values(seed + 1, d * f, 0.4, 0.0) }
        }
        fn apply(&self, x: &[f32]) -> Vec<f32> {
            let mv = |w: &[f32], k: usize, x: &[f32]| -> Vec<f32> {
                w.chunks_exact(k).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
            };
            match self {
                Self::Lin { k, w } => mv(w, *k, x),
                Self::Glu { d, f, gu, down } => {
                    let h = mv(gu, *d, x);
                    let p: Vec<f32> = (0..*f).map(|j| h[j] / (1.0 + (-h[j]).exp()) * h[f + j]).collect();
                    mv(down, *f, &p)
                }
            }
        }
        /// The weights a `--plus` graph holds when the host multiplies its input by `scale`.
        fn unscaled(&self, scale: &[f32]) -> Self {
            match self {
                Self::Lin { k, w } => Self::Lin {
                    k: *k,
                    w: w.chunks_exact(*k).flat_map(|r| r.iter().zip(scale).map(|(a, s)| a / s)).collect(),
                },
                Self::Glu { .. } => unreachable!("SwiGLU graphs take two planes"),
            }
        }
    }

    /// The reference: every op straight in FP32.
    struct Direct {
        proj: HashMap<(usize, Proj), Op>,
        experts: HashMap<(usize, usize), Op>,
        head: Op,
    }

    impl Ling3Npu for Direct {
        fn proj(&mut self, layer: usize, p: Proj, x: &[f32], out: &mut [f32]) -> Result<()> {
            out.copy_from_slice(&self.proj[&(layer, p)].apply(x));
            Ok(())
        }
        fn experts(&mut self, layer: usize, ids: &[usize], x: &[f32], out: &mut [f32]) -> Result<()> {
            for (&e, o) in ids.iter().zip(out.chunks_exact_mut(x.len())) {
                o.copy_from_slice(&self.experts[&(layer, e)].apply(x));
            }
            Ok(())
        }
        fn head(&mut self, x: &[f32], logits: &mut [f32]) -> Result<()> {
            logits.copy_from_slice(&self.head.apply(x));
            Ok(())
        }
    }

    /// Graphs as the device would see them: a `--plus` graph gets the scaled, normalized row; a
    /// two-plane graph gets `[x_hi, k (x - x_hi)]` and pads its output; a rebound call takes its
    /// weights from the arena row.
    #[derive(Clone, Debug)]
    struct FakeGraph {
        /// The weights, unless the call rebinds them.
        op: Option<Op>,
        /// The plane ratio of a two-plane input.
        k: Option<f32>,
        io: (usize, usize),
    }

    #[derive(Debug, Default)]
    struct Fake {
        graphs: Vec<FakeGraph>,
        rows: HashMap<u64, Op>,
        rebound: usize,
    }

    impl Device for Fake {
        fn io_bytes(&self, graph: usize) -> Result<(usize, usize)> {
            Ok(self.graphs[graph].io)
        }
        fn run(&mut self, graph: usize, input: &[f32], out: &mut [f32]) -> Result<()> {
            let FakeGraph { op, k, .. } = &self.graphs[graph];
            let x = match k {
                Some(k) => {
                    let (hi, lo) = input.split_at(input.len() / 2);
                    hi.iter().zip(lo).map(|(h, l)| h + l / k).collect()
                }
                None => input.to_vec(),
            };
            out.copy_from_slice(&op.as_ref().expect("a fixed graph").apply(&x)[..out.len()]);
            Ok(())
        }
        fn run_rebound(&mut self, graph: usize, row: u64, input: &[f32], out: &mut [f32]) -> Result<()> {
            self.rebound += 1;
            let k = self.graphs[graph].k.expect("expert graphs take two planes");
            let (hi, lo) = input.split_at(input.len() / 2);
            let x: Vec<f32> = hi.iter().zip(lo).map(|(h, l)| h + l / k).collect();
            let op = self.rows.get(&row).ok_or_else(|| Error::invalid(format!("no expert at row {row}")))?;
            out.copy_from_slice(&op.apply(&x)[..out.len()]);
            Ok(())
        }
    }

    const STRIDE: u64 = 4096;

    /// A pack for the tiny config: manifest, scales and index files in `dir`; the device's fake
    /// graphs and arena rows; the FP32 reference over the same weights.
    fn pack(dir: &Path) -> (Manifest, Fake, Direct, Vec<Option<u64>>) {
        let cfg = tiny_config();
        std::fs::create_dir_all(dir).unwrap();
        let (h, (inv_x, k)) = (cfg.hidden_size, (9.5f32, 256.0f32));
        let mut fake = Fake::default();
        let mut direct = Direct { proj: HashMap::new(), experts: HashMap::new(), head: Op::lin(9, cfg.vocab_size, h) };
        let plus = |name: String, op: &Op, kn: (usize, usize), seed: u32, fake: &mut Fake| -> Value {
            let scale = values(seed, kn.0, 0.5, 1.0);
            std::fs::write(dir.join(format!("{name}.json")), serde_json::json!({ "in_scale": scale }).to_string())
                .unwrap();
            fake.graphs.push(FakeGraph { op: Some(op.unscaled(&scale)), k: None, io: (4 * kn.0, 4 * kn.1) });
            serde_json::json!({"graph": format!("{name}.dxnn"), "scales": format!("{name}.json"), "bits": 6})
        };
        let (mut layers, mut bases) = (Vec::new(), Vec::new());
        for i in 0..cfg.num_hidden_layers {
            let seed = 1000 * (i as u32 + 1);
            let mut l = serde_json::Map::new();
            let projs: &[Proj] = match cfg.mixer(i) {
                Mixer::Kda => &[Proj::KdaIn, Proj::Out],
                Mixer::Mla => &[Proj::MlaA, Proj::MlaQ, Proj::Out],
            };
            for (j, &p) in projs.iter().enumerate() {
                let (kk, n) = p.widths(&cfg);
                let op = Op::lin(seed + j as u32, n, kk);
                let key = ORDER.iter().find(|(q, _)| *q == p).unwrap().1;
                let s = seed + 50 + j as u32;
                if (i, p) == (0, Proj::KdaIn) {
                    // Two row shards of 50 and 32 outputs.
                    let Op::Lin { w, .. } = &op else { unreachable!() };
                    let parts = [(0, 50), (50, n - 50)].map(|(a, r)| {
                        let shard = Op::Lin { k: kk, w: w[a * kk..(a + r) * kk].to_vec() };
                        plus(format!("l{i}_{key}{a}"), &shard, (kk, r), s + a as u32, &mut fake)
                    });
                    l.insert(key.into(), Value::Array(parts.into()));
                } else {
                    l.insert(key.into(), plus(format!("l{i}_{key}"), &op, (kk, n), s, &mut fake));
                }
                direct.proj.insert((i, p), op);
            }
            if cfg.is_moe(i) {
                let base = (i as u64) << 20;
                let mut entries = Vec::new();
                for e in 0..=cfg.num_experts {
                    let op = Op::glu(seed + 100 + 2 * e as u32, h, cfg.moe_intermediate_size);
                    let off = e as u64 * STRIDE;
                    fake.rows.insert(base + off, op.clone());
                    let name = if e == cfg.num_experts { "shared".to_string() } else { format!("e{e:03}") };
                    entries.push(serde_json::json!({"source": format!("/build/l{i}/{name}"), "offset": off}));
                    if e == cfg.num_experts {
                        direct.proj.insert((i, Proj::Shared), op);
                    } else {
                        direct.experts.insert((i, e), op);
                    }
                }
                entries.reverse(); // the index order does not matter
                std::fs::write(
                    dir.join(format!("l{i}_index.json")),
                    serde_json::json!({ "experts": entries }).to_string(),
                )
                .unwrap();
                fake.graphs.push(FakeGraph { op: None, k: Some(k), io: (8 * h, 4 * (h + 8)) });
                let g = format!("l{i}_experts");
                l.insert(
                    "experts".into(),
                    serde_json::json!({"graph": format!("{g}.dxnn"), "table": format!("{g}.bin"),
                        "index": format!("l{i}_index.json"), "inv_x": inv_x, "k": k, "bits": 4}),
                );
                bases.push(Some(base));
            } else {
                let op = Op::glu(seed + 90, h, cfg.intermediate_size);
                fake.graphs.push(FakeGraph { op: Some(op.clone()), k: Some(k), io: (8 * h, 4 * (h + 8)) });
                direct.proj.insert((i, Proj::Dense), op);
                l.insert(
                    "dense".into(),
                    serde_json::json!({"graph": format!("l{i}_ffn.dxnn"), "inv_x": inv_x, "k": k}),
                );
                bases.push(None);
            }
            layers.push(Value::Object(l));
        }
        let mut head = Vec::new();
        let full = direct.head.clone();
        for (s, rows) in [(0usize, 30usize), (30, 20)] {
            let Op::Lin { k: hk, w } = &full else { unreachable!() };
            let shard = Op::Lin { k: *hk, w: w[s * hk..(s + rows) * hk].to_vec() };
            head.push(plus(format!("head{s}"), &shard, (h, rows), 77 + s as u32, &mut fake));
        }
        let manifest = serde_json::json!({"version": 1, "checkpoint": "hf", "layers": layers, "head": head});
        std::fs::write(dir.join("ling3.json"), manifest.to_string()).unwrap();
        (Manifest::load(&dir.join("ling3.json")).unwrap(), fake, direct, bases)
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dx-llm-ling3-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn device_executor_matches_fp32_math_through_the_manifest() {
        let dir = scratch("device");
        let (m, fake, mut direct, bases) = pack(&dir);
        let cfg = tiny_config();
        assert_eq!(m.graphs().len(), fake.graphs.len());
        assert_eq!(m.checkpoint, dir.join("hf"));
        let mut dev = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap();
        let (mut a, mut b) = (
            Runner::new(cfg.clone(), tiny_weights(&cfg), 32, 1).unwrap(),
            Runner::new(cfg.clone(), tiny_weights(&cfg), 32, 1).unwrap(),
        );
        let mut worst = 0.0f64;
        for &t in &[1u32, 7, 3, 12, 40, 2] {
            let x = a.step(&mut dev, t).unwrap().to_vec();
            let y = b.step(&mut direct, t).unwrap().to_vec();
            worst = worst.max(crate::ling3::rel_error(&x, &y));
        }
        assert!(worst < 1e-5, "logits differ by {worst:.2e}");
        // 3 MoE layers x 6 tokens x (4 routed + 1 shared) rebound calls.
        assert_eq!(dev.device().rebound, 3 * 6 * 5);
        a.reset();
        b.reset();
        let ga = a.generate(&mut dev, &[5, 9], 5, None, |_, _| {}).unwrap();
        let gb = b.generate(&mut direct, &[5, 9], 5, None, |_, _| {}).unwrap();
        assert_eq!(ga, gb);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn manifest_and_graph_sizes_are_checked() {
        let dir = scratch("checks");
        let (m, fake, _, bases) = pack(&dir);
        let cfg = tiny_config();
        // A KDA layer without its input projection.
        let mut broken = m.clone();
        broken.layers[1].proj.retain(|(p, _)| *p != Proj::KdaIn);
        assert!(broken.check(&cfg).is_err());
        // An expert graph whose input is one plane wide.
        let mut small = Fake { graphs: fake.graphs.clone(), rows: HashMap::new(), rebound: 0 };
        let experts = 3 + 1 + 2; // layer 0: two kda_in shards, out, dense; layer 1: kda_in, out, experts
        small.graphs[experts].io = (4 * cfg.hidden_size, 4 * cfg.hidden_size);
        let err = DeviceNpu::new(&m, &cfg, small, &bases).unwrap_err();
        assert!(err.message.contains("layer 1 experts"), "{err}");
        // A missing table base.
        assert!(DeviceNpu::new(&m, &cfg, fake, &[None; 4]).is_err());
        assert!(Manifest::parse(r#"{"version": 2}"#, &dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn expert_index_offsets_and_arena_layout() {
        let index = r#"{"experts": [{"source": "a/e001", "offset": 128}, {"source": "a/e000", "offset": 64},
            {"source": "a/shared", "offset": 192}]}"#;
        assert_eq!(expert_offsets(index, 2).unwrap(), (vec![64, 128], 192));
        assert!(expert_offsets(index, 3).is_err(), "expert 2 is missing");
        assert!(expert_offsets(r#"{"experts": [{"source": "e000", "offset": 65}]}"#, 1).is_err(), "unaligned");
        let dir = scratch("arena");
        let (m, ..) = pack(&dir);
        for (i, l) in m.layers.iter().enumerate() {
            if let Some(e) = &l.experts {
                std::fs::write(&e.table, vec![i as u8; 5000 + i]).unwrap();
            }
        }
        let ArenaLayout { tables, bases, io } = arena_tables(&m).unwrap();
        assert_eq!(bases, [None, Some(0), Some(8192), Some(16384)]);
        assert_eq!(
            tables.iter().map(|(o, b)| (*o, b.len())).collect::<Vec<_>>(),
            [(0, 5001), (8192, 5002), (16384, 5003)]
        );
        assert_eq!(io, 24576);
        assert!(expects(mla::Fold { uk: true, uv: false }) && !expects(mla::Fold::BOTH));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
