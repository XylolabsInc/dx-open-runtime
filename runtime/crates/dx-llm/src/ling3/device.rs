// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Ling-3.0 on DX-M1 graphs: a pack manifest, one session whose arena holds every layer's expert
//! table, routed experts called by rebinding the expert graph's WEIGHT region to an expert's
//! table row (`Session::arena_call`, one synchronous call per expert).
//!
//! # Pack manifest (`ling3.json`, versions 1 and 2)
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
//! - One object per layer, in order. A pack may hold only the model's first layers: the runner
//!   then runs those, on the whole model's mixer schedule (`config.json` keeps the model's
//!   `num_hidden_layers`; the checkpoint needs only those layers' tensors). `kda_in` is `q | k | v | f | g | b` (hidden -> `5 * 2048 +
//!   16`), `mla_a` is `q_a | kv_a | g` (hidden -> `256 + 576 + 16`), `mla_q` is `q_b` with `W_UK`
//!   folded in (`256 -> 16 x (512 + 64)`, rows in the order `mla_q_rows` names),
//!   `out` is `o_proj` or `dense`. KDA layers have `kda_in`, MLA layers `mla_a` and `mla_q`, every
//!   layer `out`. Dense layers have `dense`; MoE layers have `experts`.
//! - `mla_q_rows`: the row order of every `mla_q` output. `"latents_then_rope"` is all heads' 512
//!   latent rows, then all heads' 64 rope rows (what `ling3_plus.py` builds); `"per_head"` is each
//!   head's latent rows followed by its rope rows. A pack with an MLA layer must name it: nothing
//!   in the graphs tells the two apart, and the wrong one gives fluent, wrong text.
//! - `head`: the LM head's row shards, outputs in vocabulary order. A truncated pack may leave it
//!   empty; the runner then sees zero logits, so only its NPU calls are meaningful. Any projection may likewise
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
//! - `shared`: a graph of its own (an `F`) for the shared expert, for a width the table's graph does
//!   not have. It replaces the table's `shared` entry, which stays unused. A pack with it has
//!   `"version": 2`, so that a runner without this feature refuses it, and has it in every MoE layer.
//!
//! - `E` may add `"slots": {"graph": "l01_slots.dxnn", "spec": "l01_slots.json"}`: the
//!   `dxcc expert-slots` graph of `slots` copies of the expert graph over the whole layer table,
//!   and its spec: `{"slots": 3, "commands": 87, "record_bytes": 960, "stride": S, "entries": 129,
//!   "list": "l01_slots.cmd", "patches": "l01_slot_patches.bin", "records": [[...], ...]}`.
//!   `list` is the slot graph's command records as stored in its RMAP; `records[s]` are the record
//!   numbers `patch_slot` rewrites for slot `s` (the same count `P` for every slot); `patches`
//!   holds those records patched to each table section, `[slot][section][P][record_bytes]`.
//!
//! The session loads, in order, each layer's projections (`kda_in`, `mla_a`, `mla_q`, `out`,
//! `dense`, `shared`), its expert graph and, with slot calls only, its slot graph, then the head shards. The arena holds every
//! table at a 4 KiB boundary, then the expert calls' input and output.
//!
//! # Slot calls (off by default)
//!
//! With [`DeviceNpu::enable_slot_calls`] an MoE layer runs its routed experts as
//! `ceil(top_k / slots)` calls of the slot graph instead of one rebound call each. The driver
//! refuses to write device memory while the window is mapped, so each call's command list
//! (`list` with its slots' patched records copied in) reaches the arena as part of an earlier
//! call's input: the shared-expert call, which runs first, uploads `[its input | list 0 | list 1
//! | ...]` into the carrier region, and slot call `j` then runs the records of list `j` there, its
//! WEIGHT bound to the whole layer table and its own input and output in a separate region. The
//! driver copies a plan's input before it runs it and waits for that copy before it queues the
//! next plan, so the lists are in place when the slot calls read them. The calls run one after
//! another for now. Spare slots of the last call repeat its first expert and are dropped. This
//! path stays off until a stale-command canary passes on silicon.

use super::host::load_host_layers;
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
    pub slots: Option<SlotEntry>,
}

/// A layer's slot graph and its spec file.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotEntry {
    pub graph: PathBuf,
    pub spec: PathBuf,
}

/// One layer of the manifest.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerEntry {
    /// Each projection's row shards, outputs in order.
    pub proj: Vec<(Proj, Vec<GraphEntry>)>,
    pub experts: Option<ExpertEntry>,
}

/// Row order of the folded `q_b` output (`mla_q_rows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QRows {
    /// Each head's latent rows followed by its rope rows, the order [`mla::step`] reads.
    PerHead,
    /// All heads' latent rows, then all heads' rope rows.
    LatentsThenRope,
}

impl QRows {
    /// Copy one output row `y` into the per-head order.
    fn to_per_head(self, s: &mla::Shape, y: &[f32], out: &mut [f32]) {
        let (r, rope) = (s.kv_rank, s.rope);
        match self {
            Self::PerHead => out.copy_from_slice(y),
            Self::LatentsThenRope => {
                let (lat, pe) = y.split_at(s.heads * r);
                for ((o, l), p) in out.chunks_exact_mut(r + rope).zip(lat.chunks_exact(r)).zip(pe.chunks_exact(rope)) {
                    o[..r].copy_from_slice(l);
                    o[r..].copy_from_slice(p);
                }
            }
        }
    }
}

/// A parsed `ling3.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    /// `None` when the pack does not name it, which only a pack without MLA layers may do.
    pub mla_q_rows: Option<QRows>,
    /// Version 2: every MoE layer has a shared graph of its own.
    pub own_shared: bool,
    pub dir: PathBuf,
    pub checkpoint: PathBuf,
    pub layers: Vec<LayerEntry>,
    pub head: Vec<GraphEntry>,
}

/// Session order of a layer's projections.
const ORDER: [(Proj, &str); 6] = [
    (Proj::KdaIn, "kda_in"),
    (Proj::MlaA, "mla_a"),
    (Proj::MlaQ, "mla_q"),
    (Proj::Out, "out"),
    (Proj::Dense, "dense"),
    (Proj::Shared, "shared"),
];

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
        let version = v["version"].as_u64();
        if !matches!(version, Some(1 | 2)) {
            return Err(bad("version must be 1 or 2"));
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
                if e.get("shared").is_some() {
                    return Err(bad(format!("{at}: shared belongs to the layer, not to its experts")));
                }
                entry.experts = Some(ExpertEntry {
                    graph: path(e, "graph", &at)?,
                    table: path(e, "table", &at)?,
                    index: path(e, "index", &at)?,
                    inv_x: num(e, "inv_x", &at)?,
                    k: num(e, "k", &at)?,
                    bits: bits(e),
                    slots: match e.get("slots") {
                        None => None,
                        Some(sl) => Some(SlotEntry { graph: path(sl, "graph", &at)?, spec: path(sl, "spec", &at)? }),
                    },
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
        let mla_q_rows = match v.get("mla_q_rows").map(|x| x.as_str()) {
            None => None,
            Some(Some("per_head")) => Some(QRows::PerHead),
            Some(Some("latents_then_rope")) => Some(QRows::LatentsThenRope),
            Some(_) => return Err(bad("mla_q_rows must be \"per_head\" or \"latents_then_rope\"")),
        };
        Ok(Self {
            mla_q_rows,
            own_shared: version == Some(2),
            dir: dir.to_path_buf(),
            checkpoint: path(&v, "checkpoint", "manifest")?,
            layers,
            head,
        })
    }

    /// Refuse a manifest whose layers do not follow `cfg`'s schedule.
    pub fn check(&self, cfg: &Config) -> Result<()> {
        if self.layers.len() != cfg.num_hidden_layers {
            return Err(bad(format!("{} layers, want {}", self.layers.len(), cfg.num_hidden_layers)));
        }
        if self.head.is_empty() && self.layers.len() >= cfg.schedule_layers {
            return Err(bad("no head shards (only a truncated pack may leave them out)"));
        }
        for (i, l) in self.layers.iter().enumerate() {
            let has = |p: Proj| l.proj.iter().any(|(q, _)| *q == p);
            let mixer_ok = match cfg.mixer(i) {
                Mixer::Kda => has(Proj::KdaIn) && !has(Proj::MlaA) && !has(Proj::MlaQ),
                Mixer::Mla => has(Proj::MlaA) && has(Proj::MlaQ) && !has(Proj::KdaIn),
            };
            let ffn_ok = if cfg.is_moe(i) {
                l.experts.is_some() && !has(Proj::Dense)
            } else {
                has(Proj::Dense) && !has(Proj::Shared)
            };
            if !(mixer_ok && has(Proj::Out) && ffn_ok) {
                return Err(bad(format!("layer {i} does not match the {:?} schedule", cfg.mixer(i))));
            }
            // The other shared expert would run without a word, here or in a version 1 runner.
            if cfg.is_moe(i) && has(Proj::Shared) != self.own_shared {
                return Err(bad(if self.own_shared {
                    format!("layer {i}: a version 2 pack has a shared graph in every MoE layer")
                } else {
                    format!("layer {i}: a shared graph needs version 2")
                }));
            }
            if cfg.mixer(i) == Mixer::Mla && self.mla_q_rows.is_none() {
                return Err(bad(
                    "mla_q_rows is missing, so the attention rows could be read in the wrong order; export the pack \
                     again with ling3_plus.py from dx-open-compiler v0.2.0 or newer",
                ));
            }
        }
        Ok(())
    }

    /// Leave the slot graphs out. Each one's file holds its whole layer table as WEIGHT, so a
    /// session that never calls them must not load them.
    pub fn without_slots(mut self) -> Self {
        for e in self.layers.iter_mut().filter_map(|l| l.experts.as_mut()) {
            e.slots = None;
        }
        self
    }

    /// Graph files in session order.
    pub fn graphs(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for l in &self.layers {
            out.extend(l.proj.iter().flat_map(|(_, g)| g.iter().map(|g| g.graph.clone())));
            if let Some(e) = &l.experts {
                out.push(e.graph.clone());
                out.extend(e.slots.iter().map(|sl| sl.graph.clone()));
            }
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

/// A slot graph's command records and their per-section patches.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotSpec {
    pub slots: usize,
    pub commands: usize,
    pub record_bytes: usize,
    pub stride: u64,
    pub entries: usize,
    /// Per slot, the record numbers a section change rewrites.
    pub records: Vec<Vec<usize>>,
    list: Vec<u8>,
    patches: Vec<u8>,
}

impl SlotSpec {
    pub fn load(path: &Path) -> Result<Self> {
        let read = |p: &Path| std::fs::read(p).map_err(|e| Error::system(&p.display().to_string(), &e));
        let v: Value = serde_json::from_slice(&read(path)?).map_err(bad)?;
        let dir = path.parent().unwrap_or(Path::new("."));
        let file = |key: &str| -> Result<Vec<u8>> {
            read(&dir.join(v[key].as_str().ok_or_else(|| bad(format!("{}: no {key}", path.display())))?))
        };
        let n = |key: &str| v[key].as_u64().ok_or_else(|| bad(format!("{}: no {key}", path.display())));
        let records = v["records"]
            .as_array()
            .ok_or_else(|| bad("slot spec without records"))?
            .iter()
            .map(|r| r.as_array().map(|r| r.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()))
            .collect::<Option<Vec<Vec<usize>>>>()
            .ok_or_else(|| bad("slot spec records must be lists of record numbers"))?;
        Self::new(
            n("slots")? as usize,
            n("commands")? as usize,
            n("record_bytes")? as usize,
            n("stride")?,
            n("entries")? as usize,
            records,
            file("list")?,
            file("patches")?,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        slots: usize,
        commands: usize,
        record_bytes: usize,
        stride: u64,
        entries: usize,
        records: Vec<Vec<usize>>,
        list: Vec<u8>,
        patches: Vec<u8>,
    ) -> Result<Self> {
        let p = records.first().map_or(0, Vec::len);
        let sorted = records.iter().all(|r| r.len() == p && r.windows(2).all(|w| w[0] < w[1]));
        let ok = slots > 0
            && records.len() == slots
            && p > 0
            && sorted
            && records.iter().flatten().all(|&r| r < commands)
            && record_bytes as u64 == dx_rt::COMMAND_BYTES
            && stride > 0
            && stride.is_multiple_of(64)
            && list.len() == commands * record_bytes
            && patches.len() == slots * entries * p * record_bytes;
        if !ok {
            return Err(bad(format!(
                "slot spec: {slots} slots of {commands} records, {} patch bytes for {entries} sections",
                patches.len()
            )));
        }
        Ok(Self { slots, commands, record_bytes, stride, entries, records, list, patches })
    }

    /// Bytes of one command list.
    pub fn list_bytes(&self) -> usize {
        self.list.len()
    }

    /// The command list with slot `s` reading table section `sections[s]`.
    pub fn patched(&self, sections: &[usize], out: &mut [u8]) -> Result<()> {
        if sections.len() != self.slots || out.len() != self.list.len() || sections.iter().any(|&e| e >= self.entries) {
            return Err(bad(format!("slot sections {sections:?}")));
        }
        out.copy_from_slice(&self.list);
        let (rb, p) = (self.record_bytes, self.records[0].len());
        for (s, (&e, recs)) in sections.iter().zip(&self.records).enumerate() {
            let at = ((s * self.entries + e) * p) * rb;
            for (k, &r) in recs.iter().enumerate() {
                out[r * rb..(r + 1) * rb].copy_from_slice(&self.patches[at + k * rb..at + (k + 1) * rb]);
            }
        }
        Ok(())
    }
}

/// Arena regions of the slot calls: the carrier's span (the shared-expert call's input, the
/// carried command lists, its output) and each slot call's own input and output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotRegions {
    pub carrier: u64,
    pub carrier_bytes: u64,
    pub io: Vec<u64>,
    pub io_bytes: u64,
}

/// What [`DeviceNpu`] needs from a session.
pub trait Device {
    /// `(input, output)` bytes of a graph.
    fn io_bytes(&self, graph: usize) -> Result<(usize, usize)>;
    /// A graph's command records and the bytes of WEIGHT it reads.
    fn commands_and_weight(&self, graph: usize) -> Result<(usize, u64)>;
    /// One input row; `out` receives the first `out.len()` output values.
    fn run(&mut self, graph: usize, input: &[f32], out: &mut [f32]) -> Result<()>;
    /// The same with the graph's WEIGHT region rebound to the arena row at `row`.
    fn run_rebound(&mut self, graph: usize, row: u64, input: &[f32], out: &mut [f32]) -> Result<()>;
    /// Bytes a call of `graph` spans from its input offset: its input and its output region.
    fn extent(&self, graph: usize) -> Result<u64>;
    /// Run `graph` rebound to `row` with `upload` (its input, then carried bytes) at arena `at`.
    fn carry(&mut self, graph: usize, row: u64, at: u64, upload: &[u8], out: &mut [f32]) -> Result<()>;
    /// Run the command records at arena `cmd` as a call of `graph`: WEIGHT at `row`, input at `at`.
    fn run_list(&mut self, graph: usize, cmd: u64, row: u64, at: u64, input: &[f32], out: &mut [f32]) -> Result<()>;
}

/// Writes each NPU call's whole input and output as `NNNNN-gGGG-<graph>[-at<N>].in` and `.out`:
/// the call number, the session graph index (the order of [`Manifest::graphs`]), the graph file's
/// stem and, for a rebound call, the offset in its table file; little-endian FP32. A `dxcc-sim`
/// run and a device run of one pack and prompt write the same names.
#[derive(Debug)]
pub struct Trace {
    dir: PathBuf,
    /// Graph file stems in session order.
    stems: Vec<String>,
    calls: usize,
}

impl Trace {
    pub fn new(dir: &Path, m: &Manifest) -> Result<Self> {
        std::fs::create_dir_all(dir).map_err(|e| Error::system(&dir.display().to_string(), &e))?;
        // Files of an earlier run would spoil a comparison.
        if std::fs::read_dir(dir).map_err(|e| Error::system(&dir.display().to_string(), &e))?.next().is_some() {
            return Err(bad(format!("the trace folder {} is not empty", dir.display())));
        }
        let stem = |g: &PathBuf| g.file_stem().and_then(|s| s.to_str()).unwrap_or("graph").to_string();
        Ok(Self { dir: dir.to_path_buf(), stems: m.graphs().iter().map(stem).collect(), calls: 0 })
    }

    /// Record one call; `at` is a rebound call's offset in its table file.
    pub fn write(&mut self, graph: usize, at: Option<u64>, input: &[u8], output: &[u8]) -> Result<()> {
        let stem = self.stems.get(graph).ok_or_else(|| Error::range(format!("graph {graph} out of range")))?;
        let at = at.map_or(String::new(), |at| format!("-at{at}"));
        for (ext, data) in [("in", input), ("out", output)] {
            let p = self.dir.join(format!("{:05}-g{graph:03}-{stem}{at}.{ext}", self.calls));
            std::fs::write(&p, data).map_err(|e| Error::system(&p.display().to_string(), &e))?;
        }
        self.calls += 1;
        Ok(())
    }
}

/// The first `out.len()` values of an arena call's output. The session fills the output window with
/// ones (NaN) before such a call, so a value that is not finite was not copied back. A graph that reports
/// success without writing its output is not noticed: an earlier call's values are finite too.
fn finite(graph: usize, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    for (v, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *v = f32::from_le_bytes(*b);
    }
    match out.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(i) => Err(Error::runtime(format!("graph {graph} left output {i} unwritten or not finite"))),
    }
}

/// A loaded session; expert calls place their input and output at arena offset `io`.
pub struct SessionDevice {
    pub session: dx_rt::Session,
    pub io: u64,
    /// Keep every plain and rebound call's input and output (slot calls are not traced).
    pub trace: Option<Trace>,
    /// Table offsets in the arena, ascending.
    tables: Vec<u64>,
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

    fn commands_and_weight(&self, graph: usize) -> Result<(usize, u64)> {
        let m = self.session.model(graph)?;
        Ok((m.commands as usize, u64::from(m.weight.size)))
    }

    fn run(&mut self, graph: usize, input: &[f32], out: &mut [f32]) -> Result<()> {
        let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let (mut sent, mut got) = (Vec::new(), Vec::new());
        let traced = self.trace.is_some();
        self.session.run_f32_with(
            graph,
            |dst| {
                dst[..input.len()].copy_from_slice(input);
                dst[input.len()..].fill(0.0);
                if traced {
                    sent = bytes(dst);
                }
            },
            |y| {
                out.copy_from_slice(&y[..out.len()]);
                if traced {
                    got = bytes(y);
                }
            },
        )?;
        match &mut self.trace {
            Some(t) => t.write(graph, None, &sent, &got),
            None => Ok(()),
        }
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
        finite(graph, &self.output, out)?;
        if let Some(t) = &mut self.trace {
            let base = self.tables.iter().rev().find(|&&b| b <= row).copied().unwrap_or(0);
            t.write(graph, Some(row - base), &self.input, &self.output)?;
        }
        Ok(())
    }

    fn extent(&self, graph: usize) -> Result<u64> {
        let m = self.session.model(graph)?;
        Ok(u64::from(m.input_bytes) + u64::from(m.output_arena))
    }

    fn carry(&mut self, graph: usize, row: u64, at: u64, upload: &[u8], out: &mut [f32]) -> Result<()> {
        let o = self.io_bytes(graph)?.1;
        self.output.resize(o, 0);
        let input_bytes = u32::try_from(upload.len()).map_err(|_| Error::invalid("carried upload too large"))?;
        let call = dx_rt::ArenaCall { graph, input: at, row: Some(row) };
        let carried = dx_rt::ArenaBinding { input_bytes: Some(input_bytes), ..Default::default() };
        self.session.arena_call_bound(call, carried, Some(upload), Some(&mut self.output))?;
        finite(graph, &self.output, out)
    }

    fn run_list(&mut self, graph: usize, cmd: u64, row: u64, at: u64, input: &[f32], out: &mut [f32]) -> Result<()> {
        let (i, o) = self.io_bytes(graph)?;
        self.input.resize(i, 0);
        self.output.resize(o, 0);
        self.input.fill(0);
        for (d, v) in self.input.as_chunks_mut::<4>().0.iter_mut().zip(input) {
            *d = v.to_le_bytes();
        }
        let call = dx_rt::ArenaCall { graph, input: at, row: Some(row) };
        let listed = dx_rt::ArenaBinding { cmds: Some(cmd), ..Default::default() };
        self.session.arena_call_bound(call, listed, Some(&self.input), Some(&mut self.output))?;
        finite(graph, &self.output, out)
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
    base: u64,
    slots: Option<Slots>,
}

#[derive(Clone, Debug)]
struct Slots {
    graph: usize,
    spec: std::sync::Arc<SlotSpec>,
    /// Table section of each routed expert, and of the shared one.
    sections: Vec<usize>,
}

/// [`Ling3Npu`] on a [`Device`]: the pack's graphs and expert tables.
#[derive(Debug)]
pub struct DeviceNpu<D> {
    dev: D,
    proj: Vec<HashMap<Proj, Vec<(Bound, usize)>>>,
    tables: Vec<Option<Table>>,
    head: Vec<(Bound, usize)>,
    mla: mla::Shape,
    q_rows: QRows,
    qrow: Vec<f32>,
    xin: Vec<f32>,
    yout: Vec<f32>,
    slot_calls: Option<SlotRegions>,
    /// The shared expert's output of the last slot-call layer, for the [`Proj::Shared`] call
    /// that follows.
    shared_out: Option<(usize, Vec<f32>)>,
    carried: Vec<u8>,
}

/// `[x_hi, k (x - x_hi)]`, `x_hi` being `x` on the grid of `1 / inv_x` (codes clipped to +-127).
fn encode_two_plane(x: &[f32], inv_x: f32, k: f32, out: &mut [f32]) {
    let (hi, lo) = out.split_at_mut(x.len());
    for ((h, l), &v) in hi.iter_mut().zip(lo.iter_mut()).zip(x) {
        *h = (v * inv_x).round().clamp(-127.0, 127.0) / inv_x;
        *l = k * (v - *h);
    }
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
                    let table = std::fs::metadata(&x.table)
                        .map_err(|e| Error::system(&x.table.display().to_string(), &e))?
                        .len();
                    // A rebound call reads the graph's whole WEIGHT from the expert's offset.
                    let weight = dev.commands_and_weight(next)?.1;
                    if let Some(at) =
                        rows.iter().chain([&shared]).find(|&&r| r.checked_add(weight).is_none_or(|end| end > table))
                    {
                        return Err(bad(format!(
                            "layer {li}: expert offset {at} and {weight} WEIGHT bytes pass the table's {table}"
                        )));
                    }
                    next += 1;
                    let slots = match &x.slots {
                        None => None,
                        Some(sl) => {
                            let spec = SlotSpec::load(&sl.spec)?;
                            let at = format!("layer {li} slots");
                            let section = |off: u64| -> Result<usize> {
                                let e = (off / spec.stride) as usize;
                                if off.is_multiple_of(spec.stride) && e < spec.entries {
                                    Ok(e)
                                } else {
                                    Err(bad(format!("{at}: expert offset {off} is not a table section")))
                                }
                            };
                            let mut sections = rows.iter().map(|&r| section(r)).collect::<Result<Vec<_>>>()?;
                            sections.push(section(shared)?);
                            let (i, o) = dev.io_bytes(next)?;
                            if i != 8 * h || o < 4 * h * spec.slots {
                                return Err(bad(format!("{at}: graph I/O {i} -> {o} bytes for {} slots", spec.slots)));
                            }
                            let (commands, weight) = dev.commands_and_weight(next)?;
                            if commands != spec.commands {
                                return Err(bad(format!(
                                    "{at}: the spec lists {} commands, the slot graph runs {commands}",
                                    spec.commands
                                )));
                            }
                            // The slot graph's sources span the whole table, so all three sizes agree.
                            if weight != table || spec.stride.checked_mul(spec.entries as u64) != Some(table) {
                                return Err(bad(format!(
                                    "{at}: the slot graph reads {weight} bytes and the spec has {} sections of {}, \
                                     for a table of {table}",
                                    spec.entries, spec.stride
                                )));
                            }
                            let g = Slots { graph: next, spec: std::sync::Arc::new(spec), sections };
                            next += 1;
                            Some(g)
                        }
                    };
                    Some(Table {
                        graph: next - 1 - usize::from(slots.is_some()),
                        enc: e,
                        rows: rows.iter().map(|r| base + r).collect(),
                        shared: base + shared,
                        base,
                        slots,
                    })
                }
            });
        }
        let head =
            if m.head.is_empty() { Vec::new() } else { shards(&dev, next, &m.head, (h, cfg.vocab_size), "head")? };
        Ok(Self {
            dev,
            proj,
            tables,
            head,
            mla: cfg.mla_shape(),
            q_rows: m.mla_q_rows.unwrap_or(QRows::PerHead),
            qrow: Vec::new(),
            xin: Vec::new(),
            yout: Vec::new(),
            slot_calls: None,
            shared_out: None,
            carried: Vec::new(),
        })
    }

    pub fn device_mut(&mut self) -> &mut D {
        &mut self.dev
    }

    pub fn device(&self) -> &D {
        &self.dev
    }

    /// Whether the pack has a head (a truncated pack may not).
    pub fn has_head(&self) -> bool {
        !self.head.is_empty()
    }

    /// Slot calls per MoE layer: `ceil(top_k / slots)`, or `None` without slot graphs.
    pub fn slot_call_count(&self, top_k: usize) -> Option<usize> {
        let slots =
            self.tables.iter().flatten().map(|t| t.slots.as_ref().map(|s| s.spec.slots)).collect::<Option<Vec<_>>>()?;
        let s = *slots.first()?;
        slots.iter().all(|&x| x == s).then(|| top_k.div_ceil(s))
    }

    /// Run routed experts as slot calls in `regions` (`None` turns them off again). Every MoE
    /// layer needs a slot graph, and the regions must hold the carrier upload and each call's I/O.
    pub fn enable_slot_calls(&mut self, regions: Option<SlotRegions>, top_k: usize) -> Result<()> {
        let Some(r) = regions else {
            self.slot_calls = None;
            return Ok(());
        };
        // Slot calls send their command lists with the table's shared-expert call.
        if self.proj.iter().any(|m| m.contains_key(&Proj::Shared)) {
            return Err(bad("slot calls need the shared expert in the table, not in a graph of its own"));
        }
        let calls =
            self.slot_call_count(top_k).ok_or_else(|| bad("slot calls need a slot graph in every MoE layer"))?;
        for t in self.tables.iter().flatten() {
            let sl = t.slots.as_ref().expect("checked above");
            let carrier = self.dev.extent(t.graph)? + (calls * sl.spec.list_bytes()) as u64;
            if carrier > r.carrier_bytes || self.dev.extent(sl.graph)? > r.io_bytes || r.io.len() < calls {
                return Err(bad(format!("slot regions too small: carrier {carrier} bytes, {calls} calls")));
            }
        }
        let spans = std::iter::once((r.carrier, r.carrier_bytes)).chain(r.io.iter().map(|&a| (a, r.io_bytes)));
        let spans: Vec<(u64, u64)> = spans.collect();
        for (i, &(a, al)) in spans.iter().enumerate() {
            let tables = self
                .tables
                .iter()
                .flatten()
                .map(|t| (t.base, t.slots.as_ref().map_or(0, |s| s.spec.stride * s.spec.entries as u64)));
            if spans[i + 1..].iter().chain(tables.collect::<Vec<_>>().iter()).any(|&(b, bl)| a < b + bl && b < a + al) {
                return Err(bad(format!("slot region at {a} overlaps another region or a table")));
            }
        }
        self.slot_calls = Some(r);
        Ok(())
    }

    /// The routed experts `ids` (and the shared expert, kept for [`Proj::Shared`]) as slot calls.
    fn slot_experts(&mut self, layer: usize, t: &Table, ids: &[usize], x: &[f32], out: &mut [f32]) -> Result<()> {
        let r = self.slot_calls.clone().expect("slot calls enabled");
        let sl = t.slots.as_ref().ok_or_else(|| bad(format!("layer {layer} has no slot graph")))?;
        let (spec, s, d) = (sl.spec.clone(), sl.spec.slots, x.len());
        let calls = ids.len().div_ceil(s);
        let list = spec.list_bytes();
        // The carrier upload: the shared expert's two-plane input, then each call's list.
        let (input_bytes, _) = self.dev.io_bytes(t.graph)?;
        self.xin.resize(2 * d, 0.0);
        let Enc::TwoPlane { inv_x, k } = t.enc else { return Err(bad("expert graphs take two planes")) };
        encode_two_plane(x, inv_x, k, &mut self.xin);
        self.carried.clear();
        self.carried.resize(input_bytes + calls * list, 0);
        for (b, v) in self.carried.as_chunks_mut::<4>().0.iter_mut().zip(&self.xin) {
            *b = v.to_le_bytes();
        }
        for j in 0..calls {
            let sections: Vec<usize> =
                (0..s).map(|q| ids.get(j * s + q).copied().unwrap_or(ids[j * s])).map(|e| sl.sections[e]).collect();
            let at = input_bytes + j * list;
            spec.patched(&sections, &mut self.carried[at..at + list])?;
        }
        let mut shared = vec![0.0; d];
        self.dev.carry(t.graph, t.shared, r.carrier, &self.carried, &mut shared)?;
        self.shared_out = Some((layer, shared));
        let mut y = vec![0.0; s * d];
        for j in 0..calls {
            let cmd = r.carrier + (input_bytes + j * list) as u64;
            self.dev.run_list(sl.graph, cmd, t.base, r.io[j], &self.xin, &mut y)?;
            for q in 0..s {
                if let Some(o) = out.chunks_exact_mut(d).nth(j * s + q).filter(|_| j * s + q < ids.len()) {
                    o.copy_from_slice(&y[q * d..(q + 1) * d]);
                }
            }
        }
        Ok(())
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
                encode_two_plane(x, *inv_x, *k, &mut self.xin);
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
        let own = self.proj.get(layer).is_some_and(|m| m.contains_key(&p));
        if p == Proj::Shared && !own {
            if let Some((l, y)) = self.shared_out.take()
                && l == layer
                && y.len() == out.len()
            {
                out.copy_from_slice(&y);
                return Ok(());
            }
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
        let reorder = p == Proj::MlaQ && self.q_rows != QRows::PerHead;
        let mut row = std::mem::take(&mut self.qrow);
        row.resize(if reorder { out.len() } else { 0 }, 0.0);
        let y = if reorder { &mut row[..] } else { &mut *out };
        let mut at = 0;
        for (b, n) in shards {
            self.call(b, None, x, &mut y[at..at + n])?;
            at += n;
        }
        if reorder {
            self.q_rows.to_per_head(&self.mla, &row, out);
        }
        self.qrow = row;
        Ok(())
    }

    fn experts(&mut self, layer: usize, ids: &[usize], x: &[f32], out: &mut [f32]) -> Result<()> {
        let t =
            self.tables.get(layer).cloned().flatten().ok_or_else(|| bad(format!("layer {layer} has no experts")))?;
        self.shared_out = None;
        if self.slot_calls.is_some() {
            return self.slot_experts(layer, &t, ids, x, out);
        }
        for (&e, o) in ids.iter().zip(out.chunks_exact_mut(x.len())) {
            let row = *t.rows.get(e).ok_or_else(|| Error::range(format!("expert {e} out of range")))?;
            self.call(Bound { graph: t.graph, enc: t.enc.clone() }, Some(row), x, o)?;
        }
        Ok(())
    }

    fn head(&mut self, x: &[f32], logits: &mut [f32]) -> Result<()> {
        // A truncated pack without a head: zero logits (its tokens mean nothing).
        logits.fill(0.0);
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
    /// `(offset, file)` of each table, as [`dx_rt::Arena::files`] takes them.
    pub tables: Vec<(u64, PathBuf)>,
    /// Each layer's table offset (`None` for dense layers).
    pub bases: Vec<Option<u64>>,
    /// The first byte after the tables: the expert calls' input and output.
    pub io: u64,
}

/// The arena for `m`'s expert tables, every table and the I/O region at a 4 KiB boundary.
/// Reads the table files' sizes only.
pub fn arena_tables(m: &Manifest) -> Result<ArenaLayout> {
    let (mut tables, mut bases, mut at) = (Vec::new(), Vec::new(), 0u64);
    for l in &m.layers {
        match &l.experts {
            None => bases.push(None),
            Some(e) => {
                let len = std::fs::metadata(&e.table)
                    .map_err(|err| Error::system(&e.table.display().to_string(), &err))?
                    .len();
                bases.push(Some(at));
                tables.push((at, e.table.clone()));
                at = (at + len).next_multiple_of(ALIGN);
            }
        }
    }
    Ok(ArenaLayout { tables, bases, io: at })
}

/// Open a pack on the device: host weights from the manifest's checkpoint, every graph in one
/// session, the expert tables in its arena, then the rebound calls' I/O and, with `slot_calls`,
/// the carrier and slot-call regions. `verify` reads every expert table back from the device after the
/// upload and refuses a difference (see the module docs; keep `slot_calls` off until the
/// stale-command canary has passed on silicon).
pub fn open(
    manifest: &Path,
    spin_us: u32,
    slot_calls: bool,
    verify: bool,
) -> Result<(Config, HostWeights, DeviceNpu<SessionDevice>)> {
    let m = Manifest::load(manifest)?;
    let m = if slot_calls { m } else { m.without_slots() };
    let (cfg, w) = load_host_layers(&m.checkpoint, Some(m.layers.len()))?;
    m.check(&cfg)?;
    for g in m.graphs() {
        if !g.exists() {
            return Err(bad(format!("{} is missing", g.display())));
        }
    }
    crate::check_graphs(m.graphs())?;
    let plan = dx_rt::SessionPlan::open(&m.graphs())?;
    let widest = plan.models().iter().map(|g| u64::from(g.input_bytes) + u64::from(g.output_arena)).max().unwrap_or(0);
    let widest = widest.next_multiple_of(ALIGN);
    let layout = arena_tables(&m)?;
    let mut end = layout.io + widest;
    let regions = if slot_calls {
        let mut list = 0u64;
        let mut slots = None;
        for e in m.layers.iter().filter_map(|l| l.experts.as_ref()) {
            let sl = e.slots.as_ref().ok_or_else(|| bad("slot calls need a slot graph in every MoE layer"))?;
            let spec = SlotSpec::load(&sl.spec)?;
            list = list.max(spec.list_bytes() as u64);
            slots = Some(spec.slots);
        }
        let calls = cfg.num_experts_per_tok.div_ceil(slots.ok_or_else(|| bad("no MoE layer has slot graphs"))?);
        let carrier_bytes = (widest + calls as u64 * list).next_multiple_of(ALIGN);
        let r = SlotRegions {
            carrier: end,
            carrier_bytes,
            io: (0..calls as u64).map(|j| end + carrier_bytes + j * widest).collect(),
            io_bytes: widest,
        };
        end += carrier_bytes + calls as u64 * widest;
        Some(r)
    } else {
        None
    };
    let arena = dx_rt::Arena { bytes: end, files: layout.tables, ..Default::default() };
    let session = plan.with_arena(arena).with_weight_verification(verify).load(dx_rt::Submission::Fast, spin_us)?;
    if verify {
        session.post_load_weight_report()?.check("load")?;
    }
    let tables = layout.bases.iter().flatten().copied().collect();
    let dev = SessionDevice { session, io: layout.io, trace: None, tables, input: Vec::new(), output: Vec::new() };
    let mut npu = DeviceNpu::new(&m, &cfg, dev, &layout.bases)?;
    if regions.is_some() {
        npu.enable_slot_calls(regions, cfg.num_experts_per_tok)?;
    }
    Ok((cfg, w, npu))
}

/// Check the manifest and every graph as [`open`] does, then give the device bytes `m` needs
/// without slot calls: `(graphs with their weights and I/O, arena)`. Reads the checkpoint's config,
/// the graph files and the tables' sizes; no device is opened.
pub fn memory(m: &Manifest) -> Result<(u64, u64)> {
    m.check(&Config::load(&m.checkpoint)?.truncated(m.layers.len())?)?;
    crate::check_graphs(m.graphs())?;
    let plan = dx_rt::SessionPlan::open(&m.graphs())?;
    let graphs = plan.memory_for(dx_rt::Submission::Fast, &[], None)?.device_bytes();
    let widest = plan.models().iter().map(|g| u64::from(g.input_bytes) + u64::from(g.output_arena)).max().unwrap_or(0);
    let mut at = 0u64;
    for e in m.layers.iter().filter_map(|l| l.experts.as_ref()) {
        let len = std::fs::metadata(&e.table).map_err(|err| Error::system(&e.table.display().to_string(), &err))?.len();
        at = (at + len).next_multiple_of(ALIGN);
    }
    Ok((graphs, at + widest.next_multiple_of(ALIGN)))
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
    use crate::ling3::runner::tests::{TINY, tiny_config, tiny_weights};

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

    #[derive(Clone, Debug, Default)]
    struct Fake {
        graphs: Vec<FakeGraph>,
        rows: HashMap<u64, Op>,
        rebound: usize,
        /// Slot graphs: the record each slot's patch rewrites.
        slot_graphs: HashMap<usize, Vec<usize>>,
        /// `(offset, bytes)` of every expert table.
        tables: Vec<(u64, u64)>,
        /// The last carrier upload: where and what.
        carried: Option<(u64, Vec<u8>)>,
        carries: usize,
        list_calls: usize,
        /// Command records of the slot graphs, if not the spec's.
        slot_commands: Option<usize>,
    }

    fn overlap((a, al): (u64, u64), (b, bl): (u64, u64)) -> bool {
        a < b + bl && b < a + al
    }

    fn planes(input: &[f32], k: f32) -> Vec<f32> {
        let (hi, lo) = input.split_at(input.len() / 2);
        hi.iter().zip(lo).map(|(h, l)| h + l / k).collect()
    }

    impl Device for Fake {
        fn io_bytes(&self, graph: usize) -> Result<(usize, usize)> {
            Ok(self.graphs[graph].io)
        }
        fn commands_and_weight(&self, graph: usize) -> Result<(usize, u64)> {
            Ok(match self.slot_graphs.contains_key(&graph) {
                true => (self.slot_commands.unwrap_or(RECORDS), self.tables[0].1),
                false => (29, STRIDE),
            })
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
        fn extent(&self, graph: usize) -> Result<u64> {
            let (i, o) = self.graphs[graph].io;
            Ok((i + o) as u64)
        }
        fn carry(&mut self, graph: usize, row: u64, at: u64, upload: &[u8], out: &mut [f32]) -> Result<()> {
            self.carries += 1;
            let (i, o) = self.graphs[graph].io;
            let own = (at, (upload.len() + o) as u64);
            assert!(upload.len() >= i && upload.len().is_multiple_of(64), "carrier upload of {} bytes", upload.len());
            assert!(self.tables.iter().all(|&t| !overlap(own, t)), "the carrier span overlaps a table");
            let k = self.graphs[graph].k.expect("two planes");
            let x: Vec<f32> = upload[..i].as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
            let op = self.rows.get(&row).ok_or_else(|| Error::invalid(format!("no expert at row {row}")))?;
            out.copy_from_slice(&op.apply(&planes(&x, k))[..out.len()]);
            self.carried = Some((at, upload.to_vec()));
            Ok(())
        }
        fn run_list(
            &mut self,
            graph: usize,
            cmd: u64,
            row: u64,
            at: u64,
            input: &[f32],
            out: &mut [f32],
        ) -> Result<()> {
            self.list_calls += 1;
            let recs = self.slot_graphs[&graph].clone();
            let len = (RECORDS * RB) as u64;
            let (c0, bytes) = self.carried.as_ref().expect("a carrier call ran first");
            let carried = (*c0, bytes.len() as u64);
            let (own, list) = ((at, self.extent(graph)?), (cmd, len));
            let table = *self.tables.iter().find(|t| t.0 == row).expect("WEIGHT is a whole table");
            assert!(
                cmd >= carried.0 && cmd + len <= carried.0 + carried.1,
                "the list is not inside the carrier upload"
            );
            assert!(!overlap(list, own) && !overlap(own, carried), "the call's I/O overlaps command records");
            assert!(!overlap(table, own) && !overlap(table, list), "the table overlaps the call");
            let list = &bytes[(cmd - carried.0) as usize..][..len as usize];
            for r in (0..RECORDS).filter(|r| !recs.contains(r)) {
                assert_eq!(&list[r * RB..r * RB + 2], &[b'L', r as u8], "static record {r}");
            }
            let x = planes(input, self.graphs[graph].k.expect("two planes"));
            let d = x.len();
            for (s, &r) in recs.iter().enumerate() {
                let rec = &list[r * RB..(r + 1) * RB];
                assert_eq!((rec[0], rec[1] as usize), (b'P', s), "record {r} is slot {s}'s patch");
                let op = self.rows.get(&(row + rec[2] as u64 * STRIDE)).expect("a table section");
                out[s * d..(s + 1) * d].copy_from_slice(&op.apply(&x)[..d]);
            }
            Ok(())
        }
    }

    /// Slot-graph shape of the test pack: 3 slots of 3 records, the middle one patched.
    const SLOTS: usize = 3;
    const RECORDS: usize = 9;
    const RB: usize = 960;
    const PATCHED: [usize; SLOTS] = [1, 4, 7];

    const STRIDE: u64 = 4096;

    /// A pack for the tiny config: manifest, scales and index files in `dir`; the device's fake
    /// graphs and arena rows; the FP32 reference over the same weights.
    fn pack(dir: &Path, slots: bool) -> (Manifest, Fake, Direct, Vec<Option<u64>>) {
        pack_with(dir, slots, false)
    }

    /// With `own`, every MoE layer's shared expert is a graph of its own, unlike the table's entry.
    fn pack_with(dir: &Path, slots: bool, own: bool) -> (Manifest, Fake, Direct, Vec<Option<u64>>) {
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
                    // The pack's q_b graph gives all heads' latent rows, then all rope rows; `op`,
                    // the reference, is per head.
                    let built = match &op {
                        Op::Lin { k, w } if p == Proj::MlaQ => {
                            let m = cfg.mla_shape();
                            let (r, wide) = (m.kv_rank, m.kv_rank + m.rope);
                            let rows = (0..m.heads)
                                .flat_map(|h| (0..r).map(move |c| h * wide + c))
                                .chain((0..m.heads).flat_map(|h| (r..wide).map(move |c| h * wide + c)));
                            Op::Lin { k: *k, w: rows.flat_map(|x| w[x * k..(x + 1) * k].to_vec()).collect() }
                        }
                        _ => op.clone(),
                    };
                    l.insert(key.into(), plus(format!("l{i}_{key}"), &built, (kk, n), s, &mut fake));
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
                if own {
                    let op = Op::glu(seed + 91, h, cfg.moe_shared_expert_intermediate_size);
                    fake.graphs.push(FakeGraph { op: Some(op.clone()), k: Some(k), io: (8 * h, 4 * (h + 8)) });
                    direct.proj.insert((i, Proj::Shared), op);
                    l.insert(
                        "shared".into(),
                        serde_json::json!({"graph": format!("l{i}_shared.dxnn"), "inv_x": inv_x, "k": k, "bits": 6}),
                    );
                }
                entries.reverse(); // the index order does not matter
                std::fs::write(
                    dir.join(format!("l{i}_index.json")),
                    serde_json::json!({ "experts": entries }).to_string(),
                )
                .unwrap();
                fake.graphs.push(FakeGraph { op: None, k: Some(k), io: (8 * h, 4 * (h + 8)) });
                let entries = cfg.num_experts + 1;
                fake.tables.push((base, entries as u64 * STRIDE));
                let g = format!("l{i}_experts");
                std::fs::File::create(dir.join(format!("{g}.bin"))).unwrap().set_len(entries as u64 * STRIDE).unwrap();
                let mut e = serde_json::json!({"graph": format!("{g}.dxnn"), "table": format!("{g}.bin"),
                    "index": format!("l{i}_index.json"), "inv_x": inv_x, "k": k, "bits": 4});
                if slots {
                    let list: Vec<u8> =
                        (0..RECORDS).flat_map(|r| [vec![b'L', r as u8], vec![0; RB - 2]].concat()).collect();
                    let mut patches = Vec::new();
                    for slot in 0..SLOTS {
                        for sec in 0..entries {
                            patches.extend([vec![b'P', slot as u8, sec as u8], vec![0; RB - 3]].concat());
                        }
                    }
                    std::fs::write(dir.join(format!("l{i}_slots.cmd")), list).unwrap();
                    std::fs::write(dir.join(format!("l{i}_patches.bin")), patches).unwrap();
                    let spec = serde_json::json!({"slots": SLOTS, "commands": RECORDS, "record_bytes": RB,
                        "stride": STRIDE, "entries": entries, "list": format!("l{i}_slots.cmd"),
                        "patches": format!("l{i}_patches.bin"), "records": PATCHED.map(|r| [r])});
                    std::fs::write(dir.join(format!("l{i}_slots.json")), spec.to_string()).unwrap();
                    fake.slot_graphs.insert(fake.graphs.len(), PATCHED.to_vec());
                    fake.graphs.push(FakeGraph { op: None, k: Some(k), io: (8 * h, 4 * h * SLOTS) });
                    e["slots"] =
                        serde_json::json!({"graph": format!("l{i}_slots.dxnn"), "spec": format!("l{i}_slots.json")});
                }
                l.insert("experts".into(), e);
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
        let manifest = serde_json::json!({"version": 1 + u8::from(own), "checkpoint": "hf", "mla_q_rows": "latents_then_rope",
            "layers": layers, "head": head});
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
        let (m, fake, mut direct, bases) = pack(&dir, false);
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
    fn a_shared_expert_may_have_its_own_graph() {
        let dir = scratch("own-shared");
        let (m, fake, mut direct, bases) = pack_with(&dir, false, true);
        let cfg = tiny_config();
        assert_eq!(m.graphs().len(), fake.graphs.len());
        let mut dev = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap();
        let mut a = Runner::new(cfg.clone(), tiny_weights(&cfg), 32, 1).unwrap();
        let mut b = Runner::new(cfg.clone(), tiny_weights(&cfg), 32, 1).unwrap();
        for &t in &[1u32, 7, 3, 12] {
            let x = a.step(&mut dev, t).unwrap().to_vec();
            let worst = crate::ling3::rel_error(&x, b.step(&mut direct, t).unwrap());
            assert!(worst < 1e-5, "logits differ by {worst:.2e}");
        }
        // 3 MoE layers x 4 tokens x 4 routed experts: the table's shared entry is never called.
        assert_eq!(dev.device().rebound, 3 * 4 * 4);
        std::fs::remove_dir_all(&dir).unwrap();

        let dir = scratch("own-shared-slots");
        let (m, fake, _, bases) = pack_with(&dir, true, true);
        let mut dev = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap();
        let r =
            SlotRegions { carrier: 8 << 20, carrier_bytes: 1 << 20, io: vec![10 << 20, 11 << 20], io_bytes: 1 << 20 };
        let err = dev.enable_slot_calls(Some(r), cfg.num_experts_per_tok).unwrap_err();
        assert!(err.message.contains("shared expert"), "{err}");
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("ling3.json")).unwrap()).unwrap();
        let refused = |v: &Value, why: &str| {
            let err = Manifest::parse(&v.to_string(), &dir).and_then(|m| m.check(&cfg)).unwrap_err();
            assert!(err.message.contains(why), "{err}");
        };
        for (version, why) in [(1, "needs version 2"), (3, "version must be 1 or 2")] {
            v["version"] = version.into();
            refused(&v, why);
        }
        v["version"] = 2.into();
        // Missing from one layer, and written into the experts.
        let own = v["layers"][2].as_object_mut().unwrap().remove("shared").unwrap();
        refused(&v, "in every MoE layer");
        v["layers"][2]["experts"]["shared"] = own.clone();
        refused(&v, "belongs to the layer");
        v["layers"][2]["experts"].as_object_mut().unwrap().remove("shared");
        v["layers"][2]["shared"] = own;
        Manifest::parse(&v.to_string(), &dir).unwrap().check(&cfg).unwrap();
        // A dense layer has no shared expert.
        v["layers"][0]["shared"] = v["layers"][1]["shared"].clone();
        assert!(Manifest::parse(&v.to_string(), &dir).unwrap().check(&cfg).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_q_b_row_order_must_be_named() {
        let dir = scratch("q-rows");
        let (m, ..) = pack(&dir, false);
        let cfg = tiny_config();
        m.check(&cfg).unwrap();
        let text = std::fs::read_to_string(dir.join("ling3.json")).unwrap();
        let mut v: Value = serde_json::from_str(&text).unwrap();
        v.as_object_mut().unwrap().remove("mla_q_rows");
        let err = Manifest::parse(&v.to_string(), &dir).unwrap().check(&cfg).unwrap_err();
        assert!(err.message.contains("export the pack again"), "{err}");
        // The dry run refuses it too, before it reads any graph.
        std::fs::create_dir_all(dir.join("hf")).unwrap();
        std::fs::write(dir.join("hf/config.json"), TINY).unwrap();
        assert!(
            memory(&Manifest::parse(&v.to_string(), &dir).unwrap()).unwrap_err().message.contains("export the pack")
        );
        for wrong in [serde_json::json!("heads"), serde_json::json!(1), Value::Null] {
            v["mla_q_rows"] = wrong;
            assert!(Manifest::parse(&v.to_string(), &dir).is_err());
        }
        v["mla_q_rows"] = "per_head".into();
        let m = Manifest::parse(&v.to_string(), &dir).unwrap();
        m.check(&cfg).unwrap();
        assert_eq!(m.mla_q_rows, Some(QRows::PerHead));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn q_b_rows_reach_the_per_head_order() {
        let s = mla::Shape { heads: 2, q_rank: 1, kv_rank: 3, nope: 1, rope: 2, v_dim: 1, theta: 1e4, eps: 1e-6 };
        let mut out = [0.0; 10];
        // Head h, latent c is 10 h + c; its rope row c is 10 h + 5 + c.
        let split = [0.0, 1.0, 2.0, 10.0, 11.0, 12.0, 5.0, 6.0, 15.0, 16.0];
        let per_head = [0.0, 1.0, 2.0, 5.0, 6.0, 10.0, 11.0, 12.0, 15.0, 16.0];
        QRows::LatentsThenRope.to_per_head(&s, &split, &mut out);
        assert_eq!(out, per_head);
        QRows::PerHead.to_per_head(&s, &per_head, &mut out);
        assert_eq!(out, per_head);
    }

    #[test]
    fn unwritten_outputs_are_refused() {
        let mut out = [0.0; 2];
        let good: Vec<u8> = [1.5f32, -2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        finite(3, &good, &mut out).unwrap();
        assert_eq!(out, [1.5, -2.0]);
        let mut part = good;
        part[4..].fill(0xFF);
        let err = finite(3, &part, &mut out).unwrap_err();
        assert!(err.message.contains("graph 3 left output 1"), "{err}");
    }

    #[test]
    fn slot_graphs_are_left_out_and_traces_name_calls_by_graph() {
        let dir = scratch("trace");
        let (m, ..) = pack(&dir, true);
        let all = m.graphs();
        let slots: Vec<PathBuf> =
            m.layers.iter().filter_map(|l| l.experts.as_ref()?.slots.as_ref()).map(|s| s.graph.clone()).collect();
        assert!(!slots.is_empty());
        let m = m.without_slots();
        assert_eq!(m.graphs(), all.into_iter().filter(|g| !slots.contains(g)).collect::<Vec<_>>());
        let stem = m.graphs()[1].file_stem().unwrap().to_str().unwrap().to_string();
        let mut t = Trace::new(&dir.join("t"), &m).unwrap();
        t.write(1, None, b"in", b"out").unwrap();
        t.write(1, Some(64), b"in", b"out").unwrap();
        assert!(t.write(m.graphs().len(), None, b"", b"").is_err());
        assert_eq!(std::fs::read(dir.join(format!("t/00000-g001-{stem}.out"))).unwrap(), b"out");
        assert_eq!(std::fs::read(dir.join(format!("t/00001-g001-{stem}-at64.in"))).unwrap(), b"in");
        assert!(Trace::new(&dir.join("t"), &m).is_err(), "a used trace folder");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn manifest_and_graph_sizes_are_checked() {
        let dir = scratch("checks");
        let (m, fake, _, bases) = pack(&dir, false);
        let cfg = tiny_config();
        // A KDA layer without its input projection.
        let mut broken = m.clone();
        broken.layers[1].proj.retain(|(p, _)| *p != Proj::KdaIn);
        assert!(broken.check(&cfg).is_err());
        // An expert graph whose input is one plane wide.
        let mut small = Fake { graphs: fake.graphs.clone(), ..Fake::default() };
        let experts = 3 + 1 + 2; // layer 0: two kda_in shards, out, dense; layer 1: kda_in, out, experts
        small.graphs[experts].io = (4 * cfg.hidden_size, 4 * cfg.hidden_size);
        let err = DeviceNpu::new(&m, &cfg, small, &bases).unwrap_err();
        assert!(err.message.contains("layer 1 experts"), "{err}");
        // A missing table base.
        assert!(DeviceNpu::new(&m, &cfg, fake.clone(), &[None; 4]).is_err());
        // A table one section short.
        let table = &m.layers[1].experts.as_ref().unwrap().table;
        std::fs::File::options().write(true).open(table).unwrap().set_len(fake.tables[0].1 - STRIDE).unwrap();
        let err = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap_err();
        assert!(err.message.contains("pass the table's"), "{err}");
        assert!(Manifest::parse(r#"{"version": 2}"#, &dir).is_err());
        // No head: refused for the whole model, allowed for its first layers.
        let mut headless = m.clone();
        headless.head.clear();
        assert!(headless.check(&cfg).is_err());
        let mut first = headless.clone();
        first.layers.truncate(2);
        assert!(first.check(&cfg.truncated(2).unwrap()).is_ok());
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
        let (m, ..) = pack(&dir, false);
        for (i, l) in m.layers.iter().enumerate() {
            if let Some(e) = &l.experts {
                std::fs::write(&e.table, vec![i as u8; 5000 + i]).unwrap();
            }
        }
        let ArenaLayout { tables, bases, io } = arena_tables(&m).unwrap();
        assert_eq!(bases, [None, Some(0), Some(8192), Some(16384)]);
        assert_eq!(
            tables.iter().map(|(o, f)| (*o, std::fs::metadata(f).unwrap().len())).collect::<Vec<_>>(),
            [(0, 5001), (8192, 5002), (16384, 5003)]
        );
        assert_eq!(io, 24576);
        assert!(expects(mla::Fold { uk: true, uv: false }) && !expects(mla::Fold::BOTH));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn slot_calls_carry_their_lists_and_match_the_rebound_experts() {
        let dir = scratch("slots");
        let (m, fake, _, bases) = pack(&dir, true);
        let cfg = tiny_config();
        assert_eq!(m.graphs().len(), fake.graphs.len());
        let mut plain = DeviceNpu::new(&m, &cfg, fake.clone(), &bases).unwrap();
        let mut slotted = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap();
        let calls = slotted.slot_call_count(cfg.num_experts_per_tok).unwrap();
        assert_eq!(calls, 2, "4 experts in slots of 3");
        // Past the tables (the last one ends below 4 MiB): the carrier, then one region per call.
        let (carrier, io_bytes) = (8u64 << 20, 4096u64);
        // The expert call's input and output plus both lists.
        let h = cfg.hidden_size;
        let carrier_bytes = (8 * h + 4 * (h + 8) + calls * RECORDS * RB) as u64;
        let regions = |c: u64, cb: u64| SlotRegions {
            carrier: c,
            carrier_bytes: cb,
            io: (0..calls as u64).map(|j| c + cb.next_multiple_of(4096) + j * io_bytes).collect(),
            io_bytes,
        };
        assert!(slotted.enable_slot_calls(Some(regions(carrier, carrier_bytes - 64)), 4).is_err(), "carrier too small");
        assert!(slotted.enable_slot_calls(Some(regions(1 << 20, carrier_bytes)), 4).is_err(), "carrier on a table");
        slotted.enable_slot_calls(Some(regions(carrier, carrier_bytes)), 4).unwrap();
        let (mut a, mut b) = (
            Runner::new(cfg.clone(), tiny_weights(&cfg), 32, 1).unwrap(),
            Runner::new(cfg.clone(), tiny_weights(&cfg), 32, 1).unwrap(),
        );
        let tokens = [3u32, 14, 15, 9, 26];
        for &t in &tokens {
            let x = a.step(&mut plain, t).unwrap().to_vec();
            let y = b.step(&mut slotted, t).unwrap().to_vec();
            assert!(
                x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits()),
                "token {t}: slot calls changed the logits"
            );
        }
        let moe = 3 * tokens.len();
        let dev = slotted.device();
        assert_eq!((dev.carries, dev.list_calls, dev.rebound), (moe, calls * moe, 0));
        assert_eq!(plain.device().rebound, moe * 5);
        // Turned off again, the layer goes back to rebound calls.
        slotted.enable_slot_calls(None, 4).unwrap();
        b.step(&mut slotted, 7).unwrap();
        assert_eq!(slotted.device().rebound, 3 * 5);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn slot_specs_must_list_the_slot_graphs_commands() {
        // The Ling-3.0-tiny slot graph runs 87 records; a list of 86 would make the device read
        // one record past it. The spec itself is consistent, so only the graph can show it.
        let dir = scratch("commands");
        let (m, mut fake, _, bases) = pack(&dir, true);
        let cfg = tiny_config();
        for l in m.layers.iter().filter_map(|l| l.experts.as_ref()) {
            let path = &l.slots.as_ref().unwrap().spec;
            let mut spec: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            spec["commands"] = 86.into();
            std::fs::write(path, spec.to_string()).unwrap();
            std::fs::write(dir.join(spec["list"].as_str().unwrap()), vec![0; 86 * RB]).unwrap();
        }
        fake.slot_commands = Some(87);
        let err = DeviceNpu::new(&m, &cfg, fake.clone(), &bases).unwrap_err();
        assert!(err.message.contains("lists 86 commands, the slot graph runs 87"), "{err}");
        fake.slot_commands = Some(86);
        assert!(DeviceNpu::new(&m, &cfg, fake.clone(), &bases).is_ok());
        // A slot graph over a table one section longer than the file.
        fake.tables[0].1 += STRIDE;
        let err = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap_err();
        assert!(err.message.contains("sections of"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn slot_specs_patch_each_slot_to_its_section() {
        let list: Vec<u8> = (0..4u8).flat_map(|r| [r; 960]).collect();
        let patches: Vec<u8> = (0..2u8).flat_map(|s| (0..3u8).flat_map(move |e| [100 + 10 * s + e; 960])).collect();
        let spec = SlotSpec::new(2, 4, 960, 64, 3, vec![vec![1], vec![2]], list.clone(), patches.clone()).unwrap();
        let mut out = vec![0; 4 * 960];
        spec.patched(&[2, 0], &mut out).unwrap();
        let first: Vec<u8> = out.chunks(960).map(|r| r[0]).collect();
        assert_eq!(first, [0, 102, 110, 3]);
        assert!(spec.patched(&[3, 0], &mut out).is_err(), "section outside the table");
        assert!(SlotSpec::new(2, 4, 960, 64, 3, vec![vec![1], vec![2, 3]], list.clone(), patches.clone()).is_err());
        assert!(SlotSpec::new(2, 4, 512, 64, 3, vec![vec![1], vec![2]], list, patches).is_err(), "record size");
    }
}
