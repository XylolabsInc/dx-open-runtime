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
//! - `router`: optional per-MoE-layer NPU router graph (`{"graph": "graphs/l01_router.dxnn"}`,
//!   from `dxcc moe-router`, taking the post-attention normed hidden state and returning masked
//!   combine weights). When present, every MoE layer must have `router` and the top-level
//!   manifest must have `"combine": {"graph": "graphs/moe_combine.dxnn"}` (`dxcc moe-combine`).
//!   The runner then performs no MoE math on the host: it runs `router`, reads which `top_k`
//!   weights are non-zero, runs those experts and the shared expert, and runs `combine`. On a
//!   device session (without tracing or slot calls), the experts run as one packed `SKIP_OUT`
//!   group that writes `[weights | expert outputs | shared output]` straight into `combine`'s
//!   input buffer in device memory, and `combine` runs with `SKIP_IN`.
//!   Set `combine.compact` only for a pair of `--compact` graphs. With `--batch-packed`,
//!   the shared table row runs alongside the router. The next batch reuses the expert
//!   planes and writes after the resident IDs and weights. Traces run each graph separately.
//!
//! The session loads, in order, each layer's projections (`kda_in`, `mla_a`, `mla_q`, `out`,
//! `dense`, `shared`), optional `router`, its expert graph and, with slot calls only, its slot
//! graph, then the optional top-level `combine` graph, then the head shards. The arena holds every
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
use std::sync::Arc;

const ALIGN: u64 = 4096;

const SLOT_VALUES: usize = 32;
const ROUTED: usize = 8;

/// FP32 values reserved at the front of the NPU combine input for routed weights (`[w_0..w_{K-1}, 0..]`).
pub const COMBINE_WEIGHT_PAD: usize = 64;
/// FP32 parameter header appended to `x` for the NPU `two_plane_encode` graph.
pub const TWO_PLANE_PARAM_PAD: usize = 64;
/// FP32 gain header prefixed to `xn`/`y` for the NPU `plus_balance` and `plus_descale` graphs.
pub const PLUS_GAIN_PAD: usize = 64;
/// Dummy FP32 input length of the rebound NPU `embed_lookup` graph.
pub const EMBED_DUMMY_IN: usize = 64;
/// Output length of the NPU `argmax` graph (`[max_val, best_chunk, best_local_idx, 0..]`).
pub const ARGMAX_OUT: usize = 64;
/// Chunk shift used by the NPU `argmax` graph (`token_id = (chunk << 14) | local_idx`).
pub const ARGMAX_CHUNK_SHIFT: u32 = 14;

/// Optional NPU embedding lookup graph and optional pre-built FP32 table file.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbedEntry {
    pub graph: PathBuf,
    /// Optional pre-built FP32 `[vocab][hidden]` table file streamed into the arena.
    /// When omitted on `open_with`, `HostWeights::embed` is converted BF16->FP32 once at load time.
    pub table: Option<PathBuf>,
}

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
    /// Optional NPU router graph (`dxcc moe-router`, hidden -> masked expert weights).
    pub router: Option<PathBuf>,
    /// Optional Cut (1) fused graph (`dxcc moe-out-router`, `[o | hidden] -> [weights | n1 | h1]`).
    pub out_router: Option<PathBuf>,
    pub experts: Option<ExpertEntry>,
    /// Optional Cut (2) fused graph (`dxcc moe-combine-next`,
    /// `[w_pad | h1 | y_0..y_7 | shared] -> [h2_or_norm | next_out]`).
    pub combine_next: Option<PathBuf>,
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
    /// Optional shared NPU combine graph (`dxcc moe-combine`), paired with per-layer `router` graphs.
    pub combine: Option<PathBuf>,
    /// Paired --compact graphs with [shared, IDs, weights, routed] combine input.
    pub compact: bool,
    pub head: Vec<GraphEntry>,
    /// Optional NPU dynamic two-plane encoder (`dxcc ling3-two-plane`), replacing host `encode_two_plane`.
    pub two_plane_encode: Option<PathBuf>,
    /// Optional NPU residual add (`dxcc ling3-add`), replacing host `add_residual`.
    pub residual_add: Option<PathBuf>,
    /// Optional NPU dynamic `--plus` input balance (`dxcc ling3-plus-balance`).
    pub plus_balance: Option<PathBuf>,
    /// Optional NPU `--plus` output descale (`dxcc ling3-plus-descale`).
    pub plus_descale: Option<PathBuf>,
    /// Optional NPU rebound FP32 embedding lookup (`dxcc ling3-embed`).
    pub embed: Option<EmbedEntry>,
    /// Optional NPU dynamic RMSNorm (`dxcc ling3-rmsnorm`).
    pub rmsnorm: Option<PathBuf>,
    /// Optional NPU greedy argmax (`dxcc ling3-argmax`).
    pub argmax: Option<PathBuf>,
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
            if let Some(r) = l.get("router") {
                entry.router = Some(path(r, "graph", &format!("layer {i} router"))?);
            }
            if let Some(or) = l.get("out_router") {
                entry.out_router = Some(path(or, "graph", &format!("layer {i} out_router"))?);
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
            if let Some(cn) = l.get("combine_next") {
                entry.combine_next = Some(path(cn, "graph", &format!("layer {i} combine_next"))?);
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
        let combine = match v.get("combine") {
            None => None,
            Some(c) => Some(path(c, "graph", "combine")?),
        };
        let opt_graph = |key: &str| -> Result<Option<PathBuf>> {
            match v.get(key) {
                None => Ok(None),
                Some(g) => Ok(Some(path(g, "graph", key)?)),
            }
        };
        let embed = match v.get("embed") {
            None => None,
            Some(e) => Some(EmbedEntry {
                graph: path(e, "graph", "embed")?,
                table: match e.get("table") {
                    None => None,
                    Some(_) => Some(path(e, "table", "embed")?),
                },
            }),
        };
        Ok(Self {
            mla_q_rows,
            own_shared: version == Some(2),
            dir: dir.to_path_buf(),
            checkpoint: path(&v, "checkpoint", "manifest")?,
            layers,
            compact: match v["combine"].get("compact") {
                Some(c) => c.as_bool().ok_or_else(|| bad("combine.compact must be boolean"))?,
                None => false,
            },
            combine,
            head,
            two_plane_encode: opt_graph("two_plane_encode")?,
            residual_add: opt_graph("residual_add")?,
            plus_balance: opt_graph("plus_balance")?,
            plus_descale: opt_graph("plus_descale")?,
            embed,
            rmsnorm: opt_graph("rmsnorm")?,
            argmax: opt_graph("argmax")?,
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
            if !cfg.is_moe(i) && (l.router.is_some() || l.out_router.is_some() || l.combine_next.is_some()) {
                return Err(bad(format!("layer {i}: dense layer cannot have router or fused MoE graphs")));
            }
        }
        let has_moe = (0..self.layers.len()).any(|i| cfg.is_moe(i));
        if self.compact
            && (cfg.hidden_size != 1536
                || cfg.num_experts != 128
                || cfg.num_experts_per_tok != ROUTED
                || self.own_shared
                || self.layers.iter().any(|l| {
                    l.out_router.is_some() || l.combine_next.is_some() || l.proj.iter().any(|(p, _)| *p == Proj::Shared)
                }))
        {
            return Err(bad("compact routing requires Ling-3.0-tiny with a shared table row and standalone router"));
        }
        let any_router = self.layers.iter().any(|l| l.router.is_some());
        if any_router || self.combine.is_some() {
            if !has_moe {
                return Err(bad("combine graph requires at least one MoE layer"));
            }
            if self.combine.is_none() {
                return Err(bad("router graphs require a top-level combine graph"));
            }
            if let Some(i) =
                (0..self.layers.len()).find(|&i| cfg.is_moe(i) && self.layers[i].router.is_none())
            {
                return Err(bad(format!("layer {i}: NPU MoE requires a router graph in every MoE layer")));
            }
            if cfg.num_experts_per_tok > COMBINE_WEIGHT_PAD {
                return Err(bad(format!(
                    "num_experts_per_tok ({}) exceeds combine weight pad ({COMBINE_WEIGHT_PAD})",
                    cfg.num_experts_per_tok
                )));
            }
        }
        let any_fused = self.layers.iter().any(|l| l.out_router.is_some() || l.combine_next.is_some());
        if any_fused {
            if !has_moe {
                return Err(bad("fused MoE graphs require at least one MoE layer"));
            }
            for i in (0..self.layers.len()).filter(|&i| cfg.is_moe(i)) {
                if self.layers[i].out_router.is_none() {
                    return Err(bad(format!("layer {i}: fused MoE requires an out_router graph in every MoE layer")));
                }
                if self.layers[i].combine_next.is_none() {
                    return Err(bad(format!("layer {i}: fused MoE requires a combine_next graph in every MoE layer")));
                }
            }
            if cfg.num_experts_per_tok > COMBINE_WEIGHT_PAD {
                return Err(bad(format!(
                    "num_experts_per_tok ({}) exceeds combine weight pad ({COMBINE_WEIGHT_PAD})",
                    cfg.num_experts_per_tok
                )));
            }
        }
        Ok(())
    }

    /// Whether the manifest defines fused Cut (1) `out_router` and Cut (2) `combine_next` graphs.
    pub fn has_fused_moe(&self) -> bool {
        self.layers.iter().any(|l| l.out_router.is_some() && l.combine_next.is_some())
    }

    /// Whether the manifest defines NPU router and combine graphs (standalone or fused).
    pub fn has_npu_moe(&self) -> bool {
        self.combine.is_some() || self.has_fused_moe()
    }

    /// Leave the NPU router, combine, and fused MoE graphs out.
    pub fn without_npu_moe(mut self) -> Self {
        for l in &mut self.layers {
            l.router = None;
            l.out_router = None;
            l.combine_next = None;
        }
        self.combine = None;
        self.compact = false;
        self
    }

    /// Leave the slot graphs out. Each one's file holds its whole layer table as WEIGHT, so a
    /// session that never calls them must not load them.
    pub fn without_slots(mut self) -> Self {
        for e in self.layers.iter_mut().filter_map(|l| l.experts.as_mut()) {
            e.slots = None;
        }
        self
    }

    /// Number of optional trailing auxiliary NPU graphs appended after `head` in [`Self::graphs`].
    pub fn aux_graph_count(&self) -> usize {
        usize::from(self.two_plane_encode.is_some())
            + usize::from(self.residual_add.is_some())
            + usize::from(self.plus_balance.is_some())
            + usize::from(self.plus_descale.is_some())
            + usize::from(self.embed.is_some())
            + usize::from(self.rmsnorm.is_some())
            + usize::from(self.argmax.is_some())
    }

    /// Graph files in session order.
    pub fn graphs(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for l in &self.layers {
            out.extend(l.proj.iter().flat_map(|(_, g)| g.iter().map(|g| g.graph.clone())));
            out.extend(l.router.iter().cloned());
            out.extend(l.out_router.iter().cloned());
            if let Some(e) = &l.experts {
                out.push(e.graph.clone());
                out.extend(e.slots.iter().map(|sl| sl.graph.clone()));
            }
            out.extend(l.combine_next.iter().cloned());
        }
        out.extend(self.combine.iter().cloned());
        out.extend(self.head.iter().map(|g| g.graph.clone()));
        out.extend(self.two_plane_encode.iter().cloned());
        out.extend(self.residual_add.iter().cloned());
        out.extend(self.plus_balance.iter().cloned());
        out.extend(self.plus_descale.iter().cloned());
        out.extend(self.embed.iter().map(|e| e.graph.clone()));
        out.extend(self.rmsnorm.iter().cloned());
        out.extend(self.argmax.iter().cloned());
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
            .map(|r| {
                r.as_array()?
                    .iter()
                    .map(|x| x.as_u64().and_then(|v| usize::try_from(v).ok()))
                    .collect::<Option<Vec<_>>>()
            })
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
            && commands.checked_mul(record_bytes) == Some(list.len())
            && [entries, p, record_bytes].into_iter().try_fold(slots, usize::checked_mul) == Some(patches.len());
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

/// One layer's validated compact router and expert table bindings.
#[derive(Debug)]
pub struct CompactRoute<'a> {
    router: usize,
    table: &'a Table,
    combine: usize,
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
    /// `members` (a graph, its WEIGHT rebound to an arena row or not) on one input, side by side;
    /// `outs` holds their outputs' first values one after another, all of one length.
    fn run_many(&mut self, members: &[(usize, Option<u64>)], input: &[f32], outs: &mut [f32]) -> Result<()> {
        let n = outs.len() / members.len().max(1);
        for (&(graph, row), out) in members.iter().zip(outs.chunks_exact_mut(n.max(1))) {
            match row {
                Some(row) => self.run_rebound(graph, row, input, out)?,
                None => self.run(graph, input, out)?,
            }
        }
        Ok(())
    }
    /// Consecutive graphs from `first` on one input, side by side; `outs[i]` values go to `out` in order.
    /// Both have a serial default for devices without request groups.
    fn run_shards(&mut self, first: usize, outs: &[usize], input: &[f32], out: &mut [f32]) -> Result<()> {
        let mut at = 0;
        for (j, n) in outs.iter().enumerate() {
            self.run(first + j, input, &mut out[at..at + n])?;
            at += n;
        }
        Ok(())
    }
    /// Whether the `n` graphs from `first` can run as one group in which each has an input of its own.
    fn joins(&self, _first: usize, _n: usize) -> bool {
        false
    }
    /// The graphs from `first` side by side, graph `first + j` on `inputs[j]`; `outs[j]` values go to `out` in order.
    /// Only for graphs that [`Device::joins`] accepts.
    fn run_joined(&mut self, first: usize, outs: &[usize], inputs: &[Vec<f32>], out: &mut [f32]) -> Result<()> {
        let mut at = 0;
        for (j, (n, x)) in outs.iter().zip(inputs).enumerate() {
            self.run(first + j, x, &mut out[at..at + n])?;
            at += n;
        }
        Ok(())
    }
    /// Bytes a call of `graph` spans from its input offset: its input and its output region.
    fn extent(&self, graph: usize) -> Result<u64>;
    /// Run `graph` rebound to `row` with `upload` (its input, then carried bytes) at arena `at`.
    fn carry(&mut self, graph: usize, row: u64, at: u64, upload: &[u8], out: &mut [f32]) -> Result<()>;
    /// Run the command records at arena `cmd` as a call of `graph`: WEIGHT at `row`, input at `at`.
    fn run_list(&mut self, graph: usize, cmd: u64, row: u64, at: u64, input: &[f32], out: &mut [f32]) -> Result<()>;
    /// Use resident execution on a device. Diagnostic traces need the full slot tensor.
    fn resident_route(&self) -> bool {
        false
    }
    fn run_resident_route(
        &mut self,
        _route: CompactRoute<'_>,
        _x: &[f32],
        _planes: &[f32],
        _out: &mut [f32],
    ) -> Result<()> {
        Err(Error::invalid("resident routing unavailable"))
    }
    /// Whether this device can write expert outputs straight into the NPU combine input buffer in
    /// device memory (`SKIP_OUT` on the packed expert batch, `SKIP_IN` on `combine`).
    fn can_moe_combine_direct(&self) -> bool {
        false
    }
    /// Run `members` (routed experts followed by the shared expert) on `input` directly into
    /// `combine`'s input buffer in device memory alongside `weights`, then run `combine` without
    /// uploading its input and read back only `out`.
    fn run_moe_combine_direct(
        &mut self,
        _members: &[(usize, Option<u64>)],
        _input: &[f32],
        _weights: &[f32],
        _combine: usize,
        _out: &mut [f32],
    ) -> Result<()> {
        Err(Error::invalid("device does not support direct device-memory MoE combine"))
    }
    /// Whether this device can write expert outputs straight into `combine_next`'s device-memory
    /// input buffer (`[w_pad | h1 | y_0..y_7 | shared]`, `SKIP_OUT` experts + `SKIP_IN` `combine_next`).
    fn can_moe_combine_next_direct(&self, _combine_next: usize) -> bool {
        false
    }
    /// Direct device-memory Cut (2): uploads `[input | w_pad | h1]`, runs `members` with
    /// `SKIP_OUT` directly behind `h1`, then runs `combine_next` with `SKIP_IN` into `out`.
    #[allow(clippy::too_many_arguments)]
    fn run_moe_combine_next_direct(
        &mut self,
        _members: &[(usize, Option<u64>)],
        _input: &[f32],
        _weights: &[f32],
        _h1: &[f32],
        _combine_next: usize,
        _out: &mut [f32],
    ) -> Result<()> {
        Err(Error::invalid("device does not support direct device-memory fused MoE combine"))
    }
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

/// The first `out.len()` values of an arena call's output. The session fills the output window on the host with
/// ones (NaN) before such a call, so a value that is not finite means that no output was copied back.
/// It does not show a call that ended well without writing device memory: see [`Written`].
fn finite(graph: usize, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    for (v, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *v = f32::from_le_bytes(*b);
    }
    match out.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(i) => Err(Error::runtime(format!("graph {graph} left output {i} unwritten or not finite"))),
    }
}

/// The calls of one graph: how many, their wall time in the session and what the firmware reports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CallTime {
    pub calls: u64,
    pub wall_us: f64,
    pub device_us: u64,
}

/// The last output of every member of the calls at each arena offset. Device memory keeps an output until the next
/// one overwrites it, so a call that reports success without writing returns the output of an earlier call:
/// finite, and wrong. Outputs of different calls do not share 16 values in a row, so an unchanged 64-byte piece is refused,
/// and so is an output that did not change at all. This needs one layout for all outputs at a place. Not seen: a repeat of the member's last call (its input, graph
/// and weights; the old output is then the right one), single pieces that stay zero, which a head's unused rows may give
/// every time, and an unwritten tail of less than 64 bytes.
#[derive(Debug, Default)]
struct Written {
    last: HashMap<(u64, usize), Last>,
    /// An output that was not taken may have been written in part, so its place no longer holds what is kept here.
    refused: bool,
}

#[derive(Debug)]
struct Last {
    graph: Member,
    input: Arc<[u8]>,
    output: Vec<u8>,
}

/// A graph and the arena row its WEIGHT is bound to.
type Member = (usize, Option<u64>);

impl Written {
    /// `y` is the output of member `at.1` of a call at arena offset `at.0`. After a refusal every later output is refused too.
    fn check(&mut self, at: (u64, usize), graph: Member, input: &Arc<[u8]>, y: &[u8]) -> Result<()> {
        if self.refused {
            return Err(Error::runtime("an earlier call left its output unwritten; open the pack again"));
        }
        // The arena starts zeroed.
        let new = || Last { graph, input: Arc::default(), output: vec![0; y.len()] };
        let last = self.last.entry(at).or_insert_with(new);
        if last.output.len() != y.len() {
            self.refused = true;
            return Err(Error::invalid(format!("graph {}: another output size at the same place", graph.0)));
        }
        if !(last.graph == graph && last.input == *input) {
            let (old, new) = (last.output.as_chunks::<64>().0, y.as_chunks::<64>().0);
            let piece = old.iter().zip(new).position(|(a, b)| a == b && *b != [0; 64]);
            if let Some(i) = piece.or((last.output == y).then_some(0)) {
                self.refused = true;
                return Err(Error::runtime(format!(
                    "graph {} left output bytes from {} as an earlier call wrote them",
                    graph.0,
                    64 * i
                )));
            }
        }
        last.graph = graph;
        last.input = input.clone();
        last.output.copy_from_slice(y);
        Ok(())
    }
}

/// A loaded session; expert calls place their input and output at arena offset `io`.
pub struct SessionDevice {
    pub session: dx_rt::Session,
    pub io: u64,
    /// Keep every plain and rebound call's input and output (slot calls are not traced).
    pub trace: Option<Trace>,
    /// Count the calls and the time of every graph.
    pub profile: Option<Vec<CallTime>>,
    /// Where a group of head shards runs: apart from the experts, so that each place holds outputs of one layout.
    head_io: u64,
    written: Written,
    /// Command lists of packed groups in the arena: by graph, its place in the group and the group's size. The lists of
    /// one group fit only each other, so each one names its group.
    lists: HashMap<(usize, usize, usize), (usize, u64)>,
    /// Packed expert command lists used by direct device-memory MoE combine (kept separate from
    /// `lists` so enabling direct combine does not alter `run_many` when `--batch-packed` is off).
    combine_lists: HashMap<(usize, usize, usize), (usize, u64)>,
    /// Direct experts -> combine arena layout: `(expert_io, combine_io, combine_graph)`.
    combine_direct: Option<(u64, u64, usize)>,
    /// Packed expert command lists for Cut (2) direct device-memory `combine_next`
    /// (`sent = expert_in + 4 * COMBINE_WEIGHT_PAD + 4 * hidden`, experts land behind `h1`).
    fused_combine_lists: HashMap<(usize, usize, usize), (usize, u64)>,
    /// Direct experts -> `combine_next` arena layout per `combine_next` graph: `(expert_io, combine_io)`.
    /// Grouped by output layout so every distinct output size gets its own `Written` place.
    fused_combine_direct: HashMap<usize, (u64, u64)>,
    /// Where packed expert groups run.
    packed_io: u64,
    /// Where the group of a projection and its split-off rows runs, by the first graph.
    joined: HashMap<usize, u64>,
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

impl SessionDevice {
    /// One request group on `input`; member `j` gives the next `outs[j]` values of `out`. An error means that
    /// no value of the group may be used, and the session refuses every later arena call.
    fn group(
        &mut self,
        io: u64,
        members: &[(usize, Option<u64>)],
        outs: &[usize],
        input: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let bytes = self.io_bytes(members.first().ok_or_else(|| Error::invalid("an empty group"))?.0)?.0;
        self.input.clear();
        self.input.extend(input.iter().flat_map(|v| v.to_le_bytes()));
        self.input.resize(bytes, 0);
        self.send_group(io, members, outs, &vec![0..bytes; members.len()], out)
    }

    /// The group on `self.input`, of which member `j` reads the bytes `reads[j]`. It runs packed when every member
    /// has a command list for its place.
    fn send_group(
        &mut self,
        io: u64,
        members: &[(usize, Option<u64>)],
        outs: &[usize],
        reads: &[std::ops::Range<usize>],
        out: &mut [f32],
    ) -> Result<()> {
        let packed = self.packed(members);
        let sent: Arc<[u8]> = Arc::from(&self.input[..]);
        // What each member reads: with inputs of their own, one may repeat while another changes.
        let own =
            |r: &std::ops::Range<usize>| if r.len() == sent.len() { sent.clone() } else { Arc::from(&sent[r.clone()]) };
        let inputs: Vec<Arc<[u8]>> = reads.iter().map(own).collect();
        let (trace, tables, written, mut at) = (&mut self.trace, &self.tables, &mut self.written, 0);
        let start = std::time::Instant::now();
        let read = |j: usize, y: &[u8]| {
            let (graph, row) = members[j];
            finite(graph, y, &mut out[at..at + outs[j]])?;
            written.check((io, j), (graph, row), &inputs[j], &y[..4 * outs[j]])?;
            at += outs[j];
            if let Some(t) = trace {
                let at = row.map(|row| row - tables.iter().rev().find(|&&b| b <= row).copied().unwrap_or(0));
                t.write(graph, at, &inputs[j], y)?;
            }
            Ok(())
        };
        let us = match packed {
            Some(packed) => self.session.arena_packed(io, &packed, &sent, read)?,
            None => self.session.arena_batch(io, members, &sent, read)?,
        };
        self.count(members[0].0, start, us as u32);
        Ok(())
    }

    fn packed_from(
        map: &HashMap<(usize, usize, usize), (usize, u64)>,
        members: &[(usize, Option<u64>)],
    ) -> Option<Vec<dx_rt::PackedMember>> {
        let list = |(j, m): (usize, &(usize, Option<u64>))| map.get(&(m.0, j, members.len())).copied();
        let of = |(group, _)| group;
        let group = list((0, members.first()?)).map(of)?;
        let member = |(j, &(graph, row))| {
            let (_, cmds) = list((j, &(graph, row))).filter(|l| l.0 == group)?;
            Some(dx_rt::PackedMember { graph, row, cmds })
        };
        members.iter().enumerate().map(member).collect()
    }

    /// `members` with their command lists, if exactly this group was packed.
    fn packed(&self, members: &[(usize, Option<u64>)]) -> Option<Vec<dx_rt::PackedMember>> {
        Self::packed_from(&self.lists, members)
    }

    fn count(&mut self, graph: usize, start: std::time::Instant, device_us: u32) {
        if let Some(t) = self.profile.as_mut().and_then(|p| p.get_mut(graph)) {
            t.calls += 1;
            t.wall_us += start.elapsed().as_secs_f64() * 1e6;
            t.device_us += u64::from(device_us);
        }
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
        let start = std::time::Instant::now();
        let (response, ()) = self.session.run_f32_with(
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
        self.count(graph, start, response.inf_time);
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
        let start = std::time::Instant::now();
        let device_us = self.session.arena_call(call, Some(&self.input), Some(&mut self.output))?;
        self.count(graph, start, device_us);
        finite(graph, &self.output, out).inspect_err(|_| self.written.refused = true)?;
        let sent = Arc::from(&self.input[..]);
        self.written.check((self.io, 0), (graph, Some(row)), &sent, &self.output[..4 * out.len()])?;
        if let Some(t) = &mut self.trace {
            let base = self.tables.iter().rev().find(|&&b| b <= row).copied().unwrap_or(0);
            t.write(graph, Some(row - base), &self.input, &self.output)?;
        }
        Ok(())
    }

    fn run_many(&mut self, members: &[(usize, Option<u64>)], input: &[f32], outs: &mut [f32]) -> Result<()> {
        let n = outs.len() / members.len().max(1);
        // Packed groups have a place of their own: the scratch of a lone call would lie on their outputs.
        let io = if self.packed(members).is_some() { self.packed_io } else { self.io };
        self.group(io, members, &vec![n; members.len()], input, outs)
    }

    fn run_shards(&mut self, first: usize, outs: &[usize], input: &[f32], out: &mut [f32]) -> Result<()> {
        let members: Vec<_> = (first..first + outs.len()).map(|g| (g, None)).collect();
        self.group(self.head_io, &members, outs, input, out)
    }

    fn joins(&self, first: usize, n: usize) -> bool {
        let members: Vec<_> = (first..first + n).map(|g| (g, None)).collect();
        self.joined.contains_key(&first) && self.packed(&members).is_some()
    }

    fn run_joined(&mut self, first: usize, outs: &[usize], inputs: &[Vec<f32>], out: &mut [f32]) -> Result<()> {
        let io = *self.joined.get(&first).ok_or_else(|| Error::invalid("these graphs do not run as a group"))?;
        let members: Vec<_> = (first..first + outs.len()).map(|g| (g, None)).collect();
        let mut reads = Vec::with_capacity(outs.len());
        self.input.clear();
        for (j, x) in inputs.iter().enumerate() {
            let at = self.input.len();
            self.input.extend(x.iter().flat_map(|v| v.to_le_bytes()));
            self.input.resize(at + self.io_bytes(first + j)?.0, 0);
            reads.push(at..self.input.len());
        }
        self.send_group(io, &members, outs, &reads, out)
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

    fn resident_route(&self) -> bool {
        self.trace.is_none()
    }

    fn run_resident_route(
        &mut self,
        route: CompactRoute<'_>,
        x: &[f32],
        planes: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let CompactRoute { router, table, combine } = route;
        let io = self.packed_io;
        let shared = (table.graph, Some(table.shared));
        let first =
            self.packed(&[shared, (router, None)]).ok_or_else(|| bad("compact routing requires --batch-packed"))?;
        let t = std::time::Instant::now();
        self.input.clear();
        self.input.extend(x.iter().chain(planes).flat_map(|v| v.to_le_bytes()));
        let mut ids = [0.0; 16];
        let us = self.session.arena_packed_prefix(io, &first, &self.input, Some(64), |i, bytes| {
            if i == 0 {
                // The shared row precedes IDs in the contiguous readback. Weights stay on device.
                finite(table.graph, bytes, out)
            } else {
                finite(router, bytes, &mut ids)
            }
        })?;
        self.count(router, t, us as u32);

        let t = std::time::Instant::now();
        let ids = slot_ids(&ids, table.rows.len())?;
        let members = ids.map(|id| (table.graph, Some(table.rows[id])));
        let packed = self.packed(&members).ok_or_else(|| bad("missing resident expert command lists"))?;
        // [x | planes | shared | IDs | weights | routed]. The second group starts
        // at planes and its input span protects the prefix of the combine input.
        let expert_io = io + (4 * x.len()) as u64;
        let combine_io = io + self.input.len() as u64;
        let sent = 4 * (planes.len() + x.len() + SLOT_VALUES);
        let us = self.session.arena_packed_resident(expert_io, &packed, sent)?;
        self.count(table.graph, t, us as u32);

        let t = std::time::Instant::now();
        self.output.resize(self.io_bytes(combine)?.1, 0);
        let call = dx_rt::ArenaCall { graph: combine, input: combine_io, row: None };
        let us = self.session.arena_call(call, None, Some(&mut self.output))?;
        self.count(combine, t, us);
        finite(combine, &self.output, out).inspect_err(|_| self.written.refused = true)?;
        self.input.extend_from_slice(&router.to_le_bytes());
        let key = Arc::from(&self.input[..]);
        self.written.check((combine_io, 0), (combine, None), &key, &self.output[..4 * out.len()])
    }

    fn can_moe_combine_direct(&self) -> bool {
        self.combine_direct.is_some() && self.trace.is_none()
    }

    fn run_moe_combine_direct(
        &mut self,
        members: &[(usize, Option<u64>)],
        input: &[f32],
        weights: &[f32],
        combine: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let Some((expert_io, combine_io, expected_combine)) = self.combine_direct else {
            return Err(Error::invalid("direct device-memory MoE combine is not provisioned"));
        };
        if combine != expected_combine {
            return Err(Error::invalid(format!("unexpected combine graph {combine}")));
        }
        let packed = Self::packed_from(&self.combine_lists, members)
            .ok_or_else(|| Error::invalid("direct MoE combine has no packed command lists for these experts"))?;
        if weights.len() > COMBINE_WEIGHT_PAD {
            return Err(Error::invalid(format!(
                "direct MoE combine takes at most {COMBINE_WEIGHT_PAD} weights, got {}",
                weights.len()
            )));
        }
        let expert_in = self.io_bytes(members[0].0)?.0;
        if combine_io != expert_io + expert_in as u64 {
            return Err(Error::invalid("direct MoE combine offset mismatch"));
        }
        let sent_len = expert_in + 4 * COMBINE_WEIGHT_PAD;
        self.input.clear();
        self.input.extend(input.iter().flat_map(|v| v.to_le_bytes()));
        self.input.resize(expert_in, 0);
        self.input.extend(weights.iter().flat_map(|v| v.to_le_bytes()));
        self.input.resize(sent_len, 0);
        let t_exp = std::time::Instant::now();
        let exp_us = self.session.arena_packed_no_read(expert_io, &packed, &self.input)?;
        self.count(members[0].0, t_exp, exp_us as u32);
        let combine_out = self.io_bytes(combine)?.1;
        self.output.resize(combine_out, 0);
        let call = dx_rt::ArenaCall { graph: combine, input: combine_io, row: None };
        let t_comb = std::time::Instant::now();
        let comb_us = self.session.arena_call(call, None, Some(&mut self.output))?;
        self.count(combine, t_comb, comb_us);
        finite(combine, &self.output, out).inspect_err(|_| self.written.refused = true)?;
        let mut key_bytes = Vec::with_capacity(self.input.len() + members.len() * 16);
        key_bytes.extend_from_slice(&self.input);
        for &(g, r) in members {
            key_bytes.extend_from_slice(&(g as u64).to_le_bytes());
            key_bytes.extend_from_slice(&r.unwrap_or(u64::MAX).to_le_bytes());
        }
        let key: Arc<[u8]> = Arc::from(key_bytes);
        self.written.check((combine_io, 0), (combine, None), &key, &self.output[..4 * out.len()])?;
        Ok(())
    }

    fn can_moe_combine_next_direct(&self, combine_next: usize) -> bool {
        self.fused_combine_direct.contains_key(&combine_next) && self.trace.is_none()
    }

    fn run_moe_combine_next_direct(
        &mut self,
        members: &[(usize, Option<u64>)],
        input: &[f32],
        weights: &[f32],
        h1: &[f32],
        combine_next: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let Some(&(expert_io, combine_io)) = self.fused_combine_direct.get(&combine_next) else {
            return Err(Error::invalid("direct device-memory fused MoE combine is not provisioned"));
        };
        let packed = Self::packed_from(&self.fused_combine_lists, members)
            .ok_or_else(|| Error::invalid("direct fused MoE combine has no packed command lists for these experts"))?;
        if weights.len() > COMBINE_WEIGHT_PAD {
            return Err(Error::invalid(format!(
                "direct fused MoE combine takes at most {COMBINE_WEIGHT_PAD} weights, got {}",
                weights.len()
            )));
        }
        let expert_in = self.io_bytes(members[0].0)?.0;
        if combine_io != expert_io + expert_in as u64 {
            return Err(Error::invalid("direct fused MoE combine offset mismatch"));
        }
        let pad_end = expert_in + 4 * COMBINE_WEIGHT_PAD;
        let sent_len = pad_end + 4 * h1.len();
        self.input.clear();
        self.input.extend(input.iter().flat_map(|v| v.to_le_bytes()));
        self.input.resize(expert_in, 0);
        self.input.extend(weights.iter().flat_map(|v| v.to_le_bytes()));
        self.input.resize(pad_end, 0);
        self.input.extend(h1.iter().flat_map(|v| v.to_le_bytes()));
        debug_assert_eq!(self.input.len(), sent_len);
        let t_exp = std::time::Instant::now();
        let exp_us = self.session.arena_packed_no_read(expert_io, &packed, &self.input)?;
        self.count(members[0].0, t_exp, exp_us as u32);
        let combine_out = self.io_bytes(combine_next)?.1;
        self.output.resize(combine_out, 0);
        let call = dx_rt::ArenaCall { graph: combine_next, input: combine_io, row: None };
        let t_comb = std::time::Instant::now();
        let comb_us = self.session.arena_call(call, None, Some(&mut self.output))?;
        self.count(combine_next, t_comb, comb_us);
        finite(combine_next, &self.output, out).inspect_err(|_| self.written.refused = true)?;
        let mut key_bytes = Vec::with_capacity(self.input.len() + members.len() * 16);
        key_bytes.extend_from_slice(&self.input);
        for &(g, r) in members {
            key_bytes.extend_from_slice(&(g as u64).to_le_bytes());
            key_bytes.extend_from_slice(&r.unwrap_or(u64::MAX).to_le_bytes());
        }
        let key: Arc<[u8]> = Arc::from(key_bytes);
        self.written.check((combine_io, 0), (combine_next, None), &key, &self.output[..4 * out.len()])?;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Enc {
    Plus(Vec<f32>),
    TwoPlane { inv_x: f32, inv_x_recip: f32, k: f32 },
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
    routers: Vec<Option<usize>>,
    out_routers: Vec<Option<usize>>,
    tables: Vec<Option<Table>>,
    combine_nexts: Vec<Option<usize>>,
    combine: Option<usize>,
    head: Vec<(Bound, usize)>,
    two_plane_encode: Option<usize>,
    residual_add: Option<usize>,
    /// `(graph, k)` of the optional NPU dynamic `--plus` input balance graph.
    plus_balance: Option<(usize, usize)>,
    /// `(graph, chunk_n)` of the optional NPU `--plus` output descale graph.
    plus_descale: Option<(usize, usize)>,
    /// `(graph, arena_base, row_bytes)` of the optional NPU rebound FP32 embedding lookup graph.
    embed: Option<(usize, u64, u64)>,
    rmsnorm: Option<usize>,
    /// `(graph, input_vals)` of the optional NPU greedy argmax graph.
    argmax: Option<(usize, usize)>,
    vocab_size: usize,
    hidden_size: usize,
    fused_head_rows: usize,
    fused_route_layer: Option<usize>,
    mla: mla::Shape,
    q_rows: QRows,
    qrow: Vec<f32>,
    xin: Vec<f32>,
    yout: Vec<f32>,
    aux_in: Vec<f32>,
    aux_out: Vec<f32>,
    slot_calls: Option<SlotRegions>,
    /// The shared expert's output of the last slot-call or batched layer, for the [`Proj::Shared`] call
    /// that follows.
    shared_out: Option<(usize, Vec<f32>)>,
    carried: Vec<u8>,
    /// Routed experts in a group; 0: every call goes alone.
    batch: usize,
    /// The head's shards run as one group.
    batch_head: bool,
    /// Force host-side MoE routing and combining even when NPU router/combine/fused graphs are loaded.
    host_moe: bool,
    num_experts: usize,
    top_k: usize,
    compact: bool,
    router_out: Vec<f32>,
    out_router_in: Vec<f32>,
    out_router_out: Vec<f32>,
    combine_in: Vec<f32>,
    combine_next_out: Vec<f32>,
    moe_ids: Vec<usize>,
    moe_weights: Vec<f32>,
    moe_experts: Vec<f32>,
    moe_shared: Vec<f32>,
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
        Self::new_with_embed(m, cfg, dev, table_base, None)
    }

    /// Like [`Self::new`], also binding an optional arena-resident FP32 embedding table at
    /// `embed_base` when the manifest declares `"embed"`.
    pub fn new_with_embed(
        m: &Manifest,
        cfg: &Config,
        dev: D,
        table_base: &[Option<u64>],
        embed_base: Option<u64>,
    ) -> Result<Self> {
        m.check(cfg)?;
        let h = cfg.hidden_size;
        let enc = |input: &Input| -> Result<Enc> {
            Ok(match input {
                Input::Plus { scales } => Enc::Plus(in_scale(scales)?),
                Input::TwoPlane { inv_x, k } => {
                    Enc::TwoPlane { inv_x: *inv_x, inv_x_recip: 1.0 / *inv_x, k: *k }
                }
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
        let (mut next, mut proj, mut routers, mut out_routers, mut tables, mut combine_nexts) =
            (0usize, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut last_combine_next_out_bytes = None;
        for (li, l) in m.layers.iter().enumerate() {
            let mut map = HashMap::new();
            for (p, gs) in &l.proj {
                map.insert(*p, shards(&dev, next, gs, p.widths_for(cfg, cfg.mixer(li)), &format!("layer {li} {p:?}"))?);
                next += gs.len();
            }
            proj.push(map);
            let router = match &l.router {
                None => None,
                Some(_) => {
                    let (i, o) = dev.io_bytes(next)?;
                    let width = if m.compact { SLOT_VALUES } else { cfg.num_experts };
                    if i != 4 * h || o < 4 * width || (m.compact && o != 4 * width) {
                        return Err(bad(format!(
                            "layer {li} router: graph I/O {i} -> {o} bytes does not fit {h} -> {width}"
                        )));
                    }
                    let g = next;
                    next += 1;
                    Some(g)
                }
            };
            routers.push(router);
            let out_router = match &l.out_router {
                None => None,
                Some(_) => {
                    let o_k = Proj::Out.widths_for(cfg, cfg.mixer(li)).0;
                    let want_in = 4 * (o_k + h);
                    let want_out = 4 * (cfg.num_experts + 2 * h);
                    let (i, o) = dev.io_bytes(next)?;
                    if i != want_in || o < want_out {
                        return Err(bad(format!(
                            "layer {li} out_router: graph I/O {i} -> {o} bytes does not fit {} -> {}",
                            o_k + h,
                            cfg.num_experts + 2 * h
                        )));
                    }
                    let g = next;
                    next += 1;
                    Some(g)
                }
            };
            out_routers.push(out_router);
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
                    let e = Enc::TwoPlane { inv_x: x.inv_x, inv_x_recip: 1.0 / x.inv_x, k: x.k };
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
            let combine_next = match &l.combine_next {
                None => None,
                Some(_) => {
                    let want_in = 4 * (COMBINE_WEIGHT_PAD + h + (cfg.num_experts_per_tok + 1) * h);
                    let (i, o) = dev.io_bytes(next)?;
                    if i != want_in {
                        return Err(bad(format!(
                            "layer {li} combine_next: input {i} bytes, want {want_in}"
                        )));
                    }
                    if li + 1 < cfg.num_hidden_layers {
                        let next_w = match cfg.mixer(li + 1) {
                            Mixer::Kda => cfg.kda_shape().row(),
                            Mixer::Mla => cfg.mla_shape().a_width(),
                        };
                        let want_out = 4 * (h + next_w);
                        if o < want_out {
                            return Err(bad(format!(
                                "layer {li} combine_next: output {o} bytes, want at least {want_out}"
                            )));
                        }
                    } else {
                        if o < 4 * h {
                            return Err(bad(format!(
                                "layer {li} combine_next: output {o} bytes, want at least {}",
                                4 * h
                            )));
                        }
                        last_combine_next_out_bytes = Some(o);
                    }
                    let g = next;
                    next += 1;
                    Some(g)
                }
            };
            combine_nexts.push(combine_next);
        }
        let combine = match &m.combine {
            None => None,
            Some(_) => {
                let header = if m.compact { SLOT_VALUES } else { COMBINE_WEIGHT_PAD };
                let want_in = 4 * (header + (cfg.num_experts_per_tok + 1) * h);
                let (i, o) = dev.io_bytes(next)?;
                if i != want_in || o < 4 * h {
                    return Err(bad(format!(
                        "combine: graph I/O {i} -> {o} bytes does not fit {} -> {h}",
                        want_in / 4
                    )));
                }
                let g = next;
                next += 1;
                Some(g)
            }
        };
        let head =
            if m.head.is_empty() { Vec::new() } else { shards(&dev, next, &m.head, (h, cfg.vocab_size), "head")? };
        next += m.head.len();
        let two_plane_encode = match &m.two_plane_encode {
            None => None,
            Some(_) => {
                let want_in = 4 * (h + TWO_PLANE_PARAM_PAD);
                let want_out = 8 * h;
                let (i, o) = dev.io_bytes(next)?;
                if i != want_in || o < want_out {
                    return Err(bad(format!(
                        "two_plane_encode: graph I/O {i} -> {o} bytes does not fit {} -> {}",
                        h + TWO_PLANE_PARAM_PAD,
                        2 * h
                    )));
                }
                let g = next;
                next += 1;
                Some(g)
            }
        };
        let residual_add = match &m.residual_add {
            None => None,
            Some(_) => {
                let (i, o) = dev.io_bytes(next)?;
                if i != 8 * h || o < 4 * h {
                    return Err(bad(format!(
                        "residual_add: graph I/O {i} -> {o} bytes does not fit {} -> {h}",
                        2 * h
                    )));
                }
                let g = next;
                next += 1;
                Some(g)
            }
        };
        let max_plus_k = proj
            .iter()
            .flat_map(|map| map.values().flatten())
            .chain(head.iter())
            .filter_map(|(b, _)| match &b.enc {
                Enc::Plus(s) => Some(s.len()),
                Enc::TwoPlane { .. } => None,
            })
            .max()
            .unwrap_or(0);
        let plus_balance = match &m.plus_balance {
            None => None,
            Some(_) => {
                let (i, o) = dev.io_bytes(next)?;
                if i == 0 || !i.is_multiple_of(8) {
                    return Err(bad(format!("plus_balance: invalid input bytes {i}")));
                }
                let bal_k = i / 8;
                if bal_k < max_plus_k || o < 4 * (PLUS_GAIN_PAD + bal_k) {
                    return Err(bad(format!(
                        "plus_balance: width {bal_k} (I/O {i} -> {o} bytes) does not fit max --plus width {max_plus_k}"
                    )));
                }
                let g = next;
                next += 1;
                Some((g, bal_k))
            }
        };
        let plus_descale = match &m.plus_descale {
            None => None,
            Some(_) => {
                let (i, o) = dev.io_bytes(next)?;
                if i <= 4 * PLUS_GAIN_PAD || !i.is_multiple_of(4) {
                    return Err(bad(format!("plus_descale: invalid input bytes {i}")));
                }
                let chunk = i / 4 - PLUS_GAIN_PAD;
                if chunk == 0 || o < 4 * chunk {
                    return Err(bad(format!(
                        "plus_descale: graph I/O {i} -> {o} bytes does not fit chunk {chunk}"
                    )));
                }
                let g = next;
                next += 1;
                Some((g, chunk))
            }
        };
        let embed = match &m.embed {
            None => None,
            Some(_) => {
                let base = embed_base.ok_or_else(|| bad("embed graph requires an arena embedding table base"))?;
                let row_bytes = (4 * h) as u64;
                let (i, o) = dev.io_bytes(next)?;
                let weight = dev.commands_and_weight(next)?.1;
                if i < 4 * EMBED_DUMMY_IN || o < 4 * h || weight != row_bytes {
                    return Err(bad(format!(
                        "embed: graph I/O {i} -> {o} bytes, weight {weight} bytes does not fit row {h}"
                    )));
                }
                let g = next;
                next += 1;
                Some((g, base, row_bytes))
            }
        };
        let rmsnorm = match &m.rmsnorm {
            None => None,
            Some(_) => {
                let (i, o) = dev.io_bytes(next)?;
                if i != 8 * h || o < 4 * h {
                    return Err(bad(format!(
                        "rmsnorm: graph I/O {i} -> {o} bytes does not fit {} -> {h}",
                        2 * h
                    )));
                }
                let g = next;
                next += 1;
                Some(g)
            }
        };
        let argmax = match &m.argmax {
            None => None,
            Some(_) => {
                let (i, o) = dev.io_bytes(next)?;
                if i < 4 * cfg.vocab_size || !i.is_multiple_of(4) || o < 4 * ARGMAX_OUT {
                    return Err(bad(format!(
                        "argmax: graph I/O {i} -> {o} bytes does not fit vocab {}",
                        cfg.vocab_size
                    )));
                }
                let g = next;
                next += 1;
                Some((g, i / 4))
            }
        };
        let _ = next;
        let fused_head_rows = match (last_combine_next_out_bytes, head.first()) {
            (Some(o), Some(&(_, rows))) if o >= 4 * (h + rows) => rows,
            _ => 0,
        };
        Ok(Self {
            dev,
            proj,
            routers,
            out_routers,
            tables,
            combine_nexts,
            combine,
            head,
            two_plane_encode,
            residual_add,
            plus_balance,
            plus_descale,
            embed,
            rmsnorm,
            argmax,
            vocab_size: cfg.vocab_size,
            hidden_size: h,
            fused_head_rows,
            fused_route_layer: None,
            mla: cfg.mla_shape(),
            q_rows: m.mla_q_rows.unwrap_or(QRows::PerHead),
            qrow: Vec::new(),
            xin: Vec::new(),
            yout: Vec::new(),
            aux_in: Vec::new(),
            aux_out: Vec::new(),
            slot_calls: None,
            shared_out: None,
            carried: Vec::new(),
            batch: 0,
            batch_head: false,
            host_moe: false,
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_tok,
            compact: m.compact,
            router_out: Vec::new(),
            out_router_in: Vec::new(),
            out_router_out: Vec::new(),
            combine_in: Vec::new(),
            combine_next_out: Vec::new(),
            moe_ids: Vec::new(),
            moe_weights: Vec::new(),
            moe_experts: Vec::new(),
            moe_shared: Vec::new(),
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

    /// Whether the loaded session can submit the head shards together.
    pub fn batches_head(&self) -> bool {
        self.batch_head
    }

    /// Whether the pack provides fused Cut (1) `out_router` and Cut (2) `combine_next` graphs.
    pub fn has_fused_moe(&self) -> bool {
        self.out_routers.iter().any(Option::is_some)
    }

    /// Whether the pack provides NPU router and combine graphs (standalone or fused).
    pub fn has_npu_moe(&self) -> bool {
        self.combine.is_some() || self.has_fused_moe()
    }

    /// Force host-side MoE routing and combining even when NPU router and combine graphs are loaded.
    pub fn set_host_moe(&mut self, host_moe: bool) {
        self.host_moe = host_moe;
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
        if let Some(&e) = ids.iter().find(|&&e| e >= t.rows.len()) {
            return Err(Error::range(format!("expert {e} out of range")));
        }
        // the carrier and the output regions were sized for a fixed number of calls
        let carrier = self.dev.io_bytes(t.graph)?.0 + calls * list;
        if calls == 0 || calls > r.io.len() || carrier as u64 > r.carrier_bytes {
            return Err(Error::range(format!(
                "{} experts do not fit the {} provisioned slot calls",
                ids.len(),
                r.io.len()
            )));
        }
        // The carrier upload: the shared expert's two-plane input, then each call's list.
        let (input_bytes, _) = self.dev.io_bytes(t.graph)?;
        if !matches!(t.enc, Enc::TwoPlane { .. }) {
            return Err(bad("expert graphs take two planes"));
        }
        self.encode(&t.enc, x)?;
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

    /// Run calls that take the same input side by side, one request group each: a layer's routed
    /// experts with its shared expert, and the head's row shards when their input scales are equal.
    /// The graphs and what they compute do not change.
    /// [`open`] turns it on, because the session's arena needs room for the outputs.
    /// `experts`: how many routed experts a group has (0: none), `head`: whether the head's shards form one. The arena has
    /// room for these.
    fn set_batch(&mut self, experts: usize, head: bool) {
        self.batch = experts;
        self.batch_head = head;
    }

    /// Whether `shards` can run as one group: consecutive graphs on one encoded input.
    fn one_group(&self, shards: &[(Bound, usize)]) -> bool {
        self.batch_head
            && (2..=dx_rt::MAX_BATCH).contains(&shards.len())
            && shards.windows(2).all(|w| w[1].0.graph == w[0].0.graph + 1 && w[1].0.enc == w[0].0.enc)
    }

    /// `x` through row shards into `out`, in one group where possible.
    fn sharded(&mut self, shards: &[(Bound, usize)], x: &[f32], out: &mut [f32]) -> Result<()> {
        if self.one_group(shards) {
            let is_plus = matches!(shards[0].0.enc, Enc::Plus(_));
            let gain = self.encode(&shards[0].0.enc, x)?;
            let rows: Vec<usize> = shards.iter().map(|(_, n)| *n).collect();
            self.dev.run_shards(shards[0].0.graph, &rows, &self.xin, out)?;
            if is_plus {
                self.descale(gain, out)?;
            }
            return Ok(());
        }
        let mut at = 0;
        for (b, n) in shards {
            self.call(b.clone(), None, x, &mut out[at..at + n])?;
            at += n;
        }
        Ok(())
    }

    /// Whether `shards` can run as one group on an input each.
    fn joins(&self, shards: &[(Bound, usize)]) -> bool {
        shards.len() > 1
            && shards.windows(2).all(|w| w[1].0.graph == w[0].0.graph + 1)
            && self.dev.joins(shards[0].0.graph, shards.len())
    }

    /// `x` through row shards with input scales of their own, in one group.
    fn joined(&mut self, shards: &[(Bound, usize)], x: &[f32], out: &mut [f32]) -> Result<()> {
        let (mut inputs, mut gains, mut is_plus) =
            (Vec::with_capacity(shards.len()), Vec::with_capacity(shards.len()), Vec::with_capacity(shards.len()));
        for (b, _) in shards {
            is_plus.push(matches!(b.enc, Enc::Plus(_)));
            gains.push(self.encode(&b.enc, x)?);
            inputs.push(self.xin.clone());
        }
        let rows: Vec<usize> = shards.iter().map(|(_, n)| *n).collect();
        self.dev.run_joined(shards[0].0.graph, &rows, &inputs, out)?;
        let mut at = 0;
        for ((n, gain), plus) in rows.iter().zip(gains).zip(is_plus) {
            if plus {
                self.descale(gain, &mut out[at..at + n])?;
            }
            at += n;
        }
        Ok(())
    }

    /// The routed experts `ids` and the shared expert (kept for [`Proj::Shared`]) in one group.
    fn batched_experts(&mut self, layer: usize, t: &Table, ids: &[usize], x: &[f32], out: &mut [f32]) -> Result<()> {
        let mut members = Vec::with_capacity(ids.len() + 1);
        for &e in ids {
            let row = *t.rows.get(e).ok_or_else(|| Error::range(format!("expert {e} out of range")))?;
            members.push((t.graph, Some(row)));
        }
        // A shared expert of its own joins when it reads the same planes.
        let shared = match self.proj.get(layer).and_then(|m| m.get(&Proj::Shared)).map(Vec::as_slice) {
            None => Some((t.graph, Some(t.shared))),
            Some([(b, _)]) if b.enc == t.enc => Some((b.graph, None)),
            Some(_) => None,
        };
        members.extend(shared);
        self.encode(&t.enc, x)?;
        let mut y = std::mem::take(&mut self.yout);
        y.resize(members.len() * x.len(), 0.0);
        self.dev.run_many(&members, &self.xin, &mut y)?;
        out.copy_from_slice(&y[..out.len()]);
        if shared.is_some() {
            self.shared_out = Some((layer, y[out.len()..].to_vec()));
        }
        self.yout = y;
        Ok(())
    }

    /// Encode `x` into `self.xin`; returns the gain its output takes.
    /// Uses NPU `plus_balance` / `two_plane_encode` graphs when loaded, avoiding host math.
    fn encode(&mut self, enc: &Enc, x: &[f32]) -> Result<f32> {
        match enc {
            Enc::Plus(s) => {
                if let Some((g, bal_k)) = self.plus_balance {
                    self.aux_in.clear();
                    self.aux_in.extend_from_slice(x);
                    self.aux_in.resize(bal_k, 0.0);
                    self.aux_in.extend_from_slice(s);
                    self.aux_in.resize(2 * bal_k, 0.0);
                    self.aux_out.resize(PLUS_GAIN_PAD + bal_k, 0.0);
                    self.dev.run(g, &self.aux_in, &mut self.aux_out)?;
                    let gain = self.aux_out[0];
                    self.xin.clear();
                    self.xin.extend_from_slice(&self.aux_out[PLUS_GAIN_PAD..PLUS_GAIN_PAD + x.len()]);
                    return Ok(gain);
                }
                self.xin.clear();
                self.xin.extend(x.iter().zip(s).map(|(v, s)| v * s));
                let g = self.xin.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-8);
                let inv = 1.0 / g;
                self.xin.iter_mut().for_each(|v| *v *= inv);
                Ok(g)
            }
            Enc::TwoPlane { inv_x, inv_x_recip, k } => {
                if let Some(g) = self.two_plane_encode {
                    let d = x.len();
                    self.aux_in.clear();
                    self.aux_in.extend_from_slice(x);
                    self.aux_in.resize(d + TWO_PLANE_PARAM_PAD, 0.0);
                    self.aux_in[d..d + 16].fill(*inv_x);
                    self.aux_in[d + 16..d + 32].fill(*inv_x_recip);
                    self.aux_in[d + 32..d + 48].fill(*k);
                    self.xin.resize(2 * d, 0.0);
                    self.dev.run(g, &self.aux_in, &mut self.xin)?;
                    return Ok(1.0);
                }
                self.xin.resize(2 * x.len(), 0.0);
                encode_two_plane(x, *inv_x, *k, &mut self.xin);
                Ok(1.0)
            }
        }
    }

    /// Multiply `y` in place by `gain` on the NPU (`plus_descale`) when loaded, else on the host.
    fn descale(&mut self, gain: f32, y: &mut [f32]) -> Result<()> {
        if let Some((g, chunk)) = self.plus_descale {
            for slice in y.chunks_mut(chunk) {
                self.aux_in.clear();
                self.aux_in.resize(PLUS_GAIN_PAD + chunk, 0.0);
                self.aux_in[0] = gain;
                self.aux_in[PLUS_GAIN_PAD..PLUS_GAIN_PAD + slice.len()].copy_from_slice(slice);
                self.aux_out.resize(chunk, 0.0);
                self.dev.run(g, &self.aux_in, &mut self.aux_out)?;
                slice.copy_from_slice(&self.aux_out[..slice.len()]);
            }
            return Ok(());
        }
        y.iter_mut().for_each(|v| *v *= gain);
        Ok(())
    }

    /// Encode `x`, run the graph (rebound to `row` when given) and decode into `out`.
    fn call(&mut self, b: Bound, row: Option<u64>, x: &[f32], out: &mut [f32]) -> Result<()> {
        let is_plus = matches!(b.enc, Enc::Plus(_));
        let gain = self.encode(&b.enc, x)?;
        self.yout.resize(out.len(), 0.0);
        match row {
            None => self.dev.run(b.graph, &self.xin, &mut self.yout)?,
            Some(r) => self.dev.run_rebound(b.graph, r, &self.xin, &mut self.yout)?,
        }
        out.copy_from_slice(&self.yout);
        if is_plus {
            self.descale(gain, out)?;
        }
        Ok(())
    }
}

/// Extract active `(id, weight)` slots from the NPU router's masked output vector.
/// Non-zero entries are returned in ascending expert order; if fewer than `top_k` entries are
/// non-zero, remaining slots are padded with `(0, 0.0)`. Refuses non-finite values or more than
/// `top_k` non-zero entries.
fn active_experts(masked: &[f32], top_k: usize, ids: &mut Vec<usize>, weights: &mut Vec<f32>) -> Result<()> {
    ids.clear();
    weights.clear();
    for (e, &w) in masked.iter().enumerate() {
        if !w.is_finite() {
            return Err(Error::runtime(format!("NPU router produced non-finite weight at expert {e}")));
        }
        if w != 0.0 {
            if ids.len() >= top_k {
                return Err(Error::runtime(format!(
                    "NPU router selected more than {top_k} experts (extra non-zero at expert {e})"
                )));
            }
            ids.push(e);
            weights.push(w);
        }
    }
    while ids.len() < top_k {
        ids.push(0);
        weights.push(0.0);
    }
    Ok(())
}

// Only validate the dispatch addresses. Rank, order and padding come from the NPU.
fn slot_ids(header: &[f32], experts: usize) -> Result<[usize; ROUTED]> {
    if header.len() < 16 {
        return Err(Error::runtime("short compact router output"));
    }
    let mut ids = [0; ROUTED];
    for (id, &v) in ids.iter_mut().zip(header) {
        *id = v as usize;
        if *id >= experts || *id as f32 != v {
            return Err(Error::runtime(format!("invalid compact expert index {v}")));
        }
    }
    if header[ROUTED..16].iter().any(|&v| v != 0.0) {
        return Err(Error::runtime("compact router exceeded eight slots"));
    }
    Ok(ids)
}

impl<D: Device> Ling3Npu for DeviceNpu<D> {
    fn proj(&mut self, layer: usize, p: Proj, x: &[f32], out: &mut [f32]) -> Result<()> {
        let own = self.proj.get(layer).is_some_and(|m| m.contains_key(&p));
        if p == Proj::Shared
            && let Some((l, y)) = self.shared_out.take()
            && l == layer
            && y.len() == out.len()
        {
            out.copy_from_slice(&y);
            return Ok(());
        }
        if p == Proj::Shared && !own {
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
        if self.joins(&shards) {
            self.joined(&shards, x, y)?;
        } else {
            let mut at = 0;
            for (b, n) in shards {
                self.call(b, None, x, &mut y[at..at + n])?;
                at += n;
            }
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
        if self.batch > 0 && ids.len() == self.batch {
            return self.batched_experts(layer, &t, ids, x, out);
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
        let head = self.head.clone();
        self.sharded(&head, x, logits)
    }

    fn npu_moe(&self) -> bool {
        self.combine.is_some() && !self.host_moe
    }

    fn moe(&mut self, layer: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
        let router = self
            .routers
            .get(layer)
            .copied()
            .flatten()
            .ok_or_else(|| bad(format!("layer {layer} has no NPU router graph")))?;
        let combine = self.combine.ok_or_else(|| bad("pack has no NPU combine graph"))?;
        let t = self
            .tables
            .get(layer)
            .cloned()
            .flatten()
            .ok_or_else(|| bad(format!("layer {layer} has no experts")))?;
        if self.compact {
            if self.dev.resident_route() {
                self.encode(&t.enc, x)?;
                return self.dev.run_resident_route(CompactRoute { router, table: &t, combine }, x, &self.xin, out);
            }
            // Keep individual graph boundaries observable to --trace and the file simulator.
            let h = x.len();
            let mut input = vec![0.0; (ROUTED + 1) * h + SLOT_VALUES];
            let (shared, rest) = input.split_at_mut(h);
            let (header, experts) = rest.split_at_mut(SLOT_VALUES);
            self.dev.run(router, x, header)?;
            let ids = slot_ids(header, t.rows.len())?;
            self.experts(layer, &ids, x, experts)?;
            self.proj(layer, Proj::Shared, x, shared)?;
            return self.dev.run(combine, &input, out);
        }
        self.router_out.resize(self.num_experts, 0.0);
        self.dev.run(router, x, &mut self.router_out)?;
        let mut ids = std::mem::take(&mut self.moe_ids);
        let mut weights = std::mem::take(&mut self.moe_weights);
        let parsed = active_experts(&self.router_out, self.top_k, &mut ids, &mut weights);
        if let Err(e) = parsed {
            self.moe_ids = ids;
            self.moe_weights = weights;
            return Err(e);
        }
        let shared = match self.proj.get(layer).and_then(|m| m.get(&Proj::Shared)).map(Vec::as_slice) {
            None => Some((t.graph, Some(t.shared))),
            Some([(b, _)]) if b.enc == t.enc => Some((b.graph, None)),
            Some(_) => None,
        };
        if self.slot_calls.is_none()
            && self.dev.can_moe_combine_direct()
            && let Some(shared_member) = shared
        {
            let mut members = Vec::with_capacity(ids.len() + 1);
            for &e in &ids {
                let Some(&row) = t.rows.get(e) else {
                    self.moe_ids = ids;
                    self.moe_weights = weights;
                    return Err(Error::range(format!("expert {e} out of range")));
                };
                members.push((t.graph, Some(row)));
            }
            members.push(shared_member);
            let res = self
                .encode(&t.enc, x)
                .and_then(|_| self.dev.run_moe_combine_direct(&members, &self.xin, &weights, combine, out));
            self.moe_ids = ids;
            self.moe_weights = weights;
            return res;
        }
        let h = x.len();
        let mut experts = std::mem::take(&mut self.moe_experts);
        let mut shared_buf = std::mem::take(&mut self.moe_shared);
        experts.resize(self.top_k * h, 0.0);
        shared_buf.resize(h, 0.0);
        let res = (|| -> Result<()> {
            self.experts(layer, &ids, x, &mut experts)?;
            self.proj(layer, Proj::Shared, x, &mut shared_buf)?;
            self.combine_in.clear();
            self.combine_in.extend_from_slice(&weights);
            self.combine_in.resize(COMBINE_WEIGHT_PAD, 0.0);
            self.combine_in.extend_from_slice(&experts);
            self.combine_in.extend_from_slice(&shared_buf);
            self.dev.run(combine, &self.combine_in, out)
        })();
        self.moe_ids = ids;
        self.moe_weights = weights;
        self.moe_experts = experts;
        self.moe_shared = shared_buf;
        res
    }

    fn fused_moe(&self) -> bool {
        self.has_fused_moe() && !self.host_moe
    }

    fn out_router(&mut self, layer: usize, o: &[f32], hidden: &mut [f32], normed: &mut [f32]) -> Result<()> {
        let g = self
            .out_routers
            .get(layer)
            .copied()
            .flatten()
            .ok_or_else(|| bad(format!("layer {layer} has no fused out_router graph")))?;
        let h = hidden.len();
        if normed.len() != h {
            return Err(Error::invalid("out_router: hidden and normed lengths disagree"));
        }
        self.out_router_in.clear();
        self.out_router_in.extend_from_slice(o);
        self.out_router_in.extend_from_slice(hidden);
        self.out_router_out.resize(self.num_experts + 2 * h, 0.0);
        self.dev.run(g, &self.out_router_in, &mut self.out_router_out)?;
        let mut ids = std::mem::take(&mut self.moe_ids);
        let mut weights = std::mem::take(&mut self.moe_weights);
        let parsed = active_experts(&self.out_router_out[..self.num_experts], self.top_k, &mut ids, &mut weights);
        self.moe_ids = ids;
        self.moe_weights = weights;
        parsed?;
        normed.copy_from_slice(&self.out_router_out[self.num_experts..self.num_experts + h]);
        hidden.copy_from_slice(&self.out_router_out[self.num_experts + h..self.num_experts + 2 * h]);
        self.fused_route_layer = Some(layer);
        Ok(())
    }

    fn moe_combine_next(&mut self, layer: usize, normed: &[f32], hidden: &mut [f32], next_out: &mut [f32]) -> Result<()> {
        if self.fused_route_layer.take() != Some(layer) {
            return Err(Error::runtime(format!("moe_combine_next called for layer {layer} without matching out_router")));
        }
        let combine_next = self
            .combine_nexts
            .get(layer)
            .copied()
            .flatten()
            .ok_or_else(|| bad(format!("layer {layer} has no fused combine_next graph")))?;
        let t = self
            .tables
            .get(layer)
            .cloned()
            .flatten()
            .ok_or_else(|| bad(format!("layer {layer} has no experts")))?;
        let h = hidden.len();
        let ids = std::mem::take(&mut self.moe_ids);
        let weights = std::mem::take(&mut self.moe_weights);
        let shared = match self.proj.get(layer).and_then(|m| m.get(&Proj::Shared)).map(Vec::as_slice) {
            None => Some((t.graph, Some(t.shared))),
            Some([(b, _)]) if b.enc == t.enc => Some((b.graph, None)),
            Some(_) => None,
        };
        self.combine_next_out.resize(h + next_out.len(), 0.0);
        let res = if self.slot_calls.is_none()
            && self.dev.can_moe_combine_next_direct(combine_next)
            && let Some(shared_member) = shared
        {
            let mut members = Vec::with_capacity(ids.len() + 1);
            let mut range_err = None;
            for &e in &ids {
                match t.rows.get(e) {
                    Some(&row) => members.push((t.graph, Some(row))),
                    None => {
                        range_err = Some(Error::range(format!("expert {e} out of range")));
                        break;
                    }
                }
            }
            if let Some(err) = range_err {
                Err(err)
            } else {
                members.push(shared_member);
                self.encode(&t.enc, normed).and_then(|_| {
                    self.dev.run_moe_combine_next_direct(
                        &members,
                        &self.xin,
                        &weights,
                        hidden,
                        combine_next,
                        &mut self.combine_next_out,
                    )
                })
            }
        } else {
            let mut experts = std::mem::take(&mut self.moe_experts);
            let mut shared_buf = std::mem::take(&mut self.moe_shared);
            experts.resize(self.top_k * h, 0.0);
            shared_buf.resize(h, 0.0);
            let r = (|| -> Result<()> {
                self.experts(layer, &ids, normed, &mut experts)?;
                self.proj(layer, Proj::Shared, normed, &mut shared_buf)?;
                self.combine_in.clear();
                self.combine_in.extend_from_slice(&weights);
                self.combine_in.resize(COMBINE_WEIGHT_PAD, 0.0);
                self.combine_in.extend_from_slice(hidden);
                self.combine_in.extend_from_slice(&experts);
                self.combine_in.extend_from_slice(&shared_buf);
                self.dev.run(combine_next, &self.combine_in, &mut self.combine_next_out)
            })();
            self.moe_experts = experts;
            self.moe_shared = shared_buf;
            r
        };
        self.moe_ids = ids;
        self.moe_weights = weights;
        res?;
        hidden.copy_from_slice(&self.combine_next_out[..h]);
        next_out.copy_from_slice(&self.combine_next_out[h..h + next_out.len()]);
        Ok(())
    }

    fn fused_head_rows(&self) -> usize {
        self.fused_head_rows
    }

    fn head_tail(&mut self, x: &[f32], skip_rows: usize, logits: &mut [f32]) -> Result<()> {
        if skip_rows == 0 {
            return self.head(x, logits);
        }
        if self.head.first().is_none_or(|&(_, r)| r != skip_rows) {
            return Err(Error::invalid(format!("head_tail: skip_rows {skip_rows} does not match head[0]")));
        }
        let tail = self.head[1..].to_vec();
        self.sharded(&tail, x, &mut logits[skip_rows..])
    }

    fn npu_embed(&self) -> bool {
        self.embed.is_some()
    }

    fn embed(&mut self, id: usize, out: &mut [f32]) -> Result<()> {
        let Some((g, base, row_bytes)) = self.embed else {
            return Err(bad("pack has no NPU embed graph"));
        };
        if id >= self.vocab_size || out.len() != self.hidden_size {
            return Err(Error::range(format!("embed token {id} or output len {} out of range", out.len())));
        }
        let row = base + id as u64 * row_bytes;
        let dummy = [0.0f32; EMBED_DUMMY_IN];
        self.dev.run_rebound(g, row, &dummy, out)
    }

    fn npu_norm(&self) -> bool {
        self.rmsnorm.is_some()
    }

    fn rmsnorm(&mut self, x: &[f32], gamma: &[f32], out: &mut [f32]) -> Result<()> {
        let Some(g) = self.rmsnorm else {
            return Err(bad("pack has no NPU rmsnorm graph"));
        };
        if x.len() != self.hidden_size || gamma.len() != self.hidden_size || out.len() != self.hidden_size {
            return Err(Error::invalid("rmsnorm: operand length disagrees with hidden_size"));
        }
        self.aux_in.clear();
        self.aux_in.extend_from_slice(x);
        self.aux_in.extend_from_slice(gamma);
        self.dev.run(g, &self.aux_in, out)
    }

    fn npu_residual(&self) -> bool {
        self.residual_add.is_some()
    }

    fn residual_add(&mut self, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<()> {
        let Some(g) = self.residual_add else {
            return Err(bad("pack has no NPU residual_add graph"));
        };
        if a.len() != self.hidden_size || b.len() != self.hidden_size || out.len() != self.hidden_size {
            return Err(Error::invalid("residual_add: operand length disagrees with hidden_size"));
        }
        self.aux_in.clear();
        self.aux_in.extend_from_slice(a);
        self.aux_in.extend_from_slice(b);
        self.dev.run(g, &self.aux_in, out)
    }

    fn npu_argmax(&self) -> bool {
        self.argmax.is_some()
    }

    fn argmax(&mut self, logits: &[f32]) -> Result<u32> {
        let Some((g, in_vals)) = self.argmax else {
            return Err(bad("pack has no NPU argmax graph"));
        };
        if logits.len() != self.vocab_size {
            return Err(Error::invalid(format!(
                "argmax: logits len {} disagrees with vocab {}",
                logits.len(),
                self.vocab_size
            )));
        }
        self.aux_in.clear();
        self.aux_in.extend_from_slice(logits);
        self.aux_in.resize(in_vals, 0.0);
        self.aux_out.resize(ARGMAX_OUT, 0.0);
        self.dev.run(g, &self.aux_in, &mut self.aux_out)?;
        let (chunk_f, local_f) = (self.aux_out[1], self.aux_out[2]);
        if !chunk_f.is_finite() || !local_f.is_finite() || chunk_f < 0.0 || local_f < 0.0 {
            return Err(Error::runtime(format!("NPU argmax returned invalid indices ({chunk_f}, {local_f})")));
        }
        let id = ((chunk_f as u32) << ARGMAX_CHUNK_SHIFT) | (local_f as u32);
        if (id as usize) >= self.vocab_size {
            return Err(Error::runtime(format!("NPU argmax returned token {id} outside vocab {}", self.vocab_size)));
        }
        Ok(id)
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

/// What a grouped call needs to know of a graph.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shape {
    input: u64,
    output: u64,
    arena: u64,
    /// One FP32 row in and one out, each from byte 0 and wide enough: arena calls copy raw rows.
    plain: bool,
}

impl Shape {
    /// `g` as a graph that takes `ins` values and gives `outs`.
    fn of(g: &dx_rt::Model, (ins, outs): (usize, usize)) -> Self {
        let (input, output, arena) = (g.input_bytes.into(), g.output_bytes.into(), g.output_arena.into());
        Self { input, output, arena, plain: one_row(&g.inputs, input, ins) && one_row(&g.outputs, output, outs) }
    }
}

/// Whether the tensors are a single FP32 row of at least `values` from byte 0. Padding behind them does no harm.
fn one_row(t: &[dx_rt::Tensor], bytes: u64, values: usize) -> bool {
    let [t] = t else { return false };
    t.dtype == dx_rt::DType::F32
        && (t.batch, t.rows, t.offset) == (1, 1, 0)
        && !t.blocked
        && t.channels >= values
        && t.logical_bytes() as u64 <= bytes
}

/// Which calls run as groups, and the arena bytes of the largest of each kind: the shared input, then every member's
/// output, up to a 4 KiB boundary. 0 members and 0 bytes: that kind runs call by call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct GroupRoom {
    experts: u64,
    routed: usize,
    /// A shared expert joins the routed ones.
    joined: bool,
    head: u64,
    shards: usize,
}

impl GroupRoom {
    /// `layers`: each layer's expert graph and the graphs of a shared expert of its own.
    fn new(layers: &[(Option<Shape>, Vec<Shape>)], top_k: usize, head: &[Shape], same_input: bool) -> Result<Self> {
        let mut room = Self::default();
        let mut layout = None;
        // As [`DeviceNpu::experts`] decides it.
        for (li, (e, own)) in layers.iter().enumerate().filter(|_| (2..dx_rt::MAX_BATCH).contains(&top_k)) {
            let Some(e) = e else { continue };
            // The shared expert of the table, or one graph of its own; in several graphs it never joins.
            let (shared, own) = match &own[..] {
                [] => (e.arena, None),
                [g] => (g.arena, Some(g)),
                _ => (0, None),
            };
            // All layers' experts share one place, which must hold outputs of one layout (see [`Written`]).
            let same = *layout.get_or_insert(*e) == *e;
            if !same || !e.plain || own.is_some_and(|g| !g.plain) {
                return Err(bad(format!(
                    "layer {li}: batched calls need plain FP32 experts of one layout in every layer"
                )));
            }
            room.experts = room.experts.max((e.input + top_k as u64 * e.arena + shared).next_multiple_of(ALIGN));
            room.joined |= shared > 0;
            room.routed = top_k;
        }
        if same_input && (2..=dx_rt::MAX_BATCH).contains(&head.len()) {
            if !head.iter().all(|g| g.plain) {
                return Err(bad("batched calls need plain FP32 head shards"));
            }
            room.head = (head[0].input + head.iter().map(|g| g.arena).sum::<u64>()).next_multiple_of(ALIGN);
            room.shards = head.len();
        }
        Ok(room)
    }

    fn largest(&self) -> u64 {
        self.experts.max(self.head)
    }

    /// Graphs in the largest group: the routed experts with a shared one, or the head's shards.
    fn members(&self) -> usize {
        self.shards.max(self.routed + usize::from(self.joined))
    }

    /// The head reads through the last shard's output, leaving its scratch on device.
    /// A fused final layer can already have produced the first shard.
    fn head_transfers(&self, head: &[Shape], fused: bool) -> Result<Vec<(u32, u32)>> {
        if self.shards == 0 {
            return Ok(Vec::new());
        }
        let (last, rest) = head.split_last().unwrap();
        let mut transfers = Vec::new();
        for skip in 0..=usize::from(fused && self.shards > 2) {
            let back = rest[skip..].iter().map(|g| g.arena).sum::<u64>() + last.output;
            transfers.push((head[skip].input as u32, u32::try_from(back).map_err(|_| bad("head batch too large"))?));
        }
        Ok(transfers)
    }
}

/// Which calls [`open_with`] runs side by side. Everything is off by default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Groups {
    /// A layer's routed experts with its shared expert, and the head's shards.
    pub batch: bool,
    /// The expert groups keep their outputs next to each other, so that no scratch is copied back. Needs `batch`.
    pub packed: bool,
    /// A projection in one group with its split-off rows, packed the same way.
    pub tails: bool,
}

/// Command lists for packed groups, collected before the session exists.
struct Lists<'a> {
    files: &'a [PathBuf],
    models: &'a [dx_rt::Model],
    /// `(graph, place in the group, size of the group)`, and the list's offset in `bytes`.
    at: HashMap<(usize, usize, usize), (usize, u64)>,
    bytes: Vec<u8>,
    groups: usize,
}

impl Lists<'_> {
    /// Build packed command lists for `graphs` whose inputs start at `inputs`; returns `(room, lists)`.
    fn build(&self, graphs: &[usize], inputs: &[u64], sent: u64) -> Result<(u64, Vec<Vec<u8>>)> {
        let members: Vec<_> = graphs.iter().zip(inputs).map(|(&g, &i)| (&self.models[g], i)).collect();
        let places = dx_rt::packed_places(&members);
        let mut made = Vec::with_capacity(graphs.len());
        let mut own = (usize::MAX, Vec::new());
        for (&g, &place) in graphs.iter().zip(&places) {
            let m = &self.models[g];
            if own.0 != g {
                let mut list = vec![0; m.rmap.size as usize];
                dxnn::Container::open(self.files[g].as_path())
                    .and_then(|mut f| {
                        // Sets where the payload begins.
                        dxnn::parse(&mut f)?;
                        f.read(m.rmap, &mut list)
                    })
                    .map_err(bad)?;
                own = (g, list);
            }
            let list = dx_rt::packed_commands(&own.1, m, place)
                .map_err(|e| bad(format!("{}: {}", self.files[g].display(), e.message)))?;
            made.push((list, place.output));
        }
        let room = members.iter().map(|(m, _)| u64::from(m.output_arena)).sum();
        dx_rt::check_packed(&made.iter().map(|(l, at)| (&l[..], *at)).collect::<Vec<_>>(), sent, room)?;
        Ok((room, made.into_iter().map(|(l, _)| l).collect()))
    }

    /// Store `built` command lists into `self.bytes`, returning `(group, offset)` for each member.
    fn store(&mut self, built: &[Vec<u8>]) -> Vec<(usize, u64)> {
        let group = self.groups;
        self.groups += 1;
        let mut offsets = Vec::with_capacity(built.len());
        for list in built {
            offsets.push((group, self.bytes.len() as u64));
            self.bytes.extend_from_slice(list);
            self.bytes.resize(self.bytes.len().next_multiple_of(64), 0);
        }
        offsets
    }

    /// Add a group of `graphs` whose inputs start at `inputs`; returns its arena bytes behind its `sent` input bytes.
    fn add(&mut self, graphs: &[usize], inputs: &[u64], sent: u64) -> Result<u64> {
        let (room, built) = self.build(graphs, inputs, sent)?;
        let offsets = self.store(&built);
        for (j, (&g, entry)) in graphs.iter().zip(offsets).enumerate() {
            self.at.insert((g, j, graphs.len()), entry);
        }
        Ok(room)
    }
}

/// The packed groups of `m`, as [`open_with`] runs them.
#[derive(Default)]
struct PackedGroups {
    lists: HashMap<(usize, usize, usize), (usize, u64)>,
    combine_lists: HashMap<(usize, usize, usize), (usize, u64)>,
    fused_combine_lists: HashMap<(usize, usize, usize), (usize, u64)>,
    bytes: Vec<u8>,
    /// Each joined projection's first graph, and which of `places` its group takes.
    joined: Vec<(usize, usize)>,
    /// Arena bytes of every place: one for each layout of outputs (see [`Written`]).
    places: Vec<u64>,
    /// Arena bytes of an expert group.
    experts: u64,
    /// `(expert_input_bytes, experts_room)` when every MoE layer can feed combine directly in device memory.
    combine_direct: Option<(u64, u64)>,
    /// `(expert_input_bytes, experts_room)` when every MoE layer can feed `combine_next` directly in device memory.
    fused_combine_direct: Option<(u64, u64)>,
    /// Window bytes of the largest joined group.
    window: u64,
}

/// The groups `groups` asks for; `routed` is how many routed experts a group has (0: none runs).
fn packed_groups(
    m: &Manifest,
    models: &[dx_rt::Model],
    cfg: &Config,
    routed: usize,
    groups: Groups,
    want_combine_direct: bool,
    want_fused_combine_direct: bool,
) -> Result<PackedGroups> {
    let files = m.graphs();
    let mut lists = Lists { files: &files, models, at: HashMap::new(), bytes: Vec::new(), groups: 0 };
    let mut out = PackedGroups::default();
    let (mut layouts, mut expert_layout) = (Vec::new(), None);
    let mut combine_lists = HashMap::new();
    let mut combine_ok = want_combine_direct;
    let mut combine_in_bytes: Option<u64> = None;
    let mut combine_room = 0u64;
    let mut fused_combine_lists = HashMap::new();
    let mut fused_combine_ok = want_fused_combine_direct;
    let mut fused_combine_in_bytes: Option<u64> = None;
    let mut fused_combine_room = 0u64;
    let mut any_moe = false;
    // Session indices, counted as [`DeviceNpu::new`] does: one file may serve several layers.
    let mut next = 0;
    for (li, l) in m.layers.iter().enumerate() {
        let mut shared = Vec::new();
        for (p, gs) in &l.proj {
            let first = next;
            next += gs.len();
            if *p == Proj::Shared {
                shared.extend(gs.iter().enumerate().map(|(j, g)| (first + j, g)));
            }
            if !groups.tails || gs.len() != 2 {
                continue;
            }
            let two = [&models[first], &models[first + 1]];
            let row = |g: &dx_rt::Model| {
                Shape::of(g, (p.widths_for(cfg, cfg.mixer(li)).0, g.output_bytes as usize / 4)).plain
            };
            if !gs.iter().all(|g| matches!(g.input, Input::Plus { .. })) || !two.iter().all(|g| row(g)) {
                continue;
            }
            let sent = u64::from(two[0].input_bytes) + u64::from(two[1].input_bytes);
            let room = sent + lists.add(&[first, first + 1], &[0, two[0].input_bytes.into()], sent)?;
            let layout = (sent, two[0].output_bytes, two[1].output_bytes, room);
            let place = layouts.iter().position(|&l| l == layout).unwrap_or_else(|| {
                layouts.push(layout);
                out.places.push(room.next_multiple_of(ALIGN));
                layouts.len() - 1
            });
            let back = two.iter().map(|g| u64::from(g.output_bytes).next_multiple_of(64)).sum::<u64>();
            out.window = out.window.max(sent + back);
            out.joined.push((first, place));
        }
        next += usize::from(l.router.is_some());
        next += usize::from(l.out_router.is_some());
        let Some(e) = &l.experts else {
            next += usize::from(l.combine_next.is_some());
            continue;
        };
        any_moe = true;
        let expert = next;
        next += 1 + usize::from(e.slots.is_some());
        next += usize::from(l.combine_next.is_some());
        if m.compact {
            if groups.packed {
                if routed != ROUTED || !shared.is_empty() || l.router.is_none() || l.out_router.is_some() {
                    return Err(bad("compact router needs eight batched table rows"));
                }
                let router = expert - 1;
                let h = (4 * cfg.hidden_size) as u64;
                let header = 4 * SLOT_VALUES as u64;
                let cm = &models[models.len() - m.aux_graph_count() - m.head.len() - 1];
                if models[router].input_bytes as u64 != h
                    || models[router].output_bytes as u64 != header
                    || models[expert].input_bytes as u64 != 2 * h
                    || models[expert].output_bytes as u64 != h
                    || cm.input_bytes as u64 != 9 * h + header
                    || cm.output_bytes as u64 != h
                {
                    return Err(bad("compact MoE graph dimensions do not match"));
                }
                let first = 3 * h + lists.add(&[expert, router], &[h, 0], 3 * h)?;
                let sent = 3 * h + header;
                let second = h + sent + lists.add(&[expert; ROUTED], &[0; ROUTED], sent)?;
                let last = 3 * h + u64::from(cm.input_bytes) + u64::from(cm.output_arena);
                out.experts = out.experts.max(first.max(second).max(last).next_multiple_of(ALIGN));
                out.window = out.window.max(u64::from(cm.input_bytes) + h);
            }
            continue;
        }
        let pack_for_batch = groups.packed && routed > 0;
        let pack_for_combine = combine_ok;
        let pack_for_fused = fused_combine_ok;
        if !pack_for_batch && !pack_for_combine && !pack_for_fused {
            continue;
        }
        let k_experts = if pack_for_batch { routed } else { cfg.num_experts_per_tok };
        let mut graphs = vec![expert; k_experts];
        // As [`DeviceNpu::batched_experts`] adds the shared one: from the table, or a graph on the same planes.
        let shared_joined = match shared[..] {
            [] => {
                graphs.push(expert);
                true
            }
            [(at, g)] if g.input == (Input::TwoPlane { inv_x: e.inv_x, k: e.k }) => {
                graphs.push(at);
                true
            }
            _ => false,
        };
        let h_bytes = (4 * cfg.hidden_size) as u32;
        let sent_in = u64::from(models[expert].input_bytes);
        if pack_for_batch {
            // All layers' groups share one place, which must hold outputs of one layout (see [`Written`]).
            let layout: Vec<_> = graphs.iter().map(|&g| (models[g].output_bytes, models[g].output_arena)).collect();
            if *expert_layout.get_or_insert_with(|| layout.clone()) != layout {
                return Err(bad(format!(
                    "layer {li}: packed groups need the same experts and shared expert in every layer"
                )));
            }
            let (room, built) = lists.build(&graphs, &vec![0; graphs.len()], sent_in)?;
            let offsets = lists.store(&built);
            for (j, (&g, &entry)) in graphs.iter().zip(&offsets).enumerate() {
                lists.at.insert((g, j, graphs.len()), entry);
            }
            out.experts = out.experts.max((sent_in + room).next_multiple_of(ALIGN));
            if pack_for_combine {
                let same_in = *combine_in_bytes.get_or_insert(sent_in) == sent_in;
                let direct_ok = shared_joined
                    && k_experts == cfg.num_experts_per_tok
                    && same_in
                    && graphs.iter().all(|&g| {
                        models[g].input_bytes == models[expert].input_bytes && models[g].output_bytes == h_bytes
                    });
                if direct_ok {
                    let sent = sent_in + 4 * COMBINE_WEIGHT_PAD as u64;
                    match lists.build(&graphs, &vec![0; graphs.len()], sent) {
                        Ok((c_room, c_built)) => {
                            let c_offsets = lists.store(&c_built);
                            for (j, (&g, &entry)) in graphs.iter().zip(&c_offsets).enumerate() {
                                combine_lists.insert((g, j, graphs.len()), entry);
                            }
                            combine_room = combine_room.max(c_room);
                        }
                        Err(_) => combine_ok = false,
                    }
                } else {
                    combine_ok = false;
                }
            }
        } else if pack_for_combine {
            let same_in = *combine_in_bytes.get_or_insert(sent_in) == sent_in;
            let direct_ok = shared_joined
                && same_in
                && graphs.iter().all(|&g| {
                    models[g].input_bytes == models[expert].input_bytes && models[g].output_bytes == h_bytes
                });
            if direct_ok {
                let sent = sent_in + 4 * COMBINE_WEIGHT_PAD as u64;
                match lists.build(&graphs, &vec![0; graphs.len()], sent) {
                    Ok((room, built)) => {
                        let offsets = lists.store(&built);
                        for (j, (&g, &entry)) in graphs.iter().zip(&offsets).enumerate() {
                            combine_lists.insert((g, j, graphs.len()), entry);
                        }
                        combine_room = combine_room.max(room);
                    }
                    Err(_) => combine_ok = false,
                }
            } else {
                combine_ok = false;
            }
        }
        if pack_for_fused {
            let same_in = *fused_combine_in_bytes.get_or_insert(sent_in) == sent_in;
            let direct_ok = shared_joined
                && k_experts == cfg.num_experts_per_tok
                && same_in
                && graphs.iter().all(|&g| {
                    models[g].input_bytes == models[expert].input_bytes && models[g].output_bytes == h_bytes
                });
            if direct_ok {
                let sent_fused = sent_in + 4 * COMBINE_WEIGHT_PAD as u64 + u64::from(h_bytes);
                match lists.build(&graphs, &vec![0; graphs.len()], sent_fused) {
                    Ok((room, built)) => {
                        let offsets = lists.store(&built);
                        for (j, (&g, &entry)) in graphs.iter().zip(&offsets).enumerate() {
                            fused_combine_lists.insert((g, j, graphs.len()), entry);
                        }
                        fused_combine_room = fused_combine_room.max(room);
                    }
                    Err(_) => fused_combine_ok = false,
                }
            } else {
                fused_combine_ok = false;
            }
        }
    }
    if combine_ok && any_moe && let Some(in_bytes) = combine_in_bytes {
        out.combine_lists = combine_lists;
        out.combine_direct = Some((in_bytes, combine_room));
    }
    if fused_combine_ok && any_moe && let Some(in_bytes) = fused_combine_in_bytes {
        out.fused_combine_lists = fused_combine_lists;
        out.fused_combine_direct = Some((in_bytes, fused_combine_room));
    }
    (out.lists, out.bytes) = (lists.at, lists.bytes);
    Ok(out)
}

/// Write the command lists of `m`'s packed groups to `out`, for checks without a device: `gGGG-JofN.cmd` is what
/// graph `GGG` runs at place `J` of a group of `N`. Returns how many there are.
pub fn write_packed_lists(manifest: &Path, out: &Path) -> Result<usize> {
    let m = Manifest::load(manifest)?.without_slots();
    let cfg = Config::load(&m.checkpoint)?.truncated(m.layers.len())?;
    let plan = dx_rt::SessionPlan::open(&m.graphs())?;
    let all = Groups { batch: true, packed: true, tails: true };
    // As many routed experts as [`GroupRoom::new`] lets into a group.
    let routed = Some(cfg.num_experts_per_tok).filter(|n| (2..dx_rt::MAX_BATCH).contains(n)).unwrap_or(0);
    let g = packed_groups(&m, plan.models(), &cfg, routed, all, false, false)?;
    for (&(graph, j, n), &(_, at)) in &g.lists {
        let len = dx_rt::COMMAND_BYTES as usize * plan.models()[graph].commands as usize;
        let path = out.join(format!("g{graph:03}-{j}of{n}.cmd"));
        std::fs::write(&path, &g.bytes[at as usize..][..len])
            .map_err(|e| Error::system(&path.display().to_string(), &e))?;
    }
    Ok(g.lists.len())
}

fn small_window(need: u64, have: u64) -> Error {
    bad(format!("batched calls need an execution window of {need} bytes, and these graphs get {have}"))
}

/// Open a pack on the device: host weights from the manifest's checkpoint, every graph in one
/// session, the expert tables in its arena, then the rebound calls' I/O and, with `slot_calls`,
/// the carrier and slot-call regions. `verify` reads every expert table back from the device after the
/// upload and refuses a difference (see the module docs; keep `slot_calls` off until the
/// stale-command canary has passed on silicon). `batch` runs calls that share an input side by side
/// (a layer's experts, the head's shards); it takes room for those calls' outputs, which [`memory`] does not count.
pub fn open(
    manifest: &Path,
    spin_us: u32,
    slot_calls: bool,
    verify: bool,
    batch: bool,
) -> Result<(Config, HostWeights, DeviceNpu<SessionDevice>)> {
    open_with(manifest, spin_us, slot_calls, verify, Groups { batch, ..Groups::default() })
}

/// [`open`] with a choice of groups. The packed ones run changed copies of the graphs' command lists, which take
/// arena room that [`memory`] does not count (about 6.9 MB for Ling-3.0-tiny).
pub fn open_with(
    manifest: &Path,
    spin_us: u32,
    slot_calls: bool,
    verify: bool,
    groups: Groups,
) -> Result<(Config, HostWeights, DeviceNpu<SessionDevice>)> {
    let batch = groups.batch;
    if slot_calls && groups != Groups::default() {
        return Err(bad("slot calls and batched calls exclude each other"));
    }
    if groups.packed && !batch {
        return Err(bad("packed expert groups need batched calls"));
    }
    let m = Manifest::load(manifest)?;
    if m.compact && slot_calls {
        return Err(bad("compact routing cannot use slot calls"));
    }
    let m = if slot_calls { m } else { m.without_slots() };
    let (cfg, w) = load_host_layers(&m.checkpoint, Some(m.layers.len()))?;
    m.check(&cfg)?;
    for g in m.graphs() {
        if !g.exists() {
            return Err(bad(format!("{} is missing", g.display())));
        }
    }
    crate::check_graphs(m.graphs())?;
    let mut plan = dx_rt::SessionPlan::open(&m.graphs())?;
    let widest = plan.models().iter().map(|g| u64::from(g.input_bytes) + u64::from(g.output_arena)).max().unwrap_or(0);
    let widest = widest.next_multiple_of(ALIGN);
    let layout = arena_tables(&m)?;
    // A batch keeps its members' outputs one after another behind the shared input.
    let layout_io = layout.io;
    let mut end = layout_io + widest;
    let mut head_io = 0;
    let mut head_transfers = Vec::new();
    let mut room = GroupRoom::default();
    let (files, models) = (m.graphs(), plan.models());
    // Two planes in, one row out.
    let widths = (2 * cfg.hidden_size, cfg.hidden_size);
    let shape = |path: &PathBuf| files.iter().position(|f| f == path).map(|i| Shape::of(&models[i], widths));
    for (li, e) in m.layers.iter().enumerate().filter_map(|(li, l)| Some((li, l.experts.as_ref()?))) {
        if !shape(&e.graph).is_some_and(|g| g.plain) {
            return Err(bad(format!("layer {li}: the expert graph must take and give one FP32 row from byte 0")));
        }
    }
    let aux_count = m.aux_graph_count();
    let head_start = models.len() - aux_count - m.head.len();
    if batch {
        let layers: Vec<_> = m
            .layers
            .iter()
            .map(|l| {
                let own = l.proj.iter().filter(|(p, _)| *p == Proj::Shared).flat_map(|(_, gs)| gs);
                let own: Vec<Shape> = own.filter_map(|g| shape(&g.graph)).collect();
                (l.experts.as_ref().and_then(|e| shape(&e.graph)), own)
            })
            .collect();
        let same_input = m.head.windows(2).all(|w| w[0].input == w[1].input);
        // A shard's rows are counted from its output bytes, so all of them must be values.
        let shard = |g: &dx_rt::Model| Shape::of(g, (cfg.hidden_size, g.output_bytes as usize / 4));
        let head: Vec<Shape> = models[head_start..head_start + m.head.len()].iter().map(shard).collect();
        room = GroupRoom::new(&layers, cfg.num_experts_per_tok, &head, same_input)?;
        head_transfers = room.head_transfers(&head, m.layers.last().is_some_and(|l| l.combine_next.is_some()))?;
        head_io = layout_io + widest.max(room.experts);
        end = head_io + room.head;
    }
    let combine_graph = m.combine.as_ref().map(|_| head_start - 1);
    let combine_top_k = cfg.num_experts_per_tok;
    let combine_in_vals = COMBINE_WEIGHT_PAD + (combine_top_k + 1) * cfg.hidden_size;
    let want_combine_direct = !slot_calls
        && combine_graph.is_some_and(|cg| {
            let cm = &models[cg];
            (2..dx_rt::MAX_BATCH).contains(&combine_top_k)
                && (4 * cfg.hidden_size).is_multiple_of(64)
                && cm.input_bytes as usize == 4 * combine_in_vals
                && cm.output_bytes as usize >= 4 * cfg.hidden_size
                && Shape::of(cm, (combine_in_vals, cfg.hidden_size)).plain
        });
    // Collect per-layer fused combine_next graph indices in exact Manifest::graphs() order.
    let mut fused_combine_graphs = Vec::new();
    {
        let mut idx = 0usize;
        for l in &m.layers {
            idx += l.proj.iter().map(|(_, gs)| gs.len()).sum::<usize>();
            idx += usize::from(l.router.is_some());
            idx += usize::from(l.out_router.is_some());
            if let Some(e) = &l.experts {
                idx += 1 + usize::from(e.slots.is_some());
            }
            if l.combine_next.is_some() {
                fused_combine_graphs.push(idx);
                idx += 1;
            }
        }
    }
    let fused_combine_in_vals = COMBINE_WEIGHT_PAD + cfg.hidden_size + (combine_top_k + 1) * cfg.hidden_size;
    let want_fused_combine_direct = !slot_calls
        && !fused_combine_graphs.is_empty()
        && (2..dx_rt::MAX_BATCH).contains(&combine_top_k)
        && (4 * cfg.hidden_size).is_multiple_of(64)
        && fused_combine_graphs.iter().all(|&cg| {
            let cm = &models[cg];
            cm.input_bytes as usize == 4 * fused_combine_in_vals
                && cm.output_bytes as usize >= 4 * cfg.hidden_size
                && Shape::of(cm, (fused_combine_in_vals, cm.output_bytes as usize / 4)).plain
        });
    let packed = packed_groups(&m, models, &cfg, room.routed, groups, want_combine_direct, want_fused_combine_direct)?;
    let packed_io = end;
    end += packed.experts;
    let places: Vec<u64> = packed.places.iter().map(|&bytes| (end, end += bytes).0).collect();
    let joined = packed.joined.iter().map(|&(first, place)| (first, places[place])).collect::<HashMap<_, _>>();
    let (combine_direct_plan, combine_window) = match (combine_graph, packed.combine_direct) {
        (Some(cg), Some((expert_in, experts_room))) => {
            let cm = &models[cg];
            let expert_io = end;
            let combine_io = expert_io + expert_in;
            let weight_pad = 4 * COMBINE_WEIGHT_PAD as u64;
            let combine_extent = u64::from(cm.input_bytes) + u64::from(cm.output_arena);
            let region = (expert_in + weight_pad + experts_room).max(expert_in + combine_extent).next_multiple_of(ALIGN);
            end += region;
            let win = (expert_in + weight_pad).max(u64::from(cm.input_bytes) + u64::from(cm.output_bytes));
            (Some((expert_io, combine_io, cg)), win)
        }
        _ => (None, 0),
    };
    let (fused_combine_direct_plan, fused_combine_window) = match packed.fused_combine_direct {
        Some((expert_in, experts_room)) if !fused_combine_graphs.is_empty() => {
            let pad_and_h1 = 4 * (COMBINE_WEIGHT_PAD + cfg.hidden_size) as u64;
            // Allocate one arena place per distinct combine_next output size so Written::check sees
            // one consistent layout at every arena offset (at most 3 places: KDA, MLA, Head0).
            let mut by_out: HashMap<(u32, u32), (u64, u64)> = HashMap::new();
            let mut map: HashMap<usize, (u64, u64)> = HashMap::new();
            let mut win = expert_in + pad_and_h1;
            for &cg in &fused_combine_graphs {
                let cm = &models[cg];
                let &mut (expert_io, combine_io) = by_out.entry((cm.output_bytes, cm.output_arena)).or_insert_with(|| {
                    let expert_io = end;
                    let combine_io = expert_io + expert_in;
                    let combine_extent = u64::from(cm.input_bytes) + u64::from(cm.output_arena);
                    let region = (expert_in + pad_and_h1 + experts_room)
                        .max(expert_in + combine_extent)
                        .next_multiple_of(ALIGN);
                    end += region;
                    (expert_io, combine_io)
                });
                win = win.max(u64::from(cm.input_bytes) + u64::from(cm.output_bytes));
                map.insert(cg, (expert_io, combine_io));
            }
            (map, win)
        }
        _ => (HashMap::new(), 0),
    };
    let list_base = end;
    let lists = packed.lists.into_iter().map(|(k, (group, at))| (k, (group, list_base + at))).collect();
    let combine_lists =
        packed.combine_lists.into_iter().map(|(k, (group, at))| (k, (group, list_base + at))).collect();
    let fused_combine_lists =
        packed.fused_combine_lists.into_iter().map(|(k, (group, at))| (k, (group, list_base + at))).collect();
    let mut stored = if packed.bytes.is_empty() { Vec::new() } else { vec![(list_base, packed.bytes)] };
    end += stored.iter().map(|(_, b)| (b.len() as u64).next_multiple_of(ALIGN)).sum::<u64>();
    let mut arena_files = layout.tables;
    let mut embed_base = None;
    if let Some(emb) = &m.embed {
        let row_bytes = (4 * cfg.hidden_size) as u64;
        if !row_bytes.is_multiple_of(64) {
            return Err(bad(format!("embed: row size {row_bytes} bytes is not 64-byte aligned")));
        }
        let need_bytes = cfg.vocab_size as u64 * row_bytes;
        let at = end;
        match &emb.table {
            Some(table_path) => {
                let len = std::fs::metadata(table_path)
                    .map_err(|err| Error::system(&table_path.display().to_string(), &err))?
                    .len();
                if len < need_bytes {
                    return Err(bad(format!(
                        "embed table {} is {len} bytes, need at least {need_bytes}",
                        table_path.display()
                    )));
                }
                arena_files.push((at, table_path.clone()));
                end = (at + len).next_multiple_of(ALIGN);
            }
            None => {
                let bytes: Vec<u8> =
                    w.embed.iter().flat_map(|&b| crate::kernels::bf16(b).to_le_bytes()).collect();
                debug_assert_eq!(bytes.len() as u64, need_bytes);
                stored.push((at, bytes));
                end = (at + need_bytes).next_multiple_of(ALIGN);
            }
        }
        embed_base = Some(at);
    }
    let (regions, carrier_window) = if slot_calls {
        let mut list = 0u64;
        let mut slots = None;
        let mut carrier_io = 0u64;
        for e in m.layers.iter().filter_map(|l| l.experts.as_ref()) {
            let sl = e.slots.as_ref().ok_or_else(|| bad("slot calls need a slot graph in every MoE layer"))?;
            let spec = SlotSpec::load(&sl.spec)?;
            list = list.max(spec.list_bytes() as u64);
            slots = Some(spec.slots);
            if let Some(i) = files.iter().position(|f| f == &e.graph) {
                carrier_io = carrier_io.max(u64::from(models[i].input_bytes) + u64::from(models[i].output_bytes));
            }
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
        (Some(r), carrier_io + calls as u64 * list)
    } else {
        (None, 0)
    };
    let need_window =
        room.largest().max(packed.window).max(carrier_window).max(combine_window).max(fused_combine_window);
    if need_window > 0 {
        plan = plan.with_packed_window(ALIGN + need_window);
    }
    let arena = dx_rt::Arena { bytes: end, files: arena_files, tables: stored };
    let session = plan
        .with_arena(arena)
        .with_arena_batch_io(&head_transfers)
        .with_weight_verification(verify)
        .load(dx_rt::Submission::Fast, spin_us)?;
    // The driver can fall back to a single-graph mapping. Device scratch stays in
    // the arena. Only the transfers used by the selected calls must fit the mapping.
    let r = session.residency();
    let window = (r.mapped_bytes as u64).saturating_sub(ALIGN);
    if packed.window > window || (!joined.is_empty() && r.batch_capacity < 2) {
        return Err(small_window(packed.window, window));
    }
    if slot_calls && carrier_window > window {
        return Err(small_window(carrier_window, window));
    }
    let batch_head = room.shards > 0 && head_transfers.iter().all(|&(i, o)| session.packed_arena_dma(i, o).is_some());
    // Only the nonresident expert path needs the ordinary group's readback.
    // Direct combine and compact routing use their own packed submissions below.
    let routed = if room.experts <= window { room.routed } else { 0 };
    if (r.batch_capacity as usize) < room.members() {
        return Err(bad(format!(
            "batched calls need groups of {} graphs, and this driver takes {}",
            room.members(),
            r.batch_capacity
        )));
    }
    if verify {
        session.post_load_weight_report()?.check("load")?;
    }
    let combine_direct = combine_direct_plan.filter(|_| {
        (r.mapped_bytes as u64) >= ALIGN + combine_window && (r.batch_capacity as usize) >= combine_top_k + 1
    });
    let fused_combine_direct = if (r.mapped_bytes as u64) >= ALIGN + fused_combine_window
        && (r.batch_capacity as usize) >= combine_top_k + 1
    {
        fused_combine_direct_plan
    } else {
        HashMap::new()
    };
    let mut tables: Vec<u64> = layout.bases.iter().flatten().copied().collect();
    if let Some(eb) = embed_base {
        tables.push(eb);
    }
    let dev = SessionDevice {
        session,
        io: layout.io,
        trace: None,
        profile: None,
        tables,
        input: Vec::new(),
        output: Vec::new(),
        head_io,
        written: Written::default(),
        lists,
        combine_lists,
        combine_direct,
        fused_combine_lists,
        fused_combine_direct,
        packed_io,
        joined,
    };
    let mut npu = DeviceNpu::new_with_embed(&m, &cfg, dev, &layout.bases, embed_base)?;
    npu.set_batch(routed, batch_head);
    if regions.is_some() {
        npu.enable_slot_calls(regions, cfg.num_experts_per_tok)?;
    }
    Ok((cfg, w, npu))
}

/// Check the manifest and every graph as [`open`] does, then give the device bytes `m` needs
/// without slot calls: `(graphs with their weights and I/O, arena)`. Reads the checkpoint's config,
/// the graph files and the tables' sizes; no device is opened.
pub fn memory(m: &Manifest) -> Result<(u64, u64)> {
    let m = m.clone().without_slots();
    let cfg = Config::load(&m.checkpoint)?.truncated(m.layers.len())?;
    m.check(&cfg)?;
    crate::check_graphs(m.graphs())?;
    let plan = dx_rt::SessionPlan::open(&m.graphs())?;
    let graphs = plan.memory_for(dx_rt::Submission::Fast, &[], None)?.device_bytes();
    let widest = plan.models().iter().map(|g| u64::from(g.input_bytes) + u64::from(g.output_arena)).max().unwrap_or(0);
    let mut at = 0u64;
    for e in m.layers.iter().filter_map(|l| l.experts.as_ref()) {
        let len = std::fs::metadata(&e.table).map_err(|err| Error::system(&e.table.display().to_string(), &err))?.len();
        at = (at + len).next_multiple_of(ALIGN);
    }
    if let Some(emb) = &m.embed {
        let len = match &emb.table {
            Some(path) => std::fs::metadata(path).map_err(|err| Error::system(&path.display().to_string(), &err))?.len(),
            None => (cfg.vocab_size as u64) * (4 * cfg.hidden_size as u64),
        };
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

    #[test]
    fn compact_dispatch_rejects_invalid_rows() {
        let mut header = [0.0; 16];
        assert_eq!(slot_ids(&header, 128).unwrap(), [0; ROUTED]);
        header[..ROUTED].copy_from_slice(&[0., 1., 2., 3., 4., 5., 6., 127.]);
        assert_eq!(slot_ids(&header, 128).unwrap(), [0, 1, 2, 3, 4, 5, 6, 127]);
        assert!(slot_ids(&header[..8], 128).is_err());
        header[8] = 1.;
        assert!(slot_ids(&header, 128).is_err());
        header[8] = 0.;
        for bad in [f32::NAN, -1., 128., 0.5] {
            header[0] = bad;
            assert!(slot_ids(&header, 128).is_err());
        }
    }

    fn values(seed: u32, n: usize, scale: f32, offset: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 8_388_608.0 - 1.0) * scale + offset
            })
            .collect()
    }

    /// A projection (`[n][k]`), a SwiGLU, an NPU router, an NPU combine, or a fused Cut (1)/(2) graph in plain FP32.
    #[derive(Clone, Debug)]
    enum Op {
        Lin { k: usize, w: Vec<f32> },
        Glu { d: usize, f: usize, gu: Vec<f32>, down: Vec<f32> },
        Router { gate: Vec<f32>, router: crate::ling3::route::Router },
        Combine { h: usize, top_k: usize },
        OutRouter {
            o_k: usize,
            o_w: Vec<f32>,
            post_norm: Vec<f32>,
            eps: f32,
            gate: Vec<f32>,
            router: crate::ling3::route::Router,
        },
        CombineNext {
            h: usize,
            top_k: usize,
            norm: Vec<f32>,
            eps: f32,
            next_w: Option<Vec<f32>>,
            return_normed: bool,
        },
        TwoPlaneEncode { d: usize },
        ResidualAdd { d: usize },
        PlusBalance { k: usize },
        PlusDescale { n: usize },
        EmbedRow(Vec<f32>),
        RmsNormDynamic { d: usize, eps: f32 },
        Argmax { vocab: usize },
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
                Self::Router { gate, router } => {
                    let s = router.shape();
                    let mut logits = vec![0.0; s.experts];
                    crate::ling3::route::logits(gate, x, &mut logits);
                    let mut ids = vec![0; s.top_k];
                    let mut ws = vec![0.0; s.top_k];
                    router.route(&logits, &mut ids, &mut ws);
                    let mut out = vec![0.0; s.experts];
                    for (&id, &w) in ids.iter().zip(&ws) {
                        out[id] = w;
                    }
                    out
                }
                Self::Combine { h, top_k } => {
                    let ws = &x[..*top_k];
                    let experts = &x[COMBINE_WEIGHT_PAD..COMBINE_WEIGHT_PAD + top_k * h];
                    let shared = &x[COMBINE_WEIGHT_PAD + top_k * h..COMBINE_WEIGHT_PAD + (top_k + 1) * h];
                    let ys: Vec<&[f32]> = experts.chunks_exact(*h).collect();
                    let mut out = vec![0.0; *h];
                    crate::ling3::route::combine(&mut out, &ys, ws, shared);
                    out
                }
                Self::OutRouter { o_k, o_w, post_norm, eps, gate, router } => {
                    let (o_in, hidden) = x.split_at(*o_k);
                    let h = hidden.len();
                    let delta = mv(o_w, *o_k, o_in);
                    let mut h1 = hidden.to_vec();
                    crate::add_residual(&mut h1, &delta);
                    let mut n1 = vec![0.0; h];
                    crate::vlm::math::rms(&h1, Some(post_norm), &mut n1, *eps);
                    let s = router.shape();
                    let mut logits = vec![0.0; s.experts];
                    crate::ling3::route::logits(gate, &n1, &mut logits);
                    let mut ids = vec![0; s.top_k];
                    let mut ws = vec![0.0; s.top_k];
                    router.route(&logits, &mut ids, &mut ws);
                    let mut out = vec![0.0; s.experts + 2 * h];
                    for (&id, &w) in ids.iter().zip(&ws) {
                        out[id] = w;
                    }
                    out[s.experts..s.experts + h].copy_from_slice(&n1);
                    out[s.experts + h..].copy_from_slice(&h1);
                    out
                }
                Self::CombineNext { h, top_k, norm, eps, next_w, return_normed } => {
                    let ws = &x[..*top_k];
                    let h1 = &x[COMBINE_WEIGHT_PAD..COMBINE_WEIGHT_PAD + h];
                    let exp_start = COMBINE_WEIGHT_PAD + h;
                    let experts = &x[exp_start..exp_start + top_k * h];
                    let shared = &x[exp_start + top_k * h..exp_start + (top_k + 1) * h];
                    let ys: Vec<&[f32]> = experts.chunks_exact(*h).collect();
                    let mut moe_out = vec![0.0; *h];
                    crate::ling3::route::combine(&mut moe_out, &ys, ws, shared);
                    let mut h2 = h1.to_vec();
                    crate::add_residual(&mut h2, &moe_out);
                    let mut x_norm = vec![0.0; *h];
                    crate::vlm::math::rms(&h2, Some(norm), &mut x_norm, *eps);
                    let mut out = if *return_normed { x_norm.clone() } else { h2 };
                    if let Some(w) = next_w {
                        out.extend(mv(w, *h, &x_norm));
                    }
                    out
                }
                Self::TwoPlaneEncode { d } => {
                    let inv_x = x[*d];
                    let inv_x_recip = x[*d + 16];
                    let k = x[*d + 32];
                    let mut out = vec![0.0; 2 * *d];
                    for j in 0..*d {
                        let q = (x[j] * inv_x).round_ties_even().clamp(-127.0, 127.0);
                        let hi = q * inv_x_recip;
                        out[j] = hi;
                        out[*d + j] = k * (x[j] - hi);
                    }
                    out
                }
                Self::ResidualAdd { d } => {
                    let (a, b) = x.split_at(*d);
                    a.iter().zip(b).map(|(&u, &v)| u + v).collect()
                }
                Self::PlusBalance { k } => {
                    let (vx, s) = x.split_at(*k);
                    let xs: Vec<f32> = vx.iter().zip(s).map(|(&a, &b)| a * b).collect();
                    let gain = xs.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-8);
                    let mut out = vec![0.0; PLUS_GAIN_PAD + *k];
                    out[..16].fill(gain);
                    for (o, &v) in out[PLUS_GAIN_PAD..].iter_mut().zip(&xs) {
                        *o = v / gain;
                    }
                    out
                }
                Self::PlusDescale { n } => {
                    let gain = x[0];
                    x[PLUS_GAIN_PAD..PLUS_GAIN_PAD + *n].iter().map(|&v| v * gain).collect()
                }
                Self::EmbedRow(row) => row.clone(),
                Self::RmsNormDynamic { d, eps } => {
                    let (vx, gamma) = x.split_at(*d);
                    let mut out = vec![0.0; *d];
                    crate::vlm::math::rms(vx, Some(gamma), &mut out, *eps);
                    out
                }
                Self::Argmax { vocab } => {
                    let best = crate::kernels::argmax(&x[..*vocab]);
                    let mut out = vec![0.0; ARGMAX_OUT];
                    out[0] = x[best];
                    out[1] = (best >> ARGMAX_CHUNK_SHIFT) as f32;
                    out[2] = (best & ((1 << ARGMAX_CHUNK_SHIFT) - 1)) as f32;
                    out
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
                Self::Glu { .. }
                | Self::Router { .. }
                | Self::Combine { .. }
                | Self::OutRouter { .. }
                | Self::CombineNext { .. }
                | Self::TwoPlaneEncode { .. }
                | Self::ResidualAdd { .. }
                | Self::PlusBalance { .. }
                | Self::PlusDescale { .. }
                | Self::EmbedRow(_)
                | Self::RmsNormDynamic { .. }
                | Self::Argmax { .. } => {
                    unreachable!("only linear projections take --plus scales")
                }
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
        /// Member counts of the groups that ran side by side.
        groups: Vec<usize>,
        /// Whether graphs with inputs of their own run as a group, and how many such groups ran.
        joins: bool,
        joined: usize,
        /// Whether direct device-memory experts -> combine is enabled, and how many ran.
        direct_combine: bool,
        direct_combines: usize,
        /// How many fused direct experts -> combine_next ran.
        direct_fused_combines: usize,
        /// Per-graph call counts (for verifying auxiliary NPU graphs actually ran).
        calls: HashMap<usize, usize>,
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
                // The embedding lookup rebinds exactly one FP32 table row as its WEIGHT.
                false if self.graphs[graph].op.is_none() && self.graphs[graph].io.0 == 4 * EMBED_DUMMY_IN => (29, self.graphs[graph].io.1 as u64),
                false => (29, STRIDE),
            })
        }
        fn run(&mut self, graph: usize, input: &[f32], out: &mut [f32]) -> Result<()> {
            *self.calls.entry(graph).or_insert(0) += 1;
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
            *self.calls.entry(graph).or_insert(0) += 1;
            self.rebound += 1;
            let x = match self.graphs[graph].k {
                Some(k) => planes(input, k),
                None => input.to_vec(),
            };
            let op = self.rows.get(&row).ok_or_else(|| Error::invalid(format!("no row at {row}")))?;
            out.copy_from_slice(&op.apply(&x)[..out.len()]);
            Ok(())
        }
        fn run_many(&mut self, members: &[(usize, Option<u64>)], input: &[f32], outs: &mut [f32]) -> Result<()> {
            let n = outs.len() / members.len();
            self.groups.push(members.len());
            for (&(graph, row), out) in members.iter().zip(outs.chunks_exact_mut(n)) {
                match row {
                    Some(row) => self.run_rebound(graph, row, input, out)?,
                    None => self.run(graph, input, out)?,
                }
            }
            Ok(())
        }
        fn run_shards(&mut self, first: usize, rows: &[usize], input: &[f32], out: &mut [f32]) -> Result<()> {
            self.groups.push(rows.len());
            let mut at = 0;
            for (j, n) in rows.iter().enumerate() {
                self.run(first + j, input, &mut out[at..at + n])?;
                at += n;
            }
            Ok(())
        }
        fn joins(&self, first: usize, n: usize) -> bool {
            self.joins && first + n <= self.graphs.len()
        }
        fn run_joined(&mut self, first: usize, outs: &[usize], inputs: &[Vec<f32>], out: &mut [f32]) -> Result<()> {
            self.joined += 1;
            assert_eq!(outs.len(), inputs.len());
            let mut at = 0;
            for (j, (n, x)) in outs.iter().zip(inputs).enumerate() {
                self.run(first + j, x, &mut out[at..at + n])?;
                at += n;
            }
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
        fn can_moe_combine_direct(&self) -> bool {
            self.direct_combine
        }
        fn run_moe_combine_direct(
            &mut self,
            members: &[(usize, Option<u64>)],
            input: &[f32],
            weights: &[f32],
            combine: usize,
            out: &mut [f32],
        ) -> Result<()> {
            self.direct_combines += 1;
            let h = out.len();
            let mut buf = Vec::with_capacity(COMBINE_WEIGHT_PAD + members.len() * h);
            buf.extend_from_slice(weights);
            buf.resize(COMBINE_WEIGHT_PAD, 0.0);
            let mut y = vec![0.0; h];
            for &(graph, row) in members {
                match row {
                    Some(row) => self.run_rebound(graph, row, input, &mut y)?,
                    None => self.run(graph, input, &mut y)?,
                }
                buf.extend_from_slice(&y);
            }
            self.run(combine, &buf, out)
        }
        fn can_moe_combine_next_direct(&self, _combine_next: usize) -> bool {
            self.direct_combine
        }
        fn run_moe_combine_next_direct(
            &mut self,
            members: &[(usize, Option<u64>)],
            input: &[f32],
            weights: &[f32],
            h1: &[f32],
            combine_next: usize,
            out: &mut [f32],
        ) -> Result<()> {
            self.direct_fused_combines += 1;
            let h = h1.len();
            let mut buf = Vec::with_capacity(COMBINE_WEIGHT_PAD + h + members.len() * h);
            buf.extend_from_slice(weights);
            buf.resize(COMBINE_WEIGHT_PAD, 0.0);
            buf.extend_from_slice(h1);
            let mut y = vec![0.0; h];
            for &(graph, row) in members {
                match row {
                    Some(row) => self.run_rebound(graph, row, input, &mut y)?,
                    None => self.run(graph, input, &mut y)?,
                }
                buf.extend_from_slice(&y);
            }
            self.run(combine_next, &buf, out)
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
        pack_with_cfg(dir, &tiny_config(), slots, own)
    }

    fn pack_with_cfg(dir: &Path, cfg: &Config, slots: bool, own: bool) -> (Manifest, Fake, Direct, Vec<Option<u64>>) {
        pack_with_moe(dir, cfg, slots, own, None)
    }

    fn pack_with_moe(
        dir: &Path,
        cfg: &Config,
        slots: bool,
        own: bool,
        moe_host: Option<&HostWeights>,
    ) -> (Manifest, Fake, Direct, Vec<Option<u64>>) {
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
                let (kk, n) = p.widths_for(cfg, cfg.mixer(i));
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
                if let Some(hw) = moe_host {
                    let r = hw.layers[i].router.as_ref().unwrap();
                    fake.graphs.push(FakeGraph {
                        op: Some(Op::Router { gate: r.gate.clone(), router: r.router.clone() }),
                        k: None,
                        io: (4 * h, 4 * cfg.num_experts),
                    });
                    l.insert("router".into(), serde_json::json!({"graph": format!("l{i}_router.dxnn")}));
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
        let mut manifest = serde_json::json!({"version": 1 + u8::from(own), "checkpoint": "hf", "mla_q_rows": "latents_then_rope",
            "layers": layers});
        if moe_host.is_some() {
            let combine_in = COMBINE_WEIGHT_PAD + (cfg.num_experts_per_tok + 1) * h;
            fake.graphs.push(FakeGraph {
                op: Some(Op::Combine { h, top_k: cfg.num_experts_per_tok }),
                k: None,
                io: (4 * combine_in, 4 * h),
            });
            manifest["combine"] = serde_json::json!({"graph": "moe_combine.dxnn"});
        }
        let mut head = Vec::new();
        let full = direct.head.clone();
        for (s, rows) in [(0usize, 30usize), (30, 20)] {
            let Op::Lin { k: hk, w } = &full else { unreachable!() };
            let shard = Op::Lin { k: *hk, w: w[s * hk..(s + rows) * hk].to_vec() };
            head.push(plus(format!("head{s}"), &shard, (h, rows), 77 + s as u32, &mut fake));
        }
        manifest["head"] = Value::Array(head);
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

    /// Opens the pack in `LING3_PACK` on a mock card of the DX-M1's size with every choice of groups and runs each
    /// kind of call of every layer once. The mock refuses the plans the driver would refuse.
    #[test]
    #[ignore = "needs a real pack in LING3_PACK and 10 GB of memory"]
    fn a_real_pack_opens_with_every_choice_of_groups() {
        let path = PathBuf::from(std::env::var("LING3_PACK").unwrap());
        let m = Manifest::load(&path).unwrap().without_slots();
        for (packed, tails, batch) in
            [(false, false, false), (false, false, true), (true, false, true), (false, true, false), (true, true, true)]
        {
            let (card, _guard) = dx_rt_test::MockCard::install(0xfb00_0000, dx_uapi::FAST_V2_MAX_MAPPING);
            {
                let mut c = card.lock().unwrap();
                (c.exec_inf_us, c.device_memory) = (Some(5), true);
            }
            let (cfg, _, mut npu) = open_with(&path, 0, false, false, Groups { batch, packed, tails }).unwrap();
            let d = &npu.dev;
            let lists = if packed { 23 * 9 } else { 0 } + if tails { 48 } else { 0 };
            assert_eq!(d.lists.len(), lists);
            {
                // Every record of every list reached card memory whole.
                let c = card.lock().unwrap();
                let base = c.uploads.iter().map(|u| u64::from(u.0)).min().unwrap();
                for (&(graph, ..), &(_, at)) in &d.lists {
                    let n = d.session.model(graph).unwrap().commands as usize;
                    for r in c.memory[(base + at) as usize..][..960 * n].as_chunks::<960>().0 {
                        let w = |i: usize| u32::from_le_bytes(r[4 * i..4 * i + 4].try_into().unwrap());
                        assert!(w(0) != 0 && (0..237).fold(0, |a, i| a ^ w(i)) == w(237));
                    }
                }
            }
            if packed {
                // The routed experts of one layer with the shared one of another do not fit each other.
                let at = |li: usize| npu.tables[li].as_ref().unwrap().graph;
                let own = |li: usize| npu.proj[li][&Proj::Shared][0].0.graph;
                let group = |a: usize, b: usize| [vec![(at(a), None); 8], vec![(own(b), None)]].concat();
                assert!(d.packed(&group(1, 1)).is_some() && d.packed(&group(1, 2)).is_none());
                assert!(d.packed(&group(1, 1)[..8]).is_none() && d.packed(&[]).is_none());
            }
            let execs = card.lock().unwrap().executed_slots.len();
            let mut x = vec![0.0; cfg.hidden_size];
            for (li, l) in m.layers.iter().enumerate() {
                x.fill(1.0 + li as f32);
                if l.experts.is_some() {
                    let mut out = vec![0.0; 8 * cfg.hidden_size];
                    npu.experts(li, &[127, 0, 64, 3, 90, 17, 41, 126], &x, &mut out).unwrap();
                    npu.proj(li, Proj::Shared, &x, &mut out[..cfg.hidden_size]).unwrap();
                }
                for (p, _) in l.proj.iter().filter(|(p, _)| *p != Proj::Shared) {
                    let (k, n) = p.widths_for(&cfg, cfg.mixer(li));
                    npu.proj(li, *p, &vec![1.0 + li as f32; k], &mut vec![0.0; n]).unwrap();
                }
            }
            npu.head(&x, &mut vec![0.0; cfg.vocab_size]).unwrap();
            // 306 single calls a token; a group is one.
            let calls = card.lock().unwrap().executed_slots.len() - execs;
            assert_eq!(calls, 306 - if batch { 23 * 8 + 19 } else { 0 } - if tails { 24 } else { 0 });
        }
    }

    /// A pack of three KDA layers, two of them with experts, that [`open_with`] can load: a checkpoint, graphs with scratch
    /// and real command lists, and expert tables. The first two bytes of all weights differ (see `MockCard::follow_lists`).
    fn small_pack(dir: &Path) -> PathBuf {
        let mut config: Value = serde_json::from_str(TINY).unwrap();
        // 16 heads, so that the 16 split-off rows of `kda_in` are a graph of their own.
        config["num_attention_heads"] = 16.into();
        // Four equal head shards of 16 FP32 values each.
        config["vocab_size"] = 64.into();
        std::fs::create_dir_all(dir.join("hf")).unwrap();
        std::fs::write(dir.join("hf/config.json"), config.to_string()).unwrap();
        let cfg = Config::load(&dir.join("hf")).unwrap();
        let (h, width, heads) = (cfg.hidden_size, cfg.kda_shape().width(), cfg.kda_shape().heads);

        let (mut entries, mut data) = (serde_json::Map::new(), Vec::new());
        let mut tensor = |name: String, n: usize, bf16: bool| {
            let bytes: Vec<u8> = values(data.len() as u32, n, 0.5, 1.0).iter().flat_map(|v| v.to_le_bytes()).collect();
            let bytes = if bf16 { bytes[..2 * n].to_vec() } else { bytes };
            let at = [data.len(), data.len() + bytes.len()];
            let dtype = if bf16 { "BF16" } else { "F32" };
            entries.insert(name, serde_json::json!({"dtype": dtype, "shape": [n], "data_offsets": at}));
            data.extend(bytes);
        };
        tensor("model.word_embeddings.weight".into(), cfg.vocab_size * h, true);
        tensor("model.norm.weight".into(), h, false);
        for i in 0..3 {
            let mut at = |name: &str, n| tensor(format!("model.layers.{i}.{name}"), n, false);
            for q in ["q", "k", "v"] {
                at(&format!("attention.{q}_conv1d.weight"), width * cfg.kda_shape().taps);
            }
            at("attention.A_log", heads);
            at("attention.dt_bias", width);
            at("attention.o_norm.weight", width / heads);
            at("input_layernorm.weight", h);
            at("post_attention_layernorm.weight", h);
            if cfg.is_moe(i) {
                at("mlp.gate.weight", cfg.num_experts * h);
                at("mlp.gate.expert_bias", cfg.num_experts);
            }
        }
        let head = Value::Object(entries).to_string();
        let file = [&(head.len() as u64).to_le_bytes(), head.as_bytes(), &data].concat();
        std::fs::write(dir.join("hf/model.safetensors"), file).unwrap();

        let mut made = 0u16;
        let mut weights = || {
            made += 1;
            [&made.to_le_bytes()[..], &[0; 126]].concat()
        };
        let mut graph = |name: String, k: usize, n: usize, scratch: usize| {
            crate::test_dxnn::write_scratch_dxnn(&dir.join(&name), 4 * k, 4 * n, scratch, &weights());
            name
        };
        let scaled = |name: String, k: usize, seed: u32, offset: f32| {
            let scales = format!("{name}.json");
            let text = serde_json::json!({ "in_scale": values(seed, k, 0.5, offset) }).to_string();
            std::fs::write(dir.join(&scales), text).unwrap();
            serde_json::json!({"graph": name, "scales": scales, "bits": 6})
        };
        let planes = |name: String| serde_json::json!({"graph": name, "inv_x": 9.5, "k": 256.0, "bits": 4});
        let mut layers = Vec::new();
        for i in 0..3u32 {
            // The two parts of `kda_in` have clearly different scales, so that each reads another first value.
            let main = scaled(graph(format!("l{i}_qkv.dxnn"), h, 5 * width, 128), h, 10 * i + 1, 1.0);
            let tail = scaled(graph(format!("l{i}_qkv_tail.dxnn"), h, heads, 192), h, 10 * i + 2, 3.0);
            let out = scaled(graph(format!("l{i}_o.dxnn"), width, h, 64), width, 10 * i + 3, 1.0);
            let mut l = serde_json::json!({"kda_in": [main, tail], "out": out});
            if cfg.is_moe(i as usize) {
                l["shared"] = planes(graph(format!("l{i}_shared.dxnn"), 2 * h, h, 192));
                l["experts"] = planes(graph(format!("l{i}_experts.dxnn"), 2 * h, h, 192));
                let (table, index) = (format!("l{i}_table.bin"), format!("l{i}_index.json"));
                let rows: Vec<u8> = (0..=cfg.num_experts as u16)
                    .flat_map(|e| [&(1000 * i as u16 + e).to_le_bytes()[..], &[0; 126]].concat())
                    .collect();
                std::fs::write(dir.join(&table), rows).unwrap();
                let name = |e| if e == cfg.num_experts { "shared".into() } else { format!("e{e:03}") };
                let entry = |e| serde_json::json!({"source": name(e), "offset": 128 * e});
                let entries: Vec<Value> = (0..=cfg.num_experts).map(entry).collect();
                std::fs::write(dir.join(&index), serde_json::json!({ "experts": entries }).to_string()).unwrap();
                (l["experts"]["table"], l["experts"]["index"]) = (table.into(), index.into());
            } else {
                l["dense"] = planes(graph(format!("l{i}_mlp.dxnn"), 2 * h, h, 192));
            }
            layers.push(l);
        }
        let path = dir.join("ling3.json");
        let pack = serde_json::json!({"version": 2, "checkpoint": "hf", "layers": layers, "head": []});
        std::fs::write(&path, pack.to_string()).unwrap();
        path
    }

    type SmallNpu =
        (std::sync::Arc<std::sync::Mutex<dx_rt_test::MockCard>>, dx_rt_test::MockGuard, DeviceNpu<SessionDevice>);

    /// `path` opened with `groups` on a card that follows command lists.
    fn small_npu(path: &Path, groups: Groups) -> SmallNpu {
        let (card, guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        {
            let mut c = card.lock().unwrap();
            (c.exec_inf_us, c.device_memory, c.follow_lists) = (Some(5), true, true);
        }
        let npu = open_with(path, 0, false, true, groups).unwrap().2;
        (card, guard, npu)
    }

    /// The expert ids the small pack's tests call.
    const IDS: [usize; 4] = [11, 0, 6, 3];

    /// Two rounds of every call of the small pack, the experts of each layer first.
    fn small_round(npu: &mut DeviceNpu<SessionDevice>) -> Vec<Vec<f32>> {
        let mut outs = Vec::new();
        for (round, li) in (0..2).flat_map(|r| (0..3).map(move |li| (r, li))) {
            let x = values(100 + 10 * round + li as u32, 128, 0.4, 0.1);
            let mut call = |p: Proj, k: usize, n: usize| {
                let mut y = vec![0.0; n];
                npu.proj(li, p, &x[..k], &mut y).unwrap();
                outs.push(y);
            };
            call(Proj::KdaIn, 32, 656);
            call(Proj::Out, 128, 32);
            if li == 0 {
                call(Proj::Dense, 32, 32);
                continue;
            }
            let mut y = vec![0.0; 4 * 32];
            npu.experts(li, &IDS, &x[..32], &mut y).unwrap();
            outs.push(y);
            let mut y = vec![0.0; 32];
            npu.proj(li, Proj::Shared, &x[..32], &mut y).unwrap();
            outs.push(y);
        }
        outs
    }

    #[test]
    fn packed_decode_keeps_the_head_batched_on_a_single_graph_window() {
        let dir = scratch("small-head-window");
        let path = small_pack(&dir);
        let mut pack: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        // Each shard fits, but the gaps between the outputs alone exceed 64 KiB.
        let head = pack["head"].as_array_mut().unwrap();
        for i in 0..4 {
            let name = format!("head{i}.dxnn");
            crate::test_dxnn::write_scratch_dxnn(&dir.join(&name), 128, 64, 22 * 1024, &[100 + i; 128]);
            head.push(serde_json::json!({"graph": name, "scales": "l0_qkv.dxnn.json", "bits": 6}));
        }
        std::fs::write(&path, pack.to_string()).unwrap();
        let groups = Groups { batch: true, packed: true, tails: true };
        let mut expected = None;
        for (limit, memlock, calls, pinned) in
            [(dx_uapi::FAST_V2_MAX_MAPPING, None, 1, 0), (69_632, None, 1, 2), (69_632, Some(4096), 4, 0)]
        {
            let (card, _guard) = dx_rt_test::MockCard::install(16 << 20, limit);
            {
                let mut c = card.lock().unwrap();
                c.max_v1_mapping = limit;
                c.memlock = memlock;
                (c.exec_inf_us, c.device_memory, c.follow_lists) = (Some(5), true, true);
            }
            let mut npu = open_with(&path, 0, false, true, groups).unwrap().2;
            let r = npu.device().session.residency();
            assert!(r.mapped_bytes <= limit as usize);
            assert_eq!(r.pinned_buffers, pinned);
            let mut logits = vec![0.0; 64];
            npu.head(&values(17, 32, 0.4, 0.1), &mut logits).unwrap();
            assert_eq!(card.lock().unwrap().executed_slots.len(), calls);
            assert_eq!(expected.get_or_insert_with(|| logits.clone()), &logits);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_small_pack_gives_the_same_outputs_with_every_choice_of_groups() {
        let dir = scratch("small-pack");
        let path = small_pack(&dir);
        let mut want: Option<Vec<Vec<f32>>> = None;
        // Every choice that `open_with` takes: packed groups need batched calls.
        for (batch, packed, tails) in [
            (false, false, false),
            (true, false, false),
            (true, true, false),
            (false, false, true),
            (true, false, true),
            (true, true, true),
        ] {
            let (card, _guard, mut npu) = small_npu(&path, Groups { batch, packed, tails });
            let before = card.lock().unwrap().executed_slots.len();
            let got = small_round(&mut npu);
            // Alone: three graphs a layer of attention, one dense, and five experts in each of two layers.
            let calls = 2 * (9 + 1 + 10 - if batch { 8 } else { 0 } - if tails { 3 } else { 0 });
            assert_eq!(
                card.lock().unwrap().executed_slots.len() - before,
                calls,
                "batch {batch} packed {packed} tails {tails}"
            );
            let want = want.get_or_insert_with(|| got.clone());
            for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                assert_eq!(a, b, "output {i} with batch {batch} packed {packed} tails {tails}");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn lists_of_different_groups_are_not_combined() {
        let dir = scratch("small-mixed");
        let path = small_pack(&dir);
        let (_card, _guard, npu) = small_npu(&path, Groups { batch: true, packed: true, tails: true });
        let experts = |a: usize, b: usize| {
            let routed = npu.tables[a].as_ref().unwrap().graph;
            [vec![(routed, None); 4], vec![(npu.proj[b][&Proj::Shared][0].0.graph, None)]].concat()
        };
        let pair = |a: usize, b: usize| {
            vec![(npu.proj[a][&Proj::KdaIn][0].0.graph, None), (npu.proj[b][&Proj::KdaIn][1].0.graph, None)]
        };
        for li in [1, 2] {
            assert!(npu.dev.packed(&experts(li, li)).is_some() && npu.dev.packed(&pair(li, li)).is_some());
            assert!(npu.dev.packed(&experts(li, 3 - li)).is_none() && npu.dev.packed(&pair(li, 3 - li)).is_none());
        }
        // Part of a group, and nothing.
        assert!(npu.dev.packed(&experts(1, 1)[..4]).is_none() && npu.dev.packed(&[]).is_none());
        drop(npu);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A lone expert call writes its scratch where a packed group at the same place keeps its second output. On the outputs of a packed group
    /// it would hide a member that reports success without writing: the bytes there would be neither old nor right.
    #[test]
    fn a_lone_call_does_not_hide_an_unwritten_packed_output() {
        let dir = scratch("small-unwritten");
        let path = small_pack(&dir);
        // The card's outputs follow the first input value, so it must differ from call to call.
        let input = |first: f32| [&[first][..], &[0.25; 31]].concat();
        for (lone, unwritten) in [(false, false), (false, true), (true, false), (true, true)] {
            let (card, _guard, mut npu) = small_npu(&path, Groups { batch: true, packed: true, tails: false });
            let mut y = vec![0.0; 4 * 32];
            npu.experts(1, &IDS, &input(0.5), &mut y).unwrap();
            let t = npu.tables[1].clone().unwrap();
            if lone {
                let planes = [input(-0.5), vec![0.0; 32]].concat();
                npu.dev.run_rebound(t.graph, t.rows[7], &planes, &mut [0.0; 32]).unwrap();
            }
            if unwritten {
                // The second routed expert writes nothing in the next group.
                let mut c = card.lock().unwrap();
                let base = c.uploads.iter().map(|u| u.0).min().unwrap();
                c.short_write = Some((base + t.rows[IDS[1]] as u32, 0));
            }
            let r = npu.experts(1, &IDS, &input(1.0), &mut y);
            assert_eq!(r.is_err(), unwritten, "lone {lone}: {r:?}");
            if let Err(e) = r {
                assert!(e.message.contains("as an earlier call wrote them"), "{}", e.message);
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_member_is_compared_with_its_own_input() {
        let (one, two): ([Arc<[u8]>; 2], Arc<[u8]>) = ([Arc::from([1; 64]), Arc::from([2; 64])], Arc::from([3; 64]));
        let mut w = Written::default();
        w.check((0, 0), (4, None), &one[0], &[7; 128]).unwrap();
        w.check((0, 1), (5, None), &one[1], &[8; 128]).unwrap();
        // The first graph gets the same input again and rightly gives the same output; the second one's changed.
        w.check((0, 0), (4, None), &one[0], &[7; 128]).unwrap();
        assert!(w.check((0, 1), (5, None), &two, &[8; 128]).is_err());
    }

    #[test]
    fn a_projection_and_its_split_rows_run_as_one_group() {
        let dir = scratch("joined");
        let cfg = tiny_config();
        let (m, mut fake, _, bases) = pack_with(&dir, false, false);
        fake.joins = true;
        let mut dev = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap();
        let (m, fake, _, bases) = pack_with(&dir, false, false);
        let mut serial = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap();
        let mut a = Runner::new(cfg.clone(), tiny_weights(&cfg), 32, 1).unwrap();
        let mut b = Runner::new(cfg.clone(), tiny_weights(&cfg), 32, 1).unwrap();
        for &t in &[1u32, 7, 3, 12] {
            assert_eq!(a.step(&mut dev, t).unwrap(), b.step(&mut serial, t).unwrap());
        }
        // Layer 0's input projection is the only one in two parts; their scales differ. The head goes through its own path.
        assert_eq!((dev.device().joined, serial.device().joined), (4, 0));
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
        assert!(dev.device().groups.is_empty());
        // Side by side: the same logits bit for bit, 4 routed experts and the shared one a group.
        dev.set_batch(cfg.num_experts_per_tok, true);
        a.reset();
        let mut c = Runner::new(cfg.clone(), tiny_weights(&cfg), 32, 1).unwrap();
        let (m, fake, _, bases) = pack_with(&dir, false, true);
        let mut serial = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap();
        for &t in &[1u32, 7, 3, 12] {
            assert_eq!(a.step(&mut dev, t).unwrap(), c.step(&mut serial, t).unwrap());
        }
        assert_eq!(dev.device().rebound, 2 * 3 * 4 * 4);
        assert_eq!(dev.device().groups.iter().filter(|&&n| n == 5).count(), 3 * 4);
        // The head's two shards have scales of their own here; with one scale they run as a group, and only with room for it.
        assert!(!dev.device().groups.contains(&2));
        for d in [&mut dev, &mut serial] {
            d.head[1].0.enc = d.head[0].0.enc.clone();
        }
        assert_eq!(a.step(&mut dev, 9).unwrap(), c.step(&mut serial, 9).unwrap());
        assert_eq!(dev.device().groups.iter().filter(|&&n| n == 2).count(), 1);
        dev.set_batch(cfg.num_experts_per_tok, false);
        assert_eq!(a.step(&mut dev, 11).unwrap(), c.step(&mut serial, 11).unwrap());
        assert_eq!(dev.device().groups.iter().filter(|&&n| n == 2).count(), 1);
        // Another number of experts than the arena has room for goes one by one.
        let groups = dev.device().groups.len();
        let x = vec![0.5; cfg.hidden_size];
        let (mut p, mut q) = (vec![0.0; 2 * x.len()], vec![0.0; 2 * x.len()]);
        let layer = m.layers.iter().position(|l| l.experts.is_some()).unwrap();
        dev.experts(layer, &[0, 1], &x, &mut p).unwrap();
        serial.experts(layer, &[0, 1], &x, &mut q).unwrap();
        assert_eq!((p, dev.device().groups.len()), (q, groups));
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
    fn an_output_an_earlier_call_left_is_refused() {
        let y = |seed: u8| (0..=199u8).map(|i| i.wrapping_mul(7).wrapping_add(seed)).collect::<Vec<u8>>();
        type Step = (u64, u8, usize, Member, Vec<u8>);
        // All steps but the last are right; gives the last one's result.
        let last = |steps: &[Step]| {
            let mut w = Written::default();
            let mut run =
                |(at, input, member, graph, y): &Step| w.check((*at, *member), *graph, &Arc::from([*input; 64]), y);
            let (end, before) = steps.split_last().unwrap();
            before.iter().for_each(|s| run(s).unwrap());
            run(end)
        };
        let first = (0, 1, 0, (3, None), y(1));
        let second = (0, 2, 0, (3, None), y(2));
        let refused = |steps: &[Step], from: &str| {
            let err = last(steps).unwrap_err();
            assert!(err.message.contains(&format!("left output bytes from {from} as")), "{err}");
        };
        // Never written: the arena's zeros.
        refused(&[(0, 1, 0, (3, None), vec![0; 200])], "0");
        last(&[first.clone(), second.clone()]).unwrap();
        refused(&[first.clone(), second.clone(), (0, 4, 0, (3, None), y(2))], "0");
        // The same bytes from another member or at another place are another call's.
        last(&[second.clone(), (0, 3, 1, (3, None), y(2))]).unwrap();
        last(&[second.clone(), (4096, 3, 0, (3, None), y(2))]).unwrap();
        // A new output whose last whole piece was not written; the 8 bytes behind it are too few to tell.
        let mut part = y(4);
        part[128..].copy_from_slice(&y(2)[128..]);
        refused(&[second.clone(), (0, 5, 0, (3, None), part)], "128");
        let mut tail = y(4);
        tail[192..].copy_from_slice(&y(2)[192..]);
        last(&[second.clone(), (0, 6, 0, (3, None), tail)]).unwrap();
        // The same call again gives the same output; another input, graph or row must not.
        last(&[second.clone(), second.clone()]).unwrap();
        refused(&[second.clone(), (0, 3, 0, (3, None), y(2))], "0");
        refused(&[second.clone(), (0, 2, 0, (4, None), y(2))], "0");
        refused(&[second.clone(), (0, 2, 0, (3, Some(64)), y(2))], "0");
        // Rows that always give zeros are no fault while the rest changes.
        let (mut a, mut b) = (y(7), y(8));
        a[64..128].fill(0);
        b[64..128].fill(0);
        last(&[(0, 7, 0, (3, None), a), (0, 8, 0, (3, None), b)]).unwrap();
        // Less than one piece: only the whole output can be compared. Zeros and then a value are a new output.
        let short = |input| (0, input, 0, (3, None), y(1)[..40].to_vec());
        refused(&[(0, 1, 0, (3, None), vec![0; 40])], "0");
        last(&[short(1)]).unwrap();
        refused(&[short(1), short(2)], "0");
        let mut late = vec![0; 68];
        late[67] = 1;
        last(&[(0, 1, 0, (3, None), late)]).unwrap();
        // One place, one size.
        assert!(last(&[first.clone(), short(2)]).unwrap_err().message.contains("another output size"));
        // A refusal is final, also for a call that would pass.
        let mut w = Written::default();
        let (x1, x2): (Arc<[u8]>, Arc<[u8]>) = (Arc::from([1; 64]), Arc::from([2; 64]));
        w.check((0, 0), (3, None), &x1, &y(1)).unwrap();
        w.check((0, 0), (3, None), &x2, &y(1)).unwrap_err();
        assert!(w.check((0, 0), (3, None), &x1, &y(9)).unwrap_err().message.contains("open the pack again"));
        let mut w = Written::default();
        w.check((0, 0), (3, None), &x1, &y(1)).unwrap();
        w.check((0, 0), (3, None), &x2, &y(2)[..64]).unwrap_err();
        assert!(w.check((0, 0), (3, None), &x1, &y(1)).unwrap_err().message.contains("open the pack again"));
    }

    #[test]
    fn a_member_is_compared_with_its_own_last_call() {
        let y = |seed: u8| [seed; 128];
        let (x1, x2): (Arc<[u8]>, Arc<[u8]>) = (Arc::from([1; 64]), Arc::from([2; 64]));
        // Three members on one input, then two on another, then three on that one: the third last ran on the first.
        let third = |seed: u8, x: &Arc<[u8]>| {
            let mut w = Written::default();
            for (x, outs) in
                [(&x1, &[10, 11, 12][..]), (&x2, &[20, 21]), (x, &[if Arc::ptr_eq(x, &x1) { 10 } else { 20 }])]
            {
                for (j, &seed) in outs.iter().enumerate() {
                    w.check((0, j), (j, None), x, &y(seed)).unwrap();
                }
            }
            w.check((0, 2), (2, None), x, &y(seed))
        };
        assert!(third(12, &x2).is_err());
        third(22, &x2).unwrap();
        // Back on its own last input, the old output is the right one.
        third(12, &x1).unwrap();
    }

    #[test]
    fn groups_get_the_room_their_calls_take() {
        let e = Shape { input: 12_288, output: 6_144, arena: 53_760, plain: true };
        let own = Shape { arena: 60_000, ..e };
        let odd = Shape { plain: false, ..e };
        let h = |arena| Shape { input: 6_144, output: 4_000, arena, plain: true };
        let head = [h(4_096), h(8_192)];
        let layers = [(None, vec![]), (Some(e), vec![own]), (Some(e), vec![])];
        let room = GroupRoom::new(&layers, 8, &head, true).unwrap();
        let bytes = |n: u64| n.next_multiple_of(ALIGN);
        assert_eq!((room.experts, room.head), (bytes(12_288 + 8 * 53_760 + 60_000), bytes(6_144 + 12_288)));
        assert_eq!((room.members(), room.largest()), (9, room.experts));
        // One expert or a full plan of them runs call by call, as does a head with inputs of its own or of one shard.
        for top_k in [1, dx_rt::MAX_BATCH] {
            let room = GroupRoom::new(&layers, top_k, &head, true).unwrap();
            assert_eq!((room.experts, room.members(), room.largest()), (0, 2, room.head));
            GroupRoom::new(&[(Some(odd), vec![])], top_k, &[], true).unwrap();
        }
        for (head, same) in [(&head[..], false), (&head[..1], true), (&[][..], true)] {
            let room = GroupRoom::new(&layers, 8, head, same).unwrap();
            assert_eq!((room.head, room.shards, room.members()), (0, 0, 9));
        }
        assert_eq!(GroupRoom::new(&[(None, vec![])], 8, &[], true).unwrap(), GroupRoom::default());
        // A shared expert in two graphs does not join, whatever its layout.
        let split = GroupRoom::new(&[(Some(e), vec![odd, odd])], 8, &[], true).unwrap();
        assert_eq!((split.experts, split.members()), (bytes(12_288 + 8 * 53_760), 8));
        // Layouts that a group cannot copy or compare.
        for layers in [
            vec![(Some(odd), vec![])],
            vec![(Some(e), vec![odd])],
            vec![(Some(e), vec![]), (Some(Shape { output: 8_192, ..e }), vec![])],
        ] {
            assert!(GroupRoom::new(&layers, 8, &[], true).unwrap_err().message.contains("one layout"));
        }
        assert!(GroupRoom::new(&[], 8, &[h(64), odd], true).unwrap_err().message.contains("head shards"));
    }

    #[test]
    fn a_group_reads_single_fp32_rows_only() {
        let row = dx_rt::Tensor {
            name: "y".into(),
            shape: vec![1, 34],
            offset: 0,
            bytes: 192,
            batch: 1,
            rows: 1,
            channels: 34,
            stride: 192,
            dtype: dx_rt::DType::F32,
            transpose: false,
            blocked: false,
        };
        let one = |t: dx_rt::Tensor| one_row(&[t], 192, 34);
        assert!(one(row.clone()));
        // Two batches of 17 values with padding between them.
        assert!(!one(dx_rt::Tensor { batch: 2, channels: 17, stride: 128, bytes: 256, ..row.clone() }));
        assert!(!one(dx_rt::Tensor { rows: 2, channels: 17, ..row.clone() }));
        assert!(!one(dx_rt::Tensor { offset: 64, ..row.clone() }));
        assert!(!one(dx_rt::Tensor { dtype: dx_rt::DType::I8, ..row.clone() }));
        assert!(!one(dx_rt::Tensor { blocked: true, ..row.clone() }));
        assert!(!one(dx_rt::Tensor { channels: 64, ..row.clone() }));
        // Fewer values than the reader takes, behind them padding.
        assert!(!one_row(std::slice::from_ref(&row), 192, 35));
        assert!(!one_row(&[row.clone(), row], 384, 34));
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

    #[test]
    fn overflowing_slot_specs_are_errors() {
        let rb = dx_rt::COMMAND_BYTES as usize;
        let overflow = (1usize << 58) + 1;
        let err = SlotSpec::new(1, 1, rb, 64, overflow, vec![vec![0]], vec![0; rb], vec![0; rb]).unwrap_err();
        assert_eq!(err.kind, crate::ErrorKind::InvalidArgument);
        assert!(!err.message.is_empty());

        let err = SlotSpec::new(1, overflow, rb, 64, 1, vec![vec![0]], vec![0; rb], vec![0; rb]).unwrap_err();
        assert_eq!(err.kind, crate::ErrorKind::InvalidArgument);
        assert!(!err.message.is_empty());
    }

    #[test]
    fn slot_calls_check_expert_ids_and_count() {
        let dir = scratch("ling3-2");
        let (m, fake, _, bases) = pack(&dir, true);
        let cfg = tiny_config();
        let mut plain = DeviceNpu::new(&m, &cfg, fake.clone(), &bases).unwrap();
        let mut slotted = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap();
        let calls = slotted.slot_call_count(cfg.num_experts_per_tok).unwrap();
        let h = cfg.hidden_size;
        let (carrier, io_bytes) = (8u64 << 20, 4096u64);
        let carrier_bytes = (8 * h + 4 * (h + 8) + calls * RECORDS * RB) as u64;
        let regions = SlotRegions {
            carrier,
            carrier_bytes,
            io: (0..calls as u64).map(|j| carrier + carrier_bytes.next_multiple_of(4096) + j * io_bytes).collect(),
            io_bytes,
        };
        slotted.enable_slot_calls(Some(regions), cfg.num_experts_per_tok).unwrap();

        let x = vec![0.25f32; h];
        let mut out = vec![0.0f32; cfg.num_experts_per_tok * h];
        // Expert ID equal to num_experts must not silently execute the shared expert.
        let err = slotted.experts(1, &[cfg.num_experts, 0, 1, 2], &x, &mut out).unwrap_err();
        assert_eq!(err.kind, crate::ErrorKind::OutOfRange);
        // Expert ID beyond num_experts must return OutOfRange rather than panicking.
        let err = slotted.experts(1, &[cfg.num_experts + 1, 0, 1, 2], &x, &mut out).unwrap_err();
        assert_eq!(err.kind, crate::ErrorKind::OutOfRange);

        // Passing more expert IDs than provisioned slot calls (7 IDs -> 3 calls > 2) must not panic
        // or overflow the carrier region: either return a clear Err or fall back to serial calls.
        let big_ids = [0, 1, 2, 3, 4, 5, 6];
        let mut out_big = vec![0.0f32; big_ids.len() * h];
        let mut expected_big = vec![0.0f32; big_ids.len() * h];
        plain.experts(1, &big_ids, &x, &mut expected_big).unwrap();
        match slotted.experts(1, &big_ids, &x, &mut out_big) {
            Ok(()) => assert_eq!(out_big, expected_big),
            Err(err) => assert!(!err.message.is_empty()),
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn mla_out_uses_v_head_dim_when_different_from_kda_head_dim() {
        let dir = scratch("mla-v-head-dim");
        let cfg = Config::parse(&TINY.replace(r#""v_head_dim": 8"#, r#""v_head_dim": 16"#)).unwrap();
        let (m, fake, mut direct, bases) = pack_with_cfg(&dir, &cfg, false, false);
        let mut dev = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap();
        let (mut a, mut b) = (
            Runner::new(cfg.clone(), tiny_weights(&cfg), 16, 1).unwrap(),
            Runner::new(cfg.clone(), tiny_weights(&cfg), 16, 1).unwrap(),
        );
        let x = a.step(&mut dev, 3).unwrap().to_vec();
        let y = b.step(&mut direct, 3).unwrap().to_vec();
        assert!(crate::ling3::rel_error(&x, &y) < 1e-5);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn slot_spec_load_rejects_invalid_record_entries() {
        let dir = scratch("slot-spec-records");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("list.cmd"), vec![0u8; 4 * RB]).unwrap();
        std::fs::write(dir.join("patches.bin"), vec![0u8; 2 * 2 * RB]).unwrap();
        for bad_records in [serde_json::json!([[1, "bad"], [2]]), serde_json::json!([[1, -1], [2]])] {
            let spec = serde_json::json!({
                "slots": 2,
                "commands": 4,
                "record_bytes": RB,
                "stride": 64,
                "entries": 2,
                "list": "list.cmd",
                "patches": "patches.bin",
                "records": bad_records
            });
            let path = dir.join("spec.json");
            std::fs::write(&path, spec.to_string()).unwrap();
            assert!(SlotSpec::load(&path).is_err(), "accepted {bad_records}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn memory_excludes_slot_graphs() {
        let dir = scratch("memory-slots");
        let path = small_pack(&dir);
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        for li in [1usize, 2] {
            v["layers"][li]["experts"]["slots"] = serde_json::json!({"graph": format!("l{li}_missing_slots.dxnn"), "spec": format!("l{li}_missing.json")});
        }
        std::fs::write(&path, v.to_string()).unwrap();
        let m = Manifest::load(&path).unwrap();
        assert_eq!(memory(&m).unwrap(), memory(&m.clone().without_slots()).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn open_with_requests_coherent_window_for_slot_calls() {
        let dir = scratch("slot-window");
        let path = small_pack(&dir);
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        v["version"] = 1.into();
        let cfg = Config::load(&dir.join("hf")).unwrap();
        let (h, entries) = (cfg.hidden_size, cfg.num_experts + 1);
        for li in [1usize, 2] {
            v["layers"][li].as_object_mut().unwrap().remove("shared");
            let table = std::fs::read(dir.join(format!("l{li}_table.bin"))).unwrap();
            let slot_graph = format!("l{li}_slots.dxnn");
            crate::test_dxnn::write_dxnn(&dir.join(&slot_graph), 1, 2 * h, SLOTS * h, &table, (RECORDS * RB) as u32);
            std::fs::write(dir.join(format!("l{li}_slots.cmd")), vec![0u8; RECORDS * RB]).unwrap();
            std::fs::write(dir.join(format!("l{li}_patches.bin")), vec![0u8; SLOTS * entries * RB]).unwrap();
            let spec = serde_json::json!({
                "slots": SLOTS,
                "commands": RECORDS,
                "record_bytes": RB,
                "stride": 128,
                "entries": entries,
                "list": format!("l{li}_slots.cmd"),
                "patches": format!("l{li}_patches.bin"),
                "records": PATCHED.map(|r| [r])
            });
            std::fs::write(dir.join(format!("l{li}_slots.json")), spec.to_string()).unwrap();
            v["layers"][li]["experts"]["slots"] =
                serde_json::json!({"graph": slot_graph, "spec": format!("l{li}_slots.json")});
        }
        std::fs::write(&path, v.to_string()).unwrap();

        let (card, _guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        {
            let mut c = card.lock().unwrap();
            (c.exec_inf_us, c.device_memory) = (Some(5), true);
        }
        let (_, _, mut npu) = open_with(&path, 0, true, false, Groups::default()).unwrap();
        let x = vec![0.25f32; h];
        let mut y = vec![0.0f32; IDS.len() * h];
        npu.experts(1, &IDS, &x, &mut y).unwrap();
        assert!(y.iter().all(|val| val.is_finite()));
        drop(npu);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn npu_router_and_combine_match_host_path_with_zero_host_moe() {
        let cfg = tiny_config();
        let w = tiny_weights(&cfg);
        let mut poisoned = w.clone();
        for l in &mut poisoned.layers {
            if let Some(r) = &mut l.router {
                r.gate.fill(f32::NAN);
            }
        }
        for (own, direct_combine) in [(false, false), (false, true), (true, false), (true, true)] {
            let dir = scratch(&format!("npu-moe-{own}-{direct_combine}"));
            let (m, mut fake, mut direct, bases) = pack_with_moe(&dir, &cfg, false, own, Some(&w));
            fake.direct_combine = direct_combine;
            assert!(m.has_npu_moe());
            assert_eq!(m.graphs().len(), fake.graphs.len());
            let mut dev = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap();
            assert!(dev.has_npu_moe() && dev.npu_moe());
            // Poisoned host router weights prove zero MoE routing/combining math runs on the host.
            let mut npu_runner = Runner::new(cfg.clone(), poisoned.clone(), 32, 1).unwrap();
            let mut ref_runner = Runner::new(cfg.clone(), w.clone(), 32, 1).unwrap();
            let tokens = [1u32, 7, 3, 12, 40, 2];
            let mut worst = 0.0f64;
            for &t in &tokens {
                let x = npu_runner.step(&mut dev, t).unwrap().to_vec();
                let y = ref_runner.step(&mut direct, t).unwrap().to_vec();
                worst = worst.max(crate::ling3::rel_error(&x, &y));
            }
            assert!(worst < 1e-5, "own={own} direct={direct_combine}: logits differ by {worst:.2e}");
            assert_eq!(dev.device().direct_combines, if direct_combine { 3 * tokens.len() } else { 0 });
            npu_runner.reset();
            ref_runner.reset();
            let ga = npu_runner.generate(&mut dev, &[5, 9], 5, None, |_, _| {}).unwrap();
            let gb = ref_runner.generate(&mut direct, &[5, 9], 5, None, |_, _| {}).unwrap();
            assert_eq!(ga, gb);
            // Toggling host-routed comparison mode runs the host router/combine path unchanged.
            dev.set_host_moe(true);
            assert!(!dev.npu_moe());
            let before = dev.device().direct_combines;
            let mut host_cmp = Runner::new(cfg.clone(), w.clone(), 32, 1).unwrap();
            ref_runner.reset();
            let x = host_cmp.step(&mut dev, 1).unwrap().to_vec();
            let y = ref_runner.step(&mut direct, 1).unwrap().to_vec();
            assert!(crate::ling3::rel_error(&x, &y) < 1e-5);
            assert_eq!(dev.device().direct_combines, before);
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn session_device_runs_moe_combine_directly_in_device_memory() {
        let dir = scratch("small-npu-moe");
        let path = small_pack(&dir);
        let cfg = Config::load(&dir.join("hf")).unwrap();
        let (h, top_k) = (cfg.hidden_size, cfg.num_experts_per_tok);
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        for li in [1usize, 2] {
            let rname = format!("l{li}_router.dxnn");
            let mut rw = vec![0u8; 128];
            rw[0] = (200 + li) as u8;
            crate::test_dxnn::write_scratch_dxnn(&dir.join(&rname), 4 * h, 4 * cfg.num_experts, 64, &rw);
            v["layers"][li]["router"] = serde_json::json!({"graph": rname});
        }
        let combine_in_vals = COMBINE_WEIGHT_PAD + (top_k + 1) * h;
        let mut cw = vec![0u8; 64];
        cw[0] = 250;
        crate::test_dxnn::write_scratch_dxnn(&dir.join("moe_combine.dxnn"), 4 * combine_in_vals, 4 * h, 64, &cw);
        v["combine"] = serde_json::json!({"graph": "moe_combine.dxnn"});
        std::fs::write(&path, v.to_string()).unwrap();

        for groups in [Groups::default(), Groups { batch: true, packed: true, tails: false }] {
            let (card, _guard, mut npu) = small_npu(&path, groups);
            assert!(npu.has_npu_moe() && npu.npu_moe());
            assert!(npu.device().can_moe_combine_direct());
            assert_eq!(npu.device().combine_lists.len(), 2 * (top_k + 1));
            let (_, combine_io, combine_graph) = npu.device().combine_direct.unwrap();
            let t = npu.tables[1].clone().unwrap();
            let shared_graph = npu.proj[1][&Proj::Shared][0].0.graph;
            let members: Vec<(usize, Option<u64>)> =
                IDS.iter().map(|&e| (t.graph, Some(t.rows[e]))).chain([(shared_graph, None)]).collect();
            let x_planes = values(42, 2 * h, 0.5, 0.25);
            // Reference outputs of each member run individually.
            let mut ref_outs = Vec::new();
            for &(g, row) in &members {
                let mut y = vec![0.0; h];
                match row {
                    Some(r) => npu.device_mut().run_rebound(g, r, &x_planes, &mut y).unwrap(),
                    None => npu.device_mut().run(g, &x_planes, &mut y).unwrap(),
                }
                ref_outs.push(y);
            }
            let weights = [0.75f32, 0.5, 0.625, 0.625];
            let mut combined = vec![0.0; h];
            let calls_before = card.lock().unwrap().executed_slots.len();
            npu.device_mut()
                .run_moe_combine_direct(&members, &x_planes, &weights, combine_graph, &mut combined)
                .unwrap();
            // Exactly two device executions: the SKIP_OUT packed expert batch, then the SKIP_IN combine call.
            assert_eq!(card.lock().unwrap().executed_slots.len() - calls_before, 2);
            assert!(combined.iter().all(|v| v.is_finite()));
            {
                let c = card.lock().unwrap();
                let base = c.uploads.iter().map(|u| u.0).min().unwrap() as usize;
                let cio = base + combine_io as usize;
                // Weights + zero pad landed directly at combine_io..combine_io + 256.
                let got_w: Vec<f32> = c.memory[cio..cio + 4 * weights.len()]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect();
                assert_eq!(got_w, weights);
                assert!(c.memory[cio + 4 * weights.len()..cio + 4 * COMBINE_WEIGHT_PAD].iter().all(|&b| b == 0));
                // Every expert and shared output landed straight in combine's device-memory input buffer.
                for (j, want_y) in ref_outs.iter().enumerate() {
                    let off = cio + 4 * COMBINE_WEIGHT_PAD + j * 4 * h;
                    let got_y: Vec<f32> = c.memory[off..off + 4 * h]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b))
                        .collect();
                    assert_eq!(&got_y, want_y, "expert output {j} in combine input buffer");
                }
            }
            // A second call with different weights succeeds (combine writes fresh output).
            let weights2 = [0.25f32, 1.0, 0.75, 0.5];
            let mut combined2 = vec![0.0; h];
            npu.device_mut()
                .run_moe_combine_direct(&members, &x_planes, &weights2, combine_graph, &mut combined2)
                .unwrap();
            assert_ne!(combined, combined2);
            // Host-routed fallback still works cleanly on the same opened session.
            npu.set_host_moe(true);
            assert!(!npu.npu_moe());
            let _ = small_round(&mut npu);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn npu_moe_manifest_and_active_expert_checks() {
        let cfg = tiny_config();
        let w = tiny_weights(&cfg);
        let dir = scratch("npu-moe-checks");
        let (m, ..) = pack_with_moe(&dir, &cfg, false, false, Some(&w));
        assert!(m.has_npu_moe());
        m.check(&cfg).unwrap();
        let stripped = m.clone().without_npu_moe();
        assert!(!stripped.has_npu_moe());
        stripped.check(&cfg).unwrap();
        let compact = Manifest { compact: true, ..m.clone() };
        assert!(compact.check(&cfg).is_err());
        assert!(!compact.without_npu_moe().compact);

        let mut no_combine = m.clone();
        no_combine.combine = None;
        assert!(no_combine.check(&cfg).unwrap_err().message.contains("combine"));

        let mut missing_router = m.clone();
        missing_router.layers[2].router = None;
        assert!(missing_router.check(&cfg).unwrap_err().message.contains("router"));

        let mut dense_router = m.clone();
        dense_router.layers[0].router = Some(dir.join("l0_router.dxnn"));
        assert!(dense_router.check(&cfg).unwrap_err().message.contains("dense layer"));

        // active_experts edge cases: exact top_k, fewer than top_k (zero-padded), too many, non-finite.
        let (mut ids, mut ws) = (Vec::new(), Vec::new());
        let mut masked = vec![0.0f32; 16];
        masked[2] = 0.5;
        masked[7] = 1.0;
        masked[11] = 0.25;
        masked[15] = 0.75;
        active_experts(&masked, 4, &mut ids, &mut ws).unwrap();
        assert_eq!(ids, [2, 7, 11, 15]);
        assert_eq!(ws, [0.5, 1.0, 0.25, 0.75]);

        masked[15] = 0.0;
        active_experts(&masked, 4, &mut ids, &mut ws).unwrap();
        assert_eq!(ids, [2, 7, 11, 0]);
        assert_eq!(ws, [0.5, 1.0, 0.25, 0.0]);

        masked[15] = 0.75;
        masked[3] = 0.1;
        assert!(active_experts(&masked, 4, &mut ids, &mut ws).is_err());

        masked[3] = 0.0;
        masked[7] = f32::NAN;
        assert!(active_experts(&masked, 4, &mut ids, &mut ws).is_err());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn pack_with_fused_moe(
        dir: &Path,
        cfg: &Config,
        hw: &HostWeights,
        fuse_head0: bool,
    ) -> (Manifest, Fake, Direct, Vec<Option<u64>>) {
        let (mut m, mut fake, direct, bases) = pack_with_moe(dir, cfg, false, false, None);
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let fused_in_vals = COMBINE_WEIGHT_PAD + h + (cfg.num_experts_per_tok + 1) * h;

        // Rebuild fake.graphs in exact Manifest::graphs() order while inserting out_router and
        // combine_next for every MoE layer.
        let orig_graphs = std::mem::take(&mut fake.graphs);
        let mut cursor = 0usize;
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("ling3.json")).unwrap()).unwrap();
        for i in 0..cfg.num_hidden_layers {
            let proj_count: usize = m.layers[i].proj.iter().map(|(_, gs)| gs.len()).sum();
            fake.graphs.extend(orig_graphs[cursor..cursor + proj_count].iter().cloned());
            cursor += proj_count;
            if cfg.is_moe(i) {
                let Op::Lin { k: o_k, w: o_w } = &direct.proj[&(i, Proj::Out)] else { unreachable!() };
                let r = hw.layers[i].router.as_ref().unwrap();
                fake.graphs.push(FakeGraph {
                    op: Some(Op::OutRouter {
                        o_k: *o_k,
                        o_w: o_w.clone(),
                        post_norm: hw.layers[i].post_norm.clone(),
                        eps,
                        gate: r.gate.clone(),
                        router: r.router.clone(),
                    }),
                    k: None,
                    io: (4 * (o_k + h), 4 * (cfg.num_experts + 2 * h)),
                });
                let or_name = format!("l{i}_out_router.dxnn");
                v["layers"][i]["out_router"] = serde_json::json!({"graph": or_name});
                m.layers[i].out_router = Some(dir.join(or_name));
            }
            if m.layers[i].experts.is_some() {
                fake.graphs.push(orig_graphs[cursor].clone());
                cursor += 1;
            }
            if cfg.is_moe(i) {
                let (norm, next_w, next_n, return_normed) = if i + 1 < cfg.num_hidden_layers {
                    let next_p = match cfg.mixer(i + 1) {
                        Mixer::Kda => Proj::KdaIn,
                        Mixer::Mla => Proj::MlaA,
                    };
                    let Op::Lin { w, .. } = &direct.proj[&(i + 1, next_p)] else { unreachable!() };
                    (hw.layers[i + 1].input_norm.clone(), Some(w.clone()), w.len() / h, false)
                } else if fuse_head0 {
                    let Op::Lin { k: hk, w } = &direct.head else { unreachable!() };
                    let head0_rows = 30usize;
                    (hw.final_norm.clone(), Some(w[..head0_rows * hk].to_vec()), head0_rows, true)
                } else {
                    (hw.final_norm.clone(), None, 0usize, true)
                };
                fake.graphs.push(FakeGraph {
                    op: Some(Op::CombineNext {
                        h,
                        top_k: cfg.num_experts_per_tok,
                        norm,
                        eps,
                        next_w,
                        return_normed,
                    }),
                    k: None,
                    io: (4 * fused_in_vals, 4 * (h + next_n)),
                });
                let cn_name = format!("l{i}_combine_next.dxnn");
                v["layers"][i]["combine_next"] = serde_json::json!({"graph": cn_name});
                m.layers[i].combine_next = Some(dir.join(cn_name));
            }
        }
        fake.graphs.extend(orig_graphs[cursor..].iter().cloned());
        std::fs::write(dir.join("ling3.json"), v.to_string()).unwrap();
        let reloaded = Manifest::load(&dir.join("ling3.json")).unwrap();
        assert_eq!(reloaded, m);
        (reloaded, fake, direct, bases)
    }

    #[test]
    fn fused_out_router_and_combine_next_match_fp32_with_zero_host_ops() {
        let cfg = tiny_config();
        let w = tiny_weights(&cfg);
        // Poison EVERY host tensor that moves to the NPU under Cut (1) + Cut (2):
        // MoE router gates, MoE post-attn norms, layers 2.. input norms, and final norm.
        let mut poisoned = w.clone();
        poisoned.final_norm.fill(f32::NAN);
        for (i, l) in poisoned.layers.iter_mut().enumerate() {
            if i >= 2 {
                l.input_norm.fill(f32::NAN);
            }
            if let Some(r) = &mut l.router {
                l.post_norm.fill(f32::NAN);
                r.gate.fill(f32::NAN);
            }
        }
        for (fuse_head0, direct_combine) in [(true, true), (true, false), (false, true)] {
            let dir = scratch(&format!("fused-moe-{fuse_head0}-{direct_combine}"));
            let (m, mut fake, mut direct, bases) = pack_with_fused_moe(&dir, &cfg, &w, fuse_head0);
            fake.direct_combine = direct_combine;
            assert!(m.has_fused_moe() && m.has_npu_moe());
            assert_eq!(m.graphs().len(), fake.graphs.len());
            let mut dev = DeviceNpu::new(&m, &cfg, fake, &bases).unwrap();
            assert!(dev.has_fused_moe() && dev.fused_moe());
            assert_eq!(dev.fused_head_rows(), if fuse_head0 { 30 } else { 0 });

            let mut npu_runner = Runner::new(cfg.clone(), poisoned.clone(), 32, 1).unwrap();
            let mut ref_runner = Runner::new(cfg.clone(), w.clone(), 32, 1).unwrap();
            let tokens = [1u32, 7, 3, 12, 40, 2];
            let mut worst = 0.0f64;
            for &t in &tokens {
                let x = npu_runner.step(&mut dev, t).unwrap().to_vec();
                let y = ref_runner.step(&mut direct, t).unwrap().to_vec();
                worst = worst.max(crate::ling3::rel_error(&x, &y));
            }
            assert!(worst < 1e-5, "fuse_head0={fuse_head0} direct={direct_combine}: logits differ by {worst:.2e}");
            assert_eq!(dev.device().direct_fused_combines, if direct_combine { 3 * tokens.len() } else { 0 });

            npu_runner.reset();
            ref_runner.reset();
            let ga = npu_runner.generate(&mut dev, &[5, 9], 5, None, |_, _| {}).unwrap();
            let gb = ref_runner.generate(&mut direct, &[5, 9], 5, None, |_, _| {}).unwrap();
            assert_eq!(ga, gb);

            // --host-route fallback works cleanly on the same fused pack.
            dev.set_host_moe(true);
            assert!(!dev.fused_moe() && !dev.npu_moe());
            let before = dev.device().direct_fused_combines;
            let mut host_cmp = Runner::new(cfg.clone(), w.clone(), 32, 1).unwrap();
            ref_runner.reset();
            let x = host_cmp.step(&mut dev, 1).unwrap().to_vec();
            let y = ref_runner.step(&mut direct, 1).unwrap().to_vec();
            assert!(crate::ling3::rel_error(&x, &y) < 1e-5);
            assert_eq!(dev.device().direct_fused_combines, before);
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn session_device_runs_fused_combine_next_directly_in_device_memory() {
        let dir = scratch("small-fused-moe");
        let path = small_pack(&dir);
        let cfg = Config::load(&dir.join("hf")).unwrap().truncated(3).unwrap();
        let (h, top_k, width) = (cfg.hidden_size, cfg.num_experts_per_tok, cfg.kda_shape().width());
        let kda_row = cfg.kda_shape().row();
        let fused_in_vals = COMBINE_WEIGHT_PAD + h + (top_k + 1) * h;
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        for li in [1usize, 2] {
            let or_name = format!("l{li}_out_router.dxnn");
            let mut or_w = vec![0u8; 128];
            or_w[0] = (180 + li) as u8;
            crate::test_dxnn::write_scratch_dxnn(
                &dir.join(&or_name),
                4 * (width + h),
                4 * (cfg.num_experts + 2 * h),
                64,
                &or_w,
            );
            v["layers"][li]["out_router"] = serde_json::json!({"graph": or_name});

            let cn_name = format!("l{li}_combine_next.dxnn");
            let mut cn_w = vec![0u8; 128];
            cn_w[0] = (210 + li) as u8;
            // Layer 1 fuses KDA next projection (h + kda_row), layer 2 is final (h only).
            let cn_out = if li + 1 < cfg.num_hidden_layers { h + kda_row } else { h };
            crate::test_dxnn::write_scratch_dxnn(
                &dir.join(&cn_name),
                4 * fused_in_vals,
                4 * cn_out,
                64,
                &cn_w,
            );
            v["layers"][li]["combine_next"] = serde_json::json!({"graph": cn_name});
        }
        std::fs::write(&path, v.to_string()).unwrap();

        let (card, _guard, mut npu) = small_npu(&path, Groups { batch: true, packed: true, tails: false });
        assert!(npu.has_fused_moe() && npu.fused_moe());
        let cn1 = npu.combine_nexts[1].unwrap();
        let cn2 = npu.combine_nexts[2].unwrap();
        assert!(npu.device().can_moe_combine_next_direct(cn1));
        assert!(npu.device().can_moe_combine_next_direct(cn2));
        // Distinct output sizes get distinct arena places so Written::check never collides.
        assert_ne!(npu.device().fused_combine_direct[&cn1], npu.device().fused_combine_direct[&cn2]);

        let (_, combine_io) = npu.device().fused_combine_direct[&cn1];
        let t = npu.tables[1].clone().unwrap();
        let shared_graph = npu.proj[1][&Proj::Shared][0].0.graph;
        let members: Vec<(usize, Option<u64>)> =
            IDS.iter().map(|&e| (t.graph, Some(t.rows[e]))).chain([(shared_graph, None)]).collect();
        let x_planes = values(55, 2 * h, 0.5, 0.25);
        let mut ref_outs = Vec::new();
        for &(g, row) in &members {
            let mut y = vec![0.0; h];
            match row {
                Some(r) => npu.device_mut().run_rebound(g, r, &x_planes, &mut y).unwrap(),
                None => npu.device_mut().run(g, &x_planes, &mut y).unwrap(),
            }
            ref_outs.push(y);
        }
        let weights = [0.75f32, 0.5, 0.625, 0.625];
        let h1 = values(77, h, 0.5, 0.1);
        let mut out1 = vec![0.0; h + kda_row];
        let calls_before = card.lock().unwrap().executed_slots.len();
        npu.device_mut()
            .run_moe_combine_next_direct(&members, &x_planes, &weights, &h1, cn1, &mut out1)
            .unwrap();
        // Exactly two device executions: SKIP_OUT packed experts batch, then SKIP_IN combine_next.
        assert_eq!(card.lock().unwrap().executed_slots.len() - calls_before, 2);
        assert!(out1.iter().all(|v| v.is_finite()));
        {
            let c = card.lock().unwrap();
            let base = c.uploads.iter().map(|u| u.0).min().unwrap() as usize;
            let cio = base + combine_io as usize;
            let got_w: Vec<f32> = c.memory[cio..cio + 4 * weights.len()]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            assert_eq!(got_w, weights);
            let h1_off = cio + 4 * COMBINE_WEIGHT_PAD;
            let got_h1: Vec<f32> = c.memory[h1_off..h1_off + 4 * h]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            assert_eq!(got_h1, h1);
            for (j, want_y) in ref_outs.iter().enumerate() {
                let off = h1_off + 4 * h + j * 4 * h;
                let got_y: Vec<f32> = c.memory[off..off + 4 * h]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| f32::from_le_bytes(b))
                    .collect();
                assert_eq!(&got_y, want_y, "expert output {j} in fused combine_next input buffer");
            }
        }
        // Layer 2's combine_next (different output size) also runs cleanly without Written collision.
        let t2 = npu.tables[2].clone().unwrap();
        let shared2 = npu.proj[2][&Proj::Shared][0].0.graph;
        let members2: Vec<(usize, Option<u64>)> =
            IDS.iter().map(|&e| (t2.graph, Some(t2.rows[e]))).chain([(shared2, None)]).collect();
        let mut out2 = vec![0.0; h];
        npu.device_mut()
            .run_moe_combine_next_direct(&members2, &x_planes, &weights, &h1, cn2, &mut out2)
            .unwrap();
        assert!(out2.iter().all(|v| v.is_finite()));
        drop(npu);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn all_ling3_npu_ops_match_fp32_with_zero_host_compute() {
        let cfg = tiny_config();
        let w = tiny_weights(&cfg);
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        // Poison host embed, MoE router gates, and fused-away norms to prove they are untouched.
        let mut poisoned = w.clone();
        poisoned.embed.fill(0x7fc0); // BF16 quiet NaN
        poisoned.final_norm.fill(f32::NAN);
        for (i, l) in poisoned.layers.iter_mut().enumerate() {
            if i >= 2 {
                l.input_norm.fill(f32::NAN);
            }
            if let Some(r) = &mut l.router {
                l.post_norm.fill(f32::NAN);
                r.gate.fill(f32::NAN);
            }
        }
        let dir = scratch("all-npu-ops");
        let (_, mut fake, mut direct, bases) = pack_with_fused_moe(&dir, &cfg, &w, true);
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("ling3.json")).unwrap()).unwrap();

        let embed_base = 16u64 << 20;
        let row_bytes = (4 * h) as u64;
        for tok in 0..cfg.vocab_size {
            let row: Vec<f32> = w.embed[tok * h..(tok + 1) * h].iter().map(|&b| crate::kernels::bf16(b)).collect();
            fake.rows.insert(embed_base + tok as u64 * row_bytes, Op::EmbedRow(row));
        }

        // Append all 7 auxiliary NPU graphs in canonical Manifest::graphs() order.
        let g_tp = fake.graphs.len();
        fake.graphs.push(FakeGraph {
            op: Some(Op::TwoPlaneEncode { d: h }),
            k: None,
            io: (4 * (h + TWO_PLANE_PARAM_PAD), 8 * h),
        });
        v["two_plane_encode"] = serde_json::json!({"graph": "two_plane_encode.dxnn"});

        let g_add = fake.graphs.len();
        fake.graphs.push(FakeGraph { op: Some(Op::ResidualAdd { d: h }), k: None, io: (8 * h, 4 * h) });
        v["residual_add"] = serde_json::json!({"graph": "residual_add.dxnn"});

        let bal_k = h; // covers kda/mla_a/head (32), out (16), mla_q (8)
        let g_bal = fake.graphs.len();
        fake.graphs.push(FakeGraph {
            op: Some(Op::PlusBalance { k: bal_k }),
            k: None,
            io: (8 * bal_k, 4 * (PLUS_GAIN_PAD + bal_k)),
        });
        v["plus_balance"] = serde_json::json!({"graph": "plus_balance.dxnn"});

        let des_n = 64;
        let g_des = fake.graphs.len();
        fake.graphs.push(FakeGraph {
            op: Some(Op::PlusDescale { n: des_n }),
            k: None,
            io: (4 * (PLUS_GAIN_PAD + des_n), 4 * des_n),
        });
        v["plus_descale"] = serde_json::json!({"graph": "plus_descale.dxnn"});

        let g_emb = fake.graphs.len();
        fake.graphs.push(FakeGraph { op: None, k: None, io: (4 * EMBED_DUMMY_IN, 4 * h) });
        v["embed"] = serde_json::json!({"graph": "embed.dxnn"});

        let g_rms = fake.graphs.len();
        fake.graphs.push(FakeGraph { op: Some(Op::RmsNormDynamic { d: h, eps }), k: None, io: (8 * h, 4 * h) });
        v["rmsnorm"] = serde_json::json!({"graph": "rmsnorm.dxnn"});

        let g_am = fake.graphs.len();
        fake.graphs.push(FakeGraph {
            op: Some(Op::Argmax { vocab: cfg.vocab_size }),
            k: None,
            io: (4 * cfg.vocab_size.next_multiple_of(64), 4 * ARGMAX_OUT),
        });
        v["argmax"] = serde_json::json!({"graph": "argmax.dxnn"});

        std::fs::write(dir.join("ling3.json"), v.to_string()).unwrap();
        let m = Manifest::load(&dir.join("ling3.json")).unwrap();
        assert_eq!(m.aux_graph_count(), 7);
        assert_eq!(m.graphs().len(), fake.graphs.len());

        fake.direct_combine = true;
        let mut dev = DeviceNpu::new_with_embed(&m, &cfg, fake, &bases, Some(embed_base)).unwrap();
        assert!(dev.npu_embed() && dev.npu_norm() && dev.npu_residual() && dev.npu_argmax() && dev.fused_moe());

        let mut npu_runner = Runner::new(cfg.clone(), poisoned, 32, 1).unwrap();
        let mut ref_runner = Runner::new(cfg.clone(), w.clone(), 32, 1).unwrap();
        let ga = npu_runner.generate(&mut dev, &[5, 9, 2], 6, None, |_, _| {}).unwrap();
        let gb = ref_runner.generate(&mut direct, &[5, 9, 2], 6, None, |_, _| {}).unwrap();
        assert_eq!(ga, gb, "greedy tokens with zero host compute must match FP32 reference");

        // Every one of the 7 auxiliary NPU graphs actually executed during decode.
        for (name, g) in [
            ("two_plane_encode", g_tp),
            ("residual_add", g_add),
            ("plus_balance", g_bal),
            ("plus_descale", g_des),
            ("embed", g_emb),
            ("rmsnorm", g_rms),
            ("argmax", g_am),
        ] {
            assert!(dev.device().calls.get(&g).copied().unwrap_or(0) > 0, "{name} was never invoked");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn session_device_opens_and_runs_aux_graphs_and_rebound_embed() {
        let dir = scratch("small-aux-session");
        let path = small_pack(&dir);
        let cfg = Config::load(&dir.join("hf")).unwrap().truncated(3).unwrap();
        let (h, width) = (cfg.hidden_size, cfg.kda_shape().width());
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();

        let add_aux = |name: &str, in_vals: usize, out_vals: usize, wbytes: usize, tag: u8| {
            let mut wb = vec![0u8; wbytes];
            wb[0] = tag;
            crate::test_dxnn::write_scratch_dxnn(&dir.join(name), 4 * in_vals, 4 * out_vals, 64, &wb);
        };
        add_aux("two_plane.dxnn", h + TWO_PLANE_PARAM_PAD, 2 * h, 64, 101);
        add_aux("add.dxnn", 2 * h, h, 64, 102);
        add_aux("bal.dxnn", 2 * width, PLUS_GAIN_PAD + width, 64, 103);
        add_aux("des.dxnn", PLUS_GAIN_PAD + 64, 64, 64, 104);
        add_aux("embed.dxnn", EMBED_DUMMY_IN, h, 4 * h, 105);
        add_aux("rmsnorm.dxnn", 2 * h, h, 64, 106);
        add_aux("argmax.dxnn", cfg.vocab_size.next_multiple_of(64), ARGMAX_OUT, 64, 107);

        v["two_plane_encode"] = serde_json::json!({"graph": "two_plane.dxnn"});
        v["residual_add"] = serde_json::json!({"graph": "add.dxnn"});
        v["plus_balance"] = serde_json::json!({"graph": "bal.dxnn"});
        v["plus_descale"] = serde_json::json!({"graph": "des.dxnn"});
        v["embed"] = serde_json::json!({"graph": "embed.dxnn"});
        v["rmsnorm"] = serde_json::json!({"graph": "rmsnorm.dxnn"});
        v["argmax"] = serde_json::json!({"graph": "argmax.dxnn"});
        std::fs::write(&path, v.to_string()).unwrap();

        let (_card, _guard, mut npu) = small_npu(&path, Groups { batch: true, packed: true, tails: false });
        assert!(npu.npu_embed() && npu.npu_norm() && npu.npu_residual() && npu.npu_argmax());
        let mut hidden = vec![0.0; h];
        npu.embed(3, &mut hidden).unwrap();
        assert!(hidden.iter().all(|x| x.is_finite()));
        let mut normed = vec![0.0; h];
        npu.rmsnorm(&hidden, &vec![1.0; h], &mut normed).unwrap();
        assert!(normed.iter().all(|x| x.is_finite()));
        let mut sum = vec![0.0; h];
        npu.residual_add(&hidden, &normed, &mut sum).unwrap();
        assert!(sum.iter().all(|x| x.is_finite()));
        let mut dense_out = vec![0.0; h];
        npu.proj(0, Proj::Dense, &normed, &mut dense_out).unwrap();
        assert!(dense_out.iter().all(|x| x.is_finite()));
        let mut out_proj = vec![0.0; h];
        npu.proj(0, Proj::Out, &vec![0.1; width], &mut out_proj).unwrap();
        assert!(out_proj.iter().all(|x| x.is_finite()));
        drop(npu);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
