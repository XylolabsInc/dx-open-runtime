// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Published-format Whisper manifest, decoder, legacy one-core encoder, and unified single-session runner.
//!
//! Arithmetic and operation order:
//! - LayerNorm accumulates mean and variance in FP64, casts `inv` and `x - mean` to FP32, then applies `w` and `b`.
//! - Block Walsh-Hadamard rotation reuses [`super::hadamard128_row`] for block size 128.
//! - Cross-attention K/V caches are stored as IEEE-754 FP16 (`u16`), unpacked via [`crate::kernels::f16`],
//!   scored with 8-lane FMA + [`crate::kernels::hsum8`], and softmaxed per `(head, chunk)` with
//!   [`crate::kernels::exp_cephes`] on 8-element blocks and libm `exp` on tails.
//! - Self-attention scores use two 8-lane FMA accumulators reduced via [`crate::kernels::hsum8`] (when
//!   `head_dim` is a multiple of 16) and libm `exp`.
//! - Unfused decoder MLP uses [`super::gelu_exact_f32`]; fused MLP runs on the NPU.

use super::mel::{MEL_FRAMES, MelExtractor, N_FREQ, to_channel_major};
use super::{
    CORES, ENV_WHISPER_BATCH3, SimdCap, WhisperDims, WhisperInputMode, WhisperLayerAux, WhisperPack,
    WhisperSessionBackend, encode_with_host_dump, fast_host_level_with, gelu_exact_f32, hadamard128_row,
};
use crate::kernels::{argmax, exp_cephes, f16, hsum8};
use crate::paths::{PathReceipt, host_math};
use crate::{Error, Residency, Result, Submission, pool};
use dx_rt::{DType, Model, PathSwitch, Session, SessionPlan};
use rayon::ThreadPool;
use rayon::prelude::*;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Encoder output time steps for one 30-second Whisper window.
pub const ENC_FRAMES: usize = 1500;
/// Row chunk size compiled into the three-core encoder graphs (`1500 / 125 = 12`).
pub const THREE_CORE_CHUNK_ROWS: usize = 125;

/// Encoder graph set selected automatically from the files in the pack directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderKind {
    /// New three-core encoder under `PACK/encoder/{graphs,source}` alongside `PACK/graphs/dec.*.dxnn`.
    ThreeCore,
    /// Published one-core encoder graphs (`enc.front`, `enc.l00.attn`..`enc.l31.mlp`) listed in `manifest.txt`.
    Legacy,
}

impl EncoderKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::ThreeCore => "three-core",
            Self::Legacy => "legacy",
        }
    }
}

/// Parsed `manifest.txt` and `host.f32` of a Whisper pack.
#[derive(Clone, Debug)]
pub struct WhisperManifest {
    pub dir: PathBuf,
    pub model: String,
    pub n_mels: usize,
    pub d: usize,
    pub enc_layers: usize,
    pub enc_heads: usize,
    pub dec_layers: usize,
    pub dec_heads: usize,
    pub vocab: usize,
    pub max_pos: usize,
    pub ffn: usize,
    pub dec_ffn: usize,
    pub head_shards: usize,
    pub shard_rows: usize,
    pub eot: i32,
    pub rot_enc: usize,
    pub rot_dec: usize,
    pub ckv_groups: Vec<(usize, usize)>,
    pub prompt: Vec<i32>,
    pub suppress: Vec<i32>,
    pub begin_suppress: Vec<i32>,
    pub graphs: Vec<(String, PathBuf)>,
    pub gidx: BTreeMap<String, usize>,
    pub host: BTreeMap<String, (usize, usize)>,
    pub hostdata: Vec<f32>,
    pub encoder_kind: EncoderKind,
    pub encoder_dir: Option<PathBuf>,
}

impl WhisperManifest {
    /// Load and validate a pack directory, detecting three-core vs legacy encoder from its files.
    pub fn load(dir: &Path) -> Result<Self> {
        if !dir.is_dir() {
            return Err(Error::invalid(format!("wrong pack: {} is not a directory", dir.display())));
        }
        let manifest_path = dir.join("manifest.txt");
        let text = std::fs::read_to_string(&manifest_path)
            .map_err(|e| Error::invalid(format!("wrong pack: missing manifest.txt in {}: {e}", dir.display())))?;
        let host_path = dir.join("host.f32");
        let hostdata = read_f32_file(&host_path, None)
            .map_err(|e| Error::invalid(format!("wrong pack: cannot read host.f32: {e}")))?;

        let enc_dir = dir.join("encoder");
        let has_three_core = enc_dir.exists();
        if has_three_core {
            check_three_core_dir(&enc_dir, dir)?;
        }
        let manifest = Self::parse(dir, &text, hostdata, if has_three_core { Some(enc_dir) } else { None })?;

        for required in ["embed.f32", "pos.f32", "mel_filters.f32"] {
            let path = dir.join(required);
            if !path.is_file() {
                return Err(Error::invalid(format!("wrong pack: missing {required} in {}", dir.display())));
            }
        }
        // Check that every graph that will be loaded exists on disk before opening the device.
        if let Some(ref enc_dir) = manifest.encoder_dir {
            let graphs_dir = enc_dir.join("graphs");
            for l in 0..manifest.enc_layers {
                for suffix in ["q", "k", "v", "o", "mlp"] {
                    let p = graphs_dir.join(format!("enc_l{l:02}_{suffix}.dxnn"));
                    if !p.is_file() {
                        return Err(Error::invalid(format!(
                            "wrong pack: incomplete encoder/ in {}: missing {}",
                            dir.display(),
                            p.display()
                        )));
                    }
                }
            }
            for (_, path) in manifest.decoder_graph_entries() {
                if !path.is_file() {
                    return Err(Error::invalid(format!("wrong pack: missing decoder graph {}", path.display())));
                }
            }
        } else {
            for (_, path) in &manifest.graphs {
                if !path.is_file() {
                    return Err(Error::invalid(format!("wrong pack: missing graph {}", path.display())));
                }
            }
        }
        Ok(manifest)
    }

    /// Parse `manifest.txt` text against `hostdata` without touching the card.
    pub fn parse(dir: &Path, text: &str, hostdata: Vec<f32>, encoder_dir: Option<PathBuf>) -> Result<Self> {
        let mut model = String::new();
        let mut dims: Option<[usize; 12]> = None;
        let mut eot: Option<i32> = None;
        let (mut rot_enc, mut rot_dec) = (0usize, 0usize);
        let mut ckv_groups = Vec::new();
        let (mut prompt, mut suppress, mut begin_suppress) = (Vec::new(), Vec::new(), Vec::new());
        let mut graphs = Vec::new();
        let mut gidx = BTreeMap::new();
        let mut host = BTreeMap::new();

        for (line_no, raw) in text.lines().enumerate() {
            let mut parts = raw.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let parse_usize = |s: Option<&str>, field: &str| -> Result<usize> {
                s.ok_or_else(|| Error::invalid(format!("wrong pack: manifest line {}: missing {field}", line_no + 1)))?
                    .parse::<usize>()
                    .map_err(|_| Error::invalid(format!("wrong pack: manifest line {}: invalid {field}", line_no + 1)))
            };
            let parse_i32 = |s: Option<&str>, field: &str| -> Result<i32> {
                s.ok_or_else(|| Error::invalid(format!("wrong pack: manifest line {}: missing {field}", line_no + 1)))?
                    .parse::<i32>()
                    .map_err(|_| Error::invalid(format!("wrong pack: manifest line {}: invalid {field}", line_no + 1)))
            };
            match key {
                "model" => {
                    model = parts
                        .next()
                        .ok_or_else(|| {
                            Error::invalid(format!("wrong pack: manifest line {}: missing model", line_no + 1))
                        })?
                        .to_owned();
                }
                "dims" => {
                    let mut vals = [0usize; 12];
                    for v in &mut vals {
                        *v = parse_usize(parts.next(), "dims")?;
                    }
                    dims = Some(vals);
                }
                "eot" => eot = Some(parse_i32(parts.next(), "eot")?),
                "rot" => {
                    rot_enc = parse_usize(parts.next(), "rot_enc")?;
                    rot_dec = parse_usize(parts.next(), "rot_dec")?;
                }
                "ckvgroup" => {
                    let id = parse_usize(parts.next(), "ckvgroup id")?;
                    let first = parse_usize(parts.next(), "ckvgroup first")?;
                    let count = parse_usize(parts.next(), "ckvgroup count")?;
                    if id != ckv_groups.len() {
                        return Err(Error::invalid(format!(
                            "wrong pack: manifest line {}: ckvgroup id {id} out of order (expected {})",
                            line_no + 1,
                            ckv_groups.len()
                        )));
                    }
                    ckv_groups.push((first, count));
                }
                "prompt" => {
                    prompt = parts
                        .map(|s| {
                            s.parse::<i32>().map_err(|_| {
                                Error::invalid(format!(
                                    "wrong pack: manifest line {}: invalid prompt token",
                                    line_no + 1
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                }
                "suppress" => {
                    suppress = parts
                        .map(|s| {
                            s.parse::<i32>().map_err(|_| {
                                Error::invalid(format!(
                                    "wrong pack: manifest line {}: invalid suppress token",
                                    line_no + 1
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                }
                "begin_suppress" => {
                    begin_suppress = parts
                        .map(|s| {
                            s.parse::<i32>().map_err(|_| {
                                Error::invalid(format!(
                                    "wrong pack: manifest line {}: invalid begin_suppress token",
                                    line_no + 1
                                ))
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                }
                "graph" => {
                    let name = parts
                        .next()
                        .ok_or_else(|| {
                            Error::invalid(format!("wrong pack: manifest line {}: missing graph name", line_no + 1))
                        })?
                        .to_owned();
                    let rel = parts.next().ok_or_else(|| {
                        Error::invalid(format!("wrong pack: manifest line {}: missing graph path", line_no + 1))
                    })?;
                    if gidx.contains_key(&name) {
                        return Err(Error::invalid(format!(
                            "wrong pack: manifest line {}: duplicate graph {name}",
                            line_no + 1
                        )));
                    }
                    gidx.insert(name.clone(), graphs.len());
                    graphs.push((name, dir.join(rel)));
                }
                "host" => {
                    let name = parts
                        .next()
                        .ok_or_else(|| {
                            Error::invalid(format!("wrong pack: manifest line {}: missing host name", line_no + 1))
                        })?
                        .to_owned();
                    let offset = parse_usize(parts.next(), "host offset")?;
                    let count = parse_usize(parts.next(), "host count")?;
                    host.insert(name, (offset, count));
                }
                _ => {}
            }
        }

        let [
            n_mels,
            d,
            enc_layers,
            enc_heads,
            dec_layers,
            dec_heads,
            vocab,
            max_pos,
            ffn,
            dec_ffn,
            head_shards,
            shard_rows,
        ] = dims.ok_or_else(|| Error::invalid(format!("wrong pack: missing dims line in {}", dir.display())))?;
        let eot = eot.ok_or_else(|| Error::invalid(format!("wrong pack: missing eot line in {}", dir.display())))?;
        if model.is_empty() {
            model = "whisper".to_owned();
        }
        let encoder_kind = if encoder_dir.is_some() { EncoderKind::ThreeCore } else { EncoderKind::Legacy };
        let manifest = Self {
            dir: dir.to_path_buf(),
            model,
            n_mels,
            d,
            enc_layers,
            enc_heads,
            dec_layers,
            dec_heads,
            vocab,
            max_pos,
            ffn,
            dec_ffn,
            head_shards,
            shard_rows,
            eot,
            rot_enc,
            rot_dec,
            ckv_groups,
            prompt,
            suppress,
            begin_suppress,
            graphs,
            gidx,
            host,
            hostdata,
            encoder_kind,
            encoder_dir,
        };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validate dimensions, prompt, host tensor bounds, and graph completeness.
    pub fn validate(&self) -> Result<()> {
        if self.n_mels == 0
            || self.d == 0
            || self.enc_layers == 0
            || self.enc_heads == 0
            || !self.d.is_multiple_of(self.enc_heads)
            || self.dec_layers == 0
            || self.dec_heads == 0
            || !self.d.is_multiple_of(self.dec_heads)
            || self.vocab == 0
            || self.max_pos == 0
            || self.ffn == 0
            || self.dec_ffn == 0
            || self.head_shards == 0
            || self.shard_rows == 0
        {
            return Err(Error::invalid("wrong pack: invalid Whisper manifest dimensions"));
        }
        let dh = self.d / self.dec_heads;
        if !dh.is_multiple_of(8) || dh > 64 {
            return Err(Error::invalid(format!("wrong pack: decoder head dim {dh} must be 8..=64 in steps of 8")));
        }
        let head_total = self
            .head_shards
            .checked_mul(self.shard_rows)
            .ok_or_else(|| Error::invalid("wrong pack: head_shards * shard_rows overflow"))?;
        if head_total < self.vocab {
            return Err(Error::invalid("wrong pack: head_shards * shard_rows < vocab"));
        }
        let d2 = self.d.checked_mul(2).ok_or_else(|| Error::invalid("wrong pack: 2 * d overflow"))?;
        let d3 = self.d.checked_mul(3).ok_or_else(|| Error::invalid("wrong pack: 3 * d overflow"))?;
        self.max_pos.checked_mul(self.d).ok_or_else(|| Error::invalid("wrong pack: max_pos * d overflow"))?;
        self.vocab.checked_mul(self.d).ok_or_else(|| Error::invalid("wrong pack: vocab * d overflow"))?;
        N_FREQ.checked_mul(self.n_mels).ok_or_else(|| Error::invalid("wrong pack: N_FREQ * n_mels overflow"))?;
        MEL_FRAMES
            .checked_mul(self.n_mels)
            .ok_or_else(|| Error::invalid("wrong pack: MEL_FRAMES * n_mels overflow"))?;
        ENC_FRAMES.checked_mul(self.d).ok_or_else(|| Error::invalid("wrong pack: ENC_FRAMES * d overflow"))?;
        self.enc_layers
            .checked_mul(WhisperDims::graphs_per_layer())
            .ok_or_else(|| Error::invalid("wrong pack: enc_layers overflow"))?;
        if self.prompt.is_empty() {
            return Err(Error::invalid("wrong pack: manifest has an empty prompt"));
        }
        if self.prompt.iter().any(|&t| t < 0 || t as usize >= self.vocab) {
            return Err(Error::invalid("wrong pack: prompt token out of vocabulary range"));
        }
        if self.eot < 0 || self.eot as usize >= self.vocab {
            return Err(Error::invalid("wrong pack: eot token out of vocabulary range"));
        }
        if self.rot_enc > 0 && (!self.rot_enc.is_power_of_two() || !self.d.is_multiple_of(self.rot_enc)) {
            return Err(Error::invalid(format!("wrong pack: invalid rot_enc {}", self.rot_enc)));
        }
        if self.rot_dec > 0 && (!self.rot_dec.is_power_of_two() || !self.d.is_multiple_of(self.rot_dec)) {
            return Err(Error::invalid(format!("wrong pack: invalid rot_dec {}", self.rot_dec)));
        }
        if self.encoder_kind == EncoderKind::Legacy {
            if !self.gidx.contains_key("enc.front") {
                return Err(Error::invalid(format!(
                    "wrong pack: {} has neither encoder/ (three-core encoder) nor enc.front/enc.l* graphs in manifest.txt",
                    self.dir.display()
                )));
            }
            for l in 0..self.enc_layers {
                for half in ["attn", "mlp"] {
                    let name = format!("enc.l{l:02}.{half}");
                    if !self.gidx.contains_key(&name) {
                        return Err(Error::invalid(format!("wrong pack: missing legacy encoder graph {name}")));
                    }
                }
                for (suffix, expect) in [
                    ("ln1.w", self.d),
                    ("ln1.b", self.d),
                    ("r1", self.d),
                    ("ln2.w", self.d),
                    ("ln2.b", self.d),
                    ("r2", self.d),
                ] {
                    self.host_range(&format!("enc.l{l}.{suffix}"), expect)?;
                }
            }
            self.host_range("enc.final.w", self.d)?;
            self.host_range("enc.final.b", self.d)?;
        }
        // Validate decoder graphs and host tensors.
        let dec_entries = self.decoder_graph_entries();
        let dec_map: BTreeMap<&str, usize> =
            dec_entries.iter().enumerate().map(|(i, (name, _))| (name.as_str(), i)).collect();
        let require_dec = |name: &str| -> Result<usize> {
            dec_map
                .get(name)
                .copied()
                .ok_or_else(|| Error::invalid(format!("wrong pack: missing decoder graph {name}")))
        };
        if self.ckv_groups.is_empty() {
            for l in 0..self.dec_layers {
                require_dec(&format!("dec.l{l:02}.ckv"))?;
                let p = format!("dec.l{l}.ckv");
                self.host_range(&format!("{p}.s"), self.d)?;
                self.host_range(&format!("{p}.r"), d2)?;
                self.host_range(&format!("{p}.b"), d2)?;
            }
        } else {
            let mut covered = vec![false; self.dec_layers];
            for (gi, &(l0, n)) in self.ckv_groups.iter().enumerate() {
                let Some(end) = l0.checked_add(n).filter(|&end| n > 0 && end <= self.dec_layers) else {
                    return Err(Error::invalid(format!("wrong pack: invalid ckvgroup {gi} ({l0}, {n})")));
                };
                for slot in &mut covered[l0..end] {
                    if *slot {
                        return Err(Error::invalid(format!(
                            "wrong pack: ckvgroup {gi} ({l0}, {n}) overlaps an earlier group"
                        )));
                    }
                    *slot = true;
                }
                require_dec(&format!("dec.ckvg{gi:02}"))?;
                let c = d2
                    .checked_mul(n)
                    .ok_or_else(|| Error::invalid(format!("wrong pack: ckvgroup {gi} channel count overflow")))?;
                let p = format!("dec.ckvg{gi}");
                self.host_range(&format!("{p}.s"), self.d)?;
                self.host_range(&format!("{p}.r"), c)?;
                self.host_range(&format!("{p}.b"), c)?;
            }
            if covered.iter().any(|&ok| !ok) {
                return Err(Error::invalid("wrong pack: ckvgroup entries do not cover all decoder layers"));
            }
        }
        for l in 0..self.dec_layers {
            for s in ["qkv", "o", "cq", "co"] {
                require_dec(&format!("dec.l{l:02}.{s}"))?;
            }
            let p = format!("dec.l{l}");
            self.host_range(&format!("{p}.ln1.w"), self.d)?;
            self.host_range(&format!("{p}.ln1.b"), self.d)?;
            self.host_range(&format!("{p}.qkv.r"), d3)?;
            self.host_range(&format!("{p}.qkv.b"), d3)?;
            self.host_range(&format!("{p}.o.s"), self.d)?;
            self.host_range(&format!("{p}.o.r"), self.d)?;
            self.host_range(&format!("{p}.o.b"), self.d)?;
            self.host_range(&format!("{p}.ln2.w"), self.d)?;
            self.host_range(&format!("{p}.ln2.b"), self.d)?;
            self.host_range(&format!("{p}.cq.r"), self.d)?;
            self.host_range(&format!("{p}.cq.b"), self.d)?;
            self.host_range(&format!("{p}.co.s"), self.d)?;
            self.host_range(&format!("{p}.co.r"), self.d)?;
            self.host_range(&format!("{p}.co.b"), self.d)?;
            self.host_range(&format!("{p}.ln3.w"), self.d)?;
            self.host_range(&format!("{p}.ln3.b"), self.d)?;
            if dec_map.contains_key(format!("dec.l{l:02}.mlp").as_str()) {
                self.host_range(&format!("{p}.mlp.r"), self.d)?;
                self.host_range(&format!("{p}.mlp.b"), self.d)?;
                if self.has_host(&format!("{p}.mlp.c")) {
                    self.host_range(&format!("{p}.mlp.c"), self.d)?;
                }
            } else {
                require_dec(&format!("dec.l{l:02}.fc1"))?;
                require_dec(&format!("dec.l{l:02}.fc2"))?;
                self.host_range(&format!("{p}.fc1.r"), self.dec_ffn)?;
                self.host_range(&format!("{p}.fc1.b"), self.dec_ffn)?;
                self.host_range(&format!("{p}.fc2.s"), self.dec_ffn)?;
                self.host_range(&format!("{p}.fc2.r"), self.d)?;
                self.host_range(&format!("{p}.fc2.b"), self.d)?;
                if self.rot_dec > 0 && !self.dec_ffn.is_multiple_of(self.rot_dec) {
                    return Err(Error::invalid("wrong pack: dec_ffn is not divisible by rot_dec"));
                }
            }
        }
        self.host_range("dec.final.w", self.d)?;
        self.host_range("dec.final.b", self.d)?;
        self.host_range("dec.head.r", head_total)?;
        let head0 = require_dec("dec.head00")?;
        for s in 1..self.head_shards {
            let idx = require_dec(&format!("dec.head{s:02}"))?;
            if idx != head0 + s {
                return Err(Error::invalid("wrong pack: head shards are not consecutive graphs in manifest.txt"));
            }
        }
        Ok(())
    }

    pub fn has_host(&self, name: &str) -> bool {
        self.host.contains_key(name)
    }

    pub fn host_range(&self, name: &str, expect: usize) -> Result<Range<usize>> {
        let &(off, count) =
            self.host.get(name).ok_or_else(|| Error::invalid(format!("wrong pack: missing host tensor {name}")))?;
        if count != expect {
            return Err(Error::invalid(format!("wrong pack: host tensor {name} length {count} != expected {expect}")));
        }
        let end = off.checked_add(count).filter(|&end| end <= self.hostdata.len()).ok_or_else(|| {
            Error::invalid(format!("wrong pack: host tensor {name} range {off}..+{count} exceeds host.f32"))
        })?;
        Ok(off..end)
    }

    /// Graphs from `manifest.txt` that belong to the decoder (excludes `enc.*` when `ThreeCore`).
    pub fn decoder_graph_entries(&self) -> Vec<(String, PathBuf)> {
        if self.encoder_kind == EncoderKind::ThreeCore {
            self.graphs.iter().filter(|(name, _)| !name.starts_with("enc.")).cloned().collect()
        } else {
            self.graphs.clone()
        }
    }

    /// Build [`WhisperDims`] matching this manifest for the three-core encoder.
    pub fn three_core_dims(&self) -> WhisperDims {
        WhisperDims {
            enc_layers: self.enc_layers,
            dec_layers: self.dec_layers,
            d_model: self.d,
            f_model: self.ffn,
            heads: self.enc_heads,
            head_dim: self.d / self.enc_heads,
            mel_bins: self.n_mels,
            enc_frames: ENC_FRAMES,
            chunk_rows: THREE_CORE_CHUNK_ROWS,
        }
    }
}

fn check_three_core_dir(enc_dir: &Path, pack_dir: &Path) -> Result<()> {
    if !enc_dir.is_dir() {
        return Err(Error::invalid(format!("wrong pack: {} exists but is not a directory", enc_dir.display())));
    }
    for sub in ["source", "graphs"] {
        let p = enc_dir.join(sub);
        if !p.is_dir() {
            return Err(Error::invalid(format!(
                "wrong pack: incomplete encoder/ in {}: missing {sub}/ directory",
                pack_dir.display()
            )));
        }
    }
    Ok(())
}

fn check_f32_graph(name: &str, m: &Model, expect_in: usize, expect_out: usize) -> Result<()> {
    let ([inp], [out]) = (m.inputs.as_slice(), m.outputs.as_slice()) else {
        return Err(Error::invalid(format!(
            "wrong pack: graph {name} has {} input(s) and {} output(s), expected 1 F32 input ({expect_in}) and 1 F32 output ({expect_out})",
            m.inputs.len(),
            m.outputs.len(),
        )));
    };
    if inp.dtype != DType::F32 || out.dtype != DType::F32 {
        return Err(Error::invalid(format!(
            "wrong pack: graph {name} has {:?} input ({}) and {:?} output ({}), expected F32 input ({expect_in}) and F32 output ({expect_out})",
            inp.dtype,
            inp.elements(),
            out.dtype,
            out.elements(),
        )));
    }
    let found_in = inp.elements();
    if found_in != expect_in {
        return Err(Error::invalid(format!(
            "wrong pack: graph {name} input has {found_in} elements, expected {expect_in}"
        )));
    }
    let found_out = out.elements();
    if found_out != expect_out {
        return Err(Error::invalid(format!(
            "wrong pack: graph {name} output has {found_out} elements, expected {expect_out}"
        )));
    }
    Ok(())
}

/// Validate every decoder (and, for legacy packs, encoder) graph in `models` against `manifest`
/// before uploading anything to the device.
pub(crate) fn validate_manifest_graphs(
    manifest: &WhisperManifest,
    entries: &[(String, PathBuf)],
    models: &[Model],
    t_frames: usize,
    include_legacy_enc: bool,
) -> Result<()> {
    if entries.len() != models.len() {
        return Err(Error::invalid(format!(
            "wrong pack: model count {} != manifest graph count {}",
            models.len(),
            entries.len()
        )));
    }
    let index: BTreeMap<&str, usize> = entries.iter().enumerate().map(|(i, (n, _))| (n.as_str(), i)).collect();
    let check = |name: &str, expect_in: usize, expect_out: usize| -> Result<()> {
        let &idx = index.get(name).ok_or_else(|| Error::invalid(format!("wrong pack: missing graph {name}")))?;
        check_f32_graph(name, &models[idx], expect_in, expect_out)
    };
    let d = manifest.d;
    let enc_elems =
        t_frames.checked_mul(d).ok_or_else(|| Error::invalid("wrong pack: encoder tensor element count overflow"))?;
    let mel_frames = t_frames.checked_mul(2).ok_or_else(|| Error::invalid("wrong pack: mel frame count overflow"))?;
    if include_legacy_enc {
        let mel_elems = manifest
            .n_mels
            .checked_mul(mel_frames)
            .ok_or_else(|| Error::invalid("wrong pack: mel tensor element count overflow"))?;
        check("enc.front", mel_elems, enc_elems)?;
        for l in 0..manifest.enc_layers {
            check(&format!("enc.l{l:02}.attn"), enc_elems, enc_elems)?;
            check(&format!("enc.l{l:02}.mlp"), enc_elems, enc_elems)?;
        }
    }
    if manifest.ckv_groups.is_empty() {
        let ckv_out = enc_elems
            .checked_mul(2)
            .ok_or_else(|| Error::invalid("wrong pack: cross-KV output element count overflow"))?;
        for l in 0..manifest.dec_layers {
            check(&format!("dec.l{l:02}.ckv"), enc_elems, ckv_out)?;
        }
    } else {
        for (gi, &(_, n)) in manifest.ckv_groups.iter().enumerate() {
            let ckv_out = enc_elems
                .checked_mul(2)
                .and_then(|v| v.checked_mul(n))
                .ok_or_else(|| Error::invalid("wrong pack: cross-KV group output element count overflow"))?;
            check(&format!("dec.ckvg{gi:02}"), enc_elems, ckv_out)?;
        }
    }
    let d3 = d.checked_mul(3).ok_or_else(|| Error::invalid("wrong pack: QKV width overflow"))?;
    for l in 0..manifest.dec_layers {
        check(&format!("dec.l{l:02}.qkv"), d, d3)?;
        check(&format!("dec.l{l:02}.o"), d, d)?;
        check(&format!("dec.l{l:02}.cq"), d, d)?;
        check(&format!("dec.l{l:02}.co"), d, d)?;
        let mlp_name = format!("dec.l{l:02}.mlp");
        if index.contains_key(mlp_name.as_str()) {
            check(&mlp_name, d, d)?;
        } else {
            check(&format!("dec.l{l:02}.fc1"), d, manifest.dec_ffn)?;
            check(&format!("dec.l{l:02}.fc2"), manifest.dec_ffn, d)?;
        }
    }
    for s in 0..manifest.head_shards {
        check(&format!("dec.head{s:02}"), d, manifest.shard_rows)?;
    }
    Ok(())
}

/// Load the three-core encoder host weights from `PACK/encoder/source` using `manifest`'s dimensions.
pub fn load_three_core_encoder_pack(enc_dir: &Path, manifest: &WhisperManifest) -> Result<WhisperPack> {
    let source = enc_dir.join("source");
    let dims = manifest.three_core_dims();
    dims.validate()?;
    let mut layers = Vec::with_capacity(dims.enc_layers);
    let dynamic = WhisperInputMode::DynamicOnePlane { inv: 127.0, off: 0.0 };
    for index in 0..dims.enc_layers {
        let folder = source.join(format!("l{index:02}"));
        let load = |name: &str| read_f32_file(&folder.join(format!("{name}.f32")), None);
        let params = load("params")?;
        // The second value belongs to a zero-point grid that these graphs do not use. Their MLP input is
        // symmetric: with an offset the encoder output no longer matches the reference.
        let &[inv_x, _] = params.as_slice() else {
            return Err(Error::invalid(format!("wrong pack: invalid params.f32 for encoder layer {index}")));
        };
        layers.push(WhisperLayerAux {
            ln1_w: load("ln1.weight")?,
            ln1_b: load("ln1.bias")?,
            ln2_w: load("ln2.weight")?,
            ln2_b: load("ln2.bias")?,
            qkv_in_scale: load("qkv.input-scale")?,
            o_in_scale: load("out.input-scale")?,
            mlp_in_scale: load("mlp.input-scale")?,
            b_q: load("q.bias")?,
            b_k: load("k.bias")?,
            b_v: load("v.bias")?,
            b_o: load("o.bias")?,
            b_mlp: Vec::new(),
            hadamard_qkv: true,
            hadamard_o: true,
            hadamard_mlp: true,
            qkv_mode: dynamic,
            o_mode: dynamic,
            mlp_mode: WhisperInputMode::StaticOnePlane { inv_x, off_x: 0.0 },
        });
    }
    let load = |name: &str| read_f32_file(&source.join(format!("{name}.f32")), None);
    let pack = WhisperPack {
        dims,
        conv1_w: load("conv1.weight")?,
        conv1_b: load("conv1.bias")?,
        conv2_w: load("conv2.weight")?,
        conv2_b: load("conv2.bias")?,
        pos_emb: load("position")?,
        ln_post_w: load("final.weight")?,
        ln_post_b: load("final.bias")?,
        layers,
    };
    pack.validate()?;
    Ok(pack)
}

/// Read a raw little-endian FP32 file, checking an optional element count.
pub fn read_f32_file(path: &Path, expect: Option<usize>) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
    let (words, tail) = bytes.as_chunks::<4>();
    if !tail.is_empty() {
        return Err(Error::invalid(format!("{} byte length {} is not a multiple of 4", path.display(), bytes.len())));
    }
    if let Some(n) = expect
        && words.len() != n
    {
        return Err(Error::invalid(format!("size mismatch {}: {} != {n}", path.display(), words.len())));
    }
    Ok(words.iter().map(|&w| f32::from_le_bytes(w)).collect())
}

// ---------------------------------------------------------------- host math

/// Round `f32` to IEEE-754 binary16 (round-to-nearest-even), matching x86 F16C `_mm256_cvtps_ph(_, 0)`.
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return if frac == 0 { sign | 0x7c00 } else { sign | 0x7e00 | ((frac >> 13) as u16) };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -14 {
        if unbiased < -25 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let total = (13 + (-14 - unbiased)) as u32;
        let half = 1u32 << (total - 1);
        let mask = (1u32 << total) - 1;
        let rem = mant & mask;
        let mut sub = mant >> total;
        if rem > half || (rem == half && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }
    let half_exp = (unbiased + 15) as u32;
    let rem = frac & 0x1fff;
    let mut mant = frac >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) {
        mant += 1;
        if mant == 0x0400 {
            let next_exp = half_exp + 1;
            return if next_exp >= 31 { sign | 0x7c00 } else { sign | ((next_exp as u16) << 10) };
        }
    }
    sign | ((half_exp as u16) << 10) | (mant as u16)
}

/// In-place normalized fast Walsh-Hadamard transform on consecutive blocks of `block` (power of two).
pub fn fwht_blocks(x: &mut [f32], block: usize) {
    if block <= 1 {
        return;
    }
    if block == 128 {
        hadamard128_row(x);
        return;
    }
    let sc = 1.0f32 / (block as f32).sqrt();
    for chunk in x.chunks_exact_mut(block) {
        let mut len = 1usize;
        while len < block {
            for i in (0..block).step_by(2 * len) {
                for j in i..i + len {
                    let a = chunk[j];
                    let c = chunk[j + len];
                    chunk[j] = a + c;
                    chunk[j + len] = a - c;
                }
            }
            len <<= 1;
        }
        for v in chunk.iter_mut() {
            *v *= sc;
        }
    }
}

#[inline]
fn layernorm_row(xi: &[f32], yi: &mut [f32], w: &[f32], b: &[f32]) {
    let d = xi.len();
    let mut m = 0.0f64;
    for &v in xi {
        m += f64::from(v);
    }
    m /= d as f64;
    let mut v = 0.0f64;
    for &x in xi {
        let t = f64::from(x) - m;
        v += t * t;
    }
    let inv = (1.0f64 / (v / d as f64 + 1e-5f64).sqrt()) as f32;
    for (((o, &x), &wj), &bj) in yi.iter_mut().zip(xi).zip(w).zip(b) {
        *o = ((f64::from(x) - m) as f32) * inv * wj + bj;
    }
}

/// Row-wise LayerNorm.
pub fn layernorm_rows(
    pool: Option<&ThreadPool>,
    x: &[f32],
    y: &mut [f32],
    rows: usize,
    d: usize,
    w: &[f32],
    b: &[f32],
) {
    let total = rows * d;
    if rows > 64
        && let Some(pool) = pool
    {
        pool.install(|| {
            y[..total]
                .par_chunks_exact_mut(d)
                .zip(x[..total].par_chunks_exact(d))
                .for_each(|(yi, xi)| layernorm_row(xi, yi, w, b));
        });
    } else {
        for (yi, xi) in y[..total].chunks_exact_mut(d).zip(x[..total].chunks_exact(d)) {
            layernorm_row(xi, yi, w, b);
        }
    }
}

/// Mask suppressed tokens to `-inf` and return the greedy argmax token ID.
pub fn argmax_masked(logits: &mut [f32], suppress: &[i32], begin_suppress: Option<&[i32]>) -> i32 {
    for &s in suppress {
        if s >= 0 && (s as usize) < logits.len() {
            logits[s as usize] = f32::NEG_INFINITY;
        }
    }
    if let Some(begin) = begin_suppress {
        for &s in begin {
            if s >= 0 && (s as usize) < logits.len() {
                logits[s as usize] = f32::NEG_INFINITY;
            }
        }
    }
    argmax(logits) as i32
}

/// Self-attention dot product: two 8-lane FMA accumulators reduced via `hsum8`.
#[inline]
fn dot_self_attn(q: &[f32], k: &[f32]) -> f32 {
    if q.len().is_multiple_of(16) {
        let mut a0 = [0.0f32; 8];
        let mut a1 = [0.0f32; 8];
        for (qc, kc) in q.as_chunks::<16>().0.iter().zip(k.as_chunks::<16>().0) {
            for l in 0..8 {
                a0[l] = qc[l].mul_add(kc[l], a0[l]);
                a1[l] = qc[l + 8].mul_add(kc[l + 8], a1[l]);
            }
        }
        let sum = std::array::from_fn(|l| a0[l] + a1[l]);
        hsum8(sum)
    } else {
        crate::host_simd::dot_f32_fast(q, k)
    }
}

// ---------------------------------------------------------------- graph interface & timing

/// Timing and submission counters for one stage (encoder, cross-K/V, or decode).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StageTimer {
    pub host_s: f64,
    pub npu_fw_s: f64,
    pub npu_fw_batch_s: f64,
    pub npu_wall_s: f64,
    pub calls: usize,
    pub ops: usize,
}

/// Minimal graph execution trait for the decoder and legacy encoder (implemented by [`Session`]
/// and by unit-test mocks).
pub trait DecoderGraphs {
    fn run_f32(&mut self, graph: usize, input: &[f32], output: &mut [f32]) -> Result<u32>;
    fn run_f32_with(&mut self, graph: usize, fill: impl FnOnce(&mut [f32]), read: impl FnOnce(&[f32])) -> Result<u32>;
    fn run_shared_f32(&mut self, first: usize, count: usize, input: &[f32], output: &mut [f32]) -> Result<u64>;
    fn is_direct_f32(&mut self, graph: usize) -> bool;
}

struct SessionGraphs<'a> {
    session: &'a mut Session,
    no_inplace: bool,
}

impl DecoderGraphs for SessionGraphs<'_> {
    fn run_f32(&mut self, graph: usize, input: &[f32], output: &mut [f32]) -> Result<u32> {
        Ok(self.session.run_f32(graph, input, output)?.inf_time)
    }

    fn run_f32_with(&mut self, graph: usize, fill: impl FnOnce(&mut [f32]), read: impl FnOnce(&[f32])) -> Result<u32> {
        if self.no_inplace {
            let (nin, nout) = {
                let m = self.session.model(graph)?;
                let ([inp], [out]) = (m.inputs.as_slice(), m.outputs.as_slice()) else {
                    return Err(Error::invalid(format!(
                        "graph {graph} must have 1 input and 1 output (found {} and {})",
                        m.inputs.len(),
                        m.outputs.len()
                    )));
                };
                (inp.elements(), out.elements())
            };
            let mut input = vec![0.0f32; nin];
            fill(&mut input);
            let mut output = vec![0.0f32; nout];
            let r = self.session.run_f32(graph, &input, &mut output)?;
            read(&output);
            return Ok(r.inf_time);
        }
        let (r, ()) = self.session.run_f32_with(graph, fill, read)?;
        Ok(r.inf_time)
    }

    fn run_shared_f32(&mut self, first: usize, count: usize, input: &[f32], output: &mut [f32]) -> Result<u64> {
        self.session.run_shared_f32(first, count, input, output)
    }

    fn is_direct_f32(&mut self, graph: usize) -> bool {
        !self.no_inplace && self.session.direct_input_f32_mut(graph).is_some()
    }
}

// ---------------------------------------------------------------- decoder

#[derive(Clone, Debug)]
struct DecLayer {
    qkv: usize,
    o: usize,
    cq: usize,
    co: usize,
    mlp: Option<FusedMlp>,
    unfused: Option<UnfusedMlp>,
    ln1w: Range<usize>,
    ln1b: Range<usize>,
    qkvr: Range<usize>,
    qkvb: Range<usize>,
    os: Range<usize>,
    orr: Range<usize>,
    ob: Range<usize>,
    ln2w: Range<usize>,
    ln2b: Range<usize>,
    cqr: Range<usize>,
    cqb: Range<usize>,
    cos: Range<usize>,
    cor: Range<usize>,
    cob: Range<usize>,
    ln3w: Range<usize>,
    ln3b: Range<usize>,
}

#[derive(Clone, Debug)]
struct FusedMlp {
    graph: usize,
    r: Range<usize>,
    b: Range<usize>,
    c: Option<Range<usize>>,
}

#[derive(Clone, Debug)]
struct UnfusedMlp {
    fc1: usize,
    fc2: usize,
    fc1r: Range<usize>,
    fc1b: Range<usize>,
    fc2s: Range<usize>,
    fc2r: Range<usize>,
    fc2b: Range<usize>,
}

#[derive(Clone, Debug)]
struct CkvGroup {
    graph: usize,
    l0: usize,
    n: usize,
    s: Range<usize>,
    r: Range<usize>,
    b: Range<usize>,
}

/// Autoregressive Whisper decoder state (cross-K/V FP16 caches, self-attention FP32 caches, and scratch).
#[derive(Debug)]
pub struct WhisperDecoder {
    d: usize,
    dec_heads: usize,
    dec_ffn: usize,
    vocab: usize,
    max_pos: usize,
    head_shards: usize,
    rot_dec: usize,
    eot: i32,
    prompt: Vec<i32>,
    suppress: Vec<i32>,
    begin_suppress: Vec<i32>,
    t_frames: usize,
    nchunk: usize,
    head_batched: bool,
    hostdata: Vec<f32>,
    embed: Vec<f32>,
    pos: Vec<f32>,
    layers: Vec<DecLayer>,
    ckv_groups: Vec<CkvGroup>,
    finw: Range<usize>,
    finb: Range<usize>,
    headr: Range<usize>,
    head0: usize,
    k_cross: Vec<Vec<u16>>,
    v_cross: Vec<Vec<u16>>,
    sk: Vec<Vec<f32>>,
    sv: Vec<Vec<f32>>,
    xs: Vec<f32>,
    hs: Vec<f32>,
    q: Vec<f32>,
    ctx: Vec<f32>,
    y: Vec<f32>,
    f_buf: Vec<f32>,
    u: Vec<f32>,
    tmp: Vec<f32>,
    ssc: Vec<f32>,
    cpart: Vec<f32>,
    csc: Vec<Vec<f32>>,
    lfull: Vec<f32>,
    ubuf: Vec<f32>,
    ybuf: Vec<f32>,
    step: usize,
}

impl WhisperDecoder {
    /// Construct a decoder bound to `graph_map` (graph name -> session graph index).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        manifest: &WhisperManifest,
        graph_map: &BTreeMap<String, usize>,
        embed: Vec<f32>,
        pos: Vec<f32>,
        t_frames: usize,
        threads: usize,
        head_batched: bool,
    ) -> Result<Self> {
        let d = manifest.d;
        let h = manifest.dec_heads;
        let dh = d / h;
        let l_count = manifest.dec_layers;
        let f_dim = manifest.dec_ffn;
        let embed_len = manifest.vocab.checked_mul(d).ok_or_else(|| Error::invalid("embed.f32 dimensions overflow"))?;
        if embed.len() != embed_len {
            return Err(Error::invalid(format!("embed.f32 length {} != {embed_len}", embed.len())));
        }
        let pos_len = manifest.max_pos.checked_mul(d).ok_or_else(|| Error::invalid("pos.f32 dimensions overflow"))?;
        if pos.len() != pos_len {
            return Err(Error::invalid(format!("pos.f32 length {} != {pos_len}", pos.len())));
        }
        let g = |name: &str| -> Result<usize> {
            graph_map.get(name).copied().ok_or_else(|| Error::invalid(format!("missing decoder graph {name}")))
        };
        let mut layers = Vec::with_capacity(l_count);
        for l in 0..l_count {
            let p = format!("dec.l{l}");
            let mlp_name = format!("dec.l{l:02}.mlp");
            let (mlp, unfused) = if let Some(&graph) = graph_map.get(&mlp_name) {
                let c = if manifest.has_host(&format!("{p}.mlp.c")) {
                    Some(manifest.host_range(&format!("{p}.mlp.c"), d)?)
                } else {
                    None
                };
                (
                    Some(FusedMlp {
                        graph,
                        r: manifest.host_range(&format!("{p}.mlp.r"), d)?,
                        b: manifest.host_range(&format!("{p}.mlp.b"), d)?,
                        c,
                    }),
                    None,
                )
            } else {
                (
                    None,
                    Some(UnfusedMlp {
                        fc1: g(&format!("dec.l{l:02}.fc1"))?,
                        fc2: g(&format!("dec.l{l:02}.fc2"))?,
                        fc1r: manifest.host_range(&format!("{p}.fc1.r"), f_dim)?,
                        fc1b: manifest.host_range(&format!("{p}.fc1.b"), f_dim)?,
                        fc2s: manifest.host_range(&format!("{p}.fc2.s"), f_dim)?,
                        fc2r: manifest.host_range(&format!("{p}.fc2.r"), d)?,
                        fc2b: manifest.host_range(&format!("{p}.fc2.b"), d)?,
                    }),
                )
            };
            layers.push(DecLayer {
                qkv: g(&format!("dec.l{l:02}.qkv"))?,
                o: g(&format!("dec.l{l:02}.o"))?,
                cq: g(&format!("dec.l{l:02}.cq"))?,
                co: g(&format!("dec.l{l:02}.co"))?,
                mlp,
                unfused,
                ln1w: manifest.host_range(&format!("{p}.ln1.w"), d)?,
                ln1b: manifest.host_range(&format!("{p}.ln1.b"), d)?,
                qkvr: manifest.host_range(&format!("{p}.qkv.r"), 3 * d)?,
                qkvb: manifest.host_range(&format!("{p}.qkv.b"), 3 * d)?,
                os: manifest.host_range(&format!("{p}.o.s"), d)?,
                orr: manifest.host_range(&format!("{p}.o.r"), d)?,
                ob: manifest.host_range(&format!("{p}.o.b"), d)?,
                ln2w: manifest.host_range(&format!("{p}.ln2.w"), d)?,
                ln2b: manifest.host_range(&format!("{p}.ln2.b"), d)?,
                cqr: manifest.host_range(&format!("{p}.cq.r"), d)?,
                cqb: manifest.host_range(&format!("{p}.cq.b"), d)?,
                cos: manifest.host_range(&format!("{p}.co.s"), d)?,
                cor: manifest.host_range(&format!("{p}.co.r"), d)?,
                cob: manifest.host_range(&format!("{p}.co.b"), d)?,
                ln3w: manifest.host_range(&format!("{p}.ln3.w"), d)?,
                ln3b: manifest.host_range(&format!("{p}.ln3.b"), d)?,
            });
        }
        let mut ckv_groups = Vec::new();
        if manifest.ckv_groups.is_empty() {
            for l in 0..l_count {
                let p = format!("dec.l{l}.ckv");
                ckv_groups.push(CkvGroup {
                    graph: g(&format!("dec.l{l:02}.ckv"))?,
                    l0: l,
                    n: 1,
                    s: manifest.host_range(&format!("{p}.s"), d)?,
                    r: manifest.host_range(&format!("{p}.r"), 2 * d)?,
                    b: manifest.host_range(&format!("{p}.b"), 2 * d)?,
                });
            }
        } else {
            for (gi, &(l0, n)) in manifest.ckv_groups.iter().enumerate() {
                let c = 2 * d * n;
                let p = format!("dec.ckvg{gi}");
                ckv_groups.push(CkvGroup {
                    graph: g(&format!("dec.ckvg{gi:02}"))?,
                    l0,
                    n,
                    s: manifest.host_range(&format!("{p}.s"), d)?,
                    r: manifest.host_range(&format!("{p}.r"), c)?,
                    b: manifest.host_range(&format!("{p}.b"), c)?,
                });
            }
        }
        let head0 = g("dec.head00")?;
        for s in 1..manifest.head_shards {
            if g(&format!("dec.head{s:02}"))? != head0 + s {
                return Err(Error::invalid("head shards are not consecutive graphs"));
            }
        }
        let nc = threads.max(1).min(t_frames.max(1));
        let mut csc = Vec::with_capacity(h * nc);
        for task in 0..h * nc {
            let c = task % nc;
            let t0 = t_frames * c / nc;
            let t1 = t_frames * (c + 1) / nc;
            csc.push(vec![0.0f32; t1 - t0]);
        }
        let cross_len = h
            .checked_mul(t_frames)
            .and_then(|n| n.checked_mul(dh))
            .ok_or_else(|| Error::invalid("cross-attention KV cache size overflow"))?;
        let self_len = h
            .checked_mul(manifest.max_pos)
            .and_then(|n| n.checked_mul(dh))
            .ok_or_else(|| Error::invalid("self-attention KV cache size overflow"))?;
        Ok(Self {
            d,
            dec_heads: h,
            dec_ffn: f_dim,
            vocab: manifest.vocab,
            max_pos: manifest.max_pos,
            head_shards: manifest.head_shards,
            rot_dec: manifest.rot_dec,
            eot: manifest.eot,
            prompt: manifest.prompt.clone(),
            suppress: manifest.suppress.clone(),
            begin_suppress: manifest.begin_suppress.clone(),
            t_frames,
            nchunk: nc,
            head_batched,
            hostdata: manifest.hostdata.clone(),
            embed,
            pos,
            layers,
            ckv_groups,
            finw: manifest.host_range("dec.final.w", d)?,
            finb: manifest.host_range("dec.final.b", d)?,
            headr: manifest.host_range("dec.head.r", manifest.head_shards * manifest.shard_rows)?,
            head0,
            k_cross: (0..l_count).map(|_| vec![0u16; cross_len]).collect(),
            v_cross: (0..l_count).map(|_| vec![0u16; cross_len]).collect(),
            sk: (0..l_count).map(|_| vec![0.0f32; self_len]).collect(),
            sv: (0..l_count).map(|_| vec![0.0f32; self_len]).collect(),
            xs: vec![0.0; d],
            hs: vec![0.0; d],
            q: vec![0.0; 3 * d],
            ctx: vec![0.0; d],
            y: vec![0.0; d],
            f_buf: vec![0.0; f_dim],
            u: Vec::new(),
            tmp: Vec::new(),
            ssc: vec![0.0; manifest.max_pos],
            cpart: vec![0.0; h * nc * (dh + 2)],
            csc,
            lfull: vec![0.0; manifest.head_shards * manifest.shard_rows],
            ubuf: Vec::new(),
            ybuf: Vec::new(),
            step: 0,
        })
    }

    pub fn step(&self) -> usize {
        self.step
    }

    pub fn reset(&mut self) {
        self.step = 0;
    }

    /// Project encoder hidden states `[T, d]` into per-layer FP16 cross-attention K and V caches.
    pub fn cross_kv<G: DecoderGraphs>(
        &mut self,
        graphs: &mut G,
        enc: &[f32],
        pool: Option<&ThreadPool>,
        timer: &mut StageTimer,
    ) -> Result<()> {
        let (d, h, t_frames, rot_dec) = (self.d, self.dec_heads, self.t_frames, self.rot_dec);
        let dh = d / h;
        let expect_in = t_frames * d;
        if enc.len() != expect_in {
            return Err(Error::invalid(format!("encoder output length {} != {expect_in}", enc.len())));
        }
        for cg in &self.ckv_groups {
            let (graph, l0, n) = (cg.graph, cg.l0, cg.n);
            let c_tot = 2 * d * n;
            let expect_out = t_frames * c_tot;
            let s = &self.hostdata[cg.s.clone()];
            let r = &self.hostdata[cg.r.clone()];
            let b = &self.hostdata[cg.b.clone()];
            let use_direct = graphs.is_direct_f32(graph);

            if use_direct {
                let gmax = Cell::new(1e-20f32);
                let mut got_in = expect_in;
                let mut got_out = expect_out;
                let mut host_in_s = 0.0;
                let mut host_out_s = 0.0;
                let k_slice = &mut self.k_cross[l0..l0 + n];
                let v_slice = &mut self.v_cross[l0..l0 + n];
                let t_run = Instant::now();
                let fw_us = graphs.run_f32_with(
                    graph,
                    |u| {
                        got_in = u.len();
                        if u.len() == expect_in {
                            let a = Instant::now();
                            gmax.set(prepare_ckv_input(pool, enc, s, rot_dec, d, u));
                            host_in_s = a.elapsed().as_secs_f64();
                        }
                    },
                    |yb| {
                        got_out = yb.len();
                        if yb.len() == expect_out {
                            let a = Instant::now();
                            unpack_ckv_fp16(pool, yb, r, b, gmax.get(), t_frames, d, h, dh, n, c_tot, k_slice, v_slice);
                            host_out_s = a.elapsed().as_secs_f64();
                        }
                    },
                )?;
                if got_in != expect_in {
                    return Err(Error::invalid(format!(
                        "decoder graph {graph} input has {got_in} elements, expected {expect_in}"
                    )));
                }
                if got_out != expect_out {
                    return Err(Error::invalid(format!(
                        "decoder graph {graph} output has {got_out} elements, expected {expect_out}"
                    )));
                }
                let wall = t_run.elapsed().as_secs_f64();
                timer.host_s += host_in_s + host_out_s;
                timer.npu_wall_s += (wall - host_in_s - host_out_s).max(0.0);
                timer.npu_fw_s += f64::from(fw_us) * 1e-6;
                timer.calls += 1;
                timer.ops += 1;
            } else {
                let a = Instant::now();
                self.ubuf.resize(expect_in, 0.0);
                let gmax = prepare_ckv_input(pool, enc, s, rot_dec, d, &mut self.ubuf);
                timer.host_s += a.elapsed().as_secs_f64();

                self.ybuf.resize(expect_out, 0.0);
                let t_run = Instant::now();
                let fw_us = graphs.run_f32(graph, &self.ubuf, &mut self.ybuf)?;
                timer.npu_wall_s += t_run.elapsed().as_secs_f64();
                timer.npu_fw_s += f64::from(fw_us) * 1e-6;
                timer.calls += 1;
                timer.ops += 1;

                let a = Instant::now();
                unpack_ckv_fp16(
                    pool,
                    &self.ybuf,
                    r,
                    b,
                    gmax,
                    t_frames,
                    d,
                    h,
                    dh,
                    n,
                    c_tot,
                    &mut self.k_cross[l0..l0 + n],
                    &mut self.v_cross[l0..l0 + n],
                );
                timer.host_s += a.elapsed().as_secs_f64();
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn linear<G: DecoderGraphs>(
        graphs: &mut G,
        graph: usize,
        x: &[f32],
        s: Option<&[f32]>,
        rot_dec: usize,
        r: &[f32],
        b: Option<&[f32]>,
        y: &mut [f32],
        u: &mut Vec<f32>,
        tmp: &mut Vec<f32>,
        timer: &mut StageTimer,
    ) -> Result<()> {
        let nin = x.len();
        let nout = y.len();
        let a = Instant::now();
        u.resize(nin, 0.0);
        if let Some(sc) = s {
            for ((dst, &xv), &sv) in u.iter_mut().zip(x).zip(sc) {
                *dst = xv / sv;
            }
        } else {
            u.copy_from_slice(x);
        }
        fwht_blocks(u, rot_dec);
        let mut gmax = 1e-20f32;
        for &v in u.iter() {
            let av = v.abs();
            if av > gmax {
                gmax = av;
            }
        }
        for v in u.iter_mut() {
            *v /= gmax;
        }
        tmp.resize(nout, 0.0);
        timer.host_s += a.elapsed().as_secs_f64();

        let mut got_in = nin;
        let mut got_out = nout;
        let t_run = Instant::now();
        let fw_us = graphs.run_f32_with(
            graph,
            |dst| {
                got_in = dst.len();
                if dst.len() == nin {
                    dst.copy_from_slice(u);
                }
            },
            |raw| {
                got_out = raw.len();
                if raw.len() == nout {
                    tmp.copy_from_slice(raw);
                }
            },
        )?;
        if got_in != nin {
            return Err(Error::invalid(format!("decoder graph {graph} input has {got_in} elements, expected {nin}")));
        }
        if got_out != nout {
            return Err(Error::invalid(format!(
                "decoder graph {graph} output has {got_out} elements, expected {nout}"
            )));
        }
        timer.npu_wall_s += t_run.elapsed().as_secs_f64();
        timer.npu_fw_s += f64::from(fw_us) * 1e-6;
        timer.calls += 1;
        timer.ops += 1;

        let a = Instant::now();
        if let Some(bias) = b {
            for (((dst, &tv), &rv), &bv) in y.iter_mut().zip(tmp.iter()).zip(r).zip(bias) {
                *dst = tv * rv * gmax + bv;
            }
        } else {
            for ((dst, &tv), &rv) in y.iter_mut().zip(tmp.iter()).zip(r) {
                *dst = tv * rv * gmax;
            }
        }
        timer.host_s += a.elapsed().as_secs_f64();
        Ok(())
    }

    fn cross_attention(&mut self, layer: usize, pool: Option<&ThreadPool>) {
        let (h, dh, t_frames, nc) = (self.dec_heads, self.d / self.dec_heads, self.t_frames, self.nchunk);
        let w_part = dh + 2;
        let k_layer = &self.k_cross[layer];
        let v_layer = &self.v_cross[layer];
        let q = &self.q;

        let run_task = |(task, (pt, sc)): (usize, (&mut [f32], &mut Vec<f32>))| {
            let hh = task / nc;
            let c = task % nc;
            let t0 = t_frames * c / nc;
            let t1 = t_frames * (c + 1) / nc;
            let kh = &k_layer[hh * t_frames * dh..];
            let vh = &v_layer[hh * t_frames * dh..];
            let qh = &q[hh * dh..(hh + 1) * dh];
            let mut mx = -1e30f32;
            for (idx, t) in (t0..t1).enumerate() {
                let kr = &kh[t * dh..(t + 1) * dh];
                let mut acc = [0.0f32; 8];
                for (qc, kc) in qh.as_chunks::<8>().0.iter().zip(kr.as_chunks::<8>().0) {
                    for l in 0..8 {
                        acc[l] = qc[l].mul_add(f16(kc[l]), acc[l]);
                    }
                }
                let v = hsum8(acc);
                sc[idx] = v;
                if v > mx {
                    mx = v;
                }
            }
            let mut zs = [0.0f32; 8];
            let (blocks, tail) = sc.as_chunks_mut::<8>();
            for blk in blocks {
                for l in 0..8 {
                    let e = exp_cephes(blk[l] - mx);
                    blk[l] = e;
                    zs[l] += e;
                }
            }
            let mut z = hsum8(zs);
            for v in tail {
                let e = (*v - mx).exp();
                *v = e;
                z += e;
            }
            let out_acc = &mut pt[..dh];
            out_acc.fill(0.0);
            for (idx, t) in (t0..t1).enumerate() {
                let w = sc[idx];
                let vr = &vh[t * dh..(t + 1) * dh];
                for (o, &vb) in out_acc.iter_mut().zip(vr) {
                    *o = w.mul_add(f16(vb), *o);
                }
            }
            pt[dh] = mx;
            pt[dh + 1] = z;
        };

        if let Some(pool) = pool {
            pool.install(|| {
                self.cpart.par_chunks_exact_mut(w_part).zip(self.csc.par_iter_mut()).enumerate().for_each(run_task);
            });
        } else {
            self.cpart.chunks_exact_mut(w_part).zip(self.csc.iter_mut()).enumerate().for_each(run_task);
        }

        for hh in 0..h {
            let mut m = -1e30f32;
            for c in 0..nc {
                let cm = self.cpart[(hh * nc + c) * w_part + dh];
                if cm > m {
                    m = cm;
                }
            }
            let mut z = 0.0f32;
            let out = &mut self.ctx[hh * dh..(hh + 1) * dh];
            out.fill(0.0);
            for c in 0..nc {
                let pt = &self.cpart[(hh * nc + c) * w_part..(hh * nc + c + 1) * w_part];
                let sc = (pt[dh] - m).exp();
                z += pt[dh + 1] * sc;
                for (o, &pv) in out.iter_mut().zip(&pt[..dh]) {
                    *o += pv * sc;
                }
            }
            let iz = 1.0f32 / z;
            for v in out.iter_mut() {
                *v *= iz;
            }
        }
    }

    /// Run one autoregressive decoder step; fills `logits` (length `vocab`) when `need_logits` is true.
    pub fn decode_step<G: DecoderGraphs>(
        &mut self,
        graphs: &mut G,
        token: i32,
        logits: &mut Vec<f32>,
        need_logits: bool,
        pool: Option<&ThreadPool>,
        timer: &mut StageTimer,
    ) -> Result<()> {
        if token < 0 || (token as usize) >= self.vocab {
            return Err(Error::range(format!("decoder token {token} outside vocab {}", self.vocab)));
        }
        if self.step >= self.max_pos {
            return Err(Error::range(format!("decoder step {} reached max_pos {}", self.step, self.max_pos)));
        }
        let (d, h, f_dim, l_count, max_pos, rot_dec) =
            (self.d, self.dec_heads, self.dec_ffn, self.layers.len(), self.max_pos, self.rot_dec);
        let dh = d / h;
        let step = self.step;

        let a = Instant::now();
        let er = &self.embed[token as usize * d..(token as usize + 1) * d];
        let pr = &self.pos[step * d..(step + 1) * d];
        for ((dst, &e), &p) in self.xs.iter_mut().zip(er).zip(pr) {
            *dst = e + p;
        }
        timer.host_s += a.elapsed().as_secs_f64();

        for l in 0..l_count {
            // Self-attention
            let a = Instant::now();
            layernorm_row(
                &self.xs,
                &mut self.hs,
                &self.hostdata[self.layers[l].ln1w.clone()],
                &self.hostdata[self.layers[l].ln1b.clone()],
            );
            timer.host_s += a.elapsed().as_secs_f64();

            Self::linear(
                graphs,
                self.layers[l].qkv,
                &self.hs,
                None,
                rot_dec,
                &self.hostdata[self.layers[l].qkvr.clone()],
                Some(&self.hostdata[self.layers[l].qkvb.clone()]),
                &mut self.q,
                &mut self.u,
                &mut self.tmp,
                timer,
            )?;

            let a = Instant::now();
            let skl = &mut self.sk[l];
            let svl = &mut self.sv[l];
            for hh in 0..h {
                let dst = (hh * max_pos + step) * dh;
                skl[dst..dst + dh].copy_from_slice(&self.q[d + hh * dh..d + (hh + 1) * dh]);
                svl[dst..dst + dh].copy_from_slice(&self.q[2 * d + hh * dh..2 * d + (hh + 1) * dh]);
            }
            for hh in 0..h {
                let qh = &self.q[hh * dh..(hh + 1) * dh];
                let mut mx = -1e30f32;
                let base = hh * max_pos * dh;
                for t in 0..=step {
                    let kk = &skl[base + t * dh..base + (t + 1) * dh];
                    let acc = dot_self_attn(qh, kk);
                    self.ssc[t] = acc;
                    if acc > mx {
                        mx = acc;
                    }
                }
                let mut z = 0.0f32;
                for sc in &mut self.ssc[..=step] {
                    *sc = (*sc - mx).exp();
                    z += *sc;
                }
                let cx = &mut self.ctx[hh * dh..(hh + 1) * dh];
                cx.fill(0.0);
                for (t, &sc) in self.ssc[..=step].iter().enumerate() {
                    let vv = &svl[base + t * dh..base + (t + 1) * dh];
                    let w = sc / z;
                    for (c, &v) in cx.iter_mut().zip(vv) {
                        *c += w * v;
                    }
                }
            }
            timer.host_s += a.elapsed().as_secs_f64();

            Self::linear(
                graphs,
                self.layers[l].o,
                &self.ctx,
                Some(&self.hostdata[self.layers[l].os.clone()]),
                rot_dec,
                &self.hostdata[self.layers[l].orr.clone()],
                Some(&self.hostdata[self.layers[l].ob.clone()]),
                &mut self.y,
                &mut self.u,
                &mut self.tmp,
                timer,
            )?;

            let a = Instant::now();
            for (x, &yv) in self.xs.iter_mut().zip(&self.y) {
                *x += yv;
            }
            layernorm_row(
                &self.xs,
                &mut self.hs,
                &self.hostdata[self.layers[l].ln2w.clone()],
                &self.hostdata[self.layers[l].ln2b.clone()],
            );
            timer.host_s += a.elapsed().as_secs_f64();

            // Cross-attention
            Self::linear(
                graphs,
                self.layers[l].cq,
                &self.hs,
                None,
                rot_dec,
                &self.hostdata[self.layers[l].cqr.clone()],
                Some(&self.hostdata[self.layers[l].cqb.clone()]),
                &mut self.q[..d],
                &mut self.u,
                &mut self.tmp,
                timer,
            )?;

            let a = Instant::now();
            self.cross_attention(l, pool);
            timer.host_s += a.elapsed().as_secs_f64();

            Self::linear(
                graphs,
                self.layers[l].co,
                &self.ctx,
                Some(&self.hostdata[self.layers[l].cos.clone()]),
                rot_dec,
                &self.hostdata[self.layers[l].cor.clone()],
                Some(&self.hostdata[self.layers[l].cob.clone()]),
                &mut self.y,
                &mut self.u,
                &mut self.tmp,
                timer,
            )?;

            let a = Instant::now();
            for (x, &yv) in self.xs.iter_mut().zip(&self.y) {
                *x += yv;
            }
            layernorm_row(
                &self.xs,
                &mut self.hs,
                &self.hostdata[self.layers[l].ln3w.clone()],
                &self.hostdata[self.layers[l].ln3b.clone()],
            );
            timer.host_s += a.elapsed().as_secs_f64();

            // MLP: fused single-graph or unfused fc1 -> host GELU -> fc2
            if let Some(ref fused) = self.layers[l].mlp {
                let (graph, r_rng, b_rng, c_rng) = (fused.graph, fused.r.clone(), fused.b.clone(), fused.c.clone());
                let a = Instant::now();
                fwht_blocks(&mut self.hs, rot_dec);
                timer.host_s += a.elapsed().as_secs_f64();

                let mut got_in = d;
                let mut got_out = d;
                let t_run = Instant::now();
                let fw_us = graphs.run_f32_with(
                    graph,
                    |dst| {
                        got_in = dst.len();
                        if dst.len() == d {
                            dst.copy_from_slice(&self.hs);
                        }
                    },
                    |raw| {
                        got_out = raw.len();
                        if raw.len() == d {
                            self.y.copy_from_slice(raw);
                        }
                    },
                )?;
                if got_in != d {
                    return Err(Error::invalid(format!(
                        "decoder graph {graph} input has {got_in} elements, expected {d}"
                    )));
                }
                if got_out != d {
                    return Err(Error::invalid(format!(
                        "decoder graph {graph} output has {got_out} elements, expected {d}"
                    )));
                }
                timer.npu_wall_s += t_run.elapsed().as_secs_f64();
                timer.npu_fw_s += f64::from(fw_us) * 1e-6;
                timer.calls += 1;
                timer.ops += 1;

                let a = Instant::now();
                let mlpr = &self.hostdata[r_rng];
                let mlpb = &self.hostdata[b_rng];
                if let Some(c_rng) = c_rng {
                    let mlpc = &self.hostdata[c_rng];
                    for ((((x, &yv), &cv), &rv), &bv) in self.xs.iter_mut().zip(&self.y).zip(mlpc).zip(mlpr).zip(mlpb) {
                        *x += (yv - cv) * rv + bv;
                    }
                } else {
                    for (((x, &yv), &rv), &bv) in self.xs.iter_mut().zip(&self.y).zip(mlpr).zip(mlpb) {
                        *x += yv * rv + bv;
                    }
                }
                timer.host_s += a.elapsed().as_secs_f64();
            } else {
                let unfused = self.layers[l].unfused.clone().expect("validated unfused MLP");
                Self::linear(
                    graphs,
                    unfused.fc1,
                    &self.hs,
                    None,
                    rot_dec,
                    &self.hostdata[unfused.fc1r],
                    Some(&self.hostdata[unfused.fc1b]),
                    &mut self.f_buf,
                    &mut self.u,
                    &mut self.tmp,
                    timer,
                )?;
                let a = Instant::now();
                if f_dim >= 2048
                    && let Some(pool) = pool
                {
                    pool.install(|| self.f_buf.par_iter_mut().for_each(|v| *v = gelu_exact_f32(*v)));
                } else {
                    for v in &mut self.f_buf {
                        *v = gelu_exact_f32(*v);
                    }
                }
                timer.host_s += a.elapsed().as_secs_f64();

                Self::linear(
                    graphs,
                    unfused.fc2,
                    &self.f_buf,
                    Some(&self.hostdata[unfused.fc2s]),
                    rot_dec,
                    &self.hostdata[unfused.fc2r],
                    Some(&self.hostdata[unfused.fc2b]),
                    &mut self.y,
                    &mut self.u,
                    &mut self.tmp,
                    timer,
                )?;
                let a = Instant::now();
                for (x, &yv) in self.xs.iter_mut().zip(&self.y) {
                    *x += yv;
                }
                timer.host_s += a.elapsed().as_secs_f64();
            }
        }

        self.step += 1;
        if !need_logits {
            return Ok(());
        }

        // Vocab head: all shards in one batched submission (or serial fallback inside Session).
        let a = Instant::now();
        layernorm_row(&self.xs, &mut self.hs, &self.hostdata[self.finw.clone()], &self.hostdata[self.finb.clone()]);
        fwht_blocks(&mut self.hs, rot_dec);
        self.u.resize(d, 0.0);
        let mut gmax = 1e-20f32;
        for &v in &self.hs {
            let av = v.abs();
            if av > gmax {
                gmax = av;
            }
        }
        for (dst, &hv) in self.u.iter_mut().zip(&self.hs) {
            *dst = hv / gmax;
        }
        timer.host_s += a.elapsed().as_secs_f64();

        let t_run = Instant::now();
        let us = graphs.run_shared_f32(self.head0, self.head_shards, &self.u, &mut self.lfull)?;
        timer.npu_wall_s += t_run.elapsed().as_secs_f64();
        if self.head_batched {
            timer.npu_fw_batch_s += (us as f64) * 1e-6;
            timer.calls += 1;
        } else {
            timer.npu_fw_s += (us as f64) * 1e-6;
            timer.calls += self.head_shards;
        }
        timer.ops += self.head_shards;

        let a = Instant::now();
        logits.resize(self.vocab, 0.0);
        let headr = &self.hostdata[self.headr.clone()];
        for ((dst, &lv), &rv) in logits.iter_mut().zip(&self.lfull[..self.vocab]).zip(&headr[..self.vocab]) {
            *dst = lv * (rv * gmax);
        }
        timer.host_s += a.elapsed().as_secs_f64();
        Ok(())
    }

    /// Greedy decode from the manifest's prompt until `eot`, `max_new`, or `max_pos`.
    pub fn decode_greedy<G: DecoderGraphs>(
        &mut self,
        graphs: &mut G,
        max_new: usize,
        pool: Option<&ThreadPool>,
        timer: &mut StageTimer,
    ) -> Result<Vec<i32>> {
        self.reset();
        let prompt = self.prompt.clone();
        let mut ids = prompt.clone();
        let mut logits = Vec::new();
        for &tok in &prompt[..prompt.len() - 1] {
            self.decode_step(graphs, tok, &mut logits, false, pool, timer)?;
        }
        let mut tok = *prompt.last().expect("validated non-empty prompt");
        for n in 0..max_new {
            if self.step >= self.max_pos {
                break;
            }
            self.decode_step(graphs, tok, &mut logits, true, pool, timer)?;
            let begin = if n == 0 { Some(self.begin_suppress.as_slice()) } else { None };
            tok = argmax_masked(&mut logits, &self.suppress, begin);
            ids.push(tok);
            if tok == self.eot {
                break;
            }
        }
        Ok(ids)
    }

    /// Teacher-forced decode over `forced` token IDs, returning concatenated logits for `--force`.
    pub fn decode_forced<G: DecoderGraphs>(
        &mut self,
        graphs: &mut G,
        forced: &[i32],
        pool: Option<&ThreadPool>,
        timer: &mut StageTimer,
    ) -> Result<Vec<f32>> {
        self.reset();
        let steps = forced.len().saturating_sub(1);
        if steps > self.max_pos {
            return Err(Error::range(format!(
                "forced decode sequence needs {steps} steps, exceeding max_pos {}",
                self.max_pos
            )));
        }
        let total = steps.checked_mul(self.vocab).ok_or_else(|| Error::range("forced logits size overflow"))?;
        let mut logits = Vec::new();
        let mut all = Vec::with_capacity(total);
        for &tok in forced.iter().take(steps) {
            self.decode_step(graphs, tok, &mut logits, true, pool, timer)?;
            all.extend_from_slice(&logits);
        }
        Ok(all)
    }
}

fn prepare_ckv_input(
    pool: Option<&ThreadPool>,
    enc: &[f32],
    s: &[f32],
    rot_dec: usize,
    d: usize,
    u: &mut [f32],
) -> f32 {
    let row_fn = |(ur, er): (&mut [f32], &[f32])| -> f32 {
        for ((dst, &ev), &sv) in ur.iter_mut().zip(er).zip(s) {
            *dst = ev / sv;
        }
        fwht_blocks(ur, rot_dec);
        let mut mx = 1e-20f32;
        for &v in ur.iter() {
            let av = v.abs();
            if av > mx {
                mx = av;
            }
        }
        mx
    };
    let gmax = if let Some(pool) = pool {
        pool.install(|| {
            u.par_chunks_exact_mut(d).zip(enc.par_chunks_exact(d)).map(row_fn).reduce(|| 1e-20f32, f32::max)
        })
    } else {
        u.chunks_exact_mut(d).zip(enc.chunks_exact(d)).map(row_fn).fold(1e-20f32, f32::max)
    };
    if let Some(pool) = pool {
        pool.install(|| {
            u.par_chunks_mut(16 * d).for_each(|chunk| {
                for v in chunk.iter_mut() {
                    *v /= gmax;
                }
            });
        });
    } else {
        for v in u.iter_mut() {
            *v /= gmax;
        }
    }
    gmax
}

#[allow(clippy::too_many_arguments)]
fn unpack_ckv_fp16(
    pool: Option<&ThreadPool>,
    yb: &[f32],
    r: &[f32],
    b: &[f32],
    gmax: f32,
    t_frames: usize,
    d: usize,
    heads: usize,
    dh: usize,
    n_layers: usize,
    c_tot: usize,
    k_layers: &mut [Vec<u16>],
    v_layers: &mut [Vec<u16>],
) {
    let fill_layer = |j: usize, kv: usize, layer_dst: &mut [u16]| {
        let fill_head = |(hh, dst_head): (usize, &mut [u16])| {
            let cb = j * 2 * d + kv * d + hh * dh;
            let rr = &r[cb..cb + dh];
            let br = &b[cb..cb + dh];
            for (t, dst_row) in dst_head.chunks_exact_mut(dh).enumerate().take(t_frames) {
                let yr = &yb[t * c_tot + cb..t * c_tot + cb + dh];
                for (((dst, &yv), &rv), &bv) in dst_row.iter_mut().zip(yr).zip(rr).zip(br) {
                    let v = (yv * rv) * gmax + bv;
                    *dst = f32_to_f16(v);
                }
            }
        };
        if let Some(pool) = pool {
            pool.install(|| layer_dst.par_chunks_exact_mut(t_frames * dh).enumerate().for_each(fill_head));
        } else {
            layer_dst.chunks_exact_mut(t_frames * dh).enumerate().for_each(fill_head);
        }
    };
    debug_assert_eq!(k_layers.len(), n_layers);
    debug_assert_eq!(v_layers.len(), n_layers);
    for (j, (k_dst, v_dst)) in k_layers.iter_mut().zip(v_layers.iter_mut()).enumerate() {
        fill_layer(j, 0, k_dst);
        fill_layer(j, 1, v_dst);
    }
    let _ = heads;
}

// ---------------------------------------------------------------- legacy one-core encoder

#[derive(Clone, Debug)]
struct LegacyEncHalf {
    graph: usize,
    ln_w: Range<usize>,
    ln_b: Range<usize>,
    r: Range<usize>,
    ca: Option<Range<usize>>,
    cp: Option<Range<usize>>,
}

#[derive(Debug)]
struct LegacyEncoder {
    session: Session,
    front: usize,
    halves: Vec<LegacyEncHalf>,
    final_w: Range<usize>,
    final_b: Range<usize>,
    xc: Vec<f32>,
    x: Vec<f32>,
    h: Vec<f32>,
    o: Vec<f32>,
    enc: Vec<f32>,
}

impl LegacyEncoder {
    fn new(manifest: &WhisperManifest, session: Session) -> Result<Self> {
        let d = manifest.d;
        let front = *manifest.gidx.get("enc.front").ok_or_else(|| Error::invalid("missing graph enc.front"))?;
        let mut halves = Vec::with_capacity(manifest.enc_layers * 2);
        for l in 0..manifest.enc_layers {
            for half in 0..2 {
                let gname = format!("enc.l{l:02}.{}", if half == 1 { "mlp" } else { "attn" });
                let graph =
                    *manifest.gidx.get(&gname).ok_or_else(|| Error::invalid(format!("missing graph {gname}")))?;
                let ln = format!("enc.l{l}.{}", if half == 1 { "ln2" } else { "ln1" });
                let rn = format!("enc.l{l}.{}", if half == 1 { "r2" } else { "r1" });
                let cn = format!("enc.l{l}.{}", if half == 1 { "c2" } else { "c1" });
                let ca = if manifest.has_host(&format!("{cn}a")) {
                    Some(manifest.host_range(&format!("{cn}a"), d)?)
                } else if manifest.has_host(&cn) {
                    Some(manifest.host_range(&cn, d)?)
                } else {
                    None
                };
                let cp = if manifest.has_host(&format!("{cn}p")) {
                    Some(manifest.host_range(&format!("{cn}p"), d)?)
                } else {
                    ca.clone()
                };
                halves.push(LegacyEncHalf {
                    graph,
                    ln_w: manifest.host_range(&format!("{ln}.w"), d)?,
                    ln_b: manifest.host_range(&format!("{ln}.b"), d)?,
                    r: manifest.host_range(&rn, d)?,
                    ca,
                    cp,
                });
            }
        }
        let n = ENC_FRAMES * d;
        Ok(Self {
            session,
            front,
            halves,
            final_w: manifest.host_range("enc.final.w", d)?,
            final_b: manifest.host_range("enc.final.b", d)?,
            xc: vec![0.0; n],
            x: vec![0.0; n],
            h: vec![0.0; n],
            o: vec![0.0; n],
            enc: vec![0.0; n],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        manifest: &WhisperManifest,
        mel_cm: &[f32],
        audio_tokens: usize,
        no_inplace: bool,
        pool: Option<&ThreadPool>,
        timer: &mut StageTimer,
        mut dump: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<&[f32]> {
        let d = manifest.d;
        let expect = ENC_FRAMES * d;
        let expect_mel = manifest.n_mels * (ENC_FRAMES * 2);
        if mel_cm.len() != expect_mel {
            return Err(Error::invalid(format!(
                "enc.front input has {} elements, expected {expect_mel}",
                mel_cm.len()
            )));
        }
        let rot_enc = manifest.rot_enc;
        let hostdata = &manifest.hostdata;

        let t_run = Instant::now();
        let resp = self.session.run_f32(self.front, mel_cm, &mut self.xc)?;
        timer.npu_wall_s += t_run.elapsed().as_secs_f64();
        timer.npu_fw_s += f64::from(resp.inf_time) * 1e-6;
        timer.calls += 1;
        timer.ops += 1;

        let a = Instant::now();
        let xc = &self.xc;
        let transpose = |(i, row): (usize, &mut [f32])| {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = xc[j * ENC_FRAMES + i];
            }
        };
        if let Some(pool) = pool {
            pool.install(|| self.x.par_chunks_exact_mut(d).enumerate().for_each(transpose));
        } else {
            self.x.chunks_exact_mut(d).enumerate().for_each(transpose);
        }
        timer.host_s += a.elapsed().as_secs_f64();
        if let Some(layers) = dump.as_mut() {
            layers.push(self.x.clone());
        }

        for (idx, half) in self.halves.iter().enumerate() {
            let ln_w = &hostdata[half.ln_w.clone()];
            let ln_b = &hostdata[half.ln_b.clone()];
            let r = &hostdata[half.r.clone()];
            let ca = half.ca.as_ref().map(|rng| &hostdata[rng.clone()]);
            let cp = half.cp.as_ref().map(|rng| &hostdata[rng.clone()]);
            let use_direct = !no_inplace
                && self.session.direct_output_f32(half.graph).is_some()
                && self.session.direct_input_f32_mut(half.graph).is_some();

            if use_direct {
                let a = Instant::now();
                let hb = self
                    .session
                    .direct_input_f32_mut(half.graph)
                    .ok_or_else(|| Error::runtime("missing direct input buffer"))?;
                if hb.len() != expect {
                    return Err(Error::invalid(format!(
                        "legacy encoder graph {} input has {} elements, expected {expect}",
                        half.graph,
                        hb.len()
                    )));
                }
                layernorm_rows(pool, &self.x, hb, ENC_FRAMES, d, ln_w, ln_b);
                if rot_enc > 0 {
                    rotate_rows(pool, hb, d, rot_enc);
                }
                timer.host_s += a.elapsed().as_secs_f64();

                let t_run = Instant::now();
                let resp = self.session.submit_direct(half.graph)?;
                timer.npu_wall_s += t_run.elapsed().as_secs_f64();
                timer.npu_fw_s += f64::from(resp.inf_time) * 1e-6;
                timer.calls += 1;
                timer.ops += 1;

                let a = Instant::now();
                let ob = self
                    .session
                    .direct_output_f32(half.graph)
                    .ok_or_else(|| Error::runtime("missing direct output buffer"))?;
                if ob.len() != expect {
                    return Err(Error::invalid(format!(
                        "legacy encoder graph {} output has {} elements, expected {expect}",
                        half.graph,
                        ob.len()
                    )));
                }
                apply_enc_residual(pool, &mut self.x, ob, r, ca, cp, audio_tokens, d);
                timer.host_s += a.elapsed().as_secs_f64();
            } else {
                let a = Instant::now();
                layernorm_rows(pool, &self.x, &mut self.h, ENC_FRAMES, d, ln_w, ln_b);
                if rot_enc > 0 {
                    rotate_rows(pool, &mut self.h, d, rot_enc);
                }
                timer.host_s += a.elapsed().as_secs_f64();

                let t_run = Instant::now();
                let resp = self.session.run_f32(half.graph, &self.h, &mut self.o)?;
                timer.npu_wall_s += t_run.elapsed().as_secs_f64();
                timer.npu_fw_s += f64::from(resp.inf_time) * 1e-6;
                timer.calls += 1;
                timer.ops += 1;

                let a = Instant::now();
                apply_enc_residual(pool, &mut self.x, &self.o, r, ca, cp, audio_tokens, d);
                timer.host_s += a.elapsed().as_secs_f64();
            }

            if !idx.is_multiple_of(2)
                && let Some(layers) = dump.as_mut()
            {
                layers.push(self.x.clone());
            }
        }

        let a = Instant::now();
        layernorm_rows(
            pool,
            &self.x,
            &mut self.enc,
            ENC_FRAMES,
            d,
            &hostdata[self.final_w.clone()],
            &hostdata[self.final_b.clone()],
        );
        timer.host_s += a.elapsed().as_secs_f64();
        if let Some(layers) = dump.as_mut() {
            layers.push(self.enc.clone());
        }
        Ok(&self.enc)
    }
}

fn rotate_rows(pool: Option<&ThreadPool>, buf: &mut [f32], d: usize, rot: usize) {
    if let Some(pool) = pool {
        pool.install(|| buf.par_chunks_exact_mut(d).for_each(|row| fwht_blocks(row, rot)));
    } else {
        for row in buf.chunks_exact_mut(d) {
            fwht_blocks(row, rot);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_enc_residual(
    pool: Option<&ThreadPool>,
    x: &mut [f32],
    ob: &[f32],
    r: &[f32],
    ca: Option<&[f32]>,
    cp: Option<&[f32]>,
    audio_tokens: usize,
    d: usize,
) {
    debug_assert_eq!(x.len(), ob.len());
    let row_fn = |(i, (xr, or)): (usize, (&mut [f32], &[f32]))| {
        let c = if i < audio_tokens { ca } else { cp };
        if let Some(c) = c {
            for (((xv, &ov), &cv), &rv) in xr.iter_mut().zip(or).zip(c).zip(r) {
                *xv += (ov - cv) * rv;
            }
        } else {
            for ((xv, &ov), &rv) in xr.iter_mut().zip(or).zip(r) {
                *xv += ov * rv;
            }
        }
    };
    if let Some(pool) = pool {
        pool.install(|| x.par_chunks_exact_mut(d).zip(ob.par_chunks_exact(d)).enumerate().for_each(row_fn));
    } else {
        x.chunks_exact_mut(d).zip(ob.chunks_exact(d)).enumerate().for_each(row_fn);
    }
}

// ---------------------------------------------------------------- unified single-session runner

/// Options for opening [`WhisperRunner`].
#[derive(Clone, Copy, Debug)]
pub struct WhisperOpenOptions {
    pub submission: Submission,
    pub submission_from_env: bool,
    pub spin_us: u32,
    pub threads: usize,
    pub no_inplace: bool,
    pub batch3_switch: PathSwitch,
    pub fast_host_switch: PathSwitch,
}

#[derive(Debug)]
enum EncoderBackend {
    ThreeCore {
        pack: Box<WhisperPack>,
        backend: Box<WhisperSessionBackend>,
        fast_host: bool,
        batch3_fallback: Option<&'static str>,
        batch3_required_window: Option<u64>,
    },
    Legacy(Box<LegacyEncoder>),
}

/// Output of one full transcription pass.
#[derive(Debug)]
pub struct UtteranceOutput {
    pub ids: Vec<i32>,
    pub encoder_hidden: Vec<f32>,
    pub mel_cm: Option<Vec<f32>>,
    pub enc_layers_dump: Vec<Vec<f32>>,
    pub forced_logits: Option<Vec<f32>>,
    pub mel_s: f64,
    pub encoder_s: f64,
    pub encoder_npu_fw_s: f64,
    pub encoder_host_s: f64,
    pub encoder_submissions: usize,
    pub encoder_batch3_calls: usize,
    pub encoder_serial_calls: usize,
    pub crosskv_s: f64,
    pub crosskv_timer: StageTimer,
    pub decode_s: f64,
    pub decode_timer: StageTimer,
    pub decode_steps: usize,
    pub transcribe_s: f64,
}

/// One-session Whisper runner supporting both three-core packs and published legacy packs.
#[derive(Debug)]
pub struct WhisperRunner {
    manifest: WhisperManifest,
    mel: MelExtractor,
    encoder: EncoderBackend,
    decoder: WhisperDecoder,
    pool: Option<Arc<ThreadPool>>,
    threads: usize,
    no_inplace: bool,
    submission: Submission,
    load_s: f64,
    paths: Vec<PathReceipt>,
    inplace_probe_graph: usize,
}

impl WhisperRunner {
    /// Open one `dx_rt::Session` for all encoder and decoder graphs in `manifest`.
    pub fn open(manifest: WhisperManifest, opts: WhisperOpenOptions) -> Result<Self> {
        if opts.threads == 0 {
            return Err(Error::invalid("threads must be >= 1"));
        }
        let mel = MelExtractor::from_pack_dir(&manifest.dir, manifest.n_mels)?;
        let embed_len =
            manifest.vocab.checked_mul(manifest.d).ok_or_else(|| Error::invalid("wrong pack: vocab * d overflow"))?;
        let pos_len = manifest
            .max_pos
            .checked_mul(manifest.d)
            .ok_or_else(|| Error::invalid("wrong pack: max_pos * d overflow"))?;
        let embed = read_f32_file(&manifest.dir.join("embed.f32"), Some(embed_len))?;
        let pos = read_f32_file(&manifest.dir.join("pos.f32"), Some(pos_len))?;

        let t_load = Instant::now();
        let (encoder, dec_graph_map, pool_arc, head_batched, inplace_probe, paths) = match manifest.encoder_kind {
            EncoderKind::ThreeCore => {
                let enc_dir = manifest.encoder_dir.as_ref().expect("three-core encoder_dir");
                let enc_pack = load_three_core_encoder_pack(enc_dir, &manifest)?;
                let enc_paths = enc_pack.graph_paths(&enc_dir.join("graphs"));
                let dec_entries = manifest.decoder_graph_entries();
                let dec_paths: Vec<PathBuf> = dec_entries.iter().map(|(_, p)| p.clone()).collect();
                let dec_offset = enc_paths.len();
                let want_batch3 = opts.batch3_switch.enabled(true);
                let require_batch3 = opts.batch3_switch.enabled(false);
                let opened = WhisperSessionBackend::open_combined_checked(
                    enc_pack.dims,
                    &enc_paths,
                    &dec_paths,
                    opts.submission,
                    opts.spin_us,
                    opts.threads,
                    want_batch3,
                    |dec_models| validate_manifest_graphs(&manifest, &dec_entries, dec_models, ENC_FRAMES, false),
                )
                .map_err(|e| enrich_fast_error(opts.submission, e))?;
                check_fast_residency(opts.submission, opened.backend.residency())?;

                if let Some(reason) = opened.batch3_fallback {
                    let res = opened.backend.residency();
                    let detail = match reason {
                        "no_window" => "no mapped ABI 3 execution window".to_owned(),
                        "window_too_small" => format!(
                            "coherent window is {} bytes, 3-core encoder batches need {} bytes",
                            res.mapped_bytes,
                            opened.batch3_required_window.unwrap_or(0)
                        ),
                        "batch_capacity" => format!(
                            "driver batch capacity is {}, 3-core encoder batches need {CORES}",
                            res.batch_capacity
                        ),
                        "device_limits" => {
                            "device memory or plan slots cannot hold the 3-core encoder arena".to_owned()
                        }
                        _ => "legacy submission cannot use 3-core encoder batches".to_owned(),
                    };
                    if require_batch3 {
                        return Err(Error::runtime(format!("{ENV_WHISPER_BATCH3}=1: {detail}")));
                    }
                    eprintln!("dx_open_whisper: {detail}; falling back to serial single-core encoder");
                }

                let dec_map: BTreeMap<String, usize> =
                    dec_entries.into_iter().enumerate().map(|(i, (name, _))| (name, dec_offset + i)).collect();
                let head0 = *dec_map.get("dec.head00").expect("validated dec.head00");
                let head_batched = check_head_batched(opened.backend.session(), head0, manifest.head_shards);
                let probe = *dec_map.get("dec.l00.qkv").unwrap_or(&head0);
                let pool_arc = opened.backend.pool().cloned();
                let (fast_host, host_receipt) =
                    whisper_host_receipt(&enc_pack.dims, opts.fast_host_switch, SimdCap::read());
                let enc_receipt = if opened.backend.batch3_active() {
                    PathReceipt::switched("whisper_encoder", opts.batch3_switch, "batch3", "3-core", None)
                } else {
                    PathReceipt::switched(
                        "whisper_encoder",
                        opts.batch3_switch,
                        "serial",
                        "1-core",
                        opened.batch3_fallback,
                    )
                };
                let dec_receipt = decoder_receipt(opened.backend.residency(), head_batched, opts.submission_from_env);
                let paths = vec![host_math(), enc_receipt, host_receipt, dec_receipt];
                let enc_backend = EncoderBackend::ThreeCore {
                    pack: Box::new(enc_pack),
                    backend: Box::new(opened.backend),
                    fast_host,
                    batch3_fallback: opened.batch3_fallback,
                    batch3_required_window: opened.batch3_required_window,
                };
                (enc_backend, dec_map, pool_arc, head_batched, probe, paths)
            }
            EncoderKind::Legacy => {
                let all_paths: Vec<PathBuf> = manifest.graphs.iter().map(|(_, p)| p.clone()).collect();
                let plan = SessionPlan::open(&all_paths)?;
                validate_manifest_graphs(&manifest, &manifest.graphs, plan.models(), ENC_FRAMES, true)?;
                let session =
                    plan.load(opts.submission, opts.spin_us).map_err(|e| enrich_fast_error(opts.submission, e))?;
                check_fast_residency(opts.submission, session.residency())?;
                let res = session.residency();
                let head0 = *manifest.gidx.get("dec.head00").expect("validated dec.head00");
                let head_batched = check_head_batched(&session, head0, manifest.head_shards);
                let probe = *manifest.gidx.get("enc.l00.attn").unwrap_or(&head0);
                let legacy = LegacyEncoder::new(&manifest, session)?;
                let pool_arc = pool(opts.threads)?.map(Arc::new);
                let enc_receipt = PathReceipt {
                    path: "whisper_encoder",
                    mode: "legacy",
                    level: "1-core",
                    source: "pack",
                    groups: None,
                    reason: None,
                };
                let (_, host_receipt) =
                    whisper_host_receipt_for(Err("legacy_encoder"), opts.fast_host_switch, SimdCap::read());
                let dec_receipt = decoder_receipt(res, head_batched, opts.submission_from_env);
                let paths = vec![host_math(), enc_receipt, host_receipt, dec_receipt];
                (EncoderBackend::Legacy(Box::new(legacy)), manifest.gidx.clone(), pool_arc, head_batched, probe, paths)
            }
        };
        let load_s = t_load.elapsed().as_secs_f64();
        let decoder =
            WhisperDecoder::new(&manifest, &dec_graph_map, embed, pos, ENC_FRAMES, opts.threads, head_batched)?;
        Ok(Self {
            manifest,
            mel,
            encoder,
            decoder,
            pool: pool_arc,
            threads: opts.threads,
            no_inplace: opts.no_inplace,
            submission: opts.submission,
            load_s,
            paths,
            inplace_probe_graph: inplace_probe,
        })
    }

    pub fn manifest(&self) -> &WhisperManifest {
        &self.manifest
    }

    pub fn load_s(&self) -> f64 {
        self.load_s
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn paths(&self) -> &[PathReceipt] {
        &self.paths
    }

    pub fn residency(&self) -> Residency {
        match &self.encoder {
            EncoderBackend::ThreeCore { backend, .. } => backend.residency(),
            EncoderBackend::Legacy(legacy) => legacy.session.residency(),
        }
    }

    pub fn batch3_active(&self) -> bool {
        matches!(&self.encoder, EncoderBackend::ThreeCore { backend, .. } if backend.batch3_active())
    }

    pub fn batch3_fallback(&self) -> Option<&'static str> {
        match &self.encoder {
            EncoderBackend::ThreeCore { batch3_fallback, .. } => *batch3_fallback,
            EncoderBackend::Legacy(_) => None,
        }
    }

    pub fn batch3_required_window(&self) -> Option<u64> {
        match &self.encoder {
            EncoderBackend::ThreeCore { batch3_required_window, .. } => *batch3_required_window,
            EncoderBackend::Legacy(_) => None,
        }
    }

    pub fn fast_only(&self) -> bool {
        let r = self.residency();
        self.submission == Submission::Fast || (r.mapped_bytes > 0 && r.pinned_buffers == r.dma_buffers)
    }

    pub fn inplace_io(&mut self) -> bool {
        if self.no_inplace {
            return false;
        }
        let g = self.inplace_probe_graph;
        match &mut self.encoder {
            EncoderBackend::ThreeCore { backend, .. } => backend.session_mut().direct_input_f32_mut(g).is_some(),
            EncoderBackend::Legacy(legacy) => legacy.session.direct_input_f32_mut(g).is_some(),
        }
    }

    /// Run one full utterance (mel -> encoder -> cross-K/V -> greedy or forced decode).
    #[allow(clippy::too_many_arguments)]
    pub fn run_utterance(
        &mut self,
        audio: &[f32],
        max_new: usize,
        enc_only: bool,
        enc_override: Option<&[f32]>,
        forced: Option<&[i32]>,
        dump: bool,
    ) -> Result<UtteranceOutput> {
        let pool_ref = self.pool.as_deref();
        let audio_tokens = ENC_FRAMES.min(audio.len().div_ceil(320));
        let a0 = Instant::now();
        let mel_fm = self.mel.compute_frame_major(audio, pool_ref)?;
        let need_cm = dump || matches!(self.encoder, EncoderBackend::Legacy(_));
        let mel_cm = need_cm.then(|| to_channel_major(mel_fm, self.manifest.n_mels));
        let a1 = Instant::now();
        let mel_s = (a1 - a0).as_secs_f64();

        let mut enc_layers_dump = Vec::new();
        let (
            encoder_hidden,
            encoder_s,
            encoder_npu_fw_s,
            encoder_host_s,
            encoder_submissions,
            batch3_calls,
            serial_calls,
        ) = if let Some(given) = enc_override {
            if given.len() != ENC_FRAMES * self.manifest.d {
                return Err(Error::invalid(format!(
                    "--enc-file length {} != {}",
                    given.len(),
                    ENC_FRAMES * self.manifest.d
                )));
            }
            (given.to_vec(), a1.elapsed().as_secs_f64(), 0.0, 0.0, 0, 0, 0)
        } else {
            match &mut self.encoder {
                EncoderBackend::ThreeCore { pack, backend, fast_host, .. } => {
                    let (hidden, t) = encode_with_host_dump(
                        pack,
                        backend.as_mut(),
                        mel_fm,
                        self.threads,
                        *fast_host,
                        dump.then_some(&mut enc_layers_dump),
                    )?;
                    let npu_wall_ms = t.qkv_wall_ms + t.o_wall_ms + t.mlp_wall_ms - t.host_unpack_ms;
                    let fw_s = (t.qkv_fw_ms + t.o_fw_ms + t.mlp_fw_ms) * 1e-3;
                    let host_s = (t.wall_ms - npu_wall_ms).max(0.0) * 1e-3;
                    (
                        hidden,
                        a1.elapsed().as_secs_f64(),
                        fw_s,
                        host_s,
                        t.batch3_calls + t.serial_calls,
                        t.batch3_calls,
                        t.serial_calls,
                    )
                }
                EncoderBackend::Legacy(legacy) => {
                    let mut te = StageTimer::default();
                    let enc = legacy.encode(
                        &self.manifest,
                        mel_cm.as_deref().expect("channel-major mel"),
                        audio_tokens,
                        self.no_inplace,
                        pool_ref,
                        &mut te,
                        dump.then_some(&mut enc_layers_dump),
                    )?;
                    let hidden = enc.to_vec();
                    (hidden, a1.elapsed().as_secs_f64(), te.npu_fw_s, te.host_s, te.calls, 0, te.calls)
                }
            }
        };
        let a2 = Instant::now();

        if enc_only {
            return Ok(UtteranceOutput {
                ids: Vec::new(),
                encoder_hidden,
                mel_cm: dump.then(|| mel_cm.expect("channel-major mel")),
                enc_layers_dump,
                forced_logits: None,
                mel_s,
                encoder_s,
                encoder_npu_fw_s,
                encoder_host_s,
                encoder_submissions,
                encoder_batch3_calls: batch3_calls,
                encoder_serial_calls: serial_calls,
                crosskv_s: 0.0,
                crosskv_timer: StageTimer::default(),
                decode_s: 0.0,
                decode_timer: StageTimer::default(),
                decode_steps: 0,
                transcribe_s: (a2 - a0).as_secs_f64(),
            });
        }

        let mut ckv_timer = StageTimer::default();
        let mut dec_timer = StageTimer::default();
        let session = match &mut self.encoder {
            EncoderBackend::ThreeCore { backend, .. } => backend.session_mut(),
            EncoderBackend::Legacy(legacy) => &mut legacy.session,
        };
        let mut graphs = SessionGraphs { session, no_inplace: self.no_inplace };
        self.decoder.cross_kv(&mut graphs, &encoder_hidden, pool_ref, &mut ckv_timer)?;
        let a3 = Instant::now();

        let (ids, forced_logits) = if let Some(forced) = forced {
            let lg = self.decoder.decode_forced(&mut graphs, forced, pool_ref, &mut dec_timer)?;
            (forced.to_vec(), Some(lg))
        } else {
            let ids = self.decoder.decode_greedy(&mut graphs, max_new, pool_ref, &mut dec_timer)?;
            (ids, None)
        };
        let a4 = Instant::now();

        Ok(UtteranceOutput {
            ids,
            encoder_hidden,
            mel_cm: dump.then(|| mel_cm.expect("channel-major mel")),
            enc_layers_dump,
            forced_logits,
            mel_s,
            encoder_s,
            encoder_npu_fw_s,
            encoder_host_s,
            encoder_submissions,
            encoder_batch3_calls: batch3_calls,
            encoder_serial_calls: serial_calls,
            crosskv_s: (a3 - a2).as_secs_f64(),
            crosskv_timer: ckv_timer,
            decode_s: (a4 - a3).as_secs_f64(),
            decode_timer: dec_timer,
            decode_steps: self.decoder.step(),
            transcribe_s: (a4 - a0).as_secs_f64(),
        })
    }
}

fn enrich_fast_error(submission: Submission, err: Error) -> Error {
    if submission == Submission::Fast
        && (err.message.contains("DMA resources") || err.message.contains("mapped execution"))
    {
        Error::runtime(format!("fast mode: {}; check RLIMIT_MEMLOCK (ulimit -l) and dxm1-open driver", err.message))
    } else {
        err
    }
}

fn check_fast_residency(submission: Submission, r: Residency) -> Result<()> {
    if submission == Submission::Fast && (r.mapped_bytes == 0 || r.pinned_buffers != r.dma_buffers) {
        return Err(Error::runtime("fast mode: not every large buffer could be registered (raise RLIMIT_MEMLOCK)"));
    }
    Ok(())
}

fn submission_label(r: Residency) -> &'static str {
    if r.mapped_bytes == 0 {
        "v2"
    } else if r.pinned_buffers < r.dma_buffers {
        "v3+legacy"
    } else {
        "v3"
    }
}

fn whisper_host_receipt(dims: &WhisperDims, fast_host_switch: PathSwitch, simd_cap: SimdCap) -> (bool, PathReceipt) {
    whisper_host_receipt_for(fast_host_level_with(dims, simd_cap), fast_host_switch, simd_cap)
}

fn whisper_host_receipt_for(
    fast_host_avail: std::result::Result<&'static str, &'static str>,
    fast_host_switch: PathSwitch,
    simd_cap: SimdCap,
) -> (bool, PathReceipt) {
    let want_fast_host = fast_host_switch.enabled(true);
    let fast_host = want_fast_host && fast_host_avail.is_ok();
    let fallback_reason = fast_host_avail.err().filter(|_| want_fast_host);
    let mut receipt = match fast_host_avail {
        Ok(level) if want_fast_host => PathReceipt::switched("whisper_host", fast_host_switch, "fast", level, None),
        _ => PathReceipt::switched("whisper_host", fast_host_switch, "default", "reference", fallback_reason),
    };
    if simd_cap.is_from_env() {
        receipt.source = "env";
    }
    if let Some(reason) = fallback_reason {
        receipt.reason = Some(reason);
    } else if simd_cap == SimdCap::Invalid && receipt.reason.is_none() {
        receipt.reason = Some("invalid_value");
    }
    (fast_host, receipt)
}

fn decoder_receipt(r: Residency, head_batched: bool, from_env: bool) -> PathReceipt {
    PathReceipt {
        path: "whisper_decoder",
        mode: submission_label(r),
        level: if head_batched { "batched_head" } else { "serial_head" },
        source: if from_env { "env" } else { "default" },
        groups: None,
        reason: None,
    }
}

fn check_head_batched(session: &Session, head0: usize, head_shards: usize) -> bool {
    let res = session.residency();
    let window = res.mapped_bytes as u64;
    if head_shards <= 1 || window <= dx_uapi::PAGE || head_shards > res.batch_capacity as usize {
        return false;
    }
    let Ok(m0) = session.model(head0) else { return false };
    let mut required = u64::from(m0.input_bytes);
    for i in 0..head_shards {
        let Ok(m) = session.model(head0 + i) else { return false };
        let single = (dx_uapi::PAGE + u64::from(m.input_bytes) + u64::from(m.output_bytes)).div_ceil(dx_uapi::PAGE)
            * dx_uapi::PAGE;
        if single > window {
            return false;
        }
        required = required.saturating_add(u64::from(m.output_arena));
    }
    required.saturating_add(dx_uapi::PAGE) <= window
}

// ---------------------------------------------------------------- timing.json summary

/// Aggregated benchmark and metadata payload written to `timing.json`.
#[derive(Clone, Debug)]
pub struct WhisperRunSummary {
    pub tool: String,
    pub model: String,
    pub encoder_kind: EncoderKind,
    pub encoder_batch3: bool,
    pub encoder_batch3_calls: usize,
    pub encoder_serial_calls: usize,
    pub residency: Residency,
    pub fast_only: bool,
    pub runs: usize,
    pub warmup: usize,
    pub load_s: f64,
    pub threads: usize,
    pub tokens: usize,
    pub prompt_tokens: usize,
    pub enc_only: bool,
    pub inplace_io: bool,
    pub decode_steps: usize,
    pub decode_submissions: usize,
    pub decode_graph_ops: usize,
    pub encoder_submissions: usize,
    pub t_mel: Vec<f64>,
    pub t_enc: Vec<f64>,
    pub t_ckv: Vec<f64>,
    pub t_dec: Vec<f64>,
    pub t_total: Vec<f64>,
    pub enc_fw: Vec<f64>,
    pub enc_host: Vec<f64>,
    pub dec_fw: Vec<f64>,
    pub dec_host: Vec<f64>,
    pub dec_wall_npu: Vec<f64>,
    pub dec_fwb: Vec<f64>,
    pub ckv_fw: Vec<f64>,
    pub ckv_host: Vec<f64>,
    pub ckv_wall: Vec<f64>,
    pub paths: Vec<PathReceipt>,
}

/// Compute the median of a non-empty slice of finite floats.
pub fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n.is_multiple_of(2) { 0.5 * (v[n / 2 - 1] + v[n / 2]) } else { v[n / 2] }
}

/// Format `timing.json` with the timings, path receipts and encoder metadata.
pub fn format_timing_json(s: &WhisperRunSummary) -> String {
    let r = s.residency;
    let mut median_obj = serde_json::json!({
        "mel_s": median(&s.t_mel),
        "encoder_s": median(&s.t_enc),
        "encoder_npu_fw_s": median(&s.enc_fw),
        "encoder_host_s": median(&s.enc_host),
    });
    if !s.enc_only {
        let map = median_obj.as_object_mut().expect("object");
        map.insert("crosskv_s".into(), median(&s.t_ckv).into());
        map.insert("decode_s".into(), median(&s.t_dec).into());
        map.insert("decode_npu_fw_s".into(), median(&s.dec_fw).into());
        map.insert("decode_npu_wall_s".into(), median(&s.dec_wall_npu).into());
        map.insert("decode_host_s".into(), median(&s.dec_host).into());
        map.insert("transcribe_s".into(), median(&s.t_total).into());
        map.insert("crosskv_npu_fw_s".into(), median(&s.ckv_fw).into());
        map.insert("crosskv_npu_wall_s".into(), median(&s.ckv_wall).into());
        map.insert("crosskv_host_s".into(), median(&s.ckv_host).into());
        map.insert("decode_head_batch_fw_sum_s".into(), median(&s.dec_fwb).into());
    }
    let paths_json: Vec<serde_json::Value> = s.paths.iter().copied().map(PathReceipt::json).collect();
    let mut root = serde_json::json!({
        "model": s.model,
        "tool": s.tool,
        "device": if dx_rt::SIMULATED { "simulated" } else { "card" },
        "arch": std::env::consts::ARCH,
        "encoder_kind": s.encoder_kind.name(),
        "encoder_batch3": u8::from(s.encoder_batch3),
        "encoder_batch3_calls": s.encoder_batch3_calls,
        "encoder_serial_calls": s.encoder_serial_calls,
        "submission": submission_label(r),
        "mapped_bytes": r.mapped_bytes,
        "spin_us": r.spin_us,
        "dma_buffers": r.dma_buffers,
        "pinned_buffers": r.pinned_buffers,
        "batch_capacity": r.batch_capacity,
        "split": 0,
        "fast_only": u8::from(s.fast_only),
        "session_switches": 0,
        "session_switch_s_total": 0,
        "runs": s.runs,
        "warmup": s.warmup,
        "graphs": r.graphs,
        "device_bytes": r.device_bytes,
        "load_s": s.load_s,
        "threads": s.threads,
        "tokens": s.tokens,
        "prompt_tokens": s.prompt_tokens,
        "median": median_obj,
        "paths": paths_json,
    });
    let map = root.as_object_mut().expect("object");
    if !s.enc_only {
        let sps = if s.decode_steps > 0 { s.decode_submissions as f64 / s.decode_steps as f64 } else { 0.0 };
        map.insert("decode_steps".into(), s.decode_steps.into());
        map.insert("decode_submissions".into(), s.decode_submissions.into());
        map.insert("decode_graph_ops".into(), s.decode_graph_ops.into());
        map.insert("submissions_per_step".into(), sps.into());
        map.insert("encoder_submissions".into(), s.encoder_submissions.into());
        map.insert("inplace_io".into(), u8::from(s.inplace_io).into());
    }
    map.insert("encoder_s".into(), serde_json::json!(s.t_enc));
    map.insert("transcribe_s".into(), serde_json::json!(s.t_total));
    map.insert("mel_s".into(), serde_json::json!(s.t_mel));
    format!("{root}\n")
}

#[cfg(test)]
mod tests {
    use super::super::resolve_fast_host_level;
    use super::*;
    use dx_rt::MockCard;

    fn synthetic_manifest_text(
        d: usize,
        ffn: usize,
        vocab: usize,
        fused_mlp: bool,
        with_legacy_enc: bool,
    ) -> (String, Vec<f32>) {
        synthetic_manifest_text_with_mels(8, d, ffn, vocab, fused_mlp, with_legacy_enc)
    }

    fn synthetic_manifest_text_with_mels(
        n_mels: usize,
        d: usize,
        ffn: usize,
        vocab: usize,
        fused_mlp: bool,
        with_legacy_enc: bool,
    ) -> (String, Vec<f32>) {
        let mut lines = vec![
            "model whisper-test".to_owned(),
            format!("dims {n_mels} {d} 1 1 1 1 {vocab} 16 {ffn} {ffn} 2 {}", vocab.div_ceil(2)),
            "eot 5".to_owned(),
            "prompt 1 2".to_owned(),
            "suppress 3".to_owned(),
            "begin_suppress 4 5".to_owned(),
            "rot 0 0".to_owned(),
        ];
        if with_legacy_enc {
            lines.push("graph enc.front graphs/enc.front.dxnn".to_owned());
            lines.push("graph enc.l00.attn graphs/enc.l00.attn.dxnn".to_owned());
            lines.push("graph enc.l00.mlp graphs/enc.l00.mlp.dxnn".to_owned());
        }
        lines.push("graph dec.ckvg00 graphs/dec.ckvg00.dxnn".to_owned());
        lines.push("ckvgroup 0 0 1".to_owned());
        lines.push("graph dec.l00.qkv graphs/dec.l00.qkv.dxnn".to_owned());
        lines.push("graph dec.l00.o graphs/dec.l00.o.dxnn".to_owned());
        lines.push("graph dec.l00.cq graphs/dec.l00.cq.dxnn".to_owned());
        lines.push("graph dec.l00.co graphs/dec.l00.co.dxnn".to_owned());
        if fused_mlp {
            lines.push("graph dec.l00.mlp graphs/dec.l00.mlp.dxnn".to_owned());
        } else {
            lines.push("graph dec.l00.fc1 graphs/dec.l00.fc1.dxnn".to_owned());
            lines.push("graph dec.l00.fc2 graphs/dec.l00.fc2.dxnn".to_owned());
        }
        lines.push("graph dec.head00 graphs/dec.head00.dxnn".to_owned());
        lines.push("graph dec.head01 graphs/dec.head01.dxnn".to_owned());

        let mut host = Vec::new();
        let mut push = |name: &str, vals: &[f32]| {
            lines.push(format!("host {name} {} {}", host.len(), vals.len()));
            host.extend_from_slice(vals);
        };
        let ones = vec![1.0f32; d];
        let zeros = vec![0.0f32; d];
        if with_legacy_enc {
            for s in ["enc.l0.ln1.w", "enc.l0.r1", "enc.l0.ln2.w", "enc.l0.r2", "enc.final.w"] {
                push(s, &ones);
            }
            for s in ["enc.l0.ln1.b", "enc.l0.ln2.b", "enc.final.b"] {
                push(s, &zeros);
            }
        }
        push("dec.l0.ln1.w", &ones);
        push("dec.l0.ln1.b", &zeros);
        push("dec.l0.qkv.r", &vec![1.0; 3 * d]);
        push("dec.l0.qkv.b", &vec![0.0; 3 * d]);
        push("dec.l0.o.s", &ones);
        push("dec.l0.o.r", &ones);
        push("dec.l0.o.b", &zeros);
        push("dec.l0.ln2.w", &ones);
        push("dec.l0.ln2.b", &zeros);
        push("dec.l0.cq.r", &ones);
        push("dec.l0.cq.b", &zeros);
        push("dec.l0.co.s", &ones);
        push("dec.l0.co.r", &ones);
        push("dec.l0.co.b", &zeros);
        push("dec.l0.ln3.w", &ones);
        push("dec.l0.ln3.b", &zeros);
        if fused_mlp {
            push("dec.l0.mlp.r", &ones);
            push("dec.l0.mlp.b", &zeros);
            push("dec.l0.mlp.c", &zeros);
        } else {
            push("dec.l0.fc1.r", &vec![1.0; ffn]);
            push("dec.l0.fc1.b", &vec![0.0; ffn]);
            push("dec.l0.fc2.s", &vec![1.0; ffn]);
            push("dec.l0.fc2.r", &ones);
            push("dec.l0.fc2.b", &zeros);
        }
        push("dec.ckvg0.s", &ones);
        push("dec.ckvg0.r", &vec![1.0; 2 * d]);
        push("dec.ckvg0.b", &vec![0.0; 2 * d]);
        push("dec.final.w", &ones);
        push("dec.final.b", &zeros);
        push("dec.head.r", &vec![1.0; 2 * vocab.div_ceil(2)]);
        (lines.join("\n"), host)
    }

    #[test]
    fn manifest_parses_three_core_and_legacy_and_rejects_broken_packs() {
        let (text_legacy, host_legacy) = synthetic_manifest_text(16, 32, 8, true, true);
        let m_legacy = WhisperManifest::parse(Path::new("/tmp/p"), &text_legacy, host_legacy, None).unwrap();
        assert_eq!(m_legacy.encoder_kind, EncoderKind::Legacy);
        assert_eq!(m_legacy.prompt, vec![1, 2]);
        assert_eq!(m_legacy.eot, 5);
        assert_eq!(m_legacy.suppress, vec![3]);
        assert_eq!(m_legacy.begin_suppress, vec![4, 5]);

        // Without encoder/ and without enc.front -> wrong pack error.
        let (text_new, host_new) = synthetic_manifest_text(16, 32, 8, false, false);
        let err = WhisperManifest::parse(Path::new("/tmp/p"), &text_new, host_new.clone(), None).unwrap_err();
        assert!(err.message.contains("wrong pack"), "{err}");

        // With encoder/ -> ThreeCore detected automatically.
        let m_new =
            WhisperManifest::parse(Path::new("/tmp/p"), &text_new, host_new, Some(PathBuf::from("/tmp/p/encoder")))
                .unwrap();
        assert_eq!(m_new.encoder_kind, EncoderKind::ThreeCore);
        assert_eq!(m_new.decoder_graph_entries().len(), 9);

        // Missing manifest.txt on disk -> clear wrong pack error.
        let dir = crate::TestPack::new("whisper-wrong-pack");
        let err = WhisperManifest::load(&dir.0).unwrap_err();
        assert!(err.message.contains("wrong pack") && err.message.contains("manifest.txt"), "{err}");
    }

    #[test]
    fn manifest_rejects_duplicate_graphs_unordered_ckvgroups_and_overflows() {
        let (base_text, base_host) = synthetic_manifest_text(16, 32, 8, true, false);
        let enc = Some(PathBuf::from("/tmp/p/encoder"));

        // Duplicate graph name must be rejected.
        let dup_graph = format!("{base_text}\ngraph dec.l00.o graphs/dec.l00.o.dxnn");
        let err = WhisperManifest::parse(Path::new("/tmp/p"), &dup_graph, base_host.clone(), enc.clone()).unwrap_err();
        assert!(err.message.contains("duplicate graph"), "{err}");

        // Unordered ckvgroup IDs (1 before 0) must be rejected.
        let unordered = base_text.replace("ckvgroup 0 0 1", "ckvgroup 1 0 1\nckvgroup 0 0 1");
        let err = WhisperManifest::parse(Path::new("/tmp/p"), &unordered, base_host.clone(), enc.clone()).unwrap_err();
        assert!(err.message.contains("out of order"), "{err}");

        // Duplicate ckvgroup ID (0 twice) must be rejected.
        let dup_ckv = base_text.replace("ckvgroup 0 0 1", "ckvgroup 0 0 1\nckvgroup 0 0 1");
        let err = WhisperManifest::parse(Path::new("/tmp/p"), &dup_ckv, base_host.clone(), enc.clone()).unwrap_err();
        assert!(err.message.contains("out of order"), "{err}");

        // Overflowing ckvgroup l0 + n must return Err without panicking.
        let overflow_ckv = base_text.replace("ckvgroup 0 0 1", &format!("ckvgroup 0 {} 1", usize::MAX));
        assert!(WhisperManifest::parse(Path::new("/tmp/p"), &overflow_ckv, base_host.clone(), enc.clone()).is_err());

        // Overflowing head_shards * shard_rows must return Err without panicking.
        let overflow_head = base_text.replace(" 2 4", &format!(" {} 2", usize::MAX));
        assert!(WhisperManifest::parse(Path::new("/tmp/p"), &overflow_head, base_host.clone(), enc.clone()).is_err());

        // Overflowing max_pos * d must return Err without panicking.
        let overflow_pos =
            base_text.replace(" 1 1 1 1 8 16 32", &format!(" 1 1 1 1 8 {} 32", 1usize << (usize::BITS - 4)));
        assert!(WhisperManifest::parse(Path::new("/tmp/p"), &overflow_pos, base_host.clone(), enc.clone()).is_err());

        // Overflowing N_FREQ * n_mels must return Err without panicking.
        let overflow_mels = base_text.replace("dims 8 16 ", &format!("dims {} 16 ", usize::MAX / N_FREQ + 1));
        assert!(WhisperManifest::parse(Path::new("/tmp/p"), &overflow_mels, base_host, enc).is_err());
    }

    #[test]
    fn decode_forced_rejects_overlong_sequence_before_running() {
        let (d, ffn, vocab, t_frames) = (16usize, 32usize, 8usize, 4usize);
        let (text, host) = synthetic_manifest_text(d, ffn, vocab, true, false);
        let manifest =
            WhisperManifest::parse(Path::new("/tmp/p"), &text, host, Some(PathBuf::from("/tmp/p/encoder"))).unwrap();
        let graph_map: BTreeMap<String, usize> =
            manifest.decoder_graph_entries().into_iter().enumerate().map(|(i, (n, _))| (n, i)).collect();
        let embed = vec![0.1f32; vocab * d];
        let pos = vec![0.05f32; manifest.max_pos * d];
        let mut dec = WhisperDecoder::new(&manifest, &graph_map, embed, pos, t_frames, 1, false).unwrap();

        struct PanicGraphs;
        impl DecoderGraphs for PanicGraphs {
            fn run_f32(&mut self, _: usize, _: &[f32], _: &mut [f32]) -> Result<u32> {
                unreachable!("must fail before running graphs")
            }
            fn run_f32_with(&mut self, _: usize, _: impl FnOnce(&mut [f32]), _: impl FnOnce(&[f32])) -> Result<u32> {
                unreachable!("must fail before running graphs")
            }
            fn run_shared_f32(&mut self, _: usize, _: usize, _: &[f32], _: &mut [f32]) -> Result<u64> {
                unreachable!("must fail before running graphs")
            }
            fn is_direct_f32(&mut self, _: usize) -> bool {
                false
            }
        }

        let mut timer = StageTimer::default();
        let forced = vec![1i32; manifest.max_pos + 2];
        let err = dec.decode_forced(&mut PanicGraphs, &forced, None, &mut timer).unwrap_err();
        assert_eq!(err.kind, crate::ErrorKind::OutOfRange);
        assert_eq!(timer.calls, 0);
    }

    #[test]
    fn validate_manifest_graphs_rejects_wrong_size_and_swapped_graphs() {
        let (n_mels, d, ffn, vocab) = (16usize, 32usize, 64usize, 32usize);
        let (text, host) = synthetic_manifest_text_with_mels(n_mels, d, ffn, vocab, true, true);
        let pack = crate::TestPack::new("whisper-graph-shape-p01");
        let graphs_dir = pack.0.join("graphs");
        std::fs::create_dir_all(&graphs_dir).unwrap();
        pack.write("manifest.txt", &text);
        pack.write("host.f32", bytemuck::cast_slice::<f32, u8>(&host));
        pack.write("embed.f32", bytemuck::cast_slice::<f32, u8>(&vec![0.0f32; vocab * d]));
        pack.write("pos.f32", bytemuck::cast_slice::<f32, u8>(&vec![0.0f32; 16 * d]));
        pack.write("mel_filters.f32", bytemuck::cast_slice::<f32, u8>(&vec![0.0f32; 201 * n_mels]));

        let w = [0u8; 64];
        let write = |name: &str, rows: usize, in_ch: usize, out_ch: usize| {
            crate::test_dxnn::write_dxnn(&graphs_dir.join(format!("{name}.dxnn")), rows, in_ch, out_ch, &w, 960);
        };
        write("enc.front", ENC_FRAMES, 32, d);
        write("enc.l00.attn", ENC_FRAMES, d, d);
        write("enc.l00.mlp", ENC_FRAMES, d, d);
        write("dec.ckvg00", ENC_FRAMES, d, 2 * d);
        write("dec.l00.qkv", 1, d, 3 * d);
        write("dec.l00.o", 1, d, d);
        write("dec.l00.cq", 1, d, d);
        write("dec.l00.co", 1, d, d);
        write("dec.l00.mlp", 1, d, d);
        write("dec.head00", 1, d, vocab / 2);
        write("dec.head01", 1, d, vocab / 2);

        let manifest = WhisperManifest::load(&pack.0).unwrap();
        let all_paths: Vec<PathBuf> = manifest.graphs.iter().map(|(_, p)| p.clone()).collect();
        let plan = SessionPlan::open(&all_paths).unwrap();
        validate_manifest_graphs(&manifest, &manifest.graphs, plan.models(), ENC_FRAMES, true).unwrap();

        let opts = WhisperOpenOptions {
            submission: Submission::Automatic,
            submission_from_env: false,
            spin_us: 0,
            threads: 1,
            no_inplace: false,
            batch3_switch: PathSwitch::Unset,
            fast_host_switch: PathSwitch::Unset,
        };
        let (card, _guard) = MockCard::install(32 << 20, dx_uapi::FAST_V2_MAX_MAPPING);

        // 1. Decoder graph larger than manifest expects (dec.l00.o outputs 64 instead of 32).
        write("dec.l00.o", 1, d, 2 * d);
        card.lock().unwrap().calls.clear();
        let err = WhisperRunner::open(manifest.clone(), opts).unwrap_err();
        assert!(err.message.contains("dec.l00.o") && err.message.contains("64") && err.message.contains("32"), "{err}");
        assert!(card.lock().unwrap().calls.is_empty(), "validation must reject before touching the card");

        // 2. Decoder graph smaller than manifest expects (dec.l00.o outputs 16 instead of 32).
        write("dec.l00.o", 1, d, d / 2);
        card.lock().unwrap().calls.clear();
        let err = WhisperRunner::open(manifest.clone(), opts).unwrap_err();
        assert!(err.message.contains("dec.l00.o") && err.message.contains("16") && err.message.contains("32"), "{err}");
        assert!(card.lock().unwrap().calls.is_empty(), "validation must reject before touching the card");

        // 3. Swapped graphs (dec.l00.qkv <-> dec.l00.o).
        write("dec.l00.qkv", 1, d, d);
        write("dec.l00.o", 1, d, 3 * d);
        card.lock().unwrap().calls.clear();
        let err = WhisperRunner::open(manifest, opts).unwrap_err();
        assert!(
            err.message.contains("dec.l00.qkv") && err.message.contains("32") && err.message.contains("96"),
            "{err}"
        );
        assert!(card.lock().unwrap().calls.is_empty(), "swapped graphs must be rejected before upload");
    }

    #[test]
    fn decoder_runtime_rejects_mismatched_slice_lengths_without_panicking() {
        let (d, ffn, vocab, t_frames) = (16usize, 32usize, 8usize, 4usize);
        let (text, host) = synthetic_manifest_text(d, ffn, vocab, true, false);
        let manifest =
            WhisperManifest::parse(Path::new("/tmp/p"), &text, host, Some(PathBuf::from("/tmp/p/encoder"))).unwrap();
        let graph_map: BTreeMap<String, usize> =
            manifest.decoder_graph_entries().into_iter().enumerate().map(|(i, (n, _))| (n, i)).collect();
        let embed = vec![0.1f32; vocab * d];
        let pos = vec![0.05f32; manifest.max_pos * d];
        let mut dec = WhisperDecoder::new(&manifest, &graph_map, embed, pos, t_frames, 1, true).unwrap();

        struct BadSizeGraphs {
            in_len: usize,
            out_len: usize,
        }
        impl DecoderGraphs for BadSizeGraphs {
            fn run_f32(&mut self, _graph: usize, _input: &[f32], _output: &mut [f32]) -> Result<u32> {
                Ok(10)
            }
            fn run_f32_with(
                &mut self,
                _graph: usize,
                fill: impl FnOnce(&mut [f32]),
                read: impl FnOnce(&[f32]),
            ) -> Result<u32> {
                let mut inp = vec![0.0; self.in_len];
                fill(&mut inp);
                let out = vec![0.0; self.out_len];
                read(&out);
                Ok(10)
            }
            fn run_shared_f32(
                &mut self,
                _first: usize,
                _count: usize,
                _input: &[f32],
                _output: &mut [f32],
            ) -> Result<u64> {
                Ok(10)
            }
            fn is_direct_f32(&mut self, _graph: usize) -> bool {
                true
            }
        }

        // cross_kv rejects both too-small and too-large direct output buffers without panicking.
        let enc = vec![0.1f32; t_frames * d];
        for &(in_len, out_len) in &[(t_frames * d, t_frames * 2 * d - 4), (t_frames * d, t_frames * 2 * d + 4)] {
            let mut g = BadSizeGraphs { in_len, out_len };
            let err = dec.cross_kv(&mut g, &enc, None, &mut StageTimer::default()).unwrap_err();
            assert!(err.message.contains("expected"), "{err}");
        }

        // decode_step (linear qkv) rejects both too-small and too-large buffers without panicking.
        for &(in_len, out_len) in &[(d, 3 * d - 1), (d, 3 * d + 1), (d - 1, 3 * d), (d + 1, 3 * d)] {
            let mut g = BadSizeGraphs { in_len, out_len };
            let mut logits = Vec::new();
            let err = dec.decode_step(&mut g, 1, &mut logits, false, None, &mut StageTimer::default()).unwrap_err();
            assert!(err.message.contains("expected"), "{err}");
        }

        // decode_step (fused MLP) rejects mismatched input/output lengths without panicking.
        struct BadMlpGraphs {
            qkv_g: usize,
            mlp_g: usize,
            d: usize,
            mlp_in: usize,
            mlp_out: usize,
        }
        impl DecoderGraphs for BadMlpGraphs {
            fn run_f32(&mut self, _graph: usize, _input: &[f32], _output: &mut [f32]) -> Result<u32> {
                Ok(10)
            }
            fn run_f32_with(
                &mut self,
                graph: usize,
                fill: impl FnOnce(&mut [f32]),
                read: impl FnOnce(&[f32]),
            ) -> Result<u32> {
                let (nin, nout) = if graph == self.qkv_g {
                    (self.d, 3 * self.d)
                } else if graph == self.mlp_g {
                    (self.mlp_in, self.mlp_out)
                } else {
                    (self.d, self.d)
                };
                let mut inp = vec![0.0; nin];
                fill(&mut inp);
                let out = vec![0.0; nout];
                read(&out);
                Ok(10)
            }
            fn run_shared_f32(
                &mut self,
                _first: usize,
                _count: usize,
                _input: &[f32],
                _output: &mut [f32],
            ) -> Result<u64> {
                Ok(10)
            }
            fn is_direct_f32(&mut self, _graph: usize) -> bool {
                true
            }
        }
        let qkv_g = graph_map["dec.l00.qkv"];
        let mlp_g = graph_map["dec.l00.mlp"];
        for &(mlp_in, mlp_out) in &[(d, d - 1), (d, d + 1), (d - 1, d), (d + 1, d)] {
            dec.reset();
            let mut g = BadMlpGraphs { qkv_g, mlp_g, d, mlp_in, mlp_out };
            let mut logits = Vec::new();
            let err = dec.decode_step(&mut g, 1, &mut logits, false, None, &mut StageTimer::default()).unwrap_err();
            assert!(err.message.contains("expected"), "{err}");
        }
    }

    #[test]
    fn f32_to_f16_round_trips_normals_subnormals_and_ties() {
        for &val in &[0.0f32, -0.0, 1.0, -2.0, 0.5, 65504.0, -65504.0, 2.0f32.powi(-14), 2.0f32.powi(-24)] {
            let h = f32_to_f16(val);
            assert_eq!(f16(h).to_bits(), val.to_bits(), "val={val}");
        }
        assert_eq!(f32_to_f16(65520.0), 0x7c00);
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
        assert!(f16(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn suppression_and_begin_suppress_mask_tokens_correctly() {
        let mut lg = vec![0.1, 0.2, 5.0, 9.0, 8.0, 7.0, 4.0, 3.0];
        // On step 0: suppress=[3], begin_suppress=[4, 5] -> 2 (5.0) wins.
        let tok0 = argmax_masked(&mut lg.clone(), &[3], Some(&[4, 5]));
        assert_eq!(tok0, 2);
        // On step > 0: only suppress=[3] -> 4 (8.0) wins.
        let tok1 = argmax_masked(&mut lg, &[3], None);
        assert_eq!(tok1, 4);
        // Out-of-bounds suppress IDs are ignored safely.
        let tok2 = argmax_masked(&mut [1.0, 2.0], &[999, -1], Some(&[100]));
        assert_eq!(tok2, 1);
    }

    #[test]
    fn greedy_decoder_runs_cross_kv_suppression_and_stops_at_eot() {
        let (d, ffn, vocab, t_frames) = (16usize, 32usize, 8usize, 4usize);
        let (text, host) = synthetic_manifest_text(d, ffn, vocab, false, false);
        let manifest =
            WhisperManifest::parse(Path::new("/tmp/p"), &text, host, Some(PathBuf::from("/tmp/p/encoder"))).unwrap();
        let graph_map: BTreeMap<String, usize> =
            manifest.decoder_graph_entries().into_iter().enumerate().map(|(i, (n, _))| (n, i)).collect();
        let head0 = graph_map["dec.head00"];
        let ckv_g = graph_map["dec.ckvg00"];
        let qkv_g = graph_map["dec.l00.qkv"];
        let fc1_g = graph_map["dec.l00.fc1"];
        let fc2_g = graph_map["dec.l00.fc2"];

        let embed: Vec<f32> = (0..vocab * d).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        let pos: Vec<f32> = (0..manifest.max_pos * d).map(|i| ((i % 5) as f32 - 2.0) * 0.05).collect();
        let mut dec = WhisperDecoder::new(&manifest, &graph_map, embed, pos, t_frames, 2, true).unwrap();

        struct MockGraphs {
            ckv_g: usize,
            qkv_g: usize,
            fc1_g: usize,
            fc2_g: usize,
            head0: usize,
            head_calls: usize,
            head_script: Vec<[f32; 8]>,
        }
        impl DecoderGraphs for MockGraphs {
            fn run_f32(&mut self, graph: usize, input: &[f32], output: &mut [f32]) -> Result<u32> {
                if graph == self.ckv_g {
                    for (i, o) in output.iter_mut().enumerate() {
                        *o = input[i % input.len()] * 0.5;
                    }
                } else if graph == self.qkv_g {
                    for (i, o) in output.iter_mut().enumerate() {
                        *o = input[i % input.len()];
                    }
                } else if graph == self.fc1_g {
                    for (i, o) in output.iter_mut().enumerate() {
                        *o = input[i % input.len()] * 0.25;
                    }
                } else if graph == self.fc2_g {
                    for (i, o) in output.iter_mut().enumerate() {
                        *o = input[i];
                    }
                } else {
                    for (o, &x) in output.iter_mut().zip(input) {
                        *o = x * 0.1;
                    }
                }
                Ok(100)
            }
            fn run_f32_with(
                &mut self,
                graph: usize,
                fill: impl FnOnce(&mut [f32]),
                read: impl FnOnce(&[f32]),
            ) -> Result<u32> {
                let (nin, nout) = if graph == self.ckv_g {
                    (4 * 16, 4 * 32)
                } else if graph == self.qkv_g {
                    (16, 48)
                } else if graph == self.fc1_g {
                    (16, 32)
                } else if graph == self.fc2_g {
                    (32, 16)
                } else {
                    (16, 16)
                };
                let mut inp = vec![0.0; nin];
                fill(&mut inp);
                let mut out = vec![0.0; nout];
                let us = self.run_f32(graph, &inp, &mut out)?;
                read(&out);
                Ok(us)
            }
            fn run_shared_f32(
                &mut self,
                first: usize,
                count: usize,
                _input: &[f32],
                output: &mut [f32],
            ) -> Result<u64> {
                assert_eq!((first, count), (self.head0, 2));
                let row = self.head_script[self.head_calls];
                self.head_calls += 1;
                output[..8].copy_from_slice(&row);
                Ok(250)
            }
            fn is_direct_f32(&mut self, _graph: usize) -> bool {
                true
            }
        }

        let mut mock = MockGraphs {
            ckv_g,
            qkv_g,
            fc1_g,
            fc2_g,
            head0,
            head_calls: 0,
            head_script: vec![
                // Step 0: token 3 is suppressed, tokens 4 & 5 are begin_suppressed -> token 6 wins!
                [0.0, 0.0, 0.0, 10.0, 9.0, 8.0, 7.0, 1.0],
                // Step 1: token 3 is still suppressed, token 4 is now allowed -> token 4 wins!
                [0.0, 0.0, 0.0, 10.0, 9.0, 5.0, 1.0, 1.0],
                // Step 2: token 5 (eot) wins -> loop stops immediately!
                [0.0, 0.0, 0.0, 10.0, 2.0, 8.0, 1.0, 1.0],
            ],
        };
        let enc: Vec<f32> = (0..t_frames * d).map(|i| ((i % 11) as f32 - 5.0) * 0.2).collect();
        let mut ckv_timer = StageTimer::default();
        dec.cross_kv(&mut mock, &enc, None, &mut ckv_timer).unwrap();
        assert_eq!(ckv_timer.calls, 1);

        let mut dec_timer = StageTimer::default();
        let ids = dec.decode_greedy(&mut mock, 10, None, &mut dec_timer).unwrap();
        // Prompt [1, 2] + generated [6, 4, 5(eot)].
        assert_eq!(ids, vec![1, 2, 6, 4, 5]);
        assert_eq!(dec.step(), 4);
        // 1 prompt prefix step (no head) + 3 predicting steps (3 head calls).
        assert_eq!(mock.head_calls, 3);
        assert!(dec_timer.npu_fw_batch_s > 0.0);
    }

    #[test]
    fn timing_json_includes_published_fields_and_paths() {
        let summary = WhisperRunSummary {
            tool: "dx_open_whisper".into(),
            model: "whisper-large-v3-turbo".into(),
            encoder_kind: EncoderKind::ThreeCore,
            encoder_batch3: true,
            encoder_batch3_calls: 640,
            encoder_serial_calls: 0,
            residency: Residency {
                graphs: 189,
                device_bytes: 1_234_567_890,
                graph_bytes: 1_200_000_000,
                io_bytes: 34_567_890,
                dma_buffers: 2,
                pinned_buffers: 2,
                mapped_bytes: 2_727_936,
                spin_us: 2000,
                batch_capacity: 32,
            },
            fast_only: true,
            runs: 1,
            warmup: 0,
            load_s: 0.5,
            threads: 6,
            tokens: 12,
            prompt_tokens: 4,
            enc_only: false,
            inplace_io: true,
            decode_steps: 11,
            decode_submissions: 240,
            decode_graph_ops: 300,
            encoder_submissions: 640,
            t_mel: vec![0.003],
            t_enc: vec![1.739],
            t_ckv: vec![0.034],
            t_dec: vec![0.207],
            t_total: vec![1.983],
            enc_fw: vec![1.2],
            enc_host: vec![0.25],
            dec_fw: vec![0.08],
            dec_host: vec![0.014],
            dec_wall_npu: vec![0.19],
            dec_fwb: vec![0.14],
            ckv_fw: vec![0.009],
            ckv_host: vec![0.003],
            ckv_wall: vec![0.031],
            paths: vec![host_math()],
        };
        let text = format_timing_json(&summary);
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        for key in [
            "model",
            "submission",
            "mapped_bytes",
            "spin_us",
            "dma_buffers",
            "pinned_buffers",
            "batch_capacity",
            "split",
            "fast_only",
            "session_switches",
            "session_switch_s_total",
            "runs",
            "warmup",
            "graphs",
            "device_bytes",
            "load_s",
            "threads",
            "tokens",
            "prompt_tokens",
            "median",
            "decode_steps",
            "decode_submissions",
            "decode_graph_ops",
            "submissions_per_step",
            "encoder_submissions",
            "inplace_io",
            "encoder_s",
            "transcribe_s",
            "mel_s",
            "paths",
            "encoder_kind",
            "encoder_batch3",
        ] {
            assert!(v.get(key).is_some(), "missing key {key} in timing.json");
        }
        assert_eq!(v["paths"].as_array().unwrap().len(), 1);
        assert_eq!(v["paths"][0]["path"], "host_math");
    }

    #[test]
    fn whisper_host_receipt_reports_levels_and_invalid_simd_switch() {
        let dims = WhisperDims::large_v3_turbo();
        let (off_fast, off_receipt) = whisper_host_receipt(&dims, PathSwitch::Off, SimdCap::Default);
        assert!(!off_fast);
        assert_eq!(off_receipt.to_string(), "path=whisper_host mode=default level=reference source=env");

        let (inv_fast, inv_receipt) = whisper_host_receipt(&dims, PathSwitch::Unset, SimdCap::Invalid);
        assert_eq!(inv_receipt.source, "env");
        let (def_fast, def_receipt) = whisper_host_receipt(&dims, PathSwitch::Unset, SimdCap::Default);
        assert_eq!(inv_fast, def_fast);
        assert_eq!(inv_receipt.level, def_receipt.level);
        if def_fast {
            assert_eq!(inv_receipt.reason, Some("invalid_value"));
        } else {
            assert_eq!(inv_receipt.reason, def_receipt.reason);
        }

        let (cap_fast, cap_receipt) = whisper_host_receipt(&dims, PathSwitch::Unset, SimdCap::Avx2);
        assert_eq!(cap_receipt.source, "env");
        if cap_fast {
            assert_eq!(cap_receipt.to_string(), "path=whisper_host mode=fast level=avx2 source=env");
        } else {
            let expected_reason = if cfg!(target_arch = "x86_64") { "no_avx2" } else { "unsupported_arch" };
            assert_eq!(
                cap_receipt.to_string(),
                format!("path=whisper_host mode=default level=reference source=env reason={expected_reason}")
            );
        }

        // Distinct reasons: unsupported_arch, unsupported_shape, no_avx2.
        assert_eq!(resolve_fast_host_level(false, &dims, Some("avx512")), Err("unsupported_arch"));
        let mut bad_frames = dims;
        bad_frames.enc_frames = 10;
        assert_eq!(resolve_fast_host_level(true, &bad_frames, Some("avx512")), Err("unsupported_shape"));
        let mut bad_hd = dims;
        bad_hd.head_dim = 32;
        assert_eq!(resolve_fast_host_level(true, &bad_hd, Some("avx512")), Err("unsupported_shape"));
        let mut odd_heads = dims;
        odd_heads.heads = 3;
        assert_eq!(resolve_fast_host_level(true, &odd_heads, Some("avx512")), Err("unsupported_shape"));
        assert_eq!(resolve_fast_host_level(true, &dims, None), Err("no_avx2"));
        assert_eq!(resolve_fast_host_level(true, &dims, Some("avx2")), Ok("avx2"));

        // invalid_value must not hide unsupported_arch, unsupported_shape, no_avx2, or legacy_encoder.
        for reason in ["unsupported_arch", "unsupported_shape", "no_avx2", "legacy_encoder"] {
            let (fast, receipt) = whisper_host_receipt_for(Err(reason), PathSwitch::Unset, SimdCap::Default);
            assert!(!fast);
            assert_eq!(
                receipt.to_string(),
                format!("path=whisper_host mode=default level=reference source=default reason={reason}")
            );

            let (fast_inv, receipt_inv) = whisper_host_receipt_for(Err(reason), PathSwitch::Unset, SimdCap::Invalid);
            assert!(!fast_inv);
            assert_eq!(
                receipt_inv.to_string(),
                format!("path=whisper_host mode=default level=reference source=env reason={reason}")
            );
        }

        // invalid_value IS reported when no stronger hardware/shape/legacy fallback applies.
        let (ok_inv_fast, ok_inv_receipt) = whisper_host_receipt_for(Ok("avx512"), PathSwitch::Unset, SimdCap::Invalid);
        assert!(ok_inv_fast);
        assert_eq!(
            ok_inv_receipt.to_string(),
            "path=whisper_host mode=fast level=avx512 source=env reason=invalid_value"
        );
        let (legacy_off_fast, legacy_off_receipt) =
            whisper_host_receipt_for(Err("legacy_encoder"), PathSwitch::Off, SimdCap::Invalid);
        assert!(!legacy_off_fast);
        assert_eq!(
            legacy_off_receipt.to_string(),
            "path=whisper_host mode=default level=reference source=env reason=invalid_value"
        );
        let (legacy_off_def, legacy_off_def_receipt) =
            whisper_host_receipt_for(Err("legacy_encoder"), PathSwitch::Off, SimdCap::Default);
        assert!(!legacy_off_def);
        assert_eq!(legacy_off_def_receipt.to_string(), "path=whisper_host mode=default level=reference source=env");
    }
}
