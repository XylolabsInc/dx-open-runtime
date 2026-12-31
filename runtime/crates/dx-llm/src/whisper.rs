// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Open-stack Whisper encoder (`medium`, `large-v3`, `large-v3-turbo`) on DX-M1.
//!
//! Runs `dxcc`-compiled `FORMATTED` INT8 linear graphs (`Q`, `K`, `V`, `O`) and ungated fused
//! MLP graphs (`FC1 -> GELU -> FC2` from `dxcc_target::m1a_whisper::whisper_mlp_rows`) with:
//! - Default path (`DX_WHISPER_BATCH3` unset or `1`): concurrent 3-core `EXEC_BATCH` via
//!   [`Session::arena_packed`], sharing each graph's resident weight blob across all three cores
//!   with compact output readback (zero scratch copied over PCIe):
//!   - `[Q, K, V]` run as a 3-graph shared-input batch over one `S`-row chunk (`S = 125`),
//!   - `O` and fused `MLP` run 3 independent `S`-row chunks simultaneously across the 3 cores
//!     (`1500 / 125 = 12` chunks = 4 three-core batches per projection, zero padding waste).
//! - Opt-out serial path (`DX_WHISPER_BATCH3=0`): serial single-core `Session::run_raw_with`.
//! - L1-resident Flash-tiled multi-head self-attention (`6x16` FMA microkernel, vectorized
//!   Cephes online softmax, reusable per-head workspace, parallel over heads, zero `T x T` score
//!   buffer allocation) and `6x16` FMA GEMM Conv1d front-end stem.

use crate::kernels::{exp_cephes, hsum8};
use crate::prefill::each_row;
use crate::quant::{EncodeParallel, TwoPlane, encode_vla_rows, fill_blocks};
use crate::{Error, Residency, Result, Submission, ms, pool};
use dx_rt::{
    Arena, COMMAND_BYTES, DType, Model, PackedMember, PathSwitch, RowInputConversion, Session, SessionPlan,
    VlaRowInput, check_packed, packed_commands, packed_places,
};
use dxnn::Container;
use rayon::ThreadPool;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub mod decoder;
pub mod mel;
#[cfg(target_arch = "x86_64")]
mod tiled;

/// Environment switch for the tiled AVX-512 or AVX2 Whisper host encoder on supported CPUs (on by default; set to `0` for the reference path).
pub const ENV_WHISPER_FAST_HOST: &str = "DX_WHISPER_FAST_HOST";

/// Environment switch capping the Whisper host SIMD level (`avx2` or `avx512`).
pub const ENV_WHISPER_SIMD: &str = "DX_WHISPER_SIMD";

/// Environment switch for 3-core `EXEC_BATCH` execution via `Session::arena_packed` (on by default; set to `0` to run serially).
pub const ENV_WHISPER_BATCH3: &str = "DX_WHISPER_BATCH3";

/// Number of concurrent NPU cores targeted by 3-core batched execution.
pub const CORES: usize = 3;

/// LayerNorm epsilon for OpenAI Whisper.
const LN_EPS: f64 = 1e-5;

/// Parsed value of [`ENV_WHISPER_SIMD`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SimdCap {
    /// Unset: pick the highest instruction set the CPU supports.
    Default,
    /// Cap host kernels to AVX2 + FMA (`DX_WHISPER_SIMD=avx2`).
    Avx2,
    /// Allow up to AVX-512 (`DX_WHISPER_SIMD=avx512` or `auto`).
    Avx512,
    /// Unrecognized value: keep default detection and report `invalid_value`.
    Invalid,
}

impl SimdCap {
    pub(crate) fn read() -> Self {
        Self::parse(std::env::var_os(ENV_WHISPER_SIMD).as_deref())
    }

    pub(crate) fn parse(raw: Option<&std::ffi::OsStr>) -> Self {
        let Some(raw) = raw else {
            return Self::Default;
        };
        let Some(text) = raw.to_str() else {
            return Self::Invalid;
        };
        match text.trim().to_ascii_lowercase().as_str() {
            "avx2" => Self::Avx2,
            "avx512" | "auto" => Self::Avx512,
            _ => Self::Invalid,
        }
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) fn apply(
        self,
        detected: Option<dx_uapi::whisper_simd::WhisperSimd>,
    ) -> Option<dx_uapi::whisper_simd::WhisperSimd> {
        match self {
            Self::Avx2 => detected.map(dx_uapi::whisper_simd::WhisperSimd::cap_avx2),
            Self::Default | Self::Avx512 | Self::Invalid => detected,
        }
    }

    pub(crate) const fn is_from_env(self) -> bool {
        !matches!(self, Self::Default)
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn detect_simd_with(cap: SimdCap) -> Option<dx_uapi::whisper_simd::WhisperSimd> {
    cap.apply(dx_uapi::whisper_simd::WhisperSimd::detect())
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn detect_whisper_simd() -> Option<dx_uapi::whisper_simd::WhisperSimd> {
    detect_simd_with(SimdCap::read())
}

/// Whether 3-core `EXEC_BATCH` execution is enabled (`DX_WHISPER_BATCH3`, on by default).
pub fn batch3_enabled() -> bool {
    PathSwitch::read(ENV_WHISPER_BATCH3).enabled(true)
}

/// SIMD level (`"avx512"` or `"avx2"`) selected for the fast host encoder path on this CPU
/// for `dims` (honoring [`ENV_WHISPER_SIMD`]), or `None` when the reference path is used.
pub fn fast_host_level(dims: &WhisperDims) -> Option<&'static str> {
    fast_host_level_with(dims, SimdCap::read()).ok()
}

pub(crate) fn fast_host_shape_ok(dims: &WhisperDims) -> bool {
    dims.enc_frames == 1500 && dims.head_dim == 64 && dims.heads > 0 && dims.heads.is_multiple_of(2)
}

pub(crate) fn resolve_fast_host_level(
    arch_supported: bool,
    dims: &WhisperDims,
    detected_level: Option<&'static str>,
) -> std::result::Result<&'static str, &'static str> {
    if !arch_supported {
        return Err("unsupported_arch");
    }
    if !fast_host_shape_ok(dims) {
        return Err("unsupported_shape");
    }
    detected_level.ok_or("no_avx2")
}

pub(crate) fn fast_host_level_with(
    dims: &WhisperDims,
    cap: SimdCap,
) -> std::result::Result<&'static str, &'static str> {
    #[cfg(target_arch = "x86_64")]
    let (arch_supported, detected_level) = (true, detect_simd_with(cap).map(dx_uapi::whisper_simd::WhisperSimd::level));
    #[cfg(not(target_arch = "x86_64"))]
    let (arch_supported, detected_level) = {
        let _ = cap;
        (false, None)
    };
    resolve_fast_host_level(arch_supported, dims, detected_level)
}

/// Whether the AVX-512 or AVX2 fast host encoder path is supported on this CPU for `dims`.
pub fn fast_host_supported(dims: &WhisperDims) -> bool {
    fast_host_level(dims).is_some()
}

/// Dimensions of a Whisper encoder (`medium`, `large-v3`, `large-v3-turbo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhisperDims {
    pub enc_layers: usize,
    pub dec_layers: usize,
    pub d_model: usize,
    pub f_model: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub mel_bins: usize,
    pub enc_frames: usize,
    pub chunk_rows: usize,
}

impl WhisperDims {
    pub const fn medium() -> Self {
        Self {
            enc_layers: 24,
            dec_layers: 24,
            d_model: 1024,
            f_model: 4096,
            heads: 16,
            head_dim: 64,
            mel_bins: 80,
            enc_frames: 1500,
            chunk_rows: 125,
        }
    }

    pub const fn large_v3() -> Self {
        Self {
            enc_layers: 32,
            dec_layers: 32,
            d_model: 1280,
            f_model: 5120,
            heads: 20,
            head_dim: 64,
            mel_bins: 128,
            enc_frames: 1500,
            chunk_rows: 125,
        }
    }

    pub const fn large_v3_turbo() -> Self {
        Self { dec_layers: 4, ..Self::large_v3() }
    }

    pub fn validate(&self) -> Result<()> {
        if self.enc_layers == 0
            || self.d_model == 0
            || !self.d_model.is_multiple_of(64)
            || self.f_model == 0
            || !self.f_model.is_multiple_of(64)
            || self.heads == 0
            || self.head_dim == 0
            || self.heads.checked_mul(self.head_dim) != Some(self.d_model)
            || self.enc_layers.checked_mul(Self::graphs_per_layer()).is_none()
            || self.mel_bins == 0
            || self.enc_frames == 0
            || self.chunk_rows < 2
        {
            return Err(Error::invalid(format!("invalid Whisper encoder dimensions: {self:?}")));
        }
        Ok(())
    }

    /// Number of graphs per encoder layer: `q`, `k`, `v`, `o`, `mlp` (5 graphs/layer).
    pub const fn graphs_per_layer() -> usize {
        5
    }

    /// Total encoder graphs (`enc_layers * 5`).
    pub const fn total_graphs(&self) -> usize {
        self.enc_layers * Self::graphs_per_layer()
    }

    /// Graph index for `(layer, slot)` where slot is `0=q, 1=k, 2=v, 3=o, 4=mlp`.
    pub const fn graph_id(&self, layer: usize, slot: usize) -> usize {
        layer * Self::graphs_per_layer() + slot
    }

    /// Total `chunk_rows` chunks required to cover `enc_frames`.
    pub const fn chunk_count(&self) -> usize {
        self.enc_frames.div_ceil(self.chunk_rows)
    }
}

/// Host input encoding mode for a Whisper `FORMATTED` INT8 graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WhisperInputMode {
    /// Dynamic per-row gain (`scaled_absmax`) on a 1-plane INT8 grid (`Q`, `K`, `V`, `O` only;
    /// invalid for fused `MLP` because `GELU` is non-homogeneous).
    ///
    /// Contract: because the host multiplies the graph output by per-row `gain`, the compiled
    /// graph must carry ONLY zero or `DynamicZeroOffset` (`-off * s * (W * 1)`) in its prefix
    /// bias; real layer biases belong in `WhisperLayerAux::{b_q,b_k,b_v,b_o}` so they are added
    /// on the host after rescaling.
    DynamicOnePlane { inv: f32, off: f32 },
    /// Static 1-plane INT8 grid (`inv_x`, `off_x`, no per-row gain — preserves GELU non-homogeneity).
    StaticOnePlane { inv_x: f32, off_x: f32 },
    /// Static 2-plane 15-bit INT8 grid (`hi = round(inv_x * x)`, `lo = round(k * (inv_x * x - hi))`).
    StaticTwoPlane { inv_x: f32, k: f32 },
}

impl WhisperInputMode {
    pub const fn planes(self) -> usize {
        match self {
            Self::DynamicOnePlane { .. } | Self::StaticOnePlane { .. } => 1,
            Self::StaticTwoPlane { .. } => 2,
        }
    }

    /// Validate that all quantization constants are finite, positive, and define a valid grid.
    pub fn validate(self) -> Result<()> {
        match self {
            Self::DynamicOnePlane { inv, off } | Self::StaticOnePlane { inv_x: inv, off_x: off } => {
                if !inv.is_finite() || inv <= 0.0 || !off.is_finite() {
                    return Err(Error::invalid(format!("invalid Whisper 1-plane quantization (inv={inv}, off={off})")));
                }
                let lo = (-128.0 - off) / inv;
                let hi = (127.0 - off) / inv;
                if !lo.is_finite() || !hi.is_finite() || lo >= 0.0 || hi <= 0.0 {
                    return Err(Error::invalid(format!(
                        "Whisper 1-plane offset {off} leaves no symmetric radius around zero (inv={inv})"
                    )));
                }
                Ok(())
            }
            Self::StaticTwoPlane { inv_x, k } => {
                if !inv_x.is_finite() || inv_x <= 0.0 || !k.is_finite() || k <= 0.0 {
                    return Err(Error::invalid(format!("invalid Whisper 2-plane quantization (inv_x={inv_x}, k={k})")));
                }
                Ok(())
            }
        }
    }
}

/// Host weights and quantization scales for one Whisper encoder layer.
#[derive(Clone, Debug)]
pub struct WhisperLayerAux {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    /// Optional SmoothQuant input scales applied BEFORE any block-128 Hadamard rotation
    /// (`H_128 * diag(s) * x`), length `D` or empty.
    pub qkv_in_scale: Vec<f32>,
    pub o_in_scale: Vec<f32>,
    pub mlp_in_scale: Vec<f32>,
    /// Optional biases added on the host after NPU output unpacking (mandatory here for real
    /// biases whenever the corresponding projection uses [`WhisperInputMode::DynamicOnePlane`]).
    pub b_q: Vec<f32>,
    pub b_k: Vec<f32>,
    pub b_v: Vec<f32>,
    pub b_o: Vec<f32>,
    pub b_mlp: Vec<f32>,
    /// Whether block-128 Walsh-Hadamard rotation is applied before `Q/K/V`, `O`, and `MLP`.
    pub hadamard_qkv: bool,
    pub hadamard_o: bool,
    pub hadamard_mlp: bool,
    pub qkv_mode: WhisperInputMode,
    pub o_mode: WhisperInputMode,
    pub mlp_mode: WhisperInputMode,
}

/// Complete host parameters for an open-stack Whisper encoder.
#[derive(Clone, Debug)]
pub struct WhisperPack {
    pub dims: WhisperDims,
    /// Conv1d stem 1: `[d_model, mel_bins, 3]` and bias `[d_model]` (stride 1, pad 1).
    pub conv1_w: Vec<f32>,
    pub conv1_b: Vec<f32>,
    /// Conv1d stem 2: `[d_model, d_model, 3]` and bias `[d_model]` (stride 2, pad 1).
    pub conv2_w: Vec<f32>,
    pub conv2_b: Vec<f32>,
    /// Positional embedding `[enc_frames, d_model]`.
    pub pos_emb: Vec<f32>,
    pub layers: Vec<WhisperLayerAux>,
    pub ln_post_w: Vec<f32>,
    pub ln_post_b: Vec<f32>,
}

impl WhisperPack {
    pub fn graph_paths(&self, graphs_dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::with_capacity(self.dims.total_graphs());
        for l in 0..self.dims.enc_layers {
            for suffix in ["q", "k", "v", "o", "mlp"] {
                out.push(graphs_dir.join(format!("enc_l{l:02}_{suffix}.dxnn")));
            }
        }
        out
    }

    pub fn validate(&self) -> Result<()> {
        self.dims.validate()?;
        let d = self.dims.d_model;
        let conv1_len = d
            .checked_mul(self.dims.mel_bins)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::invalid("Whisper pack conv1 dimensions overflow"))?;
        let conv2_len = d
            .checked_mul(d)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::invalid("Whisper pack conv2 dimensions overflow"))?;
        let pos_len = self
            .dims
            .enc_frames
            .checked_mul(d)
            .ok_or_else(|| Error::invalid("Whisper pack pos_emb dimensions overflow"))?;
        if self.conv1_w.len() != conv1_len
            || self.conv1_b.len() != d
            || self.conv2_w.len() != conv2_len
            || self.conv2_b.len() != d
            || self.pos_emb.len() != pos_len
            || self.layers.len() != self.dims.enc_layers
            || self.ln_post_w.len() != d
            || self.ln_post_b.len() != d
        {
            return Err(Error::invalid("Whisper pack tensor shapes do not match dims"));
        }
        for (l, lay) in self.layers.iter().enumerate() {
            if lay.ln1_w.len() != d || lay.ln1_b.len() != d || lay.ln2_w.len() != d || lay.ln2_b.len() != d {
                return Err(Error::invalid(format!("Whisper layer {l} LayerNorm length mismatch")));
            }
            for (name, vec) in [
                ("qkv_in_scale", &lay.qkv_in_scale),
                ("o_in_scale", &lay.o_in_scale),
                ("mlp_in_scale", &lay.mlp_in_scale),
                ("b_q", &lay.b_q),
                ("b_k", &lay.b_k),
                ("b_v", &lay.b_v),
                ("b_o", &lay.b_o),
                ("b_mlp", &lay.b_mlp),
            ] {
                if !vec.is_empty() && vec.len() != d {
                    return Err(Error::invalid(format!("Whisper layer {l} {name} length {}", vec.len())));
                }
                if vec.iter().any(|v| !v.is_finite()) {
                    return Err(Error::invalid(format!("Whisper layer {l} {name} contains non-finite values")));
                }
            }
            if (lay.hadamard_qkv || lay.hadamard_o || lay.hadamard_mlp) && !d.is_multiple_of(128) {
                return Err(Error::invalid("block-128 Hadamard requires d_model divisible by 128"));
            }
            lay.qkv_mode.validate()?;
            lay.o_mode.validate()?;
            lay.mlp_mode.validate()?;
            if matches!(lay.mlp_mode, WhisperInputMode::DynamicOnePlane { .. }) {
                return Err(Error::invalid(format!(
                    "Whisper layer {l} mlp_mode cannot use DynamicOnePlane (GELU is non-homogeneous)"
                )));
            }
        }
        Ok(())
    }
}

/// Detailed timing counters (milliseconds) for one Whisper encoder pass.
///
/// Note on `*_fw_ms`: in 3-core batched mode, `Session::arena_packed` returns the sum of all 3
/// cores' `inf_time` microseconds, so `qkv_fw_ms`, `o_fw_ms`, and `mlp_fw_ms` record the **mean
/// per-core firmware time** (`sum(inf_time) / 3`), whereas `*_wall_ms` measures actual batch wall
/// time (which is bounded by the slowest core plus host-device transfers).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WhisperTiming {
    pub wall_ms: f64,
    pub conv_ms: f64,
    pub qkv_wall_ms: f64,
    /// Mean per-core firmware time in batched mode (exact firmware time in serial mode).
    pub qkv_fw_ms: f64,
    pub attn_ms: f64,
    pub o_wall_ms: f64,
    /// Mean per-core firmware time in batched mode (exact firmware time in serial mode).
    pub o_fw_ms: f64,
    pub mlp_wall_ms: f64,
    /// Mean per-core firmware time in batched mode (exact firmware time in serial mode).
    pub mlp_fw_ms: f64,
    pub host_norm_pack_ms: f64,
    /// Time spent unpacking projection outputs and applying their host-side gains.
    pub host_unpack_ms: f64,
    pub batch3_calls: usize,
    pub serial_calls: usize,
}

/// Compact copyable output layout descriptor (avoids cloning `Model` on every dispatch).
#[derive(Clone, Copy, Debug)]
struct OutputDesc {
    offset: usize,
    stride: usize,
    channels: usize,
    dtype: DType,
}

impl OutputDesc {
    fn from_model(m: &Model) -> Result<Self> {
        let out_t = m.outputs.first().ok_or_else(|| Error::runtime("missing Whisper output tensor"))?;
        Ok(Self { offset: out_t.offset as usize, stride: out_t.stride, channels: out_t.channels, dtype: out_t.dtype })
    }
}

/// One precomputed 3-member [`Session::arena_packed`] plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packed3Group {
    pub members: [PackedMember; CORES],
    /// Total upload bytes (`in_bytes` for shared-input `[Q,K,V]`, `3 * in_bytes` for seq-parallel).
    pub upload_bytes: usize,
    /// Per-member output bytes copied back.
    pub output_bytes: usize,
    /// Total arena I/O + scratch extent from offset 0.
    pub arena_extent: u64,
    /// Coherent execution window bytes required (`4096 + upload_bytes + 3 * output_len`).
    pub window_bytes: u64,
}

/// Precomputed arena layout and 3-core `EXEC_BATCH` plan tables for a set of encoder graphs.
#[derive(Clone, Debug)]
pub struct Batch3Plan {
    pub arena: Arena,
    /// Per-graph 3-core sequence-parallel plan (for `O` and `MLP` graphs, `None` for `Q/K/V`).
    pub seq3: Vec<Option<Packed3Group>>,
    /// Per-layer 3-core shared-input plan for `[Q, K, V]`.
    pub qkv3: Vec<Packed3Group>,
    /// Required coherent window bytes across all groups.
    pub max_window_bytes: u64,
}

impl Batch3Plan {
    /// Build and validate (`check_packed`) all 3-core command lists and arena offsets from resident
    /// graph metadata and raw `rmap` streams without opening the device.
    pub fn build(dims: &WhisperDims, models: &[Model], rmaps: &[Vec<u8>]) -> Result<Self> {
        dims.validate()?;
        if models.len() != dims.total_graphs() || rmaps.len() != models.len() {
            return Err(Error::invalid("graph/rmap count does not match WhisperDims::total_graphs"));
        }
        // Pass 1: validate shared-input Q/K/V compatibility and compute the transient I/O + scratch
        // high-water mark so all immutable command lists sit strictly behind [0 .. max_io_extent).
        let mut max_io_extent = 0u64;
        let mut max_window_bytes = 0u64;
        for l in 0..dims.enc_layers {
            let qkv_ids = [dims.graph_id(l, 0), dims.graph_id(l, 1), dims.graph_id(l, 2)];
            let (mq, mk, mv) = (&models[qkv_ids[0]], &models[qkv_ids[1]], &models[qkv_ids[2]]);
            if mq.input_bytes != mk.input_bytes || mq.input_bytes != mv.input_bytes {
                return Err(Error::invalid(format!(
                    "Whisper layer {l} Q/K/V input_bytes mismatch: {}, {}, {}",
                    mq.input_bytes, mk.input_bytes, mv.input_bytes
                )));
            }
            if mq.output_bytes != mk.output_bytes || mq.output_bytes != mv.output_bytes {
                return Err(Error::invalid(format!(
                    "Whisper layer {l} Q/K/V output_bytes mismatch: {}, {}, {}",
                    mq.output_bytes, mk.output_bytes, mv.output_bytes
                )));
            }
            let (io_ext, win) = group_extents(&qkv_ids.map(|id| (&models[id], 0u64)), u64::from(mq.input_bytes))?;
            max_io_extent = max_io_extent.max(io_ext);
            max_window_bytes = max_window_bytes.max(win);
            // Sequence-parallel O and MLP (3 copies of the same graph on 3 consecutive chunks)
            for slot in [3usize, 4usize] {
                let id = dims.graph_id(l, slot);
                let in_b = u64::from(models[id].input_bytes);
                let members = [(&models[id], 0), (&models[id], in_b), (&models[id], 2 * in_b)];
                let (io_ext, win) = group_extents(&members, 3 * in_b)?;
                max_io_extent = max_io_extent.max(io_ext);
                max_window_bytes = max_window_bytes.max(win);
            }
        }
        let mut cursor = max_io_extent.next_multiple_of(64);
        let mut tables: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut seq3 = vec![None; models.len()];
        let mut qkv3 = Vec::with_capacity(dims.enc_layers);

        // Pass 2: rewrite and verify every 3-member command list via dx_rt::packed_commands + check_packed.
        for l in 0..dims.enc_layers {
            let qkv_ids = [dims.graph_id(l, 0), dims.graph_id(l, 1), dims.graph_id(l, 2)];
            let qkv_spec = qkv_ids.map(|id| (id, 0u64));
            let sent = u64::from(models[qkv_ids[0]].input_bytes);
            let group = build_packed3_group(&qkv_spec, sent, models, rmaps, &mut cursor, &mut tables)?;
            qkv3.push(group);

            for slot in [3usize, 4usize] {
                let id = dims.graph_id(l, slot);
                let in_b = u64::from(models[id].input_bytes);
                let seq_spec = [(id, 0), (id, in_b), (id, 2 * in_b)];
                let group = build_packed3_group(&seq_spec, 3 * in_b, models, rmaps, &mut cursor, &mut tables)?;
                seq3[id] = Some(group);
            }
        }
        let arena_bytes = cursor.div_ceil(dx_uapi::PAGE) * dx_uapi::PAGE;
        Ok(Self { arena: Arena { bytes: arena_bytes, tables, files: Vec::new() }, seq3, qkv3, max_window_bytes })
    }

    /// Build a standalone 3-core sequence-parallel plan for one single graph (used for isolated
    /// microbenchmarks and host unit tests).
    pub fn build_single(model: &Model, rmap: &[u8]) -> Result<(Arena, Packed3Group)> {
        let in_b = u64::from(model.input_bytes);
        let (io_ext, _) = group_extents(&[(model, 0), (model, in_b), (model, 2 * in_b)], 3 * in_b)?;
        let mut cursor = io_ext.next_multiple_of(64);
        let mut tables = Vec::new();
        let models = std::slice::from_ref(model);
        let rmaps = [rmap.to_vec()];
        let group = build_packed3_group(
            &[(0, 0), (0, in_b), (0, 2 * in_b)],
            3 * in_b,
            models,
            &rmaps,
            &mut cursor,
            &mut tables,
        )?;
        let arena_bytes = cursor.div_ceil(dx_uapi::PAGE) * dx_uapi::PAGE;
        Ok((Arena { bytes: arena_bytes, tables, files: Vec::new() }, group))
    }
}

fn group_extents(members: &[(&Model, u64); CORES], sent: u64) -> Result<(u64, u64)> {
    let mut out_compact = 0u64;
    let mut scratch = 0u64;
    for &(m, _) in members {
        if !m.input_bytes.is_multiple_of(64) || !m.output_arena.is_multiple_of(64) {
            return Err(Error::invalid("Whisper packed3 member I/O or arena is not 64-byte aligned"));
        }
        let len = u64::from(m.output_bytes).next_multiple_of(64);
        if len > u64::from(m.output_arena) {
            return Err(Error::invalid("Whisper packed3 member output exceeds output_arena"));
        }
        out_compact += len;
        scratch += u64::from(m.output_arena) - len;
    }
    let io_extent = sent + out_compact + scratch;
    let window = dx_uapi::PAGE + sent + out_compact;
    Ok((io_extent, window))
}

fn build_packed3_group(
    spec: &[(usize, u64); CORES],
    sent: u64,
    models: &[Model],
    rmaps: &[Vec<u8>],
    cursor: &mut u64,
    tables: &mut Vec<(u64, Vec<u8>)>,
) -> Result<Packed3Group> {
    let pair = spec.map(|(id, inp)| (&models[id], inp));
    let (arena_extent, window_bytes) = group_extents(&pair, sent)?;
    let places = packed_places(&pair);
    let mut lists = Vec::with_capacity(CORES);
    for (i, &(id, _)) in spec.iter().enumerate() {
        let rewritten = packed_commands(&rmaps[id], &models[id], places[i])?;
        if rewritten.len() as u64 != COMMAND_BYTES * u64::from(models[id].commands) {
            return Err(Error::invalid("packed command list byte length mismatch"));
        }
        lists.push(rewritten);
    }
    let room = arena_extent - sent;
    let check_refs: Vec<(&[u8], u64)> = lists.iter().zip(&places).map(|(l, p)| (l.as_slice(), p.output)).collect();
    check_packed(&check_refs, sent, room)?;

    let mut members = [PackedMember { graph: 0, row: None, cmds: 0 }; CORES];
    for (i, list) in lists.into_iter().enumerate() {
        let at = *cursor;
        let len = list.len() as u64;
        tables.push((at, list));
        *cursor = (at + len).next_multiple_of(64);
        members[i] = PackedMember { graph: spec[i].0, row: None, cmds: at };
    }
    Ok(Packed3Group {
        members,
        upload_bytes: sent as usize,
        output_bytes: models[spec[0].0].output_bytes as usize,
        arena_extent,
        window_bytes,
    })
}

fn validate_whisper_model(index: usize, m: &Model, dims: &WhisperDims) -> Result<()> {
    let ([inp], [out]) = (m.inputs.as_slice(), m.outputs.as_slice()) else {
        return Err(Error::invalid(format!("Whisper graph {index} must have exactly 1 input and 1 output")));
    };
    if inp.dtype != DType::I8 || !inp.blocked || inp.offset != 0 || inp.bytes != m.input_bytes {
        return Err(Error::invalid(format!("Whisper graph {index} input must be FORMATTED INT8 at offset 0")));
    }
    if inp.channels != dims.d_model {
        return Err(Error::invalid(format!(
            "Whisper graph {index} input channels {} != d_model {}",
            inp.channels, dims.d_model
        )));
    }
    let planes = if inp.rows == dims.chunk_rows {
        1usize
    } else if inp.rows == 2 * dims.chunk_rows {
        2usize
    } else {
        return Err(Error::invalid(format!(
            "Whisper graph {index} input rows {} must be {} or {}",
            inp.rows,
            dims.chunk_rows,
            2 * dims.chunk_rows
        )));
    };
    let expected_in = dims.chunk_rows * dims.d_model * planes;
    if m.input_bytes as usize != expected_in {
        return Err(Error::invalid(format!(
            "Whisper graph {index} input_bytes {} != expected {expected_in}",
            m.input_bytes
        )));
    }
    if out.dtype != DType::F32
        || out.rows != dims.chunk_rows
        || out.channels < dims.d_model
        || out.stride < dims.d_model * 4
    {
        return Err(Error::invalid(format!(
            "Whisper graph {index} output layout (dtype={:?}, rows={}, ch={}, stride={}) disagrees with dims",
            out.dtype, out.rows, out.channels, out.stride
        )));
    }
    let out_end = (out.offset as usize).checked_add(dims.chunk_rows * out.stride);
    if out_end.is_none_or(|end| end > m.output_bytes as usize) {
        return Err(Error::invalid(format!("Whisper graph {index} output tensor exceeds output_bytes")));
    }
    Ok(())
}

/// Backend executing Whisper encoder linear and fused MLP blocks.
pub trait WhisperBackend {
    /// Use the selected encoder's host packing when this backend supports it.
    fn set_fast_host(&mut self, _enabled: bool) {}

    /// Reuse projection workers for host attention, normalization and convolution.
    fn host_pool(&self, _threads: usize) -> Option<Arc<ThreadPool>> {
        None
    }

    /// Project `rows` vectors `[rows, d_in]` into three equal outputs `Q, K, V` (`[rows, d_out]` each).
    #[allow(clippy::too_many_arguments)]
    fn project_qkv(
        &mut self,
        layer: usize,
        x: &[f32],
        rows: usize,
        d: usize,
        in_scale: &[f32],
        mode: WhisperInputMode,
        q: &mut [f32],
        k: &mut [f32],
        v: &mut [f32],
        timing: &mut WhisperTiming,
    ) -> Result<()>;

    /// Project `rows` vectors `[rows, d]` through graph `graph_id` (`O` or fused `MLP`) into `out` `[rows, d]`.
    #[allow(clippy::too_many_arguments)]
    fn project_rows(
        &mut self,
        graph_id: usize,
        is_mlp: bool,
        x: &[f32],
        rows: usize,
        d: usize,
        in_scale: &[f32],
        mode: WhisperInputMode,
        out: &mut [f32],
        timing: &mut WhisperTiming,
    ) -> Result<()>;
}

/// Result of opening one [`Session`] holding the three-core Whisper encoder graphs
/// at indices `0..dims.total_graphs()` and additional decoder graphs right after them.
#[derive(Debug)]
pub struct CombinedSessionOpen {
    pub backend: WhisperSessionBackend,
    pub batch3_fallback: Option<&'static str>,
    pub batch3_required_window: Option<u64>,
}

/// Live DX-M1 backend using 3-core `Session::arena_packed` (default) or serial `Session::run_raw_with`
/// when `DX_WHISPER_BATCH3=0` or when falling back from 3-core batching.
pub struct WhisperSessionBackend {
    session: Session,
    dims: WhisperDims,
    batch3: Option<Batch3Plan>,
    pool: Option<Arc<ThreadPool>>,
    upload_buf: Vec<u8>,
    row_band: Vec<u8>,
    fast_host: bool,
    #[cfg(target_arch = "x86_64")]
    fast_simd: Option<dx_uapi::whisper_simd::WhisperSimd>,
    prepared_upload: Vec<u8>,
    prepared_gains: Vec<f32>,
}

impl std::fmt::Debug for WhisperSessionBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperSessionBackend")
            .field("dims", &self.dims)
            .field("batch3_active", &self.batch3.is_some())
            .finish_non_exhaustive()
    }
}

impl WhisperSessionBackend {
    /// Open a Whisper encoder session. Enables 3-core `EXEC_BATCH` when `use_batch3` is `true`
    /// (caller passes [`batch3_enabled()`], which is on by default).
    pub fn open(
        dims: WhisperDims,
        paths: &[PathBuf],
        submission: Submission,
        spin_us: u32,
        threads: usize,
        use_batch3: bool,
    ) -> Result<Self> {
        dims.validate()?;
        if paths.len() != dims.total_graphs() {
            return Err(Error::invalid(format!(
                "expected {} Whisper encoder graphs, got {}",
                dims.total_graphs(),
                paths.len()
            )));
        }
        let mut plan = SessionPlan::open(paths)?;
        for (i, m) in plan.models().iter().enumerate() {
            validate_whisper_model(i, m, &dims)?;
        }
        for l in 0..dims.enc_layers {
            let (q, k, v) = (
                &plan.models()[dims.graph_id(l, 0)],
                &plan.models()[dims.graph_id(l, 1)],
                &plan.models()[dims.graph_id(l, 2)],
            );
            if q.input_bytes != k.input_bytes || q.input_bytes != v.input_bytes {
                return Err(Error::invalid(format!("Whisper layer {l} Q/K/V input_bytes mismatch")));
            }
        }
        let batch3 = if use_batch3 {
            let mut rmaps = Vec::with_capacity(paths.len());
            for (path, m) in paths.iter().zip(plan.models()) {
                let mut file = Container::open(path).map_err(|e| Error::runtime(format!("{}: {e}", path.display())))?;
                let mut code = vec![0u8; m.rmap.size as usize];
                file.read(m.rmap, &mut code).map_err(|e| Error::runtime(format!("{}: {e}", path.display())))?;
                rmaps.push(code);
            }
            let b3 = Batch3Plan::build(&dims, plan.models(), &rmaps)?;
            plan = plan.with_arena(b3.arena.clone()).with_packed_window(b3.max_window_bytes);
            Some(b3)
        } else {
            None
        };
        let session = plan.load(submission, spin_us)?;
        if let Some(ref b3) = batch3 {
            let res = session.residency();
            if (res.mapped_bytes as u64) < b3.max_window_bytes || res.batch_capacity < CORES as u32 {
                return Err(Error::runtime(format!(
                    "3-core Whisper batching needs a {}-byte coherent window and {} batch slots (got {} bytes, {} slots)",
                    b3.max_window_bytes, CORES, res.mapped_bytes, res.batch_capacity
                )));
            }
        }
        let pool = pool(threads)?;
        Ok(Self {
            session,
            dims,
            batch3,
            pool: pool.map(Arc::new),
            upload_buf: Vec::new(),
            row_band: Vec::new(),
            fast_host: false,
            #[cfg(target_arch = "x86_64")]
            fast_simd: None,
            prepared_upload: Vec::new(),
            prepared_gains: Vec::new(),
        })
    }

    /// Open one [`Session`] holding `enc_paths` at `0..dims.total_graphs()` followed by `extra_paths`.
    /// When `want_batch3` is true and no ABI 3 window is mapped or the coherent window or batch
    /// capacity cannot hold the 3-core batches (or legacy submission was chosen), falls back to
    /// serial single-core encoder execution on the same session without keeping the 3-core arena
    /// in card memory, and reports the reason in [`CombinedSessionOpen::batch3_fallback`].
    pub fn open_combined(
        dims: WhisperDims,
        enc_paths: &[PathBuf],
        extra_paths: &[PathBuf],
        submission: Submission,
        spin_us: u32,
        threads: usize,
        want_batch3: bool,
    ) -> Result<CombinedSessionOpen> {
        Self::open_combined_checked(dims, enc_paths, extra_paths, submission, spin_us, threads, want_batch3, |_| Ok(()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_combined_checked(
        dims: WhisperDims,
        enc_paths: &[PathBuf],
        extra_paths: &[PathBuf],
        submission: Submission,
        spin_us: u32,
        threads: usize,
        want_batch3: bool,
        validate_extra: impl FnOnce(&[Model]) -> Result<()>,
    ) -> Result<CombinedSessionOpen> {
        dims.validate()?;
        let enc_count = dims.total_graphs();
        if enc_paths.len() != enc_count {
            return Err(Error::invalid(format!(
                "expected {enc_count} Whisper encoder graphs, got {}",
                enc_paths.len()
            )));
        }
        let mut all_paths = Vec::with_capacity(enc_count + extra_paths.len());
        all_paths.extend_from_slice(enc_paths);
        all_paths.extend_from_slice(extra_paths);
        let mut plan = SessionPlan::open(&all_paths)?;
        for (i, m) in plan.models()[..enc_count].iter().enumerate() {
            validate_whisper_model(i, m, &dims)?;
        }
        for l in 0..dims.enc_layers {
            let (q, k, v) = (
                &plan.models()[dims.graph_id(l, 0)],
                &plan.models()[dims.graph_id(l, 1)],
                &plan.models()[dims.graph_id(l, 2)],
            );
            if q.input_bytes != k.input_bytes || q.input_bytes != v.input_bytes {
                return Err(Error::invalid(format!("Whisper layer {l} Q/K/V input_bytes mismatch")));
            }
        }
        validate_extra(&plan.models()[enc_count..])?;
        let mut batch3_fallback = None;
        let mut batch3_required_window = None;
        let mut batch3 = if !want_batch3 {
            None
        } else if matches!(submission, Submission::Combined | Submission::Split) {
            batch3_fallback = Some("legacy_submission");
            None
        } else {
            let mut rmaps = Vec::with_capacity(enc_count);
            for (path, m) in enc_paths.iter().zip(&plan.models()[..enc_count]) {
                let mut file = Container::open(path).map_err(|e| Error::runtime(format!("{}: {e}", path.display())))?;
                let mut code = vec![0u8; m.rmap.size as usize];
                file.read(m.rmap, &mut code).map_err(|e| Error::runtime(format!("{}: {e}", path.display())))?;
                rmaps.push(code);
            }
            let b3 = Batch3Plan::build(&dims, &plan.models()[..enc_count], &rmaps)?;
            batch3_required_window = Some(b3.max_window_bytes);
            plan = plan.with_optional_arena(b3.arena.clone(), b3.max_window_bytes, CORES as u32);
            Some(b3)
        };
        let session = plan.load(submission, spin_us)?;
        if let Some(b3) = &batch3
            && session.optional_arena_fallback().is_some()
        {
            let res = session.residency();
            batch3_fallback = Some(if session.optional_arena_fallback() == Some("device_memory") {
                "device_limits"
            } else if res.mapped_bytes == 0 {
                "no_window"
            } else if (res.mapped_bytes as u64) < b3.max_window_bytes {
                "window_too_small"
            } else if res.batch_capacity < CORES as u32 {
                "batch_capacity"
            } else {
                "device_limits"
            });
            batch3 = None;
        }
        let pool = pool(threads)?;
        Ok(CombinedSessionOpen {
            backend: Self {
                session,
                dims,
                batch3,
                pool: pool.map(Arc::new),
                upload_buf: Vec::new(),
                row_band: Vec::new(),
                fast_host: false,
                #[cfg(target_arch = "x86_64")]
                fast_simd: None,
                prepared_upload: Vec::new(),
                prepared_gains: Vec::new(),
            },
            batch3_fallback,
            batch3_required_window,
        })
    }

    pub fn batch3_active(&self) -> bool {
        self.batch3.is_some()
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    pub fn residency(&self) -> Residency {
        self.session.residency()
    }

    pub fn pool(&self) -> Option<&Arc<ThreadPool>> {
        self.pool.as_ref()
    }

    fn check_graph_mode(&self, graph_id: usize, d: usize, in_scale: &[f32], mode: WhisperInputMode) -> Result<usize> {
        mode.validate()?;
        if d != self.dims.d_model {
            return Err(Error::invalid(format!("Whisper projection d={d} != d_model {}", self.dims.d_model)));
        }
        if !in_scale.is_empty() && in_scale.len() != d {
            return Err(Error::invalid(format!("Whisper projection in_scale len {} != {d}", in_scale.len())));
        }
        let expected_in = self.dims.chunk_rows * d * mode.planes();
        let actual_in = self.session.model(graph_id)?.input_bytes as usize;
        if actual_in != expected_in {
            return Err(Error::invalid(format!(
                "Whisper graph {graph_id} input_bytes {actual_in} disagrees with {}-plane mode (expected {expected_in})",
                mode.planes()
            )));
        }
        Ok(actual_in)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_chunk_into(
        pool: Option<&ThreadPool>,
        row_band: &mut Vec<u8>,
        x: &[f32],
        live: usize,
        seq: usize,
        d: usize,
        in_scale: &[f32],
        mode: WhisperInputMode,
        gains: &mut [f32],
        dst: &mut [u8],
    ) {
        match mode {
            WhisperInputMode::DynamicOnePlane { inv, off } => {
                let radius = ((128.0 + off) / inv).min((127.0 - off) / inv);
                let enc = VlaRowInput::Single(RowInputConversion { inv, off, radius });
                let ones;
                let scale = if in_scale.is_empty() {
                    ones = vec![1.0f32; d];
                    ones.as_slice()
                } else {
                    in_scale
                };
                encode_vla_rows(
                    &enc,
                    x,
                    d,
                    d,
                    live,
                    seq,
                    Some(scale),
                    false,
                    &mut gains[..live],
                    row_band,
                    dst,
                    EncodeParallel::Pool(pool),
                );
            }
            WhisperInputMode::StaticOnePlane { inv_x, off_x } => {
                let radius = ((128.0 + off_x) / inv_x).min((127.0 - off_x) / inv_x);
                let enc = VlaRowInput::Single(RowInputConversion { inv: inv_x, off: off_x, radius });
                gains[..live].fill(1.0);
                let scaled;
                let src = if in_scale.is_empty() {
                    x
                } else {
                    scaled = scale_rows_flat(x, live, d, in_scale);
                    scaled.as_slice()
                };
                encode_vla_rows(
                    &enc,
                    src,
                    d,
                    d,
                    live,
                    seq,
                    None,
                    true,
                    &mut gains[..live],
                    row_band,
                    dst,
                    EncodeParallel::Pool(pool),
                );
            }
            WhisperInputMode::StaticTwoPlane { inv_x, k } => {
                gains[..live].fill(1.0);
                let grid = TwoPlane { inv_x, low_scale: k };
                let ones = [1.0f32; 64];
                let block_bytes = 2 * seq * 64;
                fill_blocks(pool, dst, block_bytes, |b, block| {
                    let (hi_all, lo_all) = block.split_at_mut(seq * 64);
                    let sc: &[f32; 64] = if in_scale.is_empty() {
                        &ones
                    } else {
                        in_scale[b * 64..(b + 1) * 64].try_into().expect("64-aligned")
                    };
                    for r in 0..live {
                        let xr: &[f32; 64] = x[r * d + b * 64..r * d + (b + 1) * 64].try_into().expect("64-aligned");
                        let hi: &mut [u8; 64] = (&mut hi_all[r * 64..(r + 1) * 64]).try_into().expect("64");
                        let lo: &mut [u8; 64] = (&mut lo_all[r * 64..(r + 1) * 64]).try_into().expect("64");
                        grid.encode_block(xr, sc, hi, lo);
                    }
                    if live < seq {
                        hi_all[live * 64..].fill(0);
                        lo_all[live * 64..].fill(0);
                    }
                });
            }
        }
    }

    /// Pack complete 125-row frames in one work-sharing pass. Each worker owns its row band
    /// and each resulting DXNN frame stays contiguous for the later batched submission.
    #[allow(clippy::too_many_arguments)]
    fn prepare_frames(&mut self, input: &[f32], rows: usize, d: usize, in_scale: &[f32], mode: WhisperInputMode) {
        let seq = self.dims.chunk_rows;
        let bytes = seq * d * mode.planes();
        let chunks = rows.div_ceil(seq);
        self.prepared_upload.resize(chunks * bytes, 0);
        self.prepared_gains.resize(chunks * seq, 1.0);
        #[cfg(target_arch = "x86_64")]
        let simd = self.fast_simd;
        #[cfg(target_arch = "x86_64")]
        let zero_grid = match mode {
            WhisperInputMode::DynamicOnePlane { inv, off: 0.0 } => Some((inv, true)),
            WhisperInputMode::StaticOnePlane { inv_x, off_x: 0.0 } => Some((inv_x, false)),
            _ => None,
        };
        let pack = |scratch: &mut Vec<u8>, (i, (upload, gains)): (usize, (&mut [u8], &mut [f32]))| {
            let first = i * seq;
            let live = (rows - first).min(seq);
            #[cfg(target_arch = "x86_64")]
            if live == seq
                && seq <= dx_uapi::whisper_simd::KEY_TILE
                && in_scale.is_empty()
                && let (Some(simd), Some((inv, dynamic))) = (simd, zero_grid)
            {
                simd.pack_zero_offset(&input[first * d..(first + live) * d], d, gains, upload, inv, dynamic);
                return;
            }
            Self::encode_chunk_into(
                None,
                scratch,
                &input[first * d..(first + live) * d],
                live,
                seq,
                d,
                in_scale,
                mode,
                gains,
                upload,
            );
        };
        let upload = &mut self.prepared_upload;
        let gains = &mut self.prepared_gains;
        if let Some(pool) = &self.pool {
            pool.install(|| {
                upload
                    .par_chunks_exact_mut(bytes)
                    .zip(gains.par_chunks_exact_mut(seq))
                    .enumerate()
                    .for_each_init(Vec::new, pack)
            });
        } else {
            let mut scratch = Vec::new();
            for frame in upload.chunks_exact_mut(bytes).zip(gains.chunks_exact_mut(seq)).enumerate() {
                pack(&mut scratch, frame);
            }
        }
    }

    fn unpack_chunk_f32(
        out_desc: OutputDesc,
        raw: &[u8],
        gains: &[f32],
        live: usize,
        d: usize,
        dst: &mut [f32],
    ) -> Result<()> {
        if out_desc.dtype != DType::F32 || out_desc.channels < d {
            return Err(Error::invalid("unexpected Whisper output tensor layout"));
        }
        let base = out_desc.offset;
        for r in 0..live {
            let at = base + r * out_desc.stride;
            let bytes = raw.get(at..at + d * 4).ok_or_else(|| Error::runtime("Whisper output buffer too short"))?;
            let src: &[f32] = bytemuck::try_cast_slice(bytes).map_err(|_| Error::runtime("unaligned FP32 output"))?;
            let g = gains[r];
            let row = &mut dst[r * d..(r + 1) * d];
            if g == 1.0 {
                row.copy_from_slice(src);
            } else {
                for (o, &v) in row.iter_mut().zip(src) {
                    *o = v * g;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_serial_chunk(
        &mut self,
        graph_id: usize,
        x_chunk: &[f32],
        live: usize,
        d: usize,
        in_scale: &[f32],
        mode: WhisperInputMode,
        out_chunk: &mut [f32],
    ) -> Result<(f64, f64, f64, f64)> {
        let seq = self.dims.chunk_rows;
        let in_bytes = self.check_graph_mode(graph_id, d, in_scale, mode)?;
        let out_desc = OutputDesc::from_model(self.session.model(graph_id)?)?;
        if self.upload_buf.len() < in_bytes {
            self.upload_buf.resize(in_bytes, 0);
        }
        let mut gains = vec![1.0f32; seq];
        let t_pack = Instant::now();
        Self::encode_chunk_into(
            self.pool.as_deref(),
            &mut self.row_band,
            x_chunk,
            live,
            seq,
            d,
            in_scale,
            mode,
            &mut gains,
            &mut self.upload_buf[..in_bytes],
        );
        let pack_ms = ms(t_pack);
        let upload = &self.upload_buf[..in_bytes];
        let t_run = Instant::now();
        let mut unpack_ms = 0.0;
        let (resp, ()) = self.session.run_raw_with(
            graph_id,
            |_m, dst| {
                dst[..in_bytes].copy_from_slice(upload);
                Ok(())
            },
            |_m, raw| {
                let started = Instant::now();
                let result = Self::unpack_chunk_f32(out_desc, raw, &gains, live, d, out_chunk);
                unpack_ms = ms(started);
                result
            },
        )?;
        Ok((ms(t_run), f64::from(resp.inf_time) / 1000.0, pack_ms, unpack_ms))
    }
}

fn scale_rows_flat(x: &[f32], live: usize, d: usize, in_scale: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; live * d];
    for r in 0..live {
        for ((dst, &xv), &s) in out[r * d..(r + 1) * d].iter_mut().zip(&x[r * d..(r + 1) * d]).zip(in_scale) {
            *dst = xv * s;
        }
    }
    out
}

impl WhisperBackend for WhisperSessionBackend {
    fn set_fast_host(&mut self, enabled: bool) {
        self.fast_host = enabled;
        #[cfg(target_arch = "x86_64")]
        {
            self.fast_simd = enabled.then(detect_whisper_simd).flatten();
        }
    }

    fn host_pool(&self, threads: usize) -> Option<Arc<ThreadPool>> {
        self.pool.as_ref().filter(|pool| pool.current_num_threads() == threads).cloned()
    }

    fn project_qkv(
        &mut self,
        layer: usize,
        x: &[f32],
        rows: usize,
        d: usize,
        in_scale: &[f32],
        mode: WhisperInputMode,
        q: &mut [f32],
        k: &mut [f32],
        v: &mut [f32],
        timing: &mut WhisperTiming,
    ) -> Result<()> {
        if layer >= self.dims.enc_layers {
            return Err(Error::range("Whisper layer index out of range"));
        }
        if x.len() < rows * d || q.len() < rows * d || k.len() < rows * d || v.len() < rows * d {
            return Err(Error::invalid("Whisper project_qkv buffer length mismatch"));
        }
        let seq = self.dims.chunk_rows;
        let qkv_ids = [self.dims.graph_id(layer, 0), self.dims.graph_id(layer, 1), self.dims.graph_id(layer, 2)];
        for id in qkv_ids {
            self.check_graph_mode(id, d, in_scale, mode)?;
        }
        let descs = [
            OutputDesc::from_model(self.session.model(qkv_ids[0])?)?,
            OutputDesc::from_model(self.session.model(qkv_ids[1])?)?,
            OutputDesc::from_model(self.session.model(qkv_ids[2])?)?,
        ];
        let group = self.batch3.as_ref().map(|b| b.qkv3[layer]);
        if self.fast_host && group.is_some() {
            let start = Instant::now();
            self.prepare_frames(x, rows, d, in_scale, mode);
            timing.host_norm_pack_ms += ms(start);
        }
        let mut legacy_gains = vec![1.0f32; seq];
        for r0 in (0..rows).step_by(seq) {
            let live = (rows - r0).min(seq);
            let x_chunk = &x[r0 * d..(r0 + live) * d];
            if let Some(group) = group {
                let in_bytes = group.upload_bytes;
                let (upload, gains) = if self.fast_host {
                    let at = r0 / seq * in_bytes;
                    (&self.prepared_upload[at..at + in_bytes], &self.prepared_gains[r0..r0 + seq])
                } else {
                    if self.upload_buf.len() < in_bytes {
                        self.upload_buf.resize(in_bytes, 0);
                    }
                    let t_pack = Instant::now();
                    Self::encode_chunk_into(
                        self.pool.as_deref(),
                        &mut self.row_band,
                        x_chunk,
                        live,
                        seq,
                        d,
                        in_scale,
                        mode,
                        &mut legacy_gains,
                        &mut self.upload_buf[..in_bytes],
                    );
                    timing.host_norm_pack_ms += ms(t_pack);
                    (&self.upload_buf[..in_bytes], legacy_gains.as_slice())
                };
                let t_run = Instant::now();
                let fw_us = self.session.arena_packed(0, &group.members, upload, |idx, raw| {
                    let dst = match idx {
                        0 => &mut q[r0 * d..(r0 + live) * d],
                        1 => &mut k[r0 * d..(r0 + live) * d],
                        _ => &mut v[r0 * d..(r0 + live) * d],
                    };
                    let started = Instant::now();
                    let result = Self::unpack_chunk_f32(descs[idx], raw, gains, live, d, dst);
                    timing.host_unpack_ms += ms(started);
                    result
                })?;
                timing.qkv_wall_ms += ms(t_run);
                timing.qkv_fw_ms += (fw_us as f64 / CORES as f64) / 1000.0;
                timing.batch3_calls += 1;
            } else {
                for (slot, dst) in [
                    (0, &mut q[r0 * d..(r0 + live) * d]),
                    (1, &mut k[r0 * d..(r0 + live) * d]),
                    (2, &mut v[r0 * d..(r0 + live) * d]),
                ] {
                    let (wall, fw, pack, unpack) =
                        self.run_serial_chunk(qkv_ids[slot], x_chunk, live, d, in_scale, mode, dst)?;
                    timing.qkv_wall_ms += wall;
                    timing.qkv_fw_ms += fw;
                    timing.host_norm_pack_ms += pack;
                    timing.host_unpack_ms += unpack;
                    timing.serial_calls += 1;
                }
            }
        }
        Ok(())
    }

    fn project_rows(
        &mut self,
        graph_id: usize,
        is_mlp: bool,
        x: &[f32],
        rows: usize,
        d: usize,
        in_scale: &[f32],
        mode: WhisperInputMode,
        out: &mut [f32],
        timing: &mut WhisperTiming,
    ) -> Result<()> {
        if graph_id >= self.dims.total_graphs() {
            return Err(Error::range("Whisper graph index out of range"));
        }
        if is_mlp && matches!(mode, WhisperInputMode::DynamicOnePlane { .. }) {
            return Err(Error::invalid("Whisper MLP cannot use DynamicOnePlane (GELU is non-homogeneous)"));
        }
        let need = rows.checked_mul(d).ok_or_else(|| Error::invalid("Whisper project_rows size overflow"))?;
        if x.len() < need || out.len() < need {
            return Err(Error::invalid("Whisper project_rows buffer length mismatch"));
        }
        self.check_graph_mode(graph_id, d, in_scale, mode)?;
        let out_desc = OutputDesc::from_model(self.session.model(graph_id)?)?;
        let seq = self.dims.chunk_rows;
        let total_chunks = rows.div_ceil(seq);
        let group = self.batch3.as_ref().and_then(|b| b.seq3.get(graph_id).copied().flatten());
        let prepared = self.fast_host && group.is_some() && total_chunks.is_multiple_of(CORES);
        if prepared {
            let start = Instant::now();
            self.prepare_frames(x, rows, d, in_scale, mode);
            timing.host_norm_pack_ms += ms(start);
        }
        let mut c = 0usize;
        while c < total_chunks {
            if let Some(group) = group
                && c + CORES <= total_chunks
            {
                let per_in = group.upload_bytes / CORES;
                let lives = std::array::from_fn::<_, CORES, _>(|m| (rows - (c + m) * seq).min(seq));
                let mut legacy_gains;
                let (upload, gains) = if prepared {
                    let first = c * per_in;
                    (
                        &self.prepared_upload[first..first + group.upload_bytes],
                        std::array::from_fn::<_, CORES, _>(|m| &self.prepared_gains[(c + m) * seq..(c + m + 1) * seq]),
                    )
                } else {
                    if self.upload_buf.len() < group.upload_bytes {
                        self.upload_buf.resize(group.upload_bytes, 0);
                    }
                    legacy_gains = [vec![1.0; seq], vec![1.0; seq], vec![1.0; seq]];
                    let t_pack = Instant::now();
                    for (m, (live, gain)) in lives.into_iter().zip(&mut legacy_gains).enumerate() {
                        let first = (c + m) * seq;
                        Self::encode_chunk_into(
                            self.pool.as_deref(),
                            &mut self.row_band,
                            &x[first * d..(first + live) * d],
                            live,
                            seq,
                            d,
                            in_scale,
                            mode,
                            gain,
                            &mut self.upload_buf[m * per_in..(m + 1) * per_in],
                        );
                    }
                    timing.host_norm_pack_ms += ms(t_pack);
                    (&self.upload_buf[..group.upload_bytes], std::array::from_fn(|m| legacy_gains[m].as_slice()))
                };
                let t_run = Instant::now();
                let fw_us = self.session.arena_packed(0, &group.members, upload, |m_idx, raw| {
                    let r0 = (c + m_idx) * seq;
                    let live = lives[m_idx];
                    let started = Instant::now();
                    let result =
                        Self::unpack_chunk_f32(out_desc, raw, gains[m_idx], live, d, &mut out[r0 * d..(r0 + live) * d]);
                    timing.host_unpack_ms += ms(started);
                    result
                })?;
                let wall = ms(t_run);
                let fw = (fw_us as f64 / CORES as f64) / 1000.0;
                if is_mlp {
                    timing.mlp_wall_ms += wall;
                    timing.mlp_fw_ms += fw;
                } else {
                    timing.o_wall_ms += wall;
                    timing.o_fw_ms += fw;
                }
                timing.batch3_calls += 1;
                c += CORES;
            } else {
                let r0 = c * seq;
                let live = (rows - r0).min(seq);
                let (wall, fw, pack, unpack) = self.run_serial_chunk(
                    graph_id,
                    &x[r0 * d..(r0 + live) * d],
                    live,
                    d,
                    in_scale,
                    mode,
                    &mut out[r0 * d..(r0 + live) * d],
                )?;
                timing.host_norm_pack_ms += pack;
                timing.host_unpack_ms += unpack;
                if is_mlp {
                    timing.mlp_wall_ms += wall;
                    timing.mlp_fw_ms += fw;
                } else {
                    timing.o_wall_ms += wall;
                    timing.o_fw_ms += fw;
                }
                timing.serial_calls += 1;
                c += 1;
            }
        }
        Ok(())
    }
}

/// Exact GELU `0.5 * x * (1 + erf(x / sqrt(2)))` for the host Conv1d stem.
#[inline]
pub fn gelu_exact_f32(x: f32) -> f32 {
    let xd = f64::from(x);
    let z = xd * std::f64::consts::FRAC_1_SQRT_2;
    let az = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * az);
    let poly =
        t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf_abs = 1.0 - poly * (-az * az).exp();
    let erf = if z < 0.0 { -erf_abs } else { erf_abs };
    (0.5 * xd * (1.0 + erf)) as f32
}

/// In-place orthonormal block-128 Walsh-Hadamard transform (`H / sqrt(128)`) on one `d`-wide row.
pub fn hadamard128_row(row: &mut [f32]) {
    const INV_SQRT_128: f32 = 0.088_388_35; // 1 / sqrt(128)
    for block in row.as_chunks_mut::<128>().0 {
        let mut h = 1usize;
        while h < 128 {
            for i in (0..128).step_by(h * 2) {
                for j in i..i + h {
                    let a = block[j];
                    let b = block[j + h];
                    block[j] = a + b;
                    block[j + h] = a - b;
                }
            }
            h *= 2;
        }
        for v in block.iter_mut() {
            *v *= INV_SQRT_128;
        }
    }
}

#[cfg(target_arch = "x86_64")]
type FastSimd = dx_uapi::whisper_simd::WhisperSimd;
#[cfg(not(target_arch = "x86_64"))]
type FastSimd = ();

/// Fused LayerNorm + optional SmoothQuant `in_scale` + optional block-128 Hadamard over `rows` rows
/// of `d` channels. When both `in_scale` (non-empty) and `hadamard` are supplied, multiplies by
/// `in_scale` BEFORE applying `hadamard128_row` (`H_128 * diag(s) * LN(x)`).
#[allow(clippy::too_many_arguments)]
pub fn layernorm_rows_whisper(
    pool: Option<&ThreadPool>,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    in_scale: &[f32],
    rows: usize,
    hadamard: bool,
    out: &mut [f32],
) -> Result<()> {
    layernorm_rows_with(pool, x, w, b, in_scale, rows, hadamard, out, hadamard128_row, None)
}

#[allow(clippy::too_many_arguments)]
fn layernorm_rows_with(
    pool: Option<&ThreadPool>,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    in_scale: &[f32],
    rows: usize,
    hadamard: bool,
    out: &mut [f32],
    rotate: impl Fn(&mut [f32]) + Sync,
    simd: Option<FastSimd>,
) -> Result<()> {
    let d = w.len();
    if d == 0
        || b.len() != d
        || (!in_scale.is_empty() && in_scale.len() != d)
        || x.len() < rows * d
        || out.len() < rows * d
        || (hadamard && !d.is_multiple_of(128))
    {
        return Err(Error::invalid("invalid layernorm_rows_whisper dimensions"));
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(simd) = simd
        && d.is_multiple_of(8)
    {
        let band = 16 * d;
        let apply_band = |(src, dst): (&[f32], &mut [f32])| {
            simd.layer_norm_band(src, w, b, in_scale, LN_EPS, dst);
            if hadamard {
                for row in dst.chunks_exact_mut(d) {
                    rotate(row);
                }
            }
        };
        let (src, dst) = (&x[..rows * d], &mut out[..rows * d]);
        if let Some(pool) = pool {
            pool.install(|| src.par_chunks(band).zip(dst.par_chunks_mut(band)).for_each(apply_band));
        } else {
            src.chunks(band).zip(dst.chunks_mut(band)).for_each(apply_band);
        }
        return Ok(());
    }
    let apply = |r: usize, dst: &mut [f32]| {
        let src = &x[r * d..(r + 1) * d];
        let mut sum = 0.0f64;
        for &v in src {
            sum += f64::from(v);
        }
        let mean = sum / d as f64;
        let mut var = 0.0f64;
        for &v in src {
            let diff = f64::from(v) - mean;
            var += diff * diff;
        }
        let inv = 1.0 / (var / d as f64 + LN_EPS).sqrt();
        if in_scale.is_empty() {
            for (o, ((&xv, &wv), &bv)) in dst.iter_mut().zip(src.iter().zip(w).zip(b)) {
                *o = ((f64::from(xv) - mean) * inv * f64::from(wv) + f64::from(bv)) as f32;
            }
        } else {
            for ((o, ((&xv, &wv), &bv)), &sc) in dst.iter_mut().zip(src.iter().zip(w).zip(b)).zip(in_scale) {
                *o = ((f64::from(xv) - mean) * inv * f64::from(wv) + f64::from(bv)) as f32 * sc;
            }
        }
        if hadamard {
            rotate(dst);
        }
    };
    if let Some(pool) = pool.filter(|_| simd.is_some()) {
        pool.install(|| {
            out[..rows * d].par_chunks_mut(16 * d).enumerate().for_each(|(band, dst)| {
                for (r, row) in dst.chunks_exact_mut(d).enumerate() {
                    apply(band * 16 + r, row);
                }
            });
        });
        Ok(())
    } else {
        each_row(pool, out, d, rows, |r, dst| {
            apply(r, dst);
            Ok(())
        })
    }
}

/// Register-blocked panel width (`16` FP32 lanes = 1 AVX-512 / 2 AVX2 vectors) and query step (`6`).
const PANEL: usize = 16;
const STEP: usize = 6;
/// Key/value tile length (`128` frames -> `6 x 128` score tile = 3 KiB, fits inside L1D).
const KV_TILE: usize = 128;

/// Reusable per-head scratch allocated once in [`WhisperAttention::new`] so repeated calls across
/// all encoder layers perform zero heap allocations.
#[derive(Debug)]
struct HeadWorkspace {
    out: Vec<f32>,
    q_head: Vec<f32>,
    k_pack: Vec<[f32; PANEL]>,
    v_pack: Vec<[f32; PANEL]>,
    row_max: Vec<f32>,
    row_sum: Vec<f32>,
}

impl HeadWorkspace {
    fn new(frames: usize, head_dim: usize) -> Self {
        let max_k_panels = KV_TILE.div_ceil(PANEL);
        let v_panels = head_dim.div_ceil(PANEL);
        Self {
            out: vec![0.0f32; frames * head_dim],
            q_head: vec![0.0f32; frames * head_dim],
            k_pack: vec![[0.0f32; PANEL]; max_k_panels * head_dim],
            v_pack: vec![[0.0f32; PANEL]; v_panels * KV_TILE],
            row_max: vec![f32::NEG_INFINITY; frames],
            row_sum: vec![0.0f32; frames],
        }
    }
}

/// L1-resident Flash-tiled bidirectional multi-head self-attention for Whisper encoder.
///
/// Parallelizes across heads (`20` heads on `large-v3`/`turbo`, `16` on `medium`) with zero
/// `T x T` (`9 MiB`) score matrix allocation and zero per-layer heap reallocations: each head
/// keeps `[STEP, KV_TILE]` scores (3 KiB) in L1D, uses vectorized 8-lane `exp_cephes` online
/// softmax, and streams packed `16`-lane K and V panels through `kernel6x16`.
#[derive(Debug)]
pub struct WhisperAttention {
    frames: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    workspaces: Vec<HeadWorkspace>,
}

impl WhisperAttention {
    pub fn new(frames: usize, heads: usize, head_dim: usize) -> Result<Self> {
        if frames == 0 || heads == 0 || head_dim == 0 {
            return Err(Error::invalid("invalid WhisperAttention dimensions"));
        }
        let workspaces = (0..heads).map(|_| HeadWorkspace::new(frames, head_dim)).collect();
        Ok(Self { frames, heads, head_dim, scale: 1.0 / (head_dim as f32).sqrt(), workspaces })
    }

    /// Run multi-head self-attention over `[frames, heads * head_dim]` tensors `q, k, v` into `out`.
    pub fn run(&mut self, pool: Option<&ThreadPool>, q: &[f32], k: &[f32], v: &[f32], out: &mut [f32]) -> Result<()> {
        let d = self.heads * self.head_dim;
        if q.len() != self.frames * d
            || k.len() != self.frames * d
            || v.len() != self.frames * d
            || out.len() != self.frames * d
        {
            return Err(Error::invalid("WhisperAttention tensor size mismatch"));
        }
        let (frames, heads, hd, scale) = (self.frames, self.heads, self.head_dim, self.scale);
        let compute_head = |(h, ws): (usize, &mut HeadWorkspace)| {
            run_one_head(frames, heads, hd, scale, h, q, k, v, ws);
        };
        match pool {
            Some(p) => p.install(|| self.workspaces.par_iter_mut().enumerate().for_each(compute_head)),
            None => self.workspaces.iter_mut().enumerate().for_each(compute_head),
        }
        let workspaces = &self.workspaces;
        each_row(pool, out, d, frames, |t, row| {
            for (h, ws) in workspaces.iter().enumerate() {
                row[h * hd..(h + 1) * hd].copy_from_slice(&ws.out[t * hd..(t + 1) * hd]);
            }
            Ok(())
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_one_head(
    t_len: usize,
    heads: usize,
    hd: usize,
    scale: f32,
    head: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    ws: &mut HeadWorkspace,
) {
    let d = heads * hd;
    let h_off = head * hd;
    let v_panels = hd.div_ceil(PANEL);

    for t in 0..t_len {
        ws.q_head[t * hd..(t + 1) * hd].copy_from_slice(&q[t * d + h_off..t * d + h_off + hd]);
    }
    ws.row_max.fill(f32::NEG_INFINITY);
    ws.row_sum.fill(0.0);
    ws.out.fill(0.0);

    let mut scores = [[0.0f32; KV_TILE]; STEP];

    for k0 in (0..t_len).step_by(KV_TILE) {
        let k_len = (t_len - k0).min(KV_TILE);
        let k_panels = k_len.div_ceil(PANEL);
        // Pack K_tile: [p][dim][lane]
        for p in 0..k_panels {
            let first = p * PANEL;
            let lanes = (k_len - first).min(PANEL);
            for dim in 0..hd {
                let dst = &mut ws.k_pack[p * hd + dim];
                *dst = [0.0; PANEL];
                for (l, dst_lane) in dst.iter_mut().take(lanes).enumerate() {
                    *dst_lane = k[(k0 + first + l) * d + h_off + dim] * scale;
                }
            }
        }
        // Pack V_tile: [vp][ki][lane]
        for vp in 0..v_panels {
            let c0 = vp * PANEL;
            let lanes = (hd - c0).min(PANEL);
            for ki in 0..k_len {
                let dst = &mut ws.v_pack[vp * k_len + ki];
                *dst = [0.0; PANEL];
                dst[..lanes].copy_from_slice(&v[(k0 + ki) * d + h_off + c0..][..lanes]);
            }
        }

        // Stream all query blocks against this L1-resident KV tile.
        for q0 in (0..t_len).step_by(STEP) {
            let q_rows = (t_len - q0).min(STEP);
            let q_ptrs: [&[f32]; STEP] = std::array::from_fn(|r| {
                let row = q0 + r.min(q_rows - 1);
                &ws.q_head[row * hd..(row + 1) * hd]
            });
            // 1. Q_step @ K_tile^T into L1-resident scores[STEP][k_len]
            for p in 0..k_panels {
                let sums = kernel6x16(q_ptrs, &ws.k_pack[p * hd..(p + 1) * hd]);
                let first = p * PANEL;
                let lanes = (k_len - first).min(PANEL);
                for r in 0..q_rows {
                    scores[r][first..first + lanes].copy_from_slice(&sums[r][..lanes]);
                }
            }
            // 2. Vectorized online softmax update via 8-lane `exp_cephes` (auto-vectorizes to AVX2/AVX-512)
            for (r, row_scores) in scores.iter_mut().take(q_rows).enumerate() {
                let qr = q0 + r;
                let mut tile_max = f32::NEG_INFINITY;
                for &s in &row_scores[..k_len] {
                    if s > tile_max {
                        tile_max = s;
                    }
                }
                let old_max = ws.row_max[qr];
                let new_max = old_max.max(tile_max);
                let alpha =
                    if old_max.is_finite() && old_max - new_max > -87.3 { exp_cephes(old_max - new_max) } else { 0.0 };
                let (blocks, tail) = row_scores[..k_len].as_chunks_mut::<8>();
                let mut sum_lanes = [0.0f32; 8];
                for blk in blocks {
                    for l in 0..8 {
                        let e = exp_cephes(blk[l] - new_max);
                        blk[l] = e;
                        sum_lanes[l] += e;
                    }
                }
                let mut tile_sum = hsum8(sum_lanes);
                for s in tail {
                    let e = exp_cephes(*s - new_max);
                    *s = e;
                    tile_sum += e;
                }
                let out_row = &mut ws.out[qr * hd..(qr + 1) * hd];
                if alpha != 1.0 {
                    for o in out_row.iter_mut() {
                        *o *= alpha;
                    }
                }
                ws.row_max[qr] = new_max;
                ws.row_sum[qr] = ws.row_sum[qr] * alpha + tile_sum;
            }
            // 3. P_step @ V_tile accumulated directly into ws.out[q0..q0+q_rows]
            let p_ptrs: [&[f32]; STEP] = std::array::from_fn(|r| &scores[r.min(q_rows - 1)][..k_len]);
            for vp in 0..v_panels {
                let acc = kernel6x16(p_ptrs, &ws.v_pack[vp * k_len..(vp + 1) * k_len]);
                let c0 = vp * PANEL;
                let lanes = (hd - c0).min(PANEL);
                for r in 0..q_rows {
                    let dst = &mut ws.out[(q0 + r) * hd + c0..(q0 + r) * hd + c0 + lanes];
                    for (o, &a) in dst.iter_mut().zip(&acc[r][..lanes]) {
                        *o += a;
                    }
                }
            }
        }
    }
    // Final normalization by total denominator l[qr].
    for qr in 0..t_len {
        let inv = 1.0 / ws.row_sum[qr];
        for o in &mut ws.out[qr * hd..(qr + 1) * hd] {
            *o *= inv;
        }
    }
}

/// Register-blocked 6x16 FMA microkernel matching `vision/math.rs::kernel`.
#[inline]
fn kernel6x16(a: [&[f32]; STEP], panel: &[[f32; PANEL]]) -> [[f32; PANEL]; STEP] {
    #[inline(always)]
    fn fma(sum: &mut [f32; PANEL], x: f32, lanes: &[f32; PANEL]) {
        for (s, &v) in sum.iter_mut().zip(lanes) {
            *s = x.mul_add(v, *s);
        }
    }
    let n = panel.len();
    let [a0, a1, a2, a3, a4, a5] = a.map(|row| &row[..n]);
    let zero = [0.0f32; PANEL];
    let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5) = (zero, zero, zero, zero, zero, zero);
    for (i, lanes) in panel.iter().enumerate() {
        fma(&mut s0, a0[i], lanes);
        fma(&mut s1, a1[i], lanes);
        fma(&mut s2, a2[i], lanes);
        fma(&mut s3, a3[i], lanes);
        fma(&mut s4, a4[i], lanes);
        fma(&mut s5, a5[i], lanes);
    }
    [s0, s1, s2, s3, s4, s5]
}

/// Frame band size for [`conv1d_k3_gelu`]: multiple of `STEP = 6` (`1500 / 252` -> 6 bands = 1/core).
const CONV_BAND_FRAMES: usize = 252;

/// Vectorized host Conv1d (`kernel = 3`, `pad = 1`) + exact GELU via im2col + packed `6x16` FMA
/// GEMM (`kernel6x16`). Input is `[in_frames, in_ch]`, weights `[out_ch, in_ch, 3]`, output is
/// `[out_frames, out_ch]`. Bit-identical across thread counts.
#[allow(clippy::too_many_arguments)]
fn conv1d_k3_gelu(
    pool: Option<&ThreadPool>,
    x: &[f32],
    in_frames: usize,
    in_ch: usize,
    w: &[f32],
    b: &[f32],
    out_ch: usize,
    stride: usize,
) -> Result<Vec<f32>> {
    if in_frames == 0 || in_ch == 0 || out_ch == 0 || stride == 0 {
        return Err(Error::invalid("invalid conv1d_k3_gelu dimensions"));
    }
    if x.len() != in_frames * in_ch || w.len() != out_ch * in_ch * 3 || b.len() != out_ch {
        return Err(Error::invalid("conv1d_k3_gelu tensor length mismatch"));
    }
    let out_frames = in_frames.div_ceil(stride);
    let k_dim = 3 * in_ch;
    let out_panels = out_ch.div_ceil(PANEL);

    // 1. Build im2col matrix [out_frames, 3 * in_ch] with contiguous row copies per tap.
    let mut im2col = vec![0.0f32; out_frames * k_dim];
    each_row(pool, &mut im2col, k_dim, out_frames, |t, row| {
        let center = (t * stride) as isize;
        for k_idx in 0..3usize {
            let src_t = center + k_idx as isize - 1;
            let dst = &mut row[k_idx * in_ch..(k_idx + 1) * in_ch];
            if src_t >= 0 && (src_t as usize) < in_frames {
                let s = (src_t as usize) * in_ch;
                dst.copy_from_slice(&x[s..s + in_ch]);
            }
        }
        Ok(())
    })?;

    // 2. Pack weights into [out_panels][3 * in_ch][PANEL] for unit-stride 16-lane FMA loads.
    let mut w_pack = vec![[0.0f32; PANEL]; out_panels * k_dim];
    let pack_panel = |(p, panel): (usize, &mut [[f32; PANEL]])| {
        let oc0 = p * PANEL;
        let lanes = (out_ch - oc0).min(PANEL);
        for k_idx in 0..3usize {
            for ic in 0..in_ch {
                let dst = &mut panel[k_idx * in_ch + ic];
                for (l, slot) in dst.iter_mut().take(lanes).enumerate() {
                    *slot = w[((oc0 + l) * in_ch + ic) * 3 + k_idx];
                }
            }
        }
    };
    match pool {
        Some(p) => p.install(|| w_pack.par_chunks_exact_mut(k_dim).enumerate().for_each(pack_panel)),
        None => w_pack.chunks_exact_mut(k_dim).enumerate().for_each(pack_panel),
    }

    // 3. Stream frame bands through L2-resident weight panels via kernel6x16, then add bias + GELU.
    let mut out = vec![0.0f32; out_frames * out_ch];
    let band_elems = CONV_BAND_FRAMES * out_ch;
    let run_band = |(band_idx, band_out): (usize, &mut [f32])| {
        let t0 = band_idx * CONV_BAND_FRAMES;
        let band_frames = band_out.len() / out_ch;
        for p in 0..out_panels {
            let oc0 = p * PANEL;
            let lanes = (out_ch - oc0).min(PANEL);
            let panel = &w_pack[p * k_dim..(p + 1) * k_dim];
            for q0 in (0..band_frames).step_by(STEP) {
                let q_rows = (band_frames - q0).min(STEP);
                let a_ptrs: [&[f32]; STEP] = std::array::from_fn(|r| {
                    let t = t0 + q0 + r.min(q_rows - 1);
                    &im2col[t * k_dim..(t + 1) * k_dim]
                });
                let sums = kernel6x16(a_ptrs, panel);
                for (r, sum_row) in sums.iter().enumerate().take(q_rows) {
                    let dst = &mut band_out[(q0 + r) * out_ch + oc0..(q0 + r) * out_ch + oc0 + lanes];
                    for l in 0..lanes {
                        dst[l] = gelu_exact_f32(sum_row[l] + b[oc0 + l]);
                    }
                }
            }
        }
    };
    match pool {
        Some(p) => p.install(|| out.par_chunks_mut(band_elems).enumerate().for_each(run_band)),
        None => out.chunks_mut(band_elems).enumerate().for_each(run_band),
    }
    Ok(out)
}

fn add_bias_and_residual(dst: &mut [f32], src: &[f32], bias: &[f32], rows: usize, d: usize) {
    if bias.is_empty() {
        for (h, &v) in dst.iter_mut().zip(src) {
            *h += v;
        }
    } else {
        for r in 0..rows {
            let dr = &mut dst[r * d..(r + 1) * d];
            let sr = &src[r * d..(r + 1) * d];
            for ((h, &v), &bv) in dr.iter_mut().zip(sr).zip(bias) {
                *h += v + bv;
            }
        }
    }
}

fn residual_rows(pool: Option<&ThreadPool>, dst: &mut [f32], src: &[f32], bias: &[f32], rows: usize, d: usize) {
    if let Some(pool) = pool {
        pool.install(|| {
            let band = 16 * d;
            dst.par_chunks_mut(band).zip(src.par_chunks(band)).for_each(|(dst, src)| {
                add_bias_and_residual(dst, src, bias, dst.len() / d, d);
            });
        });
    } else {
        add_bias_and_residual(dst, src, bias, rows, d);
    }
}

fn add_bias_rows(buf: &mut [f32], bias: &[f32], rows: usize, d: usize) {
    if bias.is_empty() {
        return;
    }
    for r in 0..rows {
        let row = &mut buf[r * d..(r + 1) * d];
        for (h, &bv) in row.iter_mut().zip(bias) {
            *h += bv;
        }
    }
}

/// Run the full open-stack Whisper encoder on log-mel input `[2 * enc_frames, mel_bins]` (frame-major)
/// and return `(encoder_hidden [enc_frames, d_model], timing)`.
pub fn encode_with_backend<B: WhisperBackend>(
    pack: &WhisperPack,
    backend: &mut B,
    mel: &[f32],
    threads: usize,
) -> Result<(Vec<f32>, WhisperTiming)> {
    encode_with_host(pack, backend, mel, threads, PathSwitch::read(ENV_WHISPER_FAST_HOST).enabled(true))
}

/// Encode with an explicit host choice, for verification and pack-specific selection.
pub fn encode_with_host<B: WhisperBackend>(
    pack: &WhisperPack,
    backend: &mut B,
    mel: &[f32],
    threads: usize,
    fast: bool,
) -> Result<(Vec<f32>, WhisperTiming)> {
    encode_with_host_dump(pack, backend, mel, threads, fast, None)
}

/// Like [`encode_with_host`], optionally recording intermediate encoder tensors into `dump`
/// (stem + positional embedding, after each encoder block's MLP residual, and after `ln_post`).
/// When `dump` is `None`, nothing extra is computed or copied.
pub fn encode_with_host_dump<B: WhisperBackend>(
    pack: &WhisperPack,
    backend: &mut B,
    mel: &[f32],
    threads: usize,
    fast: bool,
    mut dump: Option<&mut Vec<Vec<f32>>>,
) -> Result<(Vec<f32>, WhisperTiming)> {
    pack.validate()?;
    let dims = &pack.dims;
    let mel_frames = dims.enc_frames * 2;
    if mel.len() != mel_frames * dims.mel_bins {
        return Err(Error::invalid(format!("Whisper mel length {} != {} * {}", mel.len(), mel_frames, dims.mel_bins)));
    }
    let start_wall = Instant::now();
    let mut timing = WhisperTiming::default();
    let (t, d) = (dims.enc_frames, dims.d_model);
    let workers = match backend.host_pool(threads) {
        Some(workers) => Some(workers),
        None => pool(threads)?.map(Arc::new),
    };
    let pool = workers.as_deref();
    #[cfg(target_arch = "x86_64")]
    let mut tiled = if fast { tiled::TiledAttention::new(t, dims.heads, dims.head_dim, pool) } else { None };
    #[cfg(target_arch = "x86_64")]
    let norm_simd: Option<FastSimd> = tiled.as_ref().map(tiled::TiledAttention::simd);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = fast;
    #[cfg(not(target_arch = "x86_64"))]
    let norm_simd: Option<FastSimd> = None;
    let tiled_active = norm_simd.is_some();
    backend.set_fast_host(tiled_active);
    let rotate = |row: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        if let Some(simd) = norm_simd {
            for block in row.as_chunks_mut::<128>().0 {
                simd.rotate(block, None);
            }
            return;
        }
        hadamard128_row(row);
    };

    // 1. Convolutional front-end stem + sinusoidal positional embedding.
    let t_conv = Instant::now();
    let c1 = conv1d_k3_gelu(pool, mel, mel_frames, dims.mel_bins, &pack.conv1_w, &pack.conv1_b, d, 1)?;
    let mut hidden = conv1d_k3_gelu(pool, &c1, mel_frames, d, &pack.conv2_w, &pack.conv2_b, d, 2)?;
    for (h, &p) in hidden.iter_mut().zip(&pack.pos_emb) {
        *h += p;
    }
    timing.conv_ms = ms(t_conv);
    if let Some(layers) = dump.as_mut() {
        layers.push(hidden.clone());
    }

    // 2. Encoder transformer blocks (NPU 3-core batched Q/K/V, O, fused MLP + Flash-tiled host attention).
    let mut attn = (!tiled_active).then(|| WhisperAttention::new(t, dims.heads, dims.head_dim)).transpose()?;
    let mut norm_buf = vec![0.0f32; t * d];
    let mut q = vec![0.0f32; t * d];
    let mut k = vec![0.0f32; t * d];
    let mut v = vec![0.0f32; t * d];
    let mut ctx = vec![0.0f32; t * d];
    let mut proj = vec![0.0f32; t * d];

    for (li, lay) in pack.layers.iter().enumerate() {
        // Apply SmoothQuant `in_scale` BEFORE block-128 Hadamard (`H_128 * diag(s) * LN(x)`),
        // then pass empty `in_scale` to the backend so scaling is never applied after Hadamard.
        let t_norm = Instant::now();
        let (ln1_scale, qkv_backend_scale): (&[f32], &[f32]) =
            if lay.hadamard_qkv { (&lay.qkv_in_scale, &[]) } else { (&[], &lay.qkv_in_scale) };
        layernorm_rows_with(
            pool,
            &hidden,
            &lay.ln1_w,
            &lay.ln1_b,
            ln1_scale,
            t,
            lay.hadamard_qkv,
            &mut norm_buf,
            rotate,
            norm_simd,
        )?;
        timing.host_norm_pack_ms += ms(t_norm);

        backend.project_qkv(
            li,
            &norm_buf,
            t,
            d,
            qkv_backend_scale,
            lay.qkv_mode,
            &mut q,
            &mut k,
            &mut v,
            &mut timing,
        )?;
        if !tiled_active {
            add_bias_rows(&mut q, &lay.b_q, t, d);
            add_bias_rows(&mut k, &lay.b_k, t, d);
            add_bias_rows(&mut v, &lay.b_v, t, d);
        }

        let t_attn = Instant::now();
        let o_backend_scale: &[f32] = if lay.hadamard_o { &[] } else { &lay.o_in_scale };
        if tiled_active {
            #[cfg(target_arch = "x86_64")]
            tiled.as_mut().expect("selected tiled attention").run(
                pool,
                [&q, &k, &v],
                [&lay.b_q, &lay.b_k, &lay.b_v],
                &mut ctx,
                lay.hadamard_o.then_some(lay.o_in_scale.as_slice()),
            );
        } else {
            attn.as_mut().expect("selected reference attention").run(pool, &q, &k, &v, &mut ctx)?;
            if lay.hadamard_o {
                each_row(pool, &mut ctx, d, t, |_, row| {
                    for (v, &s) in row.iter_mut().zip(&lay.o_in_scale) {
                        *v *= s;
                    }
                    hadamard128_row(row);
                    Ok(())
                })?;
            }
        }
        timing.attn_ms += ms(t_attn);

        backend.project_rows(
            dims.graph_id(li, 3),
            false,
            &ctx,
            t,
            d,
            o_backend_scale,
            lay.o_mode,
            &mut proj,
            &mut timing,
        )?;
        residual_rows(pool.filter(|_| tiled_active), &mut hidden, &proj, &lay.b_o, t, d);

        let t_norm2 = Instant::now();
        let (ln2_scale, mlp_backend_scale): (&[f32], &[f32]) =
            if lay.hadamard_mlp { (&lay.mlp_in_scale, &[]) } else { (&[], &lay.mlp_in_scale) };
        layernorm_rows_with(
            pool,
            &hidden,
            &lay.ln2_w,
            &lay.ln2_b,
            ln2_scale,
            t,
            lay.hadamard_mlp,
            &mut norm_buf,
            rotate,
            norm_simd,
        )?;
        timing.host_norm_pack_ms += ms(t_norm2);

        backend.project_rows(
            dims.graph_id(li, 4),
            true,
            &norm_buf,
            t,
            d,
            mlp_backend_scale,
            lay.mlp_mode,
            &mut proj,
            &mut timing,
        )?;
        residual_rows(pool.filter(|_| tiled_active), &mut hidden, &proj, &lay.b_mlp, t, d);
        if let Some(layers) = dump.as_mut() {
            layers.push(hidden.clone());
        }
    }

    // 3. Final encoder LayerNorm.
    let t_post = Instant::now();
    layernorm_rows_with(
        pool,
        &hidden,
        &pack.ln_post_w,
        &pack.ln_post_b,
        &[],
        t,
        false,
        &mut norm_buf,
        rotate,
        norm_simd,
    )?;
    timing.host_norm_pack_ms += ms(t_post);
    if let Some(layers) = dump.as_mut() {
        layers.push(norm_buf.clone());
    }
    timing.wall_ms = ms(start_wall);
    Ok((norm_buf, timing))
}

#[cfg(test)]
#[path = "whisper_host_check.rs"]
mod host_check;

#[cfg(test)]
mod tests {
    use super::*;
    use dx_rt::{Call, MockCard};
    use std::io::Write as _;

    /// Synthetic DXNN v9 graph with `FORMATTED` INT8 input (`[1, d, planes, rows]`), `ALIGNED`
    /// FP32 output (`[1, d, 1, rows]`), `scratch` bytes behind the output, and valid checksummed
    /// command records accepted by `dxnn::inspect`, `packed_commands`, `check_packed`, and
    /// `MockCard::follow_lists`.
    fn write_whisper_test_dxnn(path: &Path, rows: usize, d: usize, planes: usize, scratch: usize, weights: &[u8]) {
        assert!(d.is_multiple_of(64));
        assert!(scratch.is_multiple_of(64));
        let in_bytes = rows * d * planes;
        let out_bytes = 4 * rows * d;
        assert!(in_bytes.is_multiple_of(64) && out_bytes.is_multiple_of(64));
        let unit = |bytes: usize| (bytes / 64) as u32;
        let one = |bytes: usize| 0x4001_0000 | unit(bytes);
        let records: Vec<Vec<(usize, u32)>> = if scratch > 0 {
            vec![
                vec![
                    (0, 0x820),
                    (134, one(in_bytes)),
                    (135, unit(in_bytes)),
                    (139, one(scratch)),
                    (140, unit(scratch)),
                    (141, unit(out_bytes)),
                ],
                vec![(0, 0x2008), (139, one(out_bytes)), (140, unit(out_bytes))],
            ]
        } else {
            vec![vec![
                (0, 0x820),
                (134, one(in_bytes)),
                (135, unit(in_bytes)),
                (139, one(out_bytes)),
                (140, unit(out_bytes)),
            ]]
        };
        let commands: Vec<u8> = records
            .iter()
            .flat_map(|set| {
                let mut words = [0u32; 240];
                for &(i, v) in set {
                    words[i] = v;
                }
                words[237] = words[..237].iter().fold(0, |a, b| a ^ b);
                words.into_iter().flat_map(u32::to_le_bytes)
            })
            .collect();
        let memory = |region: &str, offset, bytes| {
            format!(r#"{{"name":"{region}","type":"DRAM","offset":{offset},"size":{bytes}}}"#)
        };
        let in_mem = memory("INPUT", 0, in_bytes);
        let out_tensor_mem = memory("OUTPUT", 0, out_bytes);
        let out_region_mem = memory("OUTPUT", 0, out_bytes + scratch);
        let rmap_mem = memory("RMAP", 0, commands.len());
        let weight_mem = memory("WEIGHT", 0, weights.len());
        let temp_mem = memory("TEMP", 0, 0);
        let in_tensor = format!(
            r#"{{"name":"x","dtype":"FLOAT32","dtype_encoded":"INT8","layout":"FORMATTED","align_unit":64,"scale":0.9999847412109375,"bias":-128.0,"transpose":"CHANNEL_FIRST_TO_LAST","memory":{in_mem},"shape":[1,{d},{planes},{rows}],"shape_encoded":[1,{planes},{rows},{d}]}}"#
        );
        let out_tensor = format!(
            r#"{{"name":"y","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":64,"scale":null,"bias":null,"transpose":"CHANNEL_LAST_TO_FIRST","memory":{out_tensor_mem},"shape":[1,{d},1,{rows}],"shape_encoded":[1,1,{rows},{d}]}}"#
        );
        let graph = r#"{"graphs":[{"name":"linear","device":"NPU"}],"toposort_order":["linear"],"inputs":["x"],"outputs":["y"]}"#;
        let info = format!(
            r#"{{"name":"linear","version":{{"npu":"M1A_4K"}},"counts":{{"cmd":{}}},"memory":[{rmap_mem},{weight_mem},{in_mem},{out_region_mem},{temp_mem}],"inputs":[{in_tensor}],"outputs":[{out_tensor}]}}"#,
            records.len()
        );
        let mut payload_size = 0;
        let mut section = |kind: &str, size| {
            let offset = payload_size;
            payload_size += size;
            format!(r#"{{"type":"{kind}","offset":{offset},"size":{size}}}"#)
        };
        let graph_section = section("str", graph.len());
        let info_section = section("str", info.len());
        let weight_section = section("bytes", weights.len());
        let rmap_section = section("bytes", commands.len());
        let mut offset = 32;
        let header = loop {
            let header = format!(
                r#"{{"version":9,"schema_version":1,"payload_offset":{offset},"payload_size":{payload_size},"hw_config":{{"chip_version":"M1A","mac":4}},"data":{{"graph_info":{graph_section},"compiled_data":{{"M1A_4K":{{"linear":{{"rmap_info":{info_section},"rmap":{rmap_section},"weight":{weight_section}}}}}}}}}}}"#
            );
            if offset == 32 + header.len() {
                break header;
            }
            offset = 32 + header.len();
        };
        let crc = !header.bytes().fold(!0u32, |mut crc, byte| {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb8_8320 } else { 0 };
            }
            crc
        });
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut file = std::fs::File::create(path).unwrap();
        for word in [u32::from_le_bytes(*b"DXNN"), 9, header.len() as u32, 0, crc, 0, 0, 0] {
            file.write_all(&word.to_le_bytes()).unwrap();
        }
        for data in [header.as_bytes(), graph.as_bytes(), info.as_bytes(), weights, &commands] {
            file.write_all(data).unwrap();
        }
        file.set_len((offset + payload_size) as u64).unwrap();
    }

    fn tiny_pack(dims: WhisperDims, lay: WhisperLayerAux) -> WhisperPack {
        let d = dims.d_model;
        let mut conv1_w = vec![0.0f32; d * dims.mel_bins * 3];
        for (i, v) in conv1_w.iter_mut().enumerate() {
            *v = (((i * 13 + 7) % 29) as f32 - 14.0) * 0.01;
        }
        let mut conv2_w = vec![0.0f32; d * d * 3];
        for (i, v) in conv2_w.iter_mut().enumerate() {
            *v = (((i * 17 + 3) % 31) as f32 - 15.0) * 0.005;
        }
        WhisperPack {
            dims,
            conv1_w,
            conv1_b: vec![0.01; d],
            conv2_w,
            conv2_b: vec![-0.01; d],
            pos_emb: (0..dims.enc_frames * d).map(|i| ((i % 23) as f32 - 11.0) * 0.02).collect(),
            layers: vec![lay; dims.enc_layers],
            ln_post_w: vec![1.0; d],
            ln_post_b: vec![0.0; d],
        }
    }

    #[test]
    fn batch3_defaults_on_and_presets_match_whisper_specs() {
        if std::env::var_os(ENV_WHISPER_BATCH3).is_none() {
            assert!(batch3_enabled());
        }
        for dims in [WhisperDims::medium(), WhisperDims::large_v3(), WhisperDims::large_v3_turbo()] {
            dims.validate().unwrap();
            assert_eq!(dims.enc_frames % dims.chunk_rows, 0);
            assert_eq!(dims.chunk_count(), 12);
            assert_eq!(dims.chunk_count() % CORES, 0);
        }
    }

    #[test]
    fn hadamard128_is_orthonormal_involution() {
        let orig: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.17 - 1.3).sin() * 2.5).collect();
        let norm0: f64 = orig.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let mut x = orig.clone();
        hadamard128_row(&mut x);
        let norm1: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        assert!((norm0 - norm1).abs() < 1e-4 * norm0);
        hadamard128_row(&mut x);
        for (&a, &b) in orig.iter().zip(&x) {
            assert!((a - b).abs() < 1e-5, "H(H(x)) mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn flash_tiled_attention_matches_naive_f64_and_is_thread_invariant() {
        let (frames, heads, hd) = (130usize, 4usize, 64usize);
        let d = heads * hd;
        let samples = |seed: usize| -> Vec<f32> {
            (0..frames * d).map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) * 0.03).collect()
        };
        let (q, k, v) = (samples(1), samples(2), samples(3));
        let mut attn = WhisperAttention::new(frames, heads, hd).unwrap();
        let mut out_1t = vec![0.0f32; frames * d];
        attn.run(None, &q, &k, &v, &mut out_1t).unwrap();
        let p2 = pool(2).unwrap();
        let mut out_2t = vec![0.0f32; frames * d];
        // Second call also verifies reusable HeadWorkspace resets cleanly between layers.
        attn.run(p2.as_ref(), &q, &k, &v, &mut out_2t).unwrap();
        assert_eq!(
            out_1t.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out_2t.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        let scale = 1.0 / (hd as f64).sqrt();
        let mut max_err = 0.0f64;
        for h in 0..heads {
            for qi in 0..frames {
                let mut scores = vec![0.0f64; frames];
                let mut mx = f64::NEG_INFINITY;
                for ki in 0..frames {
                    let mut dot = 0.0f64;
                    for j in 0..hd {
                        dot += f64::from(q[qi * d + h * hd + j]) * f64::from(k[ki * d + h * hd + j]);
                    }
                    let s = dot * scale;
                    scores[ki] = s;
                    mx = mx.max(s);
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for j in 0..hd {
                    let mut acc = 0.0f64;
                    for ki in 0..frames {
                        acc += (scores[ki] / sum) * f64::from(v[ki * d + h * hd + j]);
                    }
                    let got = f64::from(out_1t[qi * d + h * hd + j]);
                    max_err = max_err.max((got - acc).abs());
                }
            }
        }
        assert!(max_err < 1e-5, "Flash-tiled attention max error {max_err} exceeded 1e-5");
    }

    #[test]
    fn conv1d_k3_gelu_gemm_matches_naive_f64_and_is_thread_invariant() {
        let (in_frames, in_ch, out_ch) = (25usize, 20usize, 35usize);
        let x: Vec<f32> = (0..in_frames * in_ch).map(|i| (((i * 29 + 5) % 83) as f32 - 41.0) * 0.04).collect();
        let w: Vec<f32> = (0..out_ch * in_ch * 3).map(|i| (((i * 37 + 11) % 79) as f32 - 39.0) * 0.02).collect();
        let b: Vec<f32> = (0..out_ch).map(|i| (i as f32 - 17.0) * 0.03).collect();
        let p2 = pool(2).unwrap();

        for stride in [1usize, 2usize] {
            let out_1t = conv1d_k3_gelu(None, &x, in_frames, in_ch, &w, &b, out_ch, stride).unwrap();
            let out_2t = conv1d_k3_gelu(p2.as_ref(), &x, in_frames, in_ch, &w, &b, out_ch, stride).unwrap();
            assert_eq!(
                out_1t.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_2t.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            let out_frames = in_frames.div_ceil(stride);
            let mut max_err = 0.0f64;
            for t in 0..out_frames {
                let center = (t * stride) as isize;
                for oc in 0..out_ch {
                    let mut acc = f64::from(b[oc]);
                    for ic in 0..in_ch {
                        for k_idx in 0..3usize {
                            let src_t = center + k_idx as isize - 1;
                            if src_t >= 0 && (src_t as usize) < in_frames {
                                acc += f64::from(x[(src_t as usize) * in_ch + ic])
                                    * f64::from(w[(oc * in_ch + ic) * 3 + k_idx]);
                            }
                        }
                    }
                    let want = f64::from(gelu_exact_f32(acc as f32));
                    let got = f64::from(out_1t[t * out_ch + oc]);
                    max_err = max_err.max((got - want).abs());
                }
            }
            assert!(max_err < 1e-4, "conv1d stride={stride} max error {max_err} >= 1e-4");
        }
    }

    #[test]
    fn encode_with_backend_applies_smoothquant_before_hadamard() {
        // P0 #1 regression: when both SmoothQuant in_scale and Hadamard are active, the host must
        // compute H_128 * (diag(s) * x) and pass empty in_scale to the backend, never diag(s) * H_128 * x.
        let dims = WhisperDims {
            enc_layers: 1,
            dec_layers: 1,
            d_model: 128,
            f_model: 256,
            heads: 2,
            head_dim: 64,
            mel_bins: 16,
            enc_frames: 4,
            chunk_rows: 2,
        };
        let d = dims.d_model;
        let qkv_scale: Vec<f32> = (0..d).map(|i| 0.25 + (i % 16) as f32 * 0.2).collect();
        let o_scale: Vec<f32> = (0..d).map(|i| 0.3 + ((i * 3) % 16) as f32 * 0.15).collect();
        let mlp_scale: Vec<f32> = (0..d).map(|i| 0.2 + ((i * 5) % 16) as f32 * 0.18).collect();
        let lay = WhisperLayerAux {
            ln1_w: vec![1.0; d],
            ln1_b: vec![0.0; d],
            ln2_w: vec![1.0; d],
            ln2_b: vec![0.0; d],
            qkv_in_scale: qkv_scale.clone(),
            o_in_scale: o_scale.clone(),
            mlp_in_scale: mlp_scale.clone(),
            b_q: Vec::new(),
            b_k: Vec::new(),
            b_v: Vec::new(),
            b_o: Vec::new(),
            b_mlp: Vec::new(),
            hadamard_qkv: true,
            hadamard_o: true,
            hadamard_mlp: true,
            qkv_mode: WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: 0.0 },
            o_mode: WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: 0.0 },
            mlp_mode: WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: 0.0 },
        };
        let pack = tiny_pack(dims, lay);
        let mel: Vec<f32> = (0..dims.enc_frames * 2 * dims.mel_bins).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();

        #[derive(Default)]
        struct RecordingBackend {
            qkv_in: Vec<f32>,
            qkv_scale_seen: Vec<f32>,
            o_in: Vec<f32>,
            o_scale_seen: Vec<f32>,
            mlp_in: Vec<f32>,
            mlp_scale_seen: Vec<f32>,
        }
        impl WhisperBackend for RecordingBackend {
            fn project_qkv(
                &mut self,
                _layer: usize,
                x: &[f32],
                rows: usize,
                d: usize,
                in_scale: &[f32],
                _mode: WhisperInputMode,
                q: &mut [f32],
                k: &mut [f32],
                v: &mut [f32],
                _timing: &mut WhisperTiming,
            ) -> Result<()> {
                self.qkv_in = x[..rows * d].to_vec();
                self.qkv_scale_seen = in_scale.to_vec();
                q[..rows * d].copy_from_slice(&x[..rows * d]);
                k[..rows * d].copy_from_slice(&x[..rows * d]);
                v[..rows * d].copy_from_slice(&x[..rows * d]);
                Ok(())
            }
            fn project_rows(
                &mut self,
                _graph_id: usize,
                is_mlp: bool,
                x: &[f32],
                rows: usize,
                d: usize,
                in_scale: &[f32],
                _mode: WhisperInputMode,
                out: &mut [f32],
                _timing: &mut WhisperTiming,
            ) -> Result<()> {
                if is_mlp {
                    self.mlp_in = x[..rows * d].to_vec();
                    self.mlp_scale_seen = in_scale.to_vec();
                } else {
                    self.o_in = x[..rows * d].to_vec();
                    self.o_scale_seen = in_scale.to_vec();
                }
                out[..rows * d].copy_from_slice(&x[..rows * d]);
                Ok(())
            }
        }

        let mut rec = RecordingBackend::default();
        let (_out, _timing) = encode_with_backend(&pack, &mut rec, &mel, 1).unwrap();
        assert!(rec.qkv_scale_seen.is_empty(), "backend must not re-apply qkv_in_scale after Hadamard");
        assert!(rec.o_scale_seen.is_empty(), "backend must not re-apply o_in_scale after Hadamard");
        assert!(rec.mlp_scale_seen.is_empty(), "backend must not re-apply mlp_in_scale after Hadamard");

        // Recompute expected H_128 * (diag(qkv_scale) * LN(stem)) and verify it matches rec.qkv_in
        // and differs materially from diag(qkv_scale) * (H_128 * LN(stem)).
        let c1 =
            conv1d_k3_gelu(None, &mel, dims.enc_frames * 2, dims.mel_bins, &pack.conv1_w, &pack.conv1_b, d, 1).unwrap();
        let mut hidden = conv1d_k3_gelu(None, &c1, dims.enc_frames * 2, d, &pack.conv2_w, &pack.conv2_b, d, 2).unwrap();
        for (h, &p) in hidden.iter_mut().zip(&pack.pos_emb) {
            *h += p;
        }
        let mut ln_only = vec![0.0f32; dims.enc_frames * d];
        layernorm_rows_whisper(
            None,
            &hidden,
            &pack.layers[0].ln1_w,
            &pack.layers[0].ln1_b,
            &[],
            dims.enc_frames,
            false,
            &mut ln_only,
        )
        .unwrap();

        let mut want_qkv = ln_only.clone();
        for r in 0..dims.enc_frames {
            let row = &mut want_qkv[r * d..(r + 1) * d];
            for (v, &s) in row.iter_mut().zip(&qkv_scale) {
                *v *= s;
            }
            hadamard128_row(row);
        }
        let mut wrong_qkv = ln_only;
        for r in 0..dims.enc_frames {
            let row = &mut wrong_qkv[r * d..(r + 1) * d];
            hadamard128_row(row);
            for (v, &s) in row.iter_mut().zip(&qkv_scale) {
                *v *= s;
            }
        }
        let err_want: f32 = rec.qkv_in.iter().zip(&want_qkv).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let err_wrong: f32 = rec.qkv_in.iter().zip(&wrong_qkv).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(err_want < 1e-6, "H(diag(s)*x) mismatch: {err_want}");
        assert!(err_wrong > 0.1, "test scales must distinguish H*diag(s) from diag(s)*H");

        // Verify O input also equals H_128 * (diag(o_scale) * ctx).
        let mut attn = WhisperAttention::new(dims.enc_frames, dims.heads, dims.head_dim).unwrap();
        let mut ctx = vec![0.0f32; dims.enc_frames * d];
        attn.run(None, &rec.qkv_in, &rec.qkv_in, &rec.qkv_in, &mut ctx).unwrap();
        for r in 0..dims.enc_frames {
            let row = &mut ctx[r * d..(r + 1) * d];
            for (v, &s) in row.iter_mut().zip(&o_scale) {
                *v *= s;
            }
            hadamard128_row(row);
        }
        let err_o: f32 = rec.o_in.iter().zip(&ctx).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(err_o < 1e-6, "O H(diag(s)*ctx) mismatch: {err_o}");

        // Verify MLP input equals H_128 * (diag(mlp_scale) * LN2(hidden + o_out)).
        for (h, &o) in hidden.iter_mut().zip(&rec.o_in) {
            *h += o;
        }
        let mut want_mlp = vec![0.0f32; dims.enc_frames * d];
        layernorm_rows_whisper(
            None,
            &hidden,
            &pack.layers[0].ln2_w,
            &pack.layers[0].ln2_b,
            &mlp_scale,
            dims.enc_frames,
            true,
            &mut want_mlp,
        )
        .unwrap();
        let err_mlp: f32 = rec.mlp_in.iter().zip(&want_mlp).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(err_mlp < 1e-6, "MLP H(diag(s)*LN2) mismatch: {err_mlp}");
    }

    #[test]
    fn dynamic_one_plane_keeps_real_bias_unscaled_and_mlp_rejects_dynamic_mode() {
        // P0 #2 regression:
        // 1. WhisperPack::validate rejects DynamicOnePlane on mlp_mode (GELU is non-homogeneous).
        // 2. Under DynamicOnePlane on Q/K/V/O, rows with very different magnitudes rescale the
        //    linear part by per-row gain, while real biases in b_q/b_k/b_v/b_o stay unscaled.
        let dims = WhisperDims {
            enc_layers: 1,
            dec_layers: 1,
            d_model: 64,
            f_model: 128,
            heads: 1,
            head_dim: 64,
            mel_bins: 8,
            enc_frames: 2,
            chunk_rows: 2,
        };
        let d = dims.d_model;
        let bad_lay = WhisperLayerAux {
            ln1_w: vec![1.0; d],
            ln1_b: vec![0.0; d],
            ln2_w: vec![1.0; d],
            ln2_b: vec![0.0; d],
            qkv_in_scale: Vec::new(),
            o_in_scale: Vec::new(),
            mlp_in_scale: Vec::new(),
            b_q: vec![0.5; d],
            b_k: vec![0.25; d],
            b_v: vec![-0.5; d],
            b_o: vec![1.25; d],
            b_mlp: Vec::new(),
            hadamard_qkv: false,
            hadamard_o: false,
            hadamard_mlp: false,
            qkv_mode: WhisperInputMode::DynamicOnePlane { inv: 127.0, off: -0.5 },
            o_mode: WhisperInputMode::DynamicOnePlane { inv: 127.0, off: -0.5 },
            mlp_mode: WhisperInputMode::DynamicOnePlane { inv: 127.0, off: -0.5 },
        };
        let bad_pack = tiny_pack(dims, bad_lay.clone());
        assert!(bad_pack.validate().is_err(), "MLP must refuse DynamicOnePlane");

        let mut good_lay = bad_lay;
        good_lay.mlp_mode = WhisperInputMode::StaticOnePlane { inv_x: 32.0, off_x: 0.0 };
        let good_pack = tiny_pack(dims, good_lay);
        good_pack.validate().unwrap();

        // Simulate DynamicOnePlane zero-bias linear projection: y_row = gain * (W * (x_row / gain)) = W * x_row
        // with W = 0 (so output is purely host bias), verifying host bias is NOT multiplied by gain.
        struct ZeroLinearDynamicBackend {
            row_gains: Vec<f32>,
        }
        impl WhisperBackend for ZeroLinearDynamicBackend {
            fn project_qkv(
                &mut self,
                _layer: usize,
                x: &[f32],
                rows: usize,
                d: usize,
                _in_scale: &[f32],
                mode: WhisperInputMode,
                q: &mut [f32],
                k: &mut [f32],
                v: &mut [f32],
                _timing: &mut WhisperTiming,
            ) -> Result<()> {
                assert!(matches!(mode, WhisperInputMode::DynamicOnePlane { .. }));
                for r in 0..rows {
                    let g = x[r * d..(r + 1) * d].iter().fold(1e-8f32, |m, &val| m.max(val.abs()));
                    self.row_gains.push(g);
                }
                q[..rows * d].fill(0.0);
                k[..rows * d].fill(0.0);
                v[..rows * d].fill(0.0);
                Ok(())
            }
            fn project_rows(
                &mut self,
                _graph_id: usize,
                is_mlp: bool,
                _x: &[f32],
                rows: usize,
                d: usize,
                _in_scale: &[f32],
                mode: WhisperInputMode,
                out: &mut [f32],
                _timing: &mut WhisperTiming,
            ) -> Result<()> {
                if is_mlp {
                    assert!(!matches!(mode, WhisperInputMode::DynamicOnePlane { .. }));
                }
                out[..rows * d].fill(0.0);
                Ok(())
            }
        }
        let mut backend = ZeroLinearDynamicBackend { row_gains: Vec::new() };
        let mut mel = vec![0.0f32; dims.enc_frames * 2 * dims.mel_bins];
        for (i, v) in mel.iter_mut().enumerate() {
            *v = if i < dims.mel_bins * 2 { 0.05 } else { 4.0 };
        }
        let (out, _) = encode_with_backend(&good_pack, &mut backend, &mel, 1).unwrap();
        assert_eq!(backend.row_gains.len(), dims.enc_frames);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn validation_rejects_bad_quant_constants_and_model_geometry() {
        // P0 #3 regression: reject NaN/zero/negative quant constants, mismatched Q/K/V sizes,
        // non-FORMATTED inputs, wrong d_model/chunk_rows, and plane-count mismatch.
        for bad_mode in [
            WhisperInputMode::DynamicOnePlane { inv: 0.0, off: 0.0 },
            WhisperInputMode::DynamicOnePlane { inv: f32::NAN, off: 0.0 },
            WhisperInputMode::DynamicOnePlane { inv: 127.0, off: 127.0 },
            WhisperInputMode::StaticOnePlane { inv_x: -1.0, off_x: 0.0 },
            WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: -128.0 },
            WhisperInputMode::StaticTwoPlane { inv_x: 0.0, k: 256.0 },
            WhisperInputMode::StaticTwoPlane { inv_x: 16.0, k: -1.0 },
            WhisperInputMode::StaticTwoPlane { inv_x: f32::INFINITY, k: 256.0 },
        ] {
            assert!(bad_mode.validate().is_err(), "must reject {bad_mode:?}");
        }
        WhisperInputMode::DynamicOnePlane { inv: 127.0, off: -0.5 }.validate().unwrap();
        WhisperInputMode::StaticTwoPlane { inv_x: 16.0, k: 256.0 }.validate().unwrap();

        let dir = crate::TestPack::new("whisper-validate-p03");
        let dims = WhisperDims {
            enc_layers: 1,
            dec_layers: 1,
            d_model: 64,
            f_model: 128,
            heads: 1,
            head_dim: 64,
            mel_bins: 8,
            enc_frames: 6,
            chunk_rows: 2,
        };
        let w = vec![1u8; 4096];
        let mut paths = Vec::new();
        for name in ["enc_l00_q.dxnn", "enc_l00_k.dxnn", "enc_l00_v.dxnn", "enc_l00_o.dxnn", "enc_l00_mlp.dxnn"] {
            let p = dir.0.join(name);
            write_whisper_test_dxnn(&p, dims.chunk_rows, dims.d_model, 1, 0, &w);
            paths.push(p);
        }

        // 1. Reject FP32 (non-FORMATTED) input graph at WhisperSessionBackend::open.
        let bad_fp32 = dir.0.join("bad_fp32.dxnn");
        crate::test_dxnn::write_dxnn(&bad_fp32, dims.chunk_rows, dims.d_model, dims.d_model, &w, 960);
        let mut bad_paths = paths.clone();
        bad_paths[0] = bad_fp32;
        assert!(WhisperSessionBackend::open(dims, &bad_paths, Submission::Fast, 0, 1, false).is_err());

        // 2. Reject mismatched Q/K/V input_bytes (Q has 2 planes, K/V have 1 plane) in both open and Batch3Plan::build.
        let q_2p = dir.0.join("q_2p.dxnn");
        write_whisper_test_dxnn(&q_2p, dims.chunk_rows, dims.d_model, 2, 0, &w);
        let mut mismatch_paths = paths.clone();
        mismatch_paths[0] = q_2p;
        assert!(WhisperSessionBackend::open(dims, &mismatch_paths, Submission::Fast, 0, 1, true).is_err());
        let models: Vec<Model> = mismatch_paths.iter().map(|p| dx_rt::inspect(p).unwrap()).collect();
        let rmaps: Vec<Vec<u8>> = mismatch_paths
            .iter()
            .zip(&models)
            .map(|(p, m)| {
                let mut f = Container::open(p).unwrap();
                let mut buf = vec![0u8; m.rmap.size as usize];
                f.read(m.rmap, &mut buf).unwrap();
                buf
            })
            .collect();
        assert!(Batch3Plan::build(&dims, &models, &rmaps).is_err());

        // 3. Reject wrong chunk_rows and wrong d_model.
        let wrong_rows = dir.0.join("wrong_rows.dxnn");
        write_whisper_test_dxnn(&wrong_rows, dims.chunk_rows + 2, dims.d_model, 1, 0, &w);
        let mut wr_paths = paths.clone();
        wr_paths[3] = wrong_rows;
        assert!(WhisperSessionBackend::open(dims, &wr_paths, Submission::Fast, 0, 1, false).is_err());

        let wrong_d = dir.0.join("wrong_d.dxnn");
        write_whisper_test_dxnn(&wrong_d, dims.chunk_rows, dims.d_model * 2, 1, 0, &w);
        let mut wd_paths = paths.clone();
        wd_paths[4] = wrong_d;
        assert!(WhisperSessionBackend::open(dims, &wd_paths, Submission::Fast, 0, 1, false).is_err());

        // 4. Reject 2-plane mode dispatched onto a 1-plane graph (and DynamicOnePlane on MLP).
        let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        {
            let mut c = card.lock().unwrap();
            c.device_memory = true;
            c.follow_lists = true;
        }
        let mut backend = WhisperSessionBackend::open(dims, &paths, Submission::Fast, 0, 1, false).unwrap();
        let x = vec![0.5f32; dims.chunk_rows * dims.d_model];
        let mut out = vec![0.0f32; dims.chunk_rows * dims.d_model];
        let mut timing = WhisperTiming::default();
        assert!(
            backend
                .project_rows(
                    3,
                    false,
                    &x,
                    dims.chunk_rows,
                    dims.d_model,
                    &[],
                    WhisperInputMode::StaticTwoPlane { inv_x: 16.0, k: 256.0 },
                    &mut out,
                    &mut timing,
                )
                .is_err()
        );
        assert!(
            backend
                .project_rows(
                    4,
                    true,
                    &x,
                    dims.chunk_rows,
                    dims.d_model,
                    &[],
                    WhisperInputMode::DynamicOnePlane { inv: 127.0, off: -0.5 },
                    &mut out,
                    &mut timing,
                )
                .is_err()
        );
    }

    #[test]
    fn session_backend_open_batch3_uses_plan_window_without_env_and_checks_fit() {
        // P0 #4 + P2 #2 + P1 #6 regression on real large-v3/turbo per-chunk geometry:
        // D=1280, chunk_rows=125, 1p input=160_000 B, output=640_000 B, MLP scratch=3_494_912 B.
        // The four contiguous linear graphs already request a window large enough for this pack.
        // WhisperSessionBackend::open(..., true) checks the real packed extent, runs 3-core batched
        // QKV, O, and MLP matching serial bit-for-bit, and fails cleanly at open() on a 1 MiB ABI-3 card.
        let dims = WhisperDims {
            enc_layers: 1,
            dec_layers: 1,
            d_model: 1280,
            f_model: 5120,
            heads: 20,
            head_dim: 64,
            mel_bins: 128,
            enc_frames: 375, // 3 chunks of 125 rows
            chunk_rows: 125,
        };
        const MLP_SCRATCH: usize = 3_494_912;
        let dir = crate::TestPack::new("whisper-real-dims-p04");
        let specs = [
            ("enc_l00_q.dxnn", 0usize, 11u8),
            ("enc_l00_k.dxnn", 0usize, 13u8),
            ("enc_l00_v.dxnn", 0usize, 17u8),
            ("enc_l00_o.dxnn", 0usize, 19u8),
            ("enc_l00_mlp.dxnn", MLP_SCRATCH, 23u8),
        ];
        let mut paths = Vec::new();
        for (name, scratch, seed) in specs {
            let p = dir.0.join(name);
            let w = vec![seed; 4096];
            write_whisper_test_dxnn(&p, dims.chunk_rows, dims.d_model, 1, scratch, &w);
            paths.push(p);
        }

        // 1. On 4 MiB FAST_V2 card:
        let (card, _guard) = MockCard::install(32 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        {
            let mut c = card.lock().unwrap();
            c.exec_inf_us = Some(250);
            c.device_memory = true;
            c.follow_lists = true;
        }
        let plain = SessionPlan::open(&paths).unwrap().load(Submission::Fast, 0).unwrap();
        assert_eq!(plain.residency().mapped_bytes, 2_727_936);
        drop(plain);

        // WhisperSessionBackend::open(..., use_batch3 = true) works with no env var set (P0 #4).
        let mut b3 = WhisperSessionBackend::open(dims, &paths, Submission::Fast, 0, 1, true).unwrap();
        assert!(b3.batch3_active());
        assert_eq!(b3.session.residency().mapped_bytes, 2_727_936);
        assert_eq!(b3.batch3.as_ref().unwrap().max_window_bytes, 2_404_096);

        // Positive values in [0.25, 0.75] keep MockCard::follow_lists's 4-byte LE f32 input read normal.
        let rows = dims.enc_frames;
        let d = dims.d_model;
        let x: Vec<f32> = (0..rows * d).map(|i| 0.25 + ((i * 7) % 16) as f32 * 0.03125).collect();
        let mode = WhisperInputMode::StaticOnePlane { inv_x: 32.0, off_x: 0.0 };

        let (mut q_b, mut k_b, mut v_b, mut o_b, mut m_b) = (
            vec![0.0f32; rows * d],
            vec![0.0f32; rows * d],
            vec![0.0f32; rows * d],
            vec![0.0f32; rows * d],
            vec![0.0f32; rows * d],
        );
        let mut t_b = WhisperTiming::default();
        b3.project_qkv(0, &x, rows, d, &[], mode, &mut q_b, &mut k_b, &mut v_b, &mut t_b).unwrap();
        b3.project_rows(3, false, &x, rows, d, &[], mode, &mut o_b, &mut t_b).unwrap();
        b3.project_rows(4, true, &x, rows, d, &[], mode, &mut m_b, &mut t_b).unwrap();
        assert_eq!(t_b.batch3_calls, 5, "3 QKV batches + 1 O batch + 1 MLP batch");
        assert_eq!(t_b.serial_calls, 0);
        drop(b3);

        // Compare bit-for-bit against serial backend (use_batch3 = false).
        let mut ser = WhisperSessionBackend::open(dims, &paths, Submission::Fast, 0, 1, false).unwrap();
        assert!(!ser.batch3_active());
        let (mut q_s, mut k_s, mut v_s, mut o_s, mut m_s) = (
            vec![0.0f32; rows * d],
            vec![0.0f32; rows * d],
            vec![0.0f32; rows * d],
            vec![0.0f32; rows * d],
            vec![0.0f32; rows * d],
        );
        let mut t_s = WhisperTiming::default();
        ser.project_qkv(0, &x, rows, d, &[], mode, &mut q_s, &mut k_s, &mut v_s, &mut t_s).unwrap();
        ser.project_rows(3, false, &x, rows, d, &[], mode, &mut o_s, &mut t_s).unwrap();
        ser.project_rows(4, true, &x, rows, d, &[], mode, &mut m_s, &mut t_s).unwrap();
        assert_eq!(t_s.batch3_calls, 0);
        assert_eq!(t_s.serial_calls, 15, "3 chunks * 5 graphs");
        for (label, a, b) in
            [("Q", &q_b, &q_s), ("K", &k_b, &k_s), ("V", &v_b, &v_s), ("O", &o_b, &o_s), ("MLP", &m_b, &m_s)]
        {
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label} diverged between 3-core batch and serial"
            );
        }
        drop(ser);
        drop(_guard);

        // A card with room for the graphs but not for the three-core arena runs serially and names the reason.
        let mut reason = None;
        for pages in (16..=8192).step_by(16) {
            let (_card, _guard) = MockCard::install(pages * dx_uapi::PAGE, dx_uapi::FAST_V2_MAX_MAPPING);
            if let Ok(opened) = WhisperSessionBackend::open_combined(dims, &paths, &[], Submission::Fast, 0, 1, true) {
                assert!(!opened.backend.batch3_active());
                reason = opened.batch3_fallback;
                break;
            }
        }
        assert_eq!(reason, Some("device_limits"));

        // 2. On ABI-3 1 MiB card (max_mapping = 0): open(..., use_batch3 = true) fails cleanly at open().
        let (small_card, _small_guard) = MockCard::install(32 << 20, 0);
        {
            let mut c = small_card.lock().unwrap();
            c.device_memory = true;
            c.follow_lists = true;
        }
        let err = WhisperSessionBackend::open(dims, &paths, Submission::Fast, 0, 1, true).unwrap_err();
        assert!(err.message.contains("coherent window"), "unexpected error: {}", err.message);
    }

    #[test]
    fn open_combined_shares_one_session_and_falls_back_on_small_window() {
        let dims = WhisperDims {
            enc_layers: 1,
            dec_layers: 1,
            d_model: 1280,
            f_model: 5120,
            heads: 20,
            head_dim: 64,
            mel_bins: 128,
            enc_frames: 375,
            chunk_rows: 125,
        };
        let dir = crate::TestPack::new("whisper-combined-session");
        let mut enc_paths = Vec::new();
        for (name, scratch, seed) in [
            ("enc_l00_q.dxnn", 0usize, 11u8),
            ("enc_l00_k.dxnn", 0usize, 13u8),
            ("enc_l00_v.dxnn", 0usize, 17u8),
            ("enc_l00_o.dxnn", 0usize, 19u8),
            ("enc_l00_mlp.dxnn", 3_494_912usize, 23u8),
        ] {
            let p = dir.0.join(name);
            write_whisper_test_dxnn(&p, dims.chunk_rows, dims.d_model, 1, scratch, &vec![seed; 4096]);
            enc_paths.push(p);
        }
        let mut dec_paths = Vec::new();
        for (name, seed) in [("dec.head00.dxnn", 31u8), ("dec.head01.dxnn", 37u8)] {
            let p = dir.0.join(name);
            crate::test_dxnn::write_scratch_dxnn(&p, 256, 256, 64, &vec![seed; 4096]);
            dec_paths.push(p);
        }

        // 1. 4 MiB card: encoder 3-core batching and decoder batched head run in one session.
        let (card, _guard) = MockCard::install(32 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        {
            let mut c = card.lock().unwrap();
            c.exec_inf_us = Some(200);
            c.device_memory = true;
            c.follow_lists = true;
        }
        let mut opened =
            WhisperSessionBackend::open_combined(dims, &enc_paths, &dec_paths, Submission::Fast, 0, 1, true).unwrap();
        assert!(opened.backend.batch3_active());
        assert_eq!(opened.batch3_fallback, None);
        assert!(opened.backend.session().arena_bytes() > 0);
        assert_eq!(opened.backend.session().len(), 7);
        let x = vec![0.5f32; dims.chunk_rows * dims.d_model];
        let (mut q, mut k, mut v) = (vec![0.0; x.len()], vec![0.0; x.len()], vec![0.0; x.len()]);
        let mut timing = WhisperTiming::default();
        opened
            .backend
            .project_qkv(
                0,
                &x,
                dims.chunk_rows,
                dims.d_model,
                &[],
                WhisperInputMode::StaticOnePlane { inv_x: 32.0, off_x: 0.0 },
                &mut q,
                &mut k,
                &mut v,
                &mut timing,
            )
            .unwrap();
        assert_eq!(timing.batch3_calls, 1);
        let head_in = vec![0.5f32; 64];
        let mut head_out = vec![0.0f32; 128];
        let us = opened.backend.session_mut().run_shared_f32(5, 2, &head_in, &mut head_out).unwrap();
        assert_eq!(us, 400);
        assert!(head_out.iter().all(|v| v.is_finite()));
        drop(opened);
        drop(_guard);

        // 2. 1 MiB ABI-3 card: falls back to serial single-core encoder without leaving the 3-core arena in DRAM.
        let (small, _small_guard) = MockCard::install(32 << 20, 0);
        {
            let mut c = small.lock().unwrap();
            c.exec_inf_us = Some(200);
            c.device_memory = true;
            c.follow_lists = true;
        }
        let serial_ref =
            WhisperSessionBackend::open_combined(dims, &enc_paths, &dec_paths, Submission::Automatic, 0, 1, false)
                .unwrap();
        let serial_device_bytes = serial_ref.backend.residency().device_bytes;
        drop(serial_ref);

        let mut opened =
            WhisperSessionBackend::open_combined(dims, &enc_paths, &dec_paths, Submission::Automatic, 0, 1, true)
                .unwrap();
        assert!(!opened.backend.batch3_active());
        assert_eq!(opened.batch3_fallback, Some("window_too_small"));
        assert_eq!(opened.batch3_required_window, Some(2_404_096));
        assert_eq!(opened.backend.session().arena_bytes(), 0);
        assert_eq!(opened.backend.residency().device_bytes, serial_device_bytes);
        let mut timing = WhisperTiming::default();
        opened
            .backend
            .project_qkv(
                0,
                &x,
                dims.chunk_rows,
                dims.d_model,
                &[],
                WhisperInputMode::StaticOnePlane { inv_x: 32.0, off_x: 0.0 },
                &mut q,
                &mut k,
                &mut v,
                &mut timing,
            )
            .unwrap();
        assert_eq!(timing.batch3_calls, 0);
        assert_eq!(timing.serial_calls, 3);
        let us = opened.backend.session_mut().run_shared_f32(5, 2, &head_in, &mut head_out).unwrap();
        assert_eq!(us, 400);
        drop(opened);

        // 3. No mapped window (legacy submission): falls back to serial with mapped_bytes == 0 and zero arena.
        let legacy =
            WhisperSessionBackend::open_combined(dims, &enc_paths, &dec_paths, Submission::Combined, 0, 1, true)
                .unwrap();
        assert!(!legacy.backend.batch3_active());
        assert_eq!(legacy.batch3_fallback, Some("legacy_submission"));
        assert_eq!(legacy.backend.residency().mapped_bytes, 0);
        assert_eq!(legacy.backend.session().arena_bytes(), 0);
    }

    #[test]
    fn encode_with_host_dump_records_stem_layers_and_final_only_when_requested() {
        let dims = WhisperDims {
            enc_layers: 2,
            dec_layers: 1,
            d_model: 64,
            f_model: 128,
            heads: 1,
            head_dim: 64,
            mel_bins: 8,
            enc_frames: 4,
            chunk_rows: 2,
        };
        let d = dims.d_model;
        let lay = WhisperLayerAux {
            ln1_w: vec![1.0; d],
            ln1_b: vec![0.0; d],
            ln2_w: vec![1.0; d],
            ln2_b: vec![0.0; d],
            qkv_in_scale: Vec::new(),
            o_in_scale: Vec::new(),
            mlp_in_scale: Vec::new(),
            b_q: Vec::new(),
            b_k: Vec::new(),
            b_v: Vec::new(),
            b_o: Vec::new(),
            b_mlp: Vec::new(),
            hadamard_qkv: false,
            hadamard_o: false,
            hadamard_mlp: false,
            qkv_mode: WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: 0.0 },
            o_mode: WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: 0.0 },
            mlp_mode: WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: 0.0 },
        };
        let pack = tiny_pack(dims, lay);
        let mel: Vec<f32> = (0..dims.enc_frames * 2 * dims.mel_bins).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();

        struct ScaleBackend;
        impl WhisperBackend for ScaleBackend {
            fn project_qkv(
                &mut self,
                _layer: usize,
                x: &[f32],
                rows: usize,
                d: usize,
                _in_scale: &[f32],
                _mode: WhisperInputMode,
                q: &mut [f32],
                k: &mut [f32],
                v: &mut [f32],
                _timing: &mut WhisperTiming,
            ) -> Result<()> {
                for i in 0..rows * d {
                    q[i] = x[i] * 0.5;
                    k[i] = x[i] * 0.25;
                    v[i] = x[i] * 0.75;
                }
                Ok(())
            }
            fn project_rows(
                &mut self,
                _graph_id: usize,
                is_mlp: bool,
                x: &[f32],
                rows: usize,
                d: usize,
                _in_scale: &[f32],
                _mode: WhisperInputMode,
                out: &mut [f32],
                _timing: &mut WhisperTiming,
            ) -> Result<()> {
                let s = if is_mlp { 0.3 } else { 0.2 };
                for i in 0..rows * d {
                    out[i] = x[i] * s;
                }
                Ok(())
            }
        }

        let mut b1 = ScaleBackend;
        let (out_plain, _) = encode_with_host(&pack, &mut b1, &mel, 1, false).unwrap();
        let mut b2 = ScaleBackend;
        let mut dumped = Vec::new();
        let (out_dump, _) = encode_with_host_dump(&pack, &mut b2, &mel, 1, false, Some(&mut dumped)).unwrap();
        assert_eq!(out_plain, out_dump);
        // Stem + 2 transformer blocks + final ln_post = enc_layers + 2 tensors.
        assert_eq!(dumped.len(), dims.enc_layers + 2);
        for tensor in &dumped {
            assert_eq!(tensor.len(), dims.enc_frames * d);
        }
        assert_eq!(dumped.last().unwrap(), &out_dump);
    }

    #[test]
    fn encode_with_backend_handles_non_multiple_chunk_rows_tail() {
        let dims = WhisperDims {
            enc_layers: 1,
            dec_layers: 1,
            d_model: 64,
            f_model: 128,
            heads: 1,
            head_dim: 64,
            mel_bins: 8,
            enc_frames: 14, // 4 chunks of chunk_rows = 4 -> live rows [4, 4, 4, 2] (1 batch3 + 1 serial tail)
            chunk_rows: 4,
        };
        let d = dims.d_model;
        // Positive LayerNorm bias keeps all encoded INT8 bytes in [1..=120] so MockCard::follow_lists's
        // 4-byte LE f32 read of the first input word is always a normal finite float.
        let lay = WhisperLayerAux {
            ln1_w: vec![0.1; d],
            ln1_b: vec![2.0; d],
            ln2_w: vec![0.1; d],
            ln2_b: vec![2.0; d],
            qkv_in_scale: Vec::new(),
            o_in_scale: Vec::new(),
            mlp_in_scale: Vec::new(),
            b_q: Vec::new(),
            b_k: Vec::new(),
            b_v: Vec::new(),
            b_o: Vec::new(),
            b_mlp: Vec::new(),
            hadamard_qkv: false,
            hadamard_o: false,
            hadamard_mlp: false,
            qkv_mode: WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: 0.0 },
            o_mode: WhisperInputMode::StaticOnePlane { inv_x: 0.05, off_x: 0.0 },
            mlp_mode: WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: 0.0 },
        };
        let pack = tiny_pack(dims, lay);
        let dir = crate::TestPack::new("whisper-tail-chunks");
        let w = vec![5u8; 4096];
        let paths = pack.graph_paths(&dir.0);
        for p in &paths {
            write_whisper_test_dxnn(p, dims.chunk_rows, d, 1, 0, &w);
        }
        let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        {
            let mut c = card.lock().unwrap();
            c.exec_inf_us = Some(120);
            c.device_memory = true;
            c.follow_lists = true;
        }
        let mel: Vec<f32> = (0..dims.enc_frames * 2 * dims.mel_bins).map(|i| 0.25 + (i % 7) as f32 * 0.05).collect();
        let mut backend = WhisperSessionBackend::open(dims, &paths, Submission::Fast, 0, 1, true).unwrap();
        let (out, timing) = encode_with_backend(&pack, &mut backend, &mel, 1).unwrap();
        assert_eq!(out.len(), dims.enc_frames * d);
        assert!(out.iter().all(|v| v.is_finite()));
        // 4 QKV batches (live 4, 4, 4, 2) + 1 O batch3 + 1 O serial tail + 1 MLP batch3 + 1 MLP serial tail
        assert_eq!(timing.batch3_calls, 6);
        assert_eq!(timing.serial_calls, 2);
    }

    #[test]
    fn mock_card_batch3_arena_packed_matches_serial_and_cuts_ioctls_3x() {
        const IN_B: usize = 256;
        const OUT_B: usize = 512;
        const SCRATCH_B: usize = 1024;
        let dir = crate::TestPack::new("whisper-batch3-mock");
        let path = dir.0.join("mlp.dxnn");
        let path2 = dir.0.join("o.dxnn");
        let weights = vec![7u8; 4096];
        let weights2 = vec![9u8; 4096];
        crate::test_dxnn::write_scratch_dxnn(&path, IN_B, OUT_B, SCRATCH_B, &weights);
        crate::test_dxnn::write_scratch_dxnn(&path2, IN_B, OUT_B, SCRATCH_B, &weights2);

        let model = dx_rt::inspect(&path).unwrap();
        let mut file = Container::open(&path).unwrap();
        let mut rmap = vec![0u8; model.rmap.size as usize];
        file.read(model.rmap, &mut rmap).unwrap();

        let (arena, group) = Batch3Plan::build_single(&model, &rmap).unwrap();
        assert_eq!(group.upload_bytes, 3 * IN_B);
        assert_eq!(group.output_bytes, OUT_B);
        assert_eq!(group.window_bytes, dx_uapi::PAGE + 3 * (IN_B + OUT_B) as u64);

        let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        {
            let mut c = card.lock().unwrap();
            c.exec_inf_us = Some(120);
            c.device_memory = true;
            c.follow_lists = true;
        }
        let mut session = SessionPlan::open(&[&path, &path2])
            .unwrap()
            .with_arena(arena)
            .with_packed_window(group.window_bytes)
            .load(Submission::Fast, 0)
            .unwrap();

        let mut chunks = [vec![0u8; IN_B], vec![0u8; IN_B], vec![0u8; IN_B]];
        for (i, ch) in chunks.iter_mut().enumerate() {
            ch[..4].copy_from_slice(&((i as f32 + 1.0) * 11.5).to_le_bytes());
        }

        card.lock().unwrap().calls.clear();
        let mut serial_outs = [vec![0u8; OUT_B], vec![0u8; OUT_B], vec![0u8; OUT_B]];
        for i in 0..CORES {
            session
                .run_raw_with(
                    0,
                    |_m, dst| {
                        dst[..IN_B].copy_from_slice(&chunks[i]);
                        Ok(())
                    },
                    |_m, raw| {
                        serial_outs[i].copy_from_slice(&raw[..OUT_B]);
                        Ok(())
                    },
                )
                .unwrap();
        }
        let serial_execs = card.lock().unwrap().calls.iter().filter(|&&c| c == Call::Exec).count();
        assert_eq!(serial_execs, 3);

        card.lock().unwrap().calls.clear();
        let mut combined = Vec::with_capacity(3 * IN_B);
        for ch in &chunks {
            combined.extend_from_slice(ch);
        }
        let mut batch_outs = [vec![0u8; OUT_B], vec![0u8; OUT_B], vec![0u8; OUT_B]];
        let fw_us = session
            .arena_packed(0, &group.members, &combined, |i, raw| {
                batch_outs[i].copy_from_slice(raw);
                Ok(())
            })
            .unwrap();
        assert_eq!(fw_us, 3 * 120);
        let batch_execs = card.lock().unwrap().calls.iter().filter(|&&c| c == Call::Exec).count();
        assert_eq!(batch_execs, 1, "3-core arena_packed must issue exactly one EXEC_BATCH ioctl");
        for i in 0..CORES {
            assert_eq!(batch_outs[i], serial_outs[i], "member {i} output diverged from serial run");
        }

        // An error on one of the three batch members leaves the session latched in-flight.
        let err = session
            .arena_packed(0, &group.members, &combined, |i, _raw| {
                if i == 1 {
                    return Err(Error::runtime("core 1 completion status=1"));
                }
                Ok(())
            })
            .unwrap_err();
        assert!(err.message.contains("status=1"), "{err}");
        assert!(session.is_in_flight());
        assert!(session.arena_packed(0, &group.members, &combined, |_, _| Ok(())).is_err());
    }

    #[test]
    fn mock_card_batch3_refuses_failed_missing_and_doubled_completions() {
        const IN_B: usize = 256;
        const OUT_B: usize = 256;
        let dir = crate::TestPack::new("whisper-batch3-completions");
        let path = dir.0.join("mlp.dxnn");
        crate::test_dxnn::write_scratch_dxnn(&path, IN_B, OUT_B, 1024, &[7u8; 4096]);
        let model = dx_rt::inspect(&path).unwrap();
        let mut file = Container::open(&path).unwrap();
        let mut rmap = vec![0u8; model.rmap.size as usize];
        file.read(model.rmap, &mut rmap).unwrap();
        type Fault = fn(&mut MockCard, usize);
        let faults: [(&str, Fault, std::ops::Range<usize>); 3] = [
            ("status", |card, i| card.bad_member = Some(i), 0..CORES),
            ("missing", |card, i| card.skip_result = Some(i), 0..CORES),
            ("doubled", |card, i| card.repeat_id = Some(i), 1..CORES),
        ];
        for (name, fault, members) in faults {
            for member in members {
                let (arena, group) = Batch3Plan::build_single(&model, &rmap).unwrap();
                let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
                card.lock().unwrap().exec_inf_us = Some(120);
                let mut session = SessionPlan::open(&[&path, &path])
                    .unwrap()
                    .with_arena(arena)
                    .with_packed_window(group.window_bytes)
                    .load(Submission::Fast, 0)
                    .unwrap();
                let upload = vec![0u8; 3 * IN_B];
                // A good batch leaves three valid records in the window.
                session.arena_packed(0, &group.members, &upload, |_, _| Ok(())).unwrap();
                fault(&mut card.lock().unwrap(), member);
                let mut read = 0;
                let result = session.arena_packed(0, &group.members, &upload, |_, _| {
                    read += 1;
                    Ok(())
                });
                let err = result.expect_err(&format!("{name} completion of member {member} was accepted"));
                assert!(err.message.contains("completion"), "{err}");
                assert_eq!(read, 0, "{name} {member}: outputs were read");
                assert!(session.is_in_flight());
                let calls = card.lock().unwrap().calls.len();
                assert!(session.arena_packed(0, &group.members, &upload, |_, _| Ok(())).is_err());
                assert_eq!(card.lock().unwrap().calls.len(), calls);
            }
        }
    }

    #[test]
    fn project_rows_rejects_extra_graph_in_combined_session() {
        let dims = WhisperDims {
            enc_layers: 1,
            dec_layers: 1,
            d_model: 64,
            f_model: 128,
            heads: 1,
            head_dim: 64,
            mel_bins: 8,
            enc_frames: 12,
            chunk_rows: 4,
        };
        let d = dims.d_model;
        let dir = crate::TestPack::new("whisper-extra-graph");
        let w = vec![5u8; 4096];
        let mut enc_paths = Vec::new();
        for i in 0..dims.total_graphs() {
            let p = dir.0.join(format!("enc_{i}.dxnn"));
            write_whisper_test_dxnn(&p, dims.chunk_rows, d, 1, 0, &w);
            enc_paths.push(p);
        }
        let extra = dir.0.join("extra.dxnn");
        write_whisper_test_dxnn(&extra, dims.chunk_rows, d, 1, 0, &w);
        let extra_paths = vec![extra];

        let mode = WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: 0.0 };
        let x = vec![0.25f32; dims.chunk_rows * d];
        let mut out = vec![0.0f32; dims.chunk_rows * d];
        for want_batch3 in [true, false] {
            let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
            {
                let mut c = card.lock().unwrap();
                c.exec_inf_us = Some(120);
                c.device_memory = true;
            }
            let mut opened = WhisperSessionBackend::open_combined(
                dims,
                &enc_paths,
                &extra_paths,
                Submission::Fast,
                0,
                1,
                want_batch3,
            )
            .unwrap();
            let err = opened
                .backend
                .project_rows(
                    dims.total_graphs(),
                    false,
                    &x,
                    dims.chunk_rows,
                    d,
                    &[],
                    mode,
                    &mut out,
                    &mut WhisperTiming::default(),
                )
                .unwrap_err();
            assert_eq!(err.kind, crate::ErrorKind::OutOfRange, "want_batch3={want_batch3}");
        }
    }

    #[test]
    fn whisper_dims_and_pack_reject_overflows() {
        let bad_dims = WhisperDims {
            enc_layers: 1,
            dec_layers: 1,
            d_model: 64,
            f_model: 64,
            heads: (1usize << (usize::BITS - 6)) + 1,
            head_dim: 64,
            mel_bins: 80,
            enc_frames: 1500,
            chunk_rows: 125,
        };
        assert!(bad_dims.validate().is_err());

        let ok_dims = WhisperDims {
            enc_layers: 1,
            dec_layers: 1,
            d_model: 64,
            f_model: 64,
            heads: 1,
            head_dim: 64,
            mel_bins: usize::MAX / 64 + 1,
            enc_frames: 4,
            chunk_rows: 2,
        };
        let lay = WhisperLayerAux {
            ln1_w: vec![1.0; 64],
            ln1_b: vec![0.0; 64],
            ln2_w: vec![1.0; 64],
            ln2_b: vec![0.0; 64],
            qkv_in_scale: Vec::new(),
            o_in_scale: Vec::new(),
            mlp_in_scale: Vec::new(),
            b_q: Vec::new(),
            b_k: Vec::new(),
            b_v: Vec::new(),
            b_o: Vec::new(),
            b_mlp: Vec::new(),
            hadamard_qkv: false,
            hadamard_o: false,
            hadamard_mlp: false,
            qkv_mode: WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: 0.0 },
            o_mode: WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: 0.0 },
            mlp_mode: WhisperInputMode::StaticOnePlane { inv_x: 16.0, off_x: 0.0 },
        };
        let pack = WhisperPack {
            dims: ok_dims,
            conv1_w: Vec::new(),
            conv1_b: vec![0.0; 64],
            conv2_w: vec![0.0; 64 * 64 * 3],
            conv2_b: vec![0.0; 64],
            pos_emb: vec![0.0; 4 * 64],
            layers: vec![lay],
            ln_post_w: vec![0.0; 64],
            ln_post_b: vec![0.0; 64],
        };
        assert!(pack.validate().is_err());
    }
}
