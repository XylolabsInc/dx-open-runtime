// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Qwen3-TTS 12 Hz speech codec decoder (Talker + 5-layer Code Predictor) for DX-M1.
//!
//! Supports both 3-graph-per-layer (`qkv` + `o` + `ffn2`) and fused `mega` layouts
//! (`qkv0` + `L` fused `o/norm/ffn/next-qkv` graphs + heads) in a single resident DX-M1
//! session, for both 1.7B (with `small_to_mtp_projection`) and 0.6B (identity projection)
//! checkpoints. Requires checked `dxm1-open` 3.2+ fast execution (`Submission::Fast`).

use crate::pack::{Table16, floats};
use crate::{Error, Residency, Result, Submission, Timing, add_residual, kernels, ms};
use dx_rt::{DType, Model, Response, Session, SessionPlan};
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Target single-session DX-M1 resident device DRAM budget (3.5 GiB, matching `lfm3` and `vlm`).
pub const RESIDENT_LIMIT: u64 = 7 << 29;

/// Dimensions and special-token contract parsed from `pack/tts.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct TtsConfig {
    pub talker_layers: usize,
    pub talker_dim: usize,
    pub talker_ffn: usize,
    pub talker_heads: usize,
    pub talker_kv: usize,
    pub talker_hd: usize,
    pub talker_vocab: usize,
    pub cp_layers: usize,
    pub cp_dim: usize,
    pub cp_ffn: usize,
    pub cp_heads: usize,
    pub cp_kv: usize,
    pub cp_hd: usize,
    pub cp_vocab: usize,
    pub num_code_groups: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub codec_eos_id: usize,
    pub suppress_start: usize,
}

impl TtsConfig {
    /// Load flat numeric fields from `pack/tts.json`.
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            std::fs::read_to_string(path).map_err(|_| Error::runtime(format!("cannot read {}", path.display())))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self> {
        let get_usize = |key: &str| -> Result<usize> {
            let v = find_json_number(text, key).ok_or_else(|| Error::invalid(format!("missing {key} in tts.json")))?;
            v.parse::<usize>().map_err(|_| Error::invalid(format!("invalid usize for {key}: {v}")))
        };
        let get_f64 = |key: &str| -> Result<f64> {
            let v = find_json_number(text, key).ok_or_else(|| Error::invalid(format!("missing {key} in tts.json")))?;
            v.parse::<f64>().map_err(|_| Error::invalid(format!("invalid float for {key}: {v}")))
        };
        let cfg = Self {
            talker_layers: get_usize("talker_layers")?,
            talker_dim: get_usize("talker_dim")?,
            talker_ffn: get_usize("talker_ffn")?,
            talker_heads: get_usize("talker_heads")?,
            talker_kv: get_usize("talker_kv")?,
            talker_hd: get_usize("talker_hd")?,
            talker_vocab: get_usize("talker_vocab")?,
            cp_layers: get_usize("cp_layers")?,
            cp_dim: get_usize("cp_dim")?,
            cp_ffn: get_usize("cp_ffn")?,
            cp_heads: get_usize("cp_heads")?,
            cp_kv: get_usize("cp_kv")?,
            cp_hd: get_usize("cp_hd")?,
            cp_vocab: get_usize("cp_vocab")?,
            num_code_groups: get_usize("num_code_groups")?,
            rope_theta: get_f64("rope_theta")?,
            rms_norm_eps: get_f64("rms_norm_eps")? as f32,
            codec_eos_id: get_usize("codec_eos_id")?,
            suppress_start: get_usize("suppress_start")?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        if self.talker_layers == 0
            || self.talker_dim == 0
            || self.talker_ffn == 0
            || self.talker_vocab == 0
            || self.cp_layers == 0
            || self.cp_dim == 0
            || self.cp_ffn == 0
            || self.cp_vocab == 0
        {
            return Err(Error::invalid("layer counts, dimensions, and vocab sizes must be positive"));
        }
        if self.num_code_groups < 2 {
            return Err(Error::invalid("num_code_groups must be at least 2"));
        }
        if self.talker_heads == 0
            || self.talker_kv == 0
            || self.talker_hd < 2
            || !self.talker_hd.is_multiple_of(2)
            || !self.talker_heads.is_multiple_of(self.talker_kv)
        {
            return Err(Error::invalid("invalid talker attention head geometry"));
        }
        if self.cp_heads == 0
            || self.cp_kv == 0
            || self.cp_hd < 2
            || !self.cp_hd.is_multiple_of(2)
            || !self.cp_heads.is_multiple_of(self.cp_kv)
        {
            return Err(Error::invalid("invalid code predictor attention head geometry"));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Error::invalid("rope_theta must be finite and positive"));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Error::invalid("rms_norm_eps must be finite and positive"));
        }
        if self.suppress_start > self.talker_vocab || self.codec_eos_id >= self.talker_vocab {
            return Err(Error::invalid("codec_eos_id or suppress_start out of talker_vocab range"));
        }
        self.talker_qkv_dims()?;
        self.cp_qkv_dims()?;
        self.embed_rows()?;
        Ok(())
    }

    fn talker_qkv_dims(&self) -> Result<(usize, usize, usize)> {
        let qw = self.talker_heads.checked_mul(self.talker_hd).ok_or_else(|| Error::invalid("talker_qw overflow"))?;
        let kw = self.talker_kv.checked_mul(self.talker_hd).ok_or_else(|| Error::invalid("talker_kw overflow"))?;
        let kv2 = kw.checked_mul(2).ok_or_else(|| Error::invalid("talker_kv2 overflow"))?;
        let n = qw.checked_add(kv2).ok_or_else(|| Error::invalid("talker_qkv overflow"))?;
        Ok((qw, kw, n))
    }

    fn cp_qkv_dims(&self) -> Result<(usize, usize, usize)> {
        let qw = self.cp_heads.checked_mul(self.cp_hd).ok_or_else(|| Error::invalid("cp_qw overflow"))?;
        let kw = self.cp_kv.checked_mul(self.cp_hd).ok_or_else(|| Error::invalid("cp_kw overflow"))?;
        let kv2 = kw.checked_mul(2).ok_or_else(|| Error::invalid("cp_kv2 overflow"))?;
        let n = qw.checked_add(kv2).ok_or_else(|| Error::invalid("cp_qkv overflow"))?;
        Ok((qw, kw, n))
    }

    fn embed_rows(&self) -> Result<usize> {
        self.residual_groups()
            .checked_mul(self.cp_vocab)
            .and_then(|r| self.talker_vocab.checked_add(r))
            .ok_or_else(|| Error::invalid("embed_rows overflow"))
    }

    /// Number of residual codebooks predicted per frame by the Code Predictor.
    pub fn residual_groups(&self) -> usize {
        self.num_code_groups - 1
    }

    /// Total graph count for 3-graph-per-layer layout (`qkv` + `o` + `ffn2`).
    pub fn expected_graphs(&self) -> usize {
        3 * self.talker_layers + 1 + 3 * self.cp_layers + self.residual_groups()
    }

    /// Total graph count for fused `mega` layout (`qkv0` + `L` mega + heads).
    pub fn expected_mega_graphs(&self) -> usize {
        (1 + self.talker_layers + 1) + (1 + self.cp_layers + self.residual_groups())
    }
}

fn find_json_number<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let mut rest = text;
    while let Some(pos) = rest.find(&needle) {
        let after = &rest[pos + needle.len()..];
        let trimmed = after.trim_start();
        if let Some(val_part) = trimmed.strip_prefix(':') {
            let val_part = val_part.trim_start();
            let end = val_part
                .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
                .unwrap_or(val_part.len());
            if end > 0 {
                return Some(&val_part[..end]);
            }
        }
        rest = after;
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GraphKind {
    Linear,
    Ffn2,
    Mega,
}

#[derive(Clone, Debug)]
struct GraphEntry {
    name: String,
    kind: GraphKind,
    in_dim: usize,
    out_dim: usize,
}

fn require_fast_submission(submission: Submission) -> Result<Submission> {
    match submission {
        Submission::Fast | Submission::Automatic => Ok(Submission::Fast),
        Submission::Combined | Submission::Split => Err(Error::invalid(
            "Qwen3-TTS requires checked fast submission (--fast); legacy Combined/Split modes are unsupported",
        )),
    }
}

fn read_manifest(path: &Path) -> Result<Vec<GraphEntry>> {
    let text = std::fs::read_to_string(path).map_err(|_| Error::runtime(format!("cannot read {}", path.display())))?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        if parts.len() != 4 {
            return Err(Error::invalid(format!(
                "{}:{}: expected 4 columns (name kind in out)",
                path.display(),
                idx + 1
            )));
        }
        let kind = match parts[1] {
            "linear" => GraphKind::Linear,
            "ffn2" => GraphKind::Ffn2,
            "mega" => GraphKind::Mega,
            other => {
                return Err(Error::invalid(format!("{}:{}: unknown graph kind {other}", path.display(), idx + 1)));
            }
        };
        let in_dim = parts[2]
            .parse::<usize>()
            .map_err(|_| Error::invalid(format!("{}:{}: bad in_dim", path.display(), idx + 1)))?;
        let out_dim = parts[3]
            .parse::<usize>()
            .map_err(|_| Error::invalid(format!("{}:{}: bad out_dim", path.display(), idx + 1)))?;
        out.push(GraphEntry { name: parts[0].to_owned(), kind, in_dim, out_dim });
    }
    Ok(out)
}

fn validate_manifest(cfg: &TtsConfig, manifest: &[GraphEntry]) -> Result<bool> {
    let has_mega = manifest.iter().any(|g| g.kind == GraphKind::Mega);
    let expected = if has_mega { cfg.expected_mega_graphs() } else { cfg.expected_graphs() };
    if manifest.len() != expected {
        return Err(Error::invalid(format!(
            "graphs.txt has {} entries, expected {expected} (mega={has_mega})",
            manifest.len()
        )));
    }
    if manifest.len() > dx_uapi::FAST_MAX_PLANS as usize {
        return Err(Error::invalid(format!(
            "graphs.txt has {} graphs, exceeding the fast-path plan limit {}",
            manifest.len(),
            dx_uapi::FAST_MAX_PLANS
        )));
    }
    let (tq, _, tn) = cfg.talker_qkv_dims()?;
    let (cq, _, cn) = cfg.cp_qkv_dims()?;
    let check = |idx: usize, kind: GraphKind, in_dim: usize, out_dim: usize| -> Result<()> {
        let g = &manifest[idx];
        if g.kind != kind || g.in_dim != in_dim || g.out_dim != out_dim {
            return Err(Error::invalid(format!(
                "graphs.txt[{idx}] ({}) has ({:?}, {}, {}), expected ({kind:?}, {in_dim}, {out_dim})",
                g.name, g.kind, g.in_dim, g.out_dim
            )));
        }
        Ok(())
    };
    if has_mega {
        check(0, GraphKind::Linear, cfg.talker_dim, tn)?;
        for l in 0..cfg.talker_layers {
            let out_dim = if l + 1 == cfg.talker_layers { cfg.talker_dim } else { tn + cfg.talker_dim };
            check(1 + l, GraphKind::Mega, tq + cfg.talker_dim, out_dim)?;
        }
        check(1 + cfg.talker_layers, GraphKind::Linear, cfg.talker_dim, cfg.talker_vocab)?;
        let cp_base = 2 + cfg.talker_layers;
        check(cp_base, GraphKind::Linear, cfg.cp_dim, cn)?;
        for l in 0..cfg.cp_layers {
            let out_dim = if l + 1 == cfg.cp_layers { cfg.cp_dim } else { cn + cfg.cp_dim };
            check(cp_base + 1 + l, GraphKind::Mega, cq + cfg.cp_dim, out_dim)?;
        }
        let cp_head_base = cp_base + 1 + cfg.cp_layers;
        for s in 0..cfg.residual_groups() {
            check(cp_head_base + s, GraphKind::Linear, cfg.cp_dim, cfg.cp_vocab)?;
        }
    } else {
        for l in 0..cfg.talker_layers {
            let b = 3 * l;
            check(b, GraphKind::Linear, cfg.talker_dim, tn)?;
            check(b + 1, GraphKind::Linear, tq, cfg.talker_dim)?;
            check(b + 2, GraphKind::Ffn2, cfg.talker_dim, cfg.talker_dim)?;
        }
        check(3 * cfg.talker_layers, GraphKind::Linear, cfg.talker_dim, cfg.talker_vocab)?;
        let cp_base = 3 * cfg.talker_layers + 1;
        for l in 0..cfg.cp_layers {
            let b = cp_base + 3 * l;
            check(b, GraphKind::Linear, cfg.cp_dim, cn)?;
            check(b + 1, GraphKind::Linear, cq, cfg.cp_dim)?;
            check(b + 2, GraphKind::Ffn2, cfg.cp_dim, cfg.cp_dim)?;
        }
        let cp_head_base = cp_base + 3 * cfg.cp_layers;
        for s in 0..cfg.residual_groups() {
            check(cp_head_base + s, GraphKind::Linear, cfg.cp_dim, cfg.cp_vocab)?;
        }
    }
    Ok(has_mega)
}

fn validate_compiled_models(manifest: &[GraphEntry], models: &[Model]) -> Result<()> {
    if models.len() != manifest.len() {
        return Err(Error::invalid(format!(
            "loaded {} compiled models for {} manifest entries",
            models.len(),
            manifest.len()
        )));
    }
    for (idx, (entry, model)) in manifest.iter().zip(models.iter()).enumerate() {
        if model.inputs.len() != 1 || model.outputs.len() != 1 {
            return Err(Error::invalid(format!(
                "graph[{idx}] ({}) must have 1 input and 1 output tensor, got {} and {}",
                entry.name,
                model.inputs.len(),
                model.outputs.len()
            )));
        }
        let inp = &model.inputs[0];
        let out = &model.outputs[0];
        if inp.dtype != DType::F32 || inp.blocked || out.dtype != DType::F32 || out.blocked {
            return Err(Error::invalid(format!(
                "graph[{idx}] ({}) must use unblocked FLOAT32 input/output tensors (got {:?}/blocked={} and {:?}/blocked={})",
                entry.name, inp.dtype, inp.blocked, out.dtype, out.blocked
            )));
        }
        if inp.elements() != entry.in_dim {
            return Err(Error::invalid(format!(
                "graph[{idx}] ({}) DXNN input has {} elements, manifest expects {}",
                entry.name,
                inp.elements(),
                entry.in_dim
            )));
        }
        if out.elements() != entry.out_dim {
            return Err(Error::invalid(format!(
                "graph[{idx}] ({}) DXNN output has {} elements, manifest expects {}",
                entry.name,
                out.elements(),
                entry.out_dim
            )));
        }
        let need_in = entry.in_dim.checked_mul(4).ok_or_else(|| Error::invalid("input byte size overflow"))?;
        let need_out = entry.out_dim.checked_mul(4).ok_or_else(|| Error::invalid("output byte size overflow"))?;
        if (model.input_bytes as usize) < need_in || (model.output_bytes as usize) < need_out {
            return Err(Error::invalid(format!(
                "graph[{idx}] ({}) DXNN activation buffers ({}/{} B) smaller than logical tensors ({}/{} B)",
                entry.name, model.input_bytes, model.output_bytes, need_in, need_out
            )));
        }
    }
    Ok(())
}

fn check_residency_budget(device_bytes: u64) -> Result<()> {
    if device_bytes >= RESIDENT_LIMIT {
        return Err(Error::invalid(format!(
            "resident TTS session requires {device_bytes} bytes, exceeding the {RESIDENT_LIMIT}-byte DX-M1 budget"
        )));
    }
    Ok(())
}

/// Device-independent residency plan for a Qwen3-TTS pack.
#[derive(Debug)]
pub struct TtsPlan {
    pub config: TtsConfig,
    pub mega: bool,
    pub graph_count: usize,
    pub device_bytes: u64,
    pub device_limit: u64,
    pub graph_bytes: u64,
    pub io_bytes: u64,
    pub shared_weight_bytes: u64,
}

/// Inspect a Qwen3-TTS pack and validate its fast-path contract, DXNN bindings, and residency
/// budget without opening `/dev/dxrt0`.
pub fn plan(pack_dir: &Path, graphs_dir: &Path, submission: Submission) -> Result<TtsPlan> {
    let submission = require_fast_submission(submission)?;
    let config = TtsConfig::load(&pack_dir.join("tts.json"))?;
    let manifest = read_manifest(&pack_dir.join("graphs.txt"))?;
    let mega = validate_manifest(&config, &manifest)?;
    let paths: Vec<PathBuf> = manifest.iter().map(|g| graphs_dir.join(format!("{}.dxnn", g.name))).collect();
    let sp = SessionPlan::open(&paths)?;
    validate_compiled_models(&manifest, sp.models())?;
    let mem = sp.memory_for(submission, &[], None)?;
    check_residency_budget(mem.device_bytes())?;
    Ok(TtsPlan {
        config,
        mega,
        graph_count: manifest.len(),
        device_bytes: mem.device_bytes(),
        device_limit: RESIDENT_LIMIT,
        graph_bytes: mem.graph_bytes,
        io_bytes: mem.io_bytes,
        shared_weight_bytes: mem.shared_weight_bytes,
    })
}

/// Generation and runtime options for [`TtsDecoder`].
#[derive(Clone, Copy, Debug)]
pub struct TtsOptions {
    pub max_ctx: usize,
    pub submission: Submission,
    pub spin_us: u32,
    pub fast_math: bool,
    pub async_reap: bool,
}

/// Result of generating or teacher-forcing one Qwen3-TTS utterance.
#[derive(Clone, Debug)]
pub struct TtsRun {
    /// `[frames * num_code_groups]` codec tokens in row-major `[frame][group]` order.
    pub codes: Vec<u16>,
    pub frames: usize,
    pub prefill_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub talker_ms: f64,
    pub cp_ms: f64,
    pub npu_fw_ms: f64,
    pub npu_rt_ms: f64,
    pub talker_logits: Vec<f32>,
    pub cp_logits: Vec<f32>,
}

struct LayerNorms {
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

struct Rotary {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half: usize,
}

impl Rotary {
    fn new(max_pos: usize, head_dim: usize, theta: f64) -> Self {
        let half = head_dim / 2;
        let mut inv = Vec::with_capacity(half);
        for i in 0..half {
            inv.push(1.0 / theta.powf((2 * i) as f64 / head_dim as f64));
        }
        let mut cos = Vec::with_capacity(max_pos * half);
        let mut sin = Vec::with_capacity(max_pos * half);
        for p in 0..max_pos {
            let pf = p as f64;
            for &f in &inv {
                let a = pf * f;
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        Self { cos, sin, half }
    }

    fn slice(&self, pos: usize) -> (&[f32], &[f32]) {
        let off = pos * self.half;
        (&self.cos[off..off + self.half], &self.sin[off..off + self.half])
    }
}

struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    kv_heads: usize,
    head_dim: usize,
    max_pos: usize,
}

impl KvCache {
    fn new(layers: usize, kv_heads: usize, head_dim: usize, max_pos: usize) -> Self {
        let per_layer = kv_heads * max_pos * head_dim;
        Self {
            k: vec![vec![0.0; per_layer]; layers],
            v: vec![vec![0.0; per_layer]; layers],
            kv_heads,
            head_dim,
            max_pos,
        }
    }

    fn write(&mut self, layer: usize, pos: usize, k_row: &[f32], v_row: &[f32]) {
        let stride = self.max_pos * self.head_dim;
        let hd = self.head_dim;
        for h in 0..self.kv_heads {
            let dst = h * stride + pos * hd;
            self.k[layer][dst..dst + hd].copy_from_slice(&k_row[h * hd..(h + 1) * hd]);
            self.v[layer][dst..dst + hd].copy_from_slice(&v_row[h * hd..(h + 1) * hd]);
        }
    }
}

enum Backend {
    Live(Box<Session>),
    #[cfg(test)]
    Mock(tests::MockSession),
}

impl Backend {
    fn set_async_reap(&mut self, enabled: bool) {
        match self {
            Self::Live(s) => s.set_async_reap(enabled),
            #[cfg(test)]
            Self::Mock(m) => m.set_async_reap(enabled),
        }
    }

    fn residency(&self) -> Residency {
        match self {
            Self::Live(s) => s.residency(),
            #[cfg(test)]
            Self::Mock(m) => m.residency(),
        }
    }

    fn direct_input_f32_mut(&mut self, graph: usize) -> Option<&mut [f32]> {
        match self {
            Self::Live(s) => s.direct_input_f32_mut(graph),
            #[cfg(test)]
            Self::Mock(m) => m.direct_input_f32_mut(graph),
        }
    }

    fn submit_direct(&mut self, graph: usize) -> Result<Response> {
        match self {
            Self::Live(s) => s.submit_direct(graph),
            #[cfg(test)]
            Self::Mock(m) => m.submit_direct(graph),
        }
    }

    fn direct_output_f32(&self, graph: usize) -> Option<&[f32]> {
        match self {
            Self::Live(s) => s.direct_output_f32(graph),
            #[cfg(test)]
            Self::Mock(m) => m.direct_output_f32(graph),
        }
    }

    fn run_f32_with<R>(
        &mut self,
        graph: usize,
        fill: impl FnOnce(&mut [f32]),
        read: impl FnOnce(&[f32]) -> R,
    ) -> Result<(Response, R)> {
        match self {
            Self::Live(s) => s.run_f32_with(graph, fill, read),
            #[cfg(test)]
            Self::Mock(m) => m.run_f32_with(graph, fill, read),
        }
    }
}

/// Live DX-M1 Qwen3-TTS 12 Hz codec decoder.
pub struct TtsDecoder {
    cfg: TtsConfig,
    mega: bool,
    backend: Backend,
    load_ms: f64,
    fast_math: bool,
    max_ctx: usize,
    scales: Vec<Vec<f32>>,
    talker_norms: Vec<LayerNorms>,
    talker_final_norm: Vec<f32>,
    cp_norms: Vec<LayerNorms>,
    cp_final_norm: Vec<f32>,
    mtp_w: Vec<f32>,
    mtp_b: Vec<f32>,
    embed: Table16,
    talker_rope: Rotary,
    cp_rope: Rotary,
    talker_kv: KvCache,
    cp_kv: KvCache,
    t_hidden: Vec<f32>,
    t_norm: Vec<f32>,
    t_qkv: Vec<f32>,
    t_attn: Vec<f32>,
    t_proj: Vec<f32>,
    t_probs: Vec<f32>,
    t_past_hidden: Vec<f32>,
    t_logits: Vec<f32>,
    cp_hidden: Vec<f32>,
    cp_norm: Vec<f32>,
    cp_qkv: Vec<f32>,
    cp_attn: Vec<f32>,
    cp_proj: Vec<f32>,
    cp_probs: Vec<f32>,
    cp_logits: Vec<f32>,
    next_embed: Vec<f32>,
}

impl std::fmt::Debug for TtsDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TtsDecoder")
            .field("cfg", &self.cfg)
            .field("mega", &self.mega)
            .field("max_ctx", &self.max_ctx)
            .field("load_ms", &self.load_ms)
            .finish_non_exhaustive()
    }
}

impl TtsDecoder {
    /// Load host weights, verify graph manifest and compiled DXNN bindings, enforce the offline
    /// residency budget, and load all resident graphs onto DX-M1 via checked fast execution.
    pub fn open(pack_dir: &Path, graphs_dir: &Path, opts: TtsOptions) -> Result<Self> {
        let submission = require_fast_submission(opts.submission)?;
        Self::open_with_loader(pack_dir, graphs_dir, opts, |sp, manifest| {
            let mut session = sp.load(submission, opts.spin_us)?;
            if session.fast_count() != manifest.len() || session.residency().mapped_bytes == 0 {
                return Err(Error::runtime(format!(
                    "Qwen3-TTS requires fast-path execution for all {} graphs (installed {}, mapped {} B)",
                    manifest.len(),
                    session.fast_count(),
                    session.residency().mapped_bytes
                )));
            }
            session.set_async_reap(opts.async_reap);
            Ok(Backend::Live(Box::new(session)))
        })
    }

    fn open_with_loader(
        pack_dir: &Path,
        graphs_dir: &Path,
        opts: TtsOptions,
        load_backend: impl FnOnce(SessionPlan, &[GraphEntry]) -> Result<Backend>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let submission = require_fast_submission(opts.submission)?;
        let cfg = TtsConfig::load(&pack_dir.join("tts.json"))?;
        let manifest = read_manifest(&pack_dir.join("graphs.txt"))?;
        let mega = validate_manifest(&cfg, &manifest)?;

        let total_scale_elems: usize = manifest.iter().filter(|g| g.kind == GraphKind::Linear).map(|g| g.in_dim).sum();
        let all_scales = floats(&pack_dir.join("scales.f32"), total_scale_elems)?;
        let mut scales = Vec::with_capacity(manifest.len());
        let mut s_off = 0usize;
        for g in &manifest {
            if g.kind == GraphKind::Linear {
                scales.push(all_scales[s_off..s_off + g.in_dim].to_vec());
                s_off += g.in_dim;
            } else {
                scales.push(Vec::new());
            }
        }

        let host_bytes =
            std::fs::read(pack_dir.join("host.f32")).map_err(|_| Error::runtime("cannot read pack/host.f32"))?;
        if !host_bytes.len().is_multiple_of(4) {
            return Err(Error::invalid("pack/host.f32 size not a multiple of 4"));
        }
        let host: Vec<f32> = host_bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
        let mut rest = host.as_slice();
        let take = |rest: &mut &[f32], n: usize| -> Result<Vec<f32>> {
            if n > rest.len() {
                return Err(Error::invalid("pack/host.f32 truncated"));
            }
            let (head, tail) = rest.split_at(n);
            *rest = tail;
            Ok(head.to_vec())
        };

        let mut talker_norms = Vec::with_capacity(cfg.talker_layers);
        for _ in 0..cfg.talker_layers {
            talker_norms.push(LayerNorms {
                in_norm: take(&mut rest, cfg.talker_dim)?,
                post_norm: take(&mut rest, cfg.talker_dim)?,
                q_norm: take(&mut rest, cfg.talker_hd)?,
                k_norm: take(&mut rest, cfg.talker_hd)?,
            });
        }
        let talker_final_norm = take(&mut rest, cfg.talker_dim)?;

        let mut cp_norms = Vec::with_capacity(cfg.cp_layers);
        for _ in 0..cfg.cp_layers {
            cp_norms.push(LayerNorms {
                in_norm: take(&mut rest, cfg.cp_dim)?,
                post_norm: take(&mut rest, cfg.cp_dim)?,
                q_norm: take(&mut rest, cfg.cp_hd)?,
                k_norm: take(&mut rest, cfg.cp_hd)?,
            });
        }
        let cp_final_norm = take(&mut rest, cfg.cp_dim)?;
        let (mtp_w, mtp_b) = if cfg.cp_dim == cfg.talker_dim {
            (Vec::new(), Vec::new())
        } else {
            let mtp_elems =
                cfg.cp_dim.checked_mul(cfg.talker_dim).ok_or_else(|| Error::invalid("mtp projection size overflow"))?;
            (take(&mut rest, mtp_elems)?, take(&mut rest, cfg.cp_dim)?)
        };

        let embed_rows = cfg.embed_rows()?;
        let embed = Table16::open(&pack_dir.join("embed.bf16"), embed_rows, cfg.talker_dim)?;

        let paths: Vec<PathBuf> = manifest.iter().map(|g| graphs_dir.join(format!("{}.dxnn", g.name))).collect();
        let sp = SessionPlan::open(&paths)?;
        validate_compiled_models(&manifest, sp.models())?;
        let mem = sp.memory_for(submission, &[], None)?;
        check_residency_budget(mem.device_bytes())?;
        let backend = load_backend(sp, &manifest)?;
        let load_ms = ms(t0);

        let max_ctx = opts.max_ctx.max(64);
        let cp_max = cfg.num_code_groups.checked_add(2).ok_or_else(|| Error::invalid("cp_max overflow"))?;
        let (t_qw, _, t_qkv_dim) = cfg.talker_qkv_dims()?;
        let (cp_qw, _, cp_qkv_dim) = cfg.cp_qkv_dims()?;

        Ok(Self {
            talker_rope: Rotary::new(max_ctx, cfg.talker_hd, cfg.rope_theta),
            cp_rope: Rotary::new(cp_max, cfg.cp_hd, cfg.rope_theta),
            talker_kv: KvCache::new(cfg.talker_layers, cfg.talker_kv, cfg.talker_hd, max_ctx),
            cp_kv: KvCache::new(cfg.cp_layers, cfg.cp_kv, cfg.cp_hd, cp_max),
            t_hidden: vec![0.0; cfg.talker_dim],
            t_norm: vec![0.0; cfg.talker_dim],
            t_qkv: vec![0.0; t_qkv_dim],
            t_attn: vec![0.0; t_qw],
            t_proj: vec![0.0; cfg.talker_dim],
            t_probs: vec![0.0; max_ctx],
            t_past_hidden: vec![0.0; cfg.talker_dim],
            t_logits: vec![0.0; cfg.talker_vocab],
            cp_hidden: vec![0.0; cfg.cp_dim],
            cp_norm: vec![0.0; cfg.cp_dim],
            cp_qkv: vec![0.0; cp_qkv_dim],
            cp_attn: vec![0.0; cp_qw],
            cp_proj: vec![0.0; cfg.cp_dim],
            cp_probs: vec![0.0; cp_max],
            cp_logits: vec![0.0; cfg.cp_vocab],
            next_embed: vec![0.0; cfg.talker_dim],
            cfg,
            mega,
            backend,
            load_ms,
            fast_math: opts.fast_math,
            max_ctx,
            scales,
            talker_norms,
            talker_final_norm,
            cp_norms,
            cp_final_norm,
            mtp_w,
            mtp_b,
            embed,
        })
    }

    pub fn config(&self) -> &TtsConfig {
        &self.cfg
    }

    pub fn is_mega(&self) -> bool {
        self.mega
    }

    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }

    pub fn residency(&self) -> Residency {
        self.backend.residency()
    }

    /// Toggle opt-in async submit/reap pipelining on dxm1-open 3.2+ (default `false`).
    pub fn set_async_reap(&mut self, enabled: bool) {
        self.backend.set_async_reap(enabled);
    }

    fn talker_step(&mut self, pos: usize, input_embed: &[f32], run_head: bool, time: &mut Timing) -> Result<()> {
        if self.mega {
            return self.talker_step_mega(pos, input_embed, run_head, time);
        }
        let h = self.cfg.talker_heads;
        let kv = self.cfg.talker_kv;
        let hd = self.cfg.talker_hd;
        let qw = h * hd;
        let kw = kv * hd;
        let eps = self.cfg.rms_norm_eps;
        let fast = self.fast_math;

        self.t_hidden.copy_from_slice(input_embed);
        let (cos, sin) = self.talker_rope.slice(pos);

        for l in 0..self.cfg.talker_layers {
            let base = 3 * l;
            kernels::rms(&self.t_hidden, &self.talker_norms[l].in_norm, &mut self.t_norm, eps);
            run_linear_norm(&mut self.backend, base, &self.t_norm, &self.scales[base], &mut self.t_qkv, time)?;

            let (q_slice, kv_slice) = self.t_qkv.split_at_mut(qw);
            let (k_slice, v_slice) = kv_slice.split_at_mut(kw);
            for head in q_slice.chunks_exact_mut(hd) {
                kernels::rms_in_place(head, &self.talker_norms[l].q_norm, eps);
                kernels::rotate(head, cos, sin);
            }
            for head in k_slice.chunks_exact_mut(hd) {
                kernels::rms_in_place(head, &self.talker_norms[l].k_norm, eps);
                kernels::rotate(head, cos, sin);
            }
            self.talker_kv.write(l, pos, k_slice, v_slice);

            kernels::attend(
                q_slice,
                &self.talker_kv.k[l],
                &self.talker_kv.v[l],
                &mut self.t_probs[..=pos],
                &mut self.t_attn,
                kv,
                hd,
                fast,
            );

            run_linear_norm(&mut self.backend, base + 1, &self.t_attn, &self.scales[base + 1], &mut self.t_proj, time)?;
            add_residual(&mut self.t_hidden, &self.t_proj);

            kernels::rms(&self.t_hidden, &self.talker_norms[l].post_norm, &mut self.t_norm, eps);
            run_ffn_graph(&mut self.backend, base + 2, &self.t_norm, &mut self.t_proj, time)?;
            add_residual(&mut self.t_hidden, &self.t_proj);
        }

        if run_head {
            kernels::rms(&self.t_hidden, &self.talker_final_norm, &mut self.t_past_hidden, eps);
            let head_idx = 3 * self.cfg.talker_layers;
            run_linear_norm(
                &mut self.backend,
                head_idx,
                &self.t_past_hidden,
                &self.scales[head_idx],
                &mut self.t_logits,
                time,
            )?;
        }
        Ok(())
    }

    fn talker_step_mega(&mut self, pos: usize, input_embed: &[f32], run_head: bool, time: &mut Timing) -> Result<()> {
        let d = self.cfg.talker_dim;
        let h = self.cfg.talker_heads;
        let kv = self.cfg.talker_kv;
        let hd = self.cfg.talker_hd;
        let qw = h * hd;
        let kw = kv * hd;
        let n = qw + 2 * kw;
        let eps = self.cfg.rms_norm_eps;
        let fast = self.fast_math;

        self.t_hidden.copy_from_slice(input_embed);
        let (cos, sin) = self.talker_rope.slice(pos);

        kernels::rms(&self.t_hidden, &self.talker_norms[0].in_norm, &mut self.t_norm, eps);
        run_linear_norm(&mut self.backend, 0, &self.t_norm, &self.scales[0], &mut self.t_qkv, time)?;

        for l in 0..self.cfg.talker_layers {
            let is_last = l + 1 == self.cfg.talker_layers;
            let (q_slice, kv_slice) = self.t_qkv.split_at_mut(qw);
            let (k_slice, v_slice) = kv_slice.split_at_mut(kw);
            for head in q_slice.chunks_exact_mut(hd) {
                kernels::rms_in_place(head, &self.talker_norms[l].q_norm, eps);
                kernels::rotate(head, cos, sin);
            }
            for head in k_slice.chunks_exact_mut(hd) {
                kernels::rms_in_place(head, &self.talker_norms[l].k_norm, eps);
                kernels::rotate(head, cos, sin);
            }
            self.talker_kv.write(l, pos, k_slice, v_slice);

            if is_last && !run_head {
                break;
            }

            kernels::attend(
                q_slice,
                &self.talker_kv.k[l],
                &self.talker_kv.v[l],
                &mut self.t_probs[..=pos],
                &mut self.t_attn,
                kv,
                hd,
                fast,
            );

            run_mega_graph(
                &mut self.backend,
                1 + l,
                &self.t_attn,
                &mut self.t_hidden,
                &mut self.t_proj,
                &mut self.t_qkv,
                &mut self.t_past_hidden,
                qw,
                d,
                n,
                is_last,
                time,
            )?;
        }

        if run_head {
            let head_idx = 1 + self.cfg.talker_layers;
            run_linear_norm(
                &mut self.backend,
                head_idx,
                &self.t_past_hidden,
                &self.scales[head_idx],
                &mut self.t_logits,
                time,
            )?;
        }
        Ok(())
    }

    fn mtp_project(&mut self, src: &[f32]) {
        if self.mtp_w.is_empty() {
            self.cp_hidden.copy_from_slice(src);
            return;
        }
        let d = self.cfg.talker_dim;
        for r in 0..self.cfg.cp_dim {
            let row = &self.mtp_w[r * d..(r + 1) * d];
            self.cp_hidden[r] = kernels::dot(row, src) + self.mtp_b[r];
        }
    }

    fn cp_step(&mut self, cp_pos: usize, head_step: Option<usize>, time: &mut Timing) -> Result<()> {
        if self.mega {
            return self.cp_step_mega(cp_pos, head_step, time);
        }
        let h = self.cfg.cp_heads;
        let kv = self.cfg.cp_kv;
        let hd = self.cfg.cp_hd;
        let qw = h * hd;
        let kw = kv * hd;
        let eps = self.cfg.rms_norm_eps;
        let fast = self.fast_math;
        let cp_base_idx = 3 * self.cfg.talker_layers + 1;
        let (cos, sin) = self.cp_rope.slice(cp_pos);

        for l in 0..self.cfg.cp_layers {
            let base = cp_base_idx + 3 * l;
            kernels::rms(&self.cp_hidden, &self.cp_norms[l].in_norm, &mut self.cp_norm, eps);
            run_linear_norm(&mut self.backend, base, &self.cp_norm, &self.scales[base], &mut self.cp_qkv, time)?;

            let (q_slice, kv_slice) = self.cp_qkv.split_at_mut(qw);
            let (k_slice, v_slice) = kv_slice.split_at_mut(kw);
            for head in q_slice.chunks_exact_mut(hd) {
                kernels::rms_in_place(head, &self.cp_norms[l].q_norm, eps);
                kernels::rotate(head, cos, sin);
            }
            for head in k_slice.chunks_exact_mut(hd) {
                kernels::rms_in_place(head, &self.cp_norms[l].k_norm, eps);
                kernels::rotate(head, cos, sin);
            }
            self.cp_kv.write(l, cp_pos, k_slice, v_slice);

            kernels::attend(
                q_slice,
                &self.cp_kv.k[l],
                &self.cp_kv.v[l],
                &mut self.cp_probs[..=cp_pos],
                &mut self.cp_attn,
                kv,
                hd,
                fast,
            );

            run_linear_norm(
                &mut self.backend,
                base + 1,
                &self.cp_attn,
                &self.scales[base + 1],
                &mut self.cp_proj,
                time,
            )?;
            add_residual(&mut self.cp_hidden, &self.cp_proj);

            kernels::rms(&self.cp_hidden, &self.cp_norms[l].post_norm, &mut self.cp_norm, eps);
            run_ffn_graph(&mut self.backend, base + 2, &self.cp_norm, &mut self.cp_proj, time)?;
            add_residual(&mut self.cp_hidden, &self.cp_proj);
        }

        if let Some(s) = head_step {
            kernels::rms(&self.cp_hidden, &self.cp_final_norm, &mut self.cp_norm, eps);
            let head_idx = cp_base_idx + 3 * self.cfg.cp_layers + s;
            run_linear_norm(
                &mut self.backend,
                head_idx,
                &self.cp_norm,
                &self.scales[head_idx],
                &mut self.cp_logits,
                time,
            )?;
        }
        Ok(())
    }

    fn cp_step_mega(&mut self, cp_pos: usize, head_step: Option<usize>, time: &mut Timing) -> Result<()> {
        let d = self.cfg.cp_dim;
        let h = self.cfg.cp_heads;
        let kv = self.cfg.cp_kv;
        let hd = self.cfg.cp_hd;
        let qw = h * hd;
        let kw = kv * hd;
        let n = qw + 2 * kw;
        let eps = self.cfg.rms_norm_eps;
        let fast = self.fast_math;
        let cp_base = 2 + self.cfg.talker_layers;
        let (cos, sin) = self.cp_rope.slice(cp_pos);

        kernels::rms(&self.cp_hidden, &self.cp_norms[0].in_norm, &mut self.cp_norm, eps);
        run_linear_norm(&mut self.backend, cp_base, &self.cp_norm, &self.scales[cp_base], &mut self.cp_qkv, time)?;

        for l in 0..self.cfg.cp_layers {
            let is_last = l + 1 == self.cfg.cp_layers;
            let (q_slice, kv_slice) = self.cp_qkv.split_at_mut(qw);
            let (k_slice, v_slice) = kv_slice.split_at_mut(kw);
            for head in q_slice.chunks_exact_mut(hd) {
                kernels::rms_in_place(head, &self.cp_norms[l].q_norm, eps);
                kernels::rotate(head, cos, sin);
            }
            for head in k_slice.chunks_exact_mut(hd) {
                kernels::rms_in_place(head, &self.cp_norms[l].k_norm, eps);
                kernels::rotate(head, cos, sin);
            }
            self.cp_kv.write(l, cp_pos, k_slice, v_slice);

            if is_last && head_step.is_none() {
                break;
            }

            kernels::attend(
                q_slice,
                &self.cp_kv.k[l],
                &self.cp_kv.v[l],
                &mut self.cp_probs[..=cp_pos],
                &mut self.cp_attn,
                kv,
                hd,
                fast,
            );

            run_mega_graph(
                &mut self.backend,
                cp_base + 1 + l,
                &self.cp_attn,
                &mut self.cp_hidden,
                &mut self.cp_proj,
                &mut self.cp_qkv,
                &mut self.cp_norm,
                qw,
                d,
                n,
                is_last,
                time,
            )?;
        }

        if let Some(s) = head_step {
            let head_idx = cp_base + 1 + self.cfg.cp_layers + s;
            run_linear_norm(
                &mut self.backend,
                head_idx,
                &self.cp_norm,
                &self.scales[head_idx],
                &mut self.cp_logits,
                time,
            )?;
        }
        Ok(())
    }

    fn embed_talker(&self, id: usize, out: &mut [f32]) {
        let row = self.embed.row(id);
        for (o, &b) in out.iter_mut().zip(row.iter()) {
            *o = kernels::bf16(b);
        }
    }

    fn embed_cp(&self, group_idx: usize, id: usize, out: &mut [f32]) {
        let row = self.embed.row(self.cfg.talker_vocab + group_idx * self.cfg.cp_vocab + id);
        for (o, &b) in out.iter_mut().zip(row.iter()) {
            *o = kernels::bf16(b);
        }
    }

    /// Run autoregressive greedy synthesis or teacher-forced trace capture.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        prompt_embeds: &[f32],
        trailing: &[f32],
        pad_embed: &[f32],
        max_frames: usize,
        min_frames: usize,
        repetition_penalty: f32,
        teacher_codes: Option<&[u16]>,
        record_logits: bool,
    ) -> Result<TtsRun> {
        let d = self.cfg.talker_dim;
        if prompt_embeds.is_empty() || !prompt_embeds.len().is_multiple_of(d) {
            return Err(Error::invalid("prompt_embeds length must be a positive multiple of talker_dim"));
        }
        if !trailing.len().is_multiple_of(d) || pad_embed.len() != d {
            return Err(Error::invalid("trailing or pad_embed has wrong dimension"));
        }
        let prefill_len = prompt_embeds.len() / d;
        let trail_len = trailing.len() / d;
        let groups = self.cfg.num_code_groups;
        let target_frames = if let Some(tc) = teacher_codes {
            if !tc.len().is_multiple_of(groups) {
                return Err(Error::invalid("teacher_codes length not a multiple of num_code_groups"));
            }
            for row in tc.chunks_exact(groups) {
                if usize::from(row[0]) >= self.cfg.talker_vocab {
                    return Err(Error::invalid(format!(
                        "teacher code0 {} out of range (< {})",
                        row[0], self.cfg.talker_vocab
                    )));
                }
                for &c in &row[1..] {
                    if usize::from(c) >= self.cfg.cp_vocab {
                        return Err(Error::invalid(format!(
                            "teacher residual code {c} out of range (< {})",
                            self.cfg.cp_vocab
                        )));
                    }
                }
            }
            tc.len() / groups
        } else {
            max_frames
        };
        let needed_ctx = prefill_len
            .checked_add(target_frames)
            .and_then(|n| n.checked_add(2))
            .ok_or_else(|| Error::invalid("sequence length overflow"))?;
        if needed_ctx > self.max_ctx {
            return Err(Error::invalid(format!(
                "sequence ({prefill_len} + {target_frames} + 2) exceeds max_ctx {}",
                self.max_ctx
            )));
        }
        let code_cap = target_frames.checked_mul(groups).ok_or_else(|| Error::invalid("code buffer size overflow"))?;

        let mut time = Timing::default();
        let mut codes = Vec::with_capacity(code_cap);
        let mut seen_code0: Vec<usize> = Vec::with_capacity(target_frames);
        let mut talker_logits_out = Vec::new();
        let mut cp_logits_out = Vec::new();

        let t_prefill = Instant::now();
        for p in 0..prefill_len {
            let emb = &prompt_embeds[p * d..(p + 1) * d];
            self.talker_step(p, emb, p + 1 == prefill_len, &mut time)?;
        }
        let prefill_ms = ms(t_prefill);

        let mut talker_ms = 0.0f64;
        let mut cp_ms = 0.0f64;
        let t_decode = Instant::now();
        let mut tmp_emb = vec![0.0f32; d];
        let mut past_hidden_copy = vec![0.0f32; d];
        let mut next_talker_in = vec![0.0f32; d];

        let mut frame = 0usize;
        while frame < target_frames {
            if record_logits {
                talker_logits_out.extend_from_slice(&self.t_logits);
            }
            let code0 = if let Some(tc) = teacher_codes {
                usize::from(tc[frame * groups])
            } else {
                select_talker_token(
                    &mut self.t_logits,
                    &seen_code0,
                    repetition_penalty,
                    self.cfg.suppress_start,
                    self.cfg.codec_eos_id,
                    frame < min_frames,
                )
            };
            if teacher_codes.is_none() && code0 == self.cfg.codec_eos_id {
                break;
            }
            seen_code0.push(code0);
            codes.push(code0 as u16);

            let t_cp = Instant::now();
            past_hidden_copy.copy_from_slice(&self.t_past_hidden);
            self.mtp_project(&past_hidden_copy);
            self.cp_step(0, None, &mut time)?;

            self.embed_talker(code0, &mut tmp_emb);
            self.next_embed.copy_from_slice(&tmp_emb);
            self.mtp_project(&tmp_emb);
            self.cp_step(1, Some(0), &mut time)?;

            for s in 0..self.cfg.residual_groups() {
                if record_logits {
                    cp_logits_out.extend_from_slice(&self.cp_logits);
                }
                let code_s = if let Some(tc) = teacher_codes {
                    usize::from(tc[frame * groups + 1 + s])
                } else {
                    kernels::argmax(&self.cp_logits)
                };
                codes.push(code_s as u16);
                add_embed_row(
                    &self.embed,
                    self.cfg.talker_vocab + s * self.cfg.cp_vocab + code_s,
                    &mut self.next_embed,
                );
                if s + 1 < self.cfg.residual_groups() {
                    self.embed_cp(s, code_s, &mut tmp_emb);
                    self.mtp_project(&tmp_emb);
                    self.cp_step(s + 2, Some(s + 1), &mut time)?;
                }
            }
            cp_ms += ms(t_cp);

            let trail = if frame < trail_len { &trailing[frame * d..(frame + 1) * d] } else { pad_embed };
            for (dst, &tr) in self.next_embed.iter_mut().zip(trail.iter()) {
                *dst += tr;
            }

            frame += 1;
            if frame < target_frames {
                let t_tk = Instant::now();
                next_talker_in.copy_from_slice(&self.next_embed);
                self.talker_step(prefill_len + frame - 1, &next_talker_in, true, &mut time)?;
                talker_ms += ms(t_tk);
            }
        }
        let decode_ms = ms(t_decode);

        Ok(TtsRun {
            codes,
            frames: frame,
            prefill_tokens: prefill_len,
            prefill_ms,
            decode_ms,
            talker_ms,
            cp_ms,
            npu_fw_ms: time.device,
            npu_rt_ms: time.runtime,
            talker_logits: talker_logits_out,
            cp_logits: cp_logits_out,
        })
    }
}

fn check_slice_len(kind: &str, graph: usize, got: usize, expected: usize) -> Result<()> {
    if got < expected {
        return Err(Error::invalid(format!("graph[{graph}] {kind} buffer has {got} floats, expected {expected}")));
    }
    Ok(())
}

fn run_linear_norm(
    backend: &mut Backend,
    graph: usize,
    x: &[f32],
    scale: &[f32],
    out: &mut [f32],
    time: &mut Timing,
) -> Result<()> {
    let start = Instant::now();
    let r = if let Some(dst) = backend.direct_input_f32_mut(graph) {
        check_slice_len("direct input", graph, dst.len(), x.len())?;
        let gain = kernels::normalize(x, scale, &mut dst[..x.len()]);
        let r = backend.submit_direct(graph)?;
        let y = backend.direct_output_f32(graph).ok_or_else(|| Error::runtime("missing direct output"))?;
        check_slice_len("direct output", graph, y.len(), out.len())?;
        let out_len = out.len();
        for (o, &v) in out.iter_mut().zip(&y[..out_len]) {
            *o = v * gain;
        }
        r
    } else {
        let gain = Cell::new(1.0f32);
        let in_ok = Cell::new(true);
        let out_ok = Cell::new(true);
        let (r, ()) = backend.run_f32_with(
            graph,
            |dst| {
                if dst.len() < x.len() {
                    in_ok.set(false);
                } else {
                    gain.set(kernels::normalize(x, scale, &mut dst[..x.len()]));
                }
            },
            |y| {
                if y.len() < out.len() {
                    out_ok.set(false);
                } else {
                    let g = gain.get();
                    let out_len = out.len();
                    for (o, &v) in out.iter_mut().zip(&y[..out_len]) {
                        *o = v * g;
                    }
                }
            },
        )?;
        if !in_ok.get() || !out_ok.get() {
            return Err(Error::invalid(format!("graph[{graph}] staged buffer length mismatch")));
        }
        r
    };
    time.runtime += ms(start);
    time.device += f64::from(r.inf_time) / 1000.0;
    Ok(())
}

fn run_ffn_graph(backend: &mut Backend, graph: usize, x: &[f32], out: &mut [f32], time: &mut Timing) -> Result<()> {
    let start = Instant::now();
    let r = if let Some(dst) = backend.direct_input_f32_mut(graph) {
        check_slice_len("direct ffn input", graph, dst.len(), x.len())?;
        dst[..x.len()].copy_from_slice(x);
        let r = backend.submit_direct(graph)?;
        let y = backend.direct_output_f32(graph).ok_or_else(|| Error::runtime("missing direct output"))?;
        check_slice_len("direct ffn output", graph, y.len(), out.len())?;
        out.copy_from_slice(&y[..out.len()]);
        r
    } else {
        let in_ok = Cell::new(true);
        let out_ok = Cell::new(true);
        let (r, ()) = backend.run_f32_with(
            graph,
            |dst| {
                if dst.len() < x.len() {
                    in_ok.set(false);
                } else {
                    dst[..x.len()].copy_from_slice(x);
                }
            },
            |y| {
                if y.len() < out.len() {
                    out_ok.set(false);
                } else {
                    out.copy_from_slice(&y[..out.len()]);
                }
            },
        )?;
        if !in_ok.get() || !out_ok.get() {
            return Err(Error::invalid(format!("graph[{graph}] staged ffn buffer length mismatch")));
        }
        r
    };
    time.runtime += ms(start);
    time.device += f64::from(r.inf_time) / 1000.0;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_mega_graph(
    backend: &mut Backend,
    graph: usize,
    attn: &[f32],
    hidden: &mut [f32],
    scratch: &mut [f32],
    qkv_out: &mut [f32],
    final_out: &mut [f32],
    qw: usize,
    d: usize,
    n: usize,
    is_last: bool,
    time: &mut Timing,
) -> Result<()> {
    let need_in = qw + d;
    let need_out = if is_last { d } else { n + d };
    let start = Instant::now();
    let r = if let Some(dst) = backend.direct_input_f32_mut(graph) {
        check_slice_len("direct mega input", graph, dst.len(), need_in)?;
        dst[..qw].copy_from_slice(&attn[..qw]);
        dst[qw..need_in].copy_from_slice(&hidden[..d]);
        let r = backend.submit_direct(graph)?;
        let y = backend.direct_output_f32(graph).ok_or_else(|| Error::runtime("missing direct output"))?;
        check_slice_len("direct mega output", graph, y.len(), need_out)?;
        if is_last {
            final_out[..d].copy_from_slice(&y[..d]);
        } else {
            qkv_out[..n].copy_from_slice(&y[..n]);
            hidden[..d].copy_from_slice(&y[n..n + d]);
        }
        r
    } else {
        let hidden_in: &[f32] = hidden;
        let in_ok = Cell::new(true);
        let out_ok = Cell::new(true);
        let (r, ()) = backend.run_f32_with(
            graph,
            |dst| {
                if dst.len() < need_in {
                    in_ok.set(false);
                } else {
                    dst[..qw].copy_from_slice(&attn[..qw]);
                    dst[qw..need_in].copy_from_slice(&hidden_in[..d]);
                }
            },
            |y| {
                if y.len() < need_out {
                    out_ok.set(false);
                } else if is_last {
                    final_out[..d].copy_from_slice(&y[..d]);
                } else {
                    qkv_out[..n].copy_from_slice(&y[..n]);
                    scratch[..d].copy_from_slice(&y[n..n + d]);
                }
            },
        )?;
        if !in_ok.get() || !out_ok.get() {
            return Err(Error::invalid(format!("graph[{graph}] staged mega buffer length mismatch")));
        }
        if !is_last {
            hidden[..d].copy_from_slice(&scratch[..d]);
        }
        r
    };
    time.runtime += ms(start);
    time.device += f64::from(r.inf_time) / 1000.0;
    Ok(())
}

fn add_embed_row(embed: &Table16, row_idx: usize, acc: &mut [f32]) {
    let row = embed.row(row_idx);
    for (o, &b) in acc.iter_mut().zip(row.iter()) {
        *o += kernels::bf16(b);
    }
}

/// Apply Hugging Face repetition penalty and Qwen3-TTS control-token suppression, returning argmax.
pub fn select_talker_token(
    logits: &mut [f32],
    seen: &[usize],
    repetition_penalty: f32,
    suppress_start: usize,
    eos_id: usize,
    suppress_eos: bool,
) -> usize {
    if (repetition_penalty - 1.0).abs() > 1e-6 {
        let mut applied = vec![false; logits.len()];
        for &tok in seen {
            if tok < logits.len() && !applied[tok] {
                applied[tok] = true;
                if logits[tok] < 0.0 {
                    logits[tok] *= repetition_penalty;
                } else {
                    logits[tok] /= repetition_penalty;
                }
            }
        }
    }
    for (i, slot) in logits.iter_mut().enumerate().skip(suppress_start) {
        if i != eos_id || suppress_eos {
            *slot = f32::NEG_INFINITY;
        }
    }
    if suppress_eos && eos_id < logits.len() {
        logits[eos_id] = f32::NEG_INFINITY;
    }
    kernels::argmax(logits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_dxnn::write_dxnn;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("dx_tts_test_{tag}_{}_{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    pub(super) struct MockSession {
        specs: Vec<(usize, usize)>,
        inputs: Vec<Vec<f32>>,
        outputs: Vec<Vec<f32>>,
        direct: bool,
        async_reap: bool,
        calls: usize,
        fail_after: Option<usize>,
        in_flight: bool,
    }

    impl MockSession {
        fn new(manifest: &[GraphEntry], direct: bool, fail_after: Option<usize>) -> Self {
            let specs: Vec<(usize, usize)> = manifest.iter().map(|g| (g.in_dim, g.out_dim)).collect();
            let inputs = specs.iter().map(|&(i, _)| vec![0.0; i]).collect();
            let outputs = specs.iter().map(|&(_, o)| vec![0.0; o]).collect();
            Self { specs, inputs, outputs, direct, async_reap: false, calls: 0, fail_after, in_flight: false }
        }

        pub(super) fn set_async_reap(&mut self, enabled: bool) {
            self.async_reap = enabled;
        }

        pub(super) fn residency(&self) -> Residency {
            Residency {
                graphs: self.specs.len(),
                device_bytes: 65536,
                dma_buffers: 0,
                pinned_buffers: 0,
                mapped_bytes: 65536,
                spin_us: 2000,
                batch_capacity: 0,
            }
        }

        fn eval(&mut self, graph: usize) -> Result<Response> {
            if self.in_flight {
                return Err(Error::runtime("previous request incomplete"));
            }
            if self.fail_after.is_some_and(|n| self.calls >= n) {
                self.in_flight = true;
                return Err(Error::runtime("mock EXEC_WAIT timeout"));
            }
            self.calls += 1;
            let (in_d, out_d) = self.specs[graph];
            let inp = &self.inputs[graph];
            let out = &mut self.outputs[graph];
            let sum: f32 = inp.iter().take(in_d).copied().sum();
            for (j, slot) in out.iter_mut().take(out_d).enumerate() {
                *slot = ((j as f32 + 1.0) * 0.01) + (sum * 0.001) + ((graph as f32) * 0.0001);
            }
            Ok(Response { status: 0, inf_time: 100, ..Response::default() })
        }

        pub(super) fn direct_input_f32_mut(&mut self, graph: usize) -> Option<&mut [f32]> {
            if !self.direct || self.in_flight {
                return None;
            }
            Some(&mut self.inputs[graph])
        }

        pub(super) fn submit_direct(&mut self, graph: usize) -> Result<Response> {
            self.eval(graph)
        }

        pub(super) fn direct_output_f32(&self, graph: usize) -> Option<&[f32]> {
            if !self.direct || self.in_flight {
                return None;
            }
            Some(&self.outputs[graph])
        }

        pub(super) fn run_f32_with<R>(
            &mut self,
            graph: usize,
            fill: impl FnOnce(&mut [f32]),
            read: impl FnOnce(&[f32]) -> R,
        ) -> Result<(Response, R)> {
            if self.in_flight {
                return Err(Error::runtime("previous request incomplete"));
            }
            fill(&mut self.inputs[graph]);
            let r = self.eval(graph)?;
            let ret = read(&self.outputs[graph]);
            Ok((r, ret))
        }
    }

    fn write_f32(path: &Path, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    }

    fn write_bf16(path: &Path, rows: usize, cols: usize) {
        let mut bytes = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r + c) % 17) as f32 - 8.0) * 0.05;
                let bits = (v.to_bits() >> 16) as u16;
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        std::fs::write(path, bytes).unwrap();
    }

    fn build_synthetic_pack(
        dir: &Path,
        talker_dim: usize,
        cp_dim: usize,
        mega: bool,
        first_cmd_bytes: u32,
    ) -> TtsConfig {
        let pack = dir.join("pack");
        let graphs = dir.join("graphs");
        std::fs::create_dir_all(&pack).unwrap();
        std::fs::create_dir_all(&graphs).unwrap();

        let cfg_json = format!(
            r#"{{
            "talker_layers": 2, "talker_dim": {talker_dim}, "talker_ffn": 32,
            "talker_heads": 2, "talker_kv": 1, "talker_hd": 8, "talker_vocab": 24,
            "cp_layers": 1, "cp_dim": {cp_dim}, "cp_ffn": 32,
            "cp_heads": 2, "cp_kv": 1, "cp_hd": 8, "cp_vocab": 16,
            "num_code_groups": 4, "rope_theta": 1000000.0, "rms_norm_eps": 1e-06,
            "codec_eos_id": 20, "suppress_start": 16
        }}"#
        );
        std::fs::write(pack.join("tts.json"), &cfg_json).unwrap();
        let cfg = TtsConfig::parse(&cfg_json).unwrap();
        let (tq, _, tn) = cfg.talker_qkv_dims().unwrap();
        let (cq, _, cn) = cfg.cp_qkv_dims().unwrap();

        let mut entries: Vec<(String, &str, usize, usize)> = Vec::new();
        if mega {
            entries.push(("t00_qkv".into(), "linear", cfg.talker_dim, tn));
            for l in 0..cfg.talker_layers {
                let out = if l + 1 == cfg.talker_layers { cfg.talker_dim } else { tn + cfg.talker_dim };
                entries.push((format!("t{l:02}_mega"), "mega", tq + cfg.talker_dim, out));
            }
            entries.push(("t_head".into(), "linear", cfg.talker_dim, cfg.talker_vocab));
            entries.push(("cp0_qkv".into(), "linear", cfg.cp_dim, cn));
            for l in 0..cfg.cp_layers {
                let out = if l + 1 == cfg.cp_layers { cfg.cp_dim } else { cn + cfg.cp_dim };
                entries.push((format!("cp{l}_mega"), "mega", cq + cfg.cp_dim, out));
            }
            for s in 0..cfg.residual_groups() {
                entries.push((format!("cp_head_{s:02}"), "linear", cfg.cp_dim, cfg.cp_vocab));
            }
        } else {
            for l in 0..cfg.talker_layers {
                entries.push((format!("t{l:02}_qkv"), "linear", cfg.talker_dim, tn));
                entries.push((format!("t{l:02}_o"), "linear", tq, cfg.talker_dim));
                entries.push((format!("t{l:02}_ffn"), "ffn2", cfg.talker_dim, cfg.talker_dim));
            }
            entries.push(("t_head".into(), "linear", cfg.talker_dim, cfg.talker_vocab));
            for l in 0..cfg.cp_layers {
                entries.push((format!("cp{l}_qkv"), "linear", cfg.cp_dim, cn));
                entries.push((format!("cp{l}_o"), "linear", cq, cfg.cp_dim));
                entries.push((format!("cp{l}_ffn"), "ffn2", cfg.cp_dim, cfg.cp_dim));
            }
            for s in 0..cfg.residual_groups() {
                entries.push((format!("cp_head_{s:02}"), "linear", cfg.cp_dim, cfg.cp_vocab));
            }
        }

        let mut manifest_txt = String::new();
        let mut scales = Vec::new();
        for (i, (nm, kind, in_d, out_d)) in entries.iter().enumerate() {
            manifest_txt.push_str(&format!("{nm} {kind} {in_d} {out_d}\n"));
            if *kind == "linear" {
                scales.extend(std::iter::repeat_n(1.0f32, *in_d));
            }
            let cmd_bytes = if i == 0 { first_cmd_bytes } else { 960 };
            write_dxnn(&graphs.join(format!("{nm}.dxnn")), 1, *in_d, *out_d, &[0u8; 64], cmd_bytes);
        }
        std::fs::write(pack.join("graphs.txt"), manifest_txt).unwrap();
        write_f32(&pack.join("scales.f32"), &scales);

        let mut host = Vec::new();
        for _ in 0..cfg.talker_layers {
            host.extend(std::iter::repeat_n(1.0f32, cfg.talker_dim));
            host.extend(std::iter::repeat_n(1.0f32, cfg.talker_dim));
            host.extend(std::iter::repeat_n(1.0f32, cfg.talker_hd));
            host.extend(std::iter::repeat_n(1.0f32, cfg.talker_hd));
        }
        host.extend(std::iter::repeat_n(1.0f32, cfg.talker_dim));
        for _ in 0..cfg.cp_layers {
            host.extend(std::iter::repeat_n(1.0f32, cfg.cp_dim));
            host.extend(std::iter::repeat_n(1.0f32, cfg.cp_dim));
            host.extend(std::iter::repeat_n(1.0f32, cfg.cp_hd));
            host.extend(std::iter::repeat_n(1.0f32, cfg.cp_hd));
        }
        host.extend(std::iter::repeat_n(1.0f32, cfg.cp_dim));
        if cfg.cp_dim != cfg.talker_dim {
            host.extend(std::iter::repeat_n(0.05f32, cfg.cp_dim * cfg.talker_dim));
            host.extend(std::iter::repeat_n(0.01f32, cfg.cp_dim));
        }
        write_f32(&pack.join("host.f32"), &host);
        write_bf16(&pack.join("embed.bf16"), cfg.embed_rows().unwrap(), cfg.talker_dim);
        cfg
    }

    #[test]
    fn parses_qwen3_tts_config_and_graph_counts() {
        let sample = r#"{
            "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "talker_layers": 28, "talker_dim": 2048, "talker_ffn": 6144,
            "talker_heads": 16, "talker_kv": 8, "talker_hd": 128, "talker_vocab": 3072,
            "cp_layers": 5, "cp_dim": 1024, "cp_ffn": 3072,
            "cp_heads": 16, "cp_kv": 8, "cp_hd": 128, "cp_vocab": 2048,
            "num_code_groups": 16, "rope_theta": 1000000.0, "rms_norm_eps": 1e-06,
            "codec_eos_id": 2150, "suppress_start": 2048
        }"#;
        let cfg = TtsConfig::parse(sample).unwrap();
        assert_eq!(cfg.talker_layers, 28);
        assert_eq!(cfg.cp_layers, 5);
        assert_eq!(cfg.residual_groups(), 15);
        assert_eq!(cfg.expected_graphs(), 115);
        assert_eq!(cfg.expected_mega_graphs(), 51);
    }

    #[test]
    fn config_rejects_zero_or_odd_head_dim_and_invalid_scalars() {
        let base = r#"{
            "talker_layers": 2, "talker_dim": 16, "talker_ffn": 32,
            "talker_heads": 2, "talker_kv": 1, "talker_hd": 8, "talker_vocab": 24,
            "cp_layers": 1, "cp_dim": 16, "cp_ffn": 32,
            "cp_heads": 2, "cp_kv": 1, "cp_hd": 8, "cp_vocab": 16,
            "num_code_groups": 4, "rope_theta": 1000000.0, "rms_norm_eps": 1e-06,
            "codec_eos_id": 20, "suppress_start": 16
        }"#;
        assert!(TtsConfig::parse(base).is_ok());
        assert!(TtsConfig::parse(&base.replace("\"talker_hd\": 8", "\"talker_hd\": 0")).is_err());
        assert!(TtsConfig::parse(&base.replace("\"cp_hd\": 8", "\"cp_hd\": 3")).is_err());
        assert!(TtsConfig::parse(&base.replace("\"talker_layers\": 2", "\"talker_layers\": 0")).is_err());
        assert!(TtsConfig::parse(&base.replace("\"rope_theta\": 1000000.0", "\"rope_theta\": 0.0")).is_err());
        assert!(TtsConfig::parse(&base.replace("\"rms_norm_eps\": 1e-06", "\"rms_norm_eps\": -1e-06")).is_err());
    }

    #[test]
    fn plan_enforces_fast_submission_residency_budget_and_dxnn_bindings() {
        let ok_dir = temp_dir("plan_ok");
        build_synthetic_pack(&ok_dir, 32, 16, true, 960);

        // Rejects legacy Combined / Split modes.
        assert!(plan(&ok_dir.join("pack"), &ok_dir.join("graphs"), Submission::Combined).is_err());
        assert!(plan(&ok_dir.join("pack"), &ok_dir.join("graphs"), Submission::Split).is_err());

        // Accepts Fast and Automatic (resolved to Fast).
        let p = plan(&ok_dir.join("pack"), &ok_dir.join("graphs"), Submission::Fast).unwrap();
        assert!(p.mega);
        assert_eq!(p.graph_count, 9);
        assert_eq!(p.device_limit, RESIDENT_LIMIT);
        assert!(p.device_bytes < RESIDENT_LIMIT);

        // Rejects oversized graph set exceeding RESIDENT_LIMIT, reporting both values.
        let big_dir = temp_dir("plan_big");
        let page = dx_uapi::PAGE;
        let big_cmd = ((RESIDENT_LIMIT - 2 * page) / 960 * 960) as u32;
        build_synthetic_pack(&big_dir, 32, 16, true, big_cmd);
        let err = plan(&big_dir.join("pack"), &big_dir.join("graphs"), Submission::Fast).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(&RESIDENT_LIMIT.to_string()), "error should cite budget: {msg}");

        // Rejects compiled DXNN whose logical dimensions disagree with graphs.txt (both plan and open).
        let bad_dim = temp_dir("plan_baddim");
        build_synthetic_pack(&bad_dim, 32, 16, true, 960);
        write_dxnn(&bad_dim.join("graphs/t_head.dxnn"), 1, 32, 16, &[0u8; 64], 960);
        let err = plan(&bad_dim.join("pack"), &bad_dim.join("graphs"), Submission::Fast).unwrap_err();
        assert!(err.to_string().contains("DXNN output"), "unexpected error: {err}");

        // Rejects non-FP32 or blocked DXNN tensor contract before load.
        let mut fake_model = dx_rt::inspect(&ok_dir.join("graphs/t_head.dxnn")).unwrap();
        fake_model.inputs[0].dtype = DType::U8;
        let m_entries = read_manifest(&ok_dir.join("pack/graphs.txt")).unwrap();
        let mut models = SessionPlan::open(
            &m_entries.iter().map(|g| ok_dir.join("graphs").join(format!("{}.dxnn", g.name))).collect::<Vec<_>>(),
        )
        .unwrap()
        .models()
        .to_vec();
        models[3] = fake_model;
        let err_dt = validate_compiled_models(&m_entries, &models).unwrap_err();
        assert!(err_dt.to_string().contains("FLOAT32"), "unexpected dtype error: {err_dt}");
        models[3].inputs[0].dtype = DType::F32;
        models[3].inputs[0].blocked = true;
        assert!(validate_compiled_models(&m_entries, &models).is_err());

        // TtsDecoder::open rejects legacy modes, oversized residency, and dim mismatches before device load.
        let opts_legacy = TtsOptions {
            max_ctx: 64,
            submission: Submission::Combined,
            spin_us: dx_rt::DEFAULT_SPIN_US,
            fast_math: false,
            async_reap: false,
        };
        assert!(TtsDecoder::open(&ok_dir.join("pack"), &ok_dir.join("graphs"), opts_legacy).is_err());
        let opts_fast = TtsOptions { submission: Submission::Fast, ..opts_legacy };
        assert!(TtsDecoder::open(&big_dir.join("pack"), &big_dir.join("graphs"), opts_fast).is_err());
        assert!(TtsDecoder::open(&bad_dim.join("pack"), &bad_dim.join("graphs"), opts_fast).is_err());

        let _ = std::fs::remove_dir_all(&ok_dir);
        let _ = std::fs::remove_dir_all(&big_dir);
        let _ = std::fs::remove_dir_all(&bad_dim);
    }

    #[test]
    fn decoder_runs_1_7b_and_0_6b_across_mega_and_plain_direct_and_staged_io() {
        for &(label, t_dim, cp_dim, mega) in &[
            ("1_7b_mega", 32, 16, true),
            ("1_7b_plain", 32, 16, false),
            ("0_6b_mega", 16, 16, true),
            ("0_6b_plain", 16, 16, false),
        ] {
            let dir = temp_dir(label);
            let cfg = build_synthetic_pack(&dir, t_dim, cp_dim, mega, 960);
            let opts = TtsOptions {
                max_ctx: 64,
                submission: Submission::Fast,
                spin_us: dx_rt::DEFAULT_SPIN_US,
                fast_math: false,
                async_reap: false,
            };

            let mut dec_direct = TtsDecoder::open_with_loader(&dir.join("pack"), &dir.join("graphs"), opts, |_, m| {
                Ok(Backend::Mock(MockSession::new(m, true, None)))
            })
            .unwrap();
            let mut dec_staged = TtsDecoder::open_with_loader(&dir.join("pack"), &dir.join("graphs"), opts, |_, m| {
                Ok(Backend::Mock(MockSession::new(m, false, None)))
            })
            .unwrap();
            dec_direct.set_async_reap(true);

            let prompt = vec![0.25f32; 3 * t_dim];
            let trailing = vec![0.1f32; 2 * t_dim];
            let pad = vec![0.05f32; t_dim];

            // Overflow check on max_frames = usize::MAX does not wrap or panic.
            assert!(dec_direct.run(&prompt, &trailing, &pad, usize::MAX, 0, 1.05, None, false).is_err());

            // Greedy run with min_frames=3: direct DMA and staged fallback match bit-for-bit.
            let r_dir = dec_direct.run(&prompt, &trailing, &pad, 3, 3, 1.05, None, true).unwrap();
            let r_stg = dec_staged.run(&prompt, &trailing, &pad, 3, 3, 1.05, None, true).unwrap();
            assert_eq!(r_dir.frames, 3);
            // With min_frames=1, monotonically increasing mock logits select codec_eos_id on frame 1.
            let r_eos = dec_direct.run(&prompt, &trailing, &pad, 3, 1, 1.05, None, false).unwrap();
            assert_eq!(r_eos.frames, 1);
            assert_eq!(r_dir.codes, r_stg.codes);
            assert_eq!(r_dir.talker_logits, r_stg.talker_logits);
            assert_eq!(r_dir.cp_logits, r_stg.cp_logits);
            assert_eq!(r_dir.codes.len(), 3 * cfg.num_code_groups);

            // Teacher-forced trace capture validates code bounds and produces exact frame count.
            let tf_codes: Vec<u16> = vec![1, 2, 3, 4, 5, 6, 7, 8];
            let r_tf = dec_direct.run(&prompt, &trailing, &pad, 10, 0, 1.05, Some(&tf_codes), true).unwrap();
            assert_eq!(r_tf.frames, 2);
            assert_eq!(r_tf.codes, tf_codes);
            assert_eq!(r_tf.talker_logits.len(), 2 * cfg.talker_vocab);
            assert_eq!(r_tf.cp_logits.len(), 2 * cfg.residual_groups() * cfg.cp_vocab);

            // Out-of-range teacher code is rejected cleanly.
            let bad_tf: Vec<u16> = vec![cfg.talker_vocab as u16, 0, 0, 0];
            assert!(dec_direct.run(&prompt, &trailing, &pad, 10, 0, 1.05, Some(&bad_tf), false).is_err());

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn failed_wait_aborts_run_and_blocks_reuse() {
        let dir = temp_dir("fail_wait");
        let _cfg = build_synthetic_pack(&dir, 32, 16, true, 960);
        let opts =
            TtsOptions { max_ctx: 64, submission: Submission::Fast, spin_us: 1000, fast_math: false, async_reap: true };
        let mut dec = TtsDecoder::open_with_loader(&dir.join("pack"), &dir.join("graphs"), opts, |_, m| {
            Ok(Backend::Mock(MockSession::new(m, true, Some(2))))
        })
        .unwrap();
        let prompt = vec![0.25f32; 2 * 32];
        let trailing = vec![0.1f32; 32];
        let pad = vec![0.05f32; 32];
        // First call fails mid-prefill when mock EXEC_WAIT times out.
        assert!(dec.run(&prompt, &trailing, &pad, 2, 0, 1.05, None, false).is_err());
        // Subsequent reuse is refused while in-flight state remains set.
        assert!(dec.run(&prompt, &trailing, &pad, 2, 0, 1.05, None, false).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn select_talker_token_enforces_suppress_and_penalty() {
        let mut logits = vec![0.0f32; 3072];
        logits[100] = 5.0;
        logits[200] = 4.9;
        logits[2150] = 10.0;
        logits[2500] = 20.0;

        let pick = select_talker_token(&mut logits, &[100], 1.05, 2048, 2150, true);
        assert_eq!(pick, 200);
        assert!(logits[2500].is_infinite() && logits[2500].is_sign_negative());
        assert!(logits[2150].is_infinite() && logits[2150].is_sign_negative());

        let mut logits2 = vec![0.0f32; 3072];
        logits2[100] = 5.0;
        logits2[2150] = 6.0;
        logits2[2999] = 99.0;
        let pick2 = select_talker_token(&mut logits2, &[], 1.05, 2048, 2150, false);
        assert_eq!(pick2, 2150);
    }

    #[test]
    fn repetition_penalty_amplifies_negative_logits_once_per_token() {
        let mut logits = vec![-10.0f32; 2050];
        logits[5] = -2.0;
        logits[6] = -2.05;
        let pick = select_talker_token(&mut logits, &[5, 5, 5], 1.05, 2048, 2049, true);
        assert_eq!(pick, 6);
        assert!((logits[5] - (-2.10)).abs() < 1e-5);
    }

    #[test]
    fn validate_manifest_checks_both_layouts_and_dimensions() {
        let sample = r#"{
            "talker_layers": 28, "talker_dim": 2048, "talker_ffn": 6144,
            "talker_heads": 16, "talker_kv": 8, "talker_hd": 128, "talker_vocab": 3072,
            "cp_layers": 5, "cp_dim": 1024, "cp_ffn": 3072,
            "cp_heads": 16, "cp_kv": 8, "cp_hd": 128, "cp_vocab": 2048,
            "num_code_groups": 16, "rope_theta": 1000000.0, "rms_norm_eps": 1e-06,
            "codec_eos_id": 2150, "suppress_start": 2048
        }"#;
        let cfg = TtsConfig::parse(sample).unwrap();
        let mut plain = Vec::new();
        for l in 0..28 {
            plain.push(GraphEntry { name: format!("t{l}_qkv"), kind: GraphKind::Linear, in_dim: 2048, out_dim: 4096 });
            plain.push(GraphEntry { name: format!("t{l}_o"), kind: GraphKind::Linear, in_dim: 2048, out_dim: 2048 });
            plain.push(GraphEntry { name: format!("t{l}_ffn"), kind: GraphKind::Ffn2, in_dim: 2048, out_dim: 2048 });
        }
        plain.push(GraphEntry { name: "t_head".into(), kind: GraphKind::Linear, in_dim: 2048, out_dim: 3072 });
        for l in 0..5 {
            plain.push(GraphEntry { name: format!("cp{l}_qkv"), kind: GraphKind::Linear, in_dim: 1024, out_dim: 4096 });
            plain.push(GraphEntry { name: format!("cp{l}_o"), kind: GraphKind::Linear, in_dim: 2048, out_dim: 1024 });
            plain.push(GraphEntry { name: format!("cp{l}_ffn"), kind: GraphKind::Ffn2, in_dim: 1024, out_dim: 1024 });
        }
        for s in 0..15 {
            plain.push(GraphEntry { name: format!("cp_h{s}"), kind: GraphKind::Linear, in_dim: 1024, out_dim: 2048 });
        }
        assert!(!validate_manifest(&cfg, &plain).unwrap());

        let mut mega = vec![GraphEntry { name: "t0_qkv".into(), kind: GraphKind::Linear, in_dim: 2048, out_dim: 4096 }];
        for l in 0..28 {
            let out_dim = if l == 27 { 2048 } else { 6144 };
            mega.push(GraphEntry { name: format!("t{l}_mega"), kind: GraphKind::Mega, in_dim: 4096, out_dim });
        }
        mega.push(GraphEntry { name: "t_head".into(), kind: GraphKind::Linear, in_dim: 2048, out_dim: 3072 });
        mega.push(GraphEntry { name: "cp0_qkv".into(), kind: GraphKind::Linear, in_dim: 1024, out_dim: 4096 });
        for l in 0..5 {
            let out_dim = if l == 4 { 1024 } else { 5120 };
            mega.push(GraphEntry { name: format!("cp{l}_mega"), kind: GraphKind::Mega, in_dim: 3072, out_dim });
        }
        for s in 0..15 {
            mega.push(GraphEntry { name: format!("cp_h{s}"), kind: GraphKind::Linear, in_dim: 1024, out_dim: 2048 });
        }
        assert!(validate_manifest(&cfg, &mega).unwrap());
        mega[1].out_dim = 1234;
        assert!(validate_manifest(&cfg, &mega).is_err());
        mega.pop();
        assert!(validate_manifest(&cfg, &mega).is_err());
    }
}
