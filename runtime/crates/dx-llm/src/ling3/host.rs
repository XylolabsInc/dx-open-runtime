// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! A host stand-in for the NPU: the whole Ling-3.0 model on the CPU from the publisher's
//! safetensors checkpoint, for parity runs of [`Runner`](super::runner::Runner).
//!
//! Matrices stay in the checkpoint's BF16 and multiply in FP32 (`q_b` with `W_UK` folded in is
//! FP32). [`load`] reads `config.json`, `model.safetensors.index.json` (or one
//! `model.safetensors`) and every tensor once.

use super::runner::{HostLayer, HostMixer, HostRouter, HostWeights, Ling3Npu, Proj};
use super::{Config, Mixer, kda, mla, route};
use crate::host_simd::{dot_bf16_fast, dot_f32_fast};
use crate::{Error, Result};
use rayon::ThreadPool;
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

fn io(path: &Path) -> impl Fn(std::io::Error) -> Error + '_ {
    move |e| Error::system(&path.display().to_string(), &e)
}

/// One tensor's place in a safetensors file.
#[derive(Clone, Debug)]
struct Entry {
    file: PathBuf,
    offset: u64,
    bytes: u64,
    dtype: String,
    shape: Vec<usize>,
}

/// The tensors of a safetensors checkpoint folder.
#[derive(Debug)]
pub struct Checkpoint {
    root: PathBuf,
    entries: HashMap<String, Entry>,
}

impl Checkpoint {
    pub fn open(root: &Path) -> Result<Self> {
        let index = root.join("model.safetensors.index.json");
        let files: Vec<String> = if index.exists() {
            let text = std::fs::read_to_string(&index).map_err(io(&index))?;
            let v: Value =
                serde_json::from_str(&text).map_err(|e| Error::invalid(format!("{}: {e}", index.display())))?;
            let map = v["weight_map"].as_object().ok_or_else(|| Error::invalid("index has no weight_map"))?;
            let mut f: Vec<String> = map
                .values()
                .map(|x| {
                    x.as_str()
                        .map(String::from)
                        .ok_or_else(|| Error::invalid("index weight_map value must be a string"))
                })
                .collect::<Result<_>>()?;
            f.sort();
            f.dedup();
            f
        } else {
            vec!["model.safetensors".into()]
        };
        let mut entries = HashMap::new();
        for name in files {
            let path = root.join(&name);
            let mut f = File::open(&path).map_err(io(&path))?;
            let file_len = f.metadata().map_err(io(&path))?.len();
            let mut len = [0u8; 8];
            f.read_exact(&mut len).map_err(io(&path))?;
            let n = u64::from_le_bytes(len);
            if n > 1 << 30 {
                return Err(Error::invalid(format!("{}: header of {n} bytes", path.display())));
            }
            let data_base = 8 + n;
            if data_base > file_len {
                return Err(Error::invalid(format!(
                    "{}: header of {n} bytes exceeds file length {file_len}",
                    path.display()
                )));
            }
            let mut head = vec![0u8; n as usize];
            f.read_exact(&mut head).map_err(io(&path))?;
            let v: Value =
                serde_json::from_slice(&head).map_err(|e| Error::invalid(format!("{}: {e}", path.display())))?;
            let obj = v
                .as_object()
                .ok_or_else(|| Error::invalid(format!("{}: header is not a JSON object", path.display())))?;
            for (k, t) in obj.iter().filter(|(k, _)| *k != "__metadata__") {
                let off = t["data_offsets"].as_array().and_then(|o| {
                    let [start, end] = o.as_slice() else { return None };
                    Some((start.as_u64()?, end.as_u64()?))
                });
                let shape = t["shape"].as_array().and_then(|s| {
                    s.iter().map(|d| d.as_u64().and_then(|v| usize::try_from(v).ok())).collect::<Option<Vec<_>>>()
                });
                let (Some((a, b)), Some(shape), Some(dtype)) = (off, shape, t["dtype"].as_str()) else {
                    return Err(Error::invalid(format!("{}: bad entry {k}", path.display())));
                };
                let Some(bytes) = b.checked_sub(a) else {
                    return Err(Error::invalid(format!("{}: bad data_offsets for {k}", path.display())));
                };
                if b > file_len - data_base {
                    return Err(Error::invalid(format!("{}: entry {k} exceeds file length", path.display())));
                }
                let e = Entry { file: path.clone(), offset: data_base + a, bytes, dtype: dtype.into(), shape };
                entries.insert(k.clone(), e);
            }
        }
        Ok(Self { root: root.to_path_buf(), entries })
    }

    pub fn config(&self) -> Result<Config> {
        Config::load(&self.root)
    }

    fn raw(&self, name: &str) -> Result<(&Entry, Vec<u8>)> {
        let e = self.entries.get(name).ok_or_else(|| Error::invalid(format!("checkpoint has no {name}")))?;
        let width = match e.dtype.as_str() {
            "BF16" => 2usize,
            "F32" => 4usize,
            d => return Err(Error::invalid(format!("{name}: dtype {d}"))),
        };
        let expected = e
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .and_then(|n| n.checked_mul(width))
            .ok_or_else(|| Error::invalid(format!("{name}: shape overflow {:?}", e.shape)))?;
        let bytes = usize::try_from(e.bytes)
            .ok()
            .filter(|&len| len == expected)
            .ok_or_else(|| Error::invalid(format!("{name}: {} bytes for {:?}", e.bytes, e.shape)))?;
        let mut f = File::open(&e.file).map_err(io(&e.file))?;
        f.seek(SeekFrom::Start(e.offset)).map_err(io(&e.file))?;
        let mut b = vec![0u8; bytes];
        f.read_exact(&mut b).map_err(io(&e.file))?;
        Ok((e, b))
    }

    /// The tensor's shape.
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.entries.get(name).ok_or_else(|| Error::invalid(format!("checkpoint has no {name}")))?.shape)
    }

    /// A BF16 tensor's bits.
    pub fn bf16(&self, name: &str) -> Result<Vec<u16>> {
        let (e, b) = self.raw(name)?;
        if e.dtype != "BF16" {
            return Err(Error::invalid(format!("{name} is {}, not BF16", e.dtype)));
        }
        Ok(b.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect())
    }

    /// Any BF16 or F32 tensor as FP32.
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let (e, b) = self.raw(name)?;
        Ok(match e.dtype.as_str() {
            "BF16" => b.as_chunks::<2>().0.iter().map(|&c| crate::kernels::bf16(u16::from_le_bytes(c))).collect(),
            _ => b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
        })
    }
}

/// A row-major matrix, BF16 as stored or FP32.
#[derive(Clone, Debug)]
enum Mat {
    Bf16 { cols: usize, w: Vec<u16> },
    F32 { cols: usize, w: Vec<f32> },
}

const ROWS_PER_JOB: usize = 64;

impl Mat {
    fn rows(&self) -> usize {
        match self {
            Self::Bf16 { cols, w } => w.len() / cols,
            Self::F32 { cols, w } => w.len() / cols,
        }
    }

    fn apply(&self, x: &[f32], out: &mut [f32], pool: Option<&ThreadPool>) {
        assert_eq!(out.len(), self.rows(), "matrix rows");
        let job = |(j, o): (usize, &mut [f32])| match self {
            Self::Bf16 { cols, w } => {
                for (r, v) in o.iter_mut().enumerate() {
                    let at = (j * ROWS_PER_JOB + r) * cols;
                    *v = dot_bf16_fast(x, &w[at..at + cols]);
                }
            }
            Self::F32 { cols, w } => {
                for (r, v) in o.iter_mut().enumerate() {
                    let at = (j * ROWS_PER_JOB + r) * cols;
                    *v = dot_f32_fast(x, &w[at..at + cols]);
                }
            }
        };
        match pool {
            Some(p) => p.install(|| out.par_chunks_mut(ROWS_PER_JOB).enumerate().for_each(job)),
            None => out.chunks_mut(ROWS_PER_JOB).enumerate().for_each(job),
        }
    }
}

/// `down(silu(gate x) * up x)`, gate rows then up rows in one matrix.
#[derive(Clone, Debug)]
struct SwiGlu {
    gate_up: Mat,
    down: Mat,
}

impl SwiGlu {
    fn load(ck: &Checkpoint, prefix: &str) -> Result<Self> {
        let (gate, up) = (format!("{prefix}.gate_proj.weight"), format!("{prefix}.up_proj.weight"));
        if ck.shape(&gate)? != ck.shape(&up)? {
            return Err(Error::invalid(format!("{up}: shape differs from the gate projection")));
        }
        matrix_width(ck, &gate)?;
        matrix_width(ck, &format!("{prefix}.down_proj.weight"))?;
        let mut gu = ck.bf16(&format!("{prefix}.gate_proj.weight"))?;
        gu.extend(ck.bf16(&format!("{prefix}.up_proj.weight"))?);
        let cols = ck.shape(&format!("{prefix}.gate_proj.weight"))?[1];
        let down_cols = ck.shape(&format!("{prefix}.down_proj.weight"))?[1];
        Ok(Self {
            gate_up: Mat::Bf16 { cols, w: gu },
            down: Mat::Bf16 { cols: down_cols, w: ck.bf16(&format!("{prefix}.down_proj.weight"))? },
        })
    }

    fn apply(&self, x: &[f32], out: &mut [f32], scratch: &mut Vec<f32>, pool: Option<&ThreadPool>) {
        let rows = self.gate_up.rows();
        scratch.resize(rows, 0.0);
        self.gate_up.apply(x, scratch, pool);
        let (g, u) = scratch.split_at_mut(rows / 2);
        for (gv, &uv) in g.iter_mut().zip(u.iter()) {
            *gv = (*gv / (1.0 + (-*gv).exp())) * uv;
        }
        self.down.apply(g, out, pool);
    }
}

struct NpuLayer {
    /// KDA `q | k | v | f | g | b`, or MLA `q_a | kv_a | g`.
    proj_in: Mat,
    /// MLA `q_b` with `W_UK` folded in.
    mla_q: Option<Mat>,
    out: Mat,
    dense: Option<SwiGlu>,
    shared: Option<SwiGlu>,
    experts: Vec<SwiGlu>,
}

/// Every heavy op on the host CPU, from checkpoint weights.
pub struct HostNpu {
    layers: Vec<NpuLayer>,
    head: Mat,
    pool: Option<ThreadPool>,
    scratch: Vec<f32>,
}

impl std::fmt::Debug for HostNpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostNpu").field("layers", &self.layers.len()).finish_non_exhaustive()
    }
}

impl Ling3Npu for HostNpu {
    fn proj(&mut self, layer: usize, p: Proj, x: &[f32], out: &mut [f32]) -> Result<()> {
        let l = self.layers.get(layer).ok_or_else(|| Error::range("layer out of range"))?;
        let pool = self.pool.as_ref();
        let missing = || Error::invalid(format!("layer {layer} has no {p:?}"));
        match p {
            Proj::KdaIn | Proj::MlaA => l.proj_in.apply(x, out, pool),
            Proj::MlaQ => l.mla_q.as_ref().ok_or_else(missing)?.apply(x, out, pool),
            Proj::Out => l.out.apply(x, out, pool),
            Proj::Dense => l.dense.as_ref().ok_or_else(missing)?.apply(x, out, &mut self.scratch, pool),
            Proj::Shared => l.shared.as_ref().ok_or_else(missing)?.apply(x, out, &mut self.scratch, pool),
        }
        Ok(())
    }

    fn experts(&mut self, layer: usize, ids: &[usize], x: &[f32], out: &mut [f32]) -> Result<()> {
        let l = self.layers.get(layer).ok_or_else(|| Error::range("layer out of range"))?;
        for (&e, o) in ids.iter().zip(out.chunks_exact_mut(x.len())) {
            let ex = l.experts.get(e).ok_or_else(|| Error::range(format!("expert {e} out of range")))?;
            ex.apply(x, o, &mut self.scratch, self.pool.as_ref());
        }
        Ok(())
    }

    fn head(&mut self, x: &[f32], logits: &mut [f32]) -> Result<()> {
        self.head.apply(x, logits, self.pool.as_ref());
        Ok(())
    }
}

/// `q_b` with `W_UK` folded in, FP32: per head `W_UK_h^T q_b_nope_h` (`kv_rank` rows), then the
/// head's rope rows. `q_b` is `[heads * (nope + rope)][q_rank]`, `kv_b` `[heads * (nope + v)][kv_rank]`.
pub fn fold_q_b(s: mla::Shape, q_b: &[f32], kv_b: &[f32]) -> Vec<f32> {
    let (r, qr, nope, rope) = (s.kv_rank, s.q_rank, s.nope, s.rope);
    let mut out = Vec::with_capacity(s.heads * (r + rope) * qr);
    for h in 0..s.heads {
        let qb = &q_b[h * (nope + rope) * qr..(h + 1) * (nope + rope) * qr];
        let uk = &kv_b[h * (nope + s.v_dim) * r..(h * (nope + s.v_dim) + nope) * r];
        for c in 0..r {
            for j in 0..qr {
                let v: f64 = (0..nope).map(|d| f64::from(uk[d * r + c]) * f64::from(qb[d * qr + j])).sum();
                out.push(v as f32);
            }
        }
        out.extend_from_slice(&qb[nope * qr..]);
    }
    out
}

/// The column count of a tensor that must be a non-empty matrix.
fn matrix_width(ck: &Checkpoint, name: &str) -> Result<usize> {
    match *ck.shape(name)? {
        [rows, cols] if rows > 0 && cols > 0 => Ok(cols),
        ref shape => Err(Error::invalid(format!("{name}: a matrix expected, not {shape:?}"))),
    }
}

fn bf16_rows(ck: &Checkpoint, names: &[String]) -> Result<Mat> {
    let cols = matrix_width(ck, &names[0])?;
    let mut w = Vec::new();
    for n in names {
        if matrix_width(ck, n)? != cols {
            return Err(Error::invalid(format!("{n}: width differs from {}", names[0])));
        }
        w.extend(ck.bf16(n)?);
    }
    Ok(Mat::Bf16 { cols, w })
}

/// One layer's host weights: norms, the mixer's small weights (MLA with `W_UK` folded and `W_UV`
/// on the host) and the router.
fn host_layer(ck: &Checkpoint, cfg: &Config, i: usize) -> Result<HostLayer> {
    let (k, m) = (cfg.kda_shape(), cfg.mla_shape());
    let p = format!("model.layers.{i}.");
    let a = format!("{p}attention.");
    let t = |n: &str| format!("{a}{n}.weight");
    let mixer = match cfg.mixer(i) {
        Mixer::Kda => HostMixer::Kda(kda::Weights::new(
            k,
            &ck.f32(&t("q_conv1d"))?,
            &ck.f32(&t("k_conv1d"))?,
            &ck.f32(&t("v_conv1d"))?,
            &ck.f32(&format!("{a}A_log"))?,
            &ck.f32(&format!("{a}dt_bias"))?,
            &ck.f32(&t("o_norm"))?,
        )?),
        Mixer::Mla => HostMixer::Mla(mla::Weights::with_fold(
            m,
            mla::Fold { uk: true, uv: false },
            &ck.f32(&t("q_a_layernorm"))?,
            &ck.f32(&t("kv_a_layernorm"))?,
            &ck.f32(&t("kv_b_proj"))?,
        )?),
    };
    let router = if cfg.is_moe(i) {
        let gate = ck.f32(&format!("{p}mlp.gate.weight"))?;
        let r = route::Router::new(cfg.route_shape(), &ck.f32(&format!("{p}mlp.gate.expert_bias"))?)?;
        Some(HostRouter { gate, router: r })
    } else {
        None
    };
    Ok(HostLayer {
        input_norm: ck.f32(&format!("{p}input_layernorm.weight"))?,
        post_norm: ck.f32(&format!("{p}post_attention_layernorm.weight"))?,
        mixer,
        router,
    })
}

/// One layer's heavy matrices, BF16 as stored (`q_b` with `W_UK` folded in, FP32).
fn npu_layer(ck: &Checkpoint, cfg: &Config, i: usize) -> Result<NpuLayer> {
    let m = cfg.mla_shape();
    let p = format!("model.layers.{i}.");
    let a = format!("{p}attention.");
    let t = |n: &str| format!("{a}{n}.weight");
    let (proj_in, mla_q, out) = match cfg.mixer(i) {
        Mixer::Kda => {
            let names: Vec<String> = ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "b_proj"].map(t).into();
            (bf16_rows(ck, &names)?, None, bf16_rows(ck, &[t("o_proj")])?)
        }
        Mixer::Mla => {
            let (q_b, kv_b) = (ck.f32(&t("q_b_proj"))?, ck.f32(&t("kv_b_proj"))?);
            if q_b.len() != m.heads * (m.nope + m.rope) * m.q_rank
                || kv_b.len() != m.heads * (m.nope + m.v_dim) * m.kv_rank
            {
                return Err(Error::invalid(format!("{a}: q_b_proj or kv_b_proj does not have the size of the config")));
            }
            let q = fold_q_b(m, &q_b, &kv_b);
            let names: Vec<String> = ["q_a_proj", "kv_a_proj_with_mqa", "g_proj"].map(t).into();
            (bf16_rows(ck, &names)?, Some(Mat::F32 { cols: m.q_rank, w: q }), bf16_rows(ck, &[t("dense")])?)
        }
    };
    let (dense, shared, experts) = if cfg.is_moe(i) {
        let experts =
            (0..cfg.num_experts).map(|e| SwiGlu::load(ck, &format!("{p}mlp.experts.{e}"))).collect::<Result<_>>()?;
        (None, Some(SwiGlu::load(ck, &format!("{p}mlp.shared_experts"))?), experts)
    } else {
        (Some(SwiGlu::load(ck, &format!("{p}mlp"))?), None, Vec::new())
    };
    Ok(NpuLayer { proj_in, mla_q, out, dense, shared, experts })
}

/// The config and the host weights the runner needs, without the NPU's matrices.
pub fn load_host(root: &Path) -> Result<(Config, HostWeights)> {
    load_host_layers(root, None)
}

/// [`load_host`] for the first `layers` layers only (a truncated pack; the config's schedule
/// stays the whole model's). The checkpoint needs only those layers' tensors.
pub fn load_host_layers(root: &Path, layers: Option<usize>) -> Result<(Config, HostWeights)> {
    let ck = Checkpoint::open(root)?;
    let cfg = ck.config()?;
    let cfg = match layers {
        Some(n) => cfg.truncated(n)?,
        None => cfg,
    };
    let layers = (0..cfg.num_hidden_layers).map(|i| host_layer(&ck, &cfg, i)).collect::<Result<_>>()?;
    let w = HostWeights {
        embed: ck.bf16("model.word_embeddings.weight")?,
        final_norm: ck.f32("model.norm.weight")?,
        layers,
    };
    w.check(&cfg)?;
    Ok((cfg, w))
}

/// The config, the runner's host weights and a [`HostNpu`] using `threads` worker threads.
pub fn load(root: &Path, threads: usize) -> Result<(Config, HostWeights, HostNpu)> {
    load_layers(root, threads, None)
}

/// [`load`] for the model's first `layers` layers (and its head), on the model's schedule.
pub fn load_layers(root: &Path, threads: usize, layers: Option<usize>) -> Result<(Config, HostWeights, HostNpu)> {
    let (cfg, w) = load_host_layers(root, layers)?;
    let ck = Checkpoint::open(root)?;
    let layers = (0..cfg.num_hidden_layers).map(|i| npu_layer(&ck, &cfg, i)).collect::<Result<_>>()?;
    let npu = HostNpu {
        layers,
        head: bf16_rows(&ck, &["lm_head.weight".into()])?,
        pool: crate::pool(threads)?,
        scratch: Vec::new(),
    };
    Ok((cfg, w, npu))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    struct DirGuard(PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const ONE_LAYER_MLA_CFG: &str = r#"{
        "model_type": "bailing_hybrid",
        "hidden_size": 4,
        "num_hidden_layers": 1,
        "vocab_size": 6,
        "num_attention_heads": 2,
        "head_dim": 2,
        "short_conv_kernel_size": 2,
        "kda_lower_bound": -5,
        "kda_safe_gate": true,
        "no_kda_lora": true,
        "layer_group_size": 1,
        "q_lora_rank": 2,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 2,
        "qk_rope_head_dim": 2,
        "v_head_dim": 2,
        "rope_theta": 10000,
        "rope_interleave": true,
        "rope_scaling": null,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "n_group": 2,
        "topk_group": 1,
        "routed_scaling_factor": 2.5,
        "first_k_dense_replace": 1,
        "intermediate_size": 4,
        "moe_intermediate_size": 4,
        "moe_shared_expert_intermediate_size": 4,
        "rms_norm_eps": 1e-06,
        "score_function": "sigmoid",
        "gated_attention_proj_granularity_type": "head_wise",
        "num_nextn_predict_layers": 0,
        "use_qkv_bias": false
    }"#;

    fn write_checkpoint(dir: &Path, overrides: &[(&str, &str, &[usize])]) {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("config.json"), ONE_LAYER_MLA_CFG).unwrap();

        let base: [(&str, &str, &[usize]); 16] = [
            ("model.word_embeddings.weight", "BF16", &[6, 4][..]),
            ("model.norm.weight", "F32", &[4][..]),
            ("model.layers.0.input_layernorm.weight", "F32", &[4][..]),
            ("model.layers.0.post_attention_layernorm.weight", "F32", &[4][..]),
            ("model.layers.0.attention.q_a_layernorm.weight", "F32", &[2][..]),
            ("model.layers.0.attention.kv_a_layernorm.weight", "F32", &[4][..]),
            ("model.layers.0.attention.kv_b_proj.weight", "BF16", &[8, 4][..]),
            ("model.layers.0.attention.q_b_proj.weight", "BF16", &[8, 2][..]),
            ("model.layers.0.attention.q_a_proj.weight", "BF16", &[2, 4][..]),
            ("model.layers.0.attention.kv_a_proj_with_mqa.weight", "BF16", &[6, 4][..]),
            ("model.layers.0.attention.g_proj.weight", "BF16", &[2, 4][..]),
            ("model.layers.0.attention.dense.weight", "BF16", &[4, 4][..]),
            ("model.layers.0.mlp.gate_proj.weight", "BF16", &[4, 4][..]),
            ("model.layers.0.mlp.up_proj.weight", "BF16", &[4, 4][..]),
            ("model.layers.0.mlp.down_proj.weight", "BF16", &[4, 4][..]),
            ("lm_head.weight", "BF16", &[6, 4][..]),
        ];

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for &(name, default_dtype, default_shape) in &base {
            let (dtype, shape) = overrides
                .iter()
                .find(|&&(n, _, _)| n == name)
                .map_or((default_dtype, default_shape), |&(_, d, s)| (d, s));
            let width = if dtype == "BF16" { 2usize } else { 4usize };
            let elems: usize = shape.iter().product();
            let start = data.len();
            data.resize(start + elems * width, 0u8);
            let end = data.len();
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = Value::Object(header).to_string();
        let mut file = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(header_bytes.as_bytes());
        file.extend_from_slice(&data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
    }

    #[test]
    fn wrong_tensor_shapes_are_errors() {
        let dir = std::env::temp_dir().join(format!("dx-llm-ling3-shapes-{}", std::process::id()));
        let _guard = DirGuard(dir.clone());

        // Sanity check: the unmodified minimal checkpoint loads cleanly.
        write_checkpoint(&dir, &[]);
        load_layers(&dir, 1, None).unwrap();

        let cases: [(&str, &[(&str, &str, &[usize])]); 4] = [
            ("1D lm_head.weight", &[("lm_head.weight", "BF16", &[24][..])][..]),
            (
                "zero-column SwiGLU gate/up",
                &[
                    ("model.layers.0.mlp.gate_proj.weight", "BF16", &[4, 0][..]),
                    ("model.layers.0.mlp.up_proj.weight", "BF16", &[4, 0][..]),
                ][..],
            ),
            ("mismatched up_proj shape", &[("model.layers.0.mlp.up_proj.weight", "BF16", &[2, 4][..])][..]),
            ("short q_b_proj.weight", &[("model.layers.0.attention.q_b_proj.weight", "BF16", &[4, 2][..])][..]),
        ];
        for (label, overrides) in cases {
            write_checkpoint(&dir, overrides);
            let err = load_layers(&dir, 1, None).expect_err(label);
            assert_eq!(err.kind, ErrorKind::InvalidArgument, "{label}: {err}");
            assert!(!err.message.is_empty(), "{label}");
        }
    }
}
