// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use crate::pack::floats;
use crate::prefill::{check_encoded_rows, check_rows};
use crate::{Error, Result};
use dx_rt::{DType, Model, VlaRowInput};
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};

pub(super) const PIXEL_ROWS: usize = 2520;
pub(super) const PATCH_WIDTH: usize = 768;
/// Largest working memory of one image in FP32 values (4 GiB). Hosts that overcommit memory grant any request, so a
/// failed allocation can't be relied on to stop a pack with absurd sizes.
const MAX_WORKING_FLOATS: usize = 1 << 30;

/// Which projections of a layer share a graph and its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Layout {
    /// `q`, `k`, `v`, `o`, `gate`, `up`, `down`
    Separate,
    /// `qkv`, `o`, `mlp_in` (gate and up), `down`
    Shared,
}

impl Layout {
    pub(super) fn layer_graphs(self) -> usize {
        match self {
            Self::Separate => 7,
            Self::Shared => 4,
        }
    }
}

#[derive(Debug)]
pub(super) struct Dims {
    pub(super) depth: usize,
    pub(super) width: usize,
    pub(super) ffn: usize,
    pub(super) heads: usize,
    pub(super) head_dim: usize,
    pub(super) patches: usize,
    pub(super) pool_k: usize,
    pub(super) out: usize,
    pub(super) grid_h: usize,
    pub(super) grid_w: usize,
    pub(super) eps: f32,
}

impl Dims {
    pub(super) fn query_width(&self) -> usize {
        self.heads * self.head_dim
    }

    pub(super) fn pooled_rows(&self) -> usize {
        self.patches / (self.pool_k * self.pool_k)
    }

    /// Upper bound of the FP32 values that one image needs at the same time, `None` on overflow.
    fn working_floats(&self, kv_width: usize, graphs: &[Graph]) -> Option<usize> {
        let input = graphs.iter().map(|g| g.input).max()?;
        let output = graphs.iter().map(|g| g.output).max()?;
        // hidden, norm and pooled; pixels; q and context, once more per head; k and v with their panels, padded to 16;
        // gate and up; scores
        let widths = [
            (self.width, 3),
            (PATCH_WIDTH, 1),
            (self.head_dim, 1),
            (self.query_width(), 2),
            (kv_width, 2),
            ((kv_width / self.head_dim).checked_mul(self.head_dim.checked_next_multiple_of(16)?)?, 2),
            (self.ffn, 2),
            (self.patches, 1),
            (self.out, 1),
            (input, 1),
            (output, 1),
        ];
        let row = widths.iter().try_fold(0usize, |sum, &(width, n)| sum.checked_add(width.checked_mul(n)?))?;
        // dxcc-sim takes whole batches and its output is held twice, as bytes and as values
        let batch = graphs.iter().try_fold(0usize, |most, g| {
            let rows = self.patches.div_ceil(g.seq).checked_mul(g.seq)?;
            let width = g.output.checked_next_multiple_of(64)?.checked_mul(2)?.checked_add(g.input)?;
            Some(most.max(rows.checked_mul(width)?))
        })?;
        self.patches.checked_next_multiple_of(16)?.checked_mul(row)?.checked_add(batch)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Clip {
    min: f32,
    max: f32,
}

impl Clip {
    pub(super) fn bounded(self) -> bool {
        self.min.is_finite() || self.max.is_finite()
    }

    pub(super) fn apply(self, value: f32) -> f32 {
        value.clamp(self.min, self.max)
    }
}

#[derive(Debug)]
pub(super) struct Graph {
    pub(super) name: String,
    pub(super) input: usize,
    pub(super) output: usize,
    pub(super) seq: usize,
    pub(super) input_clip: Clip,
    /// Width and clip bounds of each projection in the output, in order.
    pub(super) parts: Vec<(usize, Clip)>,
    pub(super) scales: Range<usize>,
    pub(super) weights: Range<usize>,
}

impl Graph {
    fn check_shape(&self, path: &Path, model: &Model, encoding: Option<&VlaRowInput>) -> Result<()> {
        let padded = self.output.next_multiple_of(64);
        let shape = |t: &dx_rt::Tensor| {
            t.shape.as_slice() == [1, t.channels as u32, 1, self.seq as u32] && (t.transpose || self.seq == 1)
        };
        let inputs = match encoding {
            None => check_rows(model, self.seq, self.input, padded) && model.inputs.iter().all(shape),
            Some(VlaRowInput::Single(grid)) => {
                // rows are scaled to a peak of 1
                if grid.radius < 1.0 || grid.inv < 126.0 {
                    return Err(Error::invalid(format!(
                        "{}: the INT8 input grid (inv={}, off={}) must hold [-1, 1] with nearly all codes",
                        path.display(),
                        grid.inv,
                        grid.off
                    )));
                }
                check_encoded_rows(model, 1, self.seq, self.input, padded)
            }
            Some(VlaRowInput::Projection2 { .. }) => false,
        };
        if !inputs || model.outputs[0].channels != padded || !model.outputs.iter().all(shape) {
            return Err(Error::invalid(format!(
                "{}: expected {} rows of {} -> {} FP32 channels ({} unpadded), FP32 or one-plane INT8 input",
                path.display(),
                self.seq,
                self.input,
                padded,
                self.output,
            )));
        }
        let mut inputs: Vec<_> = model.inputs.iter().collect();
        inputs.sort_by_key(|t| t.offset);
        if inputs.windows(2).any(|pair| pair[0].offset + pair[0].bytes > pair[1].offset) {
            return Err(Error::invalid(format!("{}: overlapping graph inputs", path.display())));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct Pack {
    pub(super) dims: Dims,
    pub(super) layout: Layout,
    pub(super) kv_width: usize,
    pub(super) host: Vec<f32>,
    pub(super) pos: Range<usize>,
    pub(super) cos: Range<usize>,
    pub(super) sin: Range<usize>,
    pub(super) norms: Vec<[Range<usize>; 6]>,
    pub(super) pool_members: Vec<usize>,
    pub(super) graphs: Vec<Graph>,
    pub(super) scales: Vec<f32>,
    pub(super) weight_count: usize,
}

impl Pack {
    pub(super) fn load(dir: &Path, model_config: Option<&Path>) -> Result<Self> {
        let path = dir.join("g4vit.txt");
        let description = read_text(&path)?;
        let mut lines = description.lines();
        let [magic, depth, width, ffn, heads, head_dim, patches, pool_k, out, grid_h, grid_w, eps] =
            fields(&path, 1, lines.next().unwrap_or_default())?;
        let size = |word| parse_size(&path, 1, word);
        let dims = Dims {
            depth: size(depth)?,
            width: size(width)?,
            ffn: size(ffn)?,
            heads: size(heads)?,
            head_dim: size(head_dim)?,
            patches: size(patches)?,
            pool_k: size(pool_k)?,
            out: size(out)?,
            grid_h: size(grid_h)?,
            grid_w: size(grid_w)?,
            eps: parse_float(&path, 1, eps)?,
        };
        if magic != "g4vit"
            || dims.patches > PIXEL_ROWS
            || dims.pool_k < 2
            || dims.grid_h.checked_mul(dims.grid_w) != Some(dims.patches)
            || !dims.grid_h.is_multiple_of(dims.pool_k)
            || !dims.grid_w.is_multiple_of(dims.pool_k)
            || !PIXEL_ROWS.is_multiple_of(product(&path, dims.pool_k, dims.pool_k)?)
            || !dims.head_dim.is_multiple_of(4)
            || dims.eps <= 0.0
        {
            return Err(line_error(&path, 1, "invalid vision dimensions or RMS epsilon"));
        }
        product(&path, dims.heads, dims.head_dim)?;
        let count = dims.depth.checked_mul(6).and_then(|n| n.checked_add(3));
        if count != Some(lines.clone().count()) {
            return Err(line_error(&path, 1, "wrong number of host tensors for the layer count"));
        }
        let mut host_count = 0;
        let mut lines = lines.enumerate();
        let mut take = |name: &str, size| -> Result<Range<usize>> {
            let (i, line) =
                lines.next().ok_or_else(|| Error::invalid(format!("{}: missing {name}", path.display())))?;
            let number = i + 2;
            let [got, count] = fields(&path, number, line)?;
            if got != name || parse_size(&path, number, count)? != size {
                return Err(line_error(&path, number, format!("expected {name} {size}")));
            }
            advance(&path, &mut host_count, size)
        };
        let angles = product(&path, dims.patches, dims.head_dim)?;
        let pos = take("pos", product(&path, dims.patches, dims.width)?)?;
        let cos = take("cos", angles)?;
        let sin = take("sin", angles)?;
        let mut norms = Vec::new();
        for i in 0..dims.depth {
            let mut norm = |name, size| take(&format!("v{i:02}_{name}"), size);
            norms.push([
                norm("in_ln", dims.width)?,
                norm("q_ln", dims.head_dim)?,
                norm("k_ln", dims.head_dim)?,
                norm("post_attn_ln", dims.width)?,
                norm("pre_ffn_ln", dims.width)?,
                norm("post_ffn_ln", dims.width)?,
            ]);
        }

        let (layout, graphs, scale_count, weight_count) = read_graphs(&dir.join("vit_graphs.txt"), &dims)?;
        let kv_width = match layout {
            Layout::Separate => graphs[2].output,
            Layout::Shared => graphs[1].parts[1].0,
        };
        let config = config_path(dir, model_config)?;
        check_config(&config, &dims, kv_width, &graphs)?;
        if dims.working_floats(kv_width, &graphs).is_none_or(|floats| floats > MAX_WORKING_FLOATS) {
            return Err(line_error(&path, 1, "the vision encoder needs more than 4 GiB of working memory per image"));
        }
        if host_count.max(scale_count) > MAX_WORKING_FLOATS {
            return Err(line_error(&path, 1, "the pack's host tables or scales are larger than 4 GiB"));
        }
        let host = read_f32(&dir.join("vit_host.f32"), host_count)?;
        let pool_members = pool_members(&dims, &host[cos.clone()], &host[sin.clone()])?;
        let scale_path = dir.join("scales.f32");
        let scales = read_f32(&scale_path, scale_count)?;
        if scales.iter().any(|&v| v <= 0.0) {
            return Err(Error::invalid(format!("{}: scales must be positive", scale_path.display())));
        }

        Ok(Self { dims, layout, kv_width, host, pos, cos, sin, norms, pool_members, graphs, scales, weight_count })
    }

    pub(super) fn graph_paths(&self, dir: &Path) -> Result<Vec<PathBuf>> {
        self.graphs
            .iter()
            .map(|g| {
                let path = dir.join(format!("{}.dxnn", g.name));
                regular_file_size(&path)?;
                Ok(path)
            })
            .collect()
    }

    /// Check every graph file against the pack. Returns each model and the row encoder of an INT8 input.
    pub(super) fn check_models(&self, paths: &[PathBuf]) -> Result<Vec<(Model, Option<VlaRowInput>)>> {
        self.graphs
            .iter()
            .zip(paths)
            .map(|(graph, path)| {
                let (model, encoding) = dx_rt::inspect_vla_row(path, graph.input)
                    .map_err(|e| Error::new(e.kind, format!("{}: {e}", path.display())))?;
                graph.check_shape(path, &model, encoding.as_ref())?;
                Ok((model, encoding))
            })
            .collect()
    }

    /// Width of the extra FP32 tensor concatenated behind the primary input in Step-A fused graphs
    /// (`pos_embed` for `patch`, residual `hidden` for `vXX_o` and `vXX_down`; `0` for norm+linear graphs).
    pub(super) fn step_a_extra_width(&self, id: usize) -> usize {
        if id == 0 {
            return self.dims.width;
        }
        let last = self.graphs.len().saturating_sub(1);
        if id >= last {
            return 0;
        }
        let stride = self.layout.layer_graphs();
        let slot = (id - 1) % stride;
        let is_res = match self.layout {
            Layout::Separate => matches!(slot, 3 | 6),
            Layout::Shared => matches!(slot, 1 | 3),
        };
        if is_res { self.dims.width } else { 0 }
    }

    /// Validate Step-A fused graph files (flat rank-2 FP32 I/O: `[1, seq * (k_pad + extra_pad)] -> [1, seq * out_pad]`).
    pub(super) fn check_step_a_models(&self, paths: &[PathBuf]) -> Result<Vec<Model>> {
        self.graphs
            .iter()
            .enumerate()
            .zip(paths)
            .map(|((id, graph), path)| {
                let model =
                    dx_rt::inspect(path).map_err(|e| Error::new(e.kind, format!("{}: {e}", path.display())))?;
                let k_pad = graph.input.next_multiple_of(64);
                let extra_pad = self.step_a_extra_width(id).next_multiple_of(64);
                let out_pad = graph.output.next_multiple_of(64);
                let want_in = graph.seq * (k_pad + extra_pad);
                let want_out = graph.seq * out_pad;
                let ok_in = model.inputs.len() == 1
                    && model.inputs[0].dtype == DType::F32
                    && model.inputs[0].plain()
                    && !model.inputs[0].blocked
                    && model.inputs[0].elements() == want_in;
                let ok_out = model.outputs.len() == 1
                    && model.outputs[0].dtype == DType::F32
                    && model.outputs[0].plain()
                    && !model.outputs[0].blocked
                    && model.outputs[0].elements() == want_out;
                if !ok_in || !ok_out {
                    return Err(Error::invalid(format!(
                        "{}: Step-A graph must take [1, {want_in}] FP32 and output [1, {want_out}] FP32",
                        path.display()
                    )));
                }
                Ok(model)
            })
            .collect()
    }
}

pub(super) fn read_graphs(path: &Path, d: &Dims) -> Result<(Layout, Vec<Graph>, usize, usize)> {
    let text = read_text(path)?;
    let lines = text.lines().count();
    let count = |layout: Layout| d.depth.checked_mul(layout.layer_graphs()).and_then(|n| n.checked_add(2));
    let layout = [Layout::Separate, Layout::Shared]
        .into_iter()
        .find(|&l| count(l) == Some(lines))
        .ok_or_else(|| line_error(path, 1, "wrong number of graphs for the layer count"))?;

    let (mut scale_count, mut weight_count) = (0, 0);
    let mut graphs = Vec::<Graph>::new();
    let mut kv = None;
    for (i, line) in text.lines().enumerate() {
        let line_no = i + 1;
        let size = |s| parse_size(path, line_no, s);
        let clip = |min, max| -> Result<Clip> {
            let (min, max) = (parse_float(path, line_no, min)?, parse_float(path, line_no, max)?);
            let min = if min == -1e30 { f32::NEG_INFINITY } else { min };
            let max = if max == 1e30 { f32::INFINITY } else { max };
            if min > max {
                return Err(line_error(path, line_no, "reversed clip bounds"));
            }
            Ok(Clip { min, max })
        };
        let words: Vec<&str> = line.split_whitespace().collect();
        let (name, input, output, seq, input_clip, parts) = match (layout, words.as_slice()) {
            (Layout::Separate, &[name, input, output, seq, in_min, in_max, out_min, out_max]) => {
                let output = size(output)?;
                (name, size(input)?, output, size(seq)?, clip(in_min, in_max)?, vec![(output, clip(out_min, out_max)?)])
            }
            (Layout::Shared, &[name, input, output, seq, in_min, in_max, parts, ref rest @ ..])
                if size(parts)?.checked_mul(3) == Some(rest.len()) =>
            {
                let parts = rest
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|&[width, min, max]| Ok((size(width)?, clip(min, max)?)))
                    .collect::<Result<Vec<_>>>()?;
                (name, size(input)?, size(output)?, size(seq)?, clip(in_min, in_max)?, parts)
            }
            _ => return Err(line_error(path, line_no, "wrong number of fields")),
        };
        let (q, ffn) = (d.query_width(), d.ffn);
        let (expected, k, widths) = if i == 0 {
            ("patch".to_owned(), PATCH_WIDTH, vec![d.width])
        } else if line_no == lines {
            ("embed_proj".to_owned(), d.width, vec![d.out])
        } else {
            let slot = (i - 1) % layout.layer_graphs();
            // the first key projection sets the key/value width of all layers
            if i == 1 && layout == Layout::Shared {
                kv = parts.get(1).map(|part| part.0);
            } else if i == 2 && layout == Layout::Separate {
                kv = Some(output);
            }
            let kv_width = kv.unwrap_or(q);
            if kv.is_some_and(|kv| !kv.is_multiple_of(d.head_dim) || !q.is_multiple_of(kv)) {
                return Err(line_error(path, line_no, "key/value heads must divide the query heads"));
            }
            let (suffix, k, widths) = match layout {
                Layout::Separate => [
                    ("q", d.width, vec![q]),
                    ("k", d.width, vec![kv_width]),
                    ("v", d.width, vec![kv_width]),
                    ("o", q, vec![d.width]),
                    ("gate", d.width, vec![ffn]),
                    ("up", d.width, vec![ffn]),
                    ("down", ffn, vec![d.width]),
                ][slot]
                    .clone(),
                Layout::Shared => [
                    ("qkv", d.width, vec![q, kv_width, kv_width]),
                    ("o", q, vec![d.width]),
                    ("mlp_in", d.width, vec![ffn, ffn]),
                    ("down", ffn, vec![d.width]),
                ][slot]
                    .clone(),
            };
            (format!("v{:02}_{suffix}", (i - 1) / layout.layer_graphs()), k, widths)
        };
        let n = widths.iter().try_fold(0usize, |sum, &w| sum.checked_add(w)).ok_or_else(|| size_error(path))?;
        if name != expected || input != k || output != n || !parts.iter().map(|p| p.0).eq(widths.iter().copied()) {
            return Err(line_error(path, line_no, format!("expected {expected} {k} {n}")));
        }
        if seq > 128 || output.checked_add(63).is_none() {
            return Err(line_error(path, line_no, "invalid graph row count or padded output size"));
        }
        let rows = if line_no == lines { d.pooled_rows() } else { d.patches };
        let frame_rows = rows.div_ceil(seq) * seq;
        product(path, frame_rows, input.max(output.next_multiple_of(64)))?;
        let scales = advance(path, &mut scale_count, input.checked_add(output).ok_or_else(|| size_error(path))?)?;
        let weights = advance(path, &mut weight_count, product(path, input, output)?)?;
        graphs.push(Graph { name: expected, input, output, seq, input_clip, parts, scales, weights });
    }
    Ok((layout, graphs, scale_count, weight_count))
}

fn config_path(dir: &Path, given: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = given {
        return Ok(path.to_owned());
    }
    let local = dir.join("config.json");
    if local.is_file() {
        return Ok(local);
    }
    if let Some(vision) = dir.parent().filter(|p| p.ends_with("vision"))
        && let Some(root) = vision.parent()
        && let Some(path) = [root.join("pack/config.json"), root.join("config.json")].into_iter().find(|p| p.is_file())
    {
        return Ok(path);
    }
    Err(Error::invalid("missing model config for vision activation and standardization; pass --model-config"))
}

fn check_config(path: &Path, d: &Dims, kv_width: usize, graphs: &[Graph]) -> Result<()> {
    let bad = |field: &str, msg: &str| Error::invalid(format!("{}: vision_config.{field} {msg}", path.display()));
    let config: serde_json::Value =
        serde_json::from_str(&read_text(path)?).map_err(|e| Error::invalid(format!("{}: {e}", path.display())))?;
    if let Some(width) = config["text_config"].get("hidden_size")
        && width.as_u64() != Some(d.out as u64)
    {
        return Err(Error::invalid(format!("{}: text_config.hidden_size does not match embed_proj", path.display())));
    }
    let config = &config["vision_config"];
    match config["hidden_activation"].as_str() {
        Some("gelu_pytorch_tanh") => (),
        Some(_) => return Err(bad("hidden_activation", "must be gelu_pytorch_tanh")),
        None => return Err(bad("hidden_activation", "is required")),
    }
    match config["standardize"].as_bool() {
        Some(false) => (),
        Some(true) => {
            return Err(bad("standardize", "requires std_bias and std_scale, which the pack does not export"));
        }
        None => return Err(bad("standardize", "must be set explicitly")),
    }
    for (key, expected) in [
        ("num_hidden_layers", d.depth),
        ("hidden_size", d.width),
        ("intermediate_size", d.ffn),
        ("num_attention_heads", d.heads),
        ("head_dim", d.head_dim),
        ("num_key_value_heads", kv_width / d.head_dim),
        ("pooling_kernel_size", d.pool_k),
        ("patch_size", 16),
        ("output_proj_dims", d.width),
    ] {
        if let Some(value) = config.get(key)
            && value.as_u64() != Some(expected as u64)
        {
            return Err(bad(key, "does not match the pack"));
        }
    }
    if let Some(eps) = config.get("rms_norm_eps")
        && eps.as_f64().map(|x| x as f32) != Some(d.eps)
    {
        return Err(bad("rms_norm_eps", "does not match the pack"));
    }
    if let Some(rope) = config["rope_parameters"].get("rope_type")
        && !matches!(rope.as_str(), Some("axial" | "default"))
    {
        // The published configs call the axial scheme "default".
        return Err(bad("rope_parameters.rope_type", "must be axial or default"));
    }
    if let Some(clipped) = config.get("use_clipped_linears")
        && (clipped.as_bool().is_none()
            || (clipped.as_bool() == Some(false)
                && graphs.iter().any(|g| g.input_clip.bounded() || g.parts.iter().any(|p| p.1.bounded()))))
    {
        return Err(bad("use_clipped_linears", "does not match the pack"));
    }
    Ok(())
}

fn pool_members(d: &Dims, cos: &[f32], sin: &[f32]) -> Result<Vec<usize>> {
    // The first axial frequency is 1. Both tables preserve the original patch order.
    let angles = |n| (0..n).map(|i| (i as f32).sin_cos()).collect::<Vec<_>>();
    let (xs, ys) = (angles(d.grid_w), angles(d.grid_h));
    let coordinate = |axis: &[(f32, f32)], c: f32, s: f32| {
        axis.iter().position(|&(sin, cos)| (c - cos).abs() <= 1e-5 && (s - sin).abs() <= 1e-5)
    };
    let mut occupied = vec![false; d.patches];
    let mut members = Vec::with_capacity(d.patches);
    for (r, (c, s)) in cos.chunks_exact(d.head_dim).zip(sin.chunks_exact(d.head_dim)).enumerate() {
        let half = d.head_dim / 2;
        let (Some(x), Some(y)) = (coordinate(&xs, c[0], s[0]), coordinate(&ys, c[half], s[half])) else {
            return Err(Error::invalid(format!("vit_host.f32: RoPE row {r} is outside the patch grid")));
        };
        let taken = &mut occupied[y * d.grid_w + x];
        if *taken {
            return Err(Error::invalid(format!("vit_host.f32: duplicate patch position ({x}, {y})")));
        }
        *taken = true;
        let tile = (y / d.pool_k) * (d.grid_w / d.pool_k) + x / d.pool_k;
        members.push((tile, r));
    }
    members.sort_unstable();
    Ok(members.into_iter().map(|(_, r)| r).collect())
}

fn line_error(path: &Path, line: usize, message: impl std::fmt::Display) -> Error {
    Error::invalid(format!("{}:{line}: {message}", path.display()))
}

fn fields<'a, const N: usize>(path: &Path, n: usize, line: &'a str) -> Result<[&'a str; N]> {
    let mut parts = line.split_whitespace();
    let fields = std::array::from_fn(|_| parts.next().unwrap_or_default());
    if fields.contains(&"") || parts.next().is_some() {
        return Err(line_error(path, n, format!("expected {N} fields")));
    }
    Ok(fields)
}

fn parse_size(path: &Path, line: usize, word: &str) -> Result<usize> {
    word.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| line_error(path, line, format!("invalid size {word}")))
}

fn parse_float(path: &Path, line: usize, word: &str) -> Result<f32> {
    word.parse::<f32>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| line_error(path, line, format!("invalid float {word}")))
}

fn size_error(path: &Path) -> Error {
    Error::invalid(format!("{}: array size overflow", path.display()))
}

fn product(path: &Path, a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).filter(|&n| n <= isize::MAX as usize / 4).ok_or_else(|| size_error(path))
}

fn advance(path: &Path, offset: &mut usize, len: usize) -> Result<Range<usize>> {
    let start = *offset;
    *offset = start.checked_add(len).ok_or_else(|| size_error(path))?;
    Ok(start..*offset)
}

fn regular_file_size(path: &Path) -> Result<u64> {
    let meta = fs::metadata(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
    if !meta.is_file() {
        return Err(Error::invalid(format!("{}: expected a regular file", path.display())));
    }
    Ok(meta.len())
}

fn read_text(path: &Path) -> Result<String> {
    regular_file_size(path)?;
    fs::read_to_string(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))
}

pub(super) fn check_size(path: &Path, count: usize, elem: usize) -> Result<()> {
    let need = count.checked_mul(elem).filter(|&n| n <= isize::MAX as usize).ok_or_else(|| size_error(path))?;
    let got = regular_file_size(path)?;
    if got != need as u64 {
        return Err(Error::invalid(format!("{}: expected {need} bytes, got {got}", path.display())));
    }
    Ok(())
}

pub(super) fn read_f32(path: &Path, count: usize) -> Result<Vec<f32>> {
    check_size(path, count, 4)?;
    floats(path, count)
        .map_err(|e| Error::invalid(format!("{}: expected {count} finite FP32 values ({e})", path.display())))
}
