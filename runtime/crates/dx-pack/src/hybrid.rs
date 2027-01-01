// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Hybrid CPU/NPU DAG executor combining a pluggable [`GraphBackend`] (real `dx-rt` device or
//! deterministic mock backend) with built-in Rust host operators.

use crate::archive::DxPackArchive;
use crate::prepost::PrePostProcessor;
use crate::schema::{DagOp, HybridDag};
use crate::{Error, Result};
use std::collections::{BTreeMap, VecDeque};

/// Dense FP32 activation tensor flowing through a [`HybridDag`].
#[derive(Clone, Debug, PartialEq)]
pub struct TensorValue {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl TensorValue {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::invalid("tensor shape overflow"))?;
        if expected != data.len() {
            return Err(Error::invalid(format!(
                "tensor shape {:?} expects {expected} elements, got {}",
                shape,
                data.len()
            )));
        }
        Ok(Self { shape, data })
    }
}

/// Execution backend for `DagOp::NpuGraph` nodes.
pub trait GraphBackend {
    fn run_graph(&mut self, graph_name: &str, inputs: &[&TensorValue]) -> Result<Vec<TensorValue>>;
}

type MockOpFn = Box<dyn Fn(&[&TensorValue]) -> Result<Vec<TensorValue>> + Send + Sync>;

/// Deterministic in-process mock/reference backend for testing and offline benchmarking.
pub struct MockGraphBackend {
    handlers: BTreeMap<String, MockOpFn>,
    calls: BTreeMap<String, usize>,
    default_identity: bool,
}

impl std::fmt::Debug for MockGraphBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockGraphBackend")
            .field("registered_graphs", &self.handlers.keys().collect::<Vec<_>>())
            .field("calls", &self.calls)
            .field("default_identity", &self.default_identity)
            .finish()
    }
}

impl Default for MockGraphBackend {
    fn default() -> Self {
        Self::new(true)
    }
}

impl MockGraphBackend {
    pub fn new(default_identity: bool) -> Self {
        Self { handlers: BTreeMap::new(), calls: BTreeMap::new(), default_identity }
    }

    pub fn register<F>(&mut self, graph_name: impl Into<String>, f: F) -> &mut Self
    where
        F: Fn(&[&TensorValue]) -> Result<Vec<TensorValue>> + Send + Sync + 'static,
    {
        self.handlers.insert(graph_name.into(), Box::new(f));
        self
    }

    pub fn call_count(&self, graph_name: &str) -> usize {
        self.calls.get(graph_name).copied().unwrap_or(0)
    }

    pub fn total_calls(&self) -> usize {
        self.calls.values().sum()
    }
}

impl GraphBackend for MockGraphBackend {
    fn run_graph(&mut self, graph_name: &str, inputs: &[&TensorValue]) -> Result<Vec<TensorValue>> {
        *self.calls.entry(graph_name.to_owned()).or_insert(0) += 1;
        if let Some(handler) = self.handlers.get(graph_name) {
            return handler(inputs);
        }
        if self.default_identity {
            return Ok(inputs.iter().map(|t| (*t).clone()).collect());
        }
        Err(Error::invalid(format!("mock backend has no graph '{graph_name}'")))
    }
}

/// DX-M1 session backend for hardware or a simulated device.
#[cfg(any(feature = "sim", all(target_os = "linux", target_pointer_width = "64")))]
#[derive(Debug)]
pub struct DxRtBackend {
    session: dx_rt::Session,
    graph_indices: BTreeMap<String, usize>,
}

#[cfg(any(feature = "sim", all(target_os = "linux", target_pointer_width = "64")))]
impl DxRtBackend {
    /// Load named `.dxnn` graph files into a resident `dx_rt::Session`.
    pub fn open<P: AsRef<std::path::Path>>(
        named_graphs: &[(String, P)],
        submission: dx_rt::Submission,
        spin_us: u32,
    ) -> Result<Self> {
        let paths: Vec<&std::path::Path> = named_graphs.iter().map(|(_, p)| p.as_ref()).collect();
        crate::quant::verify_graphs(&paths)?;
        let session = dx_rt::Session::new(&paths, submission, spin_us).map_err(|e| Error::runtime(e.to_string()))?;
        let mut graph_indices = BTreeMap::new();
        for (idx, (name, _)) in named_graphs.iter().enumerate() {
            graph_indices.insert(name.clone(), idx);
        }
        Ok(Self { session, graph_indices })
    }

    pub fn session(&self) -> &dx_rt::Session {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut dx_rt::Session {
        &mut self.session
    }
}

#[cfg(any(feature = "sim", all(target_os = "linux", target_pointer_width = "64")))]
impl GraphBackend for DxRtBackend {
    fn run_graph(&mut self, graph_name: &str, inputs: &[&TensorValue]) -> Result<Vec<TensorValue>> {
        let &idx = self
            .graph_indices
            .get(graph_name)
            .ok_or_else(|| Error::invalid(format!("DxRtBackend has no resident graph '{graph_name}'")))?;
        let model = self.session.model(idx).map_err(|e| Error::runtime(e.to_string()))?.clone();
        let raw_inputs: Vec<&[u8]> = inputs.iter().map(|t| bytemuck::cast_slice(&t.data)).collect();
        let mut out_vecs: Vec<Vec<f32>> = model.outputs.iter().map(|t| vec![0.0f32; t.elements()]).collect();
        let mut raw_outputs: Vec<&mut [u8]> = out_vecs.iter_mut().map(|v| bytemuck::cast_slice_mut(v)).collect();
        self.session.run(idx, &raw_inputs, &mut raw_outputs).map_err(|e| Error::runtime(e.to_string()))?;
        model
            .outputs
            .iter()
            .zip(out_vecs)
            .map(|(t, data)| TensorValue::new(t.shape.iter().map(|&d| d as usize).collect(), data))
            .collect()
    }
}

/// Executes a [`HybridDag`] by topologically scheduling NPU subgraphs and built-in Rust host ops.
#[derive(Debug)]
pub struct HybridGraphExecutor {
    dag: HybridDag,
    topo_order: Vec<usize>,
    host_tensors: BTreeMap<String, Vec<f32>>,
}

impl HybridGraphExecutor {
    /// Build an executor and precompute topological node order (rejecting cycles or missing inputs).
    pub fn new(dag: HybridDag) -> Result<Self> {
        let topo_order = compute_topo_order(&dag)?;
        Ok(Self { dag, topo_order, host_tensors: BTreeMap::new() })
    }

    /// Attach a host weight/parameter tensor directly by name.
    pub fn with_host_tensor(mut self, name: impl Into<String>, data: Vec<f32>) -> Self {
        self.host_tensors.insert(name.into(), data);
        self
    }

    /// Preload every host tensor referenced by the DAG from a [`DxPackArchive`].
    pub fn load_host_tensors_from_archive(&mut self, archive: &DxPackArchive) -> Result<()> {
        for node in &self.dag.nodes {
            let names: Vec<&str> = match &node.op {
                DagOp::RmsNorm { weight_tensor, .. } => weight_tensor.as_deref().into_iter().collect(),
                DagOp::LayerNorm { weight_tensor, bias_tensor, .. } => {
                    weight_tensor.as_deref().into_iter().chain(bias_tensor.as_deref()).collect()
                }
                DagOp::RoPE { cos_sin_tensor, .. } => cos_sin_tensor.as_deref().into_iter().collect(),
                DagOp::ShortConv { weight_tensor, bias_tensor, .. } => {
                    weight_tensor.as_deref().into_iter().chain(bias_tensor.as_deref()).collect()
                }
                DagOp::Scatter { indices_tensor, .. } => indices_tensor.as_deref().into_iter().collect(),
                _ => Vec::new(),
            };
            for name in names {
                if !self.host_tensors.contains_key(name) {
                    self.host_tensors.insert(name.to_owned(), archive.host_tensor_f32(name)?);
                }
            }
        }
        Ok(())
    }

    pub fn topo_order(&self) -> &[usize] {
        &self.topo_order
    }

    /// Execute the DAG on `inputs`, returning a map of declared DAG outputs.
    pub fn run(
        &self,
        backend: &mut dyn GraphBackend,
        inputs: BTreeMap<String, TensorValue>,
    ) -> Result<BTreeMap<String, TensorValue>> {
        let mut values = inputs;
        for spec in &self.dag.inputs {
            if !values.contains_key(&spec.name) {
                return Err(Error::invalid(format!("missing DAG input '{}'", spec.name)));
            }
        }

        for &idx in &self.topo_order {
            let node = &self.dag.nodes[idx];
            let node_in: Vec<&TensorValue> = node
                .inputs
                .iter()
                .map(|name| values.get(name).ok_or_else(|| Error::invalid(format!("missing tensor '{name}'"))))
                .collect::<Result<_>>()?;
            let produced = self.eval_node(backend, &node.op, &node_in)?;
            if produced.len() != node.outputs.len() {
                return Err(Error::runtime(format!(
                    "node '{}' produced {} outputs, expected {}",
                    node.id,
                    produced.len(),
                    node.outputs.len()
                )));
            }
            for (name, val) in node.outputs.iter().zip(produced) {
                values.insert(name.clone(), val);
            }
        }

        let mut out = BTreeMap::new();
        for spec in &self.dag.outputs {
            let v = values
                .remove(&spec.name)
                .ok_or_else(|| Error::runtime(format!("DAG output '{}' not produced", spec.name)))?;
            out.insert(spec.name.clone(), v);
        }
        Ok(out)
    }

    fn host_param(&self, name: &Option<String>) -> Result<Option<&[f32]>> {
        match name {
            Some(n) => self
                .host_tensors
                .get(n)
                .map(|v| Some(v.as_slice()))
                .ok_or_else(|| Error::invalid(format!("missing host tensor '{n}'"))),
            None => Ok(None),
        }
    }

    fn eval_node(
        &self,
        backend: &mut dyn GraphBackend,
        op: &DagOp,
        inputs: &[&TensorValue],
    ) -> Result<Vec<TensorValue>> {
        match op {
            DagOp::NpuGraph { graph_name } => backend.run_graph(graph_name, inputs),
            DagOp::RmsNorm { eps, weight_tensor } => {
                let x = one_input(inputs, "RmsNorm")?;
                let w = self.host_param(weight_tensor)?;
                Ok(vec![op_rms_norm(x, *eps, w)?])
            }
            DagOp::LayerNorm { eps, weight_tensor, bias_tensor } => {
                let x = one_input(inputs, "LayerNorm")?;
                let w = self.host_param(weight_tensor)?;
                let b = self.host_param(bias_tensor)?;
                Ok(vec![op_layer_norm(x, *eps, w, b)?])
            }
            DagOp::RoPE { head_dim, rope_theta, interleaved, position_offset, cos_sin_tensor } => {
                let x = one_input(inputs, "RoPE")?;
                let cs = self.host_param(cos_sin_tensor)?;
                Ok(vec![op_rope(x, *head_dim, *rope_theta, *interleaved, *position_offset, cs)?])
            }
            DagOp::SwiGLU { split_dim } => Ok(vec![op_gated_glu(inputs, *split_dim, false, false)?]),
            DagOp::GeGLU { approximate, split_dim } => Ok(vec![op_gated_glu(inputs, *split_dim, true, *approximate)?]),
            DagOp::Softmax { axis, temperature } => {
                let x = one_input(inputs, "Softmax")?;
                Ok(vec![op_softmax(x, *axis, *temperature)?])
            }
            DagOp::TopK { k, largest, sorted } => {
                let x = one_input(inputs, "TopK")?;
                let pairs = PrePostProcessor::top_k(&x.data, *k, *largest, *sorted);
                let vals: Vec<f32> = pairs.iter().map(|&(_, v)| v).collect();
                let idxs: Vec<f32> = pairs.iter().map(|&(i, _)| i as f32).collect();
                Ok(vec![TensorValue::new(vec![vals.len()], vals)?, TensorValue::new(vec![idxs.len()], idxs)?])
            }
            DagOp::ShortConv { kernel_size, channels, causal, weight_tensor, bias_tensor } => {
                let x = one_input(inputs, "ShortConv")?;
                let w = self.host_param(weight_tensor)?;
                let b = self.host_param(bias_tensor)?;
                Ok(vec![op_short_conv(x, *kernel_size, *channels, *causal, w, b)?])
            }
            DagOp::Concat { axis } => Ok(vec![op_concat(inputs, *axis)?]),
            DagOp::Scatter { axis, indices_tensor } => {
                if inputs.len() < 2 {
                    return Err(Error::invalid("Scatter expects [base, updates] or [base, indices, updates]"));
                }
                let idx_buf = if let Some(idxs) = self.host_param(indices_tensor)? {
                    parse_scatter_indices(idxs)?
                } else if inputs.len() >= 3 {
                    parse_scatter_indices(&inputs[1].data)?
                } else {
                    return Err(Error::invalid("Scatter requires indices_tensor or 3 inputs"));
                };
                let updates = if inputs.len() >= 3 && indices_tensor.is_none() { inputs[2] } else { inputs[1] };
                Ok(vec![op_scatter(inputs[0], &idx_buf, updates, *axis)?])
            }
            DagOp::YoloNms { hint } => {
                let x = one_input(inputs, "YoloNms")?;
                let num_boxes = *x.shape.first().unwrap_or(&0);
                let dets = PrePostProcessor::yolo_decode_and_nms(&x.data, num_boxes, hint, None)?;
                let mut flat = Vec::with_capacity(dets.len() * 6);
                for d in &dets {
                    flat.extend_from_slice(&[d.x1, d.y1, d.x2, d.y2, d.score, d.class_id as f32]);
                }
                Ok(vec![TensorValue::new(vec![dets.len(), 6], flat)?])
            }
            DagOp::RgbNormalize { hint } => {
                let x = one_input(inputs, "RgbNormalize")?;
                if x.shape.len() < 3 {
                    return Err(Error::invalid("RgbNormalize expects [H, W, 3] or [1, H, W, 3]"));
                }
                let h = x.shape[x.shape.len() - 3] as u32;
                let w = x.shape[x.shape.len() - 2] as u32;
                let bytes: Vec<u8> = x.data.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect();
                let out = PrePostProcessor::rgb_normalize(&bytes, w, h, hint)?;
                let shape = match hint.output_layout {
                    crate::schema::TensorLayout::Nchw => vec![1, 3, h as usize, w as usize],
                    crate::schema::TensorLayout::Nhwc => {
                        let (h_usize, w_usize) = (h as usize, w as usize);
                        if out.len() == h_usize * w_usize * 3 {
                            vec![1, h_usize, w_usize, 3]
                        } else {
                            vec![1, h_usize, out.len() / h_usize]
                        }
                    }
                };
                Ok(vec![TensorValue::new(shape, out)?])
            }
            DagOp::MelSpectrogram { hint } => {
                let x = one_input(inputs, "MelSpectrogram")?;
                let mel = PrePostProcessor::audio_mel_spectrogram(&x.data, hint)?;
                let n_mels = hint.n_mels as usize;
                let n_frames = mel.len() / n_mels.max(1);
                Ok(vec![TensorValue::new(vec![n_frames, n_mels], mel)?])
            }
        }
    }
}

fn parse_scatter_indices(raw: &[f32]) -> Result<Vec<usize>> {
    // `usize::MAX as f32` rounds up to 2^N (2^64 or 2^32), so `v >= usize::MAX as f32`
    // rejects every value that would saturate `v as usize` to `usize::MAX`.
    raw.iter()
        .map(|&v| {
            if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v >= usize::MAX as f32 {
                return Err(Error::invalid("invalid Scatter index"));
            }
            Ok(v as usize)
        })
        .collect()
}

fn one_input<'a>(inputs: &'a [&'a TensorValue], name: &str) -> Result<&'a TensorValue> {
    if inputs.len() != 1 {
        return Err(Error::invalid(format!("{name} expects 1 input, got {}", inputs.len())));
    }
    Ok(inputs[0])
}

fn compute_topo_order(dag: &HybridDag) -> Result<Vec<usize>> {
    let mut producers: BTreeMap<&str, Option<usize>> = BTreeMap::new();
    for inp in &dag.inputs {
        producers.insert(inp.name.as_str(), None);
    }
    for (idx, node) in dag.nodes.iter().enumerate() {
        for out in &node.outputs {
            if producers.insert(out.as_str(), Some(idx)).is_some() {
                return Err(Error::invalid(format!("duplicate producer for tensor '{out}'")));
            }
        }
    }
    let n = dag.nodes.len();
    let mut indegree = vec![0usize; n];
    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, node) in dag.nodes.iter().enumerate() {
        for inp in &node.inputs {
            match producers.get(inp.as_str()) {
                Some(Some(src)) => {
                    edges[*src].push(idx);
                    indegree[idx] += 1;
                }
                Some(None) => {}
                None => return Err(Error::invalid(format!("unknown input tensor '{inp}' in node '{}'", node.id))),
            }
        }
    }
    let mut q: VecDeque<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(u) = q.pop_front() {
        order.push(u);
        for &v in &edges[u] {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                q.push_back(v);
            }
        }
    }
    if order.len() != n {
        return Err(Error::invalid("HybridDag contains a cycle"));
    }
    Ok(order)
}

fn op_rms_norm(x: &TensorValue, eps: f32, weight: Option<&[f32]>) -> Result<TensorValue> {
    let dim = *x.shape.last().ok_or_else(|| Error::invalid("RmsNorm requires rank >= 1"))?;
    if dim == 0 {
        return Err(Error::invalid("RmsNorm last dimension is zero"));
    }
    if let Some(w) = weight
        && w.len() != dim
    {
        return Err(Error::invalid(format!("RmsNorm weight length {} != {dim}", w.len())));
    }
    let mut out = vec![0.0f32; x.data.len()];
    for (src, dst) in x.data.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let ss: f64 = src.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv = (1.0 / ((ss / dim as f64) + f64::from(eps)).sqrt()) as f32;
        match weight {
            Some(w) => {
                for i in 0..dim {
                    dst[i] = src[i] * inv * w[i];
                }
            }
            None => {
                for i in 0..dim {
                    dst[i] = src[i] * inv;
                }
            }
        }
    }
    TensorValue::new(x.shape.clone(), out)
}

fn op_layer_norm(x: &TensorValue, eps: f32, weight: Option<&[f32]>, bias: Option<&[f32]>) -> Result<TensorValue> {
    let dim = *x.shape.last().ok_or_else(|| Error::invalid("LayerNorm requires rank >= 1"))?;
    if dim == 0 {
        return Err(Error::invalid("LayerNorm last dimension is zero"));
    }
    if let Some(w) = weight
        && w.len() < dim
    {
        return Err(Error::invalid(format!("LayerNorm needs {dim} weights, got {}", w.len())));
    }
    if let Some(b) = bias
        && b.len() < dim
    {
        return Err(Error::invalid(format!("LayerNorm needs {dim} biases, got {}", b.len())));
    }
    let mut out = vec![0.0f32; x.data.len()];
    for (src, dst) in x.data.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mean = src.iter().map(|&v| f64::from(v)).sum::<f64>() / dim as f64;
        let var = src
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / dim as f64;
        let inv = (1.0 / (var + f64::from(eps)).sqrt()) as f32;
        let mean_f = mean as f32;
        for i in 0..dim {
            let mut v = (src[i] - mean_f) * inv;
            if let Some(w) = weight {
                v *= w[i];
            }
            if let Some(b) = bias {
                v += b[i];
            }
            dst[i] = v;
        }
    }
    TensorValue::new(x.shape.clone(), out)
}

fn op_rope(
    x: &TensorValue,
    head_dim: usize,
    rope_theta: f32,
    interleaved: bool,
    position_offset: usize,
    cos_sin: Option<&[f32]>,
) -> Result<TensorValue> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(Error::invalid("RoPE head_dim must be positive and even"));
    }
    let dim = *x.shape.last().ok_or_else(|| Error::invalid("RoPE requires rank >= 1"))?;
    if dim == 0 || !dim.is_multiple_of(head_dim) {
        return Err(Error::invalid(format!("RoPE last dim {dim} must be a positive multiple of {head_dim}")));
    }
    let half = head_dim / 2;
    let n_heads = dim / head_dim;
    let mut out = x.data.clone();
    for (pos_idx, row) in out.chunks_exact_mut(dim).enumerate() {
        let pos_u = position_offset.checked_add(pos_idx).ok_or_else(|| Error::invalid("RoPE position overflow"))?;
        let pos = pos_u as f32;
        for h in 0..n_heads {
            let slice = &mut row[h * head_dim..(h + 1) * head_dim];
            for i in 0..half {
                let (c, s) = if let Some(tbl) = cos_sin
                    && let Some(base) = pos_u
                        .checked_mul(head_dim)
                        .and_then(|b| b.checked_add(2 * i))
                        .filter(|&b| b.checked_add(1).is_some_and(|end| end < tbl.len()))
                {
                    (tbl[base], tbl[base + 1])
                } else {
                    let inv_freq = rope_theta.powf(-(2.0 * i as f32) / head_dim as f32);
                    let angle = pos * inv_freq;
                    (angle.cos(), angle.sin())
                };
                if interleaved {
                    let (a, b) = (slice[2 * i], slice[2 * i + 1]);
                    slice[2 * i] = a * c - b * s;
                    slice[2 * i + 1] = a * s + b * c;
                } else {
                    let (a, b) = (slice[i], slice[i + half]);
                    slice[i] = a * c - b * s;
                    slice[i + half] = a * s + b * c;
                }
            }
        }
    }
    TensorValue::new(x.shape.clone(), out)
}

fn op_gated_glu(inputs: &[&TensorValue], _split_dim: Option<usize>, gelu: bool, approx: bool) -> Result<TensorValue> {
    let act = |v: f32| -> f32 {
        if !gelu {
            v / (1.0 + (-v).exp())
        } else if approx {
            let c = (2.0f32 / std::f32::consts::PI).sqrt();
            0.5 * v * (1.0 + (c * (v + 0.044715 * v * v * v)).tanh())
        } else {
            0.5 * v * (1.0 + erf_f32(v * std::f32::consts::FRAC_1_SQRT_2))
        }
    };
    if inputs.len() == 2 {
        let (gate, up) = (inputs[0], inputs[1]);
        if gate.shape != up.shape {
            return Err(Error::invalid("GLU two-input shapes must match"));
        }
        let out: Vec<f32> = gate.data.iter().zip(&up.data).map(|(&g, &u)| act(g) * u).collect();
        return TensorValue::new(gate.shape.clone(), out);
    }
    let x = one_input(inputs, "GLU")?;
    let dim = *x.shape.last().ok_or_else(|| Error::invalid("GLU requires rank >= 1"))?;
    if dim == 0 || !dim.is_multiple_of(2) {
        return Err(Error::invalid("GLU last dimension must be positive and even when split from one tensor"));
    }
    let half = dim / 2;
    let mut out_shape = x.shape.clone();
    *out_shape.last_mut().unwrap() = half;
    let mut out = Vec::with_capacity(x.data.len() / 2);
    for row in x.data.chunks_exact(dim) {
        for i in 0..half {
            out.push(act(row[i]) * row[half + i]);
        }
    }
    TensorValue::new(out_shape, out)
}

/// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7).
fn erf_f32(x: f32) -> f32 {
    let sign = x.signum();
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254_829_6 + t * (-0.284_496_72 + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

fn op_softmax(x: &TensorValue, axis: i32, temperature: f32) -> Result<TensorValue> {
    let rank = x.shape.len();
    if rank == 0 {
        return Err(Error::invalid("Softmax requires rank >= 1"));
    }
    let norm_axis = if axis < 0 { (rank as i32 + axis) as usize } else { axis as usize };
    if norm_axis != rank - 1 {
        return Err(Error::invalid("Softmax currently supports last axis only"));
    }
    let dim = x.shape[rank - 1];
    if dim == 0 {
        return Err(Error::invalid("Softmax last dimension is zero"));
    }
    let mut out = Vec::with_capacity(x.data.len());
    for row in x.data.chunks_exact(dim) {
        out.extend(PrePostProcessor::softmax(row, temperature));
    }
    TensorValue::new(x.shape.clone(), out)
}

fn op_short_conv(
    x: &TensorValue,
    kernel_size: usize,
    channels: usize,
    causal: bool,
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
) -> Result<TensorValue> {
    if kernel_size == 0 || kernel_size > isize::MAX as usize || channels == 0 || !x.data.len().is_multiple_of(channels)
    {
        return Err(Error::invalid("ShortConv invalid kernel_size or channels"));
    }
    let expected_weight =
        kernel_size.checked_mul(channels).ok_or_else(|| Error::invalid("ShortConv weight size overflow"))?;
    if let Some(w) = weight
        && w.len() < expected_weight
    {
        return Err(Error::invalid(format!("ShortConv needs {expected_weight} weights, got {}", w.len())));
    }
    if let Some(b) = bias
        && b.len() < channels
    {
        return Err(Error::invalid(format!("ShortConv needs {channels} biases, got {}", b.len())));
    }
    let seq = x.data.len() / channels;
    let half = kernel_size / 2;
    let mut out = vec![0.0f32; x.data.len()];
    for t in 0..seq {
        let (k_start, k_end) = if causal {
            ((kernel_size - 1).saturating_sub(t), kernel_size)
        } else {
            (half.saturating_sub(t), seq.saturating_add(half).saturating_sub(t).min(kernel_size))
        };
        for c in 0..channels {
            let mut acc = bias.map_or(0.0f32, |b| b[c]);
            for k in k_start..k_end {
                let src_t = if causal {
                    t.checked_sub(kernel_size - 1 - k)
                } else {
                    t.checked_add(k).and_then(|v| v.checked_sub(half))
                };
                if let Some(src_t) = src_t
                    && src_t < seq
                {
                    let tap = weight.map_or(1.0 / kernel_size as f32, |w| w[k * channels + c]);
                    acc += x.data[src_t * channels + c] * tap;
                }
            }
            out[t * channels + c] = acc;
        }
    }
    TensorValue::new(x.shape.clone(), out)
}

fn op_concat(inputs: &[&TensorValue], axis: i32) -> Result<TensorValue> {
    if inputs.is_empty() {
        return Err(Error::invalid("Concat requires at least one input"));
    }
    let rank = inputs[0].shape.len();
    let ax = if axis < 0 { (rank as i32 + axis) as usize } else { axis as usize };
    if ax >= rank {
        return Err(Error::invalid("Concat axis out of bounds"));
    }
    let mut out_shape = inputs[0].shape.clone();
    out_shape[ax] = 0;
    for t in inputs {
        if t.shape.len() != rank {
            return Err(Error::invalid("Concat input ranks must match"));
        }
        for d in 0..rank {
            if d != ax && t.shape[d] != out_shape[d] {
                return Err(Error::invalid("Concat non-concat dimensions must match"));
            }
        }
        out_shape[ax] =
            out_shape[ax].checked_add(t.shape[ax]).ok_or_else(|| Error::invalid("Concat output shape overflow"))?;
    }
    let outer = out_shape[..ax]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::invalid("Concat outer shape overflow"))?;
    let inner = out_shape[ax + 1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::invalid("Concat inner shape overflow"))?;
    let total = out_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::invalid("Concat output size overflow"))?;
    let mut out = Vec::with_capacity(total);
    for o in 0..outer {
        for t in inputs {
            let span = t.shape[ax] * inner;
            out.extend_from_slice(&t.data[o * span..(o + 1) * span]);
        }
    }
    TensorValue::new(out_shape, out)
}

fn op_scatter(base: &TensorValue, indices: &[usize], updates: &TensorValue, axis: i32) -> Result<TensorValue> {
    let mut out = base.data.clone();
    if axis == 0 && base.shape.len() >= 2 {
        let row_len = base.shape[1..]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::invalid("Scatter row length overflow"))?;
        if indices.len().checked_mul(row_len) != Some(updates.data.len()) {
            return Err(Error::invalid("Scatter updates length mismatch"));
        }
        for (i, &dst_row) in indices.iter().enumerate() {
            if dst_row >= base.shape[0] {
                return Err(Error::invalid("Scatter row index out of bounds"));
            }
            let Some(start) = dst_row.checked_mul(row_len) else {
                return Err(Error::invalid("Scatter row index out of bounds"));
            };
            let Some(end) = start.checked_add(row_len).filter(|&end| end <= out.len()) else {
                return Err(Error::invalid("Scatter row index out of bounds"));
            };
            out[start..end].copy_from_slice(&updates.data[i * row_len..(i + 1) * row_len]);
        }
    } else {
        if updates.data.len() != indices.len() {
            return Err(Error::invalid("Scatter 1D updates length mismatch"));
        }
        for (&dst, &val) in indices.iter().zip(&updates.data) {
            if dst >= out.len() {
                return Err(Error::invalid("Scatter index out of bounds"));
            }
            out[dst] = val;
        }
    }
    TensorValue::new(base.shape.clone(), out)
}
