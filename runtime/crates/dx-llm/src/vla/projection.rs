// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Static row projections shared by the policy stages.

use super::file_sums::FileSums;
use super::pack::{Layout, Op, OpId, Tensors, number, optional_text_checked, read_text_checked, records};
use super::profile::{Measure, Off, Phase, VisionProfile};
use crate::{Error, Result, Timing, kernels, ms};
use dx_rt::{DType, RowInputConversion, Session, SessionPlan, Submission, Tensor, VlaRowInput};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Debug;
use std::path::{Path, PathBuf};
use std::time::Instant;

mod host_encoding;
pub(super) mod hostenc_bench;
mod mock;
pub(super) use mock::mock_projections;

const RESIDENT_LIMIT: u64 = 7 << 29;

pub(super) fn check_residency(bytes: u64) -> Result<()> {
    if bytes >= RESIDENT_LIMIT {
        return Err(Error::invalid(format!("VLA graph set exceeds the 3.5 GiB residency limit ({bytes} bytes)")));
    }
    Ok(())
}

pub(super) trait Projections: Debug + Send {
    fn step_a(&self) -> bool {
        false
    }

    fn fused(&self, id: OpId) -> bool;
    fn run(&mut self, id: OpId, op: &Op, x: &[f32], timing: &mut Timing) -> Result<Vec<f32>>;

    fn run_profiled(&mut self, id: OpId, op: &Op, x: &[f32], t: &mut Timing, p: &VisionProfile) -> Result<Vec<f32>> {
        p.measure(Phase::HostLinear, || self.run(id, op, x, t))
    }

    fn run_residual(
        &mut self,
        _id: OpId,
        _op: &Op,
        _x: &[f32],
        _residual: &[f32],
        _timing: &mut Timing,
    ) -> Result<Vec<f32>> {
        Err(Error::invalid("residual-fused NPU graphs require --npu-step-a"))
    }

    fn run_residual_profiled(
        &mut self,
        id: OpId,
        op: &Op,
        x: &[f32],
        residual: &[f32],
        t: &mut Timing,
        p: &VisionProfile,
    ) -> Result<Vec<f32>> {
        p.measure(Phase::HostLinear, || self.run_residual(id, op, x, residual, t))
    }

    fn embed_tokens(&mut self, _tokens: &[u32], _width: usize, _timing: &mut Timing) -> Result<Vec<f32>> {
        Err(Error::invalid("NPU token embedding requires --npu-step-a"))
    }
}

#[derive(Debug)]
pub(super) struct Matrices {
    weights: Tensors,
    index: Vec<Option<usize>>,
}

impl Matrices {
    pub fn open(path: &Path, layout: &Layout, load: impl Fn(OpId, &Op) -> bool) -> Result<Self> {
        Self::open_checked(path, layout, load, None)
    }

    pub fn open_checked(
        path: &Path,
        layout: &Layout,
        load: impl Fn(OpId, &Op) -> bool,
        sums: Option<&FileSums>,
    ) -> Result<Self> {
        let mut expected = Vec::new();
        let index = layout
            .ops
            .iter()
            .enumerate()
            .map(|(id, op)| {
                load(id, op).then(|| {
                    let i = expected.len();
                    expected.push((op.name.as_str(), op.input * op.output));
                    i
                })
            })
            .collect();
        Ok(Self { weights: Tensors::open_checked(path, expected, sums)?, index })
    }
}

impl Projections for Matrices {
    fn fused(&self, _id: OpId) -> bool {
        false
    }

    fn run(&mut self, id: OpId, op: &Op, x: &[f32], _timing: &mut Timing) -> Result<Vec<f32>> {
        let weights =
            &self.weights[self.index[id].ok_or_else(|| Error::invalid(format!("missing weights for {}", op.name)))?];
        let mut y = vec![0.0; x.len() / op.input * op.output];
        let run_row = |(out, row): (&mut [f32], &[f32])| {
            for (v, w) in out.iter_mut().zip(weights.chunks_exact(op.input)) {
                *v = kernels::dot(row, w);
            }
        };
        if y.len() > op.output {
            y.par_chunks_exact_mut(op.output).zip(x.par_chunks_exact(op.input)).for_each(run_row);
        } else {
            run_row((&mut y, x));
        }
        Ok(y)
    }
}

#[derive(Debug)]
struct Tile {
    path: PathBuf,
    output: usize,
    padded: usize,
}

#[derive(Debug, Default)]
struct Graph {
    rows: usize,
    first: usize,
    group: Option<usize>,
    tiles: Vec<Tile>,
    scale_at: Option<usize>,
    /// One conversion per tile for a two-plane projection.
    conversions: Vec<RowInputConversion>,
    encoded: Vec<VlaRowInput>,
    transfer_bytes: Option<(usize, usize)>,
}

#[derive(Debug)]
struct Manifest {
    graphs: Vec<Graph>,
    small: Vec<bool>,
    scale_count: usize,
    twoplane: HashSet<OpId>,
}

impl Manifest {
    fn parse(layout: &Layout, dir: &Path, linear: &str, fused: &str, map: &str, twoplane: &str) -> Result<Self> {
        let ids: HashMap<_, _> = layout.ops.iter().enumerate().map(|(i, op)| (op.name.as_str(), i)).collect();
        let mut remap = HashMap::new();
        for (line, row) in records(map) {
            if !(2..=3).contains(&row.len())
                || remap.insert(row[0], row[1]).is_some()
                || row.get(2).is_some_and(|s| !matches!(*s, "4" | "8"))
            {
                return Err(Error::invalid(format!("invalid graph_map.txt line {line}")));
            }
        }
        let mut plan = Self {
            graphs: (0..layout.ops.len()).map(|_| Graph::default()).collect(),
            small: vec![false; layout.ops.len()],
            scale_count: 0,
            twoplane: HashSet::new(),
        };
        let mut names = HashSet::new();
        let mut variants: Vec<BTreeMap<usize, Graph>> = (0..layout.ops.len()).map(|_| BTreeMap::new()).collect();
        let mut scale_at = vec![None; layout.ops.len()];
        for (text, fused, file) in [(linear, false, "prefill.txt"), (fused, true, "ffn.txt")] {
            for (line, row) in records(text) {
                let invalid = || Error::invalid(format!("invalid {file} line {line}"));
                let [op, graph, rows, input, output, padded] = row[..] else { return Err(invalid()) };
                let id = *ids.get(op).ok_or_else(invalid)?;
                let spec = &layout.ops[id];
                let rows = number(rows, "graph rows")?;
                let input: usize = number(input, "graph input")?;
                let output: usize = number(output, "tile output")?;
                let padded = number(padded, "padded tile output")?;
                let g = variants[id].entry(rows).or_insert_with(|| Graph { rows, ..Graph::default() });
                if spec.fused != fused
                    || (spec.rows != rows && !(layout.vision_live_rows(id).is_some() && matches!(rows, 256 | 512)))
                    || spec.input != input
                    || output == 0
                    || output > spec.output
                    || !(output..=output + 127).contains(&padded)
                    || graph.is_empty()
                    || !graph.bytes().all(|x| x.is_ascii_alphanumeric() || x == b'_')
                    || !names.insert(graph)
                    || g.tiles.len() == 3
                {
                    return Err(invalid());
                }
                if scale_at[id].is_none() && !fused {
                    scale_at[id] = Some(plan.scale_count);
                    plan.scale_count += spec.input + spec.output;
                }
                let path = match remap.remove(graph) {
                    Some(file) => dir.join(file),
                    None => dir.join(format!("{graph}.dxnn")),
                };
                g.tiles.push(Tile { path, output, padded });
            }
        }
        if !remap.is_empty() {
            return Err(Error::invalid("graph_map.txt refers to an undeclared graph"));
        }
        for (id, mut variants) in variants.into_iter().enumerate() {
            let op = &layout.ops[id];
            for graph in variants.values() {
                if graph.tiles.iter().map(|tile| tile.output).sum::<usize>() != op.output {
                    return Err(Error::invalid(format!(
                        "wrong output tile coverage for {} at {} rows",
                        op.name, graph.rows
                    )));
                }
            }
            let live = layout.vision_live_rows(id).unwrap_or(op.rows);
            let rows = variants.range(..=live).next_back().map_or(op.rows, |(&rows, _)| rows);
            if let Some(mut graph) = variants.remove(&rows) {
                graph.scale_at = scale_at[id];
                plan.graphs[id] = graph;
            }
        }
        let mut replaced = HashSet::new();
        let ffns = layout
            .vision
            .iter()
            .chain(&layout.prefix)
            .map(|layer| &layer.ffn)
            .chain(layout.expert.iter().map(|layer| &layer.ffn));
        for ffn in ffns {
            if !plan.graphs[ffn.fused].tiles.is_empty() {
                replaced.extend([ffn.up, ffn.down]);
                plan.graphs[ffn.up].tiles.clear();
                plan.graphs[ffn.down].tiles.clear();
            }
        }
        for (id, (op, g)) in layout.ops.iter().zip(&plan.graphs).enumerate() {
            if !op.fused && g.tiles.is_empty() && !replaced.contains(&id) {
                if !op.host_allowed {
                    return Err(Error::invalid(format!("missing graph for {}", op.name)));
                }
                plan.small[id] = true;
            }
        }
        for (line, row) in records(twoplane) {
            let invalid = |reason: &str| Error::invalid(format!("twoplane.txt line {line}: {reason}"));
            let [name] = row[..] else { return Err(invalid("expected one op name")) };
            let id = *ids.get(name).ok_or_else(|| invalid(&format!("unknown op {name}")))?;
            if layout.ops[id].fused || plan.graphs[id].tiles.is_empty() {
                return Err(invalid(&format!("{name} must be an unfused NPU projection")));
            }
            plan.twoplane.insert(id);
        }
        Ok(plan)
    }

    fn open(pack: &Path, dir: &Path, layout: &Layout, sums: Option<&FileSums>) -> Result<Self> {
        Self::parse(
            layout,
            dir,
            &read_text_checked(&pack.join("prefill.txt"), sums)?,
            &optional_text_checked(&pack.join("ffn.txt"), sums)?,
            &optional_text_checked(&pack.join("graph_map.txt"), sums)?,
            &optional_text_checked(&pack.join("twoplane.txt"), sums)?,
        )
    }

    fn load(mut self, layout: &Layout) -> Result<(Session, Vec<Graph>)> {
        let (mut paths, mut groups) = (Vec::new(), Vec::new());
        for (id, (g, op)) in self.graphs.iter_mut().zip(&layout.ops).enumerate() {
            g.first = paths.len();
            let (mut input_bytes, mut outputs) = (0, 0u64);
            let mut output_extent = 0;
            let mut shared_input = None;
            let twoplane = self.twoplane.contains(&id);
            for tile in &g.tiles {
                let (model, encoder) = dx_rt::inspect_vla_row(&tile.path, op.input)?;
                let model = if twoplane && encoder.is_none() {
                    let (model, conversion) = dx_rt::inspect_row_conversion(&tile.path).map_err(|e| {
                        Error::new(e.kind, format!("twoplane.txt op {} ({}): {e}", op.name, tile.path.display()))
                    })?;
                    g.conversions.push(conversion);
                    model
                } else {
                    model
                };
                let input_ok = match &encoder {
                    Some(VlaRowInput::Single(_)) => !op.fused && !twoplane,
                    Some(VlaRowInput::Projection2 { .. }) => !op.fused && twoplane,
                    None => matches!(model.inputs.as_slice(), [t] if t.dtype == DType::F32
                        && t.batch == 1 && t.rows == g.rows && t.channels == op.input),
                };
                if let Some(encoder) = encoder {
                    g.encoded.push(encoder);
                }
                let matches = |t: &Tensor, channels| {
                    t.dtype == DType::F32 && t.batch == 1 && t.rows == g.rows && t.channels == channels
                };
                if !input_ok || !matches!(model.outputs.as_slice(), [t] if matches(t, tile.padded)) {
                    return Err(Error::invalid(format!("unexpected row graph I/O in {}", tile.path.display())));
                }
                input_bytes = model.input_bytes;
                let input = (input_bytes, model.inputs.into_iter().next().unwrap());
                if shared_input.as_ref().is_some_and(|previous| *previous != input) {
                    return Err(Error::invalid(format!("tiles for {} must share identical input encoding", op.name)));
                }
                shared_input = Some(input);
                output_extent = outputs + u64::from(model.output_bytes);
                outputs += u64::from(model.output_arena);
                paths.push(tile.path.as_path());
            }
            g.transfer_bytes = Some((input_bytes as usize, output_extent as usize));
            if g.tiles.len() > 1 && (g.encoded.is_empty() || g.encoded.windows(2).all(|w| w[0] == w[1])) {
                g.group = Some(groups.len());
                groups.push((g.first, g.tiles.len()));
            }
        }
        let plan = SessionPlan::open(&paths)?;
        check_residency(plan.memory_for(Submission::Automatic, &groups, None)?.device_bytes())?;
        let device = plan.load_with_groups(Submission::Automatic, dx_rt::DEFAULT_SPIN_US, &groups)?;
        check_residency(device.residency().device_bytes)?;
        Ok((device, self.graphs))
    }
}

/// Resolved paths of all graph tiles selected by the pack's text manifests.
pub(super) fn graph_paths(pack: &Path, dir: &Path, layout: &Layout) -> Result<Vec<PathBuf>> {
    let plan = Manifest::open(pack, dir, layout, None)?;
    Ok(plan.graphs.into_iter().flat_map(|g| g.tiles.into_iter().map(|t| t.path)).collect())
}

trait RowDevice: Debug + Send {
    /// Execute all tiles as usual, or one tile for a tile-specific residual.
    fn rows(&mut self, graph: &Graph, tile: Option<usize>, input: &[f32], output: &mut [f32]) -> Result<u64>;

    fn encoded_rows(
        &mut self,
        _graph: &Graph,
        _tile: Option<usize>,
        _input: &[u8],
        _output: &mut [f32],
    ) -> Result<u64> {
        Err(Error::invalid("FORMATTED INT8 row graphs require an encoded device input"))
    }
}

impl RowDevice for Session {
    fn rows(&mut self, graph: &Graph, tile: Option<usize>, input: &[f32], output: &mut [f32]) -> Result<u64> {
        match (tile, graph.group) {
            (None, Some(group)) => self.run_group_f32_rows(group, input, output),
            _ => Ok(u64::from(self.run_f32_rows(graph.first + tile.unwrap_or(0), input, output)?.inf_time)),
        }
    }

    fn encoded_rows(&mut self, graph: &Graph, tile: Option<usize>, input: &[u8], output: &mut [f32]) -> Result<u64> {
        let fill = |_: &dx_rt::Model, dma: &mut [u8]| {
            dma.copy_from_slice(input);
            Ok(())
        };
        let mut output = bytemuck::cast_slice_mut(output);
        if let (None, Some(group)) = (tile, graph.group) {
            let (us, ()) = self.run_group_with(group, fill, |models, dma, offsets| {
                for (m, &at) in models.iter().zip(offsets) {
                    let (tile, rest) = output.split_at_mut(m.output_bytes as usize);
                    tile.copy_from_slice(&dma[at..at + tile.len()]);
                    output = rest;
                }
                Ok(())
            })?;
            return Ok(us);
        }
        let (response, ()) = self.run_raw_with(graph.first + tile.unwrap_or(0), fill, |_, dma| {
            output.copy_from_slice(dma);
            Ok(())
        })?;
        Ok(u64::from(response.inf_time))
    }
}

fn submit_rows(
    device: &mut impl RowDevice,
    graph: &Graph,
    tile: Option<usize>,
    input: &[f32],
    output: &mut [f32],
    timing: &mut Timing,
) -> Result<()> {
    let start = Instant::now();
    timing.device += device.rows(graph, tile, input, output)? as f64 / 1000.0;
    timing.runtime += ms(start);
    Ok(())
}

#[derive(Debug)]
pub(super) struct DeviceProjections<D = Session> {
    device: D,
    graphs: Vec<Graph>,
    scales: Vec<f32>,
    small: Matrices,
    scratch: RowScratch,
}

impl DeviceProjections {
    pub fn open(pack: &Path, dir: &Path, layout: &Layout, sums: Option<&FileSums>) -> Result<Self> {
        let plan = Manifest::open(pack, dir, layout, sums)?;
        let mut seen = HashSet::new();
        let graph_paths: Vec<&Path> = plan
            .graphs
            .iter()
            .flat_map(|g| g.tiles.iter().map(|t| t.path.as_path()))
            .filter(|p| seen.insert(*p))
            .collect();
        if let Some(sums) = sums {
            sums.check_optional_file(&pack.join("quant.json"))?;
            sums.check_files_par(&graph_paths)?;
        }
        crate::check_quant(pack, &[dir], graph_paths.iter().copied())?;
        let scales_path = pack.join("scales_prefill.f32");
        let scales = crate::pack::positive_checked(&scales_path, plan.scale_count, |bytes| {
            sums.map_or(Ok(()), |s| s.check(&scales_path, bytes))
        })?;
        let small = Matrices::open_checked(&pack.join("small.f32"), layout, |id, _| plan.small[id], sums)?;
        let (device, graphs) = plan.load(layout)?;
        Ok(Self { device, graphs, scales, small, scratch: RowScratch::default() })
    }
}

impl<D: RowDevice> Projections for DeviceProjections<D> {
    fn fused(&self, id: OpId) -> bool {
        !self.graphs[id].tiles.is_empty()
    }

    fn run(&mut self, id: OpId, op: &Op, x: &[f32], timing: &mut Timing) -> Result<Vec<f32>> {
        self.run_rows(id, op, x, timing, &Off)
    }

    fn run_profiled(&mut self, id: OpId, op: &Op, x: &[f32], t: &mut Timing, p: &VisionProfile) -> Result<Vec<f32>> {
        self.run_rows(id, op, x, t, p)
    }
}

impl<D> DeviceProjections<D> {
    fn run_rows(&mut self, id: OpId, op: &Op, x: &[f32], timing: &mut Timing, p: &impl Measure) -> Result<Vec<f32>>
    where
        D: RowDevice,
    {
        let graph = &self.graphs[id];
        if graph.tiles.is_empty() {
            return p.measure(Phase::HostLinear, || self.small.run(id, op, x, timing));
        }
        let scales = graph.scale_at.map(|at| &self.scales[at..at + op.input + op.output]);
        self.scratch.run(&mut self.device, graph, op, scales, x, timing, p)
    }
}

#[derive(Debug, Default)]
struct RowScratch {
    input: Vec<f32>,
    output: Vec<f32>,
    gains: Vec<f32>,
    residual: Vec<f32>,
    residual_gains: Vec<f32>,
    encoded: Vec<u8>,
    row_band: Vec<u8>,
}

fn normalize_batch(x: &[f32], dest: &mut [f32], gains: &mut [f32], scale: &[f32]) {
    let width = scale.len();
    let normalize = |((row, out), gain): ((&[f32], &mut [f32]), &mut f32)| {
        *gain = kernels::normalize(row, scale, out);
    };
    if x.len() >= 256 * 1024 {
        let live = x.len() / width;
        x.par_chunks_exact(width)
            .zip(dest[..x.len()].par_chunks_exact_mut(width))
            .zip(gains[..live].par_iter_mut())
            .with_min_len(16)
            .for_each(normalize);
    } else {
        x.chunks_exact(width).zip(dest.chunks_exact_mut(width)).zip(gains).for_each(normalize);
    }
}

fn collect_tile(
    y: &mut [f32],
    src: &[f32],
    tile: &Tile,
    width: usize,
    channel: usize,
    gain: &[f32],
    scale: Option<&[f32]>,
) {
    let collect = |((dest, row), &gain): ((&mut [f32], &[f32]), &f32)| {
        let dest = &mut dest[channel..channel + tile.output];
        let row = &row[..tile.output];
        if let Some(scale) = scale {
            for ((v, &q), &s) in dest.iter_mut().zip(row).zip(scale) {
                *v = q * (s * gain);
            }
        } else {
            dest.copy_from_slice(row);
        }
    };
    if y.len() >= 1024 * 1024 {
        let rows = y.len() / width;
        y.par_chunks_exact_mut(width)
            .zip(src[..rows * tile.padded].par_chunks_exact(tile.padded))
            .zip(&gain[..rows])
            .with_min_len(16)
            .for_each(collect);
    } else {
        y.chunks_exact_mut(width).zip(src.chunks_exact(tile.padded)).zip(gain).for_each(collect);
    }
}

impl RowScratch {
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        device: &mut impl RowDevice,
        graph: &Graph,
        op: &Op,
        scales: Option<&[f32]>,
        x: &[f32],
        t: &mut Timing,
        p: &impl Measure,
    ) -> Result<Vec<f32>> {
        if !graph.encoded.is_empty() {
            return self.run_encoded(device, graph, op, scales, x, t, p);
        }
        let (i, o, rows) = (op.input, op.output, graph.rows);
        // A two-plane projection keeps the first output in graph units until recombination.
        let single_pass_scales = scales.filter(|_| graph.conversions.is_empty());
        let mut result = p.measure(Phase::Copy, || {
            self.input.resize(i * rows, 0.0);
            self.output.resize(rows * graph.tiles.iter().map(|tile| tile.padded).sum::<usize>(), 0.0);
            self.gains.resize(rows, 1.0);
            vec![0.0; x.len() / i * o]
        });
        for (x, y) in x.chunks(i * rows).zip(result.chunks_mut(o * rows)) {
            if let Some(scales) = scales {
                p.measure(Phase::Normalize, || {
                    normalize_batch(x, &mut self.input, &mut self.gains, &scales[..i]);
                });
            } else {
                p.measure(Phase::Copy, || self.input[..x.len()].copy_from_slice(x));
            }
            p.measure(Phase::Copy, || self.input[x.len()..].fill(0.0));
            let (input, output) = graph.transfer_bytes.unwrap_or((
                std::mem::size_of_val(self.input.as_slice()),
                std::mem::size_of_val(self.output.as_slice()),
            ));
            p.graph(input, output);
            submit_rows(device, graph, None, &self.input, &mut self.output, t)?;
            p.measure(if single_pass_scales.is_some() { Phase::Scale } else { Phase::Copy }, || {
                let (mut offset, mut channel) = (0, 0);
                for tile in &graph.tiles {
                    let end = offset + rows * tile.padded;
                    collect_tile(
                        y,
                        &self.output[offset..end],
                        tile,
                        o,
                        channel,
                        &self.gains,
                        single_pass_scales.map(|s| &s[i + channel..]),
                    );
                    offset = end;
                    channel += tile.output;
                }
            });
            if !graph.conversions.is_empty() {
                let out_scales = &scales.expect("two-plane ops have projection scales")[i..];
                // The residual pass is one more submission of the same graph (per distinct input conversion).
                p.graph(input, output);
                self.correct(device, graph, op, y, out_scales, t)?;
            }
        }
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_encoded(
        &mut self,
        device: &mut impl RowDevice,
        graph: &Graph,
        op: &Op,
        scales: Option<&[f32]>,
        x: &[f32],
        t: &mut Timing,
        p: &impl Measure,
    ) -> Result<Vec<f32>> {
        let (i, o, rows) = (op.input, op.output, graph.rows);
        let shared = graph.group.is_some() || graph.tiles.len() == 1;
        let direct = matches!(&graph.tiles[..], [tile] if tile.padded == o);
        let mut result = p.measure(Phase::Copy, || {
            if !direct || !x.len().is_multiple_of(i * rows) {
                let widths = graph.tiles.iter().map(|tile| tile.padded);
                let width = if shared { widths.sum() } else { widths.max().unwrap_or(0) };
                self.output.resize(rows * width, 0.0);
            }
            vec![0.0; x.len() / i * o]
        });
        let input_scale = scales.map(|s| &s[..i]);
        for (x, y) in x.chunks(i * rows).zip(result.chunks_mut(o * rows)) {
            let mut submit = |tile, input: &[u8], output: &mut [f32], extent| {
                p.graph(input.len(), extent);
                let start = Instant::now();
                t.device += device.encoded_rows(graph, tile, input, output)? as f64 / 1000.0;
                t.runtime += ms(start);
                Ok::<_, Error>(())
            };
            if shared {
                p.measure(Phase::Encode, || self.prepare_encoded(&graph.encoded[0], x, i, rows, input_scale, false));
                // A complete unpadded tile already has the caller's row stride.
                if direct && y.len() == rows * o {
                    let extent = graph.transfer_bytes.map_or(y.len() * 4, |(_, o)| o);
                    submit(None, &self.encoded, y, extent)?;
                    if let Some(s) = scales {
                        p.measure(Phase::Scale, || {
                            let scale = |(row, &gain): (&mut [f32], &f32)| {
                                for (v, &s) in row.iter_mut().zip(&s[i..]) {
                                    *v *= s * gain;
                                }
                            };
                            if y.len() >= 1024 * 1024 {
                                y.par_chunks_exact_mut(o).zip(&self.gains).with_min_len(16).for_each(scale);
                            } else {
                                y.chunks_exact_mut(o).zip(&self.gains).for_each(scale);
                            }
                        });
                    }
                    continue;
                }
                let extent = graph.transfer_bytes.map_or(self.output.len() * 4, |(_, o)| o);
                submit(None, &self.encoded, &mut self.output, extent)?;
            }
            let (mut offset, mut channel) = (0, 0);
            for (index, tile) in graph.tiles.iter().enumerate() {
                let end = offset + rows * tile.padded;
                if !shared {
                    if index == 0 || graph.encoded[index] != graph.encoded[index - 1] {
                        p.measure(Phase::Encode, || {
                            self.prepare_encoded(&graph.encoded[index], x, i, rows, input_scale, index != 0);
                        });
                    }
                    submit(Some(index), &self.encoded, &mut self.output[..end], end * 4)?;
                }
                p.measure(if scales.is_some() { Phase::Scale } else { Phase::Copy }, || {
                    collect_tile(
                        y,
                        &self.output[offset..end],
                        tile,
                        o,
                        channel,
                        &self.gains,
                        scales.map(|s| &s[i + channel..]),
                    );
                });
                if shared {
                    offset = end;
                }
                channel += tile.output;
            }
        }
        Ok(result)
    }

    fn prepare_residual(&mut self, conversion: RowInputConversion, input: usize, live_rows: usize) {
        let RowInputConversion { inv, off, radius } = conversion;
        self.residual.resize(self.input.len(), 0.0);
        self.residual_gains.resize(live_rows, 0.0);
        let (live, pad) = self.residual.split_at_mut(live_rows * input);
        pad.fill(0.0);
        for ((row, dest), gain) in
            self.input.chunks_exact(input).zip(live.chunks_exact_mut(input)).zip(&mut self.residual_gains)
        {
            let mut peak = 0.0f32;
            for (r, &u) in dest.iter_mut().zip(row) {
                let product = kernels::fp24_mul(kernels::fp24_trunc(u), inv);
                let q = kernels::fp24_round_wide(f64::from(product) + f64::from(off))
                    .round_ties_even()
                    .clamp(-128.0, 127.0);
                *r = u - (q - off) / inv;
                peak = peak.max(r.abs());
            }
            *gain = peak / radius;
            if *gain != 0.0 {
                for r in dest {
                    *r = (*r / *gain).clamp(-radius, radius);
                }
            }
        }
    }

    fn correct(
        &mut self,
        device: &mut impl RowDevice,
        graph: &Graph,
        op: &Op,
        y: &mut [f32],
        out_scales: &[f32],
        t: &mut Timing,
    ) -> Result<()> {
        let live_rows = y.len() / op.output;
        let conversion = graph.conversions[0];
        let shared = graph.conversions[1..].iter().all(|&q| q == conversion);
        if shared {
            self.prepare_residual(conversion, op.input, live_rows);
            submit_rows(device, graph, None, &self.residual, &mut self.output, t)?;
        }
        let (mut offset, mut channel) = (0, 0);
        for (index, tile) in graph.tiles.iter().enumerate() {
            // The chosen row graph may be a larger copy than the op's declared rows.
            let end = offset + graph.rows * tile.padded;
            if !shared {
                self.prepare_residual(graph.conversions[index], op.input, live_rows);
                submit_rows(device, graph, Some(index), &self.residual, &mut self.output[offset..end], t)?;
            }
            let src = self.output[offset..end].chunks_exact(tile.padded);
            let scales = &out_scales[channel..channel + tile.output];
            for (((dest, row), &gain), &g2) in
                y.chunks_exact_mut(op.output).zip(src).zip(&self.gains).zip(&self.residual_gains)
            {
                let dest = &mut dest[channel..channel + tile.output];
                for ((v, &correction), &scale) in dest.iter_mut().zip(row).zip(scales) {
                    *v = (*v + g2 * correction) * (scale * gain);
                }
            }
            offset = end;
            channel += tile.output;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vla::file_sums::{FILE_SUMS, sha256_hex};
    use crate::vla::pack::Config;
    use crate::vla::tests::{TINY, TestDir, tensor_file};
    use crate::vla::{CHUNK_ROWS, Image, InferenceOptions, Observation, Runner, Vla, Weights, seeded_noise};
    use std::fmt::Write as _;

    #[derive(Debug, Default)]
    struct MockRows {
        inputs: Vec<Vec<f32>>,
    }

    impl RowDevice for MockRows {
        fn rows(&mut self, graph: &Graph, tile: Option<usize>, input: &[f32], output: &mut [f32]) -> Result<u64> {
            assert!(tile.is_none());
            self.inputs.push(input.to_vec());
            let mut at = 0;
            for (i, tile) in graph.tiles.iter().enumerate() {
                let end = at + input.len() / 2 * tile.padded;
                for (x, y) in input.as_chunks::<2>().0.iter().zip(output[at..end].chunks_exact_mut(tile.padded)) {
                    y.fill(900.0);
                    y[0] = x[0] + i as f32 * x[1];
                }
                at = end;
            }
            Ok(16)
        }
    }

    #[test]
    fn device_rows_pad_action_tokens_and_discard_pad_outputs() {
        let mut mock = MockRows::default();
        let mut scratch = RowScratch::default();
        let op = Op {
            name: "test_action".into(),
            input: 2,
            output: 2,
            rows: 64,
            bias: None,
            fused: false,
            host_allowed: false,
        };
        let graph = Graph {
            rows: op.rows,
            tiles: vec![
                Tile { path: "a.dxnn".into(), output: 1, padded: 4 },
                Tile { path: "b.dxnn".into(), output: 1, padded: 4 },
            ],
            ..Graph::default()
        };
        let x: Vec<_> = (1..=50).flat_map(|i| [i as f32, -2.0]).collect();
        let mut timing = Timing::default();
        // Prefill a full scratch buffer before the short submission.
        scratch.run(&mut mock, &graph, &op, None, &[1.0; 128], &mut timing, &Off).unwrap();
        let y = scratch.run(&mut mock, &graph, &op, Some(&[2.0, 0.5, 0.25, 0.5]), &x, &mut timing, &Off).unwrap();
        assert_eq!(mock.inputs[1].len(), 64 * 2);
        assert_eq!(mock.inputs[1][100..], [0.0; 28]);
        assert_eq!(y.len(), 50 * 2);
        for (row, (&first, &second)) in (1..=50).zip(y.iter().step_by(2).zip(y.iter().skip(1).step_by(2))) {
            assert!((first - row as f32 * 0.5).abs() < 1e-5);
            assert!((second - (row as f32 - 0.5)).abs() < 1e-5);
        }
        assert_eq!(timing.device, 0.032);
    }

    #[test]
    fn full_smolvla_prefix_uses_two_128_row_submissions() {
        let mut mock = MockRows::default();
        let mut scratch = RowScratch::default();
        let op = Op {
            name: "test_prefix".into(),
            input: 2,
            output: 1,
            rows: 128,
            bias: None,
            fused: false,
            host_allowed: false,
        };
        let graph = Graph {
            rows: op.rows,
            tiles: vec![Tile { path: "prefix.dxnn".into(), output: 1, padded: 1 }],
            ..Graph::default()
        };
        let x = (0..241).flat_map(|i| [i as f32, -1.0]).collect::<Vec<_>>();
        let y = scratch.run(&mut mock, &graph, &op, None, &x, &mut Timing::default(), &Off).unwrap();
        assert_eq!(mock.inputs.len(), 2);
        assert_eq!(mock.inputs[0], x[..256]);
        assert_eq!(mock.inputs[1][..226], x[256..]);
        assert_eq!(mock.inputs[1][226..], [0.0; 30]);
        assert_eq!(y, (0..241).map(|i| i as f32).collect::<Vec<_>>());
    }

    const WEIGHTS: [[f32; 4]; 4] =
        [[1.25, -0.75, 0.5, 1.5], [-0.5, 0.25, 1.75, -1.0], [0.875, 1.25, -0.25, 0.5], [0.25, -1.0, 0.75, 0.5]];

    fn conversion(inv: f32, off: f32) -> RowInputConversion {
        let radius = ((128.0 + off) / inv).min((127.0 - off) / inv);
        RowInputConversion { inv, off, radius }
    }

    fn mock_dequantize(x: f32, conversion: RowInputConversion) -> f64 {
        // Model the FP24 grid independently of the runtime's bitwise rounding helpers.
        let step = |x: f64| {
            let exponent = ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
            2.0f64.powi(exponent.max(-126) - 15)
        };
        let round = |x: f64| (x / step(x)).round_ties_even() * step(x);
        let (inv, off) = (f64::from(conversion.inv), f64::from(conversion.off));
        let x = f64::from(x);
        let truncated = (x / step(x)).trunc() * step(x);
        let q = round(round(truncated * inv) + off).round_ties_even().clamp(-128.0, 127.0);
        (q - off) / inv
    }

    fn dot(x: [f64; 4], weights: [f32; 4]) -> f64 {
        x.into_iter().zip(weights).map(|(x, w)| x * f64::from(w)).sum()
    }

    #[derive(Debug)]
    struct QuantizedRows {
        conversions: Vec<RowInputConversion>,
        calls: Vec<(Option<usize>, Vec<f32>)>,
    }

    impl RowDevice for QuantizedRows {
        fn rows(
            &mut self,
            graph: &Graph,
            selected: Option<usize>,
            input: &[f32],
            mut output: &mut [f32],
        ) -> Result<u64> {
            self.calls.push((selected, input.to_vec()));
            let (mut channel, mut us) = (0, 0);
            for (i, tile) in graph.tiles.iter().enumerate() {
                let weights = &WEIGHTS[channel..channel + tile.output];
                channel += tile.output;
                if selected.is_some_and(|s| s != i) {
                    continue;
                }
                let (tile_out, rest) = output.split_at_mut(input.len() / 4 * tile.padded);
                output = rest;
                for (x, y) in input.as_chunks::<4>().0.iter().zip(tile_out.chunks_exact_mut(tile.padded)) {
                    let dequantized = x.map(|x| mock_dequantize(x, self.conversions[i]));
                    y.fill(999.0);
                    for (dst, &w) in y.iter_mut().zip(weights) {
                        *dst = dot(dequantized, w) as f32;
                    }
                }
                us += 1000;
            }
            assert!(output.is_empty());
            Ok(us)
        }
    }

    fn tiled_projection(conversions: Vec<RowInputConversion>) -> (Op, Graph) {
        let op =
            Op { name: "test".into(), input: 4, output: 4, rows: 4, bias: None, fused: false, host_allowed: false };
        let graph = Graph {
            rows: op.rows,
            group: Some(0),
            tiles: vec![
                Tile { path: "a.dxnn".into(), output: 1, padded: 2 },
                Tile { path: "b.dxnn".into(), output: 3, padded: 4 },
            ],
            conversions,
            ..Graph::default()
        };
        (op, graph)
    }

    fn reference(x: &[f32], scales: &[f32; 8]) -> Vec<f32> {
        x.as_chunks::<4>()
            .0
            .iter()
            .flat_map(|row| {
                let scaled = std::array::from_fn(|i| f64::from(row[i]) * f64::from(scales[i]));
                std::array::from_fn::<_, 4, _>(|i| (dot(scaled, WEIGHTS[i]) * f64::from(scales[4 + i])) as f32)
            })
            .collect()
    }

    fn relative_error(result: &[f32], expected: &[f32]) -> f64 {
        let norm = |x: f32| f64::from(x).powi(2);
        (result.iter().zip(expected).map(|(&y, &x)| norm(y - x)).sum::<f64>()
            / expected.iter().map(|&x| norm(x)).sum::<f64>())
        .sqrt()
    }

    #[test]
    fn two_plane_reconstructs_fp32_and_keeps_unlisted_output_bits() {
        let grid = conversion(127.498_05, -0.501_937_87);
        let (op, mut graph) = tiled_projection(vec![grid; 2]);
        let scales = [1.0, 0.5, 1.125, 0.875, 0.75, 0.8, 1.5, 2.0];
        // The second value of the first row is a code tie after FP24 rounding.
        let mut x = vec![1.0, 2.0 * 2.354_564_7e-2, -0.38, 0.113];
        for i in 1..9 {
            let gain = 0.75 + i as f32 / 4.0;
            x.extend([gain, (0.303 * i as f32 - 1.1) * gain, -0.683 * gain, (0.82 - 0.164 * i as f32) * gain]);
        }
        let expected = reference(&x, &scales);
        let mut mock = QuantizedRows { conversions: vec![grid; 2], calls: Vec::new() };
        let mut scratch = RowScratch::default();
        let mut timing = Timing::default();
        let two = scratch.run(&mut mock, &graph, &op, Some(&scales), &x, &mut timing, &Off).unwrap();
        assert!(relative_error(&two, &expected) <= 2.0f64.powi(-15), "{}", relative_error(&two, &expected));
        assert_eq!(mock.calls.len(), 6);
        assert!(mock.calls.iter().all(|(tile, _)| tile.is_none()));
        assert_eq!(mock.calls[5].1[4..], [0.0; 12]);
        assert_eq!(timing.device, 12.0);
        assert!(timing.runtime > 0.0);

        graph.conversions.clear();
        mock.calls.clear();
        let one = scratch.run(&mut mock, &graph, &op, Some(&scales), &x, &mut Timing::default(), &Off).unwrap();
        let error = relative_error(&one, &expected);
        assert!((2.0f64.powi(-9)..2.0f64.powi(-7)).contains(&error), "{error}");
        assert_eq!(mock.calls.len(), 3);
        let legacy_bits: Vec<_> = x
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|row| {
                let mut normalized = [0.0; 4];
                let gain = kernels::normalize(row, &scales[..4], &mut normalized);
                let decoded = normalized.map(|x| mock_dequantize(x, grid));
                std::array::from_fn::<_, 4, _>(|i| {
                    let q = dot(decoded, WEIGHTS[i]) as f32;
                    (q * (scales[4 + i] * gain)).to_bits()
                })
            })
            .collect();
        assert_eq!(one.into_iter().map(f32::to_bits).collect::<Vec<_>>(), legacy_bits);
    }

    #[test]
    fn two_plane_recovers_asymmetric_clipping_per_tile() {
        let symmetric = conversion(127.498_05, -0.501_937_87);
        let asymmetric = conversion(151.847_66, -24.851_563);
        let (op, mut graph) = tiled_projection(vec![symmetric, asymmetric]);
        let x = [-1.0, 0.23, -0.675, 0.59];
        let scales = [1.0; 8];
        let expected = reference(&x, &scales);
        let mut mock = QuantizedRows { conversions: graph.conversions.clone(), calls: Vec::new() };
        let mut scratch = RowScratch::default();
        let mut timing = Timing::default();
        let two = scratch.run(&mut mock, &graph, &op, Some(&scales), &x, &mut timing, &Off).unwrap();
        // Clipping leaves a residual of about 0.32 and a second-pass input step of about 0.0031.
        let error = relative_error(&two, &expected);
        assert!(error < 0.003, "{error}");
        assert_eq!(mock.calls.iter().map(|(tile, _)| *tile).collect::<Vec<_>>(), [None, Some(0), Some(1)]);
        assert_eq!(mock.calls[0].1[..4], x);
        assert!((mock.calls[2].1[0] + asymmetric.radius).abs() <= f32::EPSILON);
        assert_eq!(timing.device, 4.0);

        graph.conversions.clear();
        let one = scratch.run(&mut mock, &graph, &op, Some(&scales), &x, &mut Timing::default(), &Off).unwrap();
        assert!(relative_error(&one, &expected) > 0.15);
    }

    #[test]
    fn two_plane_adds_host_bias_once_and_guards_zero_residual() {
        let c = Config::parse(TINY).unwrap();
        let layout = Layout::new(&c);
        let id = layout.state.as_ref().unwrap().op;
        let bias_id = layout.ops[id].bias.unwrap();
        let bias = [2.0, -0.25, 4.0, -1.25];
        let dir = TestDir::new();
        let host_path = dir.0.join("host.f32");
        let blocks: Vec<_> = layout
            .host
            .iter()
            .enumerate()
            .map(|(i, (name, len))| (name.clone(), if i == bias_id { bias.to_vec() } else { vec![0.0; *len] }))
            .collect();
        tensor_file(&host_path, &blocks);
        let host = Tensors::open(&host_path, layout.host.iter().map(|(name, len)| (name.as_str(), *len))).unwrap();

        let grid = conversion(128.0, 0.0);
        let mut graphs: Vec<_> = layout.ops.iter().map(|_| Graph::default()).collect();
        graphs[id] = Graph {
            rows: layout.ops[id].rows,
            tiles: vec![Tile { path: "state.dxnn".into(), output: 4, padded: 4 }],
            scale_at: Some(0),
            conversions: vec![grid],
            ..Graph::default()
        };
        let scales = [1.0; 8];
        let mut projections = DeviceProjections {
            device: QuantizedRows { conversions: vec![grid], calls: Vec::new() },
            graphs,
            scales: scales.to_vec(),
            small: Matrices::open(&dir.0.join("small.f32"), &layout, |_, _| false).unwrap(),
            scratch: RowScratch::default(),
        };
        let x = [-1.0, 0.25, -0.5, 0.0, 1.0, -0.43, 0.382, 0.12];
        let mut runner = Runner {
            attention: None,
            c: &c,
            layout: &layout,
            host: &host,
            token_embed: None,
            projections: &mut projections,
            exact: false,
        };
        let y = runner.project(id, &x, &mut Timing::default()).unwrap();
        for ((&y, expected), bias) in y.iter().zip(reference(&x, &scales)).zip(bias.into_iter().cycle()) {
            assert!((y - (expected + bias)).abs() < 1e-4);
        }
        let calls = &projections.device.calls;
        assert_eq!(calls.len(), 4);
        assert_eq!(calls[1].1, [0.0; 4]);
        assert!(calls[3].1.iter().any(|&x| x != 0.0));

        let grid = conversion(f32::from_bits(0x42fd_ff00), f32::from_bits(0xbafd_ff00));
        let mut graphs = projections.graphs;
        graphs[id].conversions.clear();
        graphs[id].encoded = vec![VlaRowInput::Projection2 { grid, low_gain: 33.0 / 8192.0 }];
        let mut projections = DeviceProjections {
            device: FormattedRows { grid, calls: 0 },
            graphs,
            scales: projections.scales,
            small: projections.small,
            scratch: projections.scratch,
        };
        let mut runner = Runner {
            attention: None,
            c: &c,
            layout: &layout,
            host: &host,
            token_embed: None,
            projections: &mut projections,
            exact: false,
        };
        let y = runner.project(id, &x, &mut Timing::default()).unwrap();
        for ((&y, expected), bias) in y.iter().zip(reference(&x, &scales)).zip(bias.into_iter().cycle()) {
            assert!((y - (expected + bias)).abs() < 1e-4);
        }
        assert_eq!(projections.device.calls, 2);
    }

    #[derive(Debug)]
    struct FormattedRows {
        grid: RowInputConversion,
        calls: usize,
    }

    impl FormattedRows {
        fn fp24(&self, input: [i8; 4], weights: [f32; 4]) -> f32 {
            let acc: i32 = input.into_iter().zip(weights).map(|(x, w)| i32::from(x) * (8.0 * w) as i32).sum();
            let s = kernels::fp24_trunc(1.0 / (8.0 * self.grid.inv));
            let b = kernels::fp24_trunc(-s * self.grid.off * weights.iter().map(|w| 8.0 * w).sum::<f32>());
            let product = kernels::fp24_mul(s, kernels::fp24_round_wide(f64::from(acc)));
            kernels::fp24_round_wide(f64::from(product) + f64::from(b))
        }
    }

    impl RowDevice for FormattedRows {
        fn rows(&mut self, _graph: &Graph, _tile: Option<usize>, input: &[f32], output: &mut [f32]) -> Result<u64> {
            self.calls += 1;
            for (x, out) in input.as_chunks::<4>().0.iter().zip(output.as_chunks_mut::<4>().0) {
                let q = x.map(|v| {
                    (mock_dequantize(v, self.grid) * f64::from(self.grid.inv) + f64::from(self.grid.off))
                        .round_ties_even() as i8
                });
                *out = WEIGHTS.map(|w| self.fp24(q, w));
            }
            Ok(10)
        }

        fn encoded_rows(
            &mut self,
            graph: &Graph,
            tile: Option<usize>,
            input: &[u8],
            output: &mut [f32],
        ) -> Result<u64> {
            assert_eq!(tile, None);
            self.calls += 1;
            let mode = &graph.encoded[0];
            assert_eq!(input.len(), graph.rows * 64 * mode.planes());
            let code = |r| std::array::from_fn(|i| input[r * 64 + i] as i8);
            for (r, out) in output.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *out = WEIGHTS.map(|w| {
                    let hi = self.fp24(code(r), w);
                    if let VlaRowInput::Projection2 { low_gain, .. } = mode {
                        let correction = kernels::fp24_mul(self.fp24(code(r + graph.rows), w), *low_gain);
                        kernels::fp24_round_wide(f64::from(hi) + f64::from(correction))
                    } else {
                        hi
                    }
                });
            }
            Ok(10)
        }
    }

    #[test]
    fn formatted_op_matches_fp32_and_two_planes_submit_once_per_batch() {
        let grid = conversion(f32::from_bits(0x42fd_ff00), f32::from_bits(0xbafd_ff00));
        let (mut op, _) = tiled_projection(Vec::new());
        op.rows = 64;
        let mut graph = Graph {
            rows: op.rows,
            tiles: vec![Tile { path: "test.dxnn".into(), output: 4, padded: 4 }],
            ..Graph::default()
        };
        let x =
            (0..50).flat_map(|r| [1.0, -0.91 + 0.03 * r as f32, (0.42 * r as f32).sin(), -0.21]).collect::<Vec<_>>();
        let scales = [1.0; 8];
        let mut device = FormattedRows { grid, calls: 0 };
        let mut scratch = RowScratch::default();
        let mut timing = Timing::default();
        let legacy = scratch.run(&mut device, &graph, &op, Some(&scales), &x, &mut timing, &Off).unwrap();
        graph.encoded = vec![VlaRowInput::Single(grid)];
        let encoded = scratch.run(&mut device, &graph, &op, Some(&scales), &x, &mut timing, &Off).unwrap();
        assert_eq!(bytemuck::cast_slice::<_, u8>(&legacy), bytemuck::cast_slice::<_, u8>(&encoded));
        assert_eq!(device.calls, 2);
        let low_gain = 33.0 / 8192.0;
        graph.encoded = vec![VlaRowInput::Projection2 { grid, low_gain }];
        let two = scratch.run(&mut device, &graph, &op, Some(&scales), &x, &mut timing, &Off).unwrap();
        assert_eq!(device.calls, 3);
        assert!((timing.device - 0.03).abs() < 1e-12);
        let expected = reference(&x, &scales);
        assert!(relative_error(&two, &expected) < 5e-5, "{}", relative_error(&two, &expected));
        let reconstruct = (0..50)
            .flat_map(|r| {
                let input = &scratch.encoded;
                (0..4).map(move |i| {
                    let back = |offset| (f32::from(input[offset] as i8) - grid.off) / grid.inv;
                    back(r * 64 + i) + low_gain * back((r + 64) * 64 + i)
                })
            })
            .collect::<Vec<_>>();
        assert!(relative_error(&reconstruct, &x) <= 2f64.powi(-15));
    }

    #[test]
    fn encoded_tiles_reuse_one_output_without_mixing_grids_or_rows() {
        #[derive(Debug, Default)]
        struct Tiles(Vec<Vec<u8>>);
        impl RowDevice for Tiles {
            fn rows(&mut self, _: &Graph, _: Option<usize>, _: &[f32], _: &mut [f32]) -> Result<u64> {
                unreachable!()
            }
            fn encoded_rows(&mut self, g: &Graph, tile: Option<usize>, x: &[u8], y: &mut [f32]) -> Result<u64> {
                let t = tile.unwrap();
                assert_eq!(t, self.0.len() % 3);
                self.0.push(x.to_vec());
                for (r, row) in y.chunks_exact_mut(g.tiles[t].padded).enumerate() {
                    row.fill(f32::NAN);
                    row[..g.tiles[t].output].fill((10 * r + t) as f32);
                }
                Ok(1)
            }
        }
        let (op, _) = tiled_projection(Vec::new());
        let tile = |output, padded| Tile { path: "test.dxnn".into(), output, padded };
        let enc = |inv| VlaRowInput::Single(conversion(inv, 0.0));
        let graph = Graph {
            rows: op.rows,
            tiles: vec![tile(1, 2), tile(1, 3), tile(2, 2)],
            encoded: vec![enc(32.0), enc(32.0), enc(64.0)],
            ..Graph::default()
        };
        let mut scratch = RowScratch::default();
        let mut dev = Tiles::default();
        let x = [0.5; 20];
        let out = scratch.run(&mut dev, &graph, &op, None, &x, &mut Timing::default(), &Off).unwrap();
        assert_eq!(scratch.output.len(), 3 * op.rows);
        assert_eq!(dev.0.len(), 6);
        for group in dev.0.as_chunks::<3>().0 {
            assert_eq!(group[0], group[1]);
            assert_ne!(group[1], group[2]);
        }
        assert_ne!(dev.0[0], dev.0[3]);
        for (r, row) in out.as_chunks::<4>().0.iter().enumerate() {
            let first = (10 * (r % op.rows)) as f32;
            assert_eq!(*row, [first, first + 1.0, first + 2.0, first + 2.0]);
        }
    }

    #[test]
    fn encoded_full_tile_bypasses_scratch_and_matches_a_padded_batch() {
        let grid = conversion(93.0, -1.0);
        let (op, _) = tiled_projection(Vec::new());
        let mut graph = Graph {
            rows: op.rows,
            tiles: vec![Tile { path: "test.dxnn".into(), output: 4, padded: 4 }],
            ..Graph::default()
        };
        let scales = [1.0, 1.25, 2.0, 0.75, 0.1, 0.7, 1.1, 2.5];
        let x: Vec<_> = (0..2 * op.rows * op.input).map(|i| (i as f32 - 13.0) / 23.0).collect();
        for encoding in [VlaRowInput::Single(grid), VlaRowInput::Projection2 { grid, low_gain: 1.0 / 128.0 }] {
            graph.encoded = vec![encoding];
            let mut device = FormattedRows { grid, calls: 0 };
            let mut scratch = RowScratch::default();
            let mut t = Timing::default();
            graph.rows = op.rows;
            let full = scratch.run(&mut device, &graph, &op, Some(&scales), &x, &mut t, &Off).unwrap();
            assert!(scratch.output.is_empty());
            assert_eq!(device.calls, 2);
            graph.rows = 2 * op.rows + 1;
            let padded = scratch.run(&mut device, &graph, &op, Some(&scales), &x, &mut t, &Off).unwrap();
            assert_eq!(bytemuck::cast_slice::<_, u8>(&full), bytemuck::cast_slice::<_, u8>(&padded));
        }
    }

    #[test]
    fn formatted_input_bytes_match_the_previous_encoder_at_vla_shapes() {
        let mut state = 0x1234_abcd_u32;
        let mut random = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 16_777_216.0
        };
        let (mut previous, mut current) = (RowScratch::default(), RowScratch::default());
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        pool.install(|| {
            for width in [3072, 32, 720, 768, 960, 1440, 2048, 2560] {
                let mut scale = (0..width).map(|_| 0.25 + random()).collect::<Vec<_>>();
                scale[..16].fill(1.0);
                for (live, rows) in [(128, 128), (1, 1), (64, 64), (50, 64), (16, 16)] {
                    let mut x = (0..live * width).map(|_| 2.0 * random() - 1.0).collect::<Vec<_>>();
                    let grids = [
                        conversion(f32::from_bits(0x42fd_ff00), f32::from_bits(0xbafd_ff00)),
                        conversion(127.498_05, -0.501_937_87),
                        conversion(1.0, 0.5),
                        conversion(4.0 + 250.0 * random(), 240.0 * random() - 120.0),
                        conversion(4.0 + 250.0 * random(), 240.0 * random() - 120.0),
                    ];
                    for (case, grid) in grids.into_iter().enumerate() {
                        let norm = (case != 2).then_some(scale.as_slice());
                        x[..width].fill(0.0);
                        let tie = (0.5 - grid.off) / grid.inv;
                        for (i, v) in x[..16].iter_mut().enumerate() {
                            *v = f32::from_bits(tie.to_bits().wrapping_add((i as u32) * 32).wrapping_sub(256));
                        }
                        x[16..21].copy_from_slice(&[1.0, -1.0, -0.0, f32::NAN, f32::MIN_POSITIVE]);
                        if norm.is_none() {
                            x[21..25].copy_from_slice(&[1e6, -1e6, f32::INFINITY, f32::NEG_INFINITY]);
                        }
                        for encoding in
                            [VlaRowInput::Single(grid), VlaRowInput::Projection2 { grid, low_gain: 33.0 / 8192.0 }]
                        {
                            previous.prepare_previous(&encoding, &x, width, rows, norm);
                            let reuse = matches!(encoding, VlaRowInput::Projection2 { .. });
                            current.prepare_encoded(&encoding, &x, width, rows, norm, reuse);
                            assert_eq!(previous.encoded.len(), current.encoded.len());
                            let mismatch = previous.encoded.iter().zip(&current.encoded).position(|(a, b)| a != b);
                            assert_eq!(mismatch, None, "{live}/{rows} rows, width {width}, {encoding:?}");
                            if norm.is_some() {
                                assert_eq!(&previous.gains[..live], current.gains.as_slice());
                            }
                        }
                    }
                }
            }
        });
    }

    #[test]
    fn graph_manifest_checks_shapes_coverage_and_fused_replacements() {
        let layout = Layout::new(&Config::parse(TINY).unwrap());
        let mut linear = String::new();
        for op in layout.ops.iter().filter(|op| !op.fused && !op.host_allowed) {
            if op.name == "prefix_00_qkv" {
                // Both tiles share a single input scale block; output scales follow tile order.
                writeln!(linear, "{} prefix_qkv_a {} {} 3 4", op.name, op.rows, op.input).unwrap();
                writeln!(linear, "{} prefix_qkv_b {} {} {} {}", op.name, op.rows, op.input, op.output - 3, op.output)
                    .unwrap();
            } else {
                writeln!(linear, "{} {} {} {} {} {}", op.name, op.name, op.rows, op.input, op.output, op.output)
                    .unwrap();
            }
        }
        let dir = Path::new("graphs");
        let fused = "prefix_00_ffn prefix_ffn 64 4 4 4 # raw\n";
        let plan = Manifest::parse(&layout, dir, &linear, fused, "prefix_qkv_a custom.dxnn 8", "").unwrap();
        let prefix = &layout.prefix[0];
        assert_eq!(plan.graphs[prefix.qkv].tiles.len(), 2);
        assert_eq!(plan.graphs[prefix.qkv].tiles[0].path, dir.join("custom.dxnn"));
        assert_eq!(plan.graphs[prefix.ffn.fused].scale_at, None);
        assert!(plan.graphs[prefix.ffn.up].tiles.is_empty());
        assert!(plan.graphs[prefix.ffn.down].tiles.is_empty());
        assert!(plan.small[layout.action_in]);
        assert!(plan.twoplane.is_empty());
        assert_eq!(
            plan.scale_count,
            layout.ops.iter().filter(|op| !op.fused && !op.host_allowed).map(|op| op.input + op.output).sum::<usize>()
        );
        assert!(
            Manifest::parse(&layout, dir, &linear.replace("prefix_qkv_a 64", "prefix_qkv_a 50"), fused, "", "")
                .is_err()
        );
        assert!(
            Manifest::parse(&layout, dir, &linear.replace("prefix_qkv_a 64 4 3", "prefix_qkv_a 64 4 4"), fused, "", "")
                .is_err()
        );
        assert!(Manifest::parse(&layout, dir, "", fused, "", "").is_err());
        assert!(Manifest::parse(&layout, dir, &linear, fused, "absent nope.dxnn", "").is_err());

        let pack = TestDir::new();
        std::fs::write(pack.0.join("prefill.txt"), &linear).unwrap();
        std::fs::write(pack.0.join("ffn.txt"), fused).unwrap();
        assert!(Manifest::open(&pack.0, dir, &layout, None).unwrap().twoplane.is_empty());
        let manifest = pack.0.join("twoplane.txt");
        std::fs::write(&manifest, "# correction ops\n\n  prefix_00_qkv # both tiles\n").unwrap();
        assert_eq!(Manifest::open(&pack.0, dir, &layout, None).unwrap().twoplane, [prefix.qkv].into());
        for (text, reason) in [
            ("absent_op", "unknown op absent_op"),
            ("action_in", "must be an unfused NPU projection"),
            ("prefix_00_ffn", "must be an unfused NPU projection"),
            ("prefix_00_up", "must be an unfused NPU projection"),
            ("prefix_00_qkv vision_patch", "expected one op name"),
        ] {
            std::fs::write(&manifest, format!("# comment\n{text}\n")).unwrap();
            let error = Manifest::open(&pack.0, dir, &layout, None).unwrap_err().to_string();
            assert!(error.starts_with("twoplane.txt line 2") && error.contains(reason), "{error}");
        }
    }

    #[test]
    fn device_projections_refuse_a_quant_mismatch_before_loading() {
        let layout = Layout::new(&Config::parse(TINY).unwrap());
        let ops: Vec<&Op> = layout.ops.iter().filter(|op| !op.fused && !op.host_allowed).collect();
        let mut linear = String::new();
        for op in &ops {
            writeln!(linear, "{} {} {} {} {} {}", op.name, op.name, op.rows, op.input, op.output, op.output).unwrap();
        }
        let (pack, graphs) = (TestDir::new(), TestDir::new());
        std::fs::write(pack.0.join("prefill.txt"), &linear).unwrap();
        let graph = graphs.0.join(format!("{}.dxnn", ops[0].name));
        crate::test_dxnn::write_dxnn(&graph, ops[0].rows, ops[0].input, ops[0].output, b"w", 960);
        let quant = format!(r#"{{"version": 1, "bits": {{"{}": 8}}}}"#, ops[0].name);
        std::fs::write(pack.0.join("quant.json"), quant).unwrap();
        // Refused before scales_prefill.f32 (absent here) is read or a session opens.
        let err = DeviceProjections::open(&pack.0, &graphs.0, &layout, None).unwrap_err();
        assert_eq!(err.kind, crate::ErrorKind::Model);
        assert!(
            err.message.ends_with(&format!("{}: has no weight tiles; quant.json declares W8", graph.display())),
            "{err}"
        );
        std::fs::remove_file(pack.0.join("quant.json")).unwrap();
        let err = DeviceProjections::open(&pack.0, &graphs.0, &layout, None).unwrap_err();
        assert!(err.message.contains("scales_prefill.f32"), "{err}");
    }

    #[test]
    fn device_projections_verify_file_sums_before_device_open() {
        let layout = Layout::new(&Config::parse(TINY).unwrap());
        let root = TestDir::new();
        let pack = root.0.join("pack");
        let graphs = root.0.join("graphs");
        std::fs::create_dir(&pack).unwrap();
        std::fs::create_dir(&graphs).unwrap();

        let mut linear = String::new();
        for op in layout.ops.iter().filter(|op| !op.fused && !op.host_allowed) {
            writeln!(linear, "{} {} {} {} {} {}", op.name, op.name, op.rows, op.input, op.output, op.output).unwrap();
        }
        let fused = "prefix_00_ffn prefix_ffn 64 4 4 4\n";
        let map = "vision_patch custom_patch.dxnn 8\n";
        let twoplane = "prefix_00_qkv\n";
        let quant = r#"{"version": 1, "bits": {"prefix_00_qkv": 8}}"#;

        std::fs::write(pack.join("prefill.txt"), &linear).unwrap();
        std::fs::write(pack.join("ffn.txt"), fused).unwrap();
        std::fs::write(pack.join("graph_map.txt"), map).unwrap();
        std::fs::write(pack.join("twoplane.txt"), twoplane).unwrap();
        std::fs::write(pack.join("quant.json"), quant).unwrap();

        let plan = Manifest::open(&pack, &graphs, &layout, None).unwrap();
        let scales: Vec<u8> = vec![1.0f32; plan.scale_count].iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(pack.join("scales_prefill.f32"), &scales).unwrap();
        let small_blocks: Vec<_> = layout
            .ops
            .iter()
            .enumerate()
            .filter(|(id, _)| plan.small[*id])
            .map(|(_, op)| (op.name.clone(), vec![0.0; op.input * op.output]))
            .collect();
        assert!(!small_blocks.is_empty());
        tensor_file(&pack.join("small.f32"), &small_blocks);

        // Give the first graph a mismatched row count so plan.load stops before opening any device.
        let mut graph_files = Vec::new();
        for (idx, (g, op)) in plan.graphs.iter().zip(&layout.ops).enumerate() {
            for tile in &g.tiles {
                let rows = if graph_files.is_empty() { g.rows + 1 } else { g.rows };
                crate::test_dxnn::write_dxnn(&tile.path, rows, op.input, tile.padded, &[idx as u8; 16], 960);
                graph_files.push(tile.path.clone());
            }
        }

        let write_manifest = |include_quant: bool, omit: Option<&Path>| {
            let mut text = String::new();
            let mut add = |rel: &str, p: &Path| {
                if omit != Some(p) {
                    let sum = sha256_hex(&std::fs::read(p).unwrap());
                    writeln!(text, "{sum}  {rel}").unwrap();
                }
            };
            for name in ["prefill.txt", "ffn.txt", "graph_map.txt", "twoplane.txt", "scales_prefill.f32", "small.f32"] {
                add(&format!("pack/{name}"), &pack.join(name));
            }
            if include_quant {
                add("pack/quant.json", &pack.join("quant.json"));
            }
            for p in &graph_files {
                let name = p.file_name().unwrap().to_str().unwrap();
                add(&format!("graphs/{name}"), p);
            }
            std::fs::write(root.0.join(FILE_SUMS), &text).unwrap();
            FileSums::for_pack(&pack).unwrap().unwrap()
        };

        // Valid manifest passes all text, quant.json and graph SHA-256 checks and reaches check_quant.
        let sums = write_manifest(true, None);
        let err = DeviceProjections::open(&pack, &graphs, &layout, Some(&sums)).unwrap_err();
        assert_eq!(err.kind, crate::ErrorKind::Model, "{err}");

        // Flipping one bit in any text file, quant.json, or loaded graph (regular, remapped, fused) is refused.
        for path in [
            pack.join("prefill.txt"),
            pack.join("ffn.txt"),
            pack.join("graph_map.txt"),
            pack.join("twoplane.txt"),
            pack.join("quant.json"),
            graphs.join("custom_patch.dxnn"),
            graphs.join("prefix_ffn.dxnn"),
            graphs.join("prefix_00_qkv.dxnn"),
        ] {
            let orig = std::fs::read(&path).unwrap();
            let mut bad = orig.clone();
            bad[orig.len() - 1] ^= 1;
            std::fs::write(&path, &bad).unwrap();
            let err = DeviceProjections::open(&pack, &graphs, &layout, Some(&sums)).unwrap_err().to_string();
            std::fs::write(&path, &orig).unwrap();
            assert!(err.contains("SHA-256 differs"), "{}: {err}", path.display());
        }

        // Removing any listed optional file is refused.
        for name in ["ffn.txt", "graph_map.txt", "twoplane.txt", "quant.json"] {
            let path = pack.join(name);
            let orig = std::fs::read(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            let err = DeviceProjections::open(&pack, &graphs, &layout, Some(&sums)).unwrap_err().to_string();
            std::fs::write(&path, &orig).unwrap();
            assert!(err.contains("is listed in") && err.contains("missing"), "{name}: {err}");
        }

        // Unlisted loaded graph is refused before check_quant.
        let unlisted = graphs.join("prefix_00_qkv.dxnn");
        let sums_missing_graph = write_manifest(true, Some(&unlisted));
        let err = DeviceProjections::open(&pack, &graphs, &layout, Some(&sums_missing_graph)).unwrap_err().to_string();
        assert!(err.contains("is not listed in"), "{err}");

        // Without quant.json, scales_prefill.f32 and small.f32 are checked before plan.load.
        std::fs::remove_file(pack.join("quant.json")).unwrap();
        let sums = write_manifest(false, None);
        let err = DeviceProjections::open(&pack, &graphs, &layout, Some(&sums)).unwrap_err().to_string();
        assert!(!err.contains("SHA-256") && !err.contains("not listed") && !err.contains("missing"), "{err}");
        for name in ["scales_prefill.f32", "small.f32"] {
            let path = pack.join(name);
            let orig = std::fs::read(&path).unwrap();
            let mut bad = orig.clone();
            bad[orig.len() - 1] ^= 1;
            std::fs::write(&path, &bad).unwrap();
            let err = DeviceProjections::open(&pack, &graphs, &layout, Some(&sums)).unwrap_err().to_string();
            std::fs::write(&path, &orig).unwrap();
            assert!(err.contains("SHA-256 differs"), "{name}: {err}");
        }
    }

    #[test]
    fn vision_variants_use_largest_live_shape_and_share_scales() {
        let manifest = |size, shuffle| {
            let config = Config::parse(&TINY.replace("image 4 1 2 1", &format!("image {size} 1 {shuffle} 1"))).unwrap();
            let layout = Layout::new(&config);
            let mut text = String::new();
            for op in layout.ops.iter().filter(|op| !op.fused && !op.host_allowed) {
                writeln!(text, "{} {} {} {} {} {}", op.name, op.name, op.rows, op.input, op.output, op.output).unwrap();
            }
            let dir = Path::new("graphs");
            let base = Manifest::parse(&layout, dir, &text, "", "", "").unwrap();
            text.push_str("vision_patch patch512 512 3 4 4\nvision_patch patch256 256 3 4 4\n");
            let connector = &layout.ops[layout.connector];
            writeln!(
                text,
                "vision_connector connector512 512 {} {} {}",
                connector.input, connector.output, connector.output
            )
            .unwrap();
            let plan = Manifest::parse(&layout, dir, &text, "", "", "").unwrap();
            assert_eq!(plan.scale_count, base.scale_count);
            assert_eq!(plan.graphs[layout.patches].scale_at, base.graphs[layout.patches].scale_at);
            assert_eq!(plan.graphs[layout.connector].rows, 64);
            assert!(
                Manifest::parse(&layout, dir, &text.replace("patch512 512 3 4 4", "patch512 512 3 3 4"), "", "", "")
                    .is_err()
            );
            plan.graphs[layout.patches].rows
        };
        assert_eq!(manifest(4, 2), 64);
        assert_eq!(manifest(16, 2), 256);
        assert_eq!(manifest(32, 4), 512);
    }

    #[test]
    fn abi4_batch_window_triggers_residency_guard() {
        let dir = TestDir::new();
        let large_command =
            ((RESIDENT_LIMIT - u64::from(dx_uapi::FAST_MAX_MAPPING) - 5 * dx_uapi::PAGE) / 960 * 960) as u32;
        let paths = [dir.0.join("v0.dxnn"), dir.0.join("v1.dxnn")];
        crate::test_dxnn::write_dxnn(&paths[0], 4096, 16, 32, b"a", large_command);
        crate::test_dxnn::write_dxnn(&paths[1], 4096, 16, 32, b"b", 960);
        let plan = SessionPlan::open(&paths).unwrap();
        let combined = plan.memory_for(Submission::Combined, &[], None).unwrap().device_bytes();
        let auto = plan.memory_for(Submission::Automatic, &[], None).unwrap().device_bytes();
        assert_eq!((combined, auto), (3_757_830_144, 3_758_354_432));
        assert!(check_residency(combined).is_ok());
        assert!(check_residency(auto).unwrap_err().to_string().contains("3.5 GiB residency limit"));
    }

    /// A row device behind the runtime's own INT8 encoding: it decodes the codes and multiplies in FP32.
    #[derive(Debug)]
    struct CodedRows {
        grid: RowInputConversion,
        weights: Vec<(usize, Vec<f32>)>,
    }

    impl RowDevice for CodedRows {
        fn rows(&mut self, _: &Graph, _: Option<usize>, _: &[f32], _: &mut [f32]) -> Result<u64> {
            unreachable!("every graph takes INT8 codes")
        }

        fn encoded_rows(&mut self, graph: &Graph, _: Option<usize>, codes: &[u8], output: &mut [f32]) -> Result<u64> {
            let (width, weights) = &self.weights[graph.first];
            for (r, out) in output.chunks_exact_mut(graph.tiles[0].padded).enumerate() {
                let row: Vec<f32> = (0..*width)
                    .map(|i| {
                        let code = codes[(i / 64 * graph.rows + r) * 64 + i % 64] as i8;
                        (f32::from(code) - self.grid.off) / self.grid.inv
                    })
                    .collect();
                for (y, w) in out.iter_mut().zip(weights.chunks_exact(*width)) {
                    *y = kernels::dot(&row, w);
                }
            }
            Ok(0)
        }
    }

    /// The tiny policy with every projection behind INT8 row graphs and a BF16 token table.
    fn coded_policy(dir: &Path, token_bits: &[u16], damaged: Option<&str>) -> Result<Vla> {
        let config = Config::parse(TINY).unwrap();
        let layout = Layout::new(&config);
        let host: Vec<_> = (layout.host.iter().enumerate())
            .map(|(i, (name, len))| {
                let one = name.ends_with("_weight") || name == "state_divisor" || name == "action_scale";
                (name.clone(), vec![f32::from(u8::from(one)); if i == layout.token_embed { 0 } else { *len }])
            })
            .collect();
        tensor_file(&dir.join("host.f32"), &host);
        std::fs::write(dir.join("vla.txt"), TINY).unwrap();
        std::fs::write(dir.join("token_embed.bf16"), bytemuck::cast_slice::<u16, u8>(token_bits)).unwrap();
        let blocks: Vec<_> = layout
            .ops
            .iter()
            .filter(|op| !op.fused)
            .map(|op| (op.name.clone(), vec![0.0; op.input * op.output]))
            .collect();
        tensor_file(&dir.join("linear.f32"), &blocks);
        let mut model = Vla::open(dir, Weights::HostFp32(&dir.join("linear.f32")))?;
        let grid = conversion(f32::from_bits(0x42fd_ff00), f32::from_bits(0xbafd_ff00));
        let (mut weights, mut scales) = (Vec::new(), Vec::new());
        let graphs = (layout.ops.iter().enumerate())
            .map(|(id, op)| {
                if op.fused {
                    return Graph::default();
                }
                let graph = Graph {
                    first: weights.len(),
                    rows: op.rows,
                    tiles: vec![Tile { path: PathBuf::new(), output: op.output, padded: op.output }],
                    scale_at: Some(scales.len()),
                    encoded: vec![VlaRowInput::Single(grid)],
                    ..Graph::default()
                };
                scales.resize(scales.len() + op.input + op.output, 1.0);
                let noise = seeded_noise(100 + id as u64, op.input * op.output);
                let mut matrix: Vec<f32> = noise.into_iter().map(|v| v * 0.25).collect();
                if damaged == Some(op.name.as_str()) {
                    matrix[0] = f32::NAN;
                }
                weights.push((op.input, matrix));
                graph
            })
            .collect();
        let small = Matrices::open(Path::new(""), &layout, |_, _| false).unwrap();
        model.projections = Box::new(DeviceProjections {
            device: CodedRows { grid, weights },
            graphs,
            scales,
            small,
            scratch: RowScratch::default(),
        });
        Ok(model)
    }

    #[test]
    fn non_finite_values_never_become_actions() {
        let config = Config::parse(TINY).unwrap();
        let width = config.prefix.width;
        let clean: Vec<u16> =
            seeded_noise(7, config.vocab * width).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let obs = Observation {
            cameras: vec![Image { height: 4, width: 4, pixels: (0..48).map(|i| i * 5).collect() }],
            tokens: vec![3, 4],
            state: vec![0.25, -0.5],
            noise: Some(seeded_noise(1, 4 * CHUNK_ROWS)),
        };
        let dir = TestDir::new();
        let error = |model: &mut Vla| model.infer(&obs, InferenceOptions::default()).unwrap_err().to_string();
        assert_eq!(
            coded_policy(&dir.0, &clean, None).unwrap().infer(&obs, Default::default()).unwrap().actions.len(),
            100
        );

        // A damaged table is refused on load, in the rows of this prompt and in any other row.
        for bad in [0x7fc0, 0x7f80, 0xff80] {
            for at in [3 * width, 4 * width + 1, 0, clean.len() - 1] {
                let mut bits = clean.clone();
                bits[at] = bad;
                let e = coded_policy(&dir.0, &bits, None).unwrap_err().to_string();
                assert!(e.contains("non-finite value in") && e.contains("token_embed.bf16"), "{e}");
            }
        }
        // Host math that goes wrong is caught before the INT8 encoding hides it.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut model = coded_policy(&dir.0, &clean, None).unwrap();
            model.config.text_gain = bad;
            assert!(error(&mut model).contains("non-finite input to prefix_00_qkv"));
        }
        // A finite but absurd weight overflows the FP32 sum of squares in LayerNorm.
        let mut model = coded_policy(&dir.0, &clean, None).unwrap();
        let mut host: Vec<_> = (model.layout.host.iter().enumerate())
            .map(|(i, (name, _))| (name.clone(), model.host[i].to_vec()))
            .collect();
        host[model.layout.vision_pos].1[0] = 3.0e19;
        tensor_file(&dir.0.join("overflow.f32"), &host);
        model.host =
            Tensors::open(&dir.0.join("overflow.f32"), host.iter().map(|(n, v)| (n.as_str(), v.len()))).unwrap();
        let e = error(&mut model);
        assert!(e.contains("non-finite input to vision_00_"), "{e}");
        // So is a graph that returns NaN, at the graph itself.
        for name in ["vision_patch", "prefix_01_qkv", "action_out"] {
            let mut model = coded_policy(&dir.0, &clean, Some(name)).unwrap();
            assert!(error(&mut model).contains(&format!("non-finite output of {name}")));
        }
    }
}
