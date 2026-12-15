// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! Static row projections shared by the policy stages.

use super::pack::{Layout, Op, OpId, Tensors, number, optional_text, read_text, records};
use crate::{Error, Result, Timing, kernels, ms};
use dx_rt::{DType, Session, Submission, Tensor};
use dx_uapi::PAGE;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub(super) trait Projections: Debug + Send {
    fn fused(&self, id: OpId) -> bool;
    fn run(&mut self, id: OpId, op: &Op, x: &[f32], timing: &mut Timing) -> Result<Vec<f32>>;
}

#[derive(Debug)]
pub(super) struct Matrices {
    weights: Tensors,
    index: Vec<Option<usize>>,
}

impl Matrices {
    pub fn open(path: &Path, layout: &Layout, load: impl Fn(OpId, &Op) -> bool) -> Result<Self> {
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
        Ok(Self { weights: Tensors::open(path, expected)?, index })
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
    first: usize,
    group: Option<usize>,
    tiles: Vec<Tile>,
    scale_at: Option<usize>,
}

#[derive(Debug)]
struct Manifest {
    graphs: Vec<Graph>,
    small: Vec<bool>,
    scale_count: usize,
}

impl Manifest {
    fn parse(layout: &Layout, dir: &Path, linear: &str, fused: &str, map: &str) -> Result<Self> {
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
        };
        let mut names = HashSet::new();
        for (text, fused, file) in [(linear, false, "prefill.txt"), (fused, true, "ffn.txt")] {
            for (line, row) in records(text) {
                let invalid = || Error::invalid(format!("invalid {file} line {line}"));
                let [op, graph, rows, input, output, padded] = row[..] else { return Err(invalid()) };
                let id = *ids.get(op).ok_or_else(invalid)?;
                let spec = &layout.ops[id];
                let rows = number(rows, "graph rows")?;
                let input = number(input, "graph input")?;
                let output: usize = number(output, "tile output")?;
                let padded = number(padded, "padded tile output")?;
                let g = &mut plan.graphs[id];
                if spec.fused != fused
                    || spec.rows != rows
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
                if g.tiles.is_empty() && !fused {
                    g.scale_at = Some(plan.scale_count);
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
        for (g, op) in plan.graphs.iter().zip(&layout.ops) {
            if !g.tiles.is_empty() && g.tiles.iter().map(|tile| tile.output).sum::<usize>() != op.output {
                return Err(Error::invalid(format!("wrong output tile coverage for {}", op.name)));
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
        Ok(plan)
    }

    fn open(pack: &Path, dir: &Path, layout: &Layout) -> Result<Self> {
        Self::parse(
            layout,
            dir,
            &read_text(&pack.join("prefill.txt"))?,
            &optional_text(&pack.join("ffn.txt"))?,
            &optional_text(&pack.join("graph_map.txt"))?,
        )
    }

    fn load(&mut self, layout: &Layout) -> Result<Session> {
        let (mut paths, mut groups) = (Vec::new(), Vec::new());
        let (mut contents, mut arena) = (0u64, 0u64);
        let align = |n: u64| n.div_ceil(PAGE) * PAGE;
        for (g, op) in self.graphs.iter_mut().zip(&layout.ops) {
            g.first = paths.len();
            let (mut input_bytes, mut outputs) = (0, 0u64);
            let mut shared_input = None;
            for tile in &g.tiles {
                let model = dx_rt::inspect(&tile.path)?;
                let matches = |t: &Tensor, channels| {
                    t.dtype == DType::F32 && t.batch == 1 && t.rows == op.rows && t.channels == channels
                };
                if !matches!(model.inputs.as_slice(), [t] if matches(t, op.input))
                    || !matches!(model.outputs.as_slice(), [t] if matches(t, tile.padded))
                {
                    return Err(Error::invalid(format!("unexpected row graph I/O in {}", tile.path.display())));
                }
                input_bytes = model.input_bytes;
                let input = (input_bytes, model.inputs.into_iter().next().unwrap());
                if shared_input.as_ref().is_some_and(|previous| *previous != input) {
                    return Err(Error::invalid(format!("tiles for {} must share identical input encoding", op.name)));
                }
                shared_input = Some(input);
                outputs += u64::from(model.output_arena);
                contents += align(u64::from(model.weight.size)) + align(u64::from(model.rmap.size));
                paths.push(tile.path.as_path());
            }
            arena = arena.max(u64::from(input_bytes) + outputs);
            if g.tiles.len() > 1 {
                g.group = Some(groups.len());
                groups.push((g.first, g.tiles.len()));
            }
        }
        if PAGE + align(arena) + contents >= 7 << 29 {
            return Err(Error::invalid("VLA graph set exceeds the 3.5 GiB residency limit"));
        }
        Session::with_groups(&paths, Submission::Automatic, dx_rt::DEFAULT_SPIN_US, &groups)
    }
}

trait RowDevice: Debug + Send {
    fn rows(&mut self, graph: &Graph, input: &[f32], output: &mut [f32]) -> Result<u64>;
}

impl RowDevice for Session {
    fn rows(&mut self, graph: &Graph, input: &[f32], output: &mut [f32]) -> Result<u64> {
        match graph.group {
            Some(group) => self.run_group_f32_rows(group, input, output),
            None => Ok(u64::from(self.run_f32_rows(graph.first, input, output)?.inf_time)),
        }
    }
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
    pub fn open(pack: &Path, dir: &Path, layout: &Layout) -> Result<Self> {
        let mut plan = Manifest::open(pack, dir, layout)?;
        let scales = crate::pack::positive(&pack.join("scales_prefill.f32"), plan.scale_count)?;
        let small = Matrices::open(&pack.join("small.f32"), layout, |id, _| plan.small[id])?;
        let device = plan.load(layout)?;
        Ok(Self { device, graphs: plan.graphs, scales, small, scratch: RowScratch::default() })
    }
}

impl<D: RowDevice> Projections for DeviceProjections<D> {
    fn fused(&self, id: OpId) -> bool {
        !self.graphs[id].tiles.is_empty()
    }

    fn run(&mut self, id: OpId, op: &Op, x: &[f32], timing: &mut Timing) -> Result<Vec<f32>> {
        let graph = &self.graphs[id];
        if graph.tiles.is_empty() {
            return self.small.run(id, op, x, timing);
        }
        let scales = graph.scale_at.map(|at| &self.scales[at..at + op.input + op.output]);
        self.scratch.run(&mut self.device, graph, op, scales, x, timing)
    }
}

#[derive(Debug, Default)]
struct RowScratch {
    input: Vec<f32>,
    output: Vec<f32>,
    gains: Vec<f32>,
}

impl RowScratch {
    fn run(
        &mut self,
        device: &mut impl RowDevice,
        graph: &Graph,
        op: &Op,
        scales: Option<&[f32]>,
        x: &[f32],
        t: &mut Timing,
    ) -> Result<Vec<f32>> {
        let (i, o, rows) = (op.input, op.output, op.rows);
        self.input.resize(i * rows, 0.0);
        self.output.resize(rows * graph.tiles.iter().map(|tile| tile.padded).sum::<usize>(), 0.0);
        self.gains.resize(rows, 1.0);
        let mut result = vec![0.0; x.len() / i * o];
        for (x, y) in x.chunks(i * rows).zip(result.chunks_mut(o * rows)) {
            if let Some(scales) = scales {
                for ((row, dest), gain) in x.chunks_exact(i).zip(self.input.chunks_exact_mut(i)).zip(&mut self.gains) {
                    *gain = kernels::normalize(row, &scales[..i], dest);
                }
            } else {
                self.input[..x.len()].copy_from_slice(x);
            }
            self.input[x.len()..].fill(0.0);
            let start = Instant::now();
            t.device += device.rows(graph, &self.input, &mut self.output)? as f64 / 1000.0;
            t.runtime += ms(start);
            let (mut offset, mut channel) = (0, 0);
            for tile in &graph.tiles {
                let end = offset + rows * tile.padded;
                let src = self.output[offset..end].chunks_exact(tile.padded);
                for ((dest, row), &gain) in y.chunks_exact_mut(o).zip(src).zip(&self.gains) {
                    let dest = &mut dest[channel..channel + tile.output];
                    let row = &row[..tile.output];
                    if let Some(scales) = scales {
                        for ((v, &q), &s) in dest.iter_mut().zip(row).zip(&scales[i + channel..]) {
                            *v = q * (s * gain);
                        }
                    } else {
                        dest.copy_from_slice(row);
                    }
                }
                offset = end;
                channel += tile.output;
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vla::pack::Config;
    use crate::vla::tests::TINY;
    use std::fmt::Write as _;

    #[derive(Debug, Default)]
    struct MockRows {
        inputs: Vec<Vec<f32>>,
    }

    impl RowDevice for MockRows {
        fn rows(&mut self, graph: &Graph, input: &[f32], output: &mut [f32]) -> Result<u64> {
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
            tiles: vec![
                Tile { path: "a.dxnn".into(), output: 1, padded: 4 },
                Tile { path: "b.dxnn".into(), output: 1, padded: 4 },
            ],
            ..Graph::default()
        };
        let x: Vec<_> = (1..=50).flat_map(|i| [i as f32, -2.0]).collect();
        let mut timing = Timing::default();
        // Prefill a full scratch buffer before the short submission.
        scratch.run(&mut mock, &graph, &op, None, &[1.0; 128], &mut timing).unwrap();
        let y = scratch.run(&mut mock, &graph, &op, Some(&[2.0, 0.5, 0.25, 0.5]), &x, &mut timing).unwrap();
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
        let graph =
            Graph { tiles: vec![Tile { path: "prefix.dxnn".into(), output: 1, padded: 1 }], ..Graph::default() };
        let x = (0..241).flat_map(|i| [i as f32, -1.0]).collect::<Vec<_>>();
        let y = scratch.run(&mut mock, &graph, &op, None, &x, &mut Timing::default()).unwrap();
        assert_eq!(mock.inputs.len(), 2);
        assert_eq!(mock.inputs[0], x[..256]);
        assert_eq!(mock.inputs[1][..226], x[256..]);
        assert_eq!(mock.inputs[1][226..], [0.0; 30]);
        assert_eq!(y, (0..241).map(|i| i as f32).collect::<Vec<_>>());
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
        let plan = Manifest::parse(&layout, dir, &linear, fused, "prefix_qkv_a custom.dxnn 8").unwrap();
        let prefix = &layout.prefix[0];
        assert_eq!(plan.graphs[prefix.qkv].tiles.len(), 2);
        assert_eq!(plan.graphs[prefix.qkv].tiles[0].path, dir.join("custom.dxnn"));
        assert_eq!(plan.graphs[prefix.ffn.fused].scale_at, None);
        assert!(plan.graphs[prefix.ffn.up].tiles.is_empty());
        assert!(plan.graphs[prefix.ffn.down].tiles.is_empty());
        assert!(plan.small[layout.action_in]);
        assert_eq!(
            plan.scale_count,
            layout.ops.iter().filter(|op| !op.fused && !op.host_allowed).map(|op| op.input + op.output).sum::<usize>()
        );
        assert!(
            Manifest::parse(&layout, dir, &linear.replace("prefix_qkv_a 64", "prefix_qkv_a 50"), fused, "").is_err()
        );
        assert!(
            Manifest::parse(&layout, dir, &linear.replace("prefix_qkv_a 64 4 3", "prefix_qkv_a 64 4 4"), fused, "")
                .is_err()
        );
        assert!(Manifest::parse(&layout, dir, "", fused, "").is_err());
        assert!(Manifest::parse(&layout, dir, &linear, fused, "absent nope.dxnn").is_err());
    }
}
