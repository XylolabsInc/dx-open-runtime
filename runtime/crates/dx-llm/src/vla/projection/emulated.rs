// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Host-encoded row graphs computed on the CPU, bit for bit as the DX-M1's FP24 arithmetic does.
//! Weights, scales and biases come from the graph files, so exchanged layers or tiles change the
//! result.
//!
//! Limit: the graphs' commands are not interpreted. This does not replace a simulator run of every
//! graph (`dxcc-sim`) before a set of graphs goes to a card.

use super::*;
use crate::host_model::{add24, dot_i8, mul24, r24, t15};

const LANES: usize = 64;

/// One graph: `outputs` rows of `inputs` INT8 weights with a scale and a bias each.
#[derive(Debug)]
struct RowGraph {
    inputs: usize,
    outputs: usize,
    weights: Vec<i8>,
    scale: Vec<f32>,
    bias: Vec<f32>,
}

impl RowGraph {
    fn open(path: &Path, logical_input: usize) -> Result<Self> {
        let bad = |what: &str| Error::invalid(format!("{}: {what}", path.display()));
        let (model, encoder) = dx_rt::inspect_vla_row(path, logical_input)?;
        if encoder.is_none() {
            return Err(bad("only graphs with host-encoded INT8 inputs can be emulated"));
        }
        let (inputs, outputs) = (model.inputs[0].channels, model.outputs[0].channels);
        let mut data = vec![0; model.weight.size as usize];
        dxnn::Container::open(path)?.read(model.weight, &mut data)?;
        if !outputs.is_multiple_of(LANES) || data.len() != outputs * (8 + inputs) {
            return Err(bad("the weights are not full INT8 output tiles"));
        }
        let (prefix, tiles) = data.split_at(8 * outputs);
        let mut values = prefix.as_chunks::<4>().0.iter().map(|&b| t15(f32::from_le_bytes(b)));
        let scale: Vec<f32> = values.by_ref().take(outputs).collect();
        let bias: Vec<f32> = values.collect();
        if scale.iter().chain(&bias).any(|v| !v.is_finite()) {
            return Err(bad("a scale or bias is not finite"));
        }
        // Each tile holds 64 outputs as [input][output].
        let mut weights = vec![0; outputs * inputs];
        weights.par_chunks_exact_mut(LANES * inputs).zip(tiles.par_chunks_exact(LANES * inputs)).for_each(
            |(rows, tile)| {
                for (i, lanes) in tile.as_chunks::<LANES>().0.iter().enumerate() {
                    for (row, &w) in rows.chunks_exact_mut(inputs).zip(lanes) {
                        row[i] = w as i8;
                    }
                }
            },
        );
        Ok(Self { inputs, outputs, weights, scale, bias })
    }

    /// `codes` are rows of `inputs`; `out` are rows of `outputs`, scaled by `gain` and added when set.
    fn run(&self, codes: &[i8], gain: Option<f32>, out: &mut [f32]) {
        out.par_chunks_exact_mut(self.outputs).zip(codes.par_chunks_exact(self.inputs)).for_each(|(out, codes)| {
            for (((y, w), &s), &b) in
                out.iter_mut().zip(self.weights.chunks_exact(self.inputs)).zip(&self.scale).zip(&self.bias)
            {
                let v = add24(mul24(r24(dot_i8(codes, w) as f64), s), b);
                *y = match gain {
                    None => v,
                    Some(gain) => add24(*y, mul24(v, gain)),
                };
            }
        });
    }
}

/// The card's place in [`DeviceProjections`], one entry per graph in session order.
#[derive(Debug)]
pub(in crate::vla) struct EmulatedRows {
    graphs: Vec<RowGraph>,
}

impl EmulatedRows {
    pub(super) fn open(graphs: &[Graph]) -> Result<Self> {
        let graphs = graphs.iter().flat_map(|g| g.tiles.iter().map(|tile| RowGraph::open(&tile.path, g.input)));
        Ok(Self { graphs: graphs.collect::<Result<_>>()? })
    }
}

impl RowDevice for EmulatedRows {
    fn rows(&mut self, graph: &Graph, _: Option<usize>, _: &[f32], _: &mut [f32]) -> Result<u64> {
        Err(Error::invalid(format!("{} has FP32 inputs and cannot be emulated", graph.tiles[0].path.display())))
    }

    fn encoded_rows(&mut self, graph: &Graph, tile: Option<usize>, input: &[u8], output: &mut [f32]) -> Result<u64> {
        let tiles = tile.map_or(0..graph.tiles.len(), |t| t..t + 1);
        let mut rest = output;
        for index in tiles {
            let model = &self.graphs[graph.first + index];
            let encoder = &graph.encoded[index];
            let (rows, planes) = (graph.rows, encoder.planes());
            if input.len() != rows * planes * model.inputs || rest.len() < rows * model.outputs {
                return Err(Error::invalid("the encoded input or output does not have the graph's size"));
            }
            // [block][plane][row][64] to [plane][row][input]
            let mut codes = vec![0i8; input.len()];
            for (at, lanes) in input.as_chunks::<LANES>().0.iter().enumerate() {
                let (block, row) = (at / (planes * rows), at % (planes * rows));
                let dst = &mut codes[row * model.inputs + block * LANES..][..LANES];
                dst.iter_mut().zip(lanes).for_each(|(d, &c)| *d = c as i8);
            }
            let (high, low) = codes.split_at(rows * model.inputs);
            let (out, next) = rest.split_at_mut(rows * model.outputs);
            model.run(high, None, out);
            if let VlaRowInput::Projection2 { low_gain, .. } = encoder {
                model.run(low, Some(t15(*low_gain)), out);
            }
            rest = next;
        }
        Ok(0)
    }
}
