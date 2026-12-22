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
        // Packed 2-, 4- or 6-bit weights can keep the section's size, so the size does not show them.
        let widths = dx_pack::quant::GraphQuant::open(path).map_err(|e| bad(&e.to_string()))?.widths();
        if widths.iter().ne([&8]) {
            return Err(bad(&format!("weights of {widths:?} bits; only INT8 weights can be emulated")));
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

#[cfg(test)]
impl EmulatedRows {
    pub(super) fn change_weight(&mut self, graph: usize) {
        self.graphs[graph].weights[0] ^= 0x40;
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::test_dxnn::RowGraphFile;
    use crate::vla::tests::{TestDir, tensor_file};

    pub(in crate::vla::projection) struct One([Op; 1]);

    impl RowLayout for One {
        fn ops(&self) -> &[Op] {
            &self.0
        }
    }

    const ROWS: usize = 4;
    pub(in crate::vla::projection) const K: usize = 128;
    pub(in crate::vla::projection) const N: usize = 256;

    fn weights() -> Vec<i8> {
        // mostly one sign, so that a bias left out shows
        (0..N * K).map(|i| ((i * 37 + i / K * 11) % 160) as i32 - 33).map(|w| w as i8).collect()
    }

    pub(in crate::vla::projection) fn rows(n: usize) -> Vec<f32> {
        (0..n * K).map(|i| ((i * 73 % 1009) as f32 / 504.5 - 1.0) * (1 + i / K) as f32).collect()
    }

    type Pack = (TestDir, One, DeviceProjections<EmulatedRows>);

    /// A pack whose only projection has a graph for each of `tiles`, to run without a card.
    pub(in crate::vla::projection) fn emulated(
        tiles: &[usize],
        planes: usize,
        bits: [u32; 2],
        swap: bool,
    ) -> Result<Pack> {
        emulated_width(K, K, tiles, planes, bits, swap)
    }

    /// The projection has `width` inputs, its graphs that rounded up to `K`; the graph list names `listed`.
    pub(in crate::vla::projection) fn emulated_width(
        width: usize,
        listed: usize,
        tiles: &[usize],
        planes: usize,
        bits: [u32; 2],
        swap: bool,
    ) -> Result<Pack> {
        let dir = TestDir::new();
        let (w, grid) = (weights(), (127.0f32, -1.0f32));
        let scale: Vec<f32> = (0..N).map(|i| (1.0 + i as f32 / 64.0) / (grid.0 * 127.0)).collect();
        // Both planes add the bias; it removes the grid's offset.
        let bias: Vec<f32> = w
            .as_chunks::<K>()
            .0
            .iter()
            .zip(&scale)
            .map(|(w, s)| -s * grid.1 * w.iter().map(|&v| f32::from(v)).sum::<f32>())
            .collect();
        let mut list = String::new();
        let mut end = 0;
        for (i, &n) in tiles.iter().enumerate() {
            let (name, outputs) = (format!("t{i}"), end..end + n);
            end += n;
            RowGraphFile {
                rows: ROWS,
                inputs: K,
                logical_input: listed,
                outputs: n,
                planes,
                bits,
                weights: &w[outputs.start * K..outputs.end * K],
                scale: &scale[outputs.clone()],
                bias: &bias[outputs],
                grid,
            }
            .write(&dir.0.join(format!("{name}.dxnn")));
            list += &format!("p {name} {ROWS} {listed} {n} {n}\n");
        }
        if swap {
            let lines: Vec<_> = list.lines().rev().collect();
            list = lines.join("\n");
        }
        std::fs::write(dir.0.join("prefill.txt"), list).unwrap();
        std::fs::write(dir.0.join("twoplane.txt"), if planes == 2 { "p" } else { "" }).unwrap();
        std::fs::write(dir.0.join("scales_prefill.f32"), vec![1.0f32.to_le_bytes(); width + N].concat()).unwrap();
        tensor_file(&dir.0.join("small.f32"), &[]);
        let op =
            Op { name: "p".into(), input: width, output: N, rows: ROWS, bias: None, fused: false, host_allowed: false };
        let layout = One([op]);
        let projections = DeviceProjections::emulated(&dir.0, &dir.0, &layout)?;
        Ok((dir, layout, projections))
    }

    fn run(x: &[f32], planes: usize, bits: [u32; 2], swap: bool) -> Result<Vec<f32>> {
        let (_dir, layout, mut projections) = emulated(&[64, 192], planes, bits, swap)?;
        projections.run(0, &layout.0[0], x, &mut Timing::default())
    }

    fn relative_error(y: &[f32], x: &[f32]) -> f64 {
        let w = weights();
        let (mut error, mut norm) = (0.0f64, 0.0f64);
        for (y, x) in y.as_chunks::<N>().0.iter().zip(x.as_chunks::<K>().0) {
            for ((i, y), w) in y.iter().enumerate().zip(w.as_chunks::<K>().0) {
                let sum: f64 = x.iter().zip(w).map(|(&x, &w)| f64::from(x) * f64::from(w)).sum();
                let want = sum * f64::from(1.0 + i as f32 / 64.0) / 127.0;
                error += (f64::from(*y) - want).powi(2);
                norm += want * want;
            }
        }
        (error / norm).sqrt()
    }

    #[test]
    fn graph_files_run_as_the_product_with_one_and_two_planes() {
        // 6 rows: one full submission and a short one
        let x = rows(6);
        let (one, two) = (
            relative_error(&run(&x, 1, [8, 0], false).unwrap(), &x),
            relative_error(&run(&x, 2, [8, 0], false).unwrap(), &x),
        );
        assert!((1e-4..1e-2).contains(&one), "one plane {one:e}");
        assert!(two < 1e-4, "two planes {two:e}");
        // tiles in the wrong order are a wrong result, not an error
        assert!(relative_error(&run(&x, 1, [8, 0], true).unwrap(), &x) > 0.1);
    }

    #[test]
    fn packed_weights_are_refused() {
        for bits in [[2, 0], [4, 0], [6, 0], [8, 4], [0, 4], [4, 8], [0, 0]] {
            let err = run(&[1.0; K], 1, bits, false).unwrap_err().to_string();
            assert!(err.contains("only INT8 weights"), "{bits:?}: {err}");
        }
        // The reader takes odd widths for the next lower even one; its length check then fails.
        for bits in [[5, 0], [7, 0], [8, 5], [8, 7]] {
            assert!(run(&[1.0; K], 1, bits, false).is_err(), "{bits:?}");
        }
        assert!(run(&[1.0; K], 1, [8, 8], false).is_ok());
    }
}
