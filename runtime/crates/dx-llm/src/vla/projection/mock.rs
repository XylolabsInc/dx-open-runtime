// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::*;

/// One nonzero per output channel in each real-sized projection matrix. Rows
/// remain independent. Mock execution stays inside Timing::runtime.
#[derive(Debug)]
struct MockDevice {
    weights: Vec<Vec<(usize, f32)>>,
    inputs: Vec<usize>,
}

impl RowDevice for MockDevice {
    fn rows(&mut self, graph: &Graph, tile: Option<usize>, input: &[f32], output: &mut [f32]) -> Result<u64> {
        debug_assert!(tile.is_none(), "the vision mock has one tile per op and no two-plane ops");
        let weights = &self.weights[graph.first];
        for (row, out) in input.chunks_exact(self.inputs[graph.first]).zip(output.chunks_exact_mut(weights.len())) {
            for (out, &(i, w)) in out.iter_mut().zip(weights) {
                *out = row[i] * w;
            }
        }
        Ok(0)
    }
}

pub(in crate::vla) fn mock_projections(layout: &impl RowLayout) -> Result<Box<dyn Projections>> {
    let mut scales = Vec::new();
    let mut weights = Vec::new();
    let mut inputs = Vec::new();
    let graphs = layout
        .ops()
        .iter()
        .enumerate()
        .map(|(id, op)| {
            if op.fused || !op.name.starts_with("vision_") {
                return Graph::default();
            }
            let graph = Graph {
                first: weights.len(),
                rows: op.rows,
                tiles: vec![Tile { path: PathBuf::new(), output: op.output, padded: op.output }],
                scale_at: Some(scales.len()),
                ..Graph::default()
            };
            scales.extend((0..op.input + op.output).map(|i| 0.8 + ((i + id) % 17) as f32 * 0.025));
            weights.push(
                (0..op.output)
                    .map(|j| ((17 * j + id) % op.input, 0.04 * (((13 * j + id) % 29) as f32 - 14.0)))
                    .collect(),
            );
            inputs.push(op.input);
            graph
        })
        .collect();
    let small = Matrices::open(Path::new(""), layout.ops(), |_, _| false)?;
    Ok(Box::new(DeviceProjections {
        device: MockDevice { weights, inputs },
        graphs,
        scales,
        small,
        scratch: RowScratch::default(),
        recording: None,
    }))
}
