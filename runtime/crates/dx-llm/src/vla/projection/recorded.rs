// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Call lists of row graphs: every submission of one action chunk with its encoded input and the
//! hashes of its outputs, and their replay on the same graph files.

use super::*;
use crate::call_list::{self, CallList, Part, Recorder, ReplayOptions, ReplayReport};

/// The graph files in session order, as a call list names them. Reads every file.
fn files(graphs: &[Graph]) -> Result<Vec<call_list::Graph>> {
    let paths: Vec<_> = graphs.iter().flat_map(|g| g.tiles.iter().map(|tile| &tile.path)).collect();
    paths
        .par_iter()
        .map(|path| call_list::Graph::from_file(path.file_name().unwrap_or_default().to_string_lossy(), path))
        .collect()
}

/// Tiles share one submission, or each has its own.
fn shared(graph: &Graph) -> bool {
    graph.group.is_some() || graph.tiles.len() == 1
}

#[derive(Debug)]
pub(super) struct Recording {
    recorder: Recorder,
    parts: Vec<Part>,
    /// Runs of each projection so far: the denoising step for those that run once per step.
    runs: Vec<usize>,
}

impl Recording {
    pub(super) fn create(dir: &Path, graphs: &[Graph], parts: Vec<Part>) -> Result<Self> {
        if parts.len() != graphs.len() {
            return Err(Error::invalid("a recording needs the part of every projection"));
        }
        Ok(Self { recorder: Recorder::create(dir, files(graphs)?)?, runs: vec![0; parts.len()], parts })
    }

    pub(super) fn finish(self) -> Result<()> {
        self.recorder.finish()
    }

    /// `device` for one run of projection `id` on `live` rows, with every submission recorded.
    pub(super) fn rows<'a, D>(&'a mut self, device: &'a mut D, id: OpId, live: usize) -> RecordedRows<'a, D> {
        let step = self.runs[id];
        self.runs[id] += 1;
        RecordedRows { device, part: self.parts[id], recorder: &mut self.recorder, step, live }
    }
}

#[derive(Debug)]
pub(super) struct RecordedRows<'a, D> {
    device: &'a mut D,
    recorder: &'a mut Recorder,
    part: Part,
    step: usize,
    /// Rows not submitted yet.
    live: usize,
}

impl<D: RowDevice> RowDevice for RecordedRows<'_, D> {
    fn rows(&mut self, graph: &Graph, _: Option<usize>, _: &[f32], _: &mut [f32]) -> Result<u64> {
        Err(Error::invalid(format!("{} has FP32 inputs and cannot be recorded", graph.tiles[0].path.display())))
    }

    fn encoded_rows(&mut self, graph: &Graph, tile: Option<usize>, input: &[u8], output: &mut [f32]) -> Result<u64> {
        let us = self.device.encoded_rows(graph, tile, input, output)?;
        let tiles = tile.map_or(0..graph.tiles.len(), |t| t..t + 1);
        let mut rest: &[f32] = output;
        let mut outputs: Vec<&[u8]> = Vec::with_capacity(tiles.len());
        for tile in &graph.tiles[tiles.clone()] {
            let (out, next) = rest
                .split_at_checked(graph.rows * tile.padded)
                .ok_or_else(|| Error::invalid("the output is smaller than the graph's"))?;
            outputs.push(bytemuck::cast_slice(out));
            rest = next;
        }
        let live = self.live.min(graph.rows);
        self.recorder.call(self.part, self.step, graph.first + tiles.start, tiles.len(), live, input, &outputs)?;
        if tiles.end == graph.tiles.len() {
            self.live -= live;
        }
        Ok(us)
    }
}

/// Submits the calls recorded in `dir` and compares the outputs.
pub(super) fn replay(
    device: &mut impl RowDevice,
    graphs: &[Graph],
    dir: &Path,
    options: ReplayOptions,
    stop: Option<&Path>,
) -> Result<ReplayReport> {
    let list = CallList::open(dir)?;
    let owners: Vec<&Graph> = graphs.iter().flat_map(|g| g.tiles.iter().map(move |_| g)).collect();
    let mut output = Vec::new();
    let run = |call: &call_list::Call, input: &[u8], outputs: &mut Vec<Vec<u8>>| {
        if stop.is_some_and(Path::exists) {
            return Err(Error::runtime(format!("stop file present, stopped before call {}", call.index)));
        }
        let graph = owners[call.first_graph];
        let index = call.first_graph - graph.first;
        let tile = match (shared(graph), index, call.tiles) {
            (true, 0, n) if n == graph.tiles.len() => None,
            (false, _, 1) => Some(index),
            _ => return Err(Error::invalid(format!("call {} does not match its graph's tiles", call.index))),
        };
        let planes = graph.encoded.get(index).map_or(0, VlaRowInput::planes);
        if planes == 0 || input.len() != graph.rows * planes * graph.input.next_multiple_of(64) {
            return Err(Error::invalid(format!("call {} does not have its graph's input size", call.index)));
        }
        let widths = graph.tiles[index..index + call.tiles].iter().map(|tile| graph.rows * tile.padded);
        output.resize(widths.clone().sum(), 0.0f32);
        let us = device.encoded_rows(graph, tile, input, &mut output)?;
        let mut rest = output.as_slice();
        for (out, width) in outputs.iter_mut().zip(widths) {
            let (values, next) = rest.split_at(width);
            out.extend_from_slice(bytemuck::cast_slice(values));
            rest = next;
        }
        Ok(us)
    };
    call_list::replay(&list, &files(graphs)?, run, options)
}

#[cfg(test)]
mod tests {
    use super::super::emulated::tests::{K, N, emulated, emulated_width, rows};
    use super::*;
    use crate::vla::tests::TestDir;

    #[test]
    fn a_recording_replays_without_a_difference() {
        // One submission for both tiles, or one for each of four
        for (tiles, calls) in [(&[64, 192][..], 1), (&[64; 4], 4)] {
            for planes in [1, 2] {
                let (_pack, layout, mut p) = emulated(tiles, planes, [8, 0], false).unwrap();
                let (dir, op, x) = (TestDir::new(), &layout.ops()[0], rows(6));
                let mut t = Timing::default();
                let want = p.run(0, op, &x, &mut t).unwrap();
                p.record(&dir.0, vec![Part::Dit]).unwrap();
                for _ in 0..2 {
                    assert_eq!(p.run(0, op, &x, &mut t).unwrap(), want);
                }
                p.end_recording(true).unwrap();
                p.run(0, op, &x, &mut t).unwrap();

                let list = CallList::open(&dir.0).unwrap();
                assert_eq!(list.graphs().len(), tiles.len());
                // Two runs of 6 rows on graphs of 4
                let got: Vec<_> = list.calls().iter().map(|c| (c.step, c.live_rows, c.first_graph, c.tiles)).collect();
                let want: Vec<_> = [(0, 4), (0, 2), (1, 4), (1, 2)]
                    .into_iter()
                    .flat_map(|(step, live)| (0..calls).map(move |i| (step, live, i, tiles.len() / calls)))
                    .collect();
                assert_eq!(got, want);
                assert!(list.calls().iter().all(|c| c.part == Part::Dit && c.input_bytes == 4 * planes * K));
                assert_eq!(list.calls().iter().flat_map(|c| &c.output_bytes).sum::<usize>(), 4 * 4 * 4 * N);

                let report = p.replay(&dir.0, ReplayOptions { chunks: 2, ..Default::default() }, None).unwrap();
                assert_eq!(report.checked, [true; 2]);
            }
        }
    }

    #[test]
    fn a_width_that_is_not_a_multiple_of_64_replays() {
        // The graph list may name the projection's own width or the rounded one.
        for listed in [100, K] {
            let dir = TestDir::new();
            let (_pack, layout, mut p) = emulated_width(100, listed, &[64, 192], 2, [8, 0], false).unwrap();
            p.record(&dir.0, vec![Part::Vision]).unwrap();
            p.run(0, &layout.ops()[0], &rows(5)[..500], &mut Timing::default()).unwrap();
            p.end_recording(true).unwrap();
            assert!(CallList::open(&dir.0).unwrap().calls().iter().all(|c| c.input_bytes == 4 * 2 * K));
            p.replay(&dir.0, ReplayOptions::default(), None).unwrap();
        }
    }

    #[test]
    fn a_replay_finds_other_graphs_and_other_outputs() {
        let dir = TestDir::new();
        let (pack, layout, mut p) = emulated(&[64; 4], 2, [8, 0], false).unwrap();
        p.record(&dir.0, vec![Part::Lm]).unwrap();
        p.run(0, &layout.ops()[0], &rows(4), &mut Timing::default()).unwrap();
        p.end_recording(true).unwrap();

        let stop = dir.0.join("stop");
        p.replay(&dir.0, ReplayOptions::default(), Some(&stop)).unwrap();
        std::fs::write(&stop, "").unwrap();
        let err = p.replay(&dir.0, ReplayOptions::default(), Some(&stop)).unwrap_err().to_string();
        assert!(err.contains("stopped before call 0"), "{err}");
        assert!(p.residency().is_none());

        // the same files, but another weight in use
        p.device.change_weight(2);
        let err = p.replay(&dir.0, ReplayOptions::default(), None).unwrap_err().to_string();
        assert!(err.contains("call 2") && err.contains("hash mismatch"), "{err}");

        let (_other, _, mut swapped) = emulated(&[64; 4], 2, [8, 0], true).unwrap();
        let err = swapped.replay(&dir.0, ReplayOptions::default(), None).unwrap_err().to_string();
        assert!(err.contains("not the recorded one"), "{err}");

        let file = std::fs::read_dir(&pack.0).unwrap().map(|e| e.unwrap().path());
        let file = file.into_iter().find(|p| p.extension().is_some_and(|e| e == "dxnn")).unwrap();
        let mut bytes = std::fs::read(&file).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(&file, bytes).unwrap();
        let err = p.replay(&dir.0, ReplayOptions::default(), None).unwrap_err().to_string();
        assert!(err.contains("not the recorded one"), "{err}");
    }

    #[test]
    fn a_dropped_recording_leaves_no_list() {
        let dir = TestDir::new();
        let (_pack, layout, mut p) = emulated(&[64, 192], 1, [8, 0], false).unwrap();
        let run = |p: &mut DeviceProjections<_>| p.run(0, &layout.ops()[0], &rows(1), &mut Timing::default());
        p.record(&dir.0, vec![Part::Head]).unwrap();
        run(&mut p).unwrap();
        p.end_recording(true).unwrap();
        assert!(CallList::open(&dir.0).is_ok());
        // a second one in the same folder that is not finished
        p.record(&dir.0, vec![Part::Head]).unwrap();
        run(&mut p).unwrap();
        p.end_recording(false).unwrap();
        assert!(CallList::open(&dir.0).is_err());
        assert!(p.record(&dir.0, vec![]).is_err());
    }
}
