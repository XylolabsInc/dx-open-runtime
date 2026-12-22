// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! A Ling-3.0 pack run in `dxcc-sim`, dx-open-compiler's host model of the DX-M1 command
//! stream: every call [`DeviceNpu`] makes becomes one `dxcc-sim run GRAPH IN OUT --frames 1`,
//! a rebound expert call adding `--weights TABLE --weights-offset N`. The manifest, the host
//! encodings and the expert offsets are the device executor's own, so a sim run checks the pack
//! and the runner together without a device. Slot calls are not simulated.
//!
//! With a trace folder each call keeps its input and output there as
//! `NNNNN-gGGG-<graph>[-at<N>].in` and `.out`: the call number, the session graph index (the
//! order of [`Manifest::graphs`]), the graph file's stem and, for a rebound call, the offset in
//! its table file; little-endian FP32, the graph's whole input and output. That is what a
//! comparison with the pack builder's own emulation needs.

use super::Config;
use super::device::{Device, DeviceNpu, Manifest};
use super::host::load_host_layers;
use super::runner::HostWeights;
use crate::{Error, Result};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

fn bad(what: impl std::fmt::Display) -> Error {
    Error::invalid(format!("ling3 sim: {what}"))
}

#[derive(Clone, Debug)]
struct SimGraph {
    path: PathBuf,
    input: usize,
    output: usize,
    extent: u64,
    commands: usize,
    weight: u64,
}

/// [`Device`] on `dxcc-sim`.
#[derive(Debug)]
pub struct SimDevice {
    sim: PathBuf,
    work: PathBuf,
    trace: Option<PathBuf>,
    graphs: Vec<SimGraph>,
    /// Every expert table, laid out as [`super::device::arena_tables`] does.
    tables: Vec<SimTable>,
    /// Calls run and their wall milliseconds.
    pub calls: usize,
    pub ms: f64,
}

/// An expert table's arena span and its file.
#[derive(Clone, Debug, PartialEq)]
struct SimTable {
    base: u64,
    bytes: u64,
    file: PathBuf,
}

/// Table bases at 4 KiB boundaries from the table files' sizes (nothing is read).
fn table_bases(m: &Manifest) -> Result<(Vec<Option<u64>>, Vec<SimTable>)> {
    let (mut bases, mut tables, mut at) = (Vec::new(), Vec::new(), 0u64);
    for l in &m.layers {
        match &l.experts {
            None => bases.push(None),
            Some(e) => {
                let len = std::fs::metadata(&e.table)
                    .map_err(|err| Error::system(&e.table.display().to_string(), &err))?
                    .len();
                bases.push(Some(at));
                tables.push(SimTable { base: at, bytes: len, file: e.table.clone() });
                at = (at + len).next_multiple_of(4096);
            }
        }
    }
    Ok((bases, tables))
}

impl SimDevice {
    /// `sim` is the `dxcc-sim` binary, `work` a scratch folder for the call files.
    pub fn new(m: &Manifest, sim: &Path, work: &Path, trace: Option<&Path>) -> Result<(Self, Vec<Option<u64>>)> {
        std::fs::create_dir_all(work).map_err(|e| Error::system(&work.display().to_string(), &e))?;
        if let Some(t) = trace {
            std::fs::create_dir_all(t).map_err(|e| Error::system(&t.display().to_string(), &e))?;
        }
        let mut graphs = Vec::new();
        for path in m.graphs() {
            let mut c = dxnn::Container::open(&path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
            let g = dxnn::parse(&mut c).map_err(|e| bad(format!("{}: {e}", path.display())))?;
            graphs.push(SimGraph {
                path,
                input: g.input_bytes as usize,
                output: g.output_bytes as usize,
                extent: u64::from(g.input_bytes) + u64::from(g.output_arena),
                commands: g.commands as usize,
                weight: u64::from(g.weight.size),
            });
        }
        let (bases, tables) = table_bases(m)?;
        let dev = Self {
            sim: sim.to_path_buf(),
            work: work.to_path_buf(),
            trace: trace.map(Path::to_path_buf),
            graphs,
            tables,
            calls: 0,
            ms: 0.0,
        };
        Ok((dev, bases))
    }

    fn graph(&self, graph: usize) -> Result<&SimGraph> {
        self.graphs.get(graph).ok_or_else(|| Error::range(format!("graph {graph} out of range")))
    }

    fn sim_run(&mut self, graph: usize, weights: Option<(&Path, u64)>, input: &[f32], out: &mut [f32]) -> Result<()> {
        let g = self.graph(graph)?.clone();
        if input.len() * 4 > g.input || out.len() * 4 > g.output {
            return Err(bad(format!(
                "{}: {} -> {} values for {} -> {} bytes",
                g.path.display(),
                input.len(),
                out.len(),
                g.input,
                g.output
            )));
        }
        let mut bytes = vec![0u8; g.input];
        for (b, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(input) {
            *b = v.to_le_bytes();
        }
        let (inp, outp) = (self.work.join("in.f32"), self.work.join("out.f32"));
        std::fs::write(&inp, &bytes).map_err(|e| Error::system(&inp.display().to_string(), &e))?;
        let mut cmd = Command::new(&self.sim);
        cmd.arg("run").arg(&g.path).arg(&inp).arg(&outp).args(["--frames", "1"]);
        if let Some((file, at)) = weights {
            cmd.arg("--weights").arg(file).arg("--weights-offset").arg(at.to_string());
        }
        let start = Instant::now();
        let res = cmd.output().map_err(|e| Error::system(&self.sim.display().to_string(), &e))?;
        self.ms += crate::ms(start);
        if !res.status.success() {
            return Err(bad(format!("{} failed: {}", g.path.display(), String::from_utf8_lossy(&res.stderr).trim())));
        }
        let y = std::fs::read(&outp).map_err(|e| Error::system(&outp.display().to_string(), &e))?;
        if y.len() < out.len() * 4 {
            return Err(bad(format!("{}: {} output bytes, want {}", g.path.display(), y.len(), out.len() * 4)));
        }
        for (o, b) in out.iter_mut().zip(y.as_chunks::<4>().0) {
            *o = f32::from_le_bytes(*b);
        }
        if let Some(t) = &self.trace {
            let stem = g.path.file_stem().and_then(|s| s.to_str()).unwrap_or("graph");
            let at = weights.map_or(String::new(), |(_, at)| format!("-at{at}"));
            let name = format!("{:05}-g{graph:03}-{stem}{at}", self.calls);
            for (ext, data) in [("in", &bytes), ("out", &y)] {
                let p = t.join(format!("{name}.{ext}"));
                std::fs::write(&p, data).map_err(|e| Error::system(&p.display().to_string(), &e))?;
            }
        }
        self.calls += 1;
        Ok(())
    }
}

impl Device for SimDevice {
    fn io_bytes(&self, graph: usize) -> Result<(usize, usize)> {
        let g = self.graph(graph)?;
        Ok((g.input, g.output))
    }

    fn commands_and_weight(&self, graph: usize) -> Result<(usize, u64)> {
        let g = self.graph(graph)?;
        Ok((g.commands, g.weight))
    }

    fn run(&mut self, graph: usize, input: &[f32], out: &mut [f32]) -> Result<()> {
        self.sim_run(graph, None, input, out)
    }

    fn run_rebound(&mut self, graph: usize, row: u64, input: &[f32], out: &mut [f32]) -> Result<()> {
        let t = self
            .tables
            .iter()
            .find(|t| (t.base..t.base + t.bytes).contains(&row))
            .cloned()
            .ok_or_else(|| bad(format!("row {row} is in no expert table")))?;
        self.sim_run(graph, Some((&t.file, row - t.base)), input, out)
    }

    fn extent(&self, graph: usize) -> Result<u64> {
        Ok(self.graph(graph)?.extent)
    }

    fn carry(&mut self, _: usize, _: u64, _: u64, _: &[u8], _: &mut [f32]) -> Result<()> {
        Err(bad("slot calls are not simulated"))
    }

    fn run_list(&mut self, _: usize, _: u64, _: u64, _: u64, _: &[f32], _: &mut [f32]) -> Result<()> {
        Err(bad("slot calls are not simulated"))
    }
}

/// The runner's host weights (from the manifest's checkpoint) and a [`DeviceNpu`] whose calls run
/// in `dxcc-sim`. `manifest` is `ling3.json` or the folder holding it.
pub fn open_sim(
    manifest: &Path,
    sim: &Path,
    work: &Path,
    trace: Option<&Path>,
) -> Result<(Config, HostWeights, DeviceNpu<SimDevice>)> {
    let path = if manifest.is_dir() { manifest.join("ling3.json") } else { manifest.to_path_buf() };
    let m = Manifest::load(&path)?;
    let (cfg, w) = load_host_layers(&m.checkpoint, Some(m.layers.len()))?;
    m.check(&cfg)?;
    let (dev, bases) = SimDevice::new(&m, sim, work, trace)?;
    let npu = DeviceNpu::new(&m, &cfg, dev, &bases)?;
    Ok((cfg, w, npu))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_placed_like_the_arena_from_file_sizes() {
        let dir = std::env::temp_dir().join(format!("dx-llm-ling3-sim-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (n, len) in [("a.bin", 5000), ("b.bin", 4096)] {
            std::fs::write(dir.join(n), vec![0u8; len]).unwrap();
        }
        let e = |t: &str| format!(r#"{{"graph": "x.dxnn", "table": "{t}", "index": "i.json", "inv_x": 1, "k": 256}}"#);
        let text = format!(
            r#"{{"version": 1, "checkpoint": "hf", "layers": [{{"kda_in": {{"graph": "g", "scales": "s"}}}},
            {{"experts": {}}}, {{"experts": {}}}], "head": [{{"graph": "h", "scales": "s"}}]}}"#,
            e("a.bin"),
            e("b.bin")
        );
        let m = Manifest::parse(&text, &dir).unwrap();
        let (bases, tables) = table_bases(&m).unwrap();
        assert_eq!(bases, [None, Some(0), Some(8192)]);
        assert_eq!(tables.iter().map(|t| (t.base, t.bytes)).collect::<Vec<_>>(), [(0, 5000), (8192, 4096)]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
