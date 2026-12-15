// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Per-call dispatch latency of the DX-M1 fast ABI. Loads the graphs resident, runs them back
//! to back through `EXEC_SYNC` and reports wall time, firmware time and (with `dxrt_driver
//! fast_trace=1`) the per-phase trace. Outputs are hashed so two driver settings can be
//! compared byte for byte.
//!
//! * `--async` runs each input synchronously first, then compares every output byte after
//!   `EXEC_SUBMIT`, independent host work (`--host-us`, default 50) and `EXEC_WAIT`.
//! * `--teardown` first runs two private child sessions that submit a plan and then close
//!   their file or are killed, and checks that a fresh session works after each.
//! * `--window-4m` and `--sg` need `fast_trace=1` to prove the polled DMA path; `--sg` also
//!   needs `fast_opt` bit 9. `--huge` backs registered buffers with transparent huge pages
//!   (each rounded up to 2 MiB), so a polled scatter-gather list stays within
//!   `fast_sg_max_blocks` without an IOMMU that merges the mapping.
//!
//! ```sh
//! cargo run --release --example dispatch_bench -- --iters 300 --spin-us 2000 [--gap-us 100] graph.dxnn...
//! ```
mod common;

use common::{FNV_SEED, PAGE, Raw, Result, align_page, fail, fnv, model};
use dx_uapi::{
    BufferId, CapabilitiesV2, DXRT_IOCTL_EXEC_BATCH, DXRT_IOCTL_EXEC_SUBMIT, DXRT_IOCTL_EXEC_SYNC,
    DXRT_IOCTL_EXEC_WAIT, Direction, EXTENSION_VERSION, FAST_TRACE_D2H_BLOCKS, FAST_TRACE_H2D_BLOCKS, FAST_TRACE_MAGIC,
    FAST_TRACE_NAMES, FAST_TRACE_OFFSET, FAST_TRACE_RAW, FAST_TRACE_SLOTS, FEATURE_ASYNC, FEATURE_SG, FastGraph, Host,
    MAX_OPS, Plan,
};
use std::io::{BufRead, BufReader};
use std::os::unix::process::ExitStatusExt;
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

const USAGE: &str = "usage: dispatch_bench [--window-4m | --sg] [--huge] [--async [--host-us N]] [--teardown] [--batch N] [--iters N] [--spin-us N] graph.dxnn...";
const FOUR_MIB: u64 = 4 << 20;
/// Set in the environment of a `--teardown` child: `close` or `kill`.
const CHILD: &str = "DX_DISPATCH_TEARDOWN_CHILD";

#[derive(Clone, Copy, Default)]
struct Options {
    spin: u32,
    batch: u32,
    host_us: u32,
    window4: bool,
    sg: bool,
    is_async: bool,
    teardown: bool,
    huge: bool,
}

struct Graph {
    path: String,
    model: dxnn::Model,
    cmd_offset: u32,
    weight_offset: u32,
    input: Host,
    output: Host,
    output_bytes: u32,
    reference: Vec<u8>,
    wall: Vec<f64>,
    fw: Vec<f64>,
    over: Vec<f64>,
    submit: Vec<f64>,
    work: Vec<f64>,
    wait: Vec<f64>,
    trace: Vec<[i64; FAST_TRACE_SLOTS]>,
}

struct Bench {
    raw: Raw,
    caps: dx_uapi::Capabilities,
    ext: CapabilitiesV2,
}

impl Bench {
    fn open() -> Result<Self> {
        let raw = Raw::open()?;
        let i = &raw.info;
        if i.r#type != 0 || i.num_dma_ch == 0 || i.mem_size == 0 || i.mem_size > 1 << 32 {
            return Err("unexpected device".into());
        }
        let caps = raw.dev.fast_caps().map_err(fail("FAST_CAPS"))?;
        if caps.version != 3 || caps.max_ops as usize != MAX_OPS || dx_uapi::page_size().ok() != Some(PAGE as usize) {
            return Err("fast ABI 3 and 4 KiB pages required".into());
        }
        let ext = match raw.dev.fast_caps_v2() {
            Ok(e) => e,
            Err(e) if matches!(e.raw_os_error(), Some(libc::ENOTTY | libc::EINVAL | libc::EOPNOTSUPP)) => {
                CapabilitiesV2::default()
            }
            Err(e) => return Err(fail("FAST_CAPS_V2")(e)),
        };
        Ok(Self { raw, caps, ext })
    }

    fn pin(&mut self, bytes: u32, dir: Direction, huge: bool) -> Result<BufferId> {
        let dev = &mut self.raw.dev;
        let id = if huge { dev.alloc_huge(bytes as usize) } else { dev.alloc(bytes as usize) }
            .map_err(fail("posix_memalign"))?;
        dev.register(id, bytes as usize, dir).map_err(|e| {
            let limit = dx_uapi::memlock_limit().unwrap_or(0);
            fail(format!("register {bytes} bytes, RLIMIT_MEMLOCK={limit}"))(e)
        })?;
        Ok(id)
    }

    /// Completion records `0..count`; their summed firmware microseconds.
    fn results(&self, count: u32) -> Result<u64> {
        let mut us = 0;
        for i in 0..count as usize {
            let r = self.raw.response(i);
            if r.status != 0
                || r.req_id == 0
                || r.proc_id != std::process::id()
                || r.dma_ch < 0
                || r.dma_ch as u32 >= self.raw.info.num_dma_ch
                || r.model_type != 0
            {
                return Err("bad completion".into());
            }
            us += u64::from(r.inf_time);
        }
        Ok(us)
    }

    fn host(&mut self, h: Host, len: usize) -> &mut [u8] {
        match h {
            Host::Buffer(id, off) => &mut self.raw.dev.buffer_mut(id)[off..off + len],
            Host::Window(off) => &mut self.raw.dev.window_mut()[off..off + len],
        }
    }

    fn exec(&mut self, slot: u32, batch: bool) -> Result<()> {
        let cmd = if batch { DXRT_IOCTL_EXEC_BATCH } else { DXRT_IOCTL_EXEC_SYNC };
        self.raw.dev.exec(slot, batch).map_err(fail(format!("execution ioctl {cmd}")))
    }

    fn load(&mut self, paths: &[String], opt: Options, bound: Option<u32>) -> Result<Vec<Graph>> {
        let (caps, ext) = (self.caps, self.ext);
        if paths.len() > caps.max_plans as usize
            || opt.spin > caps.max_spin_us
            || opt.batch == 0
            || opt.batch > caps.max_ops
        {
            return Err("plan, batch or spin limit".into());
        }
        if (opt.is_async || opt.teardown) && (ext.version != EXTENSION_VERSION || ext.features & FEATURE_ASYNC == 0) {
            return Err("async support required".into());
        }
        let max_map =
            if ext.max_mapping != 0 { caps.max_mapping.max(ext.max_mapping) } else { caps.max_mapping } as u64;
        if opt.window4 && max_map < FOUR_MIB {
            return Err("4 MiB window unavailable".into());
        }
        let batch = u64::from(opt.batch);
        let (mut top, mut mapped) = (self.raw.info.mem_size, if opt.window4 { FOUR_MIB } else { PAGE });
        let mut graphs = Vec::with_capacity(paths.len());
        for path in paths {
            let (_, m) = model(path)?;
            let (input, arena_bytes) = (u64::from(m.input_bytes), u64::from(m.output_arena));
            let outputs = (batch - 1) * arena_bytes + u64::from(m.output_bytes);
            let arena = input + batch * arena_bytes;
            let blobs = align_page(u64::from(m.weight.size)) + align_page(u64::from(m.rmap.size));
            if PAGE + align_page(arena) + blobs > top {
                return Err("graphs exceed device memory".into());
            }
            let size = align_page(PAGE + input + outputs);
            if opt.window4 && size > FOUR_MIB {
                return Err("graph exceeds 4 MiB window".into());
            }
            if opt.sg && ext.features & FEATURE_SG == 0 {
                return Err("--sg needs polled SG (dxrt_driver fast_opt bit 9, 0x200)".into());
            }
            let largest = input.max(outputs);
            if opt.sg && (largest <= FOUR_MIB || largest > u64::from(ext.max_sg_bytes)) {
                return Err("--sg needs a transfer over 4 MiB and at most 32 MiB".into());
            }
            let (host_in, host_out) = if size > max_map || opt.sg {
                let i = self.pin(m.input_bytes, Direction::HostToCard, opt.huge)?;
                let o = self.pin(outputs as u32, Direction::CardToHost, opt.huge)?;
                (Host::Buffer(i, 0), Host::Buffer(o, 0))
            } else {
                mapped = mapped.max(size);
                (Host::Window(PAGE as usize), Host::Window((PAGE + input) as usize))
            };
            top -= align_page(u64::from(m.weight.size));
            let weight_offset = top as u32;
            top -= align_page(u64::from(m.rmap.size));
            let cmd_offset = top as u32;
            graphs.push(Graph {
                path: path.clone(),
                reference: if opt.is_async { vec![0; outputs as usize] } else { Vec::new() },
                model: m,
                cmd_offset,
                weight_offset,
                input: host_in,
                output: host_out,
                output_bytes: outputs as u32,
                wall: Vec::new(),
                fw: Vec::new(),
                over: Vec::new(),
                submit: Vec::new(),
                work: Vec::new(),
                wait: Vec::new(),
                trace: Vec::new(),
            });
        }
        // Check every arena against the lowest command blob before uploading.
        if graphs.iter().any(|g| PAGE + u64::from(g.model.input_bytes) + batch * u64::from(g.model.output_arena) > top)
        {
            return Err("activation arena overlaps weights or commands".into());
        }
        for g in &graphs {
            let (mut file, _) = model(&g.path)?;
            self.raw.upload(&mut file, g.model.rmap, g.cmd_offset)?;
            self.raw.upload(&mut file, g.model.weight, g.weight_offset)?;
        }
        self.raw.schedule(0)?;
        if let Some(b) = bound.filter(|&b| b > 0) {
            self.raw.schedule(b)?;
        }
        self.raw.dev.map_window(mapped as usize).map_err(fail("mmap"))?;
        for (i, g) in graphs.iter().enumerate() {
            let m = &g.model;
            let mut plan = Plan {
                slot: i as u32,
                count: opt.batch,
                spin_us: opt.spin,
                input_offset: PAGE as u32,
                input_bytes: m.input_bytes,
                ..Plan::default()
            };
            plan.graph[..opt.batch as usize].fill(FastGraph {
                cmd_offset: g.cmd_offset,
                commands: m.commands,
                weight_offset: g.weight_offset,
                weight_bytes: m.weight.size,
                output_bytes: m.output_bytes,
                output_arena: m.output_arena,
            });
            let io = matches!(g.input, Host::Buffer(..)).then_some((g.input, g.output));
            self.raw.dev.install_plan(&plan, io).map_err(fail("FAST_PLAN"))?;
        }
        Ok(graphs)
    }
}

/// Nearest-rank percentile `q` of `v`.
fn pct(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[((q * (v.len() - 1) as f64 + 0.5) as usize).min(v.len() - 1)]
}

fn host_work(us: u32, mut seed: u64) -> u64 {
    let end = Instant::now() + Duration::from_micros(u64::from(us));
    while Instant::now() < end {
        for i in 0..64u64 {
            seed = (seed ^ (seed >> 13)).wrapping_mul(0x100_0000_01b3).wrapping_add(i);
        }
    }
    seed
}

/// The `--teardown` child: load, submit slot 0, then close the file first (`close`) or wait
/// on stdin to be killed (`kill`).
fn teardown_child(mode: &str, paths: &[String], opt: Options, bound: Option<u32>) -> Result<()> {
    let mut b = Bench::open()?;
    b.load(paths, opt, bound)?;
    let submit = fail(format!("execution ioctl {DXRT_IOCTL_EXEC_SUBMIT}"));
    if mode == "kill" {
        let _pending = b.raw.dev.submit(0).map_err(submit)?;
        println!("submitted");
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
        return Err("not killed".into());
    }
    b.raw.dev.submit_and_close(0).map_err(submit)
}

/// Run a child that submits and closes its file, then one that is killed after submitting;
/// a fresh session must run after each.
fn teardown_test(paths: &[String], opt: Options, bound: Option<u32>) -> Result<()> {
    let exe = std::env::current_exe().map_err(fail("current_exe"))?;
    for kill in [false, true] {
        let mut child = Command::new(&exe)
            .args(std::env::args().skip(1))
            .env(CHILD, if kill { "kill" } else { "close" })
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(fail("fork"))?;
        let ok = if kill {
            let mut line = String::new();
            let stdout = child.stdout.take().ok_or("child stdout")?;
            BufReader::new(stdout).read_line(&mut line).map_err(fail("read child"))?;
            let _ = child.kill();
            let status = child.wait().map_err(fail("waitpid"))?;
            line.trim() == "submitted" && status.signal() == Some(libc::SIGKILL)
        } else {
            child.wait().map_err(fail("waitpid"))?.success()
        };
        if !ok {
            return Err("teardown child failed".into());
        }
        let mut fresh = Bench::open()?;
        fresh.load(paths, opt, bound)?;
        fresh.exec(0, opt.batch > 1)?;
        fresh.results(opt.batch)?;
        println!("teardown={} reopen=ok", if kill { "SIGKILL" } else { "close" });
    }
    Ok(())
}

fn run() -> Result<()> {
    let (mut iters, mut warm, mut cpu, mut bound, mut gap_us, mut quiet) = (200i64, 20i64, None, None, 0u64, false);
    let mut opt = Options { spin: 250, batch: 1, ..Options::default() };
    let mut paths = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
        let bad = |_| USAGE.to_owned();
        match a.as_str() {
            "--iters" => iters = value()?.parse().map_err(bad)?,
            "--warm" => warm = value()?.parse().map_err(bad)?,
            "--spin-us" => opt.spin = value()?.parse().map_err(bad)?,
            "--batch" => opt.batch = value()?.parse().map_err(bad)?,
            "--host-us" => opt.host_us = value()?.parse().map_err(bad)?,
            "--async" => opt.is_async = true,
            "--teardown" => opt.teardown = true,
            "--window-4m" => opt.window4 = true,
            "--sg" => opt.sg = true,
            "--huge" => opt.huge = true,
            "--cpu" => cpu = Some(value()?.parse::<usize>().map_err(bad)?),
            "--bound" => bound = Some(value()?.parse::<u32>().map_err(bad)?),
            "--gap-us" => gap_us = value()?.parse().map_err(bad)?,
            "--quiet" => quiet = true,
            _ if a.starts_with("--") => return Err(format!("unknown option {a}")),
            _ => paths.push(a),
        }
    }
    if paths.is_empty() || (opt.window4 && opt.sg) || (opt.host_us > 0 && !opt.is_async) || iters <= 0 || warm < 0 {
        return Err(USAGE.into());
    }
    #[cfg(target_os = "linux")]
    if cpu.is_some_and(|c| c >= libc::CPU_SETSIZE as usize) {
        return Err(USAGE.into());
    }
    if opt.is_async && opt.host_us == 0 {
        opt.host_us = 50;
    }
    if let Ok(mode) = std::env::var(CHILD) {
        return teardown_child(&mode, &paths, opt, bound);
    }
    if let Some(c) = cpu {
        dx_uapi::set_cpu_affinity(c).map_err(fail("sched_setaffinity"))?;
    }
    if opt.teardown {
        teardown_test(&paths, opt, bound)?;
    }
    let mut b = Bench::open()?;
    let mut graphs = b.load(&paths, opt, bound)?;
    let (mut hash, mut work) = (FNV_SEED, 1u64);
    let batch = opt.batch > 1;
    let polled = opt.window4 || opt.sg;
    let trace_bytes = FAST_TRACE_OFFSET..FAST_TRACE_OFFSET + FAST_TRACE_SLOTS * 8;
    for it in -warm..iters {
        for (i, g) in graphs.iter_mut().enumerate() {
            // Deterministic small FP32 values in the packed input arena.
            let seed = ((it + warm) as u32).wrapping_mul(131).wrapping_add(i as u32 * 7);
            let input_bytes = g.model.input_bytes as usize;
            for (k, v) in b.host(g.input, input_bytes).as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let x = (((k as u64 * 7 + u64::from(seed)) % 31) as i32 - 15) as f32 / 31.0;
                *v = x.to_ne_bytes();
            }
            let out_bytes = g.output_bytes as usize;
            if opt.is_async {
                b.exec(i as u32, batch)?;
                b.results(opt.batch)?;
                g.reference.copy_from_slice(b.host(g.output, out_bytes));
                // Detect a skipped readback even for a constant output.
                for (o, r) in b.host(g.output, out_bytes).iter_mut().zip(&g.reference) {
                    *o = !r;
                }
            }
            if polled {
                b.raw.dev.window_mut()[trace_bytes.clone()].fill(0);
            }
            if gap_us > 0 {
                // A busy gap standing in for host math between dependent graphs.
                let until = Instant::now() + Duration::from_micros(gap_us);
                while Instant::now() < until {}
            }
            let t0 = Instant::now();
            let (mut submitted, mut worked) = (t0, t0);
            if opt.is_async {
                let pending =
                    b.raw.dev.submit(i as u32).map_err(fail(format!("execution ioctl {DXRT_IOCTL_EXEC_SUBMIT}")))?;
                submitted = Instant::now();
                work = host_work(opt.host_us, work);
                worked = Instant::now();
                pending.wait().map_err(fail(format!("execution ioctl {DXRT_IOCTL_EXEC_WAIT}")))?;
            } else {
                b.exec(i as u32, batch)?;
            }
            let t1 = Instant::now();
            let fw = b.results(opt.batch)?;
            if opt.is_async && b.host(g.output, out_bytes) != g.reference.as_slice() {
                return Err(format!("async output mismatch {}", g.path));
            }
            let trace: Vec<u64> = b.raw.dev.window()[trace_bytes.clone()]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_ne_bytes(*c))
                .collect();
            if polled
                && (trace[0] != FAST_TRACE_MAGIC
                    || trace[FAST_TRACE_H2D_BLOCKS] == 0
                    || trace[FAST_TRACE_D2H_BLOCKS] == 0)
            {
                return Err(format!(
                    "polled DMA unconfirmed for {} (h2d_blocks={} d2h_blocks={}), check fast_trace=1, fast_opt bit 2 (window) or 9 (SG)",
                    g.path, trace[FAST_TRACE_H2D_BLOCKS], trace[FAST_TRACE_D2H_BLOCKS]
                ));
            }
            hash = fnv(b.host(g.output, out_bytes), hash);
            if it < 0 {
                continue;
            }
            let us = |a: Instant, z: Instant| (z - a).as_nanos() as f64 / 1e3;
            let wall = us(t0, t1);
            g.wall.push(wall);
            g.fw.push(fw as f64);
            g.over.push(wall - fw as f64);
            if opt.is_async {
                g.submit.push(us(t0, submitted));
                g.work.push(us(submitted, worked));
                g.wait.push(us(worked, t1));
            }
            if trace[0] == FAST_TRACE_MAGIC {
                let mut d = [0i64; FAST_TRACE_SLOTS];
                for s in 2..FAST_TRACE_SLOTS {
                    d[s] = match trace[s] {
                        0 => -1,
                        v if s >= FAST_TRACE_RAW => v as i64,
                        v => v.wrapping_sub(trace[1]) as i64,
                    };
                }
                g.trace.push(d);
            }
        }
    }
    let mut sum_over = 0.0;
    for g in &graphs {
        let name = g.path.rsplit('/').next().unwrap_or(&g.path);
        println!(
            "graph={name} cmds={} in={} out={} n={} wall_med={:.2} fw_med={:.1} over_med={:.2} over_p10={:.2} over_p90={:.2}",
            g.model.commands,
            g.model.input_bytes,
            g.output_bytes,
            g.wall.len(),
            pct(&g.wall, 0.5),
            pct(&g.fw, 0.5),
            pct(&g.over, 0.5),
            pct(&g.over, 0.1),
            pct(&g.over, 0.9)
        );
        sum_over += pct(&g.over, 0.5);
        if opt.is_async {
            println!(
                "  async=byte-exact submit_us={:.2} host_us={:.2} wait_us={:.2} work={work:016x}",
                pct(&g.submit, 0.5),
                pct(&g.work, 0.5),
                pct(&g.wait, 0.5)
            );
        }
        if !g.trace.is_empty() && !quiet {
            print!("  trace(us from entry, median):");
            for s in 2..FAST_TRACE_SLOTS {
                let v: Vec<f64> = g
                    .trace
                    .iter()
                    .filter(|d| d[s] >= 0)
                    .map(|d| if s >= FAST_TRACE_RAW { d[s] as f64 } else { d[s] as f64 / 1e3 })
                    .collect();
                if v.len() * 2 > g.trace.len() {
                    if s >= FAST_TRACE_RAW {
                        print!(" {}={:.0}", FAST_TRACE_NAMES[s], pct(&v, 0.5));
                    } else {
                        print!(" {}={:.2}", FAST_TRACE_NAMES[s], pct(&v, 0.5));
                    }
                }
            }
            println!();
        }
    }
    println!("mapped={} registered={} batch={}", b.raw.dev.window_len(), b.raw.dev.buffer_count(), opt.batch);
    println!("mean_over_med={:.2} spin={} gap={gap_us} hash={hash:016x}", sum_over / graphs.len() as f64, opt.spin);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if let Ok(mode) = std::env::var(CHILD) {
                eprintln!("teardown child: {e}");
                return ExitCode::from(if mode == "kill" { 2 } else { 4 });
            }
            eprintln!("dispatch_bench: {e}");
            ExitCode::from(1)
        }
    }
}
