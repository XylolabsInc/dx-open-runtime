// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Device probe for routed experts: one expert graph runs once per
//! (token row, expert id) with its WEIGHT region rebound to that expert's
//! row of a table held in the session arena. The first call of a row
//! uploads the row's input; the others reuse it on the device. Every call
//! reads its output back and compares it with dxcc-sim's bytes for the
//! same graph, input and table row.
//!
//! `DIR` holds `experts.dxnn`, `table.bin` (one WEIGHT section per expert
//! at a fixed stride), `x.bin` (the input bytes of every row), `expect.bin`
//! (the expected output of every call, in call order) and `probe.txt`:
//!
//! ```text
//! stride 1200128
//! row 0 token 32 ids 29 114 21 60 84 26 127 61 0 63 64 127
//! ```

use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, SessionPlan, Submission};
use dx_uapi::PAGE;
use std::path::Path;

/// The graph's input and output arena sit at the arena start.
const IO: u64 = 0;
/// The expert table starts here, well past the graph's I/O extent.
pub const TABLE: u64 = 1 << 20;
/// Elementwise bound against dxcc-sim: `|device - sim| <= ABS + REL * |sim|`.
pub const ABS: f32 = 5e-4;
pub const REL: f32 = 5e-4;
/// Cosine floor of every call against dxcc-sim.
pub const COS: f64 = 0.99999;
pub(super) const NPU_TIME_FIELD: &str = if dx_rt::SIMULATED { "npu_est_us" } else { "fw_us" };

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub token: u32,
    pub ids: Vec<u32>,
}

/// The parsed `probe.txt`: table stride and the calls of every row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Calls {
    pub stride: u64,
    pub rows: Vec<Row>,
}

fn bad(what: &str) -> Error {
    Error::invalid(format!("probe.txt: {what}"))
}

fn num(w: &str) -> Result<u64> {
    w.parse::<u64>().map_err(|_| bad(&format!("not a number: {w}")))
}

impl Calls {
    pub fn parse(text: &str) -> Result<Self> {
        let (mut stride, mut rows) = (None, Vec::new());
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let words: Vec<&str> = line.split_whitespace().collect();
            match words.as_slice() {
                ["stride", n] if stride.is_none() => stride = Some(num(n)?),
                ["row", r, "token", t, "ids", ids @ ..] if !ids.is_empty() => {
                    if num(r)? != rows.len() as u64 {
                        return Err(bad("rows must be numbered 0, 1, 2, ... in order"));
                    }
                    let token = u32::try_from(num(t)?).map_err(|_| bad("token out of range"))?;
                    let ids = ids
                        .iter()
                        .map(|&w| num(w).and_then(|v| u32::try_from(v).map_err(|_| bad("id out of range"))))
                        .collect::<Result<_>>()?;
                    rows.push(Row { token, ids });
                }
                _ => return Err(bad(&format!("unexpected line: {line}"))),
            }
        }
        let stride = stride.ok_or_else(|| bad("no stride line"))?;
        if stride == 0 || !stride.is_multiple_of(64) || rows.is_empty() {
            return Err(bad("stride must be a positive multiple of 64 and at least one row is needed"));
        }
        Ok(Self { stride, rows })
    }

    pub fn count(&self) -> usize {
        self.rows.iter().map(|r| r.ids.len()).sum()
    }
}

/// One call's output against dxcc-sim.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Compare {
    pub exact: usize,
    pub max_abs: f32,
    pub cos: f64,
    pub ok: bool,
}

/// Bit-exact count, largest absolute error, cosine, and the pass verdict.
pub fn compare(got: &[f32], want: &[f32]) -> Compare {
    debug_assert_eq!(got.len(), want.len());
    let exact = got.iter().zip(want).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
    let max_abs =
        got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, |m, d| if d > m || d.is_nan() { d } else { m });
    let within = got.iter().zip(want).all(|(a, b)| a.is_finite() && (a - b).abs() <= ABS + REL * b.abs());
    let (mut dot, mut gg, mut ww) = (0f64, 0f64, 0f64);
    for (&a, &b) in got.iter().zip(want) {
        let (a, b) = (f64::from(a), f64::from(b));
        dot += a * b;
        gg += a * a;
        ww += b * b;
    }
    let cos = if gg > 0. && ww > 0. {
        dot / (gg.sqrt() * ww.sqrt())
    } else if exact == got.len() {
        1.
    } else {
        0.
    };
    Compare { exact, max_abs, cos, ok: within && cos >= COS }
}

#[derive(Debug)]
pub struct Report {
    pub calls: usize,
    pub diffs: usize,
    pub pass: bool,
}

/// Graph sizes the fixture must agree with.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub input: usize,
    pub output: usize,
    pub output_arena: usize,
    pub weight: u64,
}

/// Arena bytes for a table of `table` bytes, after checking that every call
/// stays inside it and that the graph's I/O ends before the table.
pub fn arena_bytes(calls: &Calls, shape: Shape, table: u64) -> Result<u64> {
    if shape.input == 0 || shape.output == 0 || !shape.output.is_multiple_of(4) {
        return Err(Error::invalid("the expert graph needs an input and an FP32 output"));
    }
    if (shape.input + shape.output_arena) as u64 > TABLE - IO {
        return Err(Error::invalid("graph I/O does not fit below the expert table"));
    }
    if table == 0 || !table.is_multiple_of(calls.stride) || shape.weight == 0 || shape.weight > calls.stride {
        return Err(Error::invalid("table.bin is not a whole number of strides that each hold the WEIGHT region"));
    }
    let count = table / calls.stride;
    if let Some(id) = calls.rows.iter().flat_map(|r| &r.ids).find(|&&id| u64::from(id) >= count) {
        return Err(Error::invalid(format!("expert id {id} is outside a table of {count}")));
    }
    Ok((TABLE + table).next_multiple_of(PAGE))
}

/// The calls, the graph sizes, every row's input and every call's expected output.
#[derive(Debug)]
pub struct Fixture {
    pub calls: Calls,
    pub shape: Shape,
    pub x: Vec<u8>,
    pub expect: Vec<u8>,
}

/// Run every call through `call(weight_offset, upload, output)`, which
/// returns firmware microseconds, compare each output with the expected
/// one, append it to `outputs` and emit one line per call.
pub fn drive(
    fx: &Fixture,
    outputs: &mut Vec<u8>,
    mut call: impl FnMut(u64, Option<&[u8]>, &mut [u8]) -> Result<u32>,
    emit: &mut dyn FnMut(String),
) -> Result<Report> {
    let (calls, x, expect) = (&fx.calls, &fx.x, &fx.expect);
    let (ib, ob) = (fx.shape.input, fx.shape.output);
    if x.len() != calls.rows.len() * ib || expect.len() != calls.count() * ob || !ob.is_multiple_of(4) {
        return Err(Error::invalid("x.bin or expect.bin does not match probe.txt and the graph"));
    }
    let expect: Vec<f32> = expect.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
    let n = ob / 4;
    let (mut k, mut diffs) = (0, 0);
    let mut out = vec![0f32; n];
    for (r, row) in calls.rows.iter().enumerate() {
        for (j, &id) in row.ids.iter().enumerate() {
            let offset = TABLE + u64::from(id) * calls.stride;
            let upload = (j == 0).then(|| &x[r * ib..(r + 1) * ib]);
            out.fill(0.);
            let us = call(offset, upload, bytemuck::cast_slice_mut(&mut out))?;
            outputs.extend_from_slice(bytemuck::cast_slice(&out));
            let want = &expect[k * n..(k + 1) * n];
            let c = compare(&out, want);
            diffs += usize::from(!c.ok);
            emit(format!(
                "call {k} row={r} token={} id={id} weight=+{offset} input={} {NPU_TIME_FIELD}={us} exact={}/{} max_abs={:.3e} cos={:.8} {}",
                row.token,
                if upload.is_some() { "upload" } else { "kept" },
                c.exact,
                want.len(),
                c.max_abs,
                c.cos,
                if c.ok { "MATCH" } else { "DIFF" }
            ));
            k += 1;
        }
    }
    Ok(Report { calls: k, diffs, pass: diffs == 0 })
}

fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| Error::system(&path.display().to_string(), &e))
}

/// Load `dir`, run every call on the device (or take the outputs from
/// `replay`, a dump of an earlier run, without opening the device), and
/// write the outputs in call order to `dump`, also after a failed call.
pub fn run(
    dir: &Path,
    spin_us: u32,
    dump: Option<&Path>,
    replay: Option<&Path>,
    emit: &mut dyn FnMut(String),
) -> Result<Report> {
    let calls = Calls::parse(
        &std::fs::read_to_string(dir.join("probe.txt"))
            .map_err(|e| Error::system(&dir.join("probe.txt").display().to_string(), &e))?,
    )?;
    let plan = SessionPlan::open(&[dir.join("experts.dxnn")])?;
    let m = &plan.models()[0];
    let shape = Shape {
        input: m.input_bytes as usize,
        output: m.output_bytes as usize,
        output_arena: m.output_arena as usize,
        weight: u64::from(m.weight.size),
    };
    let table = read(&dir.join("table.bin"))?;
    let bytes = arena_bytes(&calls, shape, table.len() as u64)?;
    let fx = Fixture { calls, shape, x: read(&dir.join("x.bin"))?, expect: read(&dir.join("expect.bin"))? };
    emit(format!(
        "expert-probe rows={} calls={} stride={} experts={} weight_bytes={} input_bytes={} output_bytes={} \
         arena_bytes={bytes} table=+{TABLE} io=+{IO}{}",
        fx.calls.rows.len(),
        fx.calls.count(),
        fx.calls.stride,
        table.len() as u64 / fx.calls.stride,
        shape.weight,
        shape.input,
        shape.output,
        if replay.is_some() { " replay" } else { "" }
    ));
    let mut outputs = Vec::with_capacity(fx.calls.count() * shape.output);
    let result = match replay {
        Some(path) => {
            let saved = read(path)?;
            if saved.len() != fx.calls.count() * shape.output {
                return Err(Error::invalid("replay file does not hold one output per call"));
            }
            let mut chunks = saved.chunks_exact(shape.output);
            let replayed = |_: u64, _: Option<&[u8]>, out: &mut [u8]| {
                out.copy_from_slice(chunks.next().expect("one output per call"));
                Ok(0)
            };
            drive(&fx, &mut outputs, replayed, emit)
        }
        None => {
            let arena = Arena { bytes, tables: vec![(TABLE, table)], ..Arena::default() };
            let mut s = plan.with_arena(arena).load(Submission::Fast, spin_us)?;
            let device = |offset: u64, upload: Option<&[u8]>, out: &mut [u8]| {
                s.arena_call(ArenaCall { graph: 0, input: IO, row: Some(offset) }, upload, Some(out))
            };
            drive(&fx, &mut outputs, device, emit)
        }
    };
    if let Some(path) = dump {
        std::fs::write(path, &outputs).map_err(|e| Error::system(&path.display().to_string(), &e))?;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: Shape = Shape { input: 64, output: 32, output_arena: 64, weight: 96 };

    fn calls() -> Calls {
        Calls::parse("# two rows\nstride 128\nrow 0 token 7 ids 2 0 3\nrow 1 token 9 ids 1 3\n").unwrap()
    }

    /// A stand-in device: the output of a call is a function of the input
    /// kept in the arena and the WEIGHT bytes at the bound offset.
    struct Card {
        arena: Vec<u8>,
        shift: u64,
    }

    fn eval(input: &[u8], weight: &[u8]) -> Vec<f32> {
        (0..8).map(|i| f32::from(input[i]) * 0.25 + f32::from(weight[i * 4]) - f32::from(weight[95 - i])).collect()
    }

    impl Card {
        fn new(table: &[u8]) -> Self {
            let mut arena = vec![0u8; (TABLE as usize) + table.len()];
            arena[TABLE as usize..].copy_from_slice(table);
            Self { arena, shift: 0 }
        }

        fn call(&mut self, offset: u64, upload: Option<&[u8]>, out: &mut [u8]) -> Result<u32> {
            if let Some(u) = upload {
                self.arena[IO as usize..IO as usize + u.len()].copy_from_slice(u);
            }
            let at = (offset + self.shift) as usize;
            let y = eval(&self.arena[IO as usize..IO as usize + SHAPE.input], &self.arena[at..at + 96]);
            out.copy_from_slice(bytemuck::cast_slice(&y));
            Ok(3)
        }
    }

    fn fixture() -> (Fixture, Vec<u8>) {
        let calls = calls();
        let table: Vec<u8> = (0..4 * 128).map(|i| (i * 7 % 251) as u8).collect();
        let x: Vec<u8> = (0..2 * 64).map(|i| (i * 3 % 200) as u8).collect();
        let mut expect = Vec::new();
        for (r, row) in calls.rows.iter().enumerate() {
            for &id in &row.ids {
                let w = &table[id as usize * 128..id as usize * 128 + 96];
                expect.extend_from_slice(bytemuck::cast_slice(&eval(&x[r * 64..(r + 1) * 64], w)));
            }
        }
        (Fixture { calls, shape: SHAPE, x, expect }, table)
    }

    #[test]
    fn calls_parse_and_reject_malformed_files() {
        let c = calls();
        assert_eq!(c.stride, 128);
        assert_eq!(c.rows[1], Row { token: 9, ids: vec![1, 3] });
        assert_eq!(c.count(), 5);
        for bad in [
            "row 0 token 1 ids 2\n",
            "stride 100\nrow 0 token 1 ids 2\n",
            "stride 128\nrow 1 token 1 ids 2\n",
            "stride 128\nrow 0 token 1 ids\n",
            "stride 128\nrow 0 token x ids 2\n",
            "stride 128\n",
            "stride 128\nstride 128\nrow 0 token 1 ids 2\n",
        ] {
            assert!(Calls::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn compare_applies_the_fixed_terms() {
        let want: Vec<f32> = (0..64).map(|i| (i as f32 - 20.) * 0.1).collect();
        let c = compare(&want, &want);
        assert_eq!((c.exact, c.max_abs, c.ok), (64, 0., true));
        assert!((c.cos - 1.).abs() < 1e-12);
        let mut near = want.clone();
        near[10] += 4e-4;
        assert!(compare(&near, &want).ok);
        let mut far = want.clone();
        far[10] = want[10] + ABS + REL * want[10].abs() + 1e-4;
        assert!(!compare(&far, &want).ok);
        let mut nan = want.clone();
        nan[3] = f32::NAN;
        let c = compare(&nan, &want);
        assert!(!c.ok && c.max_abs.is_nan());
        let zero = vec![0f32; 64];
        assert!(compare(&zero, &zero).ok);
        assert!(!compare(&want, &zero).ok);
    }

    #[test]
    fn arena_holds_the_table_past_the_io_and_every_id_inside_it() {
        let c = calls();
        assert_eq!(arena_bytes(&c, SHAPE, 512).unwrap(), (TABLE + 512).next_multiple_of(PAGE));
        assert!(arena_bytes(&c, SHAPE, 384).is_err(), "id 3 needs four rows");
        assert!(arena_bytes(&c, SHAPE, 500).is_err());
        assert!(arena_bytes(&c, Shape { weight: 200, ..SHAPE }, 512).is_err());
        assert!(arena_bytes(&c, Shape { input: TABLE as usize, ..SHAPE }, 512).is_err());
        assert!(arena_bytes(&c, Shape { output: 0, ..SHAPE }, 512).is_err());
    }

    #[test]
    fn calls_rebind_each_row_and_upload_once_per_row() {
        let (fx, table) = fixture();
        let mut card = Card::new(&table);
        let (mut lines, mut outputs, mut seen) = (Vec::new(), Vec::new(), Vec::new());
        let device = |off, up: Option<&[u8]>, out: &mut [u8]| {
            seen.push((off, up.is_some()));
            card.call(off, up, out)
        };
        let r = drive(&fx, &mut outputs, device, &mut |l| lines.push(l)).unwrap();
        assert!(r.pass && r.calls == 5 && r.diffs == 0, "{lines:?}");
        assert_eq!(outputs, fx.expect);
        let t = TABLE;
        assert_eq!(seen, [(t + 256, true), (t, false), (t + 384, false), (t + 128, true), (t + 384, false)]);
        assert!(lines[0].starts_with("call 0 row=0 token=7 id=2 weight=+1048832 input=upload fw_us=3 exact=8/8"));
        assert!(lines.iter().all(|l| l.ends_with(" MATCH")));
    }

    #[test]
    fn a_shifted_binding_or_a_missing_upload_shows_as_diff() {
        let (fx, table) = fixture();
        let mut card = Card::new(&table);
        card.shift = 128;
        card.arena.extend_from_slice(&[0; 128]);
        let mut lines = Vec::new();
        let r = drive(&fx, &mut Vec::new(), |o, u, out| card.call(o, u, out), &mut |l| lines.push(l)).unwrap();
        assert!(!r.pass && r.diffs == 5, "{lines:?}");
        assert!(lines.iter().all(|l| l.ends_with(" DIFF")));
        let mut card = Card::new(&table);
        let r = drive(&fx, &mut Vec::new(), |o, _, out| card.call(o, None, out), &mut |_| {}).unwrap();
        assert!(!r.pass);
        let short = Fixture { x: fx.x[..64].to_vec(), ..fx };
        assert!(drive(&short, &mut Vec::new(), |_, _, _| Ok(0), &mut |_| {}).is_err());
    }
}
