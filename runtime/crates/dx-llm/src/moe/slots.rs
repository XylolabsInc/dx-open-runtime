// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Device canaries for slot calls: one expert-slot graph run from a
//! command list stored in the session arena instead of its own commands.
//!
//! - `stale`: an earlier call A, a graph whose input span covers the
//!   list from record `first` to its end, uploads one of two lists before
//!   every call B of the slot graph. The lists alternate, back to back, and
//!   every output of B must match the simulator's output of the list just
//!   uploaded. An output that matches the other list's instead is stale;
//!   one that matches neither stops the loop.
//! - `wide`: the list's WEIGHT sources point at table sections far into
//!   the arena (`ids` times `stride`), with the WEIGHT base at the table
//!   start and a WEIGHT span that reaches the last section. A call that
//!   differs stops the loop.
//!
//! `DIR` holds `slots.dxnn`, `x.bin` (B's input), the lists (`list0.bin`
//! and `list1.bin`, or `list.bin`), the expected outputs (`y0.bin` and
//! `y1.bin`, or `y.bin`), `stage.dxnn` (graph A, `stale`) or `sections.bin`
//! (one section per id, `wide`), and `probe.txt`:
//!
//! ```text
//! mode stale        mode wide
//! slots 3           slots 3
//! first 2           stride 1200128
//! iterations 1000   ids 112 895 2966
//!                   calls 4
//! ```

use super::probe::{NPU_TIME_FIELD, compare};
use crate::{Error, Result};
use dx_rt::{Arena, ArenaBinding, ArenaCall, COMMAND_BYTES, SessionPlan, Submission};
use dx_uapi::PAGE;
use std::path::Path;

/// B's input and output arena sit at the arena start.
const IO: u64 = 0;
/// The stored command list.
pub const CMDS: u64 = 256 << 10;
/// The table of a `wide` probe.
pub const TABLE: u64 = 1 << 20;
/// Lines printed for failed calls, at most.
const SHOWN: usize = 40;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mode {
    Stale { first: u64, iterations: usize },
    Wide { stride: u64, ids: Vec<u64>, calls: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub slots: usize,
    pub mode: Mode,
}

fn bad(what: &str) -> Error {
    Error::invalid(format!("probe.txt: {what}"))
}

fn num(w: &str) -> Result<u64> {
    w.parse::<u64>().map_err(|_| bad(&format!("not a number: {w}")))
}

impl Spec {
    pub fn parse(text: &str) -> Result<Self> {
        let mut keys = std::collections::BTreeMap::new();
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let mut words = line.split_whitespace();
            let key = words.next().expect("non-empty line");
            if keys.insert(key.to_owned(), words.map(str::to_owned).collect::<Vec<_>>()).is_some() {
                return Err(bad(&format!("{key} given twice")));
            }
        }
        let one = |k: &str| match keys.get(k).map(Vec::as_slice) {
            Some([v]) => num(v),
            _ => Err(bad(&format!("{k} needs one number"))),
        };
        let slots = usize::try_from(one("slots")?).map_err(|_| bad("slots"))?;
        let mode = match keys.get("mode").map(Vec::as_slice) {
            Some([m]) if m == "stale" => Mode::Stale {
                first: one("first")?,
                iterations: usize::try_from(one("iterations")?).map_err(|_| bad("iterations"))?,
            },
            Some([m]) if m == "wide" => Mode::Wide {
                stride: one("stride")?,
                ids: keys.get("ids").ok_or_else(|| bad("no ids"))?.iter().map(|w| num(w)).collect::<Result<_>>()?,
                calls: usize::try_from(one("calls")?).map_err(|_| bad("calls"))?,
            },
            _ => return Err(bad("mode must be stale or wide")),
        };
        let known: &[&str] = match mode {
            Mode::Stale { .. } => &["mode", "slots", "first", "iterations"],
            Mode::Wide { .. } => &["mode", "slots", "stride", "ids", "calls"],
        };
        if let Some(k) = keys.keys().find(|k| !known.contains(&k.as_str())) {
            return Err(bad(&format!("unexpected key {k}")));
        }
        let ok = slots > 0
            && match &mode {
                Mode::Stale { iterations, .. } => *iterations > 0,
                Mode::Wide { stride, ids, calls } => {
                    *stride > 0 && stride.is_multiple_of(64) && ids.len() == slots && *calls > 0
                }
            };
        if !ok {
            return Err(bad(
                "slots, iterations and calls must be positive; a 64-byte multiple stride; one id per slot",
            ));
        }
        Ok(Self { slots, mode })
    }
}

#[derive(Debug, Default)]
pub struct Report {
    pub calls: usize,
    pub diffs: usize,
    pub stale: usize,
    pub pass: bool,
}

/// Per-slot verdict of one output against `want`, and whether every slot
/// instead matches `other` (the list not uploaded).
fn verdict(out: &[f32], want: &[f32], other: Option<&[f32]>, slots: usize) -> (Vec<super::probe::Compare>, bool) {
    let n = want.len() / slots;
    let per: Vec<_> = (0..slots).map(|s| compare(&out[s * n..(s + 1) * n], &want[s * n..(s + 1) * n])).collect();
    let stale = other
        .is_some_and(|o| o != want && (0..slots).all(|s| compare(&out[s * n..(s + 1) * n], &o[s * n..(s + 1) * n]).ok));
    (per, stale)
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|&w| f32::from_le_bytes(w)).collect()
}

/// The `stale` loop: before call k, `upload(k % 2)` rewrites the stored
/// list and `call` runs B (with B's input on the first call) into `out`.
pub fn drive_stale(
    want: [&[f32]; 2],
    slots: usize,
    iterations: usize,
    outputs: &mut Vec<u8>,
    mut step: impl FnMut(usize, bool, &mut [u8]) -> Result<u32>,
    emit: &mut dyn FnMut(String),
) -> Result<Report> {
    let n = want[0].len();
    if want[1].len() != n || n == 0 || !n.is_multiple_of(slots) {
        return Err(Error::invalid("y0.bin and y1.bin must hold one output of every slot"));
    }
    let mut out = vec![0f32; n];
    let mut r = Report::default();
    for k in 0..iterations {
        let which = k % 2;
        out.fill(0.);
        let us = step(which, k == 0, bytemuck::cast_slice_mut(&mut out))?;
        outputs.extend_from_slice(bytemuck::cast_slice(&out));
        let (per, stale) = verdict(&out, want[which], Some(want[1 - which]), slots);
        let ok = per.iter().all(|c| c.ok);
        r.calls += 1;
        r.diffs += usize::from(!ok);
        r.stale += usize::from(stale);
        let stop = !ok && !stale;
        if !ok && r.diffs <= SHOWN || k % 100 == 0 || k + 1 == iterations || stop {
            let worst = per.iter().map(|c| c.max_abs).fold(0f32, f32::max);
            let cos = per.iter().map(|c| c.cos).fold(1f64, f64::min);
            emit(format!(
                "stale call {k} list={which} {NPU_TIME_FIELD}={us} max_abs={worst:.3e} cos_min={cos:.8} {}",
                if ok {
                    "MATCH"
                } else if stale {
                    "STALE"
                } else {
                    "DIFF"
                }
            ));
        }
        if stop {
            emit(format!("stale stopped after call {k}: the output matches neither list"));
            break;
        }
    }
    r.pass = r.diffs == 0;
    emit(format!("stale iterations={} match={} stale={} diff={}", r.calls, r.calls - r.diffs, r.stale, r.diffs));
    Ok(r)
}

/// The `wide` loop: `calls` runs of B, each slot compared with `want`.
pub fn drive_wide(
    want: &[f32],
    ids: &[u64],
    stride: u64,
    calls: usize,
    outputs: &mut Vec<u8>,
    mut step: impl FnMut(bool, &mut [u8]) -> Result<u32>,
    emit: &mut dyn FnMut(String),
) -> Result<Report> {
    let slots = ids.len();
    if want.is_empty() || slots == 0 || !want.len().is_multiple_of(slots) {
        return Err(Error::invalid("y.bin must hold one output of every slot"));
    }
    let mut out = vec![0f32; want.len()];
    let mut r = Report::default();
    for k in 0..calls {
        out.fill(0.);
        let us = step(k == 0, bytemuck::cast_slice_mut(&mut out))?;
        outputs.extend_from_slice(bytemuck::cast_slice(&out));
        let (per, _) = verdict(&out, want, None, slots);
        let ok = per.iter().all(|c| c.ok);
        r.calls += 1;
        r.diffs += usize::from(!ok);
        for (s, c) in per.iter().enumerate() {
            emit(format!(
                "wide call {k} slot={s} id={} units={} weight=+{} {NPU_TIME_FIELD}={us} exact={}/{} max_abs={:.3e} cos={:.8} {}",
                ids[s],
                ids[s] * stride / 64,
                TABLE + ids[s] * stride,
                c.exact,
                want.len() / slots,
                c.max_abs,
                c.cos,
                if c.ok { "MATCH" } else { "DIFF" }
            ));
        }
        if !ok {
            emit(format!("wide stopped after call {k}"));
            break;
        }
    }
    r.pass = r.diffs == 0;
    Ok(r)
}

fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|e| Error::system(&path.display().to_string(), &e))
}

/// Load `dir`, run its canary on the device (or take B's outputs from
/// `replay` without opening the device) and write B's outputs in call
/// order to `dump`, also after a failed call.
pub fn run(
    dir: &Path,
    spin_us: u32,
    dump: Option<&Path>,
    replay: Option<&Path>,
    emit: &mut dyn FnMut(String),
) -> Result<(Spec, Report)> {
    let f = |name: &str| dir.join(name);
    let spec = Spec::parse(
        &std::fs::read_to_string(f("probe.txt"))
            .map_err(|e| Error::system(&f("probe.txt").display().to_string(), &e))?,
    )?;
    let stale = matches!(spec.mode, Mode::Stale { .. });
    let paths = if stale { vec![f("stage.dxnn"), f("slots.dxnn")] } else { vec![f("slots.dxnn")] };
    let plan = SessionPlan::open(&paths)?;
    let b = plan.models().len() - 1;
    let m = &plan.models()[b];
    let (ib, ob, extent) =
        (m.input_bytes as usize, m.output_bytes as usize, u64::from(m.input_bytes) + u64::from(m.output_arena));
    let list_bytes = COMMAND_BYTES * u64::from(m.commands);
    let x = read(&f("x.bin"))?;
    if x.len() != ib || ob == 0 || !ob.is_multiple_of(4 * spec.slots) || extent > CMDS || CMDS + list_bytes > TABLE {
        return Err(Error::invalid("x.bin, the slot count or the graph's I/O does not fit the probe layout"));
    }
    let lists = if stale { vec![read(&f("list0.bin"))?, read(&f("list1.bin"))?] } else { vec![read(&f("list.bin"))?] };
    let ys = if stale { vec![read(&f("y0.bin"))?, read(&f("y1.bin"))?] } else { vec![read(&f("y.bin"))?] };
    if lists.iter().any(|l| l.len() as u64 != list_bytes) || ys.iter().any(|y| y.len() != ob) {
        return Err(Error::invalid("each list needs the slot graph's record count and each output its output size"));
    }
    let want: Vec<Vec<f32>> = ys.iter().map(|y| floats(y)).collect();
    let saved = replay.map(read).transpose()?;
    let mut chunks = saved.as_deref().map(|s| s.chunks_exact(ob));
    let mut replayed = |out: &mut [u8]| -> Result<u32> {
        out.copy_from_slice(
            chunks.as_mut().and_then(Iterator::next).ok_or_else(|| Error::invalid("replay file is short"))?,
        );
        Ok(0)
    };
    let mut outputs = Vec::new();
    let result = match spec.mode.clone() {
        Mode::Stale { first, iterations } => {
            let a = &plan.models()[0];
            let a_in = CMDS + first * COMMAND_BYTES;
            let tail = list_bytes.checked_sub(first * COMMAND_BYTES).filter(|&t| t > 0);
            let tail = tail.ok_or_else(|| bad("first must lie inside the list"))?;
            if u64::from(a.input_bytes) < tail || !a_in.is_multiple_of(64) {
                return Err(Error::invalid("stage.dxnn's input span must cover the list from record first to its end"));
            }
            let bytes = (a_in + u64::from(a.input_bytes) + u64::from(a.output_arena)).next_multiple_of(PAGE);
            let payload: Vec<Vec<u8>> = lists
                .iter()
                .map(|l| {
                    let mut p = vec![0u8; a.input_bytes as usize];
                    p[..tail as usize].copy_from_slice(&l[(first * COMMAND_BYTES) as usize..]);
                    p
                })
                .collect();
            emit(format!(
                "slot-probe mode=stale slots={} commands={} list=+{CMDS}..+{} upload=+{a_in}..+{} (records {first}-{}) \
                 iterations={iterations} arena_bytes={bytes}{}",
                spec.slots,
                m.commands,
                CMDS + list_bytes,
                a_in + u64::from(a.input_bytes),
                m.commands - 1,
                if replay.is_some() { " replay" } else { "" }
            ));
            let want = [&want[0][..], &want[1][..]];
            if saved.is_some() {
                drive_stale(want, spec.slots, iterations, &mut outputs, |_, _, out| replayed(out), emit)
            } else {
                let arena = Arena { bytes, tables: vec![(CMDS, lists[0].clone())], ..Arena::default() };
                let mut s = plan.with_arena(arena).load(Submission::Fast, spin_us)?;
                let bound = ArenaBinding { cmds: Some(CMDS), ..ArenaBinding::default() };
                let step = |which: usize, first_call: bool, out: &mut [u8]| {
                    s.arena_call(ArenaCall { graph: 0, input: a_in, row: None }, Some(&payload[which]), None)?;
                    let call = ArenaCall { graph: b, input: IO, row: None };
                    s.arena_call_bound(call, bound, first_call.then_some(&x[..]), Some(out))
                };
                drive_stale(want, spec.slots, iterations, &mut outputs, step, emit)
            }
        }
        Mode::Wide { stride, ids, calls } => {
            let sections = read(&f("sections.bin"))?;
            let span =
                (ids.iter().max().copied().unwrap_or(0) + 1).checked_mul(stride).filter(|&s| s <= u64::from(u32::MAX));
            let span = span.ok_or_else(|| bad("the table span must fit 32 bits"))?;
            if sections.len() as u64 != stride * ids.len() as u64 {
                return Err(Error::invalid("sections.bin needs one stride-sized section per id"));
            }
            let bytes = (TABLE + span).next_multiple_of(PAGE);
            emit(format!(
                "slot-probe mode=wide slots={} commands={} list=+{CMDS} table=+{TABLE} stride={stride} ids={ids:?} \
                 weight_bytes={span} arena_bytes={bytes} calls={calls}{}",
                spec.slots,
                m.commands,
                if replay.is_some() { " replay" } else { "" }
            ));
            if saved.is_some() {
                drive_wide(&want[0], &ids, stride, calls, &mut outputs, |_, out| replayed(out), emit)
            } else {
                let mut tables = vec![(CMDS, lists[0].clone())];
                for (i, &id) in ids.iter().enumerate() {
                    let s = (i as u64 * stride) as usize;
                    tables.push((TABLE + id * stride, sections[s..s + stride as usize].to_vec()));
                }
                let mut s =
                    plan.with_arena(Arena { bytes, tables, ..Arena::default() }).load(Submission::Fast, spin_us)?;
                let bound = ArenaBinding { cmds: Some(CMDS), weight_bytes: Some(span), ..ArenaBinding::default() };
                let step = |first_call: bool, out: &mut [u8]| {
                    let call = ArenaCall { graph: 0, input: IO, row: Some(TABLE) };
                    s.arena_call_bound(call, bound, first_call.then_some(&x[..]), Some(out))
                };
                drive_wide(&want[0], &ids, stride, calls, &mut outputs, step, emit)
            }
        }
    };
    if let Some(path) = dump {
        std::fs::write(path, &outputs).map_err(|e| Error::system(&path.display().to_string(), &e))?;
    }
    result.map(|r| (spec, r))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_parse_and_reject_malformed_files() {
        let s = Spec::parse("mode stale\nslots 3\nfirst 2\niterations 1000\n").unwrap();
        assert_eq!(s, Spec { slots: 3, mode: Mode::Stale { first: 2, iterations: 1000 } });
        let w = Spec::parse("# far\nmode wide\nslots 3\nstride 1200128\nids 112 895 2966\ncalls 4\n").unwrap();
        assert_eq!(w.mode, Mode::Wide { stride: 1200128, ids: vec![112, 895, 2966], calls: 4 });
        for bad in [
            "mode stale\nslots 3\nfirst 2\n",
            "mode stale\nslots 3\nfirst 2\niterations 0\n",
            "mode stale\nslots 3\nfirst 2\niterations 5\nids 1\n",
            "mode wide\nslots 3\nstride 1200130\nids 1 2 3\ncalls 1\n",
            "mode wide\nslots 3\nstride 64\nids 1 2\ncalls 1\n",
            "mode odd\nslots 1\n",
            "mode stale\nmode stale\nslots 1\nfirst 0\niterations 1\n",
        ] {
            assert!(Spec::parse(bad).is_err(), "{bad:?}");
        }
    }

    /// A stand-in card: the arena's stored list decides B's output. With
    /// `cache`, B keeps running the list it saw first, as a device that
    /// cached or prefetched the records would.
    struct Card {
        arena: Vec<u8>,
        cache: Option<Vec<u8>>,
        caching: bool,
    }

    const FIRST: usize = 2;
    const REC: usize = COMMAND_BYTES as usize;

    fn list(seed: u8) -> Vec<u8> {
        (0..6 * REC).map(|i| if i / REC >= FIRST && i % 97 == 0 { seed } else { (i % 7) as u8 }).collect()
    }

    fn output(list: &[u8]) -> Vec<f32> {
        (0..6).map(|s| list.iter().skip(s).step_by(97).map(|&b| f32::from(b)).sum::<f32>() + s as f32).collect()
    }

    impl Card {
        fn upload(&mut self, at: usize, bytes: &[u8]) {
            self.arena[at..at + bytes.len()].copy_from_slice(bytes);
        }

        fn run_b(&mut self, out: &mut [u8]) {
            let live = self.arena[CMDS as usize..CMDS as usize + 6 * REC].to_vec();
            let used = if self.caching { self.cache.get_or_insert(live).clone() } else { live };
            out.copy_from_slice(bytemuck::cast_slice(&output(&used)));
        }
    }

    fn stale_run(caching: bool) -> (Report, Vec<String>) {
        let lists = [list(11), list(23)];
        let want = [output(&lists[0]), output(&lists[1])];
        let mut card = Card { arena: vec![0; 1 << 20], cache: None, caching };
        card.upload(CMDS as usize, &lists[0]);
        let mut lines = Vec::new();
        let step = |which: usize, _: bool, out: &mut [u8]| {
            let tail = &lists[which][FIRST * REC..];
            card.upload(CMDS as usize + FIRST * REC, tail);
            card.run_b(out);
            Ok(1)
        };
        let r = drive_stale([&want[0], &want[1]], 3, 250, &mut Vec::new(), step, &mut |l| lines.push(l)).unwrap();
        (r, lines)
    }

    #[test]
    fn alternating_lists_match_and_a_cached_list_shows_as_stale() {
        let (r, lines) = stale_run(false);
        assert!(r.pass && r.calls == 250 && r.stale == 0, "{lines:?}");
        assert_eq!(lines.last().unwrap(), "stale iterations=250 match=250 stale=0 diff=0");
        let (r, lines) = stale_run(true);
        assert!(!r.pass && r.diffs == 125 && r.stale == 125, "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("stale call 1 list=1") && l.ends_with(" STALE")));
    }

    #[test]
    fn an_output_matching_neither_list_stops_the_loop() {
        let want = [vec![1f32, 2., 3.], vec![4f32, 5., 6.]];
        let mut lines = Vec::new();
        let step = |which: usize, _: bool, out: &mut [u8]| {
            let y: [f32; 3] = if which == 1 { [9., 9., 9.] } else { [1., 2., 3.] };
            out.copy_from_slice(bytemuck::cast_slice(&y));
            Ok(0)
        };
        let r = drive_stale([&want[0], &want[1]], 3, 1000, &mut Vec::new(), step, &mut |l| lines.push(l)).unwrap();
        assert!(!r.pass && r.calls == 2 && r.diffs == 1 && r.stale == 0, "{lines:?}");
        assert!(lines.iter().any(|l| l == "stale stopped after call 1: the output matches neither list"));
    }

    #[test]
    fn wide_calls_compare_every_slot() {
        let want: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.).collect();
        let mut lines = Vec::new();
        let mut outputs = Vec::new();
        let good = |_: bool, out: &mut [u8]| {
            out.copy_from_slice(bytemuck::cast_slice(&want));
            Ok(2)
        };
        let r = drive_wide(&want, &[112, 895, 2966], 1200128, 2, &mut outputs, good, &mut |l| lines.push(l)).unwrap();
        assert!(r.pass && r.calls == 2 && lines.len() == 6, "{lines:?}");
        assert!(lines[2].starts_with("wide call 0 slot=2 id=2966 units=55618432 weight=+3560628224 fw_us=2 exact=4/4"));
        assert_eq!(outputs.len(), 2 * 12 * 4);
        let mut bad = want.clone();
        bad[9] += 1.;
        let shifted = |_: bool, out: &mut [u8]| {
            out.copy_from_slice(bytemuck::cast_slice(&bad));
            Ok(2)
        };
        let mut lines = Vec::new();
        let r = drive_wide(&want, &[1, 2, 3], 64, 3, &mut Vec::new(), shifted, &mut |l| lines.push(l)).unwrap();
        assert!(!r.pass && r.calls == 1 && lines[2].ends_with(" DIFF") && lines[1].ends_with(" MATCH"));
        assert_eq!(lines.last().unwrap(), "wide stopped after call 0");
    }
}
