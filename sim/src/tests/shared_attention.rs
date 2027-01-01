// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{Arena, ArenaCall, PAGE, PathBuf, Session, SessionPlan, Submission, register};
use dx_llm::npu_attn::shared::{Graphs, Row, SharedAttention, Slab, Storage};
use std::path::Path;

const GUARD: u64 = 256;

struct Fixture<'a> {
    kit: &'a Path,
    graph: &'a str,
    shape: Slab,
}

impl Fixture<'_> {
    fn plan(&self) -> SessionPlan {
        let Slab { capacity, width, kv_heads, packed, .. } = self.shape;
        let mut names = vec![self.kit.join("g").join(format!("{}.dxnn", self.graph))];
        names.extend(
            [
                self.shape.header_words(),
                capacity,
                if packed { kv_heads * width } else { width },
                self.shape.output_words(),
                64,
                1024,
            ]
            .map(|n| self.kit.join("g").join(format!("move-{n}.dxnn"))),
        );
        SessionPlan::open(&names).unwrap()
    }

    fn data(&self, folder: &str, case: &str) -> Vec<u8> {
        std::fs::read(self.kit.join(folder).join(format!("{}-{case}.bin", self.graph))).unwrap()
    }

    fn state(&self, plan: &SessionPlan, slab: u64, masks: u64, zero: u64, bytes: u64, limit: usize) -> SharedAttention {
        let graphs = Graphs { attention: 0, header: 1, mask: 2, cache: 3, output: 4 };
        SharedAttention::new(plan, self.shape, graphs, Storage { slab, masks, zero, bytes, limit }).unwrap()
    }

    fn read(&self, s: &mut Session, graph: usize, read_at: u64, source: u64, expected: &[u8]) {
        let width = s.model(graph).unwrap().output_bytes as usize;
        assert!(!expected.is_empty() && expected.len().is_multiple_of(width));
        for (part, expected) in expected.chunks_exact(width).enumerate() {
            let at = source + (part * width) as u64;
            let mut out = vec![0; width];
            s.arena_call(ArenaCall { graph, input: read_at, row: Some(at) }, None, Some(&mut out)).unwrap();
            assert_eq!(out, expected, "{} at {at}", self.graph);
        }
    }
}

#[derive(Default)]
struct Buffers {
    next: u64,
    tables: Vec<(u64, Vec<u8>)>,
}

impl Buffers {
    fn reserve(&mut self, bytes: u64) -> u64 {
        let at = self.next;
        self.next += bytes.next_multiple_of(64);
        at
    }

    fn put(&mut self, data: Vec<u8>) -> u64 {
        let at = self.reserve(data.len() as u64);
        self.tables.push((at, data));
        at
    }

    fn load(self, plan: SessionPlan) -> Session {
        let bytes = self.next.next_multiple_of(PAGE);
        plan.with_arena(Arena { bytes, tables: self.tables, ..Default::default() }).load(Submission::Fast, 0).unwrap()
    }

    fn slab(&mut self, plan: &SessionPlan, scratch_fill: u8) -> u64 {
        self.put(vec![scratch_fill; GUARD as usize]);
        let attention = &plan.models()[0];
        let slab = self.reserve(u64::from(attention.input_bytes));
        self.put(vec![scratch_fill; attention.output_arena as usize]);
        self.put(vec![scratch_fill; GUARD as usize]);
        slab
    }
}

fn prefill(f: &Fixture<'_>, fill: u8) {
    let plan = f.plan();
    let limit = 16;
    let Slab { width, capacity, kv_heads, packed, .. } = f.shape;
    let header_size = 4 * f.shape.header_words();
    let cache_start = header_size + 4 * capacity;
    let mut buffers = Buffers::default();
    let slab = buffers.slab(&plan, fill);
    let other_slab = buffers.slab(&plan, fill);
    let masks = (1..=limit)
        .flat_map(|live| (0..capacity).flat_map(move |t| f32::from(u8::from(t < live)).to_le_bytes()))
        .collect();
    let masks = buffers.put(masks);
    let cache_move_bytes = 4 * if packed { kv_heads * width } else { width };
    let zero = buffers.reserve(cache_move_bytes as u64);
    let guard = vec![fill; GUARD as usize];
    let rows: Vec<_> = (1..=limit)
        .map(|n| {
            let frame = f.data("in", &n.to_string());
            let header = buffers.put(frame[..header_size].to_vec());
            buffers.put(guard.clone());
            let output = buffers.reserve(4 * f.shape.output_words() as u64);
            Row { header, output }
        })
        .collect();
    let read_at = buffers.reserve(GUARD + 4 * f.shape.output_words().max(1024) as u64);
    let arena_bytes = buffers.next.next_multiple_of(PAGE);
    let mut a = f.state(&plan, slab, masks, zero, arena_bytes, limit);
    let mut b = f.state(&plan, other_slab, masks, zero, arena_bytes, limit);
    let input_size = u64::from(plan.models()[0].input_bytes);
    let arena_end = slab + input_size + u64::from(plan.models()[0].output_arena);
    let mut session = buffers.load(plan);

    let bad_chunk = [rows[0], Row { header: rows[0].output, output: rows[1].output }];
    assert!(a.append(&mut session, 0, &bad_chunk).is_err());
    assert_eq!(a.next(), 0);
    f.read(&mut session, 3, read_at, slab + cache_start as u64, &vec![0; cache_move_bytes]);
    a.append(&mut session, 0, &rows[..1]).unwrap();
    assert!(a.append(&mut session, 0, &rows[..1]).is_err());
    b.append(&mut session, 0, &rows[..1]).unwrap();
    a.append(&mut session, 1, &rows[1..5]).unwrap();
    a.append(&mut session, 5, &rows[5..]).unwrap();
    assert_eq!(a.next(), limit);
    assert!(a.append(&mut session, limit, &rows[..1]).is_err());
    assert_eq!(a.next(), limit);

    for (pos, row) in rows.iter().enumerate() {
        f.read(&mut session, 4, read_at, row.output, &f.data("sim", &(pos + 1).to_string()));
        f.read(&mut session, 5, read_at, row.output - GUARD, &guard);
    }

    // Both cache planes, every head, and each live row must match the
    // staged headers, including the current row. Rejected/overflowing
    // appends and masked future rows must leave the cache untouched.
    let full = f.data("in", &limit.to_string());
    let cache = |head: usize, plane: usize, pos: usize| {
        cache_start
            + 4 * width
                * if packed { (plane * capacity + pos) * kv_heads + head } else { (2 * head + plane) * capacity + pos }
    };
    let live_cache = |s: &mut Session, base, live, cleared| {
        let moves = if packed { 1 } else { kv_heads };
        for head in 0..moves {
            for plane in 0..2 {
                for pos in 0..=live {
                    let offset = cache(head, plane, pos);
                    let expected = if cleared || pos == live {
                        vec![0; cache_move_bytes]
                    } else {
                        full[offset..offset + cache_move_bytes].to_vec()
                    };
                    f.read(s, 3, read_at, base + offset as u64, &expected);
                }
            }
        }
    };
    live_cache(&mut session, slab, limit, false);
    assert_eq!(b.next(), 1);
    // Fault injection after replay. Use the mover's unused INPUT to inject
    // nonfinite stale state. The write stays inside the live cache rows.
    let stale = f32::NAN.to_le_bytes().repeat(64);
    session
        .arena_call(ArenaCall { graph: 5, input: slab + cache_start as u64, row: Some(zero) }, Some(&stale), None)
        .unwrap();
    a.reset(&mut session).unwrap();
    assert_eq!(a.next(), 0);
    live_cache(&mut session, slab, limit, true);
    live_cache(&mut session, other_slab, 1, false);
    f.read(&mut session, 5, read_at, slab - GUARD, &guard);
    f.read(&mut session, 5, read_at, arena_end, &guard);
    a.append(&mut session, 0, &rows[..1]).unwrap();
    f.read(&mut session, 4, read_at, rows[0].output, &f.data("sim", "1"));
}

fn frozen(f: &Fixture<'_>, cases: &[&str], fill: u8) {
    let plan = f.plan();
    let header_size = 4 * f.shape.header_words();
    let cache_start = header_size + 4 * f.shape.capacity;
    let mut buffers = Buffers::default();
    let slab = buffers.slab(&plan, fill);
    let input = f.data("in", cases[0]);
    let cache = &input[cache_start..];
    buffers.tables.push((slab + cache_start as u64, cache.to_vec()));
    let masks = buffers.reserve(4 * f.shape.capacity as u64);
    let zero = buffers.reserve(4 * f.shape.width as u64);
    let guard = vec![fill; GUARD as usize];
    let rows: Vec<_> = cases
        .iter()
        .map(|case| {
            let frame = f.data("in", case);
            assert_eq!(&frame[cache_start..], cache);
            let header = buffers.put(frame[..header_size].to_vec());
            let mask = buffers.put(frame[header_size..cache_start].to_vec());
            buffers.put(guard.clone());
            let output = buffers.reserve(4 * f.shape.output_words() as u64);
            (Row { header, output }, mask)
        })
        .collect();
    let read_at = buffers.reserve(GUARD + 4 * f.shape.output_words().max(1024) as u64);
    let a = f.state(&plan, slab, masks, zero, buffers.next.next_multiple_of(PAGE), 1);
    let mut session = buffers.load(plan);
    for (&case, (row, mask)) in cases.iter().zip(rows) {
        a.attend_frozen(&mut session, row, mask).unwrap();
        f.read(&mut session, 4, read_at, row.output, &f.data("sim", case));
        f.read(&mut session, 5, read_at, row.output - GUARD, &guard);
    }
    f.read(&mut session, 6, read_at, slab + cache_start as u64, cache);
    assert_eq!(a.next(), 0);
}

#[test]
#[ignore = "requires DEVICE_ATTENTION_KIT from device_core_attention.py and its matching dxcc-sim"]
fn shared_attention_kit_replays_with_zero_host_io_until_diagnostics() {
    register();
    let kit = PathBuf::from(std::env::var_os("DEVICE_ATTENTION_KIT").unwrap());
    for fill in [0x27, 0x61] {
        let tts = Slab { width: 128, capacity: 64, heads: 16, kv_heads: 8, residual: 1024, packed: false };
        prefill(&Fixture { kit: &kit, graph: "tts-head", shape: tts }, fill);
        prefill(&Fixture { kit: &kit, graph: "tts-packed", shape: Slab { packed: true, ..tts } }, fill);
        let full = Slab { width: 64, capacity: 192, heads: 1, kv_heads: 1, residual: 64, packed: false };
        let single = Slab { width: 128, capacity: 256, ..full };
        frozen(
            &Fixture { kit: &kit, graph: "single", shape: single },
            &["0", "1", "16", "63", "64", "65", "127", "128", "256"],
            fill,
        );
        frozen(&Fixture { kit: &kit, graph: "full", shape: full }, &["189", "image"], fill);
        let cross = Slab { heads: 3, ..full };
        for graph in ["cross", "cross-pv1", "cross-pv2"] {
            frozen(&Fixture { kit: &kit, graph, shape: cross }, &["73"], fill);
        }
        let state = Slab { heads: 15, kv_heads: 5, residual: 960, ..full };
        frozen(&Fixture { kit: &kit, graph: "statelast", shape: state }, &["176", "177"], fill);
    }
}
