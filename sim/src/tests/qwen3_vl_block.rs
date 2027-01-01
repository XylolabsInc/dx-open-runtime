// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{ArenaCall, PathBuf, Session, SessionPlan, Submission, register};
use dx_llm::resident::qwen3_vl::{
    BlockGraphs, BlockLayout, BlockShape, BlockTables, EPS, FFN, GUARD_BYTES, HEAD_DIM, HEADS, KV_HEADS, Qwen3VlBlock,
    ROPE_THETA, WIDTH,
};
use std::path::Path;

const Q_W: usize = HEADS * HEAD_DIM;
const KV_W: usize = KV_HEADS * HEAD_DIM;
const QKV_W: usize = Q_W + 2 * KV_W;
const CHECK_POSITIONS: [usize; 5] = [0, 1, 63, 64, 127];

fn read_f32s(path: &Path, expected: usize) -> Vec<f32> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    assert_eq!(raw.len(), expected * 4, "unexpected byte length in {}", path.display());
    raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn read_i8s(path: &Path, expected: usize) -> Vec<i8> {
    let raw = std::fs::read(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    assert_eq!(raw.len(), expected, "unexpected byte length in {}", path.display());
    raw.into_iter().map(|b| b as i8).collect()
}

fn token_for_pos(pos: usize, vocab: usize) -> usize {
    match pos {
        0 => 0,
        1 => vocab - 1,
        _ => (pos * 5 + 1) % vocab,
    }
}

struct RefBlock {
    vocab: usize,
    embed_rows: Vec<f32>,
    in_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_norm: Vec<f32>,
    qkv_q: Vec<i8>,
    qkv_s: Vec<f32>,
    o_q: Vec<i8>,
    o_s: Vec<f32>,
    gu_q: Vec<i8>,
    gu_s: Vec<f32>,
    down_q: Vec<i8>,
    down_s: Vec<f32>,
}

impl RefBlock {
    fn load(kit: &Path) -> Self {
        let r = kit.join("ref");
        let t = kit.join("tables");
        let embed_raw = std::fs::read(r.join("embed_rows.f32")).unwrap();
        assert!(!embed_raw.is_empty() && embed_raw.len().is_multiple_of(4 * WIDTH));
        let vocab = embed_raw.len() / (4 * WIDTH);
        let embed_rows = embed_raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        Self {
            vocab,
            embed_rows,
            in_norm: read_f32s(&r.join("in_norm.f32"), WIDTH),
            q_norm: read_f32s(&t.join("q_norm.f32"), HEAD_DIM),
            k_norm: read_f32s(&t.join("k_norm.f32"), HEAD_DIM),
            post_norm: read_f32s(&r.join("post_norm.f32"), WIDTH),
            qkv_q: read_i8s(&r.join("qkv.q.i8"), QKV_W * WIDTH),
            qkv_s: read_f32s(&r.join("qkv.s.f32"), QKV_W),
            o_q: read_i8s(&r.join("o.q.i8"), WIDTH * Q_W),
            o_s: read_f32s(&r.join("o.s.f32"), WIDTH),
            gu_q: read_i8s(&r.join("gu.q.i8"), 2 * FFN * WIDTH),
            gu_s: read_f32s(&r.join("gu.s.f32"), 2 * FFN),
            down_q: read_i8s(&r.join("down.q.i8"), WIDTH * FFN),
            down_s: read_f32s(&r.join("down.s.f32"), WIDTH),
        }
    }
}

fn ref_rmsnorm(x: &[f64], gamma: &[f32], eps: f64) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    x.iter().zip(gamma).map(|(&v, &g)| v * inv * f64::from(g)).collect()
}

fn ref_matvec_rows(q: &[i8], s: &[f32], x: &[f64], row_start: usize, rows: usize, cols: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows);
    for r in row_start..row_start + rows {
        let w = &q[r * cols..(r + 1) * cols];
        let dot: f64 = w.iter().zip(x).map(|(&wi, &xi)| f64::from(wi) * xi).sum();
        out.push(dot * f64::from(s[r]));
    }
    out
}

fn ref_rope_half_pair(x: &mut [f64], pos: usize, theta: f64) {
    let half = x.len() / 2;
    let width = x.len() as f64;
    for i in 0..half {
        let angle = (pos as f64) * theta.powf(-2.0 * (i as f64) / width);
        let (sin, cos) = angle.sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos - b * sin;
        x[i + half] = b * cos + a * sin;
    }
}

fn ref_silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[derive(Default)]
struct RefKv {
    keys: Vec<Vec<f64>>,
    vals: Vec<Vec<f64>>,
}

impl RefKv {
    /// Step the CPU FP64 reference. Always appends rotated K and V to the KV
    /// cache; computes the full attention + O + MLP output when `compute_out`.
    fn step(&mut self, b: &RefBlock, token: usize, pos: usize, compute_out: bool) -> Option<Vec<f32>> {
        assert_eq!(self.keys.len(), pos);
        let h0: Vec<f64> = b.embed_rows[token * WIDTH..(token + 1) * WIDTH].iter().map(|&v| f64::from(v)).collect();
        let n0 = ref_rmsnorm(&h0, &b.in_norm, f64::from(EPS));

        let mut k = ref_matvec_rows(&b.qkv_q, &b.qkv_s, &n0, Q_W, KV_W, WIDTH);
        let v = ref_matvec_rows(&b.qkv_q, &b.qkv_s, &n0, Q_W + KV_W, KV_W, WIDTH);
        for g in 0..KV_HEADS {
            let head = &mut k[g * HEAD_DIM..(g + 1) * HEAD_DIM];
            let normed = ref_rmsnorm(head, &b.k_norm, f64::from(EPS));
            head.copy_from_slice(&normed);
            ref_rope_half_pair(head, pos, f64::from(ROPE_THETA));
        }
        self.keys.push(k);
        self.vals.push(v);

        if !compute_out {
            return None;
        }

        let mut q = ref_matvec_rows(&b.qkv_q, &b.qkv_s, &n0, 0, Q_W, WIDTH);
        for h in 0..HEADS {
            let head = &mut q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
            let normed = ref_rmsnorm(head, &b.q_norm, f64::from(EPS));
            head.copy_from_slice(&normed);
            ref_rope_half_pair(head, pos, f64::from(ROPE_THETA));
        }

        let group = HEADS / KV_HEADS;
        let inv_sqrt_d = 1.0 / (HEAD_DIM as f64).sqrt();
        let mut context = vec![0.0f64; Q_W];
        for h in 0..HEADS {
            let kv = h / group;
            let qh = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
            let mut scores = Vec::with_capacity(pos + 1);
            let mut peak = f64::NEG_INFINITY;
            for t in 0..=pos {
                let kt = &self.keys[t][kv * HEAD_DIM..(kv + 1) * HEAD_DIM];
                let s = qh.iter().zip(kt).map(|(&a, &b)| a * b).sum::<f64>() * inv_sqrt_d;
                peak = peak.max(s);
                scores.push(s);
            }
            let weights: Vec<f64> = scores.into_iter().map(|s| (s - peak).exp()).collect();
            let denom: f64 = weights.iter().sum();
            let dst = &mut context[h * HEAD_DIM..(h + 1) * HEAD_DIM];
            for (t, &w) in weights.iter().enumerate() {
                let vt = &self.vals[t][kv * HEAD_DIM..(kv + 1) * HEAD_DIM];
                let p = w / denom;
                for d in 0..HEAD_DIM {
                    dst[d] += p * vt[d];
                }
            }
        }

        let o = ref_matvec_rows(&b.o_q, &b.o_s, &context, 0, WIDTH, Q_W);
        let h1: Vec<f64> = h0.iter().zip(&o).map(|(&a, &b)| a + b).collect();
        let n1 = ref_rmsnorm(&h1, &b.post_norm, f64::from(EPS));
        let gu = ref_matvec_rows(&b.gu_q, &b.gu_s, &n1, 0, 2 * FFN, WIDTH);
        let prod: Vec<f64> = (0..FFN).map(|i| ref_silu(gu[i]) * gu[FFN + i]).collect();
        let down = ref_matvec_rows(&b.down_q, &b.down_s, &prod, 0, WIDTH, FFN);
        let h2: Vec<f32> = h1.iter().zip(&down).map(|(&a, &b)| (a + b) as f32).collect();
        Some(h2)
    }
}

fn read_bytes(s: &mut Session, move_graph: usize, read_at: u64, src: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    s.arena_call(ArenaCall { graph: move_graph, input: read_at, row: Some(src) }, None, Some(&mut out)).unwrap();
    out
}

fn check_guards(s: &mut Session, move_64: usize, read_at: u64, layout: &BlockLayout, fill: u8) {
    let expected = vec![fill; GUARD_BYTES as usize];
    for (idx, &at) in layout.guards().iter().enumerate() {
        let actual = read_bytes(s, move_64, read_at, at, GUARD_BYTES as usize);
        assert_eq!(actual, expected, "guard {idx} at {at:#x} was modified (fill {fill:#x})");
    }
}

fn run_pass(kit: &Path, shape: BlockShape, fill: u8) -> Vec<(usize, Vec<u8>)> {
    let g = kit.join("g");
    let t = kit.join("tables");
    let mut paths = vec![
        g.join("embed.dxnn"),
        g.join("norm_qkv.dxnn"),
        g.join("rmsnorm-128.dxnn"),
        g.join("rotary-128.dxnn"),
        g.join("attention.dxnn"),
        g.join("post_mlp.dxnn"),
        g.join(format!("move-{WIDTH}.dxnn")),
        g.join(format!("move-{HEAD_DIM}.dxnn")),
        g.join(format!("move-{KV_W}.dxnn")),
        g.join(format!("move-{}.dxnn", shape.slab().header_words())),
        g.join(format!("move-{}.dxnn", shape.slab().output_words())),
        g.join("move-64.dxnn"),
    ];
    let move_mask = if shape.capacity == HEAD_DIM {
        7
    } else {
        paths.push(g.join(format!("move-{}.dxnn", shape.capacity)));
        paths.len() - 1
    };
    let diag_move_64 = 11;
    let graphs = BlockGraphs {
        embed: 0,
        norm_qkv: 1,
        qk_norm: 2,
        rotary: 3,
        attention: 4,
        post_mlp: 5,
        move_width: 6,
        move_head: 7,
        move_kv: 8,
        move_header: 9,
        move_mask,
        move_cache: 7,
        move_attn_out: 10,
    };

    let plan = SessionPlan::open(&paths).unwrap();
    let tail_bytes = GUARD_BYTES + 4 * WIDTH as u64;
    let layout = BlockLayout::plan_with_tail(&plan, shape, graphs, tail_bytes).unwrap();
    let read_at = layout.tail;

    let embed_table = std::fs::read(t.join("embed_table.bin")).unwrap();
    let q_norm = std::fs::read(t.join("q_norm.f32")).unwrap();
    let k_norm = std::fs::read(t.join("k_norm.f32")).unwrap();
    let rotary_table = std::fs::read(t.join("rotary.f32")).unwrap();
    let causal_masks = std::fs::read(t.join("causal.f32")).unwrap();
    let tables = BlockTables {
        embed_table: &embed_table,
        q_norm: &q_norm,
        k_norm: &k_norm,
        rotary_table: &rotary_table,
        causal_masks: &causal_masks,
    };
    let arena = layout.arena(&tables, Some(fill), Some(fill)).unwrap();
    let mut block = Qwen3VlBlock::new(&plan, shape, graphs, layout).unwrap();
    let mut session = plan.with_arena(arena).load(Submission::Fast, 0).unwrap();

    // Non-sequential position and out-of-range token are rejected before any call runs.
    assert!(block.step(&mut session, 0, 1).is_err());
    assert!(block.step(&mut session, shape.vocab, 0).is_err());
    assert_eq!(block.next(), 0);
    check_guards(&mut session, diag_move_64, read_at, &layout, fill);

    let max_pos = *CHECK_POSITIONS.last().unwrap();
    let mut outputs = Vec::with_capacity(CHECK_POSITIONS.len());
    for pos in 0..=max_pos {
        let token = token_for_pos(pos, shape.vocab);
        let us = block.step(&mut session, token, pos).unwrap();
        assert!(us > 0, "pos {pos} reported zero simulated firmware time");
        if CHECK_POSITIONS.contains(&pos) {
            let raw = read_bytes(&mut session, graphs.move_width, read_at, layout.block_out, 4 * WIDTH);
            check_guards(&mut session, diag_move_64, read_at, &layout, fill);
            outputs.push((pos, raw));
        }
    }

    // Overflow and non-sequential replay are rejected; reset clears stale NaN KV rows.
    assert_eq!(block.next(), max_pos + 1);
    assert!(block.step(&mut session, 0, 0).is_err());
    if max_pos + 1 == shape.limit {
        assert!(block.step(&mut session, 0, shape.limit).is_err());
    }

    let cache_start = layout.attn_slab + 4 * (shape.slab().header_words() + shape.capacity) as u64;
    let stale_nan = f32::NAN.to_le_bytes().repeat(64);
    session
        .arena_call(
            ArenaCall { graph: diag_move_64, input: cache_start, row: Some(layout.zero_row) },
            Some(&stale_nan),
            None,
        )
        .unwrap();
    block.reset(&mut session).unwrap();
    assert_eq!(block.next(), 0);
    check_guards(&mut session, diag_move_64, read_at, &layout, fill);

    block.step(&mut session, token_for_pos(0, shape.vocab), 0).unwrap();
    let restarted = read_bytes(&mut session, graphs.move_width, read_at, layout.block_out, 4 * WIDTH);
    assert_eq!(restarted, outputs[0].1, "reset did not restore bit-exact pos 0 output (fill {fill:#x})");
    check_guards(&mut session, diag_move_64, read_at, &layout, fill);

    outputs
}

fn compare_rows(pos: usize, actual_bytes: &[u8], expected: &[f32]) {
    let actual: Vec<f32> = actual_bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(actual.len(), expected.len());
    let (mut dot, mut na, mut nb, mut err_sq, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(a.is_finite(), "pos {pos} lane {i} is non-finite ({a})");
        let (da, db) = (f64::from(a), f64::from(b));
        let diff = (da - db).abs();
        max_abs = max_abs.max(diff);
        err_sq += diff * diff;
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    let rel_l2 = (err_sq / nb.max(1e-30)).sqrt();
    let cosine = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
    // FNV-1a of the output bytes: the simulator and the card must print the same value.
    let fnv = actual_bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
    eprintln!("qwen3_vl_2b block pos={pos:3}: cosine={cosine:.7} rel_l2={rel_l2:.5} max_abs={max_abs:.5} fnv={fnv:016x}");
    assert!(cosine >= 0.999, "pos {pos}: cosine {cosine:.7} < 0.999");
    assert!(rel_l2 <= 0.02, "pos {pos}: rel_l2 {rel_l2:.5} > 0.02");
    assert!(max_abs <= 0.05, "pos {pos}: max_abs {max_abs:.5} > 0.05");
}

#[test]
#[ignore = "requires DEVICE_QWEN3VL_BLOCK_KIT from device_core_qwen3vl_block.py and its matching dxcc-sim"]
fn qwen3_vl_2b_text_block_matches_cpu_reference_and_preserves_guards() {
    register();
    let kit = PathBuf::from(std::env::var_os("DEVICE_QWEN3VL_BLOCK_KIT").unwrap());
    let ref_block = RefBlock::load(&kit);
    let rotary_len = std::fs::metadata(kit.join("tables/rotary.f32")).unwrap().len() as usize;
    assert!(rotary_len.is_multiple_of(4 * HEAD_DIM));
    let capacity = rotary_len / (4 * HEAD_DIM);
    assert!(capacity >= 128, "expected capacity >= 128, got {capacity}");
    let shape = BlockShape::qwen3_vl_2b(ref_block.vocab, capacity, capacity);

    // Compute CPU FP64 reference across positions 0..=127.
    let mut ref_kv = RefKv::default();
    let mut reference = Vec::with_capacity(CHECK_POSITIONS.len());
    for pos in 0..=*CHECK_POSITIONS.last().unwrap() {
        let token = token_for_pos(pos, ref_block.vocab);
        if let Some(h2) = ref_kv.step(&ref_block, token, pos, CHECK_POSITIONS.contains(&pos)) {
            reference.push((pos, h2));
        }
    }

    // Run twice from completely independent starting buffers and guard fill bytes.
    let first = run_pass(&kit, shape, 0x27);
    let second = run_pass(&kit, shape, 0x61);
    assert_eq!(first.len(), CHECK_POSITIONS.len());
    assert_eq!(second.len(), CHECK_POSITIONS.len());

    for (((pos_a, bytes_a), (pos_b, bytes_b)), (pos_r, ref_row)) in first.iter().zip(&second).zip(&reference) {
        assert_eq!(*pos_a, *pos_r);
        assert_eq!(*pos_b, *pos_r);
        assert_eq!(bytes_a, bytes_b, "independent runs diverged at pos {pos_r}");
        compare_rows(*pos_r, bytes_a, ref_row);
    }
}
