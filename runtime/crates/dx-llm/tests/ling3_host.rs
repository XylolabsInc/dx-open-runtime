// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The Ling-3.0 host ops against `tests/data/ling3_host.golden`, written by
//! `tools/ling3/host_fixtures.py` from the publisher's layer math in float64 (MLA in its
//! non-absorbed form). `LING3_HOST_FIXTURES` points the ignored test at the same records made
//! from a checkpoint's real weights.

use dx_llm::ling3::{kda, mla, rel_error, route};
use std::collections::HashMap;

struct Fixture(HashMap<String, Vec<f32>>);

impl Fixture {
    fn parse(text: &str) -> Self {
        let map = text
            .lines()
            .filter(|l| !l.is_empty())
            .map(|line| {
                let mut w = line.split_whitespace();
                let tag = w.next().unwrap().to_owned();
                let n: usize = w.next().unwrap().parse().unwrap();
                let v: Vec<f32> = w.map(|h| f32::from_bits(u32::from_str_radix(h, 16).unwrap())).collect();
                assert_eq!(v.len(), n, "{tag}");
                (tag, v)
            })
            .collect();
        Self(map)
    }

    fn synthetic() -> Self {
        Self::parse(include_str!("data/ling3_host.golden"))
    }

    fn get(&self, tag: &str) -> &[f32] {
        self.0.get(tag).unwrap_or_else(|| panic!("fixture has no {tag}"))
    }

    fn ints(&self, tag: &str) -> Vec<usize> {
        self.get(tag).iter().map(|&v| v as usize).collect()
    }
}

fn kda_setup(f: &Fixture) -> (kda::Shape, kda::Weights) {
    let sh = f.get("kda.shape");
    let s = kda::Shape {
        heads: sh[0] as usize,
        head_dim: sh[1] as usize,
        taps: sh[2] as usize,
        lower_bound: sh[3],
        eps: sh[4],
    };
    let (n, k) = (s.width(), s.taps);
    let conv = f.get("kda.conv");
    let w = kda::Weights::new(
        s,
        &conv[..n * k],
        &conv[n * k..2 * n * k],
        &conv[2 * n * k..],
        f.get("kda.a_log"),
        f.get("kda.dt_bias"),
        f.get("kda.o_norm"),
    )
    .unwrap();
    (s, w)
}

/// Max normwise errors of (outputs, final state, conv history) against the reference.
fn kda_errors(f: &Fixture, pool: Option<&rayon::ThreadPool>) -> [f64; 3] {
    let (s, w) = kda_setup(f);
    let rows = f.get("kda.rows");
    let t = rows.len() / s.row();
    let mut st = kda::State::new(s);
    let mut out = vec![0.0; t * s.width()];
    kda::run(s, &w, &mut st, rows, &mut out, pool);
    [
        rel_error(&out, f.get("kda.out")),
        rel_error(st.matrix(), f.get("kda.state")),
        rel_error(st.conv(), f.get("kda.conv_state")),
    ]
}

fn mla_setup(f: &Fixture) -> (mla::Shape, mla::Weights) {
    let sh = f.get("mla.shape");
    let s = mla::Shape {
        heads: sh[0] as usize,
        q_rank: sh[1] as usize,
        kv_rank: sh[2] as usize,
        nope: sh[3] as usize,
        rope: sh[4] as usize,
        v_dim: sh[5] as usize,
        theta: f64::from(sh[6]),
        eps: sh[7],
    };
    let w = mla::Weights::new(s, f.get("mla.q_a_norm"), f.get("mla.kv_a_norm"), f.get("mla.kv_b")).unwrap();
    (s, w)
}

/// Max normwise errors of (outputs, q_b inputs, cached latents, cached RoPE keys).
fn mla_errors(f: &Fixture, pool: Option<&rayon::ThreadPool>) -> [f64; 4] {
    let (s, w) = mla_setup(f);
    let (a, q) = (f.get("mla.a_rows"), f.get("mla.q_rows"));
    let t = a.len() / s.a_width();
    let mut cache = mla::Cache::new(s, t + 3);
    let mut out = vec![0.0; t * s.out_width()];
    mla::run(s, &w, &mut cache, a, q, &mut out, pool).unwrap();
    let mut q_in = vec![0.0; t * s.q_rank];
    for (row, o) in a.chunks_exact(s.a_width()).zip(q_in.chunks_exact_mut(s.q_rank)) {
        mla::q_input(s, &w, row, o);
    }
    [
        rel_error(&out, f.get("mla.out")),
        rel_error(&q_in, f.get("mla.q_input")),
        rel_error(cache.latents(), f.get("mla.latents")),
        rel_error(cache.rope_keys(), f.get("mla.rope_keys")),
    ]
}

/// Max normwise errors, against the reference head outputs, of the two folded layouts: W_UK in
/// `q_b` (the host returns the head outputs), and both (the host returns the gated latent
/// context, expanded here with W_UV in f64). Also checks that a pool gives the same bits.
fn mla_fold_errors(f: &Fixture, pool: &rayon::ThreadPool) -> [f64; 2] {
    let (s, _) = mla_setup(f);
    let (a, q, kv_b, want) = (f.get("mla.a_rows"), f.get("mla.q_rows_fold"), f.get("mla.kv_b"), f.get("mla.out"));
    let t = a.len() / s.a_width();
    let mut errs = [0.0; 2];
    for (i, fold) in [mla::Fold { uk: true, uv: false }, mla::Fold::BOTH].into_iter().enumerate() {
        let w = mla::Weights::with_fold(
            s,
            fold,
            f.get("mla.q_a_norm"),
            f.get("mla.kv_a_norm"),
            if fold.uv { &[] } else { kv_b },
        )
        .unwrap();
        let mut outs = [vec![0.0; t * fold.out_width(&s)], vec![0.0; t * fold.out_width(&s)]];
        for (out, p) in outs.iter_mut().zip([None, Some(pool)]) {
            let mut cache = mla::Cache::new(s, t);
            mla::run(s, &w, &mut cache, a, q, out, p).unwrap();
        }
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&outs[0]), bits(&outs[1]), "{fold:?}: the pool changed the bits");
        let got = if fold.uv { expand_values(s, kv_b, &outs[0]) } else { outs[0].clone() };
        errs[i] = rel_error(&got, want);
    }
    errs
}

/// `W_UV ctx` per head in f64, rounded: `ctx` is `[T][heads][kv_rank]`, the result `[T][heads][v_dim]`.
fn expand_values(s: mla::Shape, kv_b: &[f32], ctx: &[f32]) -> Vec<f32> {
    let (r, hw) = (s.kv_rank, (s.nope + s.v_dim) * s.kv_rank);
    let mut out = Vec::with_capacity(ctx.len() / r * s.v_dim);
    for row in ctx.chunks_exact(s.heads * r) {
        for (h, c) in row.chunks_exact(r).enumerate() {
            for v in kv_b[h * hw + s.nope * r..(h + 1) * hw].chunks_exact(r) {
                out.push(v.iter().zip(c).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() as f32);
            }
        }
    }
    out
}

/// (tokens whose ids match exactly, max relative weight error, tokens whose pick the group
/// limit changes).
fn route_check(f: &Fixture) -> (usize, usize, f64, usize) {
    let sh = f.get("route.shape");
    let s = route::Shape {
        experts: sh[0] as usize,
        top_k: sh[1] as usize,
        groups: sh[2] as usize,
        keep_groups: sh[3] as usize,
        scale: sh[4],
    };
    let r = route::Router::new(s, f.get("route.bias")).unwrap();
    let (want_ids, want_w, plain) = (f.ints("route.ids"), f.get("route.weights"), f.ints("route.plain_ids"));
    let (mut ids, mut w) = (vec![0; s.top_k], vec![0.0; s.top_k]);
    let (mut same, mut err, mut limited) = (0, 0.0f64, 0);
    let tokens = f.get("route.logits").chunks_exact(s.experts).count();
    for (i, logits) in f.get("route.logits").chunks_exact(s.experts).enumerate() {
        r.route(logits, &mut ids, &mut w);
        let at = i * s.top_k..(i + 1) * s.top_k;
        same += usize::from(ids == want_ids[at.clone()]);
        err = err.max(rel_error(&w, &want_w[at.clone()]));
        let (mut a, mut b) = (ids.clone(), plain[at].to_vec());
        a.sort_unstable();
        b.sort_unstable();
        limited += usize::from(a != b);
    }
    (tokens, same, err, limited)
}

#[test]
fn kda_matches_the_reference_recurrence() {
    let f = Fixture::synthetic();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    for p in [None, Some(&pool)] {
        let [out, state, conv] = kda_errors(&f, p);
        eprintln!("kda: out {out:.2e} state {state:.2e} conv {conv:.2e}");
        assert!(out < 1e-5 && state < 1e-5, "out {out:.2e} state {state:.2e}");
        assert_eq!(conv, 0.0, "the conv history holds the raw inputs");
    }
}

#[test]
fn kda_steps_equal_one_pass_bit_for_bit() {
    let f = Fixture::synthetic();
    let (s, w) = kda_setup(&f);
    let rows = f.get("kda.rows");
    let t = rows.len() / s.row();
    let (mut whole, mut split) = (kda::State::new(s), kda::State::new(s));
    let (mut a, mut b) = (vec![0.0; t * s.width()], vec![0.0; t * s.width()]);
    kda::run(s, &w, &mut whole, rows, &mut a, None);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let prompt = 6;
    kda::run(s, &w, &mut split, &rows[..prompt * s.row()], &mut b[..prompt * s.width()], Some(&pool));
    for i in prompt..t {
        kda::step(
            s,
            &w,
            &mut split,
            &rows[i * s.row()..(i + 1) * s.row()],
            &mut b[i * s.width()..(i + 1) * s.width()],
            None,
        );
    }
    let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(bits(whole.matrix()), bits(split.matrix()));
    assert_eq!(bits(whole.conv()), bits(split.conv()));
    // A reset sequence starts over.
    split.reset();
    kda::run(s, &w, &mut split, rows, &mut b, None);
    assert_eq!(bits(&a), bits(&b));
}

#[test]
fn mla_absorbed_cache_matches_the_full_attention() {
    let f = Fixture::synthetic();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    for p in [None, Some(&pool)] {
        let [out, q_in, lat, kr] = mla_errors(&f, p);
        eprintln!("mla: out {out:.2e} q_b input {q_in:.2e} latents {lat:.2e} rope keys {kr:.2e}");
        assert!(out < 1e-5 && q_in < 1e-6 && lat < 1e-6 && kr < 1e-6, "{out:.2e} {q_in:.2e} {lat:.2e} {kr:.2e}");
    }
}

#[test]
fn mla_with_w_uk_and_w_uv_folded_into_the_npu_graphs_matches_the_full_attention() {
    let f = Fixture::synthetic();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    let [uk, both] = mla_fold_errors(&f, &pool);
    eprintln!("mla folds: W_UK {uk:.2e}, W_UK and W_UV {both:.2e}");
    assert!(uk < 1e-5 && both < 1e-5, "{uk:.2e} {both:.2e}");
    let (s, _) = mla_setup(&f);
    let (qn, kvn) = (f.get("mla.q_a_norm"), f.get("mla.kv_a_norm"));
    assert!(mla::Weights::with_fold(s, mla::Fold { uk: true, uv: false }, qn, kvn, &[]).is_err(), "W_UV needs kv_b");
}

#[test]
fn mla_steps_equal_one_pass_bit_for_bit_and_refuse_a_full_cache() {
    let f = Fixture::synthetic();
    let (s, w) = mla_setup(&f);
    let (a, q) = (f.get("mla.a_rows"), f.get("mla.q_rows"));
    let t = a.len() / s.a_width();
    let (mut whole, mut split) = (mla::Cache::new(s, t), mla::Cache::new(s, t));
    let (mut x, mut y) = (vec![0.0; t * s.out_width()], vec![0.0; t * s.out_width()]);
    mla::run(s, &w, &mut whole, a, q, &mut x, None).unwrap();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let prompt = 4;
    mla::run(
        s,
        &w,
        &mut split,
        &a[..prompt * s.a_width()],
        &q[..prompt * s.q_width()],
        &mut y[..prompt * s.out_width()],
        Some(&pool),
    )
    .unwrap();
    for i in prompt..t {
        let (ar, qr) = (&a[i * s.a_width()..(i + 1) * s.a_width()], &q[i * s.q_width()..(i + 1) * s.q_width()]);
        mla::step(s, &w, &mut split, ar, qr, &mut y[i * s.out_width()..(i + 1) * s.out_width()], None).unwrap();
    }
    let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&x), bits(&y));
    assert_eq!((whole.len(), split.len()), (t, t));
    let err = mla::step(s, &w, &mut split, &a[..s.a_width()], &q[..s.q_width()], &mut y[..s.out_width()], None);
    assert!(err.is_err(), "a full cache must refuse another position");
}

#[test]
fn router_picks_and_weights_match_the_reference() {
    let f = Fixture::synthetic();
    let (tokens, same, err, limited) = route_check(&f);
    eprintln!("router: {same}/{tokens} picks exact, weights {err:.2e}, group limit changed {limited}");
    assert_eq!(same, tokens);
    assert!(err < 1e-6, "{err:.2e}");
    assert!(limited > 0, "the fixture must exercise the group limit");
}

#[test]
fn combine_weights_routed_outputs_and_adds_the_shared_expert() {
    let ys: Vec<Vec<f32>> = (0..8).map(|e| (0..32).map(|i| ((e * 32 + i) as f32 * 0.37).sin()).collect()).collect();
    let shared: Vec<f32> = (0..32).map(|i| (i as f32 * 0.11).cos()).collect();
    let w: Vec<f32> = (0..8).map(|e| 0.05 + e as f32 * 0.04).collect();
    let refs: Vec<&[f32]> = ys.iter().map(Vec::as_slice).collect();
    let mut out = vec![1.0; 32];
    route::combine(&mut out, &refs, &w, &shared);
    for (i, &o) in out.iter().enumerate() {
        let want: f64 = shared[i] as f64 + ys.iter().zip(&w).map(|(y, &w)| y[i] as f64 * w as f64).sum::<f64>();
        assert!((o as f64 - want).abs() < 1e-6, "{i}: {o} vs {want}");
    }
}

#[test]
fn router_logits_are_rows_dot_hidden() {
    let (experts, hidden) = (4, 40);
    let weight: Vec<f32> = (0..experts * hidden).map(|i| (i as f32 * 0.21).sin()).collect();
    let x: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.7).cos()).collect();
    let mut out = vec![0.0; experts];
    route::logits(&weight, &x, &mut out);
    for (e, &o) in out.iter().enumerate() {
        let want: f64 = (0..hidden).map(|i| weight[e * hidden + i] as f64 * x[i] as f64).sum();
        assert!((o as f64 - want).abs() < 1e-5, "{e}: {o} vs {want}");
    }
}

/// The same checks on records made from a checkpoint's real layers (real shapes and value
/// ranges): `LING3_HOST_FIXTURES=/path/to/ling3_real.golden`.
#[test]
#[ignore = "needs LING3_HOST_FIXTURES from tools/ling3/host_fixtures.py --ckpt"]
fn real_layers_match_the_reference() {
    let path = std::env::var("LING3_HOST_FIXTURES").expect("set LING3_HOST_FIXTURES");
    let f = Fixture::parse(&std::fs::read_to_string(&path).unwrap());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let [out, state, conv] = kda_errors(&f, Some(&pool));
    eprintln!("real kda: out {out:.2e} state {state:.2e} conv {conv:.2e}");
    let [mout, q_in, lat, kr] = mla_errors(&f, Some(&pool));
    eprintln!("real mla: out {mout:.2e} q_b input {q_in:.2e} latents {lat:.2e} rope keys {kr:.2e}");
    let [uk, both] = mla_fold_errors(&f, &pool);
    eprintln!("real mla folds: W_UK {uk:.2e}, W_UK and W_UV {both:.2e}");
    let (tokens, same, err, limited) = route_check(&f);
    eprintln!("real router: {same}/{tokens} picks exact, weights {err:.2e}, group limit changed {limited}");
    assert!(out < 1e-5 && state < 1e-5 && conv == 0.0);
    assert!(mout < 1e-5 && q_in < 1e-6 && lat < 1e-6 && kr < 1e-6 && uk < 1e-5 && both < 1e-5);
    assert!(same == tokens && err < 1e-6);
}
