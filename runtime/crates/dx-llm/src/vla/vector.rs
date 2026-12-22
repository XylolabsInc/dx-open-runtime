// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use crate::kernels::exp_cephes_normal;
use crate::vlm::math::gelu_tanh;
use rayon::prelude::*;

const LANES: usize = 8;
const FINITE_JOB: usize = 64 * 1024;

pub(super) fn softmax(scores: &mut [f32], exact: bool) {
    let (peak, low) = bounds(scores);
    // Any non-finite score poisons the row so overflows in Q*K cannot vanish as weight 0.
    if !peak.is_finite() || !low.is_finite() {
        scores.fill(f32::NAN);
        return;
    }
    // Outside the normal FP32 exp range use libm.
    let mut sum = 0.0f64;
    if !exact && peak - low <= 87.0 {
        let (blocks, tail) = scores.as_chunks_mut::<LANES>();
        for group in blocks.chunks_mut(8) {
            let mut sums = [0.0f32; LANES];
            for block in group {
                *block = block.map(|s| exp_cephes_normal(s - peak));
                for (sum, &value) in sums.iter_mut().zip(block.iter()) {
                    *sum += value;
                }
            }
            sum += sums.into_iter().map(f64::from).sum::<f64>();
        }
        for s in tail {
            *s = (*s - peak).exp();
            sum += f64::from(*s);
        }
    } else {
        for s in &mut *scores {
            *s = (*s - peak).exp();
            sum += f64::from(*s);
        }
    }
    let gain = sum.recip() as f32;
    scores.iter_mut().for_each(|s| *s *= gain);
}

#[inline]
fn bounds(scores: &[f32]) -> (f32, f32) {
    let (blocks, tail) = scores.as_chunks::<LANES>();
    let mut lo = [f32::INFINITY; LANES];
    let mut hi = [f32::NEG_INFINITY; LANES];
    for block in blocks {
        for ((lo, hi), &v) in lo.iter_mut().zip(&mut hi).zip(block) {
            *lo = if v.is_nan() { f32::NEG_INFINITY } else { lo.min(v) };
            *hi = hi.max(v);
        }
    }
    let high = hi.into_iter().chain(tail.iter().copied()).fold(f32::NEG_INFINITY, f32::max);
    let low = lo
        .into_iter()
        .chain(tail.iter().map(|&v| if v.is_nan() { f32::NEG_INFINITY } else { v }))
        .fold(f32::INFINITY, f32::min);
    (high, low)
}

/// True when no value is NaN or infinite.
pub(super) fn all_finite(x: &[f32]) -> bool {
    let block = |x: &[f32]| x.iter().fold(true, |ok, v| ok & v.is_finite());
    if x.len() <= FINITE_JOB { block(x) } else { x.par_chunks(FINITE_JOB).all(block) }
}

pub(super) fn gelu(x: &mut [f32], exact: bool) {
    x.par_chunks_mut(4096).for_each(|chunk| {
        if exact {
            chunk.iter_mut().for_each(|x| *x = gelu_tanh(*x));
            return;
        }
        let (blocks, tail) = chunk.as_chunks_mut::<LANES>();
        for x in blocks {
            *x = gelu_block(*x);
        }
        tail.iter_mut().for_each(|x| *x = gelu_tanh(*x));
    });
}

#[inline]
fn gelu_block(x: [f32; LANES]) -> [f32; LANES] {
    let mut out = x.map(|x| {
        let arg = 0.797_884_6 * ((0.044_715 * x) * x).mul_add(x, x);
        (0.5 * x) * (1.0 + tanh_poly(arg))
    });
    // Keep exceptional lanes outside the polynomial loop so it vectorizes.
    if !x.iter().all(|&x| x >= -1.0) {
        gelu_tail(x, &mut out);
    }
    out
}

#[cold]
fn gelu_tail(x: [f32; LANES], out: &mut [f32; LANES]) {
    // The 1 + tanh term loses relative precision on the negative tail.
    for (out, x) in out.iter_mut().zip(x) {
        if x < -1.0 || x.is_nan() {
            *out = gelu_tanh(x);
        }
    }
}

#[inline]
fn tanh_poly(x: f32) -> f32 {
    // Expand the continued fraction x / (1 + x² / (3 + x² / (5 + ...)))
    // through denominator 25, then divide both polynomials by their constant.
    let a = x.abs().min(9.0);
    let z = a * a;
    let mut p = 1.264_885_6e-13f32;
    p = p.mul_add(z, 5.179_706_6e-10);
    p = p.mul_add(z, 3.228_683_7e-7);
    p = p.mul_add(z, 6.625_259e-5);
    p = p.mul_add(z, 0.005_217_391_5);
    p = p.mul_add(z, 0.146_666_66);
    p = p.mul_add(z, 1.0);
    let mut q = 1.151_045_9e-11f32;
    q = q.mul_add(z, 1.519_380_5e-8);
    q = q.mul_add(z, 5.230_467_7e-6);
    q = q.mul_add(z, 0.000_662_525_9);
    q = q.mul_add(z, 0.031_884_06);
    q = q.mul_add(z, 0.48);
    q = q.mul_add(z, 1.0);
    (a * (p / q)).min(1.0).copysign(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn relative(a: f32, b: f32) -> f64 {
        assert!(a.is_finite() && b.is_finite());
        if a == b { 0.0 } else { ((f64::from(a) - f64::from(b)) / f64::from(b)).abs() }
    }

    fn tanh_error(x: f32) -> f64 {
        let y = tanh_poly(x);
        let reference = f64::from(x).tanh() as f32;
        relative(y, x.tanh()).max(relative(y, reference))
    }

    #[test]
    fn all_finite_reads_every_value_of_short_and_long_arrays() {
        for n in [1, FINITE_JOB, FINITE_JOB + 1, 3 * FINITE_JOB + 7] {
            let mut x = vec![f32::MAX; n];
            assert!(all_finite(&x));
            for at in [0, n / 2, n - 1] {
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    x[at] = bad;
                    assert!(!all_finite(&x), "{bad} at {at} of {n}");
                }
                x[at] = 0.0;
            }
        }
    }

    #[test]
    fn exp_tanh_gelu_error_budget() {
        let (mut exp_err, mut tanh_err, mut gelu_rel, mut gelu_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for i in (0..=1_048_576).step_by(LANES) {
            let x = std::array::from_fn(|j| -16.0 + (i + j) as f32 * (32.0 / 1_048_576.0));
            let got = gelu_block(x);
            for (j, (&x, g)) in x.iter().zip(got).enumerate() {
                let a = -87.0 * ((i + j).min(1_048_576) as f32 / 1_048_576.0);
                exp_err = exp_err.max(relative(exp_cephes_normal(a), a.exp()));
                tanh_err = tanh_err.max(tanh_error(x));
                let scalar = gelu_tanh(x);
                gelu_rel = gelu_rel.max(relative(g, scalar));
                gelu_abs = gelu_abs.max((g - scalar).abs());
            }
        }
        for x in [f32::from_bits(1), f32::MIN_POSITIVE, -1e-10, 1e-10, -0.5, 0.5, -10.0, 10.0] {
            tanh_err = tanh_err.max(tanh_error(x));
        }
        println!(
            "exp max_rel={exp_err:.9e} tanh max_rel={tanh_err:.9e} GELU max_rel={gelu_rel:.9e} max_abs={gelu_abs:.9e}"
        );
        assert!(exp_err <= 1e-6 && tanh_err <= 1e-6 && gelu_rel <= 1e-6);
    }

    #[test]
    fn extreme_finite_softmax_rows_use_scalar_exp_and_keep_exact_bits() {
        let wide = [-102.0f32, 0.0, -50.0, -99.0];
        let huge = [1.0e38f32, -1.0e38, 0.0, 1.0e38];
        let mut long = [-1.0f32; LANES * 2 + 3];
        long[0] = 0.0;
        long[LANES + 2] = -95.0;
        for row in [&wide[..], &huge[..], &long[..]] {
            let mut fast = row.to_vec();
            let mut exact = row.to_vec();
            softmax(&mut fast, false);
            softmax(&mut exact, true);
            assert!(fast.iter().all(|v| v.is_finite()));
            assert_eq!(
                fast.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                exact.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
            let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut want: Vec<f32> = row.iter().map(|&s| (s - peak).exp()).collect();
            let gain = want.iter().map(|&v| f64::from(v)).sum::<f64>().recip() as f32;
            want.iter_mut().for_each(|v| *v *= gain);
            assert_eq!(
                exact.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn non_finite_softmax_scores_poison_the_row_for_both_modes() {
        for len in [1, 4, LANES * 2 + 3] {
            let spots: Vec<usize> = if len == 1 { vec![0] } else { vec![0, len / 2, len - 1] };
            for at in spots {
                for bad in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
                    for exact in [false, true] {
                        let mut x = vec![0.25f32; len];
                        x[at] = bad;
                        softmax(&mut x, exact);
                        assert!(x.iter().all(|v| v.is_nan()), "len={len} at={at} bad={bad} exact={exact}");
                    }
                }
            }
        }
    }
}
