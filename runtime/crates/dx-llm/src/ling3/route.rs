// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The group-limited sigmoid router and the expert combine, in FP32 on the host.
//!
//! As the publisher's gate: `s = sigmoid(logits)`, the selection key `s + expert_bias`; the
//! experts split into `groups` equal groups, a group scores the sum of its two best keys and
//! only the best `keep_groups` groups stay; the `top_k` best keys among those are the picks,
//! in descending key order. Their weights are `s / (sum s + 1e-20) * scale` (the bias only
//! selects).

use crate::host_simd::dot_f32_fast;
use crate::vlm::math::sigmoid;
use crate::{Error, Result};
use std::cmp::Ordering;

/// Router dimensions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub experts: usize,
    pub top_k: usize,
    pub groups: usize,
    pub keep_groups: usize,
    /// `routed_scaling_factor`.
    pub scale: f32,
}

impl Shape {
    pub(super) fn check(&self) -> Result<()> {
        let ok = self.experts > 0
            && self.groups > 0
            && self.experts.is_multiple_of(self.groups)
            && self.experts / self.groups >= 2
            && (1..=self.groups).contains(&self.keep_groups)
            && (1..=self.keep_groups * (self.experts / self.groups)).contains(&self.top_k);
        if ok {
            Ok(())
        } else {
            Err(Error::invalid(format!(
                "router: {} experts in {} groups, keeping {} groups and {} experts",
                self.experts, self.groups, self.keep_groups, self.top_k
            )))
        }
    }
}

/// One MoE layer's router: the shape and the selection bias.
#[derive(Clone, Debug)]
pub struct Router {
    shape: Shape,
    bias: Vec<f32>,
}

/// Descending by value, then ascending by index.
fn before(values: &[f32], a: usize, b: usize) -> Ordering {
    values[b].total_cmp(&values[a]).then(a.cmp(&b))
}

impl Router {
    /// `bias` is the layer's `expert_bias` (one value per expert).
    pub fn new(shape: Shape, bias: &[f32]) -> Result<Self> {
        shape.check()?;
        if bias.len() != shape.experts {
            return Err(Error::invalid(format!("router: {} bias values, want {}", bias.len(), shape.experts)));
        }
        Ok(Self { shape, bias: bias.to_vec() })
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Pick `top_k` experts from one token's router logits: `ids` in descending key order and
    /// their combine `weights`.
    pub fn route(&self, logits: &[f32], ids: &mut [usize], weights: &mut [f32]) {
        let s = self.shape;
        assert_eq!(logits.len(), s.experts, "router logits");
        assert!(ids.len() == s.top_k && weights.len() == s.top_k, "router outputs");
        let score: Vec<f32> = logits.iter().map(|&x| sigmoid(x)).collect();
        let key: Vec<f32> = score.iter().zip(&self.bias).map(|(&v, &b)| v + b).collect();
        let size = s.experts / s.groups;
        let group: Vec<f32> = key
            .chunks_exact(size)
            .map(|g| {
                let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                for &v in g {
                    if v > first {
                        (first, second) = (v, first);
                    } else if v > second {
                        second = v;
                    }
                }
                first + second
            })
            .collect();
        let mut kept: Vec<usize> = (0..s.groups).collect();
        kept.sort_by(|&a, &b| before(&group, a, b));
        let mut picks: Vec<usize> = kept[..s.keep_groups].iter().flat_map(|&g| g * size..(g + 1) * size).collect();
        picks.sort_by(|&a, &b| before(&key, a, b));
        ids.copy_from_slice(&picks[..s.top_k]);
        let mut total = 0.0f32;
        for (w, &e) in weights.iter_mut().zip(ids.iter()) {
            *w = score[e];
            total += *w;
        }
        let denom = total + 1e-20;
        for w in weights.iter_mut() {
            *w = *w / denom * s.scale;
        }
    }
}

/// Router logits on the host: `weight` is the gate's `[experts][hidden]` FP32 matrix.
pub fn logits(weight: &[f32], x: &[f32], out: &mut [f32]) {
    assert_eq!(weight.len(), out.len() * x.len(), "router weight");
    for (o, row) in out.iter_mut().zip(weight.chunks_exact(x.len())) {
        *o = dot_f32_fast(row, x);
    }
}

/// `out = sum_i weights[i] * experts[i] + shared`: the routed outputs accumulate from zero in
/// slot order (each product rounded first), then the shared expert's output adds.
pub fn combine(out: &mut [f32], experts: &[&[f32]], weights: &[f32], shared: &[f32]) {
    assert_eq!(experts.len(), weights.len(), "combine slots");
    assert_eq!(shared.len(), out.len(), "combine width");
    out.fill(0.0);
    for (&y, &w) in experts.iter().zip(weights) {
        assert_eq!(y.len(), out.len(), "combine width");
        for (o, &v) in out.iter_mut().zip(y) {
            *o += v * w;
        }
    }
    for (o, &v) in out.iter_mut().zip(shared) {
        *o += v;
    }
}
