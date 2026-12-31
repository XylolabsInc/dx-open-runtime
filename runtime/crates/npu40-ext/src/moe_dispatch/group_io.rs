// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Share DMA setup across independent one-row programs. The program for a slot always
//! uses the same addresses, including when it hits in a borrowed prompt frame.

use super::*;
use crate::pack_llm::{dequant_expert, quantize_expert};

const MAX_LANES: usize = 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ExpertLanes {
    width: usize,
    in_stride: usize,
    out_stride: usize,
}

/// Unit tests follow single transfers unless they ask for groups with `with_group_io`.
#[cfg(test)]
pub(super) fn group_io_enabled() -> bool {
    tests::forced_group_io().unwrap_or(false)
}

#[cfg(not(test))]
pub(super) fn group_io_enabled() -> bool {
    std::env::var("NPU40_MOE_GROUP_IO").as_deref() != Ok("0")
}

impl ExpertLanes {
    pub(super) fn for_bank(plan: &BankPlan, top_k: usize, io: Option<&SharedIoArena>) -> Self {
        let (Some(io), Some(first)) = (io, plan.groups.first()) else {
            return Self::default();
        };
        if top_k < 2 || !group_io_enabled() {
            return Self::default();
        }
        let (in_cap, out_cap) = io.expert_io_capacity();
        let mut width = top_k.min(MAX_LANES);
        let mut in_stride = 0;
        let mut out_stride = 0;
        for group in &plan.groups {
            let t = &group.tmpl;
            let encoded = if t.in_is_16 {
                t.k.div_ceil(64) * 128 * if t.w6 { 2 } else { 1 }
            } else {
                t.k
            };
            if !group.chains.is_empty()
                || group.shared_input != first.shared_input
                || t.writes_to_slot()
                || t.in_bytes != encoded
                || !t.in_bytes.is_multiple_of(SLAB_ALIGN)
                || !t.out_bytes.is_multiple_of(SLAB_ALIGN)
                || t.in_bytes > in_cap
                || t.out_bytes == 0
            {
                return Self::default();
            }
            if !group.shared_input {
                in_stride = in_stride.max(t.in_bytes);
            }
            out_stride = out_stride.max(t.out_bytes);
        }
        let limit = io.expert_slot_dma_limit();
        if let Some(n) = in_cap.min(limit).checked_div(in_stride) {
            width = width.min(n);
        }
        width = width.min(out_cap.min(limit) / out_stride);
        if width < 2 {
            return Self::default();
        }
        Self {
            width,
            in_stride,
            out_stride,
        }
    }

    pub(super) fn enabled(self) -> bool {
        self.width > 1
    }

    pub(super) fn offsets(self, slot: usize) -> (usize, usize) {
        if !self.enabled() {
            return (0, 0);
        }
        let lane = slot % self.width;
        (lane * self.in_stride, lane * self.out_stride)
    }

    pub(super) fn phys(self, base: (u64, u64), slot: usize) -> (u64, u64) {
        let (input, output) = self.offsets(slot);
        (base.0 + input as u64, base.1 + output as u64)
    }
}

/// The first result still missing in router order. Only outputs that arrive too
/// early need to live beyond the group read.
pub(super) struct DownSum<'a> {
    pub(super) dst: &'a mut [f32],
    pub(super) bias: Option<&'a [f32]>,
    pub(super) next: usize,
    pub(super) pending: &'a mut Vec<f32>,
    pub(super) ready: &'a mut [bool],
}

impl DownSum<'_> {
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        routed: &[(usize, f32)],
        rank: usize,
        raw: &[u8],
        o16: bool,
        scales: &[f32],
        ratio: f32,
        scratch: &mut [f32],
    ) {
        let h = self.dst.len();
        if rank == self.next
            && o16
            && h.is_multiple_of(64)
            && scales.len() >= h
            && self.bias.is_none()
            && self.ready.get(rank + 1) != Some(&true)
        {
            crate::host_simd::axpy_o16(self.dst, raw, scales, ratio, routed[rank].1);
            self.next += 1;
            return;
        }
        // Closing a gap also flushes the following buffered results in order.
        dequant_expert(raw, o16, scales, ratio, scratch);
        accumulate_down_step(
            self.dst,
            h,
            routed,
            self.bias,
            &[rank],
            scratch,
            &mut self.next,
            self.pending,
            self.ready,
        );
    }
}

impl MoeExpertBank {
    /// Give each lane to its resident programs first, so a miss does not evict a
    /// selected expert before its turn. Then bring matching up encodings together.
    /// The staged-input check still compares every input bit.
    pub(super) fn plan_group_io(
        &self,
        routed: &[(usize, f32)],
        up_norms: Option<InputNorms>,
        keys: &mut Vec<(usize, u32, bool, usize)>,
        indices: &mut Vec<usize>,
        steps: &mut Vec<DispatchStep>,
    ) {
        let mut uses = [0; MAX_LANES];
        keys.clear();
        for (r, &(eid, _)) in routed.iter().enumerate() {
            let (group, slot) = self.expert_map[eid];
            let g = &self.groups[group];
            let target = ResidentProgram::Fixed(slot);
            let hit = matches!(&g.store, ExpertStore::Device(s)
                if s.frames.holds(s.frames.of(target), target));
            let scale = up_norms.map_or(0, |norms| {
                norms
                    .dyn_in(g.tmpl.in_is_16, g.tmpl.w6, g.max_w_l2[slot])
                    .to_bits()
            });
            keys.push((usize::from(!hit), scale, up_norms.is_some() && g.tmpl.w6, r));
        }
        keys.sort_unstable();
        // Keep hits ahead of misses in each round even when two lanes share a frame.
        for (rank, _, _, r) in keys.iter_mut() {
            let (_, slot) = self.expert_map[routed[*r].0];
            let round = &mut uses[slot % self.lanes.width];
            *rank += 2 * *round;
            *round += 1;
        }
        keys.sort_unstable();
        for &(rank, _, _, r) in keys.iter() {
            let round = rank / 2;
            if round == steps.len() {
                steps.push(DispatchStep {
                    group: self.expert_map[routed[r].0].0,
                    start: indices.len(),
                    len: 0,
                });
            }
            steps[round].len += 1;
            indices.push(r);
        }
    }

    /// Submit each boot separately and wait for confirmation. Only the transfers span
    /// multiple experts. Unused lanes in the span are zeroed on write and ignored on read.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_group(
        &mut self,
        layer_idx: usize,
        kind: BankKind,
        routed: &[(usize, f32)],
        indices: &[usize],
        x: &[f32],
        stride: usize,
        up_norms: Option<InputNorms>,
        mut staged: Option<StagedInputKey>,
        keep_input: bool,
        dev: Option<&Arc<dyn Npu40Device>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
        mut host_work: Option<&mut dyn FnMut()>,
        mut sum: Option<&mut DownSum<'_>>,
    ) -> Result<Option<StagedInputKey>> {
        let io = io.ok_or_else(|| invalid("no shared I/O arena".into()))?;
        let lanes = self.lanes;
        let up = matches!(kind, BankKind::Up);
        if !lanes.enabled()
            || !(1..=lanes.width).contains(&indices.len())
            || up != (lanes.in_stride == 0)
            || up != (stride == 0)
            || up != up_norms.is_some()
            || up == sum.is_some()
        {
            return Err(invalid("invalid expert I/O group".into()));
        }
        let mut seen = [false; MAX_LANES];
        let mut first = lanes.width;
        let mut last = 0;
        let mut norms = [InputNorms { amax: 0.0, l2: 0.0 }; MAX_LANES];
        let mut scales = [0.0; MAX_LANES];
        for (j, &r) in indices.iter().enumerate() {
            let (group, slot) = self.expert_map[routed[r].0];
            let g = &self.groups[group];
            let lane = slot % lanes.width;
            if seen[lane]
                || !matches!(&g.store, ExpertStore::Device(s)
                if s.fixed_slot(slot) == Some(slot)
                    && s.io_phy == io.phys()
                    && s.program.as_ref().is_some_and(|p| p.lanes == lanes))
            {
                return Err(invalid(format!(
                    "{}: invalid expert lane {lane}",
                    g.tmpl.name
                )));
            }
            seen[lane] = true;
            first = first.min(lane);
            last = last.max(lane);
            if let Some(shared) = up_norms {
                norms[j] = shared;
                scales[j] = shared.dyn_in(g.tmpl.in_is_16, g.tmpl.w6, g.max_w_l2[slot]);
            }
        }

        let span = last + 1 - first;
        PhaseTimer::measure(timer, Phase::Projection, || {
            if !up {
                let step = lanes.in_stride;
                io.write_expert_inputs("expert group", first * step, span * step, |buf| {
                    buf.fill(0);
                    for (j, &r) in indices.iter().enumerate() {
                        let (group, slot) = self.expert_map[routed[r].0];
                        let g = &self.groups[group];
                        let t = &g.tmpl;
                        let at = (slot % lanes.width - first) * step;
                        let input = &x[r * stride..][..t.k];
                        norms[j] = InputNorms::of(input);
                        scales[j] = norms[j].dyn_in(t.in_is_16, t.w6, g.max_w_l2[slot]);
                        quantize_expert(
                            input,
                            scales[j],
                            t.w6,
                            t.in_is_16,
                            &mut buf[at..][..t.in_bytes],
                        );
                    }
                })?;
            }
            for (j, &r) in indices.iter().enumerate() {
                let eid = routed[r].0;
                let (group, slot) = self.expert_map[eid];
                let g = &mut self.groups[group];
                let (k, n) = (g.tmpl.k, g.tmpl.n);
                let at = if up { j * n } else { 0 };
                staged = g.dispatch_slot_with_pool(
                    layer_idx,
                    kind,
                    eid,
                    slot,
                    &x[r * stride..][..k],
                    Some(norms[j]),
                    staged,
                    up && (j + 1 < indices.len() || keep_input),
                    dev,
                    Some(&mut *io),
                    timeout_ms,
                    &mut dst[at..][..n],
                    npu_ns,
                    timer,
                    host_work.take(),
                    None,
                    false,
                    true,
                )?;
            }
            io.ensure_usable()?;
            let step = lanes.out_stride;
            io.read_expert_outputs("expert group", first * step, span * step, |buf| {
                let mut order = std::array::from_fn::<_, MAX_LANES, _>(|j| j);
                let order = &mut order[..indices.len()];
                if !up {
                    order.sort_unstable_by_key(|&j| indices[j]);
                }
                for &j in order.iter() {
                    let r = indices[j];
                    let (group, slot) = self.expert_map[routed[r].0];
                    let g = &self.groups[group];
                    let t = &g.tmpl;
                    let at = (slot % lanes.width - first) * step;
                    let raw = &buf[at..][..t.out_bytes];
                    let per = g.out_scales_per_expert;
                    let out_scales = &g.out_scales[slot * per..][..per];
                    let inv_ratio = scales[j] / t.in_scale.max(1e-12);
                    if let Some(sum) = &mut sum {
                        sum.add(
                            routed,
                            r,
                            raw,
                            t.out_is_16,
                            out_scales,
                            inv_ratio,
                            &mut dst[..t.n],
                        );
                    } else {
                        dequant_expert(
                            raw,
                            t.out_is_16,
                            out_scales,
                            inv_ratio,
                            &mut dst[j * t.n..][..t.n],
                        );
                    }
                }
            })?;
            Ok(staged)
        })
    }
}
