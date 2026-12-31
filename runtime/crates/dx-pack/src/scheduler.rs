// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! ABI 4 (`dxm1-open 3.2.2`) execution chain scheduler lowering [`ExecChainSpec`] into concrete
//! zero-copy LPDDR5 plan slots, `EXEC_CHAIN` groups, and 3-core `EXEC_SUBMIT` async stages.

use crate::format::PAGE_ALIGN;
use crate::planner::{GraphMemoryBinding, MemoryPlan};
use crate::schema::{BufferAlias, ChainStep, CoreSchedule, ExecChainSpec};
use crate::{Error, Result};
use std::collections::BTreeMap;

/// `dx_uapi::SKIP_IN` flag bit: input stays on-device from previous chained step.
pub const PLAN_FLAG_SKIP_IN: u32 = 1;
/// `dx_uapi::SKIP_OUT` flag bit: output stays on-device for next chained step.
pub const PLAN_FLAG_SKIP_OUT: u32 = 2;
/// `dx_uapi::MAX_CHAIN` limit for `DXRT_IOCTL_EXEC_CHAIN`.
pub const ABI4_MAX_CHAIN: usize = 8;

/// One lowered ABI 3/4 plan slot ready for `FAST_PLAN` installation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledPlanSlot {
    pub slot: u32,
    pub step_ids: Vec<u32>,
    pub graph_names: Vec<String>,
    pub cmd_offsets: Vec<u64>,
    pub weight_offsets: Vec<u64>,
    pub input_offset: u64,
    pub input_bytes: u32,
    pub output_offset: u64,
    pub output_bytes: u32,
    pub output_arena: u32,
    pub flags: u32,
    pub spin_us: u32,
    pub three_core_batch: bool,
    pub pipeline_stage: Option<u32>,
}

/// Concrete `EXEC_CHAIN` submission batch (up to `max_chain` plan slots).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainGroup {
    pub slots: Vec<u32>,
    pub use_exec_chain_ioctl: bool,
    pub use_async_submit: bool,
    pub pipeline_stage: Option<u32>,
}

/// Resolved on-device LPDDR5 zero-copy alias between two steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredAlias {
    pub src_step: u32,
    pub dst_step: u32,
    pub lpddr5_address: u64,
    pub byte_len: u64,
    pub zero_copy: bool,
}

/// Complete lowered schedule produced by [`ExecChainScheduler`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledChain {
    pub abi_version: u32,
    pub max_chain: usize,
    pub slots: Vec<ScheduledPlanSlot>,
    pub groups: Vec<ChainGroup>,
    pub aliases: Vec<LoweredAlias>,
    pub required_arena_bytes: u64,
    pub host_copies_eliminated_bytes: u64,
    pub uses_abi4_chain: bool,
    pub uses_abi4_async_submit: bool,
}

/// Lowers [`ExecChainSpec`] against a [`MemoryPlan`] into concrete DX-M1 plan slots and
/// `EXEC_CHAIN` / `EXEC_SUBMIT` execution groups.
#[derive(Clone, Copy, Debug)]
pub struct ExecChainScheduler {
    default_spin_us: u32,
    driver_abi_version: u32,
    driver_max_chain: usize,
}

impl Default for ExecChainScheduler {
    fn default() -> Self {
        Self::new(250, 4, ABI4_MAX_CHAIN)
    }
}

impl ExecChainScheduler {
    pub fn new(default_spin_us: u32, driver_abi_version: u32, driver_max_chain: usize) -> Self {
        Self { default_spin_us, driver_abi_version, driver_max_chain: driver_max_chain.clamp(1, ABI4_MAX_CHAIN) }
    }

    pub fn schedule(&self, spec: &ExecChainSpec, mem: &MemoryPlan) -> Result<ScheduledChain> {
        if spec.steps.is_empty() {
            return Err(Error::invalid("exec_chain must contain at least one step"));
        }
        let max_chain = (spec.max_chain as usize).min(self.driver_max_chain).max(1);
        let async_cfg = spec.async_pipeline.as_ref();
        let allow_chain_ioctl = self.driver_abi_version >= 4 && async_cfg.is_none_or(|p| p.use_exec_chain);
        let allow_async_submit = self.driver_abi_version >= 4 && async_cfg.is_some_and(|p| p.use_exec_submit);

        // Index aliases by destination step for fast zero-copy input binding.
        let mut alias_by_dst: BTreeMap<u32, &BufferAlias> = BTreeMap::new();
        for a in &spec.aliases {
            alias_by_dst.insert(a.dst_step, a);
        }

        // First assign each step its LPDDR5 input and output activation offsets.
        let mut step_outputs = BTreeMap::new();
        let mut lowered_aliases = Vec::new();
        let mut host_copies_eliminated_bytes = 0u64;
        let mut arena_cursor = PAGE_ALIGN;
        let mut slots = Vec::new();
        let mut i = 0;
        while i < spec.steps.len() {
            let step = &spec.steps[i];
            let (end, three_core_batch, pipeline_stage) = match &step.schedule {
                CoreSchedule::ThreeCoreBatch { batch_group } => {
                    let following = spec.steps[i + 1..].iter().take_while(|s| {
                        matches!(&s.schedule, CoreSchedule::ThreeCoreBatch { batch_group: group } if group == batch_group)
                    });
                    (i + 1 + following.count(), true, None)
                }
                CoreSchedule::AsyncOverlap { pipeline_stage } => (i + 1, false, Some(*pipeline_stage)),
                CoreSchedule::SingleCore => (i + 1, false, None),
            };
            let steps = &spec.steps[i..end];
            let bindings = steps
                .iter()
                .map(|s| {
                    mem.graph(&s.graph_name).ok_or_else(|| {
                        Error::invalid(format!("exec_chain references unknown graph '{}'", s.graph_name))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let input_bytes = bindings.iter().map(|b| b.input_bytes).max().unwrap();
            let output_arena = bindings
                .iter()
                .try_fold(0u32, |n, b| n.checked_add(b.output_arena))
                .ok_or_else(|| Error::invalid("ThreeCoreBatch output_arena overflow"))?;
            let place = place_step(
                steps,
                &bindings,
                (input_bytes, output_arena),
                &alias_by_dst,
                &step_outputs,
                &slots,
                arena_cursor,
            )?;
            arena_cursor = arena_cursor.max(
                place
                    .end
                    .checked_next_multiple_of(64)
                    .ok_or_else(|| Error::invalid("activation arena offset overflow"))?,
            );

            let slot = slots.len();
            let mut out = place.output;
            for (s, binding) in steps.iter().zip(&bindings) {
                step_outputs.insert(s.step_id, (out, binding.output_bytes, slot));
                out += u64::from(binding.output_arena);
            }
            for &src_slot in &place.sources {
                slots[src_slot].flags |= PLAN_FLAG_SKIP_OUT;
            }
            // A batch has one input transfer and one output transfer. Its first and last
            // members still carry the explicit skip flags, respectively.
            let skip_in = step.skip_in || !place.aliases.is_empty();
            let last = &spec.steps[end - 1];
            let skip_out = last.skip_out;
            let flags = (if skip_in { PLAN_FLAG_SKIP_IN } else { 0 }) | (if skip_out { PLAN_FLAG_SKIP_OUT } else { 0 });
            host_copies_eliminated_bytes = host_copies_eliminated_bytes.saturating_add(place.aliased_bytes);
            lowered_aliases.extend(place.aliases);
            slots.push(ScheduledPlanSlot {
                slot: slot as u32,
                step_ids: steps.iter().map(|s| s.step_id).collect(),
                graph_names: steps.iter().map(|s| s.graph_name.clone()).collect(),
                cmd_offsets: bindings.iter().map(|b| b.cmd_offset).collect(),
                weight_offsets: bindings.iter().map(|b| b.weight_offset).collect(),
                input_offset: place.input,
                input_bytes,
                output_offset: place.output,
                output_bytes: if three_core_batch { output_arena } else { bindings[0].output_bytes },
                output_arena,
                flags,
                spin_us: step.spin_us.unwrap_or(self.default_spin_us),
                three_core_batch,
                pipeline_stage,
            });
            i = end;
        }
        let required_arena_bytes = (arena_cursor - PAGE_ALIGN)
            .checked_next_multiple_of(PAGE_ALIGN)
            .ok_or_else(|| Error::invalid("activation arena size overflow"))?;

        // Partition slots into EXEC_CHAIN groups of length <= max_chain.
        let mut groups = Vec::new();
        let mut current: Vec<u32> = Vec::new();
        let mut current_stage: Option<u32> = None;
        for slot in &slots {
            let stage_break = !current.is_empty() && slot.pipeline_stage != current_stage;
            let chain_break = !current.is_empty() && (slot.flags & PLAN_FLAG_SKIP_IN == 0);
            if stage_break || chain_break || current.len() >= max_chain {
                groups.push(ChainGroup {
                    use_exec_chain_ioctl: allow_chain_ioctl && current.len() > 1,
                    use_async_submit: allow_async_submit && current_stage.is_some(),
                    pipeline_stage: current_stage,
                    slots: std::mem::take(&mut current),
                });
            }
            if current.is_empty() {
                current_stage = slot.pipeline_stage;
            }
            current.push(slot.slot);
        }
        if !current.is_empty() {
            groups.push(ChainGroup {
                use_exec_chain_ioctl: allow_chain_ioctl && current.len() > 1,
                use_async_submit: allow_async_submit && current_stage.is_some(),
                pipeline_stage: current_stage,
                slots: current,
            });
        }

        let uses_abi4_chain = groups.iter().any(|g| g.use_exec_chain_ioctl);
        let uses_abi4_async_submit = groups.iter().any(|g| g.use_async_submit);

        Ok(ScheduledChain {
            abi_version: self.driver_abi_version.min(spec.abi_version),
            max_chain,
            slots,
            groups,
            aliases: lowered_aliases,
            required_arena_bytes,
            host_copies_eliminated_bytes,
            uses_abi4_chain,
            uses_abi4_async_submit,
        })
    }
}

struct Placement {
    input: u64,
    output: u64,
    end: u64,
    sources: Vec<usize>,
    aliases: Vec<LoweredAlias>,
    aliased_bytes: u64,
}

fn place_step(
    steps: &[ChainStep],
    bindings: &[&GraphMemoryBinding],
    (input_bytes, output_arena): (u32, u32),
    alias_by_dst: &BTreeMap<u32, &BufferAlias>,
    step_outputs: &BTreeMap<u32, (u64, u32, usize)>,
    slots: &[ScheduledPlanSlot],
    cursor: u64,
) -> Result<Placement> {
    let mut base = None;
    let mut sources = Vec::new();
    let mut aliases = Vec::new();
    for (s, binding) in steps.iter().zip(bindings) {
        if let Some(a) = alias_by_dst.get(&s.step_id)
            && a.zero_copy
            && let Some(&(src, src_output_bytes, slot)) = step_outputs.get(&a.src_step)
        {
            if a.src_output_offset.checked_add(a.byte_len).is_none_or(|end| end > u64::from(src_output_bytes)) {
                return Err(Error::invalid("alias exceeds producer output buffer"));
            }
            if a.dst_input_offset.checked_add(a.byte_len).is_none_or(|end| end > u64::from(binding.input_bytes)) {
                return Err(Error::invalid("alias exceeds consumer input buffer"));
            }
            let address =
                src.checked_add(a.src_output_offset).ok_or_else(|| Error::invalid("alias address overflow"))?;
            let input = address
                .checked_sub(a.dst_input_offset)
                .filter(|&n| n >= PAGE_ALIGN)
                .ok_or_else(|| Error::invalid("alias input_offset underflows arena base"))?;
            if base.replace(input).is_some_and(|prev| prev != input) {
                return Err(Error::invalid("ThreeCoreBatch members have conflicting input aliases"));
            }
            sources.push(slot);
            aliases.push(LoweredAlias {
                src_step: a.src_step,
                dst_step: a.dst_step,
                lpddr5_address: address,
                byte_len: a.byte_len,
                zero_copy: true,
            });
        }
    }
    let input = base.unwrap_or(cursor);
    let output = input.checked_add(u64::from(input_bytes)).ok_or_else(|| Error::invalid("output offset overflow"))?;
    let end = output.checked_add(u64::from(output_arena)).ok_or_else(|| Error::invalid("output arena overflow"))?;
    if let Some(&first) = sources.iter().min()
        && output < end
    {
        let first_input = sources.iter().map(|&slot| slots[slot].input_offset).min().unwrap();
        for (i, prev) in slots.iter().enumerate() {
            if sources.contains(&i) {
                continue;
            }
            // The producer's scratch may be reused. Preserve the full I/O and scratch of
            // intervening slots, along with the logical buffers before the producer.
            let span =
                if i > first || prev.input_offset >= first_input { prev.output_arena } else { prev.output_bytes };
            if output < prev.output_offset.saturating_add(u64::from(span)) && prev.input_offset < end {
                return Err(Error::invalid("aliased step output overlaps a previously scheduled buffer"));
            }
        }
    }

    // Members may name the same bytes of the shared input. Count those bytes once.
    let mut spans = aliases.iter().map(|a| (a.lpddr5_address, a.byte_len)).collect::<Vec<_>>();
    spans.sort_unstable();
    let (mut covered, mut aliased_bytes) = (0u64, 0u64);
    for (start, len) in spans {
        let end = start.checked_add(len).ok_or_else(|| Error::invalid("alias end overflow"))?;
        aliased_bytes += end.saturating_sub(start.max(covered));
        covered = covered.max(end);
    }
    Ok(Placement { input, output, end, sources, aliases, aliased_bytes })
}
