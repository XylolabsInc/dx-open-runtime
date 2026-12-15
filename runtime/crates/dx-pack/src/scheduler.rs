// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! ABI 4 (`dxm1-open 3.2.2`) execution chain scheduler lowering [`ExecChainSpec`] into concrete
//! zero-copy LPDDR5 plan slots, `EXEC_CHAIN` groups, and 3-core `EXEC_SUBMIT` async stages.

use crate::format::{PAGE_ALIGN, align_up};
use crate::planner::MemoryPlan;
use crate::schema::{CoreSchedule, ExecChainSpec};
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
        Self {
            default_spin_us,
            driver_abi_version,
            driver_max_chain: driver_max_chain.clamp(1, ABI4_MAX_CHAIN),
        }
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
        let mut alias_by_dst: BTreeMap<u32, &crate::schema::BufferAlias> = BTreeMap::new();
        let mut alias_by_src: BTreeMap<u32, &crate::schema::BufferAlias> = BTreeMap::new();
        for a in &spec.aliases {
            alias_by_dst.insert(a.dst_step, a);
            alias_by_src.insert(a.src_step, a);
        }

        // First assign each step its concrete LPDDR5 input and output activation offsets.
        let mut step_out_addr: BTreeMap<u32, u64> = BTreeMap::new();
        let mut lowered_aliases = Vec::new();
        let mut host_copies_eliminated_bytes = 0u64;
        let mut arena_cursor = PAGE_ALIGN;
        let mut arena_high_water = PAGE_ALIGN;

        // Group adjacent ThreeCoreBatch steps sharing the same batch_group into one plan slot.
        let mut slots: Vec<ScheduledPlanSlot> = Vec::new();
        let mut i = 0usize;
        while i < spec.steps.len() {
            let step = &spec.steps[i];
            let binding = mem
                .graph(&step.graph_name)
                .ok_or_else(|| Error::invalid(format!("exec_chain references unknown graph '{}'", step.graph_name)))?;

            // Coalesce consecutive ThreeCoreBatch members of the same batch_group.
            if let CoreSchedule::ThreeCoreBatch { batch_group } = &step.schedule {
                let mut end = i + 1;
                while end < spec.steps.len() {
                    if let CoreSchedule::ThreeCoreBatch { batch_group: g2 } = &spec.steps[end].schedule
                        && g2 == batch_group
                    {
                        end += 1;
                    } else {
                        break;
                    }
                }
                let batch_steps = &spec.steps[i..end];
                let (input_offset, aliased_in) = resolve_input_offset(
                    step.step_id,
                    &alias_by_dst,
                    &step_out_addr,
                    arena_cursor,
                    &mut lowered_aliases,
                    &mut host_copies_eliminated_bytes,
                );
                let mut max_in = 0u32;
                let mut total_out_arena = 0u32;
                let mut step_ids = Vec::with_capacity(batch_steps.len());
                let mut graph_names = Vec::with_capacity(batch_steps.len());
                let mut cmd_offsets = Vec::with_capacity(batch_steps.len());
                let mut weight_offsets = Vec::with_capacity(batch_steps.len());
                for bs in batch_steps {
                    let b = mem
                        .graph(&bs.graph_name)
                        .ok_or_else(|| Error::invalid(format!("exec_chain references unknown graph '{}'", bs.graph_name)))?;
                    max_in = max_in.max(b.input_bytes);
                    total_out_arena = total_out_arena.saturating_add(b.output_arena);
                    step_ids.push(bs.step_id);
                    graph_names.push(bs.graph_name.clone());
                    cmd_offsets.push(b.cmd_offset);
                    weight_offsets.push(b.weight_offset);
                }
                let output_offset = input_offset + u64::from(max_in);
                let mut out_cursor = output_offset;
                for bs in batch_steps {
                    let b = mem.graph(&bs.graph_name).unwrap();
                    step_out_addr.insert(bs.step_id, out_cursor);
                    out_cursor += u64::from(b.output_arena);
                }
                arena_high_water = arena_high_water.max(output_offset + u64::from(total_out_arena));
                arena_cursor = align_up(output_offset + u64::from(total_out_arena), 64);

                let skip_in = step.skip_in || aliased_in;
                let last_bs = &batch_steps[batch_steps.len() - 1];
                let skip_out = last_bs.skip_out || alias_by_src.get(&last_bs.step_id).is_some_and(|a| a.zero_copy);
                let mut flags = 0u32;
                if skip_in {
                    flags |= PLAN_FLAG_SKIP_IN;
                }
                if skip_out {
                    flags |= PLAN_FLAG_SKIP_OUT;
                }
                let slot_id = slots.len() as u32;
                slots.push(ScheduledPlanSlot {
                    slot: slot_id,
                    step_ids,
                    graph_names,
                    cmd_offsets,
                    weight_offsets,
                    input_offset,
                    input_bytes: max_in,
                    output_offset,
                    output_bytes: total_out_arena,
                    output_arena: total_out_arena,
                    flags,
                    spin_us: step.spin_us.unwrap_or(self.default_spin_us),
                    three_core_batch: true,
                    pipeline_stage: None,
                });
                i = end;
                continue;
            }

            // Single-graph step (SingleCore or AsyncOverlap).
            let (input_offset, aliased_in) = resolve_input_offset(
                step.step_id,
                &alias_by_dst,
                &step_out_addr,
                arena_cursor,
                &mut lowered_aliases,
                &mut host_copies_eliminated_bytes,
            );
            let output_offset = input_offset + u64::from(binding.input_bytes);
            step_out_addr.insert(step.step_id, output_offset);
            let step_end = output_offset + u64::from(binding.output_arena);
            arena_high_water = arena_high_water.max(step_end);
            arena_cursor = align_up(output_offset, 64);

            let skip_in = step.skip_in || aliased_in;
            let skip_out = step.skip_out || alias_by_src.get(&step.step_id).is_some_and(|a| a.zero_copy);
            let mut flags = 0u32;
            if skip_in {
                flags |= PLAN_FLAG_SKIP_IN;
            }
            if skip_out {
                flags |= PLAN_FLAG_SKIP_OUT;
            }
            let pipeline_stage = match step.schedule {
                CoreSchedule::AsyncOverlap { pipeline_stage } => Some(pipeline_stage),
                _ => None,
            };
            let slot_id = slots.len() as u32;
            slots.push(ScheduledPlanSlot {
                slot: slot_id,
                step_ids: vec![step.step_id],
                graph_names: vec![step.graph_name.clone()],
                cmd_offsets: vec![binding.cmd_offset],
                weight_offsets: vec![binding.weight_offset],
                input_offset,
                input_bytes: binding.input_bytes,
                output_offset,
                output_bytes: binding.output_bytes,
                output_arena: binding.output_arena,
                flags,
                spin_us: step.spin_us.unwrap_or(self.default_spin_us),
                three_core_batch: false,
                pipeline_stage,
            });
            i += 1;
        }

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
            required_arena_bytes: align_up(arena_high_water.saturating_sub(PAGE_ALIGN), PAGE_ALIGN),
            host_copies_eliminated_bytes,
            uses_abi4_chain,
            uses_abi4_async_submit,
        })
    }
}

fn resolve_input_offset(
    step_id: u32,
    alias_by_dst: &BTreeMap<u32, &crate::schema::BufferAlias>,
    step_out_addr: &BTreeMap<u32, u64>,
    fallback_cursor: u64,
    lowered_aliases: &mut Vec<LoweredAlias>,
    host_copies_eliminated_bytes: &mut u64,
) -> (u64, bool) {
    if let Some(a) = alias_by_dst.get(&step_id)
        && a.zero_copy
        && let Some(&src_out) = step_out_addr.get(&a.src_step)
    {
        let addr = src_out + a.src_output_offset;
        let input_base = addr.saturating_sub(a.dst_input_offset);
        lowered_aliases.push(LoweredAlias {
            src_step: a.src_step,
            dst_step: a.dst_step,
            lpddr5_address: addr,
            byte_len: a.byte_len,
            zero_copy: true,
        });
        *host_copies_eliminated_bytes += a.byte_len;
        return (input_base, true);
    }
    (fallback_cursor, false)
}
