// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Single-copy LPDDR5 memory planner for `.dxpack` shared weight pools and per-graph bindings.

use crate::format::{PAGE_ALIGN, align_up};
use crate::schema::DxPackManifest;
use std::collections::BTreeMap;

/// Usable LPDDR5 capacity on a standard 4 GiB DX-M1 module (~3.92 GiB, FW 2.7.6).
pub const DEFAULT_DXM1_LPDDR5_BYTES: u64 = 4_208_996_352;

/// Device memory allocation of one shared weight pool in LPDDR5.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolBinding {
    pub pool_id: u32,
    pub name: String,
    pub section_id: u32,
    pub lpddr5_offset: u64,
    pub allocated_bytes: u64,
    pub payload_bytes: u64,
    pub logical_bytes: u64,
    pub dedup_saved_bytes: u64,
}

/// Concrete LPDDR5 memory binding for one bundled graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphMemoryBinding {
    pub name: String,
    pub cmd_offset: u64,
    pub cmd_bytes: u32,
    pub commands: u32,
    pub weight_offset: u64,
    pub weight_bytes: u32,
    pub input_bytes: u32,
    pub output_bytes: u32,
    pub output_arena: u32,
    /// `true` when `weight_offset` points directly into a shared LPDDR5 weight pool (zero duplicate copy).
    pub shared_pool_alias: bool,
    pub pool_id: Option<u32>,
}

/// Complete DX-M1 LPDDR5 residency plan computed by [`SharedWeightPlanner`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    pub device_capacity_bytes: u64,
    pub activation_arena_offset: u64,
    pub activation_arena_bytes: u64,
    pub pool_lpddr5_bytes: u64,
    pub rmap_lpddr5_bytes: u64,
    pub dedicated_weight_bytes: u64,
    pub total_lpddr5_bytes: u64,
    /// LPDDR5 bytes that would have been required if every graph uploaded its own weight copy.
    pub unshared_lpddr5_bytes: u64,
    /// Exact LPDDR5 bytes saved by single-copy shared weight pool aliasing.
    pub lpddr5_saved_bytes: u64,
    pub fits_device: bool,
    pub pool_bindings: Vec<PoolBinding>,
    pub graph_bindings: Vec<GraphMemoryBinding>,
}

impl MemoryPlan {
    /// Look up one graph's concrete LPDDR5 binding by name.
    pub fn graph(&self, name: &str) -> Option<&GraphMemoryBinding> {
        self.graph_bindings.iter().find(|g| g.name == name)
    }

    /// Fraction of weight LPDDR5 saved by shared-weight aliasing (`0.0..1.0`).
    pub fn weight_savings_ratio(&self) -> f64 {
        let unshared_w = self.pool_lpddr5_bytes + self.dedicated_weight_bytes + self.lpddr5_saved_bytes;
        if unshared_w == 0 { 0.0 } else { self.lpddr5_saved_bytes as f64 / unshared_w as f64 }
    }
}

/// Computes single-copy LPDDR5 memory layouts mirroring `dx-rt::Session`:
/// page 0 reserved, activation arena starting at `PAGE_ALIGN`, shared weight pools and graph
/// command streams packed downwards from `device_capacity_bytes`.
#[derive(Clone, Copy, Debug)]
pub struct SharedWeightPlanner {
    device_capacity_bytes: u64,
}

impl Default for SharedWeightPlanner {
    fn default() -> Self {
        Self::new(DEFAULT_DXM1_LPDDR5_BYTES)
    }
}

impl SharedWeightPlanner {
    pub fn new(device_capacity_bytes: u64) -> Self {
        Self { device_capacity_bytes }
    }

    pub fn plan(&self, manifest: &DxPackManifest) -> MemoryPlan {
        // Compute max single-graph activation arena (input + output_arena).
        let mut max_arena = 0u64;
        for g in &manifest.graphs {
            max_arena = max_arena.max(u64::from(g.input_bytes) + u64::from(g.output_arena));
        }
        let activation_arena_offset = PAGE_ALIGN;
        let activation_arena_bytes = align_up(max_arena, PAGE_ALIGN);
        let activation_end = activation_arena_offset + activation_arena_bytes;

        let mut top = self.device_capacity_bytes;
        let mut overflow = false;

        // 1. Place each shared weight pool ONCE downwards from top of LPDDR5.
        let mut pool_bindings = Vec::with_capacity(manifest.weight_pools.len());
        let mut pool_bases: BTreeMap<u32, u64> = BTreeMap::new();
        let mut pool_lpddr5_bytes = 0u64;
        for p in &manifest.weight_pools {
            let alloc = align_up(p.total_bytes, PAGE_ALIGN);
            let offset = if top >= activation_end.saturating_add(alloc) {
                top -= alloc;
                top
            } else {
                overflow = true;
                top = top.saturating_sub(alloc);
                top
            };
            pool_lpddr5_bytes = pool_lpddr5_bytes.saturating_add(alloc);
            pool_bases.insert(p.pool_id, offset);
            pool_bindings.push(PoolBinding {
                pool_id: p.pool_id,
                name: p.name.clone(),
                section_id: p.section_id,
                lpddr5_offset: offset,
                allocated_bytes: alloc,
                payload_bytes: p.total_bytes,
                logical_bytes: p.logical_bytes,
                dedup_saved_bytes: p.dedup_saved_bytes,
            });
        }

        // 2. Place each graph's command stream (`rmap`) and bind weights either directly into
        // the shared pool (zero extra LPDDR5 bytes!) or into a dedicated fallback slot.
        let mut graph_bindings = Vec::with_capacity(manifest.graphs.len());
        let mut rmap_lpddr5_bytes = 0u64;
        let mut dedicated_weight_bytes = 0u64;
        let mut unshared_weight_bytes = 0u64;

        for g in &manifest.graphs {
            let cmd_alloc = align_up(u64::from(g.rmap_bytes), PAGE_ALIGN);
            let cmd_offset = if top >= activation_end.saturating_add(cmd_alloc) {
                top -= cmd_alloc;
                top
            } else {
                overflow = true;
                top = top.saturating_sub(cmd_alloc);
                top
            };
            rmap_lpddr5_bytes = rmap_lpddr5_bytes.saturating_add(cmd_alloc);

            let graph_weight_alloc = align_up(u64::from(g.weight_bytes), PAGE_ALIGN);
            unshared_weight_bytes = unshared_weight_bytes.saturating_add(graph_weight_alloc);

            let can_direct_alias = g.weight_refs.len() == 1
                && g.weight_refs[0].direct_alias
                && g.weight_refs[0].graph_weight_offset == 0
                && g.weight_refs[0].byte_len == u64::from(g.weight_bytes)
                && manifest.weight_pools.iter().any(|p| {
                    let r = &g.weight_refs[0];
                    // an alias must lie inside its pool
                    p.pool_id == r.pool_id
                        && r.pool_offset.checked_add(r.byte_len).is_some_and(|end| end <= p.total_bytes)
                });

            let (weight_offset, shared_pool_alias, pool_id) = if g.weight_bytes == 0 {
                (0, true, None)
            } else if can_direct_alias {
                let r = &g.weight_refs[0];
                let base = pool_bases[&r.pool_id];
                (base + r.pool_offset, true, Some(r.pool_id))
            } else {
                let off = if top >= activation_end.saturating_add(graph_weight_alloc) {
                    top -= graph_weight_alloc;
                    top
                } else {
                    overflow = true;
                    top = top.saturating_sub(graph_weight_alloc);
                    top
                };
                dedicated_weight_bytes = dedicated_weight_bytes.saturating_add(graph_weight_alloc);
                (off, false, None)
            };

            graph_bindings.push(GraphMemoryBinding {
                name: g.name.clone(),
                cmd_offset,
                cmd_bytes: g.rmap_bytes,
                commands: g.commands,
                weight_offset,
                weight_bytes: g.weight_bytes,
                input_bytes: g.input_bytes,
                output_bytes: g.output_bytes,
                output_arena: g.output_arena,
                shared_pool_alias,
                pool_id,
            });
        }

        let total_lpddr5_bytes = [pool_lpddr5_bytes, rmap_lpddr5_bytes, dedicated_weight_bytes]
            .into_iter()
            .fold(activation_end, u64::saturating_add);
        let unshared_lpddr5_bytes =
            activation_end.saturating_add(rmap_lpddr5_bytes).saturating_add(unshared_weight_bytes);
        let lpddr5_saved_bytes = unshared_lpddr5_bytes.saturating_sub(total_lpddr5_bytes);
        let fits_device = !overflow && total_lpddr5_bytes <= self.device_capacity_bytes;

        MemoryPlan {
            device_capacity_bytes: self.device_capacity_bytes,
            activation_arena_offset,
            activation_arena_bytes,
            pool_lpddr5_bytes,
            rmap_lpddr5_bytes,
            dedicated_weight_bytes,
            total_lpddr5_bytes,
            unshared_lpddr5_bytes,
            lpddr5_saved_bytes,
            fits_device,
            pool_bindings,
            graph_bindings,
        }
    }
}
