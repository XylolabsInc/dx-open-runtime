// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! LRU hot-expert DDR slot allocator and streaming prefetcher for MoE models on 16 GiB PCIe NPU cards.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use npu40_ioctl::{Npu40Device, DmaDirection};
use npu40_rt::memory::catch_staged_dma;
use npu40_rt::{DdrAllocation, DdrKeepSwitch, PinnedHostBuffer};
use serde::{Deserialize, Serialize};

use crate::archive::{ExpertTable, N40PackArchive, PAYLOAD_ALIGN};
use crate::error::{ExtRuntimeError, Result, guard_staged_dma};
use crate::pack_llm::{BankAllocator, SharedIoArena};
use crate::streaming::StreamingChunkUploader;

/// Handle describing a currently resident MoE expert inside PCIe NPU card NPU DDR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertResidency {
    pub layer_idx: u32,
    pub expert_idx: u32,
    pub slot_index: usize,
    pub npu_ddr_addr: u64,
    pub cache_hit: bool,
}

/// Telemetry counters tracked by `ExpertCacheManager`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertCacheStats {
    pub capacity_slots: usize,
    pub resident_slots: usize,
    pub slot_stride_bytes: u64,
    pub total_ddr_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub prefetches_completed: u64,
    pub prefetch_queue_len: usize,
    pub bytes_streamed: u64,
}

impl ExpertCacheStats {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

struct CacheSlot {
    ddr_addr: u64,
    occupant: Option<(u32, u32)>,
    last_used_tick: u64,
}

/// Manages a fixed-budget LRU pool of resident MoE expert slots in PCIe NPU card NPU DDR,
/// streaming cold experts over PCIe DMA from `.n40pack`.
pub struct ExpertCacheManager {
    device: Arc<dyn Npu40Device>,
    uploader: StreamingChunkUploader,
    pool: DdrAllocation,
    keep: DdrKeepSwitch,
    slot_stride_bytes: u64,
    slots: Vec<CacheSlot>,
    resident_map: BTreeMap<(u32, u32), usize>,
    prefetch_queue: VecDeque<(u32, u32)>,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    prefetches_completed: u64,
    bytes_streamed: u64,
}

impl ExpertCacheManager {
    /// Allocate an LRU hot-expert DDR pool sized from `ExpertTable` (clamped by `max_slots`).
    pub fn from_expert_table(
        device: Arc<dyn Npu40Device>,
        table: &ExpertTable,
        max_slots: Option<usize>,
    ) -> Result<Self> {
        let stride = table.slot_stride_bytes.max(PAYLOAD_ALIGN);
        let budget_slots = (table.hot_ddr_budget_bytes / stride).max(1) as usize;
        let capacity = match max_slots {
            Some(cap) => budget_slots.min(cap.max(1)),
            None => budget_slots.min(table.experts.len().max(1)),
        };
        Self::new(device, capacity, stride)
    }

    /// Allocate `capacity_slots` DDR slots of `slot_stride_bytes` each on `device`.
    pub fn new(
        device: Arc<dyn Npu40Device>,
        capacity_slots: usize,
        slot_stride_bytes: u64,
    ) -> Result<Self> {
        if capacity_slots == 0 || slot_stride_bytes == 0 {
            return Err(ExtRuntimeError::Validation(
                "expert cache capacity_slots and slot_stride_bytes must be > 0".into(),
            ));
        }
        let aligned_stride = (slot_stride_bytes + (PAYLOAD_ALIGN - 1)) & !(PAYLOAD_ALIGN - 1);
        let total_bytes = aligned_stride
            .checked_mul(capacity_slots as u64)
            .ok_or_else(|| ExtRuntimeError::Validation("expert DDR pool size overflow".into()))?;
        let mut pool = DdrAllocation::alloc(device.clone(), total_bytes, 12, None)?;
        let keep = DdrKeepSwitch::new();
        pool.attach_keep_switch(keep.clone());
        let uploader = StreamingChunkUploader::for_device(device.as_ref())?;

        let mut slots = Vec::with_capacity(capacity_slots);
        for i in 0..capacity_slots {
            slots.push(CacheSlot {
                ddr_addr: pool.phy_addr() + aligned_stride * (i as u64),
                occupant: None,
                last_used_tick: 0,
            });
        }

        Ok(Self {
            device,
            uploader,
            pool,
            keep,
            slot_stride_bytes: aligned_stride,
            slots,
            resident_map: BTreeMap::new(),
            prefetch_queue: VecDeque::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            prefetches_completed: 0,
            bytes_streamed: 0,
        })
    }

    pub fn is_resident(&self, layer_idx: u32, expert_idx: u32) -> bool {
        !self.keep.dma_uncertain() && self.resident_map.contains_key(&(layer_idx, expert_idx))
    }

    pub fn enqueue_prefetch(&mut self, layer_idx: u32, expert_idx: u32) {
        let key = (layer_idx, expert_idx);
        if !self.keep.dma_uncertain()
            && !self.resident_map.contains_key(&key)
            && !self.prefetch_queue.contains(&key)
        {
            self.prefetch_queue.push_back(key);
        }
    }

    /// Ensure `(layer_idx, expert_idx)` is resident in NPU DDR, streaming it on a miss and
    /// evicting the least-recently-used expert if all slots are occupied.
    pub fn ensure_resident(
        &mut self,
        layer_idx: u32,
        expert_idx: u32,
        archive: &N40PackArchive,
    ) -> Result<ExpertResidency> {
        self.check_usable()?;
        self.tick += 1;
        let key = (layer_idx, expert_idx);

        if let Some(&slot_idx) = self.resident_map.get(&key) {
            self.slots[slot_idx].last_used_tick = self.tick;
            self.hits += 1;
            return Ok(ExpertResidency {
                layer_idx,
                expert_idx,
                slot_index: slot_idx,
                npu_ddr_addr: self.slots[slot_idx].ddr_addr,
                cache_hit: true,
            });
        }

        self.misses += 1;
        let slot_idx = self.load_into_slot(key, archive)?;
        Ok(ExpertResidency {
            layer_idx,
            expert_idx,
            slot_index: slot_idx,
            npu_ddr_addr: self.slots[slot_idx].ddr_addr,
            cache_hit: false,
        })
    }

    /// Drain up to `max_count` queued prefetch requests into free or LRU DDR slots.
    pub fn drain_prefetch(&mut self, archive: &N40PackArchive, max_count: usize) -> Result<usize> {
        self.check_usable()?;
        let mut done = 0usize;
        while done < max_count {
            let Some(key) = self.prefetch_queue.pop_front() else {
                break;
            };
            if self.resident_map.contains_key(&key) {
                continue;
            }
            self.tick += 1;
            self.load_into_slot(key, archive)?;
            self.prefetches_completed += 1;
            done += 1;
        }
        Ok(done)
    }

    fn check_usable(&self) -> Result<()> {
        if self.keep.dma_uncertain() {
            return Err(ExtRuntimeError::Validation(
                "expert cache unavailable after an unconfirmed DMA".into(),
            ));
        }
        Ok(())
    }

    fn load_into_slot(&mut self, key: (u32, u32), archive: &N40PackArchive) -> Result<usize> {
        let raw = archive.read_expert(key.0, key.1)?;
        if raw.len() as u64 > self.slot_stride_bytes {
            return Err(ExtRuntimeError::Validation(format!(
                "expert L{}_E{} raw size {} exceeds DDR slot stride {}",
                key.0,
                key.1,
                raw.len(),
                self.slot_stride_bytes
            )));
        }

        // Pick first empty slot, or evict the least-recently-used slot.
        let slot_idx = if let Some(idx) = self.slots.iter().position(|s| s.occupant.is_none()) {
            idx
        } else {
            let victim_idx = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used_tick)
                .map(|(i, _)| i)
                .expect("non-empty slots");
            if let Some(old_key) = self.slots[victim_idx].occupant.take() {
                self.resident_map.remove(&old_key);
                self.evictions += 1;
            }
            victim_idx
        };

        let dst_addr = self.slots[slot_idx].ddr_addr;
        guard_staged_dma(&self.keep, || {
            self.uploader
                .dma_write_bounded(self.device.as_ref(), dst_addr, &raw)
        })?;
        self.bytes_streamed += raw.len() as u64;
        self.slots[slot_idx].occupant = Some(key);
        self.slots[slot_idx].last_used_tick = self.tick;
        self.resident_map.insert(key, slot_idx);
        Ok(slot_idx)
    }

    pub fn stats(&self) -> ExpertCacheStats {
        ExpertCacheStats {
            capacity_slots: self.slots.len(),
            resident_slots: self.resident_map.len(),
            slot_stride_bytes: self.slot_stride_bytes,
            total_ddr_bytes: self.pool.byte_size(),
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            prefetches_completed: self.prefetches_completed,
            prefetch_queue_len: self.prefetch_queue.len(),
            bytes_streamed: self.bytes_streamed,
        }
    }
}

/// Per-phase expert weight streaming counters (prompt or decode).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExpertStreamPhaseReport {
    pub hits: u64,
    pub misses: u64,
    pub bytes_streamed: u64,
    pub copy_ms_per_tok: f64,
}

/// Expert weight streaming counters reported in `PackGenReport` when `--expert-budget-mib` is
/// active, split into prompt (`prefill`) and `decode` phases.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExpertStreamReport {
    pub prefill: ExpertStreamPhaseReport,
    pub decode: ExpertStreamPhaseReport,
}

/// Cumulative counters snapshotted before and after a phase.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ExpertStreamSnapshot {
    pub hits: u64,
    pub misses: u64,
    pub bytes_streamed: u64,
    pub copy_ns: u64,
}

impl ExpertStreamSnapshot {
    pub(crate) fn since(self, earlier: Self, tokens: usize) -> ExpertStreamPhaseReport {
        let copy_ns = self.copy_ns.saturating_sub(earlier.copy_ns);
        let copy_ms_per_tok = if tokens > 0 {
            (copy_ns as f64 / 1e6) / (tokens as f64)
        } else {
            0.0
        };
        ExpertStreamPhaseReport {
            hits: self.hits.saturating_sub(earlier.hits),
            misses: self.misses.saturating_sub(earlier.misses),
            bytes_streamed: self.bytes_streamed.saturating_sub(earlier.bytes_streamed),
            copy_ms_per_tok,
        }
    }
}

/// Per-slot DDR stride geometry derived from the width groups present in the pack.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ExpertSlotGeometry {
    pub up_weg_strides: [u64; 4],
    pub up_prm_stride: u64,
    pub down_weg_strides: [u64; 4],
    pub down_prm_stride: u64,
}

impl ExpertSlotGeometry {
    /// Combined weight stride (up + down) for one slot in `bank`.
    pub(crate) fn bank_weg_stride(&self, bank: usize) -> u64 {
        self.up_weg_strides[bank].saturating_add(self.down_weg_strides[bank])
    }

    /// Combined post-MAC parameter stride (up + down) for one slot.
    pub(crate) fn prm_stride(&self) -> u64 {
        self.up_prm_stride.saturating_add(self.down_prm_stride)
    }

    /// Aligned DDR bytes the pool would allocate in each bank (`0..4`) for `slots` slots.
    /// Bank 0 holds both bank-0 weights and the parameter slab; every bank is capped at
    /// [`BankAllocator::BANK_ALLOC_LIMIT`].
    pub(crate) fn pool_bank_ddr_bytes(&self, slots: usize) -> Result<[u64; 4]> {
        if slots == 0 {
            return Ok([0; 4]);
        }
        let s = slots as u64;
        let mut banks = [0u64; 4];
        for (b, bank_bytes) in banks.iter_mut().enumerate() {
            let stride = self.bank_weg_stride(b);
            if stride > 0 {
                let raw = stride.checked_mul(s).ok_or_else(|| {
                    ExtRuntimeError::Validation("expert pool DDR size overflow".into())
                })?;
                let aligned = BankAllocator::aligned_span(raw)?;
                if aligned > BankAllocator::BANK_ALLOC_LIMIT {
                    return Err(ExtRuntimeError::Validation(format!(
                        "expert pool bank {b} slab ({aligned} B) exceeds bank limit ({} B)",
                        BankAllocator::BANK_ALLOC_LIMIT
                    )));
                }
                *bank_bytes = aligned;
            }
        }
        let prm = self.prm_stride();
        if prm > 0 {
            let raw = prm.checked_mul(s).ok_or_else(|| {
                ExtRuntimeError::Validation("expert pool PRM size overflow".into())
            })?;
            let aligned = BankAllocator::aligned_span(raw)?;
            let bank0 = banks[0].checked_add(aligned).ok_or_else(|| {
                ExtRuntimeError::Validation("expert pool DDR size overflow".into())
            })?;
            if bank0 > BankAllocator::BANK_ALLOC_LIMIT {
                return Err(ExtRuntimeError::Validation(format!(
                    "expert pool bank 0 slabs ({bank0} B) exceed bank limit ({} B)",
                    BankAllocator::BANK_ALLOC_LIMIT
                )));
            }
            banks[0] = bank0;
        }
        Ok(banks)
    }

    /// Total aligned DDR bytes allocated for a pool of `slots` slots.
    pub(crate) fn pool_ddr_bytes(&self, slots: usize) -> Result<u64> {
        let banks = self.pool_bank_ddr_bytes(slots)?;
        banks.into_iter().try_fold(0u64, |acc, b| {
            acc.checked_add(b)
                .ok_or_else(|| ExtRuntimeError::Validation("expert pool DDR size overflow".into()))
        })
    }
}

/// Borrowed host-memory weight and parameter slices for one streamed MoE expert (up + down).
#[derive(Clone, Copy)]
pub(crate) struct HostExpertPayload<'a> {
    pub up_weg: [Option<&'a [u8]>; 4],
    pub up_prm: &'a [u8],
    pub down_weg: [Option<&'a [u8]>; 4],
    pub down_prm: &'a [u8],
}

const LRU_NONE: usize = usize::MAX;

#[derive(Debug, Clone, Copy)]
struct LruNode {
    occupant: Option<(usize, usize)>,
    pinned: bool,
    in_list: bool,
    prev: usize,
    next: usize,
}

/// O(1) index-based intrusive doubly-linked LRU table with per-layer pinning and load-time
/// prefill ordering.
///
/// `head` is the most-recently-used (MRU) slot; `tail` is the least-recently-used (LRU) slot.
/// Empty slots `next_free..capacity` are handed out in ascending index order before eviction.
struct IntrusiveLru {
    nodes: Vec<LruNode>,
    map: HashMap<(usize, usize), usize>,
    head: usize,
    tail: usize,
    next_free: usize,
    pinned_slots: Vec<usize>,
}

impl IntrusiveLru {
    fn new(capacity: usize) -> Self {
        Self {
            nodes: vec![
                LruNode {
                    occupant: None,
                    pinned: false,
                    in_list: false,
                    prev: LRU_NONE,
                    next: LRU_NONE,
                };
                capacity
            ],
            map: HashMap::with_capacity(capacity),
            head: LRU_NONE,
            tail: LRU_NONE,
            next_free: 0,
            pinned_slots: Vec::new(),
        }
    }

    fn capacity(&self) -> usize {
        self.nodes.len()
    }

    fn unpinned_count(&self) -> usize {
        self.nodes.len().saturating_sub(self.pinned_slots.len())
    }

    fn free_slots(&self) -> usize {
        self.nodes.len().saturating_sub(self.next_free)
    }

    fn slot_of(&self, key: (usize, usize)) -> Option<usize> {
        self.map.get(&key).copied()
    }

    fn unlink(&mut self, idx: usize) {
        if !self.nodes[idx].in_list {
            return;
        }
        let prev = self.nodes[idx].prev;
        let next = self.nodes[idx].next;
        if prev != LRU_NONE {
            self.nodes[prev].next = next;
        } else {
            self.head = next;
        }
        if next != LRU_NONE {
            self.nodes[next].prev = prev;
        } else {
            self.tail = prev;
        }
        self.nodes[idx].prev = LRU_NONE;
        self.nodes[idx].next = LRU_NONE;
        self.nodes[idx].in_list = false;
    }

    fn push_front(&mut self, idx: usize) {
        debug_assert!(!self.nodes[idx].in_list);
        self.nodes[idx].prev = LRU_NONE;
        self.nodes[idx].next = self.head;
        self.nodes[idx].in_list = true;
        if self.head != LRU_NONE {
            self.nodes[self.head].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    fn push_back(&mut self, idx: usize) {
        debug_assert!(!self.nodes[idx].in_list);
        self.nodes[idx].prev = self.tail;
        self.nodes[idx].next = LRU_NONE;
        self.nodes[idx].in_list = true;
        if self.tail != LRU_NONE {
            self.nodes[self.tail].next = idx;
        } else {
            self.head = idx;
        }
        self.tail = idx;
    }

    fn move_to_front(&mut self, idx: usize) {
        if self.nodes[idx].in_list && self.head == idx {
            return;
        }
        self.unlink(idx);
        self.push_front(idx);
    }

    fn pin_if_resident(&mut self, key: (usize, usize)) -> Option<usize> {
        let &slot = self.map.get(&key)?;
        if !self.nodes[slot].pinned {
            self.nodes[slot].pinned = true;
            self.pinned_slots.push(slot);
        }
        self.move_to_front(slot);
        Some(slot)
    }

    /// Reserve a free slot for load-time prefill without modifying runtime MRU order.
    fn reserve_prefill_slot(&mut self) -> Option<usize> {
        if self.next_free >= self.nodes.len() {
            return None;
        }
        let slot = self.next_free;
        self.next_free += 1;
        self.push_back(slot);
        Some(slot)
    }

    /// Commit a load-time prefilled expert into `slot`, keeping it at the LRU tail so every
    /// prefilled entry counts as older than anything accessed at runtime.
    fn commit_prefill(&mut self, slot: usize, key: (usize, usize)) {
        self.nodes[slot].occupant = Some(key);
        self.map.insert(key, slot);
    }

    /// Reserve and pin a slot for an incoming miss, evicting the oldest unpinned occupant if no
    /// free slot remains. The evicted occupant is removed from the residency map immediately so
    /// a failed DMA can never leave stale residency behind; the slot stays at the tail with
    /// `occupant = None` until [`Self::commit_miss`] succeeds.
    fn reserve_for_miss(&mut self) -> Option<(usize, Option<(usize, usize)>)> {
        if self.next_free < self.nodes.len() {
            let slot = self.next_free;
            self.next_free += 1;
            self.push_back(slot);
            self.nodes[slot].pinned = true;
            self.pinned_slots.push(slot);
            return Some((slot, None));
        }
        let mut cur = self.tail;
        while cur != LRU_NONE {
            if !self.nodes[cur].pinned {
                let evicted = self.nodes[cur].occupant.take();
                if let Some(old_key) = evicted {
                    self.map.remove(&old_key);
                }
                self.nodes[cur].pinned = true;
                self.pinned_slots.push(cur);
                return Some((cur, evicted));
            }
            cur = self.nodes[cur].prev;
        }
        None
    }

    fn commit_miss(&mut self, slot: usize, key: (usize, usize)) {
        self.nodes[slot].occupant = Some(key);
        self.map.insert(key, slot);
        self.move_to_front(slot);
    }

    fn unpin_all(&mut self) {
        for slot in self.pinned_slots.drain(..) {
            self.nodes[slot].pinned = false;
        }
    }
}

fn map_stage_dma_err(err: npu40_rt::RuntimeError) -> ExtRuntimeError {
    match err {
        npu40_rt::RuntimeError::Ioctl(e) => ExtRuntimeError::Ioctl(e),
        other => ExtRuntimeError::Runtime(other),
    }
}

fn dma_write_staged(stage_buf: &mut PinnedHostBuffer, dst_addr: u64, src: &[u8]) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let cap = stage_buf.len();
    let mut off = 0usize;
    while off < src.len() {
        let take = (src.len() - off).min(cap);
        stage_buf.as_mut_slice()[..take].copy_from_slice(&src[off..off + take]);
        let addr = dst_addr.checked_add(off as u64).ok_or_else(|| {
            ExtRuntimeError::Validation("expert stream DMA address overflow".into())
        })?;
        stage_buf
            .write_to_npu(addr, take)
            .map_err(map_stage_dma_err)?;
        off += take;
    }
    Ok(())
}

/// Stage and DMA-write one bank slab (or the PRM slab) for `assigned` slots (sorted by `slot_idx`),
/// coalescing `(up + down)` within each slot and maximal contiguous runs of slots up to
/// `stage_buf.len()`. Bytes are copied once from the memory-mapped pack into `stage_buf` and then
/// transferred by pinned DMA with no intermediate heap allocation.
fn upload_region_runs(
    stage_buf: &mut PinnedHostBuffer,
    slab_base: u64,
    slot_stride: usize,
    up_stride: usize,
    assigned: &[(usize, usize, HostExpertPayload<'_>)],
    extract: impl for<'a> Fn(&HostExpertPayload<'a>) -> (&'a [u8], &'a [u8]),
) -> Result<u64> {
    if slot_stride == 0 || assigned.is_empty() {
        return Ok(0);
    }
    let cap = stage_buf.len();
    let mut payload_bytes = 0u64;
    let mut idx = 0usize;
    while idx < assigned.len() {
        let run_start = idx;
        idx += 1;
        while idx < assigned.len() && assigned[idx].0 == assigned[idx - 1].0 + 1 {
            idx += 1;
        }
        let run = &assigned[run_start..idx];

        if slot_stride <= cap {
            let slots_per_chunk = (cap / slot_stride).max(1);
            for chunk in run.chunks(slots_per_chunk) {
                let first_slot = chunk[0].0;
                let mut min_off = usize::MAX;
                let mut max_off = 0usize;
                for (j, (_, _, payload)) in chunk.iter().enumerate() {
                    let (up, down) = extract(payload);
                    let base = j * slot_stride;
                    if !up.is_empty() {
                        min_off = min_off.min(base);
                        max_off = max_off.max(base + up.len());
                        payload_bytes = payload_bytes.saturating_add(up.len() as u64);
                    }
                    if !down.is_empty() {
                        min_off = min_off.min(base + up_stride);
                        max_off = max_off.max(base + up_stride + down.len());
                        payload_bytes = payload_bytes.saturating_add(down.len() as u64);
                    }
                }
                if min_off >= max_off {
                    continue;
                }
                let write_len = max_off - min_off;
                debug_assert!(write_len <= cap);
                let dst = slab_base
                    .checked_add((first_slot as u64) * (slot_stride as u64) + min_off as u64)
                    .ok_or_else(|| {
                        ExtRuntimeError::Validation("expert stream DDR address overflow".into())
                    })?;
                {
                    let buf = &mut stage_buf.as_mut_slice()[..write_len];
                    let mut cursor = 0usize;
                    for (j, (_, _, payload)) in chunk.iter().enumerate() {
                        let (up, down) = extract(payload);
                        let base = j * slot_stride;
                        if !up.is_empty() {
                            let start = base - min_off;
                            if start > cursor {
                                buf[cursor..start].fill(0);
                            }
                            buf[start..start + up.len()].copy_from_slice(up);
                            cursor = start + up.len();
                        }
                        if !down.is_empty() {
                            let start = base + up_stride - min_off;
                            if start > cursor {
                                buf[cursor..start].fill(0);
                            }
                            buf[start..start + down.len()].copy_from_slice(down);
                            cursor = start + down.len();
                        }
                    }
                    if cursor < write_len {
                        buf[cursor..write_len].fill(0);
                    }
                }
                stage_buf
                    .write_to_npu(dst, write_len)
                    .map_err(map_stage_dma_err)?;
            }
        } else {
            for &(slot_idx, _, payload) in run {
                let (up, down) = extract(&payload);
                let slot_base = slab_base
                    .checked_add((slot_idx as u64) * (slot_stride as u64))
                    .ok_or_else(|| {
                        ExtRuntimeError::Validation("expert stream DDR address overflow".into())
                    })?;
                if !up.is_empty() {
                    dma_write_staged(stage_buf, slot_base, up)?;
                    payload_bytes = payload_bytes.saturating_add(up.len() as u64);
                }
                if !down.is_empty() {
                    let down_base = slot_base.checked_add(up_stride as u64).ok_or_else(|| {
                        ExtRuntimeError::Validation("expert stream DDR address overflow".into())
                    })?;
                    dma_write_staged(stage_buf, down_base, down)?;
                    payload_bytes = payload_bytes.saturating_add(down.len() as u64);
                }
            }
        }
    }
    Ok(payload_bytes)
}

/// Multi-bank LRU DDR slot pool for streaming MoE experts that do not fit in card memory.
///
/// Each slot holds one full expert (up + down `@WEG` banks and `@PRM` post-MAC parameters) sized
/// from the pack's width groups. Experts needed by the currently executing layer are pinned before
/// any eviction so an active layer's experts are never evicted. Missing experts are staged with
/// one copy from the memory-mapped pack into a pre-pinned host buffer and transferred by DMA.
pub(crate) struct ExpertStreamPool {
    has_device: bool,
    stage_buf: Option<PinnedHostBuffer>,
    keep: DdrKeepSwitch,
    geom: ExpertSlotGeometry,
    weg_slabs: [Option<DdrAllocation>; 4],
    prm_slab: Option<DdrAllocation>,
    lru: IntrusiveLru,
    hits: u64,
    misses: u64,
    bytes_streamed: u64,
    copy_ns: u64,
}

impl ExpertStreamPool {
    /// Allocate a DDR-backed pool of `capacity_slots` slots using `alloc`.
    pub(crate) fn new(
        device: Arc<dyn Npu40Device>,
        alloc: &mut BankAllocator,
        capacity_slots: usize,
        geom: ExpertSlotGeometry,
    ) -> Result<Self> {
        let keep = alloc.keep_switch();
        if capacity_slots == 0 {
            return Ok(Self {
                has_device: false,
                stage_buf: None,
                keep,
                geom,
                weg_slabs: [None, None, None, None],
                prm_slab: None,
                lru: IntrusiveLru::new(0),
                hits: 0,
                misses: 0,
                bytes_streamed: 0,
                copy_ns: 0,
            });
        }
        geom.pool_bank_ddr_bytes(capacity_slots).map_err(|err| {
            ExtRuntimeError::Validation(format!(
                "cannot allocate expert pool: {err}; lower --expert-budget-mib"
            ))
        })?;
        let alloc_slab = |alloc: &mut BankAllocator, bank: usize, bytes: u64, kind: &str| {
            alloc.alloc_in_bank(&device, bank, bytes).map_err(|err| {
                ExtRuntimeError::Validation(format!(
                    "failed to allocate expert pool {kind} ({bytes} B in bank {bank}): {err}; lower --expert-budget-mib"
                ))
            })
        };
        let s = capacity_slots as u64;
        let mut weg_slabs: [Option<DdrAllocation>; 4] = [None, None, None, None];
        for (b, slot_slab) in weg_slabs.iter_mut().enumerate() {
            let stride = geom.bank_weg_stride(b);
            if stride > 0 {
                let bytes = stride.checked_mul(s).ok_or_else(|| {
                    ExtRuntimeError::Validation("expert pool DDR size overflow".into())
                })?;
                *slot_slab = Some(alloc_slab(alloc, b, bytes, "weight slab")?);
            }
        }
        let prm_slab = if geom.prm_stride() > 0 {
            let bytes = geom.prm_stride().checked_mul(s).ok_or_else(|| {
                ExtRuntimeError::Validation("expert pool PRM size overflow".into())
            })?;
            Some(alloc_slab(alloc, 0, bytes, "PRM slab")?)
        } else {
            None
        };

        const MAX_STAGE_BYTES: usize = 16 * 1024 * 1024;
        const PAGE_SIZE: usize = 4096;
        let max_dma = device
            .fast_info()
            .ok()
            .flatten()
            .filter(|fi| fi.max_dma_bytes != 0)
            .map_or(4 * 1024 * 1024, |fi| fi.max_dma_bytes as usize);
        let max_region = (0..4)
            .map(|b| geom.bank_weg_stride(b))
            .chain([geom.prm_stride()])
            .max()
            .unwrap_or(0) as usize;
        let cap_limit = max_dma.min(MAX_STAGE_BYTES);
        let desired = max_region
            .saturating_mul(capacity_slots.min(8))
            .max(PAGE_SIZE);
        let aligned_desired = desired.div_ceil(PAGE_SIZE).saturating_mul(PAGE_SIZE);
        let stage_cap = if aligned_desired <= cap_limit {
            aligned_desired
        } else if cap_limit >= PAGE_SIZE {
            (cap_limit / PAGE_SIZE) * PAGE_SIZE
        } else {
            cap_limit.max(1)
        };
        let stage_buf = match PinnedHostBuffer::new_split_or_retain(
            device,
            stage_cap,
            DmaDirection::ToDevice,
            1,
        ) {
            Ok(buf) => buf.with_keep_switch(keep.clone()),
            Err(boxed) => {
                let (_retained, err) = *boxed;
                return Err(ExtRuntimeError::Runtime(err));
            }
        };

        Ok(Self {
            has_device: true,
            stage_buf: Some(stage_buf),
            keep,
            geom,
            weg_slabs,
            prm_slab,
            lru: IntrusiveLru::new(capacity_slots),
            hits: 0,
            misses: 0,
            bytes_streamed: 0,
            copy_ns: 0,
        })
    }

    /// Create a host-only pool for `CpuSim` or zero-slot budgets (no DDR allocated, still tracks
    /// hit/miss counters, slot capacity, and intra-layer eviction guards).
    pub(crate) fn new_cpu_sim(capacity_slots: usize, geom: ExpertSlotGeometry) -> Self {
        Self {
            has_device: false,
            stage_buf: None,
            keep: DdrKeepSwitch::new(),
            geom,
            weg_slabs: [None, None, None, None],
            prm_slab: None,
            lru: IntrusiveLru::new(capacity_slots),
            hits: 0,
            misses: 0,
            bytes_streamed: 0,
            copy_ns: 0,
        }
    }

    /// Release the pool's pinned staging registration cleanly during runner shutdown.
    pub(crate) fn shutdown(&mut self) -> Result<()> {
        if let Some(ref mut buf) = self.stage_buf {
            buf.try_unpin().map_err(ExtRuntimeError::Runtime)?;
        }
        Ok(())
    }

    pub(crate) fn capacity(&self) -> usize {
        self.lru.capacity()
    }

    pub(crate) fn is_resident(&self, layer_idx: usize, expert_id: usize) -> bool {
        !self.keep.dma_uncertain() && self.lru.slot_of((layer_idx, expert_id)).is_some()
    }

    pub(crate) fn slot_of(&self, layer_idx: usize, expert_id: usize) -> Option<usize> {
        if self.keep.dma_uncertain() {
            return None;
        }
        self.lru.slot_of((layer_idx, expert_id))
    }

    pub(crate) fn up_weg_addrs(&self, slot: usize) -> [Option<u64>; 4] {
        std::array::from_fn(|b| {
            let stride = self.geom.up_weg_strides[b];
            if stride == 0 {
                return None;
            }
            let slab = self.weg_slabs[b].as_ref()?;
            Some(slab.phy_addr() + (slot as u64) * self.geom.bank_weg_stride(b))
        })
    }

    pub(crate) fn up_prm_addr(&self, slot: usize) -> Option<u64> {
        if self.geom.up_prm_stride == 0 {
            return None;
        }
        let slab = self.prm_slab.as_ref()?;
        Some(slab.phy_addr() + (slot as u64) * self.geom.prm_stride())
    }

    pub(crate) fn down_weg_addrs(&self, slot: usize) -> [Option<u64>; 4] {
        std::array::from_fn(|b| {
            let stride = self.geom.down_weg_strides[b];
            if stride == 0 {
                return None;
            }
            let slab = self.weg_slabs[b].as_ref()?;
            Some(
                slab.phy_addr()
                    + (slot as u64) * self.geom.bank_weg_stride(b)
                    + self.geom.up_weg_strides[b],
            )
        })
    }

    pub(crate) fn down_prm_addr(&self, slot: usize) -> Option<u64> {
        if self.geom.down_prm_stride == 0 {
            return None;
        }
        let slab = self.prm_slab.as_ref()?;
        Some(slab.phy_addr() + (slot as u64) * self.geom.prm_stride() + self.geom.up_prm_stride)
    }

    pub(crate) fn record_fixed_hits(&mut self, count: u64) {
        self.hits = self.hits.saturating_add(count);
    }

    fn validate_payload(
        &self,
        layer_idx: usize,
        eid: usize,
        payload: &HostExpertPayload<'_>,
    ) -> Result<()> {
        for b in 0..4 {
            if let Some(bytes) = payload.up_weg[b]
                && (bytes.len() as u64) > self.geom.up_weg_strides[b]
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "layer {layer_idx} expert {eid}: up bank {b} bytes ({}) exceed slot stride {}",
                    bytes.len(),
                    self.geom.up_weg_strides[b]
                )));
            }
            if let Some(bytes) = payload.down_weg[b]
                && (bytes.len() as u64) > self.geom.down_weg_strides[b]
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "layer {layer_idx} expert {eid}: down bank {b} bytes ({}) exceed slot stride {}",
                    bytes.len(),
                    self.geom.down_weg_strides[b]
                )));
            }
            if (payload.up_weg[b].is_some_and(|s| !s.is_empty())
                || payload.down_weg[b].is_some_and(|s| !s.is_empty()))
                && self.weg_slabs[b].is_none()
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "layer {layer_idx} expert {eid}: missing pool bank {b} slab"
                )));
            }
        }
        if (payload.up_prm.len() as u64) > self.geom.up_prm_stride
            || (payload.down_prm.len() as u64) > self.geom.down_prm_stride
        {
            return Err(ExtRuntimeError::Validation(format!(
                "layer {layer_idx} expert {eid}: parameter bytes ({}/{}) exceed slot stride ({}/{})",
                payload.up_prm.len(),
                payload.down_prm.len(),
                self.geom.up_prm_stride,
                self.geom.down_prm_stride
            )));
        }
        if (!payload.up_prm.is_empty() || !payload.down_prm.is_empty()) && self.prm_slab.is_none() {
            return Err(ExtRuntimeError::Validation(format!(
                "layer {layer_idx} expert {eid}: missing pool prm slab"
            )));
        }
        Ok(())
    }

    /// Stage and DMA-write a sorted batch of `(slot_idx, eid, payload)` entries across all 4
    /// weight banks and the parameter slab.
    fn upload_batch(&mut self, assigned: &[(usize, usize, HostExpertPayload<'_>)]) -> Result<u64> {
        let Some(stage_buf) = self.stage_buf.as_mut() else {
            return Ok(0);
        };
        let mut total_bytes = 0u64;
        for b in 0..4 {
            let stride = self.geom.bank_weg_stride(b) as usize;
            if stride == 0 {
                continue;
            }
            let Some(slab) = self.weg_slabs[b].as_ref() else {
                continue;
            };
            let up_stride = self.geom.up_weg_strides[b] as usize;
            let n = upload_region_runs(
                stage_buf,
                slab.phy_addr(),
                stride,
                up_stride,
                assigned,
                |p| (p.up_weg[b].unwrap_or(&[]), p.down_weg[b].unwrap_or(&[])),
            )?;
            total_bytes = total_bytes.saturating_add(n);
        }
        let prm_stride = self.geom.prm_stride() as usize;
        if prm_stride > 0
            && let Some(slab) = self.prm_slab.as_ref()
        {
            let up_stride = self.geom.up_prm_stride as usize;
            let n = upload_region_runs(
                stage_buf,
                slab.phy_addr(),
                prm_stride,
                up_stride,
                assigned,
                |p| (p.up_prm, p.down_prm),
            )?;
            total_bytes = total_bytes.saturating_add(n);
        }
        Ok(total_bytes)
    }

    /// Fill empty pool slots at load time in caller order (expert 0 of all layers, then expert 1,
    /// ...). Prefilled entries are placed at the LRU tail so they count as older than any expert
    /// accessed later, and prefill transfers do not increment runtime streaming counters.
    pub(crate) fn prefill_experts<'a, F>(
        &mut self,
        order: &[(usize, usize)],
        fetch_host: F,
    ) -> Result<()>
    where
        F: Fn(usize, usize) -> Result<HostExpertPayload<'a>>,
    {
        if self.capacity() == 0 || order.is_empty() {
            return Ok(());
        }
        if self.keep.dma_uncertain() {
            return Err(ExtRuntimeError::Validation(
                "expert stream pool unavailable after an unconfirmed DMA".into(),
            ));
        }

        const PREFILL_BATCH: usize = 64;
        let mut cursor = 0usize;
        while cursor < order.len() && self.lru.free_slots() > 0 {
            let take = self.lru.free_slots().min(PREFILL_BATCH);
            if self.has_device {
                let mut batch = Vec::with_capacity(take);
                let mut keys: Vec<(usize, (usize, usize))> = Vec::with_capacity(take);
                while cursor < order.len() && batch.len() < take {
                    let (layer_idx, eid) = order[cursor];
                    cursor += 1;
                    if self.lru.slot_of((layer_idx, eid)).is_some() {
                        continue;
                    }
                    let payload = fetch_host(layer_idx, eid)?;
                    self.validate_payload(layer_idx, eid, &payload)?;
                    let Some(slot_idx) = self.lru.reserve_prefill_slot() else {
                        break;
                    };
                    batch.push((slot_idx, eid, payload));
                    keys.push((slot_idx, (layer_idx, eid)));
                }
                if batch.is_empty() {
                    continue;
                }
                batch.sort_unstable_by_key(|&(slot_idx, _, _)| slot_idx);
                let keep = self.keep.clone();
                let outcome =
                    catch_staged_dma(|_| keep.keep_dma_buffers(), || self.upload_batch(&batch));
                match outcome {
                    Ok(Ok(_)) => {
                        for (slot_idx, key) in keys {
                            self.lru.commit_prefill(slot_idx, key);
                        }
                    }
                    Ok(Err(err)) => return Err(err),
                    Err(panic_payload) => std::panic::resume_unwind(panic_payload),
                }
            } else {
                let mut added = 0usize;
                while cursor < order.len() && added < take {
                    let (layer_idx, eid) = order[cursor];
                    cursor += 1;
                    if self.lru.slot_of((layer_idx, eid)).is_some() {
                        continue;
                    }
                    let Some(slot_idx) = self.lru.reserve_prefill_slot() else {
                        break;
                    };
                    self.lru.commit_prefill(slot_idx, (layer_idx, eid));
                    added += 1;
                }
            }
        }
        Ok(())
    }

    /// Ensure every streamed expert in `expert_ids` for `layer_idx` is resident and pinned in a
    /// DDR slot before `layer_idx` dispatches.
    ///
    /// Copies happen only while no program is running on the card (`io.ensure_usable()`). Experts
    /// of `layer_idx` are pinned in two passes so a miss never evicts another expert of the
    /// running layer; all missing experts of the layer are staged and transferred together.
    pub(crate) fn prepare_layer_experts<'a, F>(
        &mut self,
        layer_idx: usize,
        expert_ids: &[usize],
        fetch_host: F,
        mut io: Option<&mut SharedIoArena>,
    ) -> Result<()>
    where
        F: Fn(usize) -> Result<HostExpertPayload<'a>>,
    {
        if self.keep.dma_uncertain() {
            return Err(ExtRuntimeError::Validation(
                "expert stream pool unavailable after an unconfirmed DMA".into(),
            ));
        }
        if let Some(arena) = io.as_deref() {
            arena.ensure_usable()?;
        }

        let mut unique: Vec<usize> = Vec::with_capacity(expert_ids.len());
        for &eid in expert_ids {
            if !unique.contains(&eid) {
                unique.push(eid);
            }
        }
        if unique.is_empty() {
            return Ok(());
        }

        // Pass 1: pin already-resident experts and collect missing ones.
        let mut missing: Vec<usize> = Vec::new();
        for &eid in &unique {
            if self.lru.pin_if_resident((layer_idx, eid)).is_some() {
                self.hits = self.hits.saturating_add(1);
            } else {
                missing.push(eid);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }

        // Verify enough unpinned slots exist before evicting any occupant or touching DMA.
        if missing.len() > self.lru.unpinned_count() {
            let first_eid = missing[0];
            self.unpin_layer();
            return Err(ExtRuntimeError::Validation(format!(
                "layer {layer_idx}: cannot load expert {first_eid}; all {} pool slots are pinned by the running layer",
                self.lru.capacity()
            )));
        }

        if self.has_device {
            // Fetch and validate all missing payloads before evicting any slot.
            let mut fetched: Vec<(usize, HostExpertPayload<'a>)> =
                Vec::with_capacity(missing.len());
            for &eid in &missing {
                let payload = match fetch_host(eid) {
                    Ok(p) => p,
                    Err(e) => {
                        self.unpin_layer();
                        return Err(e);
                    }
                };
                if let Err(e) = self.validate_payload(layer_idx, eid, &payload) {
                    self.unpin_layer();
                    return Err(e);
                }
                fetched.push((eid, payload));
            }

            // Pass 2: reserve/evict and pin all slots for the layer's missing experts together.
            let mut assigned: Vec<(usize, usize, HostExpertPayload<'a>)> =
                Vec::with_capacity(fetched.len());
            let mut commit_order: Vec<(usize, usize)> = Vec::with_capacity(fetched.len());
            for (eid, payload) in fetched {
                let Some((slot_idx, _)) = self.lru.reserve_for_miss() else {
                    self.unpin_layer();
                    return Err(ExtRuntimeError::Validation(format!(
                        "layer {layer_idx}: cannot load expert {eid}; all {} pool slots are pinned by the running layer",
                        self.lru.capacity()
                    )));
                };
                assigned.push((slot_idx, eid, payload));
                commit_order.push((slot_idx, eid));
            }

            // Sort by slot index so contiguous runs coalesce into one DMA call per bank.
            assigned.sort_unstable_by_key(|&(slot_idx, _, _)| slot_idx);
            let keep = self.keep.clone();
            let t0 = Instant::now();
            let outcome =
                catch_staged_dma(|_| keep.keep_dma_buffers(), || self.upload_batch(&assigned));
            match outcome {
                Ok(Ok(copied_bytes)) => {
                    let copy_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    for (slot_idx, eid) in commit_order {
                        self.lru.commit_miss(slot_idx, (layer_idx, eid));
                    }
                    self.misses = self.misses.saturating_add(missing.len() as u64);
                    self.bytes_streamed = self.bytes_streamed.saturating_add(copied_bytes);
                    self.copy_ns = self.copy_ns.saturating_add(copy_ns);
                }
                Ok(Err(err)) => {
                    self.unpin_layer();
                    if let Some(arena) = io.as_deref_mut() {
                        arena.mark_aborted(format!(
                            "expert stream DMA for layer {layer_idx} failed: {err}"
                        ));
                    }
                    return Err(err);
                }
                Err(panic_payload) => {
                    self.unpin_layer();
                    if let Some(arena) = io {
                        arena.mark_aborted(format!(
                            "expert stream DMA for layer {layer_idx} panicked"
                        ));
                    }
                    std::panic::resume_unwind(panic_payload);
                }
            }
        } else {
            for eid in missing {
                let Some((slot_idx, _)) = self.lru.reserve_for_miss() else {
                    self.unpin_layer();
                    return Err(ExtRuntimeError::Validation(format!(
                        "layer {layer_idx}: cannot load expert {eid}; all {} pool slots are pinned by the running layer",
                        self.lru.capacity()
                    )));
                };
                self.lru.commit_miss(slot_idx, (layer_idx, eid));
                self.misses = self.misses.saturating_add(1);
            }
        }

        Ok(())
    }

    /// Release all per-layer pins once the running layer's dispatches have finished.
    pub(crate) fn unpin_layer(&mut self) {
        self.lru.unpin_all();
    }

    pub(crate) fn snapshot(&self) -> ExpertStreamSnapshot {
        ExpertStreamSnapshot {
            hits: self.hits,
            misses: self.misses,
            bytes_streamed: self.bytes_streamed,
            copy_ns: self.copy_ns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plain O(N) reference LRU model used to cross-check [`IntrusiveLru`].
    struct ReferenceLru {
        occupants: Vec<Option<(usize, usize)>>,
        pinned: Vec<bool>,
        last_used: Vec<i64>,
        next_free: usize,
        prefill_rank: i64,
        tick: i64,
    }

    impl ReferenceLru {
        fn new(capacity: usize) -> Self {
            Self {
                occupants: vec![None; capacity],
                pinned: vec![false; capacity],
                last_used: vec![i64::MIN; capacity],
                next_free: 0usize,
                prefill_rank: 0i64,
                tick: 0i64,
            }
        }

        fn prefill(&mut self, key: (usize, usize)) -> Option<usize> {
            if self.next_free >= self.occupants.len() || self.occupants.contains(&Some(key)) {
                return None;
            }
            let slot = self.next_free;
            self.next_free += 1usize;
            self.prefill_rank -= 1i64;
            self.occupants[slot] = Some(key);
            // Strictly older than any runtime tick (>= 1), with earlier prefilled keys newer than
            // later prefilled keys so tail eviction starts from the highest expert index.
            self.last_used[slot] = self.prefill_rank;
            Some(slot)
        }

        fn access_layer(
            &mut self,
            layer: usize,
            experts: &[usize],
        ) -> (Vec<bool>, Vec<Option<(usize, usize)>>) {
            let mut hits = Vec::with_capacity(experts.len());
            let mut victims = Vec::new();
            let mut missing = Vec::new();
            for &eid in experts {
                let key = (layer, eid);
                if let Some(slot) = self.occupants.iter().position(|o| *o == Some(key)) {
                    self.tick += 1i64;
                    self.last_used[slot] = self.tick;
                    self.pinned[slot] = true;
                    hits.push(true);
                } else {
                    hits.push(false);
                    missing.push(eid);
                }
            }
            for eid in missing {
                let (slot, victim) = if self.next_free < self.occupants.len() {
                    let s = self.next_free;
                    self.next_free += 1usize;
                    (s, None)
                } else {
                    let s = (0usize..self.occupants.len())
                        .filter(|&i| !self.pinned[i])
                        .min_by_key(|&i| self.last_used[i])
                        .expect("at least one unpinned slot");
                    (s, self.occupants[s])
                };
                self.tick += 1i64;
                self.occupants[slot] = Some((layer, eid));
                self.last_used[slot] = self.tick;
                self.pinned[slot] = true;
                victims.push(victim);
            }
            self.pinned.fill(false);
            (hits, victims)
        }
    }

    #[test]
    fn intrusive_lru_matches_reference_model_with_prefill_and_pinning() {
        let layers = 8usize;
        let experts_per_layer = 16usize;
        let capacity = 40usize;
        let top_k = 4usize;

        let mut fast = IntrusiveLru::new(capacity);
        let mut ref_lru = ReferenceLru::new(capacity);

        // Prefill in fixed order: expert 0 of all layers, then expert 1, ...
        let mut prefilled = 0usize;
        'prefill: for eid in 0usize..experts_per_layer {
            for layer in 0usize..layers {
                let key = (layer, eid);
                let fast_slot = fast.reserve_prefill_slot().unwrap();
                fast.commit_prefill(fast_slot, key);
                let ref_slot = ref_lru.prefill(key).unwrap();
                assert_eq!(fast_slot, ref_slot);
                prefilled += 1usize;
                if prefilled == capacity {
                    break 'prefill;
                }
            }
        }
        assert_eq!(prefilled, capacity);

        let mut rng = 0x5eed_cafe_1234_5678u64;
        let mut next_u64 = || {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005u64)
                .wrapping_add(1_442_695_040_888_963_407u64);
            rng
        };

        let mut total_hits = 0usize;
        let mut total_misses = 0usize;
        for step in 0usize..2_000usize {
            let layer = (next_u64() >> 32) as usize % layers;
            let mut picked = Vec::with_capacity(top_k);
            while picked.len() < top_k {
                let eid = (next_u64() >> 32) as usize % experts_per_layer;
                if !picked.contains(&eid) {
                    picked.push(eid);
                }
            }

            let mut fast_hits = Vec::with_capacity(top_k);
            let mut fast_missing = Vec::new();
            for &eid in &picked {
                if fast.pin_if_resident((layer, eid)).is_some() {
                    fast_hits.push(true);
                    total_hits += 1usize;
                } else {
                    fast_hits.push(false);
                    fast_missing.push(eid);
                    total_misses += 1usize;
                }
            }
            let mut fast_victims = Vec::with_capacity(fast_missing.len());
            let mut reserved = Vec::with_capacity(fast_missing.len());
            for eid in fast_missing {
                let (slot, victim) = fast.reserve_for_miss().unwrap();
                // An expert of the running layer must never be evicted while pinned.
                if let Some((vl, ve)) = victim {
                    assert!(
                        !(vl == layer && picked.contains(&ve)),
                        "step {step}: evicted running-layer expert ({vl}, {ve})"
                    );
                }
                fast_victims.push(victim);
                reserved.push((slot, eid));
            }
            for (slot, eid) in reserved {
                fast.commit_miss(slot, (layer, eid));
            }
            fast.unpin_all();

            let (ref_hits, ref_victims) = ref_lru.access_layer(layer, &picked);
            assert_eq!(fast_hits, ref_hits, "step {step}: hit/miss mismatch");
            assert_eq!(fast_victims, ref_victims, "step {step}: victim mismatch");
        }
        assert!(total_hits > 0usize && total_misses > 0usize);
    }

    #[test]
    fn intrusive_lru_prefill_counts_as_older_than_later_uses() {
        let mut lru = IntrusiveLru::new(3usize);
        for (i, key) in [(0usize, 0usize), (1usize, 0usize), (0usize, 1usize)]
            .into_iter()
            .enumerate()
        {
            let slot = lru.reserve_prefill_slot().unwrap();
            assert_eq!(slot, i);
            lru.commit_prefill(slot, key);
        }
        // Touch the last-prefilled entry `(0, 1)`; it must now outlive `(1, 0)` and `(0, 0)`.
        assert_eq!(lru.pin_if_resident((0usize, 1usize)), Some(2usize));
        lru.unpin_all();

        let (s1, v1) = lru.reserve_for_miss().unwrap();
        assert_eq!(v1, Some((1usize, 0usize)));
        lru.commit_miss(s1, (2usize, 0usize));
        lru.unpin_all();

        let (s2, v2) = lru.reserve_for_miss().unwrap();
        assert_eq!(v2, Some((0usize, 0usize)));
        lru.commit_miss(s2, (2usize, 1usize));
        lru.unpin_all();

        // Only after all untouched prefilled entries are gone is `(0, 1)` evicted.
        let (_, v3) = lru.reserve_for_miss().unwrap();
        assert_eq!(v3, Some((0usize, 1usize)));
        lru.unpin_all();
    }
}
