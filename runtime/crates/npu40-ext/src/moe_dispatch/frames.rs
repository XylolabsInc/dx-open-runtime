// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Expert programs that stay in card memory.
//!
//! A group's programs run from its frames. Frame 0 is the instruction slot every group has. Once
//! the whole model is placed, [`MoeLayerDispatch::place_programs`] turns the card memory that is
//! left into more frames. Batch slots also provide frames during decode. A fixed expert has one
//! decode frame and can skip its upload while that frame still holds its program. In prompt
//! blocks, experts assigned to batch slots use frame 0 instead.
//!
//! The weights of a streamed expert move, so it has no program of its own. All streamed experts of
//! a group run from frame 0, which is reserved for them during decode once there are more frames.

use super::*;

/// Start alignment of a program in a group's extra frames.
const FRAME_ALIGN: u64 = 4096;
/// Allocation unit of [`BankAllocator`].
const ALLOC_UNIT: u64 = 65_536;

/// `NPU40_MOE_PROGRAM_MIB`: the most card memory, in MiB, for expert programs beyond the one per
/// group that every model needs. `0` (or `off`/`false`/`no`) keeps none, and so does a value that is
/// not a whole number; unset uses what is left.
pub(super) fn program_limit_from(raw: Option<&str>) -> Option<u64> {
    let v = raw.map(str::trim).filter(|v| !v.is_empty())?;
    if matches!(v.to_ascii_lowercase().as_str(), "off" | "false" | "no") {
        return Some(0);
    }
    match v.parse::<u32>() {
        Ok(mib) => Some(u64::from(mib) << 20),
        Err(_) => {
            eprintln!(
                "npu40-ext: NPU40_MOE_PROGRAM_MIB={v:?} is not a whole number of MiB; using 0 (none kept)"
            );
            Some(0)
        }
    }
}

fn program_limit() -> Option<u64> {
    #[cfg(test)]
    if let Some(forced) = tests::forced_program_limit() {
        return forced;
    }
    program_limit_from(std::env::var("NPU40_MOE_PROGRAM_MIB").ok().as_deref())
}

/// The places of one group's programs in card memory.
pub(super) struct ProgramFrames {
    /// Dedicated frames starting at frame 1, `stride` bytes apart.
    extra: Option<DdrAllocation>,
    stride: u64,
    /// Frames after the dedicated ones, backed by the batch slots.
    lent: [std::ops::Range<usize>; BATCH_WIDTHS.len()],
    /// The complete program each frame holds.
    holders: Vec<Option<ResidentProgram>>,
    /// The group has streamed experts, which use frame 0.
    streamed: bool,
}

impl ProgramFrames {
    /// Frame 0 only.
    pub(super) fn new(streamed: bool) -> Self {
        Self {
            extra: None,
            stride: 0,
            lent: [0..0, 0..0],
            holders: vec![None],
            streamed,
        }
    }

    fn with_frames(
        &self,
        extra: Option<DdrAllocation>,
        stride: u64,
        count: usize,
        lent: [usize; BATCH_WIDTHS.len()],
    ) -> Self {
        let mut end = 1 + count;
        let lent = lent.map(|count| {
            let start = end;
            end += count;
            start..end
        });
        Self {
            extra,
            stride,
            lent,
            holders: vec![None; end],
            streamed: self.streamed,
        }
    }

    /// The frame `program` runs from.
    pub(super) fn of(&self, program: ResidentProgram) -> usize {
        match program {
            ResidentProgram::Fixed(slot) => {
                Self::fixed_frame(slot, self.holders.len(), self.streamed)
            }
            ResidentProgram::Pool(_) => 0,
        }
    }

    fn fixed_frame(slot: usize, frames: usize, streamed: bool) -> usize {
        let first = usize::from(streamed && frames > 1);
        first + slot % (frames - first)
    }

    pub(super) fn holds(&self, frame: usize, program: ResidentProgram) -> bool {
        self.holders[frame] == Some(program)
    }

    /// Mark `frame` empty. Returns whether it held a program. Its memory may be overwritten only
    /// while no dispatch is unconfirmed ([`SharedIoArena::ensure_usable`]).
    pub(super) fn clear(&mut self, frame: usize) -> bool {
        self.holders[frame].take().is_some()
    }

    /// `frame` holds `program`, which has just run.
    pub(super) fn fill(&mut self, frame: usize, program: ResidentProgram) {
        self.holders[frame] = Some(program);
    }

    pub(super) fn batch_index(&self, frame: usize) -> Option<usize> {
        self.lent.iter().position(|range| range.contains(&frame))
    }

    pub(super) fn batch_frames(&self, idx: usize) -> std::ops::Range<usize> {
        self.lent[idx].clone()
    }

    /// Allocation and byte offset of `frame`. `slot` is the group's instruction slot.
    pub(super) fn place<'a>(
        &'a self,
        slot: Option<&'a DdrAllocation>,
        batches: &'a [Option<ExpertBatchSlot>; BATCH_WIDTHS.len()],
        frame: usize,
    ) -> Option<(&'a DdrAllocation, u64)> {
        if let Some(idx) = self.batch_index(frame) {
            let inst = batches[idx].as_ref()?.inst.as_ref()?;
            return Some((inst, (frame - self.lent[idx].start) as u64 * self.stride));
        }
        match frame.checked_sub(1) {
            None => slot.map(|s| (s, 0)),
            Some(i) => self.extra.as_ref().map(|e| (e, i as u64 * self.stride)),
        }
    }

    #[cfg(test)]
    pub(super) fn holders(&self) -> &[Option<ResidentProgram>] {
        &self.holders
    }
}

/// Room a group's programs could use beyond frame 0.
pub(super) struct FrameWish {
    /// Experts of the group whose weights stay on the card.
    pub(super) experts: usize,
    /// More frames until each of them has one.
    pub(super) frames: u64,
    pub(super) stride: u64,
    lent: [usize; BATCH_WIDTHS.len()],
}

impl FrameWish {
    fn dedicated(&self) -> u64 {
        self.frames
            .saturating_sub(self.lent.iter().sum::<usize>() as u64)
    }

    fn bytes(&self) -> u64 {
        self.dedicated() * self.stride
    }
}

impl MoeExpertGroup {
    /// `None` if the group has to stay on frame 0: its template writes to its own instructions,
    /// keeps none in card memory, has no expert to add a frame for, is too large for a cached
    /// image, or is not proven to store only inside its output.
    pub(super) fn frame_wish(&self) -> Option<FrameWish> {
        let ExpertStore::Device(store) = &self.store else {
            return None;
        };
        let slot = store.slabs.inst.as_ref()?;
        let experts = store.fixed_map.as_ref().map_or(self.max_w_l2.len(), |map| {
            map.iter().filter(|slot| slot.is_some()).count()
        });
        let frames = experts - usize::from(!store.frames.streamed && experts > 0);
        if !store.slot_read_only
            || store.program.is_none()
            || frames == 0
            || store.prove_stores(&self.tmpl, 0, slot.phy_addr()).is_err()
        {
            return None;
        }
        let stride = self.tmpl.inst_bytes.next_multiple_of(FRAME_ALIGN);
        let lent = std::array::from_fn(|idx| {
            store.batched[idx]
                .as_ref()
                .and_then(|batch| batch.inst.as_ref())
                .map_or(0, |inst| (inst.byte_size() / stride) as usize)
        });
        Some(FrameWish {
            experts,
            frames: frames as u64,
            stride,
            lent,
        })
    }

    /// Place the borrowed frames and allocate at most `share` bytes for dedicated frames.
    /// Returns the newly allocated bytes.
    pub(super) fn add_frames(
        &mut self,
        wish: &FrameWish,
        share: u64,
        dev: &Arc<dyn Npu40Device>,
        alloc: &mut BankAllocator,
    ) -> Result<u64> {
        let ExpertStore::Device(store) = &mut self.store else {
            return Ok(0);
        };
        let Some(slot) = store.slabs.inst.as_ref().map(DdrAllocation::phy_addr) else {
            return Ok(0);
        };
        let bank = (0..alloc.num_banks())
            .rev()
            .max_by_key(|&b| alloc.room(b))
            .expect("an allocator has a bank");
        let share = share.min(alloc.room(bank)) / ALLOC_UNIT * ALLOC_UNIT;
        let count = wish.dedicated().min(share / wish.stride);
        let extra = (count != 0)
            .then(|| alloc.alloc_spare(dev, bank, count * wish.stride))
            .flatten();
        let count = extra.as_ref().map_or(0, |_| count as usize);
        let lending = wish.lent.iter().any(|&n| n != 0);
        if count == 0 && !lending {
            return Ok(0);
        }
        let frames = store
            .frames
            .with_frames(extra, wish.stride, count, wish.lent);
        let bases: Vec<u64> = (0..wish.experts)
            .map(|expert| {
                let frame = frames.of(ResidentProgram::Fixed(expert));
                let (inst, offset) = frames
                    .place(store.slabs.inst.as_ref(), &store.batched, frame)
                    .expect("placed expert frame");
                inst.phy_addr() + offset
            })
            .collect();
        let proven = bases.iter().enumerate().all(|(expert, &base)| {
            let frame = frames.of(ResidentProgram::Fixed(expert));
            store.prove_stores(&self.tmpl, expert, base).is_ok()
                && (frames.batch_index(frame).is_none()
                    || store.prove_stores(&self.tmpl, expert, slot).is_ok())
        });
        let moved = match &mut store.program {
            Some(program) if proven => {
                program.move_to(&self.tmpl, &store.slabs, &bases, store.io_phy, alloc)
            }
            _ => Ok(false),
        };
        if !matches!(moved, Ok(true)) {
            if let Some(extra) = frames.extra {
                alloc.give_back(bank, extra);
            }
            return if lending { Ok(0) } else { moved.map(|_| 0) };
        }
        let bytes = frames.extra.as_ref().map_or(0, DdrAllocation::byte_size);
        store.frames = frames;
        Ok(bytes)
    }
}

impl DeviceExperts {
    /// Prove that `expert`'s program with its instructions at `inst_base` stores only inside the
    /// output.
    pub(super) fn prove_stores(
        &self,
        tmpl: &ExpertTemplate,
        expert: usize,
        inst_base: u64,
    ) -> std::result::Result<(), String> {
        let redirects = self.slabs.redirects(tmpl, expert, inst_base, self.io_phy);
        tmpl.prove_input_reuse(&redirects, self.io_phy.1)
    }
}

impl MoeLayerDispatch {
    /// Keep as many expert programs in card memory as fit beside the model. Call it after
    /// everything else of the model is placed: it takes only what the allocator has left, and that
    /// never includes the last 16 MiB of a bank.
    ///
    /// Split spare memory in proportion to each group's demand after counting borrowed frames.
    /// A group keeps frame 0 if it cannot prove its proposed frame addresses.
    pub(crate) fn place_programs<'a>(
        layers: impl Iterator<Item = &'a mut Self>,
        dev: Option<&Arc<dyn Npu40Device>>,
        alloc: &mut BankAllocator,
        verbose: bool,
    ) -> Result<()> {
        let limit = program_limit();
        let (Some(dev), false) = (dev, limit == Some(0)) else {
            return Ok(());
        };
        let groups =
            layers.flat_map(|l| l.up_bank.groups.iter_mut().chain(&mut l.down_bank.groups));
        let (kept, experts, bytes) = Self::share_out(groups, limit, dev, alloc)?;
        if verbose && experts != 0 {
            eprintln!(
                "  [pack-llm] MoE programs: card memory keeps {kept} of {experts}, {:.2} MiB beside one per group",
                bytes as f64 / (1024.0 * 1024.0)
            );
        }
        Ok(())
    }

    /// Give `groups` frames in at most `limit` bytes. Returns the programs that fit in card memory,
    /// the experts that have one of their own, and the bytes taken.
    pub(super) fn share_out<'a>(
        groups: impl Iterator<Item = &'a mut MoeExpertGroup>,
        limit: Option<u64>,
        dev: &Arc<dyn Npu40Device>,
        alloc: &mut BankAllocator,
    ) -> Result<(usize, usize, u64)> {
        let mut groups: Vec<_> = groups
            .filter_map(|g| {
                let mut wish = g.frame_wish()?;
                if limit == Some(0) {
                    wish.lent.fill(0);
                }
                Some((g, wish))
            })
            .collect();
        let mut room = (0..alloc.num_banks())
            .map(|b| alloc.room(b))
            .sum::<u64>()
            .min(limit.unwrap_or(u64::MAX));
        let mut wanted: u64 = groups.iter().map(|(_, wish)| wish.bytes()).sum();
        let (mut kept, mut experts, mut taken) = (0, 0, 0);
        for (group, wish) in &mut groups {
            let part = (u128::from(room) * u128::from(wish.bytes()))
                .checked_div(u128::from(wanted))
                .unwrap_or(0);
            let share = u64::try_from(part).unwrap_or(u64::MAX).min(room);
            let bytes = group.add_frames(wish, share, dev, alloc)?;
            room -= bytes;
            wanted -= wish.bytes();
            taken += bytes;
            experts += wish.experts;
            if let ExpertStore::Device(store) = &group.store {
                let frames = store.frames.holders.len();
                // Frame 0 may belong to the streamed experts.
                let own = frames - usize::from(store.frames.streamed && frames > 1);
                kept += own.min(wish.experts);
            }
        }
        Ok((kept, experts, taken))
    }
}
