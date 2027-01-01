// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Device-only operations over the v1 per-layer KV slab shared with TTS.

use super::{GUARD, PAGE, bytes, check};
use crate::{Result, resident::LIMIT};
use dx_rt::{ArenaCall, DType, Model, Session, SessionPlan, Submission};

pub(crate) const QWEN3_VL_MAX_CAPACITY: usize = 6144;

#[derive(Clone, Copy, Debug)]
pub struct Slab {
    pub width: usize,
    pub capacity: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub residual: usize,
    pub packed: bool,
}

impl Slab {
    fn check(self) -> Result<()> {
        let max_capacity =
            if (self.width, self.heads, self.kv_heads, self.residual, self.packed) == (128, 16, 8, 2048, false) {
                QWEN3_VL_MAX_CAPACITY
            } else {
                2048
            };
        check(
            matches!(self.width, 64 | 128)
                && (64..=max_capacity).contains(&self.capacity)
                && self.capacity.is_multiple_of(64)
                && (1..=32).contains(&self.heads)
                && self.kv_heads > 0
                && self.heads.is_multiple_of(self.kv_heads)
                && self.residual <= 4096
                && self.residual.is_multiple_of(64),
            "invalid shared attention geometry",
        )
    }

    pub(crate) fn input_name(self) -> String {
        let Self { width, capacity, heads, kv_heads, residual, packed } = self;
        let order = if packed { "position" } else { "head" };
        format!("kv_v1_d{width}_c{capacity}_h{heads}_g{kv_heads}_r{residual}_{order}")
    }

    fn q_words(self) -> usize {
        self.heads * self.width
    }

    pub fn header_words(self) -> usize {
        self.q_words() + 2 * self.kv_heads * self.width + self.residual
    }

    pub fn input_words(self) -> usize {
        self.header_words() + self.capacity + 2 * self.kv_heads * self.width * self.capacity
    }

    pub fn output_words(self) -> usize {
        self.q_words() + self.residual
    }

    fn append_words(self) -> usize {
        self.width * if self.packed { self.kv_heads } else { 1 }
    }

    fn cache_row(self, head: usize, plane: usize, pos: usize) -> usize {
        self.header_words()
            + self.capacity
            + self.width
                * if self.packed {
                    (plane * self.capacity + pos) * self.kv_heads
                } else {
                    (2 * head + plane) * self.capacity + pos
                }
    }
}

/// Graph indices in the encompassing session. The moves take exactly the
/// header (without mask), one mask, one cache write and one context+residual.
#[derive(Clone, Copy, Debug)]
pub struct Graphs {
    pub attention: usize,
    pub header: usize,
    pub mask: usize,
    pub cache: usize,
    pub output: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Storage {
    /// Base of the slab, following its initial 256-byte guard.
    pub slab: u64,
    /// Start of the immutable [logical limit, physical capacity] FP32 causal table.
    pub masks: u64,
    /// Immutable zero row of the size of one cache move.
    pub zero: u64,
    pub bytes: u64,
    pub limit: usize,
}

/// Absolute addresses of a row prepared by the preceding on-device projection
/// and rotary stages, and of an independently guarded destination.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub header: u64,
    pub output: u64,
}

/// One layer and one stream. A caller that owns several layers commits its
/// sequence position after all layers finish. Any submission failure fences
/// the underlying session.
#[derive(Debug)]
pub struct SharedAttention {
    shape: Slab,
    graphs: Graphs,
    storage: Storage,
    slab_end: u64,
    next: usize,
}

impl SharedAttention {
    /// Validate the full live slab and associated moves before loading a card.
    /// Use the same SessionPlan and arena size when loading the session. All
    /// calls suppress both host transfers and only require the control page.
    pub fn new(plan: &SessionPlan, shape: Slab, graphs: Graphs, storage: Storage) -> Result<Self> {
        shape.check()?;
        let Storage { slab, masks, zero, bytes: arena, limit } = storage;
        check(
            (1..=shape.capacity).contains(&limit)
                && slab >= bytes(GUARD)
                && arena.is_multiple_of(PAGE as u64)
                && arena <= u64::from(u32::MAX),
            "invalid shared attention storage",
        )?;
        let model =
            |graph| plan.models().get(graph).ok_or_else(|| crate::Error::invalid("missing shared attention graph"));
        let attention: &Model = model(graphs.attention)?;
        let row = |t: &dx_rt::Tensor, n: usize| {
            t.dtype == DType::F32
                && t.shape == [1, n as u32]
                && t.offset == 0
                && t.bytes as u64 == bytes(n)
                && !t.transpose
        };
        check(
            attention.inputs.len() == 1
                && attention.inputs[0].name == shape.input_name()
                && row(&attention.inputs[0], shape.input_words())
                && attention.input_bytes as u64 == bytes(shape.input_words())
                && attention.outputs.len() == 1
                && row(&attention.outputs[0], shape.output_words())
                && attention.output_bytes as u64 == bytes(shape.output_words()),
            "graph does not match the shared attention v1 slab",
        )?;
        let read = ArenaCall { graph: graphs.attention, input: slab, row: None };
        read.validate(attention, arena)?;
        let slab_end = slab + u64::from(attention.input_bytes) + u64::from(attention.output_arena);
        let this = Self { shape, graphs, storage, slab_end, next: 0 };
        this.outside_slab(masks, bytes(limit * shape.capacity))?;
        this.outside_slab(zero, bytes(shape.append_words()))?;
        check(
            masks + bytes(limit * shape.capacity) <= zero || zero + bytes(shape.append_words()) <= masks,
            "shared attention tables overlap",
        )?;
        for (idx, width) in [
            (graphs.header, shape.header_words()),
            (graphs.mask, shape.capacity),
            (graphs.cache, shape.append_words()),
            (graphs.output, shape.output_words()),
        ] {
            let model = model(idx)?;
            check(
                model.input_bytes as u64 == bytes(GUARD)
                    && model.weight.size as u64 == bytes(width)
                    && model.output_bytes as u64 == bytes(width)
                    && model.output_arena as u64 == bytes(width)
                    && model.commands == 2,
                "shared attention move graph has an incorrect extent",
            )?;
        }
        let planned = plan.memory_for(Submission::Fast, &[], None)?.device_bytes();
        check(planned + arena <= LIMIT, "shared attention plan exceeds the device memory budget")?;
        Ok(this)
    }

    pub fn next(&self) -> usize {
        self.next
    }

    fn outside_slab(&self, at: u64, len: u64) -> Result<()> {
        check(
            at.is_multiple_of(64)
                && at.checked_add(len).is_some_and(|end| {
                    end <= self.storage.bytes && (end <= self.storage.slab - bytes(GUARD) || at >= self.slab_end)
                }),
            "shared attention range overlaps the slab or falls outside the arena",
        )
    }

    fn external_output(&self, at: u64, width: usize) -> Result<()> {
        let guard = at.checked_sub(bytes(GUARD)).ok_or_else(|| crate::Error::invalid("missing output guard"))?;
        self.outside_slab(guard, bytes(GUARD + width))?;
        let end = at + bytes(width);
        let Storage { masks, zero, limit, .. } = self.storage;
        check(
            (end <= masks || at >= masks + bytes(limit * self.shape.capacity))
                && (end <= zero || at >= zero + bytes(self.shape.append_words())),
            "shared attention output overlaps immutable tables",
        )
    }

    fn append_calls(&self, session: &Session, pos: usize, clear: bool, calls: &mut Vec<ArenaCall>) -> Result<()> {
        let s = self.shape;
        let heads = if s.packed { 1 } else { s.kv_heads };
        let slab = self.storage.slab;
        for head in 0..heads {
            for plane in 0..2 {
                let input = slab + bytes(s.q_words() + (plane * s.kv_heads + head) * s.width);
                let cache = slab + bytes(s.cache_row(head, plane, pos));
                self.move_row(session, self.graphs.cache, if clear { self.storage.zero } else { input }, cache, calls)?;
            }
        }
        Ok(())
    }

    fn move_row(&self, s: &Session, graph: usize, src: u64, dst: u64, calls: &mut Vec<ArenaCall>) -> Result<()> {
        calls.extend(ArenaCall::row_move(graph, s.model(graph)?, self.storage.bytes, src, dst, None)?);
        Ok(())
    }

    fn row_calls(
        &self,
        s: &Session,
        row: Row,
        mask: u64,
        append: Option<usize>,
        calls: &mut Vec<ArenaCall>,
    ) -> Result<()> {
        let slab = self.storage.slab;
        let shape = self.shape;
        self.outside_slab(row.header, bytes(shape.header_words()))?;
        self.outside_slab(mask, bytes(shape.capacity))?;
        self.external_output(row.output, shape.output_words())?;
        check(
            row.output + bytes(shape.output_words()) <= mask || row.output >= mask + bytes(shape.capacity),
            "attention output overlaps the visibility row",
        )?;
        self.move_row(s, self.graphs.header, row.header, slab, calls)?;
        self.move_row(s, self.graphs.mask, mask, slab + bytes(shape.header_words()), calls)?;
        if let Some(pos) = append {
            self.append_calls(s, pos, false, calls)?;
        }
        let attention = ArenaCall { graph: self.graphs.attention, input: slab, row: None };
        attention.validate(s.model(attention.graph)?, self.storage.bytes)?;
        calls.push(attention);
        self.move_row(s, self.graphs.output, slab + bytes(shape.input_words()), row.output, calls)
    }

    fn execute(&self, session: &mut Session, calls: Vec<ArenaCall>) -> Result<u64> {
        check(session.arena_bytes() == self.storage.bytes, "shared attention session arena size changed")?;
        calls.into_iter().try_fold(0, |total, call| Ok(total + u64::from(session.arena_call(call, None, None)?)))
    }

    /// Serialize a live prefill chunk or a one-row decode. Reserve disjoint
    /// input/output rows for the whole chunk. The table rows encode visibility
    /// through the corresponding appended position, inclusive.
    pub fn append(&mut self, s: &mut Session, start: usize, rows: &[Row]) -> Result<u64> {
        let end = start.checked_add(rows.len()).filter(|&end| end <= self.storage.limit);
        check(
            start == self.next && !rows.is_empty() && end.is_some(),
            "nonsequential or overflowing attention append",
        )?;
        let mut calls = Vec::new();
        let output_bytes = bytes(self.shape.output_words());
        let header_bytes = bytes(self.shape.header_words());
        for (i, &row) in rows.iter().enumerate() {
            let pos = start + i;
            let mask = self.storage.masks + bytes(pos * self.shape.capacity);
            self.row_calls(s, row, mask, Some(pos), &mut calls)?;
            for later in &rows[i + 1..] {
                let out_end = row.output + output_bytes;
                check(
                    later
                        .header
                        .checked_add(header_bytes)
                        .is_some_and(|end| end <= row.output || out_end <= later.header)
                        && later
                            .output
                            .checked_add(output_bytes)
                            .is_some_and(|end| end <= row.output || out_end <= later.output),
                    "attention prefill output overlaps a later row",
                )?;
            }
        }
        let time = self.execute(s, calls)?;
        self.next = start + rows.len();
        Ok(time)
    }

    /// Query the existing cache without appending. The caller selects an
    /// immutable visibility row for full, cross or StateLast attention.
    pub fn attend_frozen(&self, s: &mut Session, row: Row, mask: u64) -> Result<u64> {
        let mut calls = Vec::new();
        self.row_calls(s, row, mask, None, &mut calls)?;
        self.execute(s, calls)
    }

    /// Clear the rows written in this reset domain. All other cache rows
    /// start at finite zero when the arena is loaded.
    pub fn reset(&mut self, s: &mut Session) -> Result<u64> {
        let mut calls = Vec::new();
        for pos in 0..self.next {
            self.append_calls(s, pos, true, &mut calls)?;
        }
        let time = self.execute(s, calls)?;
        self.next = 0;
        Ok(time)
    }
}
