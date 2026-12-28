// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Run two complete prompt chunks layer by layer, sharing the resident graph weights.

use crate::prefill::PrefillSession;
use crate::{Error, Result};
use dx_rt::{Arena, DType, ExecTiming, Model, PackedMember, PathSwitch, Response, Session, packed_pair_commands};
use dx_uapi::PAGE;
use std::collections::BTreeSet;
use std::path::PathBuf;

pub(super) const SWITCH: &str = "DX_PIPELINE_PREFILL";

pub(super) fn requested() -> PathSwitch {
    PathSwitch::read(SWITCH)
}

/// Prompt information available before the decoder opens a device.
#[derive(Clone, Copy, Debug, Default)]
pub enum PrefillInvocation {
    /// A library caller whose prompt is not available at load time.
    #[default]
    Dynamic,
    /// Text prompts which can use FP32 KV and whole-chunk generation.
    Text { shortest: usize, longest: usize },
    /// An invocation which needs the ordinary prompt path.
    Serial(&'static str),
}

impl PrefillInvocation {
    pub(super) fn serial_reason(self, rows: usize) -> Option<&'static str> {
        match self {
            Self::Serial(reason) => Some(reason),
            Self::Text { longest, .. } if longest < 2 * rows => Some("prompt_too_short"),
            _ => None,
        }
    }

    pub(super) fn has_short_prompt(self, rows: usize) -> bool {
        matches!(self, Self::Text { shortest, .. } if shortest < 2 * rows)
    }
}

pub(super) enum PairPreparation {
    Ready(PreparedLanes),
    Serial(&'static str),
}

#[derive(Debug)]
struct InputSlice {
    original: usize,
    widened: usize,
    bytes: usize,
}

#[derive(Debug)]
struct Projection {
    model: Model,
    members: Option<[PackedMember; 2]>,
    scatter: Vec<InputSlice>,
}

impl Projection {
    fn copy_lane(&self, staging: &[u8], lane: usize, output: &mut [u8]) {
        if self.scatter.is_empty() {
            let bytes = output.len();
            output.copy_from_slice(&staging[lane * bytes..][..bytes]);
        } else {
            output.fill(0);
            for slice in &self.scatter {
                let src = slice.widened + lane * slice.bytes;
                output[slice.original..][..slice.bytes].copy_from_slice(&staging[src..][..slice.bytes]);
            }
        }
    }

    fn dma(&self, session: &Session) -> Option<&'static str> {
        self.members?;
        session.packed_arena_dma(self.model.input_bytes, self.model.output_bytes)
    }
}

#[derive(Debug)]
pub(super) struct PrefillLanes {
    first: usize,
    projections: Vec<Projection>,
}

pub(super) struct PreparedLanes {
    pub(super) lanes: PrefillLanes,
    pub(super) arena: Arena,
    pub(super) pairs: Vec<(u32, u32)>,
}

#[derive(Default)]
pub(super) struct LaneScratch {
    input: Vec<u8>,
    output: Vec<u8>,
}

fn widen(model: &Model, rows: usize) -> Result<(Model, Vec<InputSlice>)> {
    let bad = || Error::invalid("paired prefill requires FP32 row tensors and aligned projection I/O");
    let mut wide = model.clone();
    wide.input_bytes = model.input_bytes.checked_mul(2).ok_or_else(bad)?;
    wide.output_bytes = model.output_bytes.checked_mul(2).ok_or_else(bad)?;
    wide.output_arena = model.output_arena.checked_mul(2).ok_or_else(bad)?;
    let [out] = wide.outputs.as_mut_slice() else {
        return Err(bad());
    };
    let valid = |t: &dxnn::Tensor, bytes| {
        t.dtype == DType::F32
            && t.batch == 1
            && t.rows == rows
            && t.channels.checked_mul(4).is_some_and(|b| b <= t.stride)
            && t.stride.checked_mul(rows) == Some(t.bytes as usize)
            && t.offset.checked_add(t.bytes).is_some_and(|end| end <= bytes)
    };
    if !valid(out, model.output_bytes)
        || out.offset != 0
        || out.bytes != model.output_bytes
        || model.output_bytes == 0
        || !model.output_bytes.is_multiple_of(64)
        || model.output_bytes > model.output_arena
        || model.inputs.is_empty()
        || model.input_bytes == 0
        || !model.input_bytes.is_multiple_of(64)
        || !model.inputs.iter().all(|t| valid(t, model.input_bytes))
    {
        return Err(bad());
    }
    out.rows *= 2;
    out.bytes *= 2;
    let direct = matches!(&model.inputs[..], [t] if t.offset == 0 && t.bytes == model.input_bytes);
    let mut scatter = Vec::new();
    for t in &mut wide.inputs {
        let (original, bytes) = (t.offset as usize, t.bytes as usize);
        t.rows *= 2;
        t.bytes *= 2;
        t.offset *= 2;
        if !direct {
            scatter.push(InputSlice { original, widened: t.offset as usize, bytes });
        }
    }
    Ok((wide, scatter))
}

impl PrefillLanes {
    pub(super) fn prepare(
        first: usize,
        rows: usize,
        paths: &[PathBuf],
        models: &[Model],
        device_budget: u64,
    ) -> Result<PairPreparation> {
        if paths.len() != models.len() {
            return Err(Error::invalid("paired prefill graph inventory differs"));
        }
        let mut arena = Arena {
            bytes: models
                .iter()
                .map(|m| 2 * (u64::from(m.input_bytes) + u64::from(m.output_arena)))
                .max()
                .ok_or_else(|| Error::invalid("empty paired prefill bank"))?
                .next_multiple_of(PAGE),
            ..Arena::default()
        };
        let mut projections = Vec::with_capacity(models.len());
        let mut pairs = BTreeSet::new();
        let mut budget_limited = false;
        for (i, (path, m)) in paths.iter().zip(models).enumerate() {
            let Ok((model, scatter)) = widen(m, rows) else {
                return Ok(PairPreparation::Serial("projection_layout"));
            };
            if (arena.bytes + 2 * u64::from(m.rmap.size)).next_multiple_of(PAGE) > device_budget {
                budget_limited = true;
                projections.push(Projection { model, members: None, scatter });
                continue;
            }
            let mut file = dxnn::Container::open(path)?;
            if dxnn::parse(&mut file)? != *m {
                return Err(Error::runtime(format!("prefill graph layout changed: {}", path.display())));
            }
            let mut code = vec![0; m.rmap.size as usize];
            file.read(m.rmap, &mut code)?;
            let Ok(lists) = packed_pair_commands(&code, m) else {
                projections.push(Projection { model, members: None, scatter });
                continue;
            };
            let members = lists.map(|list| {
                let cmds = arena.bytes;
                arena.bytes += list.len() as u64;
                arena.tables.push((cmds, list));
                PackedMember { graph: first + i, row: None, cmds }
            });
            pairs.insert((model.input_bytes, model.output_bytes));
            projections.push(Projection { model, members: Some(members), scatter });
        }
        arena.bytes = arena.bytes.next_multiple_of(PAGE);
        if pairs.is_empty() {
            return Ok(PairPreparation::Serial(if budget_limited { "device_memory" } else { "command_checks" }));
        }
        Ok(PairPreparation::Ready(PreparedLanes {
            lanes: Self { first, projections },
            arena,
            pairs: pairs.into_iter().collect(),
        }))
    }

    pub(super) fn ready_pairs(&self, session: &Session) -> usize {
        self.projections.iter().filter(|projection| projection.dma(session).is_some()).count()
    }

    fn projection(&self, graph: usize) -> Result<&Projection> {
        graph
            .checked_sub(self.first)
            .and_then(|i| self.projections.get(i))
            .ok_or_else(|| Error::range("paired prefill projection out of range"))
    }
}

pub(super) struct LaneSession<'a> {
    pub(super) session: &'a mut Session,
    pub(super) lanes: &'a PrefillLanes,
    pub(super) scratch: &'a mut LaneScratch,
    pub(super) trace: bool,
    pub(super) serial_timing: Option<ExecTiming>,
}

impl PrefillSession for LaneSession<'_> {
    fn model(&self, graph: usize) -> Result<&Model> {
        Ok(&self.lanes.projection(graph)?.model)
    }

    fn run_raw_with<R>(
        &mut self,
        graph: usize,
        fill: impl FnOnce(&Model, &mut [u8]) -> Result<()>,
        read: impl FnOnce(&Model, &[u8]) -> Result<R>,
    ) -> Result<(Response, R)> {
        let projection = self.lanes.projection(graph)?;
        let model = &projection.model;
        let scratch = &mut self.scratch;
        let dma = projection.dma(self.session);
        self.serial_timing = None;
        let (us, out) = if let Some((members, _)) = projection.members.zip(dma) {
            self.session.arena_packed_with(
                0,
                &members,
                model.input_bytes as usize,
                |buf| {
                    if projection.scatter.is_empty() {
                        return fill(model, buf);
                    }
                    // Split inputs are packed tensor by tensor. The lists read lane by lane.
                    scratch.input.resize(buf.len(), 0);
                    fill(model, &mut scratch.input)?;
                    let stride = buf.len() / 2;
                    for (lane, dst) in buf.chunks_exact_mut(stride).enumerate() {
                        projection.copy_lane(&scratch.input, lane, dst);
                    }
                    Ok(())
                },
                |buf| read(model, buf),
            )?
        } else {
            scratch.input.resize(model.input_bytes as usize, 0);
            fill(model, &mut scratch.input)?;
            scratch.output.resize(model.output_bytes as usize, 0);
            let mut us = 0;
            let mut timings = Vec::new();
            let stride = scratch.output.len() / 2;
            for (lane, dst) in scratch.output.chunks_exact_mut(stride).enumerate() {
                let (response, ()) = self.session.run_raw_with(
                    graph,
                    |_, buf| {
                        projection.copy_lane(&scratch.input, lane, buf);
                        Ok(())
                    },
                    |_, bytes| {
                        dst.copy_from_slice(bytes);
                        Ok(())
                    },
                )?;
                us += u64::from(response.inf_time);
                if let Some(single) = self.session.last_exec().and_then(ExecTiming::as_single) {
                    timings.push((graph, single));
                }
            }
            if timings.len() == 2 {
                self.serial_timing = Some(ExecTiming::SerialBatch(timings));
            }
            (us, read(model, &scratch.output)?)
        };
        if self.trace {
            let dma = dma.unwrap_or("serial");
            eprintln!(
                "prefill_pair graph={graph} members=2 dma={dma} input={} output={}",
                model.input_bytes, model.output_bytes
            );
        }
        Ok((Response { inf_time: u32::try_from(us).unwrap_or(u32::MAX), ..Response::default() }, out))
    }

    fn group_of(&self, _first: usize) -> Option<usize> {
        None
    }

    fn run_group_with<R>(
        &mut self,
        _group: usize,
        _fill: impl FnOnce(&Model, &mut [u8]) -> Result<()>,
        _read: impl FnOnce(&[&Model], &[u8], &[usize]) -> Result<R>,
    ) -> Result<(u64, R)> {
        Err(Error::invalid("paired prefill requires whole projections"))
    }

    fn last_exec(&self) -> Option<&ExecTiming> {
        self.serial_timing.as_ref().or_else(|| self.session.last_exec())
    }
}
