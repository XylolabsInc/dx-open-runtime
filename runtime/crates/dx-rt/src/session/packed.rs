// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Request groups whose outputs lie next to each other. A graph's OUTPUT region holds its output
//! first and scratch behind it, and the driver reads a group back in one copy from the first
//! member's output to the last one's, so plain groups copy every scratch area but the last. Here each member runs a copy
//! of its command list in which the scratch addresses are moved behind the outputs of all members.
//! A list can also read its input further into the group's input, so that members need not share one.

use super::{
    Device, DmaBuffer, Error, FastGraph, Model, PAGE, Result, align_page, chunks, group_extent, read_chunk, reopen,
};
use crate::PathSwitch;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Words of a command record; the last one that counts is the XOR of all before it.
const WORDS: usize = super::COMMAND_BYTES as usize / 4;
const CHECKSUM: usize = 237;

/// Where one member of a packed group lies, in bytes from the group's input or from its first output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    /// The member's own input inside the group's input.
    pub input: u64,
    pub output: u64,
    /// The member's scratch, behind every member's output.
    pub scratch: u64,
}

/// Bytes of `m`'s output up to the next 64-byte unit; its scratch starts there.
fn output_len(m: &Model) -> u64 {
    u64::from(m.output_bytes).next_multiple_of(64)
}

/// Upper bound on additional command storage for compacting a multirow group.
#[allow(dead_code)]
pub(crate) fn compact_group_bytes(models: &[&Model]) -> u64 {
    compact_group_bytes_for(models, true, false)
}

/// Upper bound on additional command storage for compacting a group, opting in multirow (prefill)
/// and single-row (decode) groups independently.
pub(crate) fn compact_group_bytes_for(models: &[&Model], compact_multirow: bool, compact_single_row: bool) -> u64 {
    let Some((_, prefix)) = models.split_last() else { return 0 };
    let is_multirow = models[0].outputs.iter().any(|t| t.rows > 1);
    let allowed = if is_multirow { compact_multirow } else { compact_single_row };
    if !allowed
        || models.iter().any(|m| {
            m.output_bytes == 0 || !m.output_arena.is_multiple_of(64) || output_len(m) > u64::from(m.output_arena)
        })
        || !prefix.iter().any(|m| output_len(m) < u64::from(m.output_arena))
    {
        return 0;
    }
    models.iter().map(|m| align_page(u64::from(m.rmap.size))).sum()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Checks {
    Existing,
    Packed,
}

#[derive(Debug)]
pub(super) struct CompactGroup {
    pub(super) extent: u64,
    pub(super) saved: u64,
    pub(super) bytes: u64,
    members: Vec<CompactMember>,
}

#[derive(Debug)]
struct CompactMember {
    list: Vec<u8>,
    offset: u32,
    arena: u32,
}

type GroupSpec = (usize, usize);

#[derive(Debug, Default)]
pub(crate) struct PackedGroups {
    candidates: BTreeMap<GroupSpec, Option<CompactGroup>>,
    status: PackedGroupStatus,
    layout_rejected: bool,
    budget_rejected: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackedGroupStatus {
    pub switch: PathSwitch,
    /// Installed groups using the validated packed layout.
    pub groups: usize,
    pub reason: Option<&'static str>,
}

impl PackedGroupStatus {
    pub fn inactive(switch: PathSwitch, reason: &'static str) -> Self {
        Self { switch, groups: 0, reason: switch.enabled(true).then_some(reason) }
    }
}

impl PackedGroups {
    pub(crate) fn inactive(switch: PathSwitch, reason: &'static str) -> Self {
        Self { status: PackedGroupStatus::inactive(switch, reason), ..Self::default() }
    }

    pub(super) fn selection(&self) -> PackedGroupStatus {
        self.status
    }

    fn resolve(&self, validated: usize, groups: usize) -> PackedGroupStatus {
        if self.candidates.is_empty() {
            return self.status;
        }
        let reason = match (self.layout_rejected, self.budget_rejected, groups < validated) {
            (false, false, false) => None,
            (true, false, false) => Some("layout_checks"),
            (false, true, false) => Some("command_budget"),
            (false, false, true) => Some("device_limits"),
            (true, true, false) => Some("layout_checks,command_budget"),
            (true, false, true) => Some("layout_checks,device_limits"),
            (false, true, true) => Some("command_budget,device_limits"),
            (true, true, true) => Some("layout_checks,command_budget,device_limits"),
        };
        PackedGroupStatus { groups, reason, ..self.status }
    }

    pub(crate) fn new(
        paths: &[PathBuf],
        models: &[Model],
        groups: &[GroupSpec],
        mut budget: u64,
        switch: PathSwitch,
    ) -> Result<Self> {
        let mut packed = Self { status: PackedGroupStatus { switch, groups: 0, reason: None }, ..Self::default() };
        for &(first, count) in groups {
            let io = group_extent(models, first, count, |m| m)?;
            let members: Vec<_> = models[first..first + count].iter().collect();
            let bytes = compact_group_bytes_for(&members, true, true);
            let group = if bytes > budget {
                packed.budget_rejected = true;
                None
            } else {
                let group =
                    CompactGroup::prepare(&paths[first..first + count], &members, io, (true, true), Checks::Packed)?;
                packed.layout_rejected |= group.is_none();
                group
            };
            if let Some(group) = &group {
                budget -= group.bytes;
            }
            if packed.candidates.insert((first, count), group).is_some() {
                return Err(Error::invalid("duplicate packed graph group"));
            }
        }
        Ok(packed)
    }

    pub(crate) fn command_bytes(&self, first: usize, count: usize) -> Option<u64> {
        self.candidates.get(&(first, count)).map(|g| g.as_ref().map_or(0, |g| g.bytes))
    }

    pub(super) fn requested(&self) -> usize {
        self.candidates.len()
    }

    pub(crate) fn check_specs(&self, groups: &[GroupSpec]) -> Result<()> {
        if self.candidates.keys().any(|g| !groups.contains(g)) {
            return Err(Error::invalid("packed group is missing from the session's groups"));
        }
        Ok(())
    }
}

pub(super) fn prepare_groups(
    paths: &[PathBuf],
    models: &[&Model],
    groups: &[GroupSpec],
    (top, single_end): (u64, u64),
    compact_rows: (bool, bool),
    (mut packed, max_packed_ops): (PackedGroups, usize),
) -> Result<(BTreeMap<GroupSpec, CompactGroup>, PackedGroupStatus)> {
    let mut minimum = single_end;
    let mut reserved = 0u64;
    let mut compact = BTreeMap::new();
    let mut candidates = Vec::new();
    // Keep eligibility information even after taking the prepared lists.
    let validated = packed.candidates.values().filter(|group| group.is_some()).count();
    for &(first, count) in groups {
        let io = group_extent(models, first, count, |m| m)?;
        minimum = minimum.max(PAGE + align_page(io.0 + io.1));
        if let Some(group) = packed.candidates.get_mut(&(first, count)) {
            if count <= max_packed_ops
                && let Some(group) = group.take()
            {
                candidates.push(((first, count), group));
            }
        } else if (compact_rows.0 || compact_rows.1)
            && let Some(group) = CompactGroup::prepare(
                &paths[first..first + count],
                &models[first..first + count],
                io,
                compact_rows,
                Checks::Existing,
            )?
        {
            reserved = reserved.saturating_add(group.bytes);
            compact.insert((first, count), group);
        }
    }
    let mut remaining = top.saturating_sub(minimum);
    if reserved > remaining {
        compact.clear();
    } else {
        remaining -= reserved;
    }
    let mut packed_count = 0;
    for (spec, group) in candidates {
        if group.bytes <= remaining {
            remaining -= group.bytes;
            compact.insert(spec, group);
            packed_count += 1;
        }
    }
    let status = packed.resolve(validated, packed_count);
    Ok((compact, status))
}

impl CompactGroup {
    #[cfg(test)]
    pub(super) fn prepare_existing(
        paths: &[PathBuf],
        models: &[&Model],
        io: (u64, u64, u64),
        compact_rows: (bool, bool),
    ) -> Result<Option<Self>> {
        Self::prepare(paths, models, io, compact_rows, Checks::Existing)
    }

    /// Prepare alternate command lists. Any unsupported list keeps the whole group in its original layout.
    fn prepare(
        paths: &[PathBuf],
        models: &[&Model],
        (input, arena, extent): (u64, u64, u64),
        compact_rows: (bool, bool),
        checks: Checks,
    ) -> Result<Option<Self>> {
        let bytes = compact_group_bytes_for(models, compact_rows.0, compact_rows.1);
        if bytes == 0
            || arena > u64::from(u32::MAX)
            || (checks == Checks::Packed
                && (input == 0 || !input.is_multiple_of(64) || PAGE + input + arena > u64::from(u32::MAX)))
        {
            return Ok(None);
        }
        let unplaced: Vec<_> = models.iter().map(|&m| (m, 0)).collect();
        let places = packed_places(&unplaced);
        let last = models.last().expect("nonempty group");
        let readback = places.last().expect("nonempty group").output + u64::from(last.output_bytes);
        let mut members = Vec::with_capacity(models.len());
        for (i, ((&m, path), place)) in models.iter().zip(paths).zip(&places).enumerate() {
            let mut file = reopen(path, m)?;
            let mut code = vec![0; m.rmap.size as usize];
            read_chunk(&mut file, m.rmap, 0, &mut code)?;
            let Ok(list) = relocate_commands(&code, m, *place, checks) else { return Ok(None) };
            // The last descriptor reserves all scratch. The driver stops reading back at its output.
            let len = if i + 1 == models.len() { arena - place.output } else { output_len(m) };
            members.push(CompactMember { list, offset: 0, arena: len as u32 });
        }
        let lists: Vec<_> = members.iter().zip(places).map(|(m, p)| (m.list.as_slice(), p.output)).collect();
        if validate_packed(&lists, input, arena, checks).is_err() {
            return Ok(None);
        }
        Ok(Some(Self { extent: readback, saved: extent - readback, bytes, members }))
    }

    pub(super) fn upload(&mut self, device: &mut Device, staging: &mut DmaBuffer, top: &mut u64) -> Result<()> {
        for member in &mut self.members {
            let size = member.list.len() as u32;
            *top -= align_page(u64::from(size));
            member.offset = *top as u32;
            for (at, len) in chunks(size) {
                let dst = &mut staging.as_mut_slice()[..len];
                dst.copy_from_slice(&member.list[at as usize..at as usize + len]);
                device.upload(dst, member.offset + at)?;
            }
        }
        Ok(())
    }

    pub(super) fn bind(&self, i: usize, desc: &mut FastGraph) {
        desc.cmd_offset = self.members[i].offset;
        desc.output_arena = self.members[i].arena;
    }
}

/// The places of `members`, whose inputs start at `inputs`.
pub fn packed_places(members: &[(&Model, u64)]) -> Vec<Place> {
    let mut output = 0;
    let mut scratch = members.iter().map(|(m, _)| output_len(m)).sum::<u64>();
    members
        .iter()
        .map(|&(m, input)| {
            let p = Place { input, output, scratch };
            output += output_len(m);
            scratch += u64::from(m.output_arena).saturating_sub(output_len(m));
            p
        })
        .collect()
}

/// The records `list` of `m` as the member at `place` runs them. The driver binds the member's OUTPUT to
/// `place.output` and INPUT to the group's input, so only scratch and INPUT addresses change.
/// Refuses a damaged record, a transfer outside the graph's regions and one that lies across the end of the output.
pub fn packed_commands(list: &[u8], m: &Model, place: Place) -> Result<Vec<u8>> {
    relocate_commands(list, m, place, Checks::Existing)
}

/// Make two independent copies of a projection's commands for a lane-major upload.
/// The copies share immutable WEIGHT and have disjoint outputs and scratch.
pub fn packed_pair_commands(list: &[u8], model: &Model) -> Result<[Vec<u8>; 2]> {
    let input = u64::from(model.input_bytes);
    let places = packed_places(&[(model, 0), (model, input)]);
    let first = relocate_commands(list, model, places[0], Checks::Packed)?;
    let second = relocate_commands(list, model, places[1], Checks::Packed)?;
    validate_packed(
        &[(&first, places[0].output), (&second, places[1].output)],
        2 * input,
        2 * u64::from(model.output_arena),
        Checks::Packed,
    )?;
    Ok([first, second])
}

fn relocate_commands(list: &[u8], m: &Model, place: Place, checks: Checks) -> Result<Vec<u8>> {
    let bad = |i: usize, what: &str| Error::invalid(format!("command {i}: {what}"));
    if list.len() != m.commands as usize * 4 * WORDS || list.is_empty() {
        return Err(Error::invalid("a command list of another length than the graph's"));
    }
    let own = output_len(m);
    if m.output_bytes == 0 || !m.output_arena.is_multiple_of(64) || own > u64::from(m.output_arena) {
        return Err(Error::invalid("a graph with an invalid output region"));
    }
    let scratch = place.output.checked_add(own).and_then(|end| place.scratch.checked_sub(end));
    let scratch = scratch.ok_or_else(|| Error::invalid("a member's scratch must lie behind its output"))?;
    if !(scratch | place.input | place.output).is_multiple_of(64) {
        return Err(Error::invalid("packed places must be multiples of 64 bytes"));
    }
    let mut out = Vec::with_capacity(list.len());
    for (i, record) in list.as_chunks::<{ 4 * WORDS }>().0.iter().enumerate() {
        let mut w = [0u32; WORDS];
        for (w, b) in w.iter_mut().zip(record.as_chunks::<4>().0) {
            *w = u32::from_le_bytes(*b);
        }
        let sum = |w: &[u32; WORDS]| w[..CHECKSUM].iter().fold(0, |a, b| a ^ b);
        if sum(&w) != w[CHECKSUM] {
            return Err(bad(i, "wrong checksum"));
        }
        if checks == Checks::Packed {
            check_weight(&w, m.weight.size).map_err(|e| bad(i, &e.message))?;
        }
        for (at, reads_input, units) in transfers(&w, checks).map_err(|e| bad(i, &e.message))? {
            if checks == Checks::Packed && !matches!(at, 128 | 136 | 141 | 213 | 221 | 226) {
                return Err(bad(i, "unexpected relocated address word"));
            }
            let (first, len) = (64 * u64::from(w[at]), 64 * units);
            let end = first.checked_add(len).ok_or_else(|| bad(i, "a transfer size overflows"))?;
            let by = if reads_input {
                if end > u64::from(m.input_bytes) {
                    return Err(bad(i, "a load passes the end of INPUT"));
                }
                place.input
            } else if end <= own {
                0
            } else if first >= own && end <= u64::from(m.output_arena) {
                scratch
            } else {
                return Err(bad(i, "a transfer lies across the end of the output or of OUTPUT"));
            };
            let moved_start = first.checked_add(by).filter(|&at| u32::try_from(at).is_ok());
            let moved_end = end.checked_add(by).filter(|&end| u32::try_from(end).is_ok());
            let Some((moved_start, _)) = moved_start.zip(moved_end) else {
                return Err(bad(i, "an address passes 32 bits"));
            };
            w[at] = (moved_start / 64) as u32;
        }
        w[CHECKSUM] = sum(&w);
        out.extend(w.iter().flat_map(|w| w.to_le_bytes()));
    }
    Ok(out)
}

/// Refuse a group in which two members touch the same bytes: they run at the same time, so one would destroy the
/// other's output or scratch. Reads the finished lists, not the places they were made from: `lists` holds each member's
/// list and where the driver binds its OUTPUT, counted from the group's first output. `sent` is the group's input, behind
/// which no member may read, and `room` is what the group has for outputs and scratch.
/// WEIGHT addresses are those of the graph's own list and are not looked at.
pub fn check_packed(lists: &[(&[u8], u64)], sent: u64, room: u64) -> Result<()> {
    validate_packed(lists, sent, room, Checks::Existing)
}

fn validate_packed(lists: &[(&[u8], u64)], sent: u64, room: u64, checks: Checks) -> Result<()> {
    let mut spans = Vec::new();
    for (member, &(list, output)) in lists.iter().enumerate() {
        let (records, []) = list.as_chunks::<{ 4 * WORDS }>() else {
            return Err(Error::invalid(format!("member {member} of a packed group has a partial command record")));
        };
        for (i, record) in records.iter().enumerate() {
            let mut w = [0u32; WORDS];
            for (w, b) in w.iter_mut().zip(record.as_chunks::<4>().0) {
                *w = u32::from_le_bytes(*b);
            }
            if w[..CHECKSUM].iter().fold(0, |a, b| a ^ b) != w[CHECKSUM] {
                return Err(Error::invalid(format!("member {member} command {i}: wrong checksum")));
            }
            for (at, reads_input, units) in transfers(&w, checks)? {
                let (base, limit) = if reads_input { (0, sent) } else { (output, room) };
                let first = base.checked_add(64 * u64::from(w[at]));
                let span = first.and_then(|first| Some((first, first.checked_add(64 * units)?)));
                let Some((first, end)) = span.filter(|s| s.1 <= limit) else {
                    return Err(Error::invalid(format!("member {member} of a packed group passes its {limit} bytes")));
                };
                if !reads_input {
                    spans.push((first, end, member));
                }
            }
        }
    }
    spans.sort_unstable();
    // The span that reaches furthest so far, and the furthest one of any other member.
    let (mut far, mut other) = ((0, usize::MAX), 0);
    for (first, end, member) in spans {
        let taken = if member == far.1 { other } else { far.0 };
        if first < taken {
            return Err(Error::invalid(format!(
                "member {member} of a packed group shares bytes at {first} with another"
            )));
        }
        if member == far.1 {
            far.0 = far.0.max(end);
        } else if end > far.0 {
            (other, far) = (far.0, (end, member));
        } else {
            other = other.max(end);
        }
    }
    Ok(())
}

/// The known DRAM transfers of a record: the address word, whether it reads INPUT, and the span in 64-byte units.
fn transfers(w: &[u32; WORDS], checks: Checks) -> Result<Vec<(usize, bool, u64)>> {
    let strict = checks == Checks::Packed;
    if strict && (!matches!(w[0], 0 | 0x8 | 0x800 | 0x808 | 0x820 | 0x2000 | 0x2008 | 0x2020) || w[238..] != [0, 0]) {
        return Err(Error::invalid("unknown packed command class or reserved trailer"));
    }
    let mut out = Vec::new();
    let mut add = |base: usize, count: u32, input: bool| -> Result<()> {
        let len = u64::from(w[base] & 0xFFFF);
        if count == 0 || len == 0 {
            return Err(Error::invalid(format!("word {base}: zero transfer count or length, {:#010x}", w[base])));
        }
        let stride = u64::from(w[base + 1]);
        let mut units = u64::from(count - 1) * stride + len;
        if strict {
            if count > 1 && stride < len {
                return Err(Error::invalid(format!("word {base}: overlapping transfer segments")));
            }
            if matches!(base, 134 | 219) {
                units = units.max(stride);
            }
        }
        out.push((base + 2, input, units));
        Ok(())
    };
    // Primary loads: 0x4nnn reads INPUT, 0xCnnn reads OUTPUT, 0xD0nn copies inside SRAM.
    for base in [134, 219] {
        if w[base] == 0 {
            continue;
        }
        let h = w[base] >> 16;
        let len = w[base] & 0xFFFF;
        match h >> 12 {
            0x4 => add(base, h & 0x0FFF, true)?,
            0xC => add(base, h & 0x0FFF, false)?,
            0xD if h >> 8 == 0xD0 && h & 0xFF != 0 && len != 0 => {}
            _ => return Err(Error::invalid(format!("word {base}: unknown load header, {:#010x}", w[base]))),
        }
    }
    // Second-operand loads: 0x03nn reads OUTPUT. Another form may read INPUT (0x0101 does), and moving its
    // address as an OUTPUT one would give wrong values without an error.
    for base in [126, 211] {
        if w[base] == 0 {
            continue;
        }
        let h = w[base] >> 16;
        if !(0x0301..=0x03FF).contains(&h) || (strict && h > 0x033F) {
            return Err(Error::invalid(format!("word {base}: unknown load of a second operand, {:#010x}", w[base])));
        }
        add(base, h & 0xFF, false)?;
    }
    // OUTPUT stores: bits 15:14 are 01; the low 14 bits give the segment count.
    for base in [139, 224] {
        if w[base] == 0 {
            continue;
        }
        let h = w[base] >> 16;
        if h >> 14 != 1 {
            return Err(Error::invalid(format!("word {base}: unknown store header, {:#010x}", w[base])));
        }
        add(base, h & 0x3FFF, false)?;
    }
    Ok(out)
}

/// WEIGHT stays at its original base. Bound the weight, scale and bias sources as in the M1A compiler check.
fn check_weight(w: &[u32; WORDS], bytes: u32) -> Result<()> {
    let check = |at: usize, count: u32, stride: u32, len: u32| {
        let end = u64::from(w[at]) + u64::from(count.saturating_sub(1)) * u64::from(stride) + u64::from(len);
        if count == 0 || len == 0 || (count > 1 && stride < len) || end * 64 > u64::from(bytes) {
            return Err(Error::invalid(format!("word {at}: transfer passes WEIGHT or has an invalid shape")));
        }
        Ok(())
    };
    for base in [130, 215] {
        if w[base] == 0 || (w[0] == 0 && w[base] & !0xFFF == 0x5000 && w[base + 2] >= 0x400_0000) {
            continue;
        }
        if w[base] & !0xFFF != 0x4000 {
            return Err(Error::invalid(format!("word {base}: unknown weight descriptor")));
        }
        check(base + 2, w[base] & 0xFFF, w[base + 1] & 0xFFFF, w[base + 1] >> 16)?;
    }
    for base in [144, 150] {
        if w[base] == 0 {
            continue;
        }
        let step = w[base + 1];
        if w[base] & 0xFFFF == 0 && w[13] & 0x1_0200 == 0x200 {
            check(base + 2, step >> 28, (step >> 12) & 0xFFF, ((w[base] >> 16) & 0x1FFF) * 2)?;
        } else {
            let count = (step >> 24) / 0x11;
            let stride = step & 0xFFF;
            let len = w[base] & 0x3FFF;
            check(base + 2, count, stride, len)?;
            check(base + 4, count, stride, len)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(commands: u32) -> Model {
        Model { commands, input_bytes: 256, output_bytes: 128, output_arena: 512, ..Default::default() }
    }

    fn output_tensor(rows: usize, bytes: u32) -> dxnn::Tensor {
        let channels = (bytes as usize) / (4 * rows.max(1));
        dxnn::Tensor {
            name: "y".into(),
            shape: vec![1, channels as u32, 1, rows as u32],
            offset: 0,
            bytes,
            batch: 1,
            rows,
            channels,
            stride: channels * 4,
            dtype: dxnn::DType::F32,
            transpose: false,
            blocked: false,
        }
    }

    fn record(set: &[(usize, u32)]) -> Vec<u8> {
        let mut w = [0u32; WORDS];
        w[0] = 0x2008;
        for &(i, v) in set {
            w[i] = v;
        }
        w[CHECKSUM] = w[..CHECKSUM].iter().fold(0, |a, b| a ^ b);
        w.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn word(list: &[u8], r: usize, i: usize) -> u32 {
        u32::from_le_bytes(list[4 * (r * WORDS + i)..][..4].try_into().unwrap())
    }

    #[test]
    fn outputs_lie_together_and_scratch_behind_them() {
        let (a, b) = (model(1), Model { output_bytes: 100, output_arena: 128, ..model(1) });
        let p = packed_places(&[(&a, 0), (&b, 256), (&a, 0)]);
        assert_eq!(p.iter().map(|p| p.output).collect::<Vec<_>>(), [0, 128, 256]);
        // The second graph has no scratch.
        assert_eq!(p.iter().map(|p| p.scratch).collect::<Vec<_>>(), [384, 768, 768]);
        assert_eq!(p[1].input, 256);
    }

    #[test]
    fn single_row_groups_compact_only_when_opted_in() {
        let mut m = model(2);
        m.rmap.size = 1920;
        m.outputs.push(dxnn::Tensor {
            name: "y".into(),
            shape: vec![1, 32],
            offset: 0,
            bytes: 128,
            batch: 1,
            rows: 1,
            channels: 32,
            stride: 128,
            dtype: dxnn::DType::F32,
            transpose: false,
            blocked: false,
        });
        let group = [&m, &m, &m];
        assert_eq!(compact_group_bytes(&group), 0);
        assert_eq!(compact_group_bytes_for(&group, true, false), 0);
        assert_eq!(compact_group_bytes_for(&group, false, true), 3 * PAGE);
    }

    #[test]
    fn only_scratch_and_input_addresses_move() {
        // INPUT load of 4 units, scratch store at unit 2; scratch load, second operand from the output, store to it;
        // an SRAM copy, whose address word is not a DRAM address, and a store of two segments.
        let list = [
            record(&[(134, 0x4001_0004), (136, 0), (139, 0x4001_0002), (141, 2)]),
            record(&[(134, 0xC001_0002), (136, 6), (126, 0x0301_0001), (128, 1), (224, 0x4001_0002), (226, 0)]),
            record(&[(134, 0xD001_0004), (136, 77), (139, 0x4002_0001), (140, 3), (141, 4)]),
        ]
        .concat();
        let m = model(3);
        let place = Place { input: 256, output: 128, scratch: 1024 };
        let out = packed_commands(&list, &m, place).unwrap();
        let by = (1024 - 128 - 128) / 64;
        let got = |r, i| word(&out, r, i);
        assert_eq!((got(0, 136), got(0, 141)), (4, 2 + by));
        assert_eq!((got(1, 136), got(1, 128), got(1, 226)), (6 + by, 1, 0));
        assert_eq!((got(2, 136), got(2, 141)), (77, 4 + by));
        // Nothing else but the checksum differs.
        for r in 0..3 {
            for i in (0..WORDS).filter(|i| ![128, 136, 141, 226, CHECKSUM].contains(i)) {
                assert_eq!(got(r, i), word(&list, r, i), "record {r} word {i}");
            }
            assert_eq!((0..CHECKSUM).fold(0, |a, i| a ^ got(r, i)), got(r, CHECKSUM));
        }
        // The first place of a group of one is the graph's own layout.
        assert_eq!(packed_commands(&list, &m, packed_places(&[(&m, 0)])[0]).unwrap(), list);
    }

    #[test]
    fn slot_two_and_strided_transfers_are_relocated_and_checked() {
        // Slot 2 INPUT load (219), slot 2 strided scratch load (219), slot 2 second-op scratch load (211),
        // slot 2 SRAM copy (219 = 0xD001), and slot 2 strided scratch store (224).
        let list = [
            record(&[(219, 0x4002_0001), (220, 2), (221, 1), (224, 0x4002_0001), (225, 2), (226, 3)]),
            record(&[(219, 0xC002_0001), (220, 2), (221, 3), (211, 0x0302_0001), (212, 2), (213, 2)]),
            record(&[(219, 0xD001_0004), (221, 91), (211, 0x0301_0001), (213, 1), (224, 0x4001_0002), (226, 0)]),
        ]
        .concat();
        let m = model(3);
        let place = Place { input: 256, output: 128, scratch: 1024 };
        let out = packed_commands(&list, &m, place).unwrap();
        let by = (1024 - 128 - 128) / 64;
        let got = |r, i| word(&out, r, i);
        assert_eq!((got(0, 221), got(0, 226)), (1 + 4, 3 + by));
        assert_eq!((got(1, 221), got(1, 213)), (3 + by, 2 + by));
        assert_eq!((got(2, 221), got(2, 213), got(2, 226)), (91, 1, 0));
        for r in 0..3 {
            for i in (0..WORDS).filter(|i| ![213, 221, 226, CHECKSUM].contains(i)) {
                assert_eq!(got(r, i), word(&list, r, i), "record {r} word {i}");
            }
            assert_eq!((0..CHECKSUM).fold(0, |a, i| a ^ got(r, i)), got(r, CHECKSUM));
        }
        // Strided second segment crossing own output boundary or output_arena is refused.
        let cross_own = record(&[(211, 0x0302_0001), (212, 2), (213, 0)]);
        assert!(packed_commands(&cross_own, &model(1), place).unwrap_err().message.contains("across the end"));
        let past_arena = record(&[(219, 0xC002_0001), (220, 5), (221, 3)]);
        assert!(packed_commands(&past_arena, &model(1), place).unwrap_err().message.contains("across the end"));
        let past_input = record(&[(219, 0x4002_0001), (220, 3), (221, 1)]);
        assert!(packed_commands(&past_input, &model(1), place).unwrap_err().message.contains("INPUT"));
        // Multi-byte 12-bit counts (count = 257 > 255) with 0x4nnn / 0xCnnn are allowed.
        let wide_count = record(&[(134, 0x4101_0001), (135, 0), (136, 0), (139, 0x4101_0001), (140, 0), (141, 2)]);
        let relocated = packed_commands(&wide_count, &model(1), place).unwrap();
        assert_eq!((word(&relocated, 0, 136), word(&relocated, 0, 141)), (4, 2 + by));
    }

    #[test]
    fn members_that_share_bytes_are_refused() {
        // Output units 0..2 and scratch units 2..8, all of it written.
        let list = [record(&[(139, 0x4001_0002), (141, 0)]), record(&[(139, 0x4001_0006), (141, 2)])].concat();
        let m = model(2);
        let places = packed_places(&[(&m, 0); 3]);
        let run = |places: &[Place], room: u64| {
            let lists: Vec<_> = places.iter().map(|&p| packed_commands(&list, &m, p).unwrap()).collect();
            check_packed(&lists.iter().zip(places).map(|(l, p)| (&l[..], p.output)).collect::<Vec<_>>(), 256, room)
        };
        run(&places, 3 * 512).unwrap();
        assert!(run(&places, 3 * 512 - 64).unwrap_err().message.contains("passes"));
        // One unit is enough: scratch on scratch, scratch on an output, output on output.
        let moved = |i: usize, f: fn(&mut Place)| {
            let mut p = places.clone();
            f(&mut p[i]);
            run(&p, 4096).unwrap_err().message
        };
        assert!(moved(1, |p| p.scratch -= 64).contains("shares bytes"));
        assert!(moved(1, |p| p.scratch += 64).contains("shares bytes"));
        assert!(moved(0, |p| p.scratch -= 64).contains("shares bytes"));
        assert!(moved(1, |p| p.output -= 64).contains("shares bytes"));
        // The graph's own list in every place, as a plain group binds it, only 128 bytes apart.
        assert!(check_packed(&[(&list, 0), (&list, 128)], 256, 4096).unwrap_err().message.contains("shares bytes"));
        check_packed(&[(&list, 0), (&list, 512)], 256, 1024).unwrap();
        // A member may use its own bytes again, also while another one's lie behind them.
        let twice = [list.clone(), list.clone()].concat();
        check_packed(&[(&twice, 0), (&twice, 512)], 256, 1024).unwrap();
        // An input read past what the group sends: behind it lie the outputs of the others.
        let one = model(1);
        let load = record(&[(134, 0x4001_0004), (136, 0)]);
        let far = packed_commands(&load, &one, Place { input: 256, output: 0, scratch: 128 }).unwrap();
        check_packed(&[(&load, 0), (&far, 512)], 512, 1024).unwrap();
        assert!(check_packed(&[(&load, 0), (&far, 512)], 256, 1024).unwrap_err().message.contains("passes"));
        // Part of a record, bad checksum, and an address that would wrap round.
        assert!(check_packed(&[(&list[..1900], 0)], 256, 1024).is_err());
        let mut damaged = list.clone();
        damaged[8] ^= 1;
        assert!(check_packed(&[(&damaged, 0)], 256, 1024).unwrap_err().message.contains("checksum"));
        assert!(check_packed(&[(&list, u64::MAX - 63)], 256, u64::MAX).is_err());
    }

    #[test]
    fn unreadable_lists_are_refused() {
        let (m, place) = (model(1), Place { input: 0, output: 0, scratch: 128 });
        let refused = |r: &[u8]| packed_commands(r, &m, place).unwrap_err().message;
        // Across the end of the output, past OUTPUT, past INPUT.
        assert!(refused(&record(&[(139, 0x4001_0002), (141, 1)])).contains("across the end"));
        assert!(refused(&record(&[(139, 0x4001_0002), (141, 7)])).contains("across the end"));
        assert!(refused(&record(&[(134, 0x4001_0004), (136, 1)])).contains("INPUT"));
        // A second operand from INPUT, in the rewriter and in the check of finished lists.
        let input = record(&[(126, 0x0101_0001), (139, 0x4001_0002)]);
        assert!(refused(&input).contains("second operand"));
        assert!(refused(&record(&[(211, 0x0101_0001)])).contains("second operand"));
        assert!(check_packed(&[(&input, 0)], 256, 512).unwrap_err().message.contains("second operand"));
        let mut damaged = record(&[(139, 0x4001_0002)]);
        damaged[8] ^= 1;
        assert!(refused(&damaged).contains("checksum"));
        assert!(refused(&[]).contains("length") && refused(&[0; 1920]).contains("length"));
        let good = record(&[(139, 0x4001_0002)]);
        assert!(packed_commands(&good, &m, Place { scratch: 64, ..place }).is_err());
        assert!(packed_commands(&good, &m, Place { input: 32, ..place }).is_err());
        assert!(packed_commands(&good, &m, Place { output: 32, scratch: 160, ..place }).is_err());
    }

    #[test]
    fn unknown_mode_tags_and_zero_counts_or_lengths_are_refused() {
        let (m, place) = (model(1), Place { input: 0, output: 0, scratch: 384 });
        let cases = [
            // Unallowlisted load tags (134 and 219): SRAM count > 255, zero header with nonzero len, wrong nibbles.
            (134, 0xD101_0004, 2),
            (219, 0xD101_0004, 2),
            (134, 0x0000_0004, 0),
            (219, 0x0000_0004, 0),
            (134, 0x5001_0004, 0),
            (134, 0x6001_0004, 0),
            (134, 0x8001_0004, 0),
            (219, 0xE001_0004, 2),
            // Zero count or zero length on loads (134 and 219).
            (134, 0x4000_0004, 0),
            (219, 0xC000_0002, 2),
            (134, 0xD000_0004, 7),
            (134, 0x4001_0000, 0),
            (219, 0xC001_0000, 2),
            (134, 0xD001_0000, 7),
            // Zero header, zero count, or zero length on second-operand loads (126 and 211).
            (126, 0x0000_0001, 0),
            (211, 0x0300_0001, 0),
            (126, 0x0301_0000, 2),
            (211, 0x0301_0000, 2),
            // Unallowlisted store tags, zero header, zero count, or zero length on stores (139 and 224).
            (139, 0xD001_0002, 2),
            (224, 0xD001_0002, 2),
            (139, 0xC001_0002, 2),
            (224, 0x0000_0002, 0),
            (139, 0x4000_0002, 2),
            (224, 0x4000_0002, 2),
            (139, 0x4001_0000, 2),
            (224, 0x4001_0000, 2),
        ];
        for (base, header, addr) in cases {
            let rec = record(&[(base, header), (base + 2, addr)]);
            assert!(
                packed_commands(&rec, &m, place).is_err(),
                "packed_commands accepted word {base}={header:#010x} addr={addr}"
            );
            assert!(
                check_packed(&[(&rec, 0)], 256, 512).is_err(),
                "check_packed accepted word {base}={header:#010x} addr={addr}"
            );
        }
        // Zero length with count > 1 and nonzero stride is also refused.
        let strided_zero = record(&[(139, 0x4002_0000), (140, 1), (141, 2)]);
        assert!(packed_commands(&strided_zero, &m, place).is_err());
        assert!(check_packed(&[(&strided_zero, 0)], 256, 512).is_err());
    }

    #[test]
    fn stores_use_the_full_fourteen_bit_segment_count() {
        let m = Model { output_arena: 5000 * 64, ..model(1) };
        let place = Place { input: 0, output: 0, scratch: 192 };
        let list = record(&[(139, 0x5001_0001), (140, 1), (141, 2)]);
        let out = packed_commands(&list, &m, place).unwrap();
        assert_eq!(word(&out, 0, 141), 3);
        assert!(check_packed(&[(&out, 0)], 256, 4099 * 64).is_err());
        check_packed(&[(&out, 0)], 256, 4100 * 64).unwrap();
    }

    #[test]
    fn relocated_addresses_enforce_a_32_bit_byte_bound() {
        let m = model(1);
        // INPUT relocated to 4 GiB: at / 64 fits u32, but at in bytes passes u32::MAX.
        let load = record(&[(134, 0x4001_0004), (136, 0)]);
        let err = packed_commands(&load, &m, Place { input: 1 << 32, output: 0, scratch: 128 }).unwrap_err();
        assert!(err.message.contains("32 bits"), "{}", err.message);
        // Start fits in u32 (4 GiB - 64), but a 2-unit (128-byte) transfer ends past 32 bits.
        let load2 = record(&[(134, 0x4001_0002), (136, 0)]);
        let err = packed_commands(&load2, &m, Place { input: (1 << 32) - 64, output: 0, scratch: 128 }).unwrap_err();
        assert!(err.message.contains("32 bits"), "{}", err.message);
        // Scratch relocated past 4 GiB.
        let store = record(&[(139, 0x4001_0002), (141, 2)]);
        let err = packed_commands(&store, &m, Place { input: 0, output: 0, scratch: (1 << 32) + 128 }).unwrap_err();
        assert!(err.message.contains("32 bits"), "{}", err.message);
        // One unit ending at 0xFFFF_FFC0 <= u32::MAX is accepted.
        let load1 = record(&[(134, 0x4001_0001), (136, 0)]);
        let ok = packed_commands(&load1, &m, Place { input: (1 << 32) - 128, output: 0, scratch: 128 }).unwrap();
        assert_eq!(word(&ok, 0, 136), (((1u64 << 32) - 128) / 64) as u32);
    }

    #[test]
    fn compact_group_bytes_refuses_zero_outputs_and_invalid_layouts() {
        let multi = |out_bytes, out_arena| Model {
            rmap: dxnn::Blob { size: 960, ..Default::default() },
            output_bytes: out_bytes,
            output_arena: out_arena,
            outputs: vec![output_tensor(2, out_bytes)],
            ..model(1)
        };
        let good = multi(128, 512);
        let non64 = multi(100, 512);
        let no_scratch = multi(128, 128);
        let zero_out = multi(0, 512);
        let bad_arena = multi(128, 500);
        let over_arena = multi(256, 128);
        let single_row = Model { outputs: vec![output_tensor(1, 128)], ..good.clone() };

        assert_eq!(compact_group_bytes(&[&good, &good]), 2 * PAGE);
        assert_eq!(compact_group_bytes(&[&non64, &non64]), 2 * PAGE);
        assert_eq!(compact_group_bytes(&[&zero_out, &good]), 0);
        assert_eq!(compact_group_bytes(&[&good, &zero_out]), 0);
        assert_eq!(compact_group_bytes(&[&single_row, &good]), 0);
        assert_eq!(compact_group_bytes(&[&no_scratch, &good]), 0);
        assert_eq!(compact_group_bytes(&[&bad_arena, &good]), 0);
        assert_eq!(compact_group_bytes(&[&over_arena, &good]), 0);
        assert_eq!(compact_group_bytes(&[&good]), 0);
        assert_eq!(compact_group_bytes(&[]), 0);

        let rec = record(&[(139, 0x4001_0002), (141, 0)]);
        let place = Place { input: 0, output: 0, scratch: 128 };
        assert!(packed_commands(&rec, &zero_out, place).is_err());
        assert!(packed_commands(&rec, &bad_arena, place).is_err());
        assert!(packed_commands(&rec, &over_arena, place).is_err());
    }
}
