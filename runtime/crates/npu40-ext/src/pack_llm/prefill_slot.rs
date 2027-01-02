// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) type StagedStreams = Vec<(u64, Cow<'static, [u8]>)>;

/// A parameter broadcast must read the resident descriptor.
pub(super) fn params(
    bundle: &npu40_n40::SubgraphBundle,
    mode: CoreMode,
    windows: &[Option<BankWindow>; NPU40_MAX_DDR_BANKS],
) -> Result<(u64, u64)> {
    for blob in &bundle.static_blobs {
        if blob.kind == BlobKind::Descriptor
            && let Some(addr) = blob.addr_for_mode(mode)
        {
            let start = translate_multibank_addr(addr, windows)?;
            return Ok((start, start + blob.data_len as u64));
        }
    }
    Ok((0, 0))
}

/// Check the actual programs before uploading them. A boot can load a padded block, but
/// both entries must halt within the controller bytes. Each local load must be exact.
/// The same rules for IMEM writes, local starts and DDR stores apply to experts.
pub(super) fn check_program(
    label: &str,
    boots: &[(usize, Vec<u8>)],
    streams: &[(u64, Cow<'_, [u8]>)],
    params: (u64, u64),
    output: (u64, u64),
) -> Result<()> {
    for (i, (addr, code)) in streams.iter().enumerate() {
        let end = *addr + code.len() as u64;
        if streams[..i]
            .iter()
            .any(|(start, other)| *start < end && *addr < *start + other.len() as u64)
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{label}: overlapping instruction streams at {addr:#x}"
            )));
        }
    }
    let boots: Vec<_> = boots
        .iter()
        .map(|(_, bytes)| Cow::Borrowed(bytes.as_slice()))
        .collect();
    let mut path = Vec::new();
    program_stores_within_output(&boots, streams, true, params, output, |code, role, _| {
        trace(code, role, &mut path)
    })
    .map_err(|m| ExtRuntimeError::Validation(format!("{label}: {m}")))
}

pub(super) fn trace(code: &[u8], role: StreamRole, path: &mut Vec<usize>) -> DmaTraceResult {
    path.clear();
    let (dmas, next) = trace_program(code, role, true, &[], Some(path), None)?;
    if role == StreamRole::Boot
        && (path.as_slice() != [0, 1, 2, 3, 4, 5, 6, 7]
            || dmas.len() != 1
            || dmas[0].word != 6
            || !expert_boot_load(&dmas[0], true)
            || code[..48]
                .as_chunks::<8>()
                .0
                .iter()
                .any(|word| npu40_n40::decode_wire_word(*word).0 >> 24 == 0x0c)
            || npu40_n40::decode_wire_word(code[56..64].try_into().unwrap()) != (0x6c00_0000, 0))
    {
        return Err("expected a controller load at word 6 and fence at 7".into());
    }
    for dma in &dmas {
        if (2..8).contains(&dma.bank_dst)
            || (dma.num_lines.is_some_and(|n| n > 1)
                && dma.dst_stride.is_some_and(|s| s > i32::MAX as u32))
        {
            return Err(format!(
                "word {} has an unknown destination bank or stride",
                dma.word
            ));
        }
    }
    Ok((dmas, next))
}

/// Slot 0 and its copy share only immutable data. The loader has already checked that
/// the compiled boot and controller targets together name every stream exactly once.
pub(super) struct Comparison<'a> {
    pub moved: [(u64, u64, u64); 3],
    pub streams: &'a [(u64, u64)],
    pub slot1: [(u64, u64); 3],
    pub data: &'a [(u64, u64)],
    pub windows: &'a [Option<BankWindow>; NPU40_MAX_DDR_BANKS],
}

impl Comparison<'_> {
    /// Check the complete allocations, including unused rows and bootstrap padding.
    pub(super) fn check_layout(&self, label: &str, sizes: (u64, u64)) -> Result<()> {
        let [(input, _, _), (output, _, _), (lo, hi, _)] = self.moved;
        let areas = [
            (input, input.saturating_add(sizes.0)),
            (output, output.saturating_add(sizes.1)),
            self.slot1[0],
            self.slot1[1],
            self.slot1[2],
        ];
        for (i, &(s, e)) in areas.iter().enumerate() {
            if s >= e
                || areas[..i].iter().any(|&(a, b)| a < e && s < b)
                || self
                    .windows
                    .iter()
                    .flatten()
                    .any(|&(base, _, len)| base < e && s < base.saturating_add(len))
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "{label}: slot region {s:#x}..{e:#x} is empty or overlaps another allocation"
                )));
            }
        }
        if self.data.iter().any(|&(s, e)| s < hi && lo < e) {
            return Err(ExtRuntimeError::Validation(format!(
                "{label}: static data in the instruction copy range"
            )));
        }
        Ok(())
    }

    /// Compare each entry separately, including control flow and zero-bank start writes.
    /// Match each executed IMEM load to the compiled target for that particular core.
    pub(super) fn check(
        &self,
        what: &str,
        raw: &[u8],
        orig: &[u8],
        copy: &[u8],
        role: StreamRole,
    ) -> Result<()> {
        let fail = |m: String| ExtRuntimeError::Validation(format!("{what} {role:?}: {m}"));
        let run = |code: &[u8]| -> Result<_> {
            let mut path = Vec::new();
            let (dmas, _) = trace(code, role, &mut path).map_err(fail)?;
            Ok((dmas, path))
        };
        let (before, path) = run(orig)?;
        let (after, other) = run(copy)?;
        if path != other {
            return Err(fail("relocation changes control flow".into()));
        }
        check_slot1_trace(
            what,
            &before,
            &after,
            &self.moved,
            self.streams,
            &self.slot1,
        )?;
        let mut locals = None;
        for d in &before {
            let Some((start, end)) =
                traced_ddr_extent(d.bank_src, d.src, d.src_stride, d.chunk_len, d.num_lines)
                    .map_err(fail)?
            else {
                continue;
            };
            if d.bank_dst == 1 && may_write_imem(d) {
                let target = if role == StreamRole::Boot {
                    extract_bootstrap_target_isa(raw)
                } else {
                    let dst = d
                        .dst
                        .ok_or_else(|| fail("unknown IMEM destination".into()))?;
                    let core = (dst >> 24) as usize;
                    locals
                        .get_or_insert_with(|| extract_controller_local_loads_isa(raw))
                        .as_ref()
                        .and_then(|loads| loads.get(core).copied())
                };
                let (compiled, bytes) = target
                    .ok_or_else(|| fail(format!("word {} has no compiled IMEM target", d.word)))?;
                let (lo, hi, _) = self.moved[2];
                if start != translate_multibank_addr(compiled, self.windows)?
                    || end - start != bytes
                    || start < lo
                    || end > hi
                {
                    return Err(fail(format!(
                        "word {} loads the wrong stream or size",
                        d.word
                    )));
                }
            } else {
                let (lo, hi, _) = self.moved[0];
                let input = lo <= start && end <= hi;
                let data = self.data.iter().any(|&(s, e)| s <= start && end <= e);
                if !input && !data {
                    return Err(fail(format!(
                        "word {} reads outside the input and static data at {start:#x}",
                        d.word
                    )));
                }
            }
        }
        if matches!(role, StreamRole::Stream { entry: 8 })
            && locals.is_some()
            && !before.iter().any(starts_local_core)
        {
            return Err(fail("controller does not start its local cores".into()));
        }
        Ok(())
    }
}
