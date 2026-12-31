// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Raw, synchronous Single-body dispatch for the USB NPU stick USB mock.

use npu40_ioctl::{
    Npu40Device,
    npu40u_usb::{Cma, Lease, Npu40uDevice},
};
use npu40_n40::{
    NPU40_DRAM_BANK_BYTES, NPU40_DRAM_BASE, ArtifactTarget, BlobKind, CoreMode, N40File,
    TargetLocation, TensorDesc,
    reloc::{GroupRule, check_archive, groups_for, move_in_bank},
};
use std::{ops::Range, path::Path, sync::Arc};

use crate::{Npu40Runtime, Result, RuntimeError, memory::DeviceFaultGuard};

const LOADER: u64 = 0x1_0080_0000;

fn malformed(msg: &str) -> RuntimeError {
    RuntimeError::InvalidConfig(msg.into())
}

fn usb(device: &dyn Npu40Device) -> Result<&dyn Npu40uDevice> {
    device
        .npu40u_usb()
        .ok_or_else(|| malformed("target mismatch: USB NPU stick USB body requires a USB NPU stick USB device"))
}

fn single_location(locs: &[TargetLocation]) -> Result<u64> {
    match locs {
        [loc] if (loc.core_id, loc.cluster_id, loc.mode_mask) == (1, 1, 0x20) => Ok(loc.npu_addr),
        _ => Err(malformed(
            "USB NPU stick USB body requires one Single placement per object",
        )),
    }
}

fn ddr_span(addr: u64, bytes: u64) -> Result<Range<u64>> {
    let start = addr
        .checked_sub(NPU40_DRAM_BASE)
        .ok_or_else(|| malformed("USB NPU stick grant object is outside virtual DDR"))?;
    let end = start
        .checked_add(bytes)
        .filter(|&end| end <= NPU40_DRAM_BANK_BYTES)
        .ok_or_else(|| malformed("USB NPU stick grant object crosses the virtual DDR bank"))?;
    if start == end || usize::try_from(end).is_err() {
        return Err(malformed("USB NPU stick grant object has no usable size"));
    }
    Ok(start..end)
}

fn wire_tensor(tensor: &TensorDesc) -> Result<Range<u64>> {
    let bytes = tensor
        .checked_padded_elements()
        .and_then(|elements| elements.checked_mul(tensor.elem_bytes()))
        .ok_or_else(|| malformed("USB NPU stick tensor byte size overflow"))?;
    ddr_span(single_location(&tensor.locations)?, bytes as u64)
}

pub struct Npu40uBody {
    device: Arc<dyn Npu40Device>,
    fault_guard: Arc<DeviceFaultGuard>,
    grant: Option<Cma>,
    lease: Option<Lease>,
    inputs: Vec<Range<u64>>,
    outputs: Vec<Range<u64>>,
}

impl Npu40Runtime {
    /// Open an N40v7 Single body for mock execution and adapt its programs to the address that the
    /// device grants. The core stays locked until the body is released. Callers pass exactly the raw
    /// padded I/O bytes that live in DDR.
    ///
    /// This checks the address words of a program, not how far each transfer reaches. `n40c
    /// validate` does that. The Linux session copies data only and starts no program.
    pub fn load_npu40u_n40(&self, path: &Path, rmem: &[u8]) -> Result<Npu40uBody> {
        self.fault_guard.check("loading a USB NPU stick body")?;
        let usb = usb(self.device().as_ref())?;
        let file = N40File::open(path)?;
        file.require_target(ArtifactTarget::Npu40uRbUsb)?;
        if !usb.supports_programs() {
            return Err(malformed(
                "USB NPU stick USB hardware execution is unqualified (simulator only)",
            ));
        }
        if rmem.len() > 256 || !rmem.len().is_multiple_of(4) {
            return Err(malformed(
                "USB NPU stick RMEM initialization is outside the modeled extent",
            ));
        }
        let archive = file.parse()?;
        let [bundle] = archive.bundles.as_slice() else {
            return Err(malformed(
                "USB NPU stick USB requires one executable N40v7 bundle",
            ));
        };
        if archive.header.format_version != 7
            || archive.header.flags != 0
            || !matches!(bundle.core_configs.as_slice(), [core] if
                (core.core_id, core.cluster_id, core.mode_mask) == (1, 1, 0x20))
            || !bundle.variant_tables.is_empty()
            || !bundle.instruction_blobs.is_empty()
        {
            return Err(malformed(
                "USB NPU stick USB requires a flags-zero N40v7 Single body",
            ));
        }
        archive.verify_checksums()?;
        let inputs = bundle
            .inputs
            .iter()
            .map(wire_tensor)
            .collect::<Result<Vec<_>>>()?;
        let outputs = bundle
            .outputs
            .iter()
            .map(wire_tensor)
            .collect::<Result<Vec<_>>>()?;
        if inputs.is_empty() || outputs.is_empty() {
            return Err(malformed(
                "USB NPU stick program requires input and output buffers",
            ));
        }
        let mut spans = inputs.iter().chain(&outputs).cloned().collect::<Vec<_>>();
        let mut images = Vec::new();
        let mut loader = None;
        let mut body_addr = None;
        for blob in &bundle.static_blobs {
            let addr = single_location(&blob.locations)?;
            let data = archive.blob_bytes(blob);
            if blob.kind == BlobKind::ImemBootstrap {
                if loader.replace((blob, data)).is_some() || addr != LOADER || data.len() != 128 {
                    return Err(malformed("invalid USB NPU stick loader size or location"));
                }
                continue;
            }
            match blob.kind {
                BlobKind::Instruction if body_addr.replace(addr).is_some() => {
                    return Err(malformed("USB NPU stick Single accepts one executable body"));
                }
                BlobKind::Unknown(_) => return Err(malformed("unknown USB NPU stick payload kind")),
                _ => {}
            }
            let span = ddr_span(addr, data.len() as u64)?;
            images.push((span.start, blob, data));
            spans.push(span);
        }
        for cache in &bundle.kv_cache_buffers {
            let size = cache
                .byte_size
                .checked_mul(u64::from(cache.slots))
                .ok_or_else(|| malformed("USB NPU stick cache size overflow"))?;
            spans.push(ddr_span(single_location(&cache.locations)?, size)?);
        }
        let (loader_blob, loader) =
            loader.ok_or_else(|| malformed("USB NPU stick body is missing its loader"))?;
        let body_addr = body_addr.ok_or_else(|| malformed("USB NPU stick file has no body program"))?;
        let mut reserve_bytes = 0;
        let mut slots = 0;
        for group in &bundle.reloc_groups {
            let [target] = group.target_blobs.as_slice() else {
                return Err(malformed(
                    "USB NPU stick relocation group requires one program target",
                ));
            };
            let slot = match (target.blob_addr, target.blob_slot) {
                (addr, 0) if addr == body_addr => 1,
                (LOADER, 16) => 2,
                _ => return Err(malformed("unknown USB NPU stick body or loader relocation slot")),
            };
            if slots & slot != 0 {
                return Err(malformed("duplicate USB NPU stick relocation slot"));
            }
            slots |= slot;
            for region in &group.regions {
                if region.size != 0 {
                    reserve_bytes = reserve_bytes.max(ddr_span(region.addr, region.size)?.end);
                }
            }
        }
        if slots != 3 {
            return Err(malformed(
                "USB NPU stick program does not have complete relocation groups",
            ));
        }
        // A program may use its own grant only, so an address that can't be followed is refused as
        // well.
        let (_, issues) = check_archive(&archive, CoreMode::Single, GroupRule::AllOfMode);
        if let Some(found) = issues.first() {
            return Err(malformed(&format!(
                "USB NPU stick program at {:#x} can't be moved: {}",
                found.program, found.issue
            )));
        }
        spans.sort_by_key(|span| span.start);
        if spans.windows(2).any(|pair| pair[0].end > pair[1].start) {
            return Err(malformed(
                "USB NPU stick model contains overlapping live DDR objects",
            ));
        }
        reserve_bytes = reserve_bytes.max(spans.last().unwrap().end);
        let mut body = Npu40uBody {
            device: self.device().clone(),
            fault_guard: self.fault_guard.clone(),
            grant: None,
            lease: None,
            inputs,
            outputs,
        };
        let upload = |body: &mut Npu40uBody| -> Result<()> {
            let grant = *body.grant.insert(usb.reserve(reserve_bytes)?);
            // Before the upload: with another program on the core, nothing is transferred.
            let lease = *body.lease.insert(usb.lock()?);
            let delta = u32::try_from(grant.device_base())
                .ok()
                .filter(|&base| u64::from(base) + reserve_bytes <= NPU40_DRAM_BANK_BYTES)
                .ok_or_else(|| malformed("USB NPU stick grant lies outside the DDR bank"))?;
            let moved = |blob, addr, code| {
                let mode = CoreMode::Single;
                let groups = groups_for(bundle, blob, addr, mode, GroupRule::AllOfMode);
                move_in_bank(code, &groups, delta)
            };
            for (offset, blob, data) in images {
                if blob.kind == BlobKind::Instruction {
                    usb.write(grant, offset, &moved(blob, body_addr, data)?)?;
                } else {
                    usb.write(grant, offset, data)?;
                }
            }
            usb.load(lease, &moved(loader_blob, LOADER, loader)?, rmem)?;
            Ok(())
        };
        match upload(&mut body) {
            Ok(()) => Ok(body),
            Err(err) => {
                body.cleanup().map_err(|left| {
                    malformed(&format!("{err}; giving the device back failed too: {left}"))
                })?;
                Err(err)
            }
        }
    }
}

impl Npu40uBody {
    pub fn input_spans(&self) -> &[Range<u64>] {
        &self.inputs
    }
    pub fn output_spans(&self) -> &[Range<u64>] {
        &self.outputs
    }

    /// Write input, submit the fused body once, await that submission, then read all outputs.
    pub fn execute(&mut self, inputs: &[&[u8]], timeout_ms: u64) -> Result<Vec<Vec<u8>>> {
        if inputs.len() != self.inputs.len()
            || inputs
                .iter()
                .zip(&self.inputs)
                .any(|(raw, span)| raw.len() as u64 != span.end - span.start)
            || !(1..=2_000).contains(&timeout_ms)
        {
            return Err(malformed(
                "USB NPU stick body requires exact raw input bytes and a 1 to 2000 ms wait",
            ));
        }
        self.fault_guard.check("running a USB NPU stick body")?;
        let usb = usb(self.device.as_ref())?;
        let grant = self
            .grant
            .ok_or_else(|| malformed("USB NPU stick body is released"))?;
        let lease = self
            .lease
            .ok_or_else(|| malformed("USB NPU stick body has no lease"))?;
        for (span, bytes) in self.inputs.iter().zip(inputs) {
            usb.write(grant, span.start, bytes)?;
        }
        usb.start(lease)
            .and_then(|submission| usb.wait(submission, timeout_ms))
            .map_err(|err| {
                // The program may still run and write to the grant.
                self.fault_guard.poison(err.to_string(), None);
                RuntimeError::from(err)
            })?;
        self.outputs
            .iter()
            .map(|span| {
                let mut bytes = vec![0; (span.end - span.start) as usize];
                usb.read(grant, span.start, &mut bytes)?;
                Ok(bytes)
            })
            .collect()
    }

    /// Unlock, then free. After a failure nothing is tried again: the device may still use the
    /// memory, so the grant stays with the session and the runtime takes no further work.
    fn cleanup(&mut self) -> Result<()> {
        let (lease, grant) = (self.lease.take(), self.grant.take());
        let usb = usb(self.device.as_ref())?;
        lease
            .map_or(Ok(()), |lease| usb.unlock(lease))
            .and_then(|()| grant.map_or(Ok(()), |grant| usb.release(grant)))
            .map_err(|err| {
                self.fault_guard.poison(err.to_string(), None);
                err.into()
            })
    }

    pub fn release(mut self) -> Result<()> {
        self.cleanup()
    }
}

impl Drop for Npu40uBody {
    fn drop(&mut self) {
        // A failure is kept in the fault guard, which refuses the next load.
        let _ = self.cleanup();
    }
}
