// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! One Linux USB session and one Single core. The USB NPU stick physical execution profile is gated.

mod linux;
mod mock;

pub use linux::open;
pub use mock::{Fault, MockNpu40u, MockUsbStats, OnStart, ProgramStart};

use crate::{
    Npu40Device, CoreLockGrant, CoreSelection, DmaDirection, DriverInfo, FastInfo,
    HardwareTelemetry, IoctlError, LockCoreMode, ProcessInfo, Result,
};
use serde::Serialize;
use std::{
    path::Path,
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};

const HOST_VERSION: [u16; 4] = [1, 1, 2, 0];
const DEVICE_ABI: u16 = 1;
const MAX_CMA_BYTES: u64 = 1 << 32;
const MAX_WAIT_MS: u64 = 2_000;
/// Largest single write. Longer ones go out in parts of this size.
const MAX_WRITE_BYTES: usize = 1 << 20;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Identity {
    pub host_driver: [u16; 4],
    pub device_driver: [u16; 4],
    pub release: [u8; 3],
    pub cma_total_pages: u32,
    pub product: &'static str,
    pub target: &'static str,
}

/// Whether `path` is the node of a stick, under its own name or through a link.
pub fn is_device_path(path: &Path) -> bool {
    leads_to_node(path, Path::new("/dev"))
}

fn leads_to_node(path: &Path, dev: &Path) -> bool {
    let named = |path: &Path| {
        path.parent() == Some(dev)
            && path
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_prefix("npu40_usb"))
                .is_some_and(|tail| !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()))
    };
    named(path) || std::fs::canonicalize(path).is_ok_and(|path| named(&path))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cma {
    session: u64,
    generation: u64,
    bytes: u64,
    base: u64,
}

impl Cma {
    pub fn bytes(self) -> u64 {
        self.bytes
    }

    /// Address the device gave this grant.
    pub fn device_base(self) -> u64 {
        self.base
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lease(u64, u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Submission(Lease, u64);

/// USB-specific operations behind the existing device trait. CMA handles and leases are scoped
/// to one open session. A failed start or wait invalidates this session's execution state.
pub trait Npu40uDevice: Send + Sync {
    fn identity(&self) -> Identity;
    fn supports_programs(&self) -> bool;
    fn reserve(&self, bytes: u64) -> Result<Cma>;
    fn write(&self, cma: Cma, offset: u64, bytes: &[u8]) -> Result<()>;
    fn read(&self, cma: Cma, offset: u64, bytes: &mut [u8]) -> Result<()>;
    fn lock(&self) -> Result<Lease>;
    fn load(&self, lease: Lease, loader: &[u8], rmem: &[u8]) -> Result<()>;
    fn start(&self, lease: Lease) -> Result<Submission>;
    fn wait(&self, submission: Submission, timeout_ms: u64) -> Result<()>;
    fn unlock(&self, lease: Lease) -> Result<()>;
    fn release(&self, cma: Cma) -> Result<()>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    HostInfo,
    DeviceInfo,
    Reserve,
    Free,
    Write,
    Read,
    WriteLocal,
    Start,
    Wait,
    Lock,
    Unlock,
}

impl Op {
    // Linux LP64, little-endian ioctl argument sizes. Direction is from userspace.
    const fn encoding(self) -> (u8, u8, u32, usize) {
        match self {
            Self::HostInfo => (b'H', 0, 2, 36),
            Self::DeviceInfo => (b'R', 19, 2, 96),
            Self::Reserve => (b'R', 2, 3, 16),
            Self::Free => (b'R', 3, 1, 8),
            Self::Write => (b'R', 4, 1, 32),
            Self::Read => (b'R', 5, 3, 32),
            Self::WriteLocal => (b'R', 6, 1, 32),
            Self::Start => (b'R', 7, 1, 4),
            Self::Wait => (b'R', 8, 1, 12),
            Self::Lock => (b'R', 12, 3, 13),
            Self::Unlock => (b'R', 13, 1, 4),
        }
    }

    const fn size(self) -> usize {
        self.encoding().3
    }
}

enum Payload<'a> {
    None,
    Write(&'a [u8]),
    Read(&'a mut [u8]),
}

trait Calls: Send {
    fn call(&mut self, op: Op, argument: &mut [u8], payload: Payload<'_>) -> Result<()>;
}

fn get<const N: usize>(buf: &[u8], offset: usize) -> [u8; N] {
    buf[offset..offset + N].try_into().unwrap()
}

fn put(buf: &mut [u8], offset: usize, bytes: &[u8]) {
    buf[offset..offset + bytes.len()].copy_from_slice(bytes);
}

fn request<const N: usize>(
    calls: &mut dyn Calls,
    op: Op,
    mut argument: [u8; N],
    payload: Payload<'_>,
) -> Result<[u8; N]> {
    assert_eq!(op.size(), N);
    calls.call(op, &mut argument, payload)?;
    Ok(argument)
}

fn invalid(message: &'static str) -> IoctlError {
    IoctlError::InvalidArgument(message.into())
}

/// What a failed ioctl means. The Linux session and the mock both use it.
fn failure(op: Op, arg: &[u8], err: std::io::Error) -> IoctlError {
    match err.raw_os_error() {
        Some(libc::ENODEV | libc::ESHUTDOWN) => IoctlError::DeviceRemoved,
        Some(libc::ENOMEM) if op == Op::Reserve => IoctlError::OutOfMemory {
            requested: u64::from_le_bytes(get(arg, 0)),
        },
        // Nothing reached the device: another open file holds the core.
        Some(libc::EBUSY) if op == Op::Lock => IoctlError::CoreBusy,
        _ => err.into(),
    }
}

fn version(bytes: &[u8]) -> [u16; 4] {
    std::array::from_fn(|i| u16::from_le_bytes(get(bytes, 2 * i)))
}

fn identify(calls: &mut dyn Calls) -> Result<Identity> {
    let host = request(calls, Op::HostInfo, [0; 36], Payload::None)?;
    let host_driver = version(&host);
    if host_driver != HOST_VERSION || u16::from_le_bytes(get(&host, 32)) != DEVICE_ABI {
        return Err(invalid(
            "unsupported USB NPU stick USB host driver ABI (requires 1.1.2.0 / device ABI 1)",
        ));
    }
    if u32::from_le_bytes(get(&host, 16)) != 1 {
        return Err(invalid("USB NPU stick USB node did not identify as USB NPU stick"));
    }
    let device = request(calls, Op::DeviceInfo, [0; 96], Payload::None)?;
    let device_driver = version(&device);
    if device_driver[0] == 0 || device_driver[3] != DEVICE_ABI {
        return Err(invalid("unsupported or missing USB NPU stick device driver ABI"));
    }
    if u32::from_le_bytes(get(&device, 24)) != (1 | (1 << 1)) {
        return Err(invalid("USB NPU stick USB device did not report RB"));
    }
    Ok(Identity {
        host_driver,
        device_driver,
        release: get(&device, 36),
        cma_total_pages: u32::from_le_bytes(get(&device, 32)),
        product: "USB NPU stick",
        target: "npu40u-rb-usb",
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Locked(Lease),
    Loaded(Lease),
    Awaiting(Submission),
    Quarantined,
}

struct Session<T> {
    transport: T,
    phase: Phase,
    next_generation: u64,
    cma: Option<Cma>,
    /// Cluster and core number from the lock reply, as every later call has to name them.
    core: [u8; 4],
}

impl<T: Calls> Session<T> {
    fn available(&self) -> Result<()> {
        if matches!(self.phase, Phase::Awaiting(_) | Phase::Quarantined) {
            return Err(invalid(
                "USB NPU stick USB session is awaiting completion or quarantined",
            ));
        }
        Ok(())
    }

    fn generation(&mut self) -> Result<u64> {
        let generation = self.next_generation;
        self.next_generation = generation
            .checked_add(1)
            .ok_or(invalid("USB generation exhausted"))?;
        Ok(generation)
    }

    fn span(&self, cma: Cma, offset: u64, len: usize) -> Result<u64> {
        self.available()?;
        let base = self
            .cma
            .filter(|active| *active == cma)
            .map(|active| active.base)
            .ok_or(invalid("stale or foreign USB NPU stick CMA handle"))?;
        if offset
            .checked_add(len as u64)
            .is_none_or(|end| end > cma.bytes)
        {
            return Err(invalid("USB NPU stick CMA transfer exceeds the granted span"));
        }
        Ok(base)
    }

    fn checked<const N: usize>(
        &mut self,
        op: Op,
        args: [u8; N],
        payload: Payload<'_>,
    ) -> Result<[u8; N]> {
        let reply = request(&mut self.transport, op, args, payload);
        match &reply {
            Ok(_) | Err(IoctlError::OutOfMemory { .. } | IoctlError::CoreBusy) => {}
            Err(_) => self.phase = Phase::Quarantined,
        }
        reply
    }
}

struct Usb<T> {
    id: Identity,
    session_id: u64,
    simulator: bool,
    session: Mutex<Session<T>>,
}

impl<T: Calls> Usb<T> {
    fn connect(mut transport: T, simulator: bool) -> Result<Self> {
        static NEXT_SESSION: AtomicU64 = AtomicU64::new(1);
        let id = identify(&mut transport)?;
        #[allow(deprecated)] // The runtime supports Rust 1.89.
        let session_id = NEXT_SESSION
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| invalid("USB sessions exhausted"))?;
        Ok(Self {
            id,
            session_id,
            simulator,
            session: Mutex::new(Session {
                transport,
                phase: Phase::Idle,
                next_generation: 1,
                cma: None,
                core: [0; 4],
            }),
        })
    }

    fn session(&self) -> Result<MutexGuard<'_, Session<T>>> {
        self.session
            .lock()
            .map_err(|_| invalid("USB NPU stick USB session lock poisoned"))
    }
}

fn cma_io(base: u64, offset: u64, len: usize) -> [u8; 32] {
    let mut arg = [0; 32];
    put(&mut arg, 8, &(len as u64).to_le_bytes());
    put(&mut arg, 16, &offset.to_le_bytes());
    put(&mut arg, 24, &base.to_le_bytes());
    arg
}

impl<T: Calls> Npu40uDevice for Usb<T> {
    fn identity(&self) -> Identity {
        self.id
    }
    fn supports_programs(&self) -> bool {
        self.simulator
    }

    fn reserve(&self, bytes: u64) -> Result<Cma> {
        if bytes == 0 || bytes > MAX_CMA_BYTES {
            return Err(invalid(
                "CMA size must be positive and fit one encoded DDR bank",
            ));
        }
        let mut s = self.session()?;
        s.available()?;
        if s.cma.is_some() || s.phase != Phase::Idle {
            return Err(invalid("the USB NPU stick session already owns a grant or lease"));
        }
        let generation = s.generation()?;
        let mut arg = [0; 16];
        put(&mut arg, 0, &bytes.to_le_bytes());
        let reply = s.checked(Op::Reserve, arg, Payload::None)?;
        let granted = u64::from_le_bytes(get(&reply, 0));
        let base = u64::from_le_bytes(get(&reply, 8));
        if base == 0 {
            return Err(IoctlError::OutOfMemory { requested: bytes });
        }
        let refused = if granted < bytes {
            Some(IoctlError::OutOfMemory { requested: bytes })
        } else if base.checked_add(granted).is_none() {
            Some(invalid(
                "the device granted CMA past the end of the address space",
            ))
        } else {
            None
        };
        if let Some(refused) = refused {
            // The device has allocated it, so it has to be returned.
            return Err(
                match s.checked(Op::Free, base.to_le_bytes(), Payload::None) {
                    Ok(_) => refused,
                    Err(err) => err.with_context(format!(
                        "{refused}; the unusable CMA grant could not be returned"
                    )),
                },
            );
        }
        let handle = Cma {
            session: self.session_id,
            generation,
            bytes,
            base,
        };
        s.cma = Some(handle);
        Ok(handle)
    }

    fn write(&self, cma: Cma, offset: u64, bytes: &[u8]) -> Result<()> {
        let mut s = self.session()?;
        let base = s.span(cma, offset, bytes.len())?;
        let mut at = offset;
        for part in bytes.chunks(MAX_WRITE_BYTES) {
            s.checked(
                Op::Write,
                cma_io(base, at, part.len()),
                Payload::Write(part),
            )?;
            at += part.len() as u64;
        }
        Ok(())
    }

    fn read(&self, cma: Cma, offset: u64, bytes: &mut [u8]) -> Result<()> {
        let mut s = self.session()?;
        let base = s.span(cma, offset, bytes.len())?;
        if !bytes.is_empty() {
            let len = bytes.len();
            let sent = cma_io(base, offset, len);
            let reply = s.checked(Op::Read, sent, Payload::Read(bytes))?;
            // The reply has to describe this transfer.
            if reply[8..] != sent[8..] {
                let [arrived, at, from] = [8, 16, 24].map(|i| u64::from_le_bytes(get(&reply, i)));
                return Err(IoctlError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!(
                        "the read of {len} bytes at {base:#x}+{offset:#x} came back as {arrived} \
                         bytes at {from:#x}+{at:#x}"
                    ),
                )));
            }
        }
        Ok(())
    }

    fn lock(&self) -> Result<Lease> {
        if !self.supports_programs() {
            return Err(invalid("USB NPU stick execution is unqualified"));
        }
        let mut s = self.session()?;
        s.available()?;
        if s.phase != Phase::Idle || s.cma.is_none() {
            return Err(invalid(
                "core lease requires an idle session with a CMA grant",
            ));
        }
        let lease = Lease(self.session_id, s.generation()?);
        let selection = s.checked(Op::Lock, [0; 13], Payload::None)?;
        match selection[12] {
            1 => {}
            0 => {
                // The request was answered, so it is undone even without a selected core.
                s.checked(Op::Unlock, get::<4>(&selection, 8), Payload::None)?;
                return Err(IoctlError::CoreBusy);
            }
            _ => {
                s.phase = Phase::Quarantined;
                return Err(invalid("unknown USB NPU stick lock reply"));
            }
        }
        // Bytes 0 to 7 count the locks taken, which nothing here depends on.
        s.core = get(&selection, 8);
        s.phase = Phase::Locked(lease);
        Ok(lease)
    }

    fn load(&self, lease: Lease, loader: &[u8], rmem: &[u8]) -> Result<()> {
        let mut s = self.session()?;
        if !matches!(s.phase, Phase::Locked(owner) | Phase::Loaded(owner) if lease == owner) {
            return Err(invalid("load requires the current USB NPU stick core lease"));
        }
        if loader.len() != 128 || rmem.len() > 256 || !rmem.len().is_multiple_of(4) {
            return Err(invalid("invalid USB NPU stick loader or RMEM extent"));
        }
        for (area, data) in [(1u32, loader), (5, rmem)] {
            if data.is_empty() {
                continue;
            }
            let mut arg = [0; 32];
            put(&mut arg, 8, &(data.len() as u64).to_le_bytes());
            put(&mut arg, 24, &s.core);
            put(&mut arg, 28, &area.to_le_bytes());
            s.checked(Op::WriteLocal, arg, Payload::Write(data))?;
        }
        s.phase = Phase::Loaded(lease);
        Ok(())
    }

    fn start(&self, lease: Lease) -> Result<Submission> {
        let mut s = self.session()?;
        if s.phase != Phase::Loaded(lease) {
            return Err(invalid(
                "start requires a loaded lease with no unread completion",
            ));
        }
        let submission = Submission(lease, s.generation()?);
        // Commit to a single POST before entering the kernel. Even an interrupted or lost
        // acknowledgement can correspond to an executing program.
        s.phase = Phase::Quarantined;
        let core = s.core;
        s.checked(Op::Start, core, Payload::None)?;
        s.phase = Phase::Awaiting(submission);
        Ok(submission)
    }

    fn wait(&self, submission: Submission, timeout_ms: u64) -> Result<()> {
        let mut s = self.session()?;
        if s.phase != Phase::Awaiting(submission) || !(1..=MAX_WAIT_MS).contains(&timeout_ms) {
            return Err(invalid(
                "wait requires the outstanding USB NPU stick submission and a bounded timeout",
            ));
        }
        let mut arg = [0; 12];
        put(&mut arg, 0, &timeout_ms.to_le_bytes());
        put(&mut arg, 8, &s.core);
        s.phase = Phase::Quarantined;
        s.checked(Op::Wait, arg, Payload::None)?;
        s.phase = Phase::Loaded(submission.0);
        Ok(())
    }

    fn unlock(&self, lease: Lease) -> Result<()> {
        let mut s = self.session()?;
        if !matches!(s.phase, Phase::Locked(owner) | Phase::Loaded(owner) if lease == owner) {
            return Err(invalid("unlock requires a quiescent USB NPU stick core lease"));
        }
        let core = s.core;
        s.checked(Op::Unlock, core, Payload::None)?;
        s.phase = Phase::Idle;
        Ok(())
    }

    fn release(&self, cma: Cma) -> Result<()> {
        let mut s = self.session()?;
        if s.phase != Phase::Idle {
            return Err(invalid("release requires an idle USB NPU stick session"));
        }
        let base = s.span(cma, 0, 0)?;
        s.checked(Op::Free, base.to_le_bytes(), Payload::None)?;
        s.cma = None;
        Ok(())
    }
}

fn pcie_only<T>() -> Result<T> {
    Err(invalid(
        "this operation requires the PCIe NPU card PCIe device interface",
    ))
}

impl<T: Calls> Npu40Device for Usb<T> {
    fn backend_name(&self) -> &'static str {
        if self.simulator {
            "npu40_usb-mock"
        } else {
            "npu40_usb"
        }
    }
    fn npu40u_usb(&self) -> Option<&dyn Npu40uDevice> {
        Some(self)
    }
    fn driver_info(&self) -> Result<DriverInfo> {
        pcie_only()
    }
    fn fast_info(&self) -> Result<Option<FastInfo>> {
        Ok(None)
    }
    fn telemetry(&self) -> Result<HardwareTelemetry> {
        pcie_only()
    }
    fn alloc_ddr(&self, _: u64, _: u8, _: Option<u64>) -> Result<u64> {
        pcie_only()
    }
    fn free_ddr(&self, _: u64) -> Result<()> {
        pcie_only()
    }
    fn dma_write(&self, _: u64, _: &[u8]) -> Result<()> {
        pcie_only()
    }
    fn dma_read(&self, _: u64, _: &mut [u8]) -> Result<()> {
        pcie_only()
    }
    fn dma_pin(&self, _: u64, _: u64, _: DmaDirection) -> Result<()> {
        pcie_only()
    }
    fn dma_unpin(&self, _: u64, _: u64, _: DmaDirection) -> Result<()> {
        pcie_only()
    }
    fn lock_cores(&self, _: CoreSelection, _: LockCoreMode) -> Result<CoreLockGrant> {
        pcie_only()
    }
    fn unlock_cores(&self, _: CoreSelection) -> Result<()> {
        pcie_only()
    }
    fn post_infer(&self, _: CoreSelection) -> Result<()> {
        pcie_only()
    }
    fn post_infer_cq(&self, _: CoreSelection, _: u32) -> Result<()> {
        pcie_only()
    }
    fn wait_done(&self, _: CoreSelection, _: u64) -> Result<()> {
        pcie_only()
    }
    fn process_snapshots(&self) -> Result<Vec<ProcessInfo>> {
        pcie_only()
    }
}
