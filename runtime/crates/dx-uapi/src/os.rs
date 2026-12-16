// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Device and host OS operations used by the runtime.
//!
//! * [`Device`] owns the `/dev/dxrt0` descriptor, the execution-ABI-3 mapping and all
//!   host DMA buffers. Raw host addresses reach the kernel only through its methods,
//!   which derive them from memory the device owns and check every extent first. The
//!   kernel writes host memory only while one of these ioctls runs, and each such call
//!   takes `&mut self`, so no Rust reference into that memory is alive at the time.
//!   Fields drop in order: mapping, descriptor, then buffers (closing the descriptor
//!   releases the driver's buffer registrations before the memory is freed).
//! * [`MappedFile`] is a read-only private file mapping. Like any file mapping it
//!   assumes nobody truncates the file while it is mapped.
//!   [`Device::submit`] starts a plan that keeps running after the ioctl returns; the
//!   [`Submitted`] guard it returns holds `&mut Device` until `EXEC_WAIT` has returned.
//! * [`thread_cpu_time`] reads `CLOCK_THREAD_CPUTIME_ID`; [`process_cpu_time`] reads
//!   `CLOCK_PROCESS_CPUTIME_ID` (all threads summed); [`set_cpu_affinity`] and
//!   [`memlock_limit`] wrap `sched_setaffinity` and `getrlimit`.
//! * [`sincosf`] calls the C library so the result matches C++ code that GCC lowers
//!   to `sincosf`.
#![allow(unsafe_code)]

use crate::abi::{
    Capabilities, CapabilitiesV2, Chain, Command, DXRT_IOCTL_EXEC_BATCH, DXRT_IOCTL_EXEC_CHAIN, DXRT_IOCTL_EXEC_SUBMIT,
    DXRT_IOCTL_EXEC_SYNC, DXRT_IOCTL_EXEC_WAIT, DXRT_IOCTL_FAST_CAPS, DXRT_IOCTL_FAST_CAPS_V2, DXRT_IOCTL_FAST_PLAN,
    DXRT_IOCTL_MESSAGE, DeviceInfo, Direction, Memory, Message, Plan, Registration, Request, Response, Transfer,
};
use core::ffi::c_void;
use core::ptr::NonNull;
use std::alloc::{Layout, alloc, alloc_zeroed, dealloc};
use std::io;
use std::os::fd::{AsRawFd, OwnedFd};
#[cfg(target_os = "linux")]
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
#[cfg(target_os = "linux")]
use std::{ffi::CString, os::fd::FromRawFd};

#[cfg(target_os = "linux")]
fn cpath(path: &Path) -> io::Result<CString> {
    CString::new(path.as_os_str().as_bytes()).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))
}

fn host_page() -> io::Result<usize> {
    // SAFETY: sysconf has no memory-safety preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(page).ok().filter(|&p| p > 0).ok_or_else(|| io::Error::other("cannot determine host page size"))
}

/// Host page size reported by the kernel.
pub fn page_size() -> io::Result<usize> {
    host_page()
}

/// Page-aligned, zero-initialised buffer used for DMA. Buffers >= 1 MiB are
/// allocated via 2 MiB-aligned anonymous `mmap` + `MADV_HUGEPAGE` before faulting
/// so dxm1-open 3.2.0 polled SG eDMA coalesces transfers into 2 MiB hugepages.
#[derive(Debug)]
pub struct DmaBuffer {
    ptr: NonNull<u8>,
    layout: Layout,
    mmap_len: usize,
}

// SAFETY: the buffer is uniquely owned heap/mmap memory.
unsafe impl Send for DmaBuffer {}

impl DmaBuffer {
    pub fn new(bytes: usize) -> io::Result<Self> {
        let size = bytes.max(1);
        let layout =
            Layout::from_size_align(size, host_page()?).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        const HP: usize = 2 << 20;
        if size >= (1 << 20)
            && let Some(rounded) = size.checked_add(HP - 1).map(|n| n & !(HP - 1))
            && let Some(total) = rounded.checked_add(HP)
        {
            // SAFETY: fresh private anonymous mapping.
            let raw = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    total,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw != libc::MAP_FAILED {
                let base = raw as usize;
                let aligned = (base + HP - 1) & !(HP - 1);
                let prefix = aligned - base;
                // SAFETY: trim unaligned head/tail outside the 2 MiB-aligned region.
                unsafe {
                    if prefix > 0 {
                        libc::munmap(raw, prefix);
                    }
                    let suffix = total - prefix - rounded;
                    if suffix > 0 {
                        libc::munmap((aligned + rounded) as *mut c_void, suffix);
                    }
                    #[cfg(target_os = "linux")]
                    libc::madvise(aligned as *mut c_void, rounded, libc::MADV_HUGEPAGE);
                    core::ptr::write_bytes(aligned as *mut u8, 0, size);
                }
                let ptr = NonNull::new(aligned as *mut u8).expect("aligned mmap address is non-null");
                return Ok(Self { ptr, layout, mmap_len: rounded });
            }
        }
        // SAFETY: the layout has a non-zero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(ptr).ok_or_else(|| io::Error::from(io::ErrorKind::OutOfMemory))?;
        Ok(Self { ptr, layout, mmap_len: 0 })
    }

    /// A zeroed 2 MiB-aligned buffer with a length rounded to 2 MiB. On Linux,
    /// advise `MADV_HUGEPAGE` before the first write for short polled SG lists.
    pub fn huge(bytes: usize) -> io::Result<Self> {
        const HUGE: usize = 2 << 20;
        let span = bytes.max(1).div_ceil(HUGE) * HUGE;
        let layout = Layout::from_size_align(span, HUGE).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        // SAFETY: the layout has a non-zero size.
        let ptr = NonNull::new(unsafe { alloc(layout) }).ok_or_else(|| io::Error::from(io::ErrorKind::OutOfMemory))?;
        // Owned from here, so an error below frees it; nothing reads it before the zeroing.
        let buffer = Self { ptr, layout, mmap_len: 0 };
        // SAFETY: madvise on memory this buffer owns.
        #[cfg(target_os = "linux")]
        check(unsafe { libc::madvise(ptr.as_ptr().cast(), span, libc::MADV_HUGEPAGE) })?;
        // SAFETY: ptr is valid for `span` writable bytes.
        unsafe { core::ptr::write_bytes(ptr.as_ptr(), 0, span) };
        Ok(buffer)
    }

    pub fn len(&self) -> usize {
        self.layout.size()
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr owns `len` initialised bytes for the lifetime of self.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len()) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as above, with unique access through &mut self.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len()) }
    }

    fn address(&self, offset: usize, bytes: usize) -> Option<u64> {
        (offset.checked_add(bytes)? <= self.len())
            .then(|| self.ptr.as_ptr().wrapping_add(offset).expose_provenance() as u64)
    }
}

impl Drop for DmaBuffer {
    fn drop(&mut self) {
        if self.mmap_len > 0 {
            // SAFETY: mapped with this aligned pointer and rounded length in `new`.
            unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.mmap_len) };
        } else {
            // SAFETY: allocated with this layout in `new`.
            unsafe { dealloc(self.ptr.as_ptr(), self.layout) }
        }
    }
}

#[derive(Debug)]
struct Window {
    ptr: NonNull<u8>,
    bytes: usize,
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: the mapping was created with this address and length.
        unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.bytes) };
    }
}

/// Handle of a [`DmaBuffer`] owned by a [`Device`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BufferId(usize);

/// Host side of a transfer: a byte offset into an owned buffer or into the mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Host {
    Buffer(BufferId, usize),
    Window(usize),
}

/// The `/dev/dxrt0` descriptor together with the host memory the driver may touch.
#[derive(Debug)]
pub struct Device {
    window: Option<Window>,
    /// `None` after [`Device::submit_and_close`]; later calls then fail with EBADF.
    file: Option<OwnedFd>,
    buffers: Vec<DmaBuffer>,
    /// Plan slot started via `EXEC_SUBMIT` and not yet completed by `EXEC_WAIT`.
    in_flight: Option<u32>,
}

impl Drop for Device {
    fn drop(&mut self) {
        if let Some(slot) = self.in_flight
            && self.wait_slot(slot).is_ok()
        {
            self.in_flight = None;
        }
    }
}

// SAFETY: the raw pointers refer to memory owned by this value.
unsafe impl Send for Device {}

fn check(rc: libc::c_int) -> io::Result<()> {
    if rc < 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
}

impl Device {
    /// Open the device node read-write with close-on-exec.
    #[cfg(target_os = "linux")]
    pub fn open(path: &Path) -> io::Result<Self> {
        // SAFETY: `PR_SET_TIMERSLACK` takes scalar arguments only (sets 1 ns slack on the current thread).
        unsafe {
            libc::prctl(libc::PR_SET_TIMERSLACK, 1, 0, 0, 0);
        }
        let name = cpath(path)?;
        // SAFETY: name is a valid NUL-terminated string.
        let fd = unsafe { libc::open(name.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        check(fd)?;
        // SAFETY: fd is a fresh descriptor we own.
        let file = unsafe { OwnedFd::from_raw_fd(fd) };
        Ok(Self { window: None, file: Some(file), buffers: Vec::new(), in_flight: None })
    }

    /// Device I/O requires the Linux DX-M1 driver.
    #[cfg(target_os = "macos")]
    pub fn open(_path: &Path) -> io::Result<Self> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "the DX-M1 driver requires Linux"))
    }

    fn fd(&self) -> libc::c_int {
        self.file.as_ref().map_or(-1, AsRawFd::as_raw_fd)
    }

    /// Currently in-flight async plan slot, if any.
    pub fn in_flight(&self) -> Option<u32> {
        self.in_flight
    }

    fn ensure_idle(&self) -> io::Result<()> {
        if self.in_flight.is_some() {
            return Err(io::Error::new(io::ErrorKind::WouldBlock, "DMA plan already in flight"));
        }
        Ok(())
    }

    /// Take the advisory exclusive lock without blocking.
    pub fn try_lock(&self) -> io::Result<()> {
        // SAFETY: flock on an owned descriptor.
        check(unsafe { libc::flock(self.fd(), libc::LOCK_EX | libc::LOCK_NB) })
    }

    /// # Safety
    /// `data` must be valid for whatever the driver reads or writes for `cmd`.
    unsafe fn message(&self, cmd: Command, sub_cmd: i32, data: *mut c_void, size: u32) -> io::Result<()> {
        let mut message = Message { cmd: cmd as i32, sub_cmd, data, size };
        // SAFETY: message is a valid DXRT_IOCTL_MESSAGE argument; data per the caller.
        check(unsafe { libc::ioctl(self.fd(), DXRT_IOCTL_MESSAGE as _, &mut message as *mut Message) })
    }

    /// IDENTIFY. The driver fills a mailbox whose stable prefix is [`DeviceInfo`].
    pub fn identify(&self) -> io::Result<DeviceInfo> {
        let mut mailbox = [0u32; 1000];
        // SAFETY: the driver writes at most the 4000-byte mailbox.
        unsafe { self.message(Command::Identify, 0, mailbox.as_mut_ptr().cast(), 0)? };
        Ok(DeviceInfo::from_mailbox(&mailbox))
    }

    /// RECOVERY: reboot the firmware. A fenced device refuses every other message, so this
    /// is sent without IDENTIFY first.
    pub fn recovery(&self) -> io::Result<()> {
        // SAFETY: RECOVERY carries no payload; the driver reads nothing through `data`.
        unsafe { self.message(Command::Recovery, 0, std::ptr::null_mut(), 0) }
    }

    /// SCHEDULE add or remove for the given bound.
    pub fn schedule(&self, sub_cmd: i32, bound: u32) -> io::Result<()> {
        let mut bound = bound;
        // SAFETY: the driver reads one u32.
        unsafe { self.message(Command::Schedule, sub_cmd, (&mut bound as *mut u32).cast(), 4) }
    }

    /// FAST_CAPS. Errors carry the driver errno so callers can detect old drivers.
    pub fn fast_caps(&self) -> io::Result<Capabilities> {
        let mut caps = Capabilities::default();
        // SAFETY: the driver writes one Capabilities record.
        check(unsafe { libc::ioctl(self.fd(), DXRT_IOCTL_FAST_CAPS as _, &mut caps as *mut Capabilities) })?;
        Ok(caps)
    }

    /// FAST_CAPS_V2 (dxm1-open 3.2+). Older drivers fail with ENOTTY, EINVAL or EOPNOTSUPP.
    pub fn fast_caps_v2(&self) -> io::Result<CapabilitiesV2> {
        let mut ext = CapabilitiesV2::default();
        // SAFETY: the driver writes one CapabilitiesV2 record.
        check(unsafe { libc::ioctl(self.fd(), DXRT_IOCTL_FAST_CAPS_V2 as _, &mut ext as *mut CapabilitiesV2) })?;
        Ok(ext)
    }

    /// Map the execution window. Fails with the driver errno, leaving no mapping.
    pub fn map_window(&mut self, bytes: usize) -> io::Result<()> {
        self.ensure_idle()?;
        if self.window.is_some() || bytes == 0 {
            return Err(io::Error::from(io::ErrorKind::InvalidInput));
        }
        // SAFETY: a fresh shared mapping of the device; the kernel validates the length.
        let p = unsafe {
            libc::mmap(core::ptr::null_mut(), bytes, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, self.fd(), 0)
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let ptr = NonNull::new(p.cast::<u8>()).ok_or_else(|| io::Error::other("null mapping"))?;
        self.window = Some(Window { ptr, bytes });
        Ok(())
    }

    pub fn window_len(&self) -> usize {
        self.window.as_ref().map_or(0, |w| w.bytes)
    }

    pub fn window(&self) -> &[u8] {
        assert!(self.in_flight.is_none(), "cannot read DMA window while plan is in flight");
        match &self.window {
            // SAFETY: the mapping is readable and only the driver writes it, during
            // ioctls that require &mut self (and no async plan is in flight).
            Some(w) => unsafe { core::slice::from_raw_parts(w.ptr.as_ptr(), w.bytes) },
            None => &[],
        }
    }

    pub fn window_mut(&mut self) -> &mut [u8] {
        assert!(self.in_flight.is_none(), "cannot write DMA window while plan is in flight");
        match &mut self.window {
            // SAFETY: as above, with unique access through &mut self and no in-flight plan.
            Some(w) => unsafe { core::slice::from_raw_parts_mut(w.ptr.as_ptr(), w.bytes) },
            None => &mut [],
        }
    }

    /// Allocate a page-aligned zeroed buffer owned by this device.
    pub fn alloc(&mut self, bytes: usize) -> io::Result<BufferId> {
        self.buffers.push(DmaBuffer::new(bytes)?);
        Ok(BufferId(self.buffers.len() - 1))
    }

    /// Allocate a zeroed buffer backed by transparent huge pages ([`DmaBuffer::huge`]).
    pub fn alloc_huge(&mut self, bytes: usize) -> io::Result<BufferId> {
        self.buffers.push(DmaBuffer::huge(bytes)?);
        Ok(BufferId(self.buffers.len() - 1))
    }

    /// Number of buffers this device owns.
    pub fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    pub fn buffer(&self, id: BufferId) -> &[u8] {
        assert!(self.in_flight.is_none(), "cannot read DMA buffer while plan is in flight");
        self.buffers[id.0].as_slice()
    }

    pub fn buffer_mut(&mut self, id: BufferId) -> &mut [u8] {
        assert!(self.in_flight.is_none(), "cannot write DMA buffer while plan is in flight");
        self.buffers[id.0].as_mut_slice()
    }

    fn address(&self, host: Host, bytes: usize) -> io::Result<u64> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "host DMA range outside its buffer");
        match host {
            Host::Buffer(id, offset) => {
                self.buffers.get(id.0).and_then(|b| b.address(offset, bytes)).ok_or_else(invalid)
            }
            Host::Window(offset) => {
                let w = self.window.as_ref().ok_or_else(invalid)?;
                if offset.checked_add(bytes).is_none_or(|end| end > w.bytes) {
                    return Err(invalid());
                }
                Ok(w.ptr.as_ptr().wrapping_add(offset).expose_provenance() as u64)
            }
        }
    }

    /// REGISTER_BUFFER for a whole owned buffer.
    pub fn register(&mut self, id: BufferId, bytes: usize, dir: Direction) -> io::Result<()> {
        self.ensure_idle()?;
        let addr = self.address(Host::Buffer(id, 0), bytes)?;
        let mut reg = Registration { addr, size: bytes as u64, dir, reserved: 0 };
        // SAFETY: the driver reads the record and pins the owned buffer until close.
        unsafe { self.message(Command::RegisterBuffer, 0, (&mut reg as *mut Registration).cast(), 24) }
    }

    fn transfer(&mut self, cmd: Command, data: u64, base: u64, offset: u32, size: u32) -> io::Result<()> {
        let mut t = Transfer { memory: Memory { data, base, offset, size }, ch: 0 };
        // SAFETY: data covers `size` bytes of owned or borrowed memory (checked by callers).
        unsafe { self.message(cmd, 0, (&mut t as *mut Transfer).cast(), 0) }
    }

    /// WRITE_MEM from owned host memory to device memory.
    pub fn write_mem(&mut self, host: Host, base: u64, offset: u32, size: u32) -> io::Result<()> {
        self.ensure_idle()?;
        let data = self.address(host, size as usize)?;
        self.transfer(Command::WriteMem, data, base, offset, size)
    }

    /// READ_MEM from device memory into owned host memory.
    pub fn read_mem(&mut self, host: Host, base: u64, offset: u32, size: u32) -> io::Result<()> {
        self.ensure_idle()?;
        let data = self.address(host, size as usize)?;
        self.transfer(Command::ReadMem, data, base, offset, size)
    }

    /// WRITE_MEM from a borrowed slice (the driver only reads it).
    pub fn write_mem_from(&mut self, src: &[u8], base: u64, offset: u32) -> io::Result<()> {
        self.ensure_idle()?;
        let size = u32::try_from(src.len()).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        let data = src.as_ptr().expose_provenance() as u64;
        self.transfer(Command::WriteMem, data, base, offset, size)
    }

    /// Legacy submission: `WRITE_INPUT_DMA_CH0` (transfer and submit) or `NPU_RUN_REQ`.
    /// The request's host addresses are replaced with checked owned ranges.
    /// One legacy request: submit with `cmd` (WRITE_INPUT_DMA_CH0 or NPU_RUN_REQ), then wait
    /// for its completion with READ_OUTPUT_DMA_CH0. The output DMA started by the submit lands
    /// before the read returns, so both run in this one `&mut self` call and no Rust
    /// reference into the output buffer can be alive meanwhile. Errors name the command.
    pub fn run_legacy(
        &mut self,
        cmd: Command,
        request: &Request,
        input: Host,
        output: Host,
    ) -> Result<Response, (Command, io::Error)> {
        if !matches!(cmd, Command::WriteInputDmaCh0 | Command::NpuRunReq) {
            return Err((cmd, io::Error::from(io::ErrorKind::InvalidInput)));
        }
        self.ensure_idle().map_err(|e| (cmd, e))?;
        let mut r = *request;
        r.input.data = self.address(input, r.input.size as usize).map_err(|e| (cmd, e))?;
        r.output.data = self.address(output, r.output.size as usize).map_err(|e| (cmd, e))?;
        // SAFETY: the driver reads the request, reads the input range and later writes
        // the output range; both are owned by self and outlive the descriptor.
        unsafe { self.message(cmd, 0, (&mut r as *mut Request).cast(), 120) }.map_err(|e| (cmd, e))?;
        let mut response = Response::default();
        // SAFETY: the driver writes one Response record (the zero first word selects channel 0).
        unsafe { self.message(Command::ReadOutputDmaCh0, 0, (&mut response as *mut Response).cast(), 40) }
            .map_err(|e| (Command::ReadOutputDmaCh0, e))?;
        Ok(response)
    }

    /// FAST_PLAN. With `io`, the plan copies from and to owned buffers; otherwise it
    /// uses the mapping.
    pub fn install_plan(&mut self, plan: &Plan, io: Option<(Host, Host)>) -> io::Result<()> {
        self.ensure_idle()?;
        let mut p = *plan;
        p.input_va = 0;
        p.output_va = 0;
        if let Some((input, output)) = io {
            let count = (p.count as usize).clamp(1, p.graph.len());
            let read: u64 = p.graph[..count - 1].iter().map(|g| u64::from(g.output_arena)).sum::<u64>()
                + u64::from(p.graph[count - 1].output_bytes);
            p.input_va = self.address(input, p.input_bytes as usize)?;
            p.output_va = self.address(output, read as usize)?;
        }
        // SAFETY: the driver reads the plan and keeps the owned addresses until close.
        check(unsafe { libc::ioctl(self.fd(), DXRT_IOCTL_FAST_PLAN as _, &mut p as *mut Plan) })
    }

    /// EXEC_SYNC or EXEC_BATCH for an installed plan slot. Writes the mapping and,
    /// for buffer plans, the plan's owned output range.
    pub fn exec(&mut self, slot: u32, batch: bool) -> io::Result<()> {
        self.ensure_idle()?;
        let cmd = if batch { DXRT_IOCTL_EXEC_BATCH } else { DXRT_IOCTL_EXEC_SYNC };
        // SAFETY: the argument is a plain integer slot.
        check(unsafe { libc::ioctl(self.fd(), cmd as _, slot as libc::c_ulong) })
    }

    /// EXEC_CHAIN (dxm1-open 3.2): run installed plans in order, each reading the previous
    /// output on the device. Writes the mapping and the last plan's output range.
    pub fn exec_chain(&mut self, chain: &Chain) -> io::Result<()> {
        self.ensure_idle()?;
        let mut c = *chain;
        // SAFETY: the driver reads one Chain record.
        check(unsafe { libc::ioctl(self.fd(), DXRT_IOCTL_EXEC_CHAIN as _, &mut c as *mut Chain) })
    }

    fn submit_slot(&self, slot: u32) -> io::Result<()> {
        // SAFETY: the argument is a plain integer slot.
        check(unsafe { libc::ioctl(self.fd(), DXRT_IOCTL_EXEC_SUBMIT as _, slot as libc::c_ulong) })
    }

    fn wait_slot(&self, slot: u32) -> io::Result<()> {
        // SAFETY: the argument is a plain integer slot.
        check(unsafe { libc::ioctl(self.fd(), DXRT_IOCTL_EXEC_WAIT as _, slot as libc::c_ulong) })
    }

    /// EXEC_SUBMIT for an installed plan slot (dxm1-open 3.2+ async execution).
    /// Marks `slot` as in-flight; all host DMA window/buffer access and new submissions
    /// are rejected until [`Device::exec_wait`] completes (and [`Drop`] drains the slot).
    pub fn exec_submit(&mut self, slot: u32) -> io::Result<()> {
        self.ensure_idle()?;
        self.submit_slot(slot)?;
        self.in_flight = Some(slot);
        Ok(())
    }

    /// EXEC_WAIT for the in-flight plan slot (dxm1-open 3.2+ async execution).
    /// Clears the in-flight guard once the driver confirms completion.
    pub fn exec_wait(&mut self, slot: u32) -> io::Result<()> {
        if self.in_flight != Some(slot) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "no matching in-flight plan"));
        }
        let res = self.wait_slot(slot);
        if res.is_ok() {
            self.in_flight = None;
        }
        res
    }

    /// EXEC_SUBMIT (dxm1-open 3.2): start an installed plan and return while it runs. The
    /// device writes the mapping and the plan's output range until `EXEC_WAIT` returns, so
    /// the returned guard keeps the device borrowed and marked in-flight until then.
    pub fn submit(&mut self, slot: u32) -> io::Result<Submitted<'_>> {
        self.ensure_idle()?;
        self.submit_slot(slot)?;
        self.in_flight = Some(slot);
        Ok(Submitted { device: self, slot, waited: false })
    }

    /// Submit a plan and close the descriptor while it may still run, then unmap the window.
    /// The driver flushes on close and drains the plan when the mapping releases the file;
    /// the buffers stay owned until the device is dropped.
    pub fn submit_and_close(&mut self, slot: u32) -> io::Result<()> {
        self.ensure_idle()?;
        let submitted = self.submit_slot(slot);
        self.file = None;
        self.window = None;
        submitted
    }
}

/// A plan started by [`Device::submit`]. [`Submitted::wait`] or dropping the guard sends
/// `EXEC_WAIT`, which returns once the plan has finished or the session has ended.
#[must_use = "dropping the guard waits for the plan"]
#[derive(Debug)]
pub struct Submitted<'a> {
    device: &'a mut Device,
    slot: u32,
    waited: bool,
}

impl Submitted<'_> {
    /// Wait for the plan (`EXEC_WAIT`).
    pub fn wait(mut self) -> io::Result<()> {
        self.waited = true;
        let res = self.device.wait_slot(self.slot);
        if res.is_ok() {
            self.device.in_flight = None;
        }
        res
    }
}

impl Drop for Submitted<'_> {
    fn drop(&mut self) {
        if !self.waited && self.device.wait_slot(self.slot).is_ok() {
            self.device.in_flight = None;
        }
    }
}

/// Read-only private mapping of a whole regular file.
#[derive(Debug)]
pub struct MappedFile {
    ptr: NonNull<u8>,
    bytes: usize,
}

// SAFETY: the mapping is read-only.
unsafe impl Send for MappedFile {}
unsafe impl Sync for MappedFile {}

impl MappedFile {
    /// Map `path`, which must be exactly `bytes` long.
    pub fn open(path: &Path, bytes: usize) -> io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len();
        if len != bytes as u64 || bytes == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "unexpected file size"));
        }
        // SAFETY: read-only private mapping of an open regular file.
        let p = unsafe {
            libc::mmap(core::ptr::null_mut(), bytes, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), 0)
        };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let ptr = NonNull::new(p.cast::<u8>()).ok_or_else(|| io::Error::other("null mapping"))?;
        Ok(Self { ptr, bytes })
    }

    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: the mapping is readable for its length while self lives.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.bytes) }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        // SAFETY: created with this address and length.
        unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.bytes) };
    }
}

/// CPU time consumed by the calling thread.
pub fn thread_cpu_time() -> io::Result<std::time::Duration> {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: t is a valid timespec.
    check(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) })?;
    Ok(std::time::Duration::new(t.tv_sec as u64, t.tv_nsec as u32))
}

/// CPU time consumed across all threads in the process (user + system, including worker pools).
pub fn process_cpu_time() -> io::Result<std::time::Duration> {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: t is a valid timespec.
    check(unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) })?;
    Ok(std::time::Duration::new(t.tv_sec as u64, t.tv_nsec as u32))
}

/// Pin the calling thread to `cpu`.
#[cfg(target_os = "linux")]
pub fn set_cpu_affinity(cpu: usize) -> io::Result<()> {
    if cpu >= libc::CPU_SETSIZE as usize {
        return Err(io::Error::from(io::ErrorKind::InvalidInput));
    }
    // SAFETY: cpu_set_t is plain data; all zero is the empty set.
    let mut set: libc::cpu_set_t = unsafe { core::mem::zeroed() };
    // SAFETY: cpu is below CPU_SETSIZE.
    unsafe { libc::CPU_SET(cpu, &mut set) };
    // SAFETY: set is a valid cpu_set_t of the size passed.
    check(unsafe { libc::sched_setaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &set) })
}

/// Pinning a thread to an individual CPU requires Linux.
#[cfg(target_os = "macos")]
pub fn set_cpu_affinity(_cpu: usize) -> io::Result<()> {
    Err(io::Error::from(io::ErrorKind::Unsupported))
}

/// Current `RLIMIT_MEMLOCK` soft limit in bytes.
pub fn memlock_limit() -> io::Result<u64> {
    let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: limit is a valid rlimit.
    check(unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) })?;
    Ok(limit.rlim_cur)
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    #[link_name = "sincosf"]
    fn c_sincosf(x: f32, sine: *mut f32, cosine: *mut f32);
}

/// `(sinf(x), cosf(x))` from the C library's `sincosf`.
#[cfg(target_os = "linux")]
pub fn sincosf(x: f32) -> (f32, f32) {
    let (mut s, mut c) = (0.0f32, 0.0f32);
    // SAFETY: both outputs are valid f32 locations.
    unsafe { c_sincosf(x, &mut s, &mut c) };
    (s, c)
}

/// Sine and cosine for host-only execution on macOS.
#[cfg(target_os = "macos")]
pub fn sincosf(x: f32) -> (f32, f32) {
    x.sin_cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dma_buffer_is_aligned_and_zeroed() {
        let b = DmaBuffer::new(10_000).unwrap();
        assert_eq!(b.as_slice().as_ptr() as usize % page_size().unwrap(), 0);
        assert!(b.as_slice().iter().all(|&x| x == 0));
        assert!(b.address(9_000, 1_001).is_none() && b.address(9_000, 1_000).is_some());
    }

    #[test]
    fn huge_buffer_is_rounded_and_zeroed() {
        let b = DmaBuffer::huge(3 << 20).unwrap();
        assert_eq!((b.len(), b.as_slice().as_ptr() as usize % (2 << 20)), (4 << 20, 0));
        assert!(b.as_slice().iter().all(|&x| x == 0));
    }

    #[test]
    fn sincos_matches_libm() {
        for x in [0.0f32, 0.5, 1.0, 100.0, 12_345.678] {
            let (s, c) = sincosf(x);
            assert!((s - x.sin()).abs() <= f32::EPSILON && (c - x.cos()).abs() <= f32::EPSILON);
        }
    }

    #[test]
    fn in_flight_guard_blocks_overlapping_submit_and_mismatched_wait() {
        let mut dev = Device { window: None, file: None, buffers: Vec::new(), in_flight: Some(3) };
        assert_eq!(dev.in_flight(), Some(3));
        assert_eq!(dev.exec_submit(3).unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert_eq!(dev.exec(3, false).unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert_eq!(dev.submit(3).unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert_eq!(dev.exec_wait(4).unwrap_err().kind(), io::ErrorKind::InvalidInput);
        // Mismatched wait must not clear the in-flight guard.
        assert_eq!(dev.in_flight(), Some(3));
        // Wait on closed test fd fails with EBADF and preserves in_flight until completion.
        assert!(dev.exec_wait(3).is_err());
        assert_eq!(dev.in_flight(), Some(3));
    }

    #[test]
    #[should_panic(expected = "in flight")]
    fn in_flight_guard_blocks_window_read() {
        let dev = Device { window: None, file: None, buffers: Vec::new(), in_flight: Some(1) };
        let _ = dev.window();
    }

    #[test]
    #[should_panic(expected = "in flight")]
    fn in_flight_guard_blocks_window_write() {
        let mut dev = Device { window: None, file: None, buffers: Vec::new(), in_flight: Some(1) };
        let _ = dev.window_mut();
    }

    #[test]
    #[should_panic(expected = "in flight")]
    fn in_flight_guard_blocks_buffer_read() {
        let dev = Device { window: None, file: None, buffers: vec![DmaBuffer::new(4096).unwrap()], in_flight: Some(1) };
        let _ = dev.buffer(BufferId(0));
    }

    #[test]
    #[should_panic(expected = "in flight")]
    fn in_flight_guard_blocks_buffer_write() {
        let mut dev =
            Device { window: None, file: None, buffers: vec![DmaBuffer::new(4096).unwrap()], in_flight: Some(1) };
        let _ = dev.buffer_mut(BufferId(0));
    }

    #[test]
    fn submitted_drop_keeps_in_flight_on_wait_error() {
        let mut dev = Device { window: None, file: None, buffers: Vec::new(), in_flight: Some(3) };
        {
            // Dropping without wait() invokes wait_slot(3) on closed test fd -> EBADF.
            let _guard = Submitted { device: &mut dev, slot: 3, waited: false };
        }
        // Failed wait inside Drop must leave in_flight set so DMA buffers cannot be reused.
        assert_eq!(dev.in_flight(), Some(3));
        assert_eq!(dev.exec_submit(3).unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert_eq!(dev.submit(3).unwrap_err().kind(), io::ErrorKind::WouldBlock);
    }

    #[test]
    fn process_cpu_time_counts_worker_threads() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};

        let stop = Arc::new(AtomicBool::new(false));
        let proc0 = process_cpu_time().unwrap();
        let thr0 = thread_cpu_time().unwrap();
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let s = Arc::clone(&stop);
                std::thread::spawn(move || {
                    let mut acc = 1u64;
                    while !s.load(Ordering::Relaxed) {
                        acc = acc.wrapping_mul(6364136223846793005).wrapping_add(1);
                        std::hint::black_box(acc);
                    }
                })
            })
            .collect();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(60) {
            std::thread::sleep(Duration::from_millis(10));
        }
        stop.store(true, Ordering::Relaxed);
        for w in workers {
            w.join().unwrap();
        }
        let proc_dt = process_cpu_time().unwrap().saturating_sub(proc0);
        let thr_dt = thread_cpu_time().unwrap().saturating_sub(thr0);
        assert!(
            proc_dt >= Duration::from_millis(25) && proc_dt > thr_dt.saturating_mul(2),
            "process_cpu_time ({proc_dt:?}) must include spinning worker threads (main thread only: {thr_dt:?})"
        );
    }
}
