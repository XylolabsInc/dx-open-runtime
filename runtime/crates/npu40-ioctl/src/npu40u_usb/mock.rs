// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use super::*;
use crate::MockMemorySpace;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Fault {
    LostStartReply,
    LateWaitReply,
    DisconnectOnWait,
    /// One byte less than requested.
    ShortGrant,
    /// The last byte does not arrive, and the reply says so.
    ShortRead,
    /// The device answers the lock request without selecting a core.
    LockNotSelected,
    /// The device refuses to take a grant back.
    FreeFails,
}

#[derive(Debug, Default, Clone, Copy, Eq, PartialEq)]
pub struct MockUsbStats {
    pub reserves: u64,
    pub releases: u64,
    pub writes: u64,
    pub reads: u64,
    pub locks: u64,
    pub imem_writes: u64,
    pub rmem_writes: u64,
    pub starts: u64,
    pub waits: u64,
    pub unlocks: u64,
    pub active_bytes: u64,
}

pub type OnStart = Arc<dyn Fn(&mut MockMemorySpace, u64) + Send + Sync>;

/// What the device holds when a program starts.
pub struct ProgramStart<'a> {
    pub memory: &'a mut MockMemorySpace,
    /// Device address and size of the grant of the session that starts.
    pub base: u64,
    pub bytes: u64,
    pub loader: &'a [u8; 128],
    pub rmem: &'a [u8],
}
type OnProgramStart = Arc<dyn Fn(ProgramStart<'_>) + Send + Sync>;

/// A stick in memory. Every [`MockNpu40u::open`] is one more session on the same device state,
/// as if another program had opened the node.
pub struct MockNpu40u {
    device: Arc<dyn Npu40Device>,
    state: Arc<Mutex<MockState>>,
}

const MOCK_BASE: u64 = 0x20000;
const PAGE: u64 = 4096;

struct Program {
    owner: u64,
    loader: Option<[u8; 128]>,
    rmem: Vec<u8>,
    pending: bool,
}

struct MockState {
    base: u64,
    capacity: u64,
    stats: MockUsbStats,
    memory: MockMemorySpace,
    /// Address of each grant, with the session that owns it and its size.
    grants: BTreeMap<u64, (u64, u64)>,
    running: Option<Program>,
    /// Cluster and core number the device reports for its only core.
    core: [u16; 2],
    detached: bool,
    fault: Option<Fault>,
    work: Option<OnProgramStart>,
    sessions: u64,
}

impl MockState {
    /// First free range of `bytes`, in whole pages.
    fn place(&self, bytes: u64) -> Option<u64> {
        let mut at = self.base;
        for (&start, &(_, len)) in &self.grants {
            if at.checked_add(bytes)? <= start {
                break;
            }
            // A grant of no bytes still takes its page.
            at = start.checked_add(len.max(1).checked_next_multiple_of(PAGE)?)?;
        }
        (at.checked_add(bytes)? <= self.base.checked_add(self.capacity)?).then_some(at)
    }

    fn free(&mut self, base: u64) {
        if let Some((_, bytes)) = self.grants.remove(&base) {
            self.stats.active_bytes -= bytes;
            self.memory.clear(base, bytes);
        }
    }

    fn owned(&self, session: u64, base: u64) -> Option<u64> {
        let &(owner, bytes) = self.grants.get(&base)?;
        (owner == session).then_some(bytes)
    }
}

impl MockNpu40u {
    pub fn new(capacity: u64) -> Result<Self> {
        Self::with_base(capacity, MOCK_BASE)
    }

    /// A device whose grants start at `base`.
    pub fn with_base(capacity: u64, base: u64) -> Result<Self> {
        if base == 0
            || base.checked_add(capacity).is_none()
            || u32::try_from(capacity.div_ceil(PAGE)).is_err()
        {
            return Err(invalid("a mock stick can't report this memory"));
        }
        let state = Arc::new(Mutex::new(MockState {
            base,
            capacity,
            stats: MockUsbStats::default(),
            memory: MockMemorySpace::default(),
            grants: BTreeMap::new(),
            running: None,
            core: [0; 2],
            detached: false,
            fault: None,
            work: None,
            sessions: 0,
        }));
        let device = connect(&state)?;
        Ok(Self { device, state })
    }

    /// The first session.
    pub fn device(&self) -> Arc<dyn Npu40Device> {
        Arc::clone(&self.device)
    }

    /// Another session on the same device. Dropping it closes it.
    pub fn open(&self) -> Result<Arc<dyn Npu40Device>> {
        connect(&self.state)
    }

    pub fn inject(&self, fault: Fault) {
        self.state.lock().unwrap().fault = Some(fault);
    }

    pub fn clear_fault(&self) {
        self.state.lock().unwrap().fault = None;
    }

    /// Cluster and core number that the lock reply names.
    pub fn number_core(&self, cluster: u16, core: u16) {
        self.state.lock().unwrap().core = [cluster, core];
    }

    pub fn on_start(&self, work: OnStart) {
        self.on_program_start(move |start| work(start.memory, start.base));
    }

    /// Attach an emulator. It sees the memory and the loader exactly as they were uploaded.
    pub fn on_program_start(&self, work: impl Fn(ProgramStart<'_>) + Send + Sync + 'static) {
        self.state.lock().unwrap().work = Some(Arc::new(work));
    }

    pub fn stats(&self) -> MockUsbStats {
        self.state.lock().unwrap().stats
    }
}

fn connect(state: &Arc<Mutex<MockState>>) -> Result<Arc<dyn Npu40Device>> {
    let session = {
        let mut s = state.lock().unwrap();
        s.sessions += 1;
        s.sessions
    };
    Ok(Arc::new(Usb::connect(
        MockCalls {
            session,
            state: Arc::clone(state),
        },
        true,
    )?))
}

struct MockCalls {
    session: u64,
    state: Arc<Mutex<MockState>>,
}

/// Closing the node gives back what the session still holds. A program that has not reported its
/// end keeps the core and its memory.
impl Drop for MockCalls {
    fn drop(&mut self) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        if let Some(program) = &state.running
            && program.owner == self.session
        {
            if program.pending {
                return;
            }
            state.running = None;
        }
        let held: Vec<u64> = state
            .grants
            .iter()
            .filter(|(_, (owner, _))| *owner == self.session)
            .map(|(&base, _)| base)
            .collect();
        for base in held {
            state.free(base);
        }
    }
}

fn errno(op: Op, arg: &[u8], code: i32) -> IoctlError {
    failure(op, arg, std::io::Error::from_raw_os_error(code))
}

fn put_core(arg: &mut [u8], offset: usize, core: [u16; 2]) {
    put(arg, offset, &core[0].to_le_bytes());
    put(arg, offset + 2, &core[1].to_le_bytes());
}

fn core_at(arg: &[u8], offset: usize) -> [u16; 2] {
    [
        u16::from_le_bytes(get(arg, offset)),
        u16::from_le_bytes(get(arg, offset + 2)),
    ]
}

impl Calls for MockCalls {
    fn call(&mut self, op: Op, arg: &mut [u8], payload: Payload<'_>) -> Result<()> {
        let mut guard = self.state.lock().unwrap();
        let state = &mut *guard;
        let me = self.session;
        if state.detached {
            return Err(errno(op, arg, libc::ENODEV));
        }
        if arg.len() != op.size() {
            return Err(invalid("incorrect mock ioctl argument length"));
        }
        let core = state.core;
        let mine = state.running.as_ref().is_some_and(|p| p.owner == me);
        let pending = mine && state.running.as_ref().is_some_and(|p| p.pending);
        match op {
            Op::HostInfo => {
                for (index, part) in HOST_VERSION.into_iter().enumerate() {
                    put(arg, index * 2, &part.to_le_bytes());
                }
                arg[16] = 1;
                put(arg, 32, &DEVICE_ABI.to_le_bytes());
            }
            Op::DeviceInfo => {
                put(arg, 0, &1u16.to_le_bytes());
                put(arg, 6, &DEVICE_ABI.to_le_bytes());
                arg[24] = 3;
                put(
                    arg,
                    32,
                    &(state.capacity.div_ceil(PAGE) as u32).to_le_bytes(),
                );
            }
            Op::Reserve => {
                state.stats.reserves += 1;
                let bytes = u64::from_le_bytes(get(arg, 0));
                let Some(base) = state.place(bytes) else {
                    return Err(errno(op, arg, libc::ENOMEM));
                };
                let granted = bytes - u64::from(state.fault == Some(Fault::ShortGrant));
                state.grants.insert(base, (me, granted));
                state.stats.active_bytes += granted;
                put(arg, 0, &granted.to_le_bytes());
                put(arg, 8, &base.to_le_bytes());
            }
            Op::Write | Op::Read => {
                let len = u64::from_le_bytes(get(arg, 8));
                let offset = u64::from_le_bytes(get(arg, 16));
                let base = u64::from_le_bytes(get(arg, 24));
                let fits = state
                    .owned(me, base)
                    .is_some_and(|size| offset.checked_add(len).is_some_and(|end| end <= size));
                if !fits || pending {
                    return Err(invalid("invalid mock CMA access"));
                }
                match (op, payload) {
                    (Op::Write, Payload::Write(data)) if data.len() as u64 == len => {
                        state.stats.writes += 1;
                        state.memory.write(base + offset, data);
                    }
                    (Op::Read, Payload::Read(data)) if data.len() as u64 == len => {
                        state.stats.reads += 1;
                        let short = usize::from(state.fault == Some(Fault::ShortRead));
                        let arrived = data.len() - short;
                        state.memory.read(base + offset, &mut data[..arrived]);
                        put(arg, 8, &(arrived as u64).to_le_bytes());
                    }
                    _ => return Err(invalid("incorrect mock CMA transfer direction or length")),
                }
            }
            Op::WriteLocal => {
                let Payload::Write(bytes) = payload else {
                    return Err(invalid("missing mock local payload"));
                };
                if !mine
                    || pending
                    || core_at(arg, 24) != core
                    || u64::from_le_bytes(get(arg, 8)) != bytes.len() as u64
                {
                    return Err(invalid("invalid mock local write"));
                }
                let program = state.running.as_mut().unwrap();
                match u32::from_le_bytes(get(arg, 28)) {
                    1 if bytes.len() == 128 => {
                        program.loader = Some(bytes.try_into().unwrap());
                        state.stats.imem_writes += 1;
                    }
                    5 if bytes.len() <= 256 => {
                        program.rmem = bytes.to_vec();
                        state.stats.rmem_writes += 1;
                    }
                    _ => return Err(invalid("unknown mock memory area")),
                }
            }
            Op::Lock => {
                if state.running.is_some() {
                    return Err(errno(op, arg, libc::EBUSY));
                }
                put_core(arg, 8, core);
                state.stats.locks += 1;
                state.running = Some(Program {
                    owner: me,
                    loader: None,
                    rmem: Vec::new(),
                    pending: false,
                });
                // The call succeeded, so the lock counts as taken in either case.
                arg[12] = u8::from(state.fault != Some(Fault::LockNotSelected));
            }
            Op::Start => {
                let grant = state
                    .grants
                    .iter()
                    .find(|(_, (owner, _))| *owner == me)
                    .map(|(&base, &(_, bytes))| (base, bytes));
                let Some((loader, rmem)) = state
                    .running
                    .as_ref()
                    .filter(|p| p.owner == me && !p.pending)
                    .and_then(|p| Some((p.loader?, p.rmem.clone())))
                    .filter(|_| core_at(arg, 0) == core)
                else {
                    return Err(invalid("invalid mock start state"));
                };
                state.stats.starts += 1;
                state.running.as_mut().unwrap().pending = true;
                if let (Some(work), Some((base, bytes))) = (state.work.clone(), grant) {
                    work(ProgramStart {
                        memory: &mut state.memory,
                        base,
                        bytes,
                        loader: &loader,
                        rmem: &rmem,
                    });
                }
                if state.fault == Some(Fault::LostStartReply) {
                    return Err(IoctlError::Timeout {
                        timeout_ms: MAX_WAIT_MS,
                    });
                }
            }
            Op::Wait => {
                if !pending || core_at(arg, 8) != core {
                    return Err(invalid("mock WAIT has no pending program"));
                }
                state.stats.waits += 1;
                match state.fault {
                    Some(Fault::LateWaitReply) => {
                        return Err(IoctlError::Timeout {
                            timeout_ms: u64::from_le_bytes(get(arg, 0)),
                        });
                    }
                    Some(Fault::DisconnectOnWait) => {
                        state.detached = true;
                        return Err(IoctlError::DeviceRemoved);
                    }
                    _ => state.running.as_mut().unwrap().pending = false,
                }
            }
            Op::Unlock => {
                if !mine || pending || core_at(arg, 0) != core {
                    return Err(invalid("mock core is not quiescent under a lease"));
                }
                state.stats.unlocks += 1;
                state.running = None;
            }
            Op::Free => {
                let base = u64::from_le_bytes(get(arg, 0));
                if mine || state.owned(me, base).is_none() {
                    return Err(invalid("mock CMA may still be in use"));
                }
                if state.fault == Some(Fault::FreeFails) {
                    return Err(errno(op, arg, libc::EIO));
                }
                state.stats.releases += 1;
                state.free(base);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_start_and_wait_per_body_and_stale_handles_are_rejected() {
        let mock = MockNpu40u::new(4096).unwrap();
        let device = mock.device();
        let usb = device.npu40u_usb().unwrap();
        let first = usb.reserve(128).unwrap();
        usb.release(first).unwrap();
        let cma = usb.reserve(128).unwrap();
        assert!(usb.write(first, 0, &[5]).is_err());
        assert!(usb.write(cma, u64::MAX, &[5]).is_err());
        usb.write(cma, 0, &[11]).unwrap();
        let lease = usb.lock().unwrap();
        usb.load(lease, &[0; 128], &[0; 4]).unwrap();
        for _ in 0..32 {
            let pending = usb.start(lease).unwrap();
            assert!(usb.start(lease).is_err());
            usb.wait(pending, 100).unwrap();
            assert!(usb.wait(pending, 100).is_err());
        }
        let mut out = [0];
        usb.read(cma, 0, &mut out).unwrap();
        assert_eq!(out, [11]);
        usb.unlock(lease).unwrap();
        usb.release(cma).unwrap();
        let m = mock.stats();
        assert_eq!(
            (m.starts, m.waits, m.unlocks, m.imem_writes, m.active_bytes),
            (32, 32, 1, 1, 0)
        );
        assert_eq!((m.reserves, m.releases, m.writes), (2, 2, 1));
    }

    #[test]
    fn lost_start_late_completion_and_disconnect_quarantine_without_repost() {
        for fault in [
            Fault::LostStartReply,
            Fault::LateWaitReply,
            Fault::DisconnectOnWait,
        ] {
            let mock = MockNpu40u::new(128).unwrap();
            let device = mock.device();
            let usb = device.npu40u_usb().unwrap();
            let cma = usb.reserve(128).unwrap();
            let lease = usb.lock().unwrap();
            usb.load(lease, &[0; 128], &[]).unwrap();
            mock.inject(fault);
            let start = usb.start(lease);
            if fault == Fault::LostStartReply {
                assert!(start.is_err());
            } else {
                let ticket = start.unwrap();
                assert!(usb.wait(ticket, 100).is_err());
                assert!(usb.wait(ticket, 100).is_err());
            }
            assert!(usb.start(lease).is_err());
            assert!(usb.unlock(lease).is_err());
            assert!(usb.release(cma).is_err());
            assert!(usb.read(cma, 0, &mut [0]).is_err());
            let stats = mock.stats();
            assert_eq!(
                (stats.starts, stats.releases, stats.active_bytes),
                (1, 0, 128)
            );
        }
    }

    #[test]
    fn out_of_memory_and_short_grant_fail_before_copy_or_start() {
        let mock = MockNpu40u::new(128).unwrap();
        let device = mock.device();
        let usb = device.npu40u_usb().unwrap();
        assert!(matches!(
            usb.reserve(129),
            Err(IoctlError::OutOfMemory { .. })
        ));
        mock.inject(Fault::ShortGrant);
        assert!(usb.reserve(128).is_err());
        assert!(usb.lock().is_err());
        assert_eq!(mock.stats().writes, 0);
        assert_eq!(mock.stats().starts, 0);
    }

    #[test]
    fn version_and_product_checks_precede_any_operational_call() {
        struct IdentityOnly {
            area: Op,
            offset: usize,
            value: u8,
        }
        impl Calls for IdentityOnly {
            fn call(&mut self, op: Op, arg: &mut [u8], _: Payload<'_>) -> Result<()> {
                match op {
                    Op::HostInfo => {
                        for (i, val) in HOST_VERSION.into_iter().enumerate() {
                            put(arg, i * 2, &val.to_le_bytes());
                        }
                        arg[16] = 1;
                        arg[32] = 1;
                    }
                    Op::DeviceInfo => {
                        arg[0] = 1;
                        arg[6] = 1;
                        arg[24] = 3;
                    }
                    _ => panic!("identity failure reached {op:?}"),
                }
                if op == self.area {
                    arg[self.offset] = self.value;
                }
                Ok(())
            }
        }
        for (area, offset, value) in [
            (Op::HostInfo, 4, 3),
            (Op::HostInfo, 16, 2),
            (Op::DeviceInfo, 6, 2),
            (Op::DeviceInfo, 24, 1),
            (Op::DeviceInfo, 0, 0),
            // The rest of the 32-bit words must be zero.
            (Op::HostInfo, 16, 0x11),
            (Op::HostInfo, 19, 1),
            (Op::DeviceInfo, 24, 0x23),
            (Op::DeviceInfo, 27, 1),
        ] {
            assert!(
                Usb::connect(
                    IdentityOnly {
                        area,
                        offset,
                        value
                    },
                    true
                )
                .is_err()
            );
        }
    }

    #[test]
    fn a_short_grant_is_returned_and_the_session_stays_usable() {
        let mock = MockNpu40u::new(4096).unwrap();
        let device = mock.device();
        let usb = device.npu40u_usb().unwrap();
        mock.inject(Fault::ShortGrant);
        assert!(usb.reserve(128).is_err());
        assert_eq!(mock.stats().active_bytes, 0, "the short grant leaked");
        assert!(usb.reserve(1).is_err());
        mock.clear_fault();
        let cma = usb.reserve(128).unwrap();
        usb.release(cma).unwrap();
        assert_eq!(mock.stats().active_bytes, 0);
    }

    #[test]
    fn a_short_grant_that_cannot_be_returned_stops_the_session() {
        struct ShortThenStuck;
        impl Calls for ShortThenStuck {
            fn call(&mut self, op: Op, arg: &mut [u8], _: Payload<'_>) -> Result<()> {
                match op {
                    Op::HostInfo => {
                        for (i, val) in HOST_VERSION.into_iter().enumerate() {
                            put(arg, i * 2, &val.to_le_bytes());
                        }
                        arg[16] = 1;
                        arg[32] = 1;
                    }
                    Op::DeviceInfo => (arg[0], arg[6], arg[24]) = (1, 1, 3),
                    Op::Reserve => {
                        put(arg, 0, &1u64.to_le_bytes());
                        put(arg, 8, &4096u64.to_le_bytes());
                    }
                    Op::Free => return Err(errno(op, arg, libc::EIO)),
                    _ => panic!("unexpected {op:?}"),
                }
                Ok(())
            }
        }
        let usb = Usb::connect(ShortThenStuck, true).unwrap();
        let text = usb.reserve(128).unwrap_err().to_string();
        assert!(text.contains("grant") && text.contains("return"), "{text}");
        assert!(usb.reserve(128).is_err());
    }

    #[test]
    fn a_second_session_finds_the_core_busy_and_keeps_its_memory() {
        let mock = MockNpu40u::new(1 << 20).unwrap();
        let (one, two) = (mock.device(), mock.open().unwrap());
        let (one, two) = (one.npu40u_usb().unwrap(), two.npu40u_usb().unwrap());
        let (a, b) = (one.reserve(4096).unwrap(), two.reserve(4096).unwrap());
        assert_ne!(a.device_base(), b.device_base());
        let lease = one.lock().unwrap();
        for _ in 0..2 {
            assert!(matches!(two.lock(), Err(IoctlError::CoreBusy)));
        }
        two.write(b, 0, &[7]).unwrap();
        one.unlock(lease).unwrap();
        let lease = two.lock().unwrap();
        two.unlock(lease).unwrap();
        two.release(b).unwrap();
        one.release(a).unwrap();
        assert_eq!(mock.stats().active_bytes, 0);
    }

    #[test]
    fn a_lock_reply_without_a_core_means_busy() {
        let mock = MockNpu40u::new(4096).unwrap();
        let device = mock.device();
        let usb = device.npu40u_usb().unwrap();
        let cma = usb.reserve(128).unwrap();
        mock.inject(Fault::LockNotSelected);
        assert!(matches!(usb.lock(), Err(IoctlError::CoreBusy)));
        mock.clear_fault();
        let lease = usb.lock().expect("the refused lock was not given back");
        usb.unlock(lease).unwrap();
        usb.release(cma).unwrap();
        assert_eq!(mock.stats().active_bytes, 0);
    }

    #[test]
    fn long_writes_are_split_and_keep_their_addresses() {
        let mock = MockNpu40u::new(1 << 23).unwrap();
        let device = mock.device();
        let usb = device.npu40u_usb().unwrap();
        let data: Vec<u8> = (0..(5usize << 19) + 3)
            .map(|i| (i ^ (i >> 9)) as u8)
            .collect();
        let cma = usb.reserve(1 << 22).unwrap();
        usb.write(cma, 77, &data).unwrap();
        assert_eq!(mock.stats().writes, 3);
        let mut out = vec![0; data.len()];
        usb.read(cma, 77, &mut out).unwrap();
        assert!(out == data);
        usb.release(cma).unwrap();
    }

    #[test]
    fn a_short_read_is_an_error() {
        let mock = MockNpu40u::new(4096).unwrap();
        let device = mock.device();
        let usb = device.npu40u_usb().unwrap();
        let cma = usb.reserve(128).unwrap();
        usb.write(cma, 0, &[9; 64]).unwrap();
        mock.inject(Fault::ShortRead);
        assert!(usb.read(cma, 0, &mut [0; 64]).is_err());
        mock.clear_fault();
        let mut out = [0; 64];
        usb.read(cma, 0, &mut out).unwrap();
        assert_eq!(out, [9; 64]);
        usb.release(cma).unwrap();
    }

    #[test]
    fn calls_use_the_core_that_the_lock_reply_names() {
        for (cluster, core) in [(0, 0), (1, 1), (0, 1)] {
            let mock = MockNpu40u::new(4096).unwrap();
            mock.number_core(cluster, core);
            let device = mock.device();
            let usb = device.npu40u_usb().unwrap();
            let cma = usb.reserve(128).unwrap();
            let lease = usb.lock().unwrap();
            usb.load(lease, &[0; 128], &[0; 4]).unwrap();
            let ticket = usb.start(lease).unwrap();
            usb.wait(ticket, 100).unwrap();
            usb.unlock(lease).unwrap();
            usb.release(cma).unwrap();
        }
    }

    #[test]
    fn closing_a_session_returns_its_memory() {
        let mock = MockNpu40u::new(1 << 20).unwrap();
        let second = mock.open().unwrap();
        second.npu40u_usb().unwrap().reserve(4096).unwrap();
        assert_eq!(mock.stats().active_bytes, 4096);
        drop(second);
        assert_eq!(mock.stats().active_bytes, 0);
    }

    #[test]
    fn a_link_to_a_stick_is_still_a_stick() {
        let dev = std::env::temp_dir().join(format!("npu40u-dev-{}", std::process::id()));
        std::fs::create_dir(&dev).unwrap();
        // A temporary folder may itself lie behind a link.
        let dev = std::fs::canonicalize(dev).unwrap();
        for name in ["npu40_usb0", "npu400"] {
            std::fs::write(dev.join(name), []).unwrap();
        }
        let link = |from: &str, to: &str| {
            std::os::unix::fs::symlink(dev.join(to), dev.join(from)).unwrap();
            dev.join(from)
        };
        assert!(leads_to_node(&dev.join("./npu40_usb0"), &dev));
        assert!(leads_to_node(&link("my-stick", "npu40_usb0"), &dev));
        assert!(!leads_to_node(&link("my-card", "npu400"), &dev));
        assert!(!leads_to_node(&dev.join("npu40_usb"), &dev));
        std::fs::remove_dir_all(dev).unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn the_pcie_session_refuses_a_stick() {
        for path in ["/dev/npu40_usb0", "/dev/./npu40_usb7"] {
            let err = crate::LinuxDevice::open(path, true).err().unwrap();
            assert!(matches!(err, IoctlError::InvalidArgument(_)), "{err}");
        }
    }

    #[test]
    fn a_stick_reports_its_memory_exactly() {
        for bytes in [1 << 44, u64::MAX] {
            assert!(MockNpu40u::new(bytes).is_err());
        }
        // The driver reports a failed allocation as address 0.
        assert!(MockNpu40u::with_base(4096, 0).is_err());
        assert!(MockNpu40u::new(1 << 32).is_ok());
    }
}
