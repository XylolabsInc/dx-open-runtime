// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use dx_uapi::{
    Capabilities, CapabilitiesV2, Chain, Command, DeviceInfo, Direction, DmaBuffer, PAGE, Plan, Request, Response,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub(crate) const MEM_SIZE: u64 = 256 * PAGE;

type EvalFn = Box<dyn FnMut(u32, &[u8], &mut [u8]) + Send>;

thread_local! {
    static CARD: RefCell<Option<Arc<Mutex<MockCard>>>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    Open,
    Close,
    Message(Command, i32),
    FastCaps,
    Map,
    InstallPlan,
    Exec,
    ExecSubmit,
    ExecWait,
}

/// Lifecycle events observed during `MockDevice::drop`, mirroring `dx_uapi::Device` (`os.rs:196-213`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropEvent {
    /// Production `EXEC_WAIT` retry in `dx_uapi::Device::drop` while fd, window, and buffers are owned.
    RetryWait { slot: u32, window_owned: bool, buffers_owned: bool, file_open: bool, succeeded: bool },
    /// Coherent window unmapped (`Window::drop`) before fd close, while registered buffers stay owned.
    UnmapWindow { buffers_owned: bool, file_open: bool },
    /// Descriptor closed (`OwnedFd::drop`) while registered host DMA buffers are still owned.
    Close { buffers_owned: bool },
    /// Registered host DMA buffers freed (`Vec<DmaBuffer>::drop`) strictly after descriptor close.
    FreeBuffers { count: usize },
}

pub struct MockCard {
    pub memory: Vec<u8>,
    pub uploads: Vec<(u32, Vec<u8>)>,
    pub calls: Vec<Call>,
    pub drop_events: Vec<DropEvent>,
    pub executed_slots: Vec<u32>,
    pub fast_caps_supported: bool,
    pub max_v1_mapping: u32,
    pub max_v2_mapping: u32,
    pub async_features: u32,
    pub exec_inf_us: Option<u32>,
    pub fail_next_wait: bool,
    pub fail_waits_remaining: usize,
    pub eval: Option<EvalFn>,
    open_files: usize,
    mapped: bool,
}

impl std::fmt::Debug for MockCard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockCard")
            .field("mem_len", &self.memory.len())
            .field("uploads", &self.uploads.len())
            .field("calls", &self.calls)
            .field("drop_events", &self.drop_events)
            .field("fast_caps_supported", &self.fast_caps_supported)
            .field("max_v1_mapping", &self.max_v1_mapping)
            .field("max_v2_mapping", &self.max_v2_mapping)
            .field("async_features", &self.async_features)
            .field("exec_inf_us", &self.exec_inf_us)
            .field("open_files", &self.open_files)
            .field("mapped", &self.mapped)
            .finish()
    }
}

/// Scoped guard that uninstalls the thread-local [`MockCard`] on drop.
#[derive(Debug)]
pub struct MockGuard {
    _private: (),
}

impl Drop for MockGuard {
    fn drop(&mut self) {
        CARD.with(|current| {
            current.replace(None);
        });
    }
}

impl MockCard {
    fn new_arc(mem_size: u64, max_v2_mapping: u32) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self {
            memory: vec![0; mem_size as usize],
            uploads: Vec::new(),
            calls: Vec::new(),
            drop_events: Vec::new(),
            executed_slots: Vec::new(),
            fast_caps_supported: true,
            max_v1_mapping: dx_uapi::FAST_MAX_MAPPING,
            max_v2_mapping,
            async_features: 0,
            exec_inf_us: None,
            fail_next_wait: false,
            fail_waits_remaining: 0,
            eval: None,
            open_files: 0,
            mapped: false,
        }))
    }

    pub fn fresh() -> Arc<Mutex<Self>> {
        Self::fresh_with_mem(MEM_SIZE, 0)
    }

    pub fn fresh_with_mem(mem_size: u64, max_v2_mapping: u32) -> Arc<Mutex<Self>> {
        let card = Self::new_arc(mem_size, max_v2_mapping);
        CARD.with(|current| current.replace(Some(Arc::clone(&card))));
        card
    }

    /// Install a fresh mock card on the current thread and clear it automatically when the guard drops.
    pub fn install(mem_size: u64, max_v2_mapping: u32) -> (Arc<Mutex<Self>>, MockGuard) {
        let card = Self::fresh_with_mem(mem_size, max_v2_mapping);
        (card, MockGuard { _private: () })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BufferId {
    Real(dx_uapi::BufferId),
    Mock(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Host {
    Buffer(BufferId, usize),
    Window(usize),
}

impl Host {
    fn to_real(self) -> dx_uapi::Host {
        match self {
            Self::Buffer(BufferId::Real(id), off) => dx_uapi::Host::Buffer(id, off),
            Self::Window(off) => dx_uapi::Host::Window(off),
            Self::Buffer(BufferId::Mock(_), _) => panic!("mock BufferId used with real device"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct InstalledSlot {
    input: Host,
    input_bytes: usize,
    output: Host,
    output_bytes: usize,
}

/// A file on the mock card. Card memory persists across file lifetimes.
#[derive(Debug)]
pub(crate) struct MockDevice {
    card: Arc<Mutex<MockCard>>,
    window: Vec<u8>,
    buffers: Vec<DmaBuffer>,
    installed: BTreeMap<u32, InstalledSlot>,
    in_flight: Option<u32>,
}

fn busy() -> io::Error {
    io::Error::from_raw_os_error(libc::EBUSY)
}

impl MockDevice {
    fn open_card(card: Arc<Mutex<MockCard>>) -> io::Result<Self> {
        {
            let mut c = card.lock().unwrap();
            c.calls.push(Call::Open);
            if c.mapped {
                return Err(busy());
            }
            c.open_files += 1;
        }
        Ok(Self { card, window: Vec::new(), buffers: Vec::new(), installed: BTreeMap::new(), in_flight: None })
    }

    pub fn try_lock(&self) -> io::Result<()> {
        Ok(())
    }

    fn message(&self, cmd: Command, sub_cmd: i32) -> io::Result<()> {
        self.card.lock().unwrap().calls.push(Call::Message(cmd, sub_cmd));
        if self.in_flight.is_some() {
            return Err(busy());
        }
        if self.window_len() != 0 && (cmd, sub_cmd) != (Command::Schedule, dx_uapi::SCHEDULE_REMOVE) {
            return Err(busy());
        }
        Ok(())
    }

    pub fn identify(&self) -> io::Result<DeviceInfo> {
        self.message(Command::Identify, 0)?;
        let mem_size = self.card.lock().unwrap().memory.len() as u64;
        Ok(DeviceInfo { variant: 202, mem_size, num_dma_ch: 3, ..DeviceInfo::default() })
    }

    pub fn recovery(&self) -> io::Result<()> {
        self.message(Command::Recovery, 0)
    }

    pub fn schedule(&self, sub_cmd: i32, _bound: u32) -> io::Result<()> {
        self.message(Command::Schedule, sub_cmd)
    }

    pub fn register(&self, _id: usize, _bytes: usize, _dir: Direction) -> io::Result<()> {
        self.message(Command::RegisterBuffer, 0)
    }

    pub fn write_mem_from(&mut self, src: &[u8], _base: u64, offset: u32) -> io::Result<()> {
        self.message(Command::WriteMem, 0)?;
        self.store(offset, src);
        Ok(())
    }

    pub fn write_mem(&mut self, host: Host, _base: u64, offset: u32, size: u32) -> io::Result<()> {
        self.message(Command::WriteMem, 0)?;
        let (src, at) = match host {
            Host::Buffer(BufferId::Mock(id), at) => (self.buffer(id), at),
            Host::Window(at) => (self.window(), at),
            Host::Buffer(BufferId::Real(_), _) => panic!("real BufferId used with mock device"),
        };
        self.store(offset, &src[at..at + size as usize]);
        Ok(())
    }

    fn store(&self, offset: u32, src: &[u8]) {
        let mut card = self.card.lock().unwrap();
        let start = offset as usize;
        card.memory[start..start + src.len()].copy_from_slice(src);
        card.uploads.push((offset, src.to_vec()));
    }

    pub fn read_mem(&mut self, host: Host, _base: u64, offset: u32, size: u32) -> io::Result<()> {
        self.message(Command::ReadMem, 0)?;
        let dst = match host {
            Host::Buffer(BufferId::Mock(id), at) => &mut self.buffers[id].as_mut_slice()[at..][..size as usize],
            Host::Window(at) => &mut self.window[at..][..size as usize],
            Host::Buffer(BufferId::Real(_), _) => panic!("real BufferId used with mock device"),
        };
        let card = self.card.lock().unwrap();
        let start = offset as usize;
        dst.copy_from_slice(&card.memory[start..start + size as usize]);
        Ok(())
    }

    pub fn run_legacy(
        &mut self,
        cmd: Command,
        _request: &Request,
        _input: Host,
        _output: Host,
    ) -> Result<Response, (Command, io::Error)> {
        self.message(cmd, 0).map_err(|e| (cmd, e))?;
        Err((cmd, io::Error::from(io::ErrorKind::Unsupported)))
    }

    pub fn fast_caps(&self) -> io::Result<Capabilities> {
        let mut card = self.card.lock().unwrap();
        card.calls.push(Call::FastCaps);
        if !card.fast_caps_supported {
            return Err(io::Error::from_raw_os_error(libc::ENOTTY));
        }
        Ok(Capabilities {
            version: dx_uapi::FAST_VERSION,
            max_ops: dx_uapi::MAX_OPS as u32,
            max_plans: dx_uapi::FAST_MAX_PLANS,
            max_mapping: card.max_v1_mapping,
            max_spin_us: 2000,
            channels: 3,
        })
    }

    pub fn fast_caps_v2(&self) -> io::Result<CapabilitiesV2> {
        let card = self.card.lock().unwrap();
        if card.max_v2_mapping == 0 && card.async_features == 0 {
            Ok(CapabilitiesV2::default())
        } else {
            Ok(CapabilitiesV2 {
                version: dx_uapi::EXTENSION_VERSION,
                max_mapping: card.max_v2_mapping,
                features: card.async_features,
                ..CapabilitiesV2::default()
            })
        }
    }

    pub fn map_window(&mut self, bytes: usize) -> io::Result<()> {
        let mut card = self.card.lock().unwrap();
        card.calls.push(Call::Map);
        if card.open_files != 1 || card.mapped {
            return Err(busy());
        }
        self.window.resize(bytes, 0);
        card.mapped = true;
        Ok(())
    }

    pub fn install_plan(&mut self, plan: &Plan, io: Option<(Host, Host)>) -> io::Result<()> {
        self.card.lock().unwrap().calls.push(Call::InstallPlan);
        let (input, output) = match io {
            Some((in_h, out_h)) => (in_h, out_h),
            None => (
                Host::Window(plan.input_offset as usize),
                Host::Window(plan.input_offset as usize + plan.input_bytes as usize),
            ),
        };
        let out_bytes = if plan.count > 0 { plan.graph[0].output_bytes as usize } else { 0 };
        self.installed.insert(
            plan.slot,
            InstalledSlot { input, input_bytes: plan.input_bytes as usize, output, output_bytes: out_bytes },
        );
        Ok(())
    }

    fn read_host_slice(&self, host: Host, len: usize) -> Vec<u8> {
        match host {
            Host::Window(off) => self.window[off..off + len].to_vec(),
            Host::Buffer(BufferId::Mock(id), off) => self.buffers[id].as_slice()[off..off + len].to_vec(),
            Host::Buffer(BufferId::Real(_), _) => panic!("real BufferId used with mock device"),
        }
    }

    fn write_host_slice(&mut self, host: Host, src: &[u8]) {
        match host {
            Host::Window(off) => self.window[off..off + src.len()].copy_from_slice(src),
            Host::Buffer(BufferId::Mock(id), off) => {
                self.buffers[id].as_mut_slice()[off..off + src.len()].copy_from_slice(src);
            }
            Host::Buffer(BufferId::Real(_), _) => panic!("real BufferId used with mock device"),
        }
    }

    fn run_mock_eval(&mut self, slot: u32) {
        let mut eval = {
            let mut card = self.card.lock().unwrap();
            card.executed_slots.push(slot);
            card.eval.take()
        };
        if let (Some(spec), Some(f)) = (self.installed.get(&slot).copied(), eval.as_mut()) {
            let inp = self.read_host_slice(spec.input, spec.input_bytes);
            let mut out = vec![0u8; spec.output_bytes];
            f(slot, &inp, &mut out);
            self.write_host_slice(spec.output, &out);
        }
        if let Some(f) = eval {
            self.card.lock().unwrap().eval = Some(f);
        }
    }

    fn write_mock_response(&mut self, inf_us: u32) {
        let size = std::mem::size_of::<Response>();
        if self.window.len() >= size {
            self.window[..size].fill(0);
            self.window[0..4].copy_from_slice(&1u32.to_ne_bytes());
            self.window[4..8].copy_from_slice(&inf_us.to_ne_bytes());
            self.window[20..24].copy_from_slice(&std::process::id().to_ne_bytes());
        }
    }

    pub fn exec(&mut self, slot: u32, _batch: bool) -> io::Result<()> {
        let inf = {
            let mut card = self.card.lock().unwrap();
            card.calls.push(Call::Exec);
            card.exec_inf_us
        };
        if let Some(inf_us) = inf {
            if self.in_flight.is_some() {
                return Err(busy());
            }
            self.run_mock_eval(slot);
            self.write_mock_response(inf_us);
            Ok(())
        } else {
            Err(io::Error::from(io::ErrorKind::Unsupported))
        }
    }

    pub fn exec_submit(&mut self, slot: u32) -> io::Result<()> {
        let enabled = {
            let mut card = self.card.lock().unwrap();
            card.calls.push(Call::ExecSubmit);
            card.exec_inf_us.is_some()
        };
        if !enabled {
            return Err(io::Error::from(io::ErrorKind::Unsupported));
        }
        if self.in_flight.is_some() {
            return Err(busy());
        }
        self.in_flight = Some(slot);
        Ok(())
    }

    pub fn exec_wait(&mut self, slot: u32) -> io::Result<()> {
        let (inf, fail) = {
            let mut card = self.card.lock().unwrap();
            card.calls.push(Call::ExecWait);
            let fail = if card.fail_waits_remaining > 0 {
                card.fail_waits_remaining -= 1;
                true
            } else if card.fail_next_wait {
                card.fail_next_wait = false;
                true
            } else {
                false
            };
            (card.exec_inf_us, fail)
        };
        let Some(inf_us) = inf else {
            return Err(io::Error::from(io::ErrorKind::Unsupported));
        };
        if self.in_flight != Some(slot) {
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
        if fail {
            return Err(io::Error::from_raw_os_error(libc::ETIMEDOUT));
        }
        self.run_mock_eval(slot);
        self.in_flight = None;
        self.write_mock_response(inf_us);
        Ok(())
    }

    pub fn exec_chain(&mut self, _chain: &Chain) -> io::Result<()> {
        Err(io::Error::from(io::ErrorKind::Unsupported))
    }

    pub fn in_flight(&self) -> Option<u32> {
        self.in_flight
    }

    pub fn submit(&mut self, slot: u32) -> io::Result<MockSubmitted<'_>> {
        self.exec_submit(slot)?;
        Ok(MockSubmitted { dev: self, slot, done: false })
    }

    pub fn window_len(&self) -> usize {
        self.window.len()
    }

    pub fn window(&self) -> &[u8] {
        assert!(self.in_flight.is_none(), "DMA plan in flight");
        &self.window
    }

    pub fn window_mut(&mut self) -> &mut [u8] {
        assert!(self.in_flight.is_none(), "DMA plan in flight");
        &mut self.window
    }

    pub fn alloc(&mut self, bytes: usize) -> io::Result<usize> {
        self.buffers.push(DmaBuffer::new(bytes)?);
        Ok(self.buffers.len() - 1)
    }

    pub fn buffer(&self, id: usize) -> &[u8] {
        assert!(self.in_flight.is_none(), "DMA plan in flight");
        self.buffers[id].as_slice()
    }

    pub fn buffer_mut(&mut self, id: usize) -> &mut [u8] {
        assert!(self.in_flight.is_none(), "DMA plan in flight");
        self.buffers[id].as_mut_slice()
    }
}

impl Drop for MockDevice {
    fn drop(&mut self) {
        // 1. Mirror dx_uapi::Device::drop (`os.rs:205`): retry EXEC_WAIT while fd, window, and
        //    registered host DMA buffers are all still owned.
        if let Some(slot) = self.in_flight {
            let window_owned = !self.window.is_empty();
            let buffers_owned = !self.buffers.is_empty();
            let succeeded = self.exec_wait(slot).is_ok();
            self.card.lock().unwrap().drop_events.push(DropEvent::RetryWait {
                slot,
                window_owned,
                buffers_owned,
                file_open: true,
                succeeded,
            });
        }
        // 2. Mirror field drop order in dx_uapi::Device (`os.rs:197-200`):
        //    window (munmap) -> file (close) -> buffers (free registered DMA buffers).
        if !self.window.is_empty() {
            let buffers_owned = !self.buffers.is_empty();
            {
                let mut card = self.card.lock().unwrap();
                card.drop_events.push(DropEvent::UnmapWindow { buffers_owned, file_open: true });
                card.mapped = false;
            }
            self.window.clear();
        }
        {
            let buffers_owned = !self.buffers.is_empty();
            let mut card = self.card.lock().unwrap();
            card.calls.push(Call::Close);
            card.drop_events.push(DropEvent::Close { buffers_owned });
            card.open_files -= 1;
        }
        if !self.buffers.is_empty() {
            let count = self.buffers.len();
            self.card.lock().unwrap().drop_events.push(DropEvent::FreeBuffers { count });
            self.buffers.clear();
        }
    }
}

pub(crate) struct MockSubmitted<'a> {
    dev: &'a mut MockDevice,
    slot: u32,
    done: bool,
}

impl MockSubmitted<'_> {
    pub fn wait(mut self) -> io::Result<()> {
        self.done = true;
        self.dev.exec_wait(self.slot)
    }
}

impl Drop for MockSubmitted<'_> {
    fn drop(&mut self) {
        if !self.done {
            let _ = self.dev.exec_wait(self.slot);
        }
    }
}

/// Dispatch wrapper compiled only under `test` / `test-mock` so threads without an installed
/// [`MockCard`] continue reaching the real [`dx_uapi::Device`].
#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum OsDevice {
    Real(dx_uapi::Device),
    Mock(MockDevice),
}

pub(crate) enum OsSubmitted<'a> {
    Real(dx_uapi::Submitted<'a>),
    Mock(MockSubmitted<'a>),
}

impl OsSubmitted<'_> {
    pub fn wait(self) -> io::Result<()> {
        match self {
            Self::Real(s) => s.wait(),
            Self::Mock(s) => s.wait(),
        }
    }
}

impl OsDevice {
    pub fn open(path: &Path) -> io::Result<Self> {
        let card = CARD.with(|current| current.borrow().clone());
        match card {
            Some(c) => Ok(Self::Mock(MockDevice::open_card(c)?)),
            None => Ok(Self::Real(dx_uapi::Device::open(path)?)),
        }
    }

    pub fn try_lock(&self) -> io::Result<()> {
        match self {
            Self::Real(d) => d.try_lock(),
            Self::Mock(d) => d.try_lock(),
        }
    }

    pub fn identify(&self) -> io::Result<DeviceInfo> {
        match self {
            Self::Real(d) => d.identify(),
            Self::Mock(d) => d.identify(),
        }
    }

    pub fn recovery(&self) -> io::Result<()> {
        match self {
            Self::Real(d) => d.recovery(),
            Self::Mock(d) => d.recovery(),
        }
    }

    pub fn schedule(&self, sub_cmd: i32, bound: u32) -> io::Result<()> {
        match self {
            Self::Real(d) => d.schedule(sub_cmd, bound),
            Self::Mock(d) => d.schedule(sub_cmd, bound),
        }
    }

    pub fn register(&mut self, id: BufferId, bytes: usize, dir: Direction) -> io::Result<()> {
        match (self, id) {
            (Self::Real(d), BufferId::Real(id)) => d.register(id, bytes, dir),
            (Self::Mock(d), BufferId::Mock(id)) => d.register(id, bytes, dir),
            _ => panic!("mismatched BufferId for OsDevice"),
        }
    }

    pub fn write_mem_from(&mut self, src: &[u8], base: u64, offset: u32) -> io::Result<()> {
        match self {
            Self::Real(d) => d.write_mem_from(src, base, offset),
            Self::Mock(d) => d.write_mem_from(src, base, offset),
        }
    }

    pub fn write_mem(&mut self, host: Host, base: u64, offset: u32, size: u32) -> io::Result<()> {
        match self {
            Self::Real(d) => d.write_mem(host.to_real(), base, offset, size),
            Self::Mock(d) => d.write_mem(host, base, offset, size),
        }
    }

    pub fn read_mem(&mut self, host: Host, base: u64, offset: u32, size: u32) -> io::Result<()> {
        match self {
            Self::Real(d) => d.read_mem(host.to_real(), base, offset, size),
            Self::Mock(d) => d.read_mem(host, base, offset, size),
        }
    }

    pub fn run_legacy(
        &mut self,
        cmd: Command,
        request: &Request,
        input: Host,
        output: Host,
    ) -> Result<Response, (Command, io::Error)> {
        match self {
            Self::Real(d) => d.run_legacy(cmd, request, input.to_real(), output.to_real()),
            Self::Mock(d) => d.run_legacy(cmd, request, input, output),
        }
    }

    pub fn fast_caps(&self) -> io::Result<Capabilities> {
        match self {
            Self::Real(d) => d.fast_caps(),
            Self::Mock(d) => d.fast_caps(),
        }
    }

    pub fn fast_caps_v2(&self) -> io::Result<CapabilitiesV2> {
        match self {
            Self::Real(d) => d.fast_caps_v2(),
            Self::Mock(d) => d.fast_caps_v2(),
        }
    }

    pub fn map_window(&mut self, bytes: usize) -> io::Result<()> {
        match self {
            Self::Real(d) => d.map_window(bytes),
            Self::Mock(d) => d.map_window(bytes),
        }
    }

    pub fn install_plan(&mut self, plan: &Plan, io: Option<(Host, Host)>) -> io::Result<()> {
        match self {
            Self::Real(d) => d.install_plan(plan, io.map(|(a, b)| (a.to_real(), b.to_real()))),
            Self::Mock(d) => d.install_plan(plan, io),
        }
    }

    pub fn exec(&mut self, slot: u32, batch: bool) -> io::Result<()> {
        match self {
            Self::Real(d) => d.exec(slot, batch),
            Self::Mock(d) => d.exec(slot, batch),
        }
    }

    pub fn exec_submit(&mut self, slot: u32) -> io::Result<()> {
        match self {
            Self::Real(d) => d.exec_submit(slot),
            Self::Mock(d) => d.exec_submit(slot),
        }
    }

    pub fn exec_wait(&mut self, slot: u32) -> io::Result<()> {
        match self {
            Self::Real(d) => d.exec_wait(slot),
            Self::Mock(d) => d.exec_wait(slot),
        }
    }

    pub fn exec_chain(&mut self, chain: &Chain) -> io::Result<()> {
        match self {
            Self::Real(d) => d.exec_chain(chain),
            Self::Mock(d) => d.exec_chain(chain),
        }
    }

    pub fn in_flight(&self) -> Option<u32> {
        match self {
            Self::Real(d) => d.in_flight(),
            Self::Mock(d) => d.in_flight(),
        }
    }

    pub fn submit(&mut self, slot: u32) -> io::Result<OsSubmitted<'_>> {
        match self {
            Self::Real(d) => Ok(OsSubmitted::Real(d.submit(slot)?)),
            Self::Mock(d) => Ok(OsSubmitted::Mock(d.submit(slot)?)),
        }
    }

    pub fn window_len(&self) -> usize {
        match self {
            Self::Real(d) => d.window_len(),
            Self::Mock(d) => d.window_len(),
        }
    }

    pub fn window(&self) -> &[u8] {
        match self {
            Self::Real(d) => d.window(),
            Self::Mock(d) => d.window(),
        }
    }

    pub fn window_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Real(d) => d.window_mut(),
            Self::Mock(d) => d.window_mut(),
        }
    }

    pub fn alloc(&mut self, bytes: usize) -> io::Result<BufferId> {
        match self {
            Self::Real(d) => Ok(BufferId::Real(d.alloc(bytes)?)),
            Self::Mock(d) => Ok(BufferId::Mock(d.alloc(bytes)?)),
        }
    }

    pub fn buffer(&self, id: BufferId) -> &[u8] {
        match (self, id) {
            (Self::Real(d), BufferId::Real(id)) => d.buffer(id),
            (Self::Mock(d), BufferId::Mock(id)) => d.buffer(id),
            _ => panic!("mismatched BufferId for OsDevice"),
        }
    }

    pub fn buffer_mut(&mut self, id: BufferId) -> &mut [u8] {
        match (self, id) {
            (Self::Real(d), BufferId::Real(id)) => d.buffer_mut(id),
            (Self::Mock(d), BufferId::Mock(id)) => d.buffer_mut(id),
            _ => panic!("mismatched BufferId for OsDevice"),
        }
    }
}
