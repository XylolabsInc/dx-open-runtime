// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use dx_uapi::{
    Capabilities, CapabilitiesV2, Chain, Command, DeviceInfo, Direction, DmaBuffer, PAGE, Plan, Request, Response,
};
use std::cell::RefCell;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub(crate) const MEM_SIZE: u64 = 256 * PAGE;

thread_local! {
    static CARD: RefCell<Option<Arc<Mutex<MockCard>>>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Call {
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

#[derive(Debug)]
pub(crate) struct MockCard {
    pub memory: Vec<u8>,
    pub uploads: Vec<(u32, Vec<u8>)>,
    pub calls: Vec<Call>,
    pub max_v2_mapping: u32,
    pub async_features: u32,
    pub exec_inf_us: Option<u32>,
    pub fail_next_wait: bool,
    open_files: usize,
    mapped: bool,
}

impl MockCard {
    pub fn fresh() -> Arc<Mutex<Self>> {
        Self::fresh_with_mem(MEM_SIZE, 0)
    }

    pub fn fresh_with_mem(mem_size: u64, max_v2_mapping: u32) -> Arc<Mutex<Self>> {
        let card = Arc::new(Mutex::new(Self {
            memory: vec![0; mem_size as usize],
            uploads: Vec::new(),
            calls: Vec::new(),
            max_v2_mapping,
            async_features: 0,
            exec_inf_us: None,
            fail_next_wait: false,
            open_files: 0,
            mapped: false,
        }));
        CARD.with(|current| current.replace(Some(Arc::clone(&card))));
        card
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferId(usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Host {
    Buffer(BufferId, usize),
    Window(usize),
}

/// A file on the mock card. Card memory persists across file lifetimes.
#[derive(Debug)]
pub(crate) struct MockDevice {
    card: Arc<Mutex<MockCard>>,
    window: Vec<u8>,
    buffers: Vec<DmaBuffer>,
    in_flight: Option<u32>,
}

fn busy() -> io::Error {
    io::Error::from_raw_os_error(libc::EBUSY)
}

impl MockDevice {
    pub fn open(_path: &Path) -> io::Result<Self> {
        let card = CARD.with(|current| Arc::clone(current.borrow().as_ref().expect("mock card")));
        {
            let mut card = card.lock().unwrap();
            card.calls.push(Call::Open);
            if card.mapped {
                return Err(busy());
            }
            card.open_files += 1;
        }
        Ok(Self { card, window: Vec::new(), buffers: Vec::new(), in_flight: None })
    }

    pub fn try_lock(&self) -> io::Result<()> {
        Ok(())
    }

    fn message(&self, cmd: Command, sub_cmd: i32) -> io::Result<()> {
        self.card.lock().unwrap().calls.push(Call::Message(cmd, sub_cmd));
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

    pub fn register(&mut self, _id: BufferId, _size: usize, _dir: Direction) -> io::Result<()> {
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
            Host::Buffer(id, at) => (self.buffer(id), at),
            Host::Window(at) => (self.window(), at),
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
            Host::Buffer(id, at) => &mut self.buffers[id.0].as_mut_slice()[at..][..size as usize],
            Host::Window(at) => &mut self.window[at..][..size as usize],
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
        self.card.lock().unwrap().calls.push(Call::FastCaps);
        Ok(Capabilities {
            version: dx_uapi::FAST_VERSION,
            max_ops: dx_uapi::MAX_OPS as u32,
            max_plans: dx_uapi::FAST_MAX_PLANS,
            max_mapping: dx_uapi::FAST_MAX_MAPPING,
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

    pub fn install_plan(&mut self, _plan: &Plan, _io: Option<(Host, Host)>) -> io::Result<()> {
        self.card.lock().unwrap().calls.push(Call::InstallPlan);
        Ok(())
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

    pub fn exec(&mut self, _slot: u32, _batch: bool) -> io::Result<()> {
        let inf = {
            let mut card = self.card.lock().unwrap();
            card.calls.push(Call::Exec);
            card.exec_inf_us
        };
        if let Some(inf_us) = inf {
            if self.in_flight.is_some() {
                return Err(busy());
            }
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
            let fail = card.fail_next_wait;
            card.fail_next_wait = false;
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
        &self.window
    }

    pub fn window_mut(&mut self) -> &mut [u8] {
        &mut self.window
    }

    pub fn alloc(&mut self, bytes: usize) -> io::Result<BufferId> {
        self.buffers.push(DmaBuffer::new(bytes)?);
        Ok(BufferId(self.buffers.len() - 1))
    }

    pub fn buffer(&self, id: BufferId) -> &[u8] {
        self.buffers[id.0].as_slice()
    }

    pub fn buffer_mut(&mut self, id: BufferId) -> &mut [u8] {
        self.buffers[id.0].as_mut_slice()
    }
}

impl Drop for MockDevice {
    fn drop(&mut self) {
        let mut card = self.card.lock().unwrap();
        card.calls.push(Call::Close);
        if self.window_len() != 0 {
            card.mapped = false;
        }
        card.open_files -= 1;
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
