// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `/dev/dxrt0` with the checks and error reporting the session layer relies on.

use crate::{Error, Result};
use dx_uapi::{Capabilities, CapabilitiesV2, Chain, Command, DeviceInfo, Direction, PAGE, Plan, Response};
use std::path::Path;

pub(crate) use crate::os::{BufferId, Host, OsDevice, host_page_size};

const DEVICE: &str = if crate::SIMULATED { "simulated DX-M1" } else { "/dev/dxrt0" };

/// Result of mapping the execution window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MapOutcome {
    Mapped,
    /// Coherent DMA memory is short right now.
    NoMemory,
    /// The driver has no window for this device.
    Unsupported,
}

#[derive(Debug)]
pub(crate) struct Device {
    pub os: OsDevice,
    pub info: DeviceInfo,
    scheduled: bool,
    bound: u32,
    executions: u64,
}

fn command(cmd: Command) -> String {
    format!("DXRT command {}", cmd as i32)
}

/// IDENTIFY, checked for a DX-M1 with 32-bit device offsets.
fn identify(os: &OsDevice) -> Result<DeviceInfo> {
    let info = os.identify().map_err(|e| Error::system(&command(Command::Identify), &e))?;
    if info.r#type != 0
        || (info.variant != 202 && info.variant != 200)
        || info.num_dma_ch == 0
        || info.mem_size == 0
        || info.mem_size > 1 << 32
        || !info.mem_size.is_multiple_of(PAGE)
        || info.mem_addr > u64::MAX - info.mem_size
    {
        return Err(Error::runtime("expected DX-M1 accelerator with 32-bit device offsets"));
    }
    Ok(info)
}

/// Other processes that have `path` open, among those this user may inspect (run as root
/// for a complete list).
pub(crate) fn holders(path: &Path) -> Result<Vec<u32>> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let node = std::fs::metadata(path).map_err(|e| Error::system(&path.display().to_string(), &e))?;
    if !node.file_type().is_char_device() {
        return Err(Error::runtime(format!("{} is not a character device", path.display())));
    }
    let me = std::process::id();
    let mut pids = Vec::new();
    let Ok(procs) = std::fs::read_dir("/proc") else { return Ok(pids) };
    for entry in procs.flatten() {
        let Some(pid) = entry.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
        if pid == me {
            continue;
        }
        let Ok(fds) = std::fs::read_dir(entry.path().join("fd")) else { continue };
        let open = fds.flatten().any(|fd| {
            std::fs::metadata(fd.path()).is_ok_and(|m| m.file_type().is_char_device() && m.rdev() == node.rdev())
        });
        if open {
            pids.push(pid);
        }
    }
    Ok(pids)
}

/// Reboot the firmware of the device at `path` and return its identity once it answers.
/// Refuses while another process has the node open unless `force` is set: the driver
/// reboots the firmware under every client, and `flock` binds only cooperating ones.
pub(crate) fn recover(path: &Path, force: bool) -> Result<DeviceInfo> {
    let name = path.display().to_string();
    let others = holders(path)?;
    if !others.is_empty() && !force {
        let pids: Vec<String> = others.iter().map(u32::to_string).collect();
        return Err(Error::runtime(format!(
            "{name} is open in process(es) {}; close them first or pass --force",
            pids.join(" ")
        )));
    }
    {
        let os = OsDevice::open(path).map_err(|e| Error::system(&name, &e))?;
        os.try_lock().map_err(|e| Error::system(&format!("lock {name}"), &e))?;
        os.recovery().map_err(|e| Error::system("DXRT recovery", &e))?;
    }
    // The rebooted firmware answers the driver's ping before IDENTIFY returns a full
    // record: retry for up to 5 s.
    let mut attempt = 0;
    loop {
        let result = OsDevice::open(path).map_err(|e| Error::system(&name, &e)).and_then(|os| identify(&os));
        match result {
            Ok(info) => return Ok(info),
            Err(e) if attempt >= 50 => return Err(e),
            Err(_) => attempt += 1,
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

impl Device {
    pub fn open() -> Result<Self> {
        let path = DEVICE;
        let os = OsDevice::open(Path::new(path)).map_err(|e| Error::system(path, &e))?;
        os.try_lock().map_err(|e| Error::system(&format!("lock {path}"), &e))?;
        let info = identify(&os)?;
        Ok(Self { os, info, scheduled: false, bound: 0, executions: 0 })
    }

    /// Execution ABI 3 limits, or all zero when the driver lacks a usable ABI 3.
    pub fn capabilities(&self) -> Result<Capabilities> {
        let caps = match self.os.fast_caps() {
            Ok(c) => c,
            Err(e) if matches!(e.raw_os_error(), Some(libc::EINVAL | libc::ENOTTY | libc::EOPNOTSUPP)) => {
                return Ok(Capabilities::default());
            }
            Err(e) => return Err(Error::system("FAST_CAPS", &e)),
        };
        let page = host_page_size()?;
        let usable = caps.version == dx_uapi::FAST_VERSION
            && caps.max_ops as usize == dx_uapi::MAX_OPS
            && caps.max_plans != 0
            && u64::from(caps.max_mapping) >= PAGE
            && caps.channels == self.info.num_dma_ch
            && page == PAGE;
        Ok(if usable { caps } else { Capabilities::default() })
    }

    /// Execution ABI 3.2 extensions, or all zero on older drivers.
    pub fn extensions(&self) -> Result<CapabilitiesV2> {
        let caps = match self.os.fast_caps_v2() {
            Ok(c) => c,
            Err(e) if matches!(e.raw_os_error(), Some(libc::EINVAL | libc::ENOTTY | libc::EOPNOTSUPP)) => {
                return Ok(CapabilitiesV2::default());
            }
            Err(e) => return Err(Error::system("FAST_CAPS_V2", &e)),
        };
        Ok(if caps.version == dx_uapi::EXTENSION_VERSION { caps } else { CapabilitiesV2::default() })
    }

    /// Map the execution window; `false` when the driver cannot provide one.
    pub fn map(&mut self, bytes: usize) -> Result<MapOutcome> {
        match self.os.map_window(bytes) {
            Ok(()) => Ok(MapOutcome::Mapped),
            Err(e) if e.raw_os_error() == Some(libc::ENOMEM) => Ok(MapOutcome::NoMemory),
            Err(e) if e.raw_os_error() == Some(libc::EOPNOTSUPP) => Ok(MapOutcome::Unsupported),
            Err(e) => Err(Error::system("map DMA window", &e)),
        }
    }

    pub fn install(&mut self, plan: &Plan, io: Option<(Host, Host)>) -> Result<()> {
        self.os.install_plan(plan, io).map_err(|e| Error::system("FAST_PLAN", &e))
    }

    #[cfg(all(not(test), feature = "sim"))]
    pub fn install_bound(&mut self, plan: &Plan, io: Option<(Host, Host)>, original: u32) -> Result<()> {
        self.os.install_bound_plan(plan, io, original).map_err(|e| Error::system("FAST_PLAN", &e))
    }

    /// Plans started so far.
    pub fn executions(&self) -> u64 {
        self.executions
    }

    pub fn execute(&mut self, slot: u32, batch: bool) -> Result<()> {
        self.executions += 1;
        self.os.exec(slot, batch).map_err(|e| Error::system(if batch { "EXEC_BATCH" } else { "EXEC_SYNC" }, &e))
    }

    pub fn submit_async(&mut self, slot: u32) -> Result<()> {
        self.executions += 1;
        self.os.exec_submit(slot).map_err(|e| Error::system("EXEC_SUBMIT", &e))
    }

    pub fn wait_async(&mut self, slot: u32) -> Result<()> {
        self.os.exec_wait(slot).map_err(|e| Error::system("EXEC_WAIT", &e))
    }

    #[allow(dead_code)]
    pub fn exec_chain(&mut self, chain: &Chain) -> Result<()> {
        self.executions += 1;
        self.os.exec_chain(chain).map_err(|e| Error::system("EXEC_CHAIN", &e))
    }

    /// Completion record `index` from the first mapped page: a nonzero request id, status 0,
    /// this process's id and a channel the device has, as the 3.2.2 C++ runtime checks.
    pub fn result(&self, index: usize) -> Result<Response> {
        let bytes: &[u8; 40] = self
            .os
            .window()
            .get(index * 40..index * 40 + 40)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| Error::runtime("invalid v3 completion"))?;
        let r = Response::from_bytes(bytes);
        if r.status != 0
            || r.req_id == 0
            || r.proc_id != std::process::id()
            || r.dma_ch < 0
            || r.dma_ch as u32 >= self.info.num_dma_ch
        {
            return Err(Error::runtime("invalid v3 completion"));
        }
        Ok(r)
    }

    pub fn schedule(&mut self) -> Result<()> {
        self.os
            .schedule(dx_uapi::SCHEDULE_ADD, self.bound)
            .map_err(|e| Error::system(&command(Command::Schedule), &e))?;
        self.scheduled = true;
        Ok(())
    }

    /// Check a device range like the legacy transfer records require.
    pub fn check_range(&self, offset: u32, bytes: u32) -> Result<()> {
        if bytes == 0 || u64::from(offset) + u64::from(bytes) > self.info.mem_size {
            return Err(Error::runtime("invalid DMA range"));
        }
        Ok(())
    }

    /// Register an owned buffer; `false` when the driver falls back to per-transfer mapping.
    pub fn pin(&mut self, id: BufferId, bytes: u32, dir: Direction) -> Result<bool> {
        let pinned = self.register(id, bytes, dir)?;
        if !pinned {
            eprintln!("using per-transfer DMA mapping for {bytes} bytes");
        }
        Ok(pinned)
    }

    /// Register an owned buffer; `false` when the driver lacks the memory or the command.
    pub fn register(&mut self, id: BufferId, bytes: u32, dir: Direction) -> Result<bool> {
        match self.os.register(id, bytes as usize, dir) {
            Ok(()) => Ok(true),
            Err(e) if matches!(e.raw_os_error(), Some(libc::ENOMEM | libc::EOPNOTSUPP)) => Ok(false),
            Err(e) => Err(Error::system(&command(Command::RegisterBuffer), &e)),
        }
    }

    /// Give back an owned buffer before the window is mapped. `false` when the driver does not let go of
    /// a registered one: it then stays owned and pinned until close.
    pub fn release(&mut self, id: BufferId, registered: Option<(u32, Direction)>) -> bool {
        self.os.release(id, registered.map(|(bytes, dir)| (bytes as usize, dir))).is_ok()
    }

    pub fn write_mem(&mut self, host: Host, offset: u32, bytes: u32) -> Result<()> {
        self.check_range(offset, bytes)?;
        self.os
            .write_mem(host, self.info.mem_addr, offset, bytes)
            .map_err(|e| Error::system(&command(Command::WriteMem), &e))
    }

    pub fn read_mem(&mut self, host: Host, offset: u32, bytes: u32) -> Result<()> {
        self.check_range(offset, bytes)?;
        self.os
            .read_mem(host, self.info.mem_addr, offset, bytes)
            .map_err(|e| Error::system(&command(Command::ReadMem), &e))
    }

    /// Copy a staged section of a model file to device memory.
    pub fn upload(&mut self, bytes: &[u8], offset: u32) -> Result<()> {
        let size = u32::try_from(bytes.len()).map_err(|_| Error::invalid("DMA transfer too large"))?;
        self.check_range(offset, size)?;
        self.os
            .write_mem_from(bytes, self.info.mem_addr, offset)
            .map_err(|e| Error::system(&command(Command::WriteMem), &e))
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if self.scheduled
            && let Err(e) = self.os.schedule(dx_uapi::SCHEDULE_REMOVE, self.bound)
        {
            eprintln!("schedule cleanup: {}", Error::system(&command(Command::Schedule), &e));
        }
    }
}
