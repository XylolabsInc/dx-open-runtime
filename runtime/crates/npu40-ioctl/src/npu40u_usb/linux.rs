// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use crate::{Npu40Device, Result};
use std::{path::Path, sync::Arc};

#[cfg(all(
    target_os = "linux",
    target_endian = "little",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod native {
    use super::*;
    use crate::npu40u_usb::{Calls, Op, Payload, Usb, failure, invalid, is_device_path, put};
    use std::{
        fs::{File, OpenOptions},
        os::{
            fd::AsRawFd,
            unix::fs::{FileTypeExt, OpenOptionsExt},
        },
    };

    struct Fd(File);

    const fn ioctl_number(op: Op) -> libc::c_ulong {
        let (kind, number, direction, len) = op.encoding();
        ((direction << 30) | ((len as u32) << 16) | ((kind as u32) << 8) | number as u32)
            as libc::c_ulong
    }

    pub(super) fn connect(path: &Path) -> Result<Arc<dyn Npu40Device>> {
        // A link under another name leads to the same node, which has to carry the known name.
        let path = &std::fs::canonicalize(path)?;
        if !is_device_path(path) {
            return Err(invalid("expected /dev/npu40_usbN"));
        }
        let fd = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)?;
        if !fd.metadata()?.file_type().is_char_device() {
            return Err(invalid("USB NPU stick USB path is not a character device"));
        }
        // Prefer an error for a core that is in use to waiting for it.
        // SAFETY: plain flag calls on a descriptor this function owns.
        let flagged = unsafe {
            let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFL);
            flags >= 0 && libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) == 0
        };
        if !flagged {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(Arc::new(Usb::connect(Fd(fd), false)?))
    }

    impl Calls for Fd {
        fn call(&mut self, op: Op, arg: &mut [u8], mut payload: Payload<'_>) -> Result<()> {
            let pointer = match &mut payload {
                Payload::None => None,
                Payload::Write(bytes) => Some(bytes.as_ptr() as u64),
                Payload::Read(bytes) => Some(bytes.as_mut_ptr() as u64),
            };
            if let Some(pointer) = pointer {
                put(arg, 0, &pointer.to_le_bytes());
            }
            // SAFETY: argument size matches the LP64 request. The transfer buffer stays borrowed
            // for the synchronous call. Only Read is permitted to carry a device-written pointer.
            let rc = unsafe { libc::ioctl(self.0.as_raw_fd(), ioctl_number(op), arg.as_mut_ptr()) };
            if rc == 0 {
                return Ok(());
            }
            if rc > 0 {
                return Err(invalid("unexpected positive USB NPU stick ioctl return value"));
            }
            Err(failure(op, arg, std::io::Error::last_os_error()))
        }
    }

    #[cfg(test)]
    #[test]
    fn ioctl_lp64_request_encodings() {
        let expected = [
            (Op::HostInfo, 0x80244800),
            (Op::DeviceInfo, 0x80605213),
            (Op::Reserve, 0xc0105202),
            (Op::Free, 0x40085203),
            (Op::Write, 0x40205204),
            (Op::Read, 0xc0205205),
            (Op::WriteLocal, 0x40205206),
            (Op::Start, 0x40045207),
            (Op::Wait, 0x400c5208),
            (Op::Lock, 0xc00d520c),
            (Op::Unlock, 0x4004520d),
        ];
        for (op, value) in expected {
            assert_eq!(ioctl_number(op), value, "{op:?}");
        }
    }
}

pub fn open(path: &Path) -> Result<Arc<dyn Npu40Device>> {
    #[cfg(all(
        target_os = "linux",
        target_endian = "little",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    return native::connect(path);
    #[cfg(not(all(
        target_os = "linux",
        target_endian = "little",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        let _ = path;
        Err(crate::IoctlError::UnsupportedPlatform)
    }
}
