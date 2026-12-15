// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
use std::fmt;
use std::io;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// A caller argument does not fit the model or session.
    InvalidArgument,
    /// A graph index or range is outside the session.
    OutOfRange,
    /// The model file is invalid.
    Model,
    /// A system call failed; the payload is the errno.
    System(i32),
    /// The device, driver or session state does not allow the operation.
    Runtime,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
}

impl Error {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into() }
    }

    pub fn runtime(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Runtime, message)
    }

    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidArgument, message)
    }

    pub fn range(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::OutOfRange, message)
    }

    /// `context: strerror` for a failed system call.
    pub fn system(context: &str, error: &io::Error) -> Self {
        let Some(errno) = error.raw_os_error() else {
            return Self::runtime(format!("{context}: {error}"));
        };
        let text = io::Error::from_raw_os_error(errno).to_string();
        let text = text.split(" (os error").next().unwrap_or(&text).to_owned();
        Self::new(ErrorKind::System(errno), format!("{context}: {text}"))
    }

    pub fn errno(&self) -> Option<i32> {
        match self.kind {
            ErrorKind::System(e) => Some(e),
            _ => None,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

impl From<dxnn::Error> for Error {
    fn from(e: dxnn::Error) -> Self {
        let kind = if e.invalid_argument { ErrorKind::InvalidArgument } else { ErrorKind::Model };
        Self::new(kind, e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Run `f`, turning a panic into an [`ErrorKind::Runtime`] error so it never crosses a C or
/// Python boundary.
pub fn catch_panic<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|payload| {
        let text = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".to_string());
        Err(Error::runtime(format!("internal error: {text}")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catch_panic_returns_runtime_error() {
        let e = catch_panic(|| -> Result<()> { panic!("bad {}", 7) }).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Runtime);
        assert_eq!(e.message, "internal error: bad 7");
        assert_eq!(catch_panic(|| Ok(3)).unwrap(), 3);
    }
}
