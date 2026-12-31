// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use thiserror::Error;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("N40 error: {0}")]
    N40(#[from] npu40_n40::N40Error),

    #[error("device ioctl error: {0}")]
    Ioctl(#[from] npu40_ioctl::IoctlError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("mode '{0}' is not supported by this N40 archive")]
    UnsupportedMode(npu40_n40::CoreMode),

    #[error("input size mismatch: expected {expected} elements, got {actual}")]
    InputSizeMismatch { expected: usize, actual: usize },

    #[error("model has no compiled subgraph bundles")]
    EmptyModel,

    #[error("safetensors error: {0}")]
    Safetensors(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("async worker pool disconnected")]
    WorkerDisconnected,

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
}

pub type Result<T> = std::result::Result<T, RuntimeError>;
