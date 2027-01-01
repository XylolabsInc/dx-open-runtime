// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Open format extensions for `dx-open-runtime`:
//! - Zero-copy `mmap` `.dxpack` (`DXPK` v1) archive loader and verifier ([`DxPackArchive`]).
//! - Optional `.dxnn` v9 `xylo_ext` reader ([`read_xylo_ext`], [`read_xylo_ext_path`]).
//! - DX-M1 weight widths checked against `xylo_ext` quantization metadata and `quant.json`
//!   ([`weight_fetches`], [`verify_quant`], [`QuantFile`]).
//! - Single-copy LPDDR5 shared weight memory planner ([`SharedWeightPlanner`]).
//! - `dxm1-open 3.2.2` ABI 4 execution chain scheduler ([`ExecChainScheduler`]).
//! - Declarative pre/post-processing ([`PrePostProcessor`]).
//! - Multi-cut CPU/NPU DAG executor ([`HybridGraphExecutor`], [`GraphBackend`]).
//! - Declarative architecture translator ([`DeclarativeModelConfig`]).

pub mod archive;
pub mod format;
pub mod hybrid;
pub mod model_config;
pub mod planner;
pub mod prepost;
pub mod quant;
pub mod scheduler;
pub mod schema;
pub mod xylo_ext;
pub mod xyloq_layout;

pub use archive::{DxPackArchive, VerifyReport};
pub use dxnn::crc32;
pub use format::{
    Compression, DXPK_MAGIC, DXPK_VERSION, DxPackHeader, FLAG_HAS_COMPRESSION, FLAG_HAS_SHA256,
    FLAG_HAS_SHARED_WEIGHT_POOL, HEADER_SIZE, PAGE_ALIGN, SectionKind, TOC_ENTRY_SIZE, TOC_FLAG_PAGE_ALIGNED, TocEntry,
    sha256_bytes,
};
#[cfg(any(feature = "sim", all(target_os = "linux", target_pointer_width = "64")))]
pub use hybrid::DxRtBackend;
pub use hybrid::{GraphBackend, HybridGraphExecutor, MockGraphBackend, TensorValue};
pub use model_config::{DeclarativeModelConfig, WorkloadClass};
pub use planner::{DEFAULT_DXM1_LPDDR5_BYTES, GraphMemoryBinding, MemoryPlan, PoolBinding, SharedWeightPlanner};
pub use prepost::{Detection, LetterboxTransform, PrePostProcessor};
pub use quant::{
    DownRotation, DownRotationLayer, GraphQuant, QUANT_FILE, QuantFile, QuantSummary, WeightFetch, group_graphs,
    tile_widths, verify_graphs, verify_load, verify_load_file, verify_quant, weight_fetches,
};
pub use scheduler::{
    ABI4_MAX_CHAIN, ChainGroup, ExecChainScheduler, LoweredAlias, PLAN_FLAG_SKIP_IN, PLAN_FLAG_SKIP_OUT,
    ScheduledChain, ScheduledPlanSlot,
};
pub use schema::{
    ActivationKind, ArchFamily, ArchSpec, AsyncPipelineSpec, AudioMelHint, BufferAlias, BundledGraphDesc, ChainStep,
    ClassificationHint, CoreSchedule, DXPACK_MANIFEST_VERSION, DagNode, DagOp, DagTensorSpec, DxPackManifest,
    EncoderLink, ExecChainSpec, GraphRole, GraphTensorDesc, GroupQuantSpec, HostDType, HostTensorEntry, HostTensorRole,
    HybridDag, ImatrixRef, IoHints, LayerKind, LetterboxHint, NormKind, OutlierChannelSpec, QuantBlock, QuantExt,
    RgbNormalizeHint, RopeScaling, TensorLayout, WeightBits, WeightPoolDesc, WeightSliceRef, XYLO_EXT_VERSION, XyloExt,
    YoloHint,
};
pub use xylo_ext::{read_xylo_ext, read_xylo_ext_path};

use std::fmt;

/// Error category returned by `dx-pack` operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    Format,
    Checksum,
    Invalid,
    Io,
    Runtime,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
}

impl Error {
    pub fn format(msg: impl Into<String>) -> Self {
        Self { kind: ErrorKind::Format, message: msg.into() }
    }

    pub fn checksum(msg: impl Into<String>) -> Self {
        Self { kind: ErrorKind::Checksum, message: msg.into() }
    }

    pub fn invalid(msg: impl Into<String>) -> Self {
        Self { kind: ErrorKind::Invalid, message: msg.into() }
    }

    pub fn io(msg: impl Into<String>) -> Self {
        Self { kind: ErrorKind::Io, message: msg.into() }
    }

    pub fn runtime(msg: impl Into<String>) -> Self {
        Self { kind: ErrorKind::Runtime, message: msg.into() }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dx-pack ({:?}): {}", self.kind, self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
