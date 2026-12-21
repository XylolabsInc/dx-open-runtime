// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Routed mixture-of-experts layers on DX-M1: one compiled expert graph
//! serves every expert of a layer by rebinding its WEIGHT region to that
//! expert's row of a table kept in the session arena.

pub mod probe;
pub mod slots;
