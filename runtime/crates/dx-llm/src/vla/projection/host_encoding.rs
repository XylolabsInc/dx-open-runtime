// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::RowScratch;
use crate::quant::{EncodeParallel, encode_vla_rows};
use dx_rt::VlaRowInput;

const CHANNELS: usize = 64;

impl RowScratch {
    pub(super) fn prepare_encoded(
        &mut self,
        encoding: &VlaRowInput,
        x: &[f32],
        width: usize,
        rows: usize,
        scale: Option<&[f32]>,
        reuse_gains: bool,
    ) {
        let live = x.len() / width;
        let planes = encoding.planes();
        let padded = width.next_multiple_of(CHANNELS);
        self.gains.resize(live, 1.0);
        self.encoded.resize(rows * padded * planes, 0);
        encode_vla_rows(
            encoding,
            x,
            width,
            width,
            live,
            rows,
            scale,
            reuse_gains,
            &mut self.gains,
            &mut self.row_band,
            &mut self.encoded,
            EncodeParallel::Global,
        );
    }
}
