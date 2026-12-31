// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Optional breakdown of dispatch and host work. Snapshot the same counters at the
//! prefill and decode boundaries as the ordinary dispatch report.

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

#[derive(Clone, Copy)]
pub(crate) enum Metric {
    Submit,
    Snapshot,
    Overlap,
    Spin,
    Poll,
    Upload,
    InputCalls,
    InputBytes,
    InputTime,
    OutputCalls,
    OutputBytes,
    OutputTime,
    Dequant,
    Mixing,
    Gdn,
    Attention,
}

const COUNT: usize = Metric::Attention as usize + 1;

const FIELDS: [(Metric, &str); COUNT] = [
    (Metric::Submit, "submit_ns"),
    (Metric::Snapshot, "snapshot_ns"),
    (Metric::Overlap, "overlap_ns"),
    (Metric::Spin, "spin_ns"),
    (Metric::Poll, "poll_ns"),
    (Metric::Upload, "program_upload_ns"),
    (Metric::InputCalls, "expert_writes"),
    (Metric::InputBytes, "expert_write_bytes"),
    (Metric::InputTime, "expert_write_ns"),
    (Metric::OutputCalls, "expert_reads"),
    (Metric::OutputBytes, "expert_read_bytes"),
    (Metric::OutputTime, "expert_read_ns"),
    (Metric::Dequant, "expert_dequant_ns"),
    (Metric::Mixing, "mix_norm_ns"),
    (Metric::Gdn, "gdn_ns"),
    (Metric::Attention, "attention_ns"),
];

#[derive(Default)]
pub(super) struct Timings([AtomicU64; COUNT]);

#[derive(Clone, Copy, Default)]
pub(super) struct Totals([u64; COUNT]);

impl Timings {
    pub(super) fn totals(&self) -> Totals {
        Totals(std::array::from_fn(|i| self.0[i].load(Ordering::Relaxed)))
    }
}

impl Totals {
    pub(super) fn since(self, earlier: Self) -> BTreeMap<String, u64> {
        FIELDS
            .into_iter()
            .map(|(field, name)| {
                let i = field as usize;
                (name.to_owned(), self.0[i].saturating_sub(earlier.0[i]))
            })
            .collect()
    }
}

impl DispatchCounters {
    #[inline]
    pub(crate) fn moe_start(&self) -> Option<Instant> {
        self.moe_timing.as_ref().map(|_| Instant::now())
    }

    #[inline]
    pub(super) fn moe_add(&self, metric: Metric, value: u64) {
        if let Some(t) = &self.moe_timing {
            t.0[metric as usize].fetch_add(value, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn moe_since(&self, metric: Metric, start: Option<Instant>) {
        if let Some(t) = start {
            self.moe_add(metric, Self::since(t));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_uses_phase_deltas_and_is_absent_by_default() {
        let counters = DispatchCounters {
            moe_timing: Some(Timings::default()),
            ..DispatchCounters::default()
        };
        counters.moe_add(Metric::InputCalls, 11);
        let before = counters.totals();
        counters.moe_add(Metric::InputCalls, 3);
        counters.moe_add(Metric::OutputBytes, 512);
        let report = counters.totals().since(before);
        let fields = report.moe_timing.unwrap();
        assert_eq!(fields.len(), COUNT);
        assert_eq!(fields["expert_writes"], 3);
        assert_eq!(fields["expert_read_bytes"], 512);
        assert_eq!(fields["submit_ns"], 0);
        let empty = DispatchTotals::default();
        assert!(empty.since(empty).moe_timing.is_none());
    }
}
