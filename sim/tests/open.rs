// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#[test]
fn opening_without_an_engine_reports_registration_error() {
    let error = dx_rt::driver_capabilities().unwrap_err();
    assert!(error.message.contains("no simulation engine registered"), "{error}");
}
