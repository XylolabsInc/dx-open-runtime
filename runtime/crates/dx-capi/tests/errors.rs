// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! C ABI error paths that do not need a device.
#![allow(unsafe_code)]

use dx_open::*;
use std::ffi::{CStr, CString};

fn last_error() -> String {
    // SAFETY: dx_last_error returns a valid NUL-terminated string.
    unsafe { CStr::from_ptr(dx_last_error()) }.to_string_lossy().into_owned()
}

#[test]
fn version_is_the_crate_version() {
    // SAFETY: dx_version returns a static NUL-terminated string.
    let v = unsafe { CStr::from_ptr(dx_version()) };
    assert_eq!(v.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
}

#[test]
fn missing_model_reports_the_path() {
    let model = CString::new("/nonexistent/model.dxnn").unwrap();
    let graphs = [model.as_ptr()];
    // SAFETY: graphs holds one valid C string.
    let s = unsafe { dx_session_open(graphs.as_ptr(), 1, DxSubmission::Automatic as i32, 250) };
    assert!(s.is_null());
    assert_eq!(last_error(), "DXNN v9: cannot open /nonexistent/model.dxnn");
    // SAFETY: a valid C string.
    let rt = unsafe { dx_runtime_open(model.as_ptr(), DxSubmission::Fast as i32, 0) };
    assert!(rt.is_null());
}

#[test]
fn null_and_empty_arguments_are_rejected() {
    // SAFETY: null pointers are documented as rejected.
    unsafe {
        assert!(dx_session_open(std::ptr::null(), 0, DxSubmission::Automatic as i32, 0).is_null());
        assert_eq!(last_error(), "a session needs at least one graph");
        assert!(dx_runtime_open(std::ptr::null(), DxSubmission::Automatic as i32, 0).is_null());
        assert_eq!(last_error(), "null pointer argument");
        assert_eq!(dx_device_info(std::ptr::null_mut()), DxStatus::InvalidArgument);
        assert_eq!(
            dx_session_run_f32(
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut()
            ),
            DxStatus::InvalidArgument
        );
        assert!(dx_llm_logits(std::ptr::null(), std::ptr::null_mut()).is_null());
        dx_session_close(std::ptr::null_mut());
        dx_runtime_close(std::ptr::null_mut());
        dx_llm_close(std::ptr::null_mut());
    }
}

#[test]
fn unknown_submission_mode_is_rejected() {
    let model = CString::new("/nonexistent/model.dxnn").unwrap();
    // SAFETY: a valid C string.
    let rt = unsafe { dx_runtime_open(model.as_ptr(), 7, 0) };
    assert!(rt.is_null());
    assert_eq!(last_error(), "unknown submission mode");
}

#[test]
fn contradicting_quant_metadata_is_refused_before_the_device_opens() {
    // A packed W4/W6 graph whose xylo_ext quant section declares W8.
    let fixture = concat!(env!("CARGO_MANIFEST_DIR"), "/../dx-pack/tests/data/ffn.packed.w8-ext.dxnn");
    let model = CString::new(fixture).unwrap();
    let graphs = [model.as_ptr()];
    let want = format!("{fixture}: command 2 PE0 fetches W4 weights; default_bits declares W8");
    // SAFETY: graphs holds one valid C string.
    let s = unsafe { dx_session_open(graphs.as_ptr(), 1, DxSubmission::Automatic as i32, 250) };
    assert!(s.is_null());
    assert_eq!(last_error(), want);
    // SAFETY: a valid C string.
    let rt = unsafe { dx_runtime_open(model.as_ptr(), DxSubmission::Automatic as i32, 250) };
    assert!(rt.is_null());
    assert_eq!(last_error(), want);
    // Argument errors still come first.
    // SAFETY: a valid C string.
    assert!(unsafe { dx_runtime_open(model.as_ptr(), 7, 0) }.is_null());
    assert_eq!(last_error(), "unknown submission mode");
}
