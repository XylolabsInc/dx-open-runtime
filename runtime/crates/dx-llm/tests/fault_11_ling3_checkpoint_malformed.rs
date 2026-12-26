// SPDX-License-Identifier: Apache-2.0
//! `dx_llm::ling3::host::Checkpoint` must reject malformed
//! safetensors headers (reversed/overflowing `data_offsets`, non-integer shapes, EOF overrun,
//! header length past file size, non-object JSON root, non-string `weight_map` entries, and
//! overflowing shape products) cleanly without panicking or over-allocating.

use dx_llm::ling3::host::Checkpoint;
use std::fs;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "dx-llm-fault11-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_safetensors(dir: &TempDir, header: &str, payload: &[u8]) {
    let mut f = fs::File::create(dir.0.join("model.safetensors")).unwrap();
    f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    f.write_all(payload).unwrap();
}

#[test]
fn reversed_data_offsets_rejected_without_underflow_panic() {
    let dir = TempDir::new("reversed");
    write_safetensors(&dir, r#"{"t":{"dtype":"F32","shape":[2],"data_offsets":[16,8]}}"#, &[0u8; 16]);
    assert!(Checkpoint::open(&dir.0).is_err());
}

#[test]
fn overflowing_data_offsets_rejected_without_overflow_panic() {
    let dir = TempDir::new("offset-ovf");
    let hdr = format!(r#"{{"t":{{"dtype":"F32","shape":[0],"data_offsets":[{0},{0}]}}}}"#, u64::MAX);
    write_safetensors(&dir, &hdr, &[]);
    assert!(Checkpoint::open(&dir.0).is_err());
}

#[test]
fn non_integer_shape_dimension_rejected() {
    let dir = TempDir::new("bad-shape");
    write_safetensors(&dir, r#"{"t":{"dtype":"F32","shape":["bad",2],"data_offsets":[0,8]}}"#, &[0u8; 8]);
    assert!(Checkpoint::open(&dir.0).is_err());
}

#[test]
fn offsets_past_eof_rejected_before_allocation() {
    let dir = TempDir::new("past-eof");
    // Claims 1 TiB of data in an 8-byte payload file.
    write_safetensors(&dir, r#"{"t":{"dtype":"F32","shape":[2],"data_offsets":[0,1099511627776]}}"#, &[0u8; 8]);
    assert!(Checkpoint::open(&dir.0).is_err());
}

#[test]
fn overflowing_shape_product_rejected_without_panic_or_wrap() {
    let dir = TempDir::new("shape-ovf");
    // 2^32 * 2^32 overflows 64-bit usize (wrapping to 0 in release, panicking in debug).
    write_safetensors(&dir, r#"{"t":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,0]}}"#, &[]);
    let res = Checkpoint::open(&dir.0).and_then(|cp| cp.f32("t"));
    assert!(res.is_err());
}

#[test]
fn header_length_exceeding_file_size_rejected_before_allocation() {
    let dir = TempDir::new("hdr-past-eof");
    let mut f = fs::File::create(dir.0.join("model.safetensors")).unwrap();
    // A 4 KiB header cannot fit in this 16-byte file.
    f.write_all(&(4096u64).to_le_bytes()).unwrap();
    f.write_all(&[0u8; 8]).unwrap();
    drop(f);
    let err = Checkpoint::open(&dir.0).expect_err("header length past EOF must fail");
    assert!(err.to_string().contains("exceeds file length"), "expected pre-allocation file_len rejection, got: {err}",);
}

#[test]
fn non_object_json_header_rejected() {
    let dir = TempDir::new("non-obj");
    write_safetensors(&dir, "[1,2,3]", &[]);
    assert!(Checkpoint::open(&dir.0).is_err(), "non-object safetensors JSON root must return Err");
}

#[test]
fn non_string_weight_map_entry_rejected() {
    let dir = TempDir::new("bad-weight-map");
    fs::write(dir.0.join("model.safetensors.index.json"), r#"{"weight_map":{"t":123}}"#).unwrap();
    assert!(Checkpoint::open(&dir.0).is_err(), "non-string weight_map filename must return Err");
}
