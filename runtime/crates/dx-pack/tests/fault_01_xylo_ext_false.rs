// SPDX-License-Identifier: Apache-2.0
//! inline `xylo_ext` must preserve JSON `false` booleans.

use dx_pack::{crc32, read_xylo_ext_path};
use std::fs;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempFile(PathBuf);

impl TempFile {
    fn new(name: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "dx-pack-fault01-{name}-{}-{}.dxnn",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ));
        Self(path)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[test]
fn inline_xylo_ext_preserves_false_booleans() {
    let ext_json = concat!(
        r#"{"version":1,"#,
        r#""quant":{"two_plane_residual":false},"#,
        r#""io_hints":{"#,
        r#""rgb_normalize":{"mean":[0.0,0.0,0.0],"std":[1.0,1.0,1.0],"bgr":false},"#,
        r#""classification":{"apply_softmax":false,"top_k":5,"temperature":1.0}"#,
        r#"},"#,
        r#""metadata":{"flag_false":false,"flag_true":true}}"#,
    );

    let mut offset = 32usize;
    let header = loop {
        let text = format!(
            r#"{{"version":9,"schema_version":1,"payload_offset":{offset},"payload_size":0,"hw_config":{{"chip_version":"M1A","mac":4}},"data":{{"xylo_ext":{ext_json}}}}}"#
        );
        if offset == 32 + text.len() {
            break text;
        }
        offset = 32 + text.len();
    };

    let tmp = TempFile::new("inline-bools");
    let mut file = fs::File::create(&tmp.0).unwrap();
    for word in [u32::from_le_bytes(*b"DXNN"), 9, header.len() as u32, 0, crc32(header.as_bytes()), 0, 0, 0] {
        file.write_all(&word.to_le_bytes()).unwrap();
    }
    file.write_all(header.as_bytes()).unwrap();
    drop(file);

    let ext = read_xylo_ext_path(&tmp.0).unwrap().expect("inline xylo_ext must be parsed");
    assert!(!ext.quant.expect("quant").two_plane_residual, "two_plane_residual=false must not flip to true");
    let io = ext.io_hints.expect("io_hints");
    assert!(!io.rgb_normalize.expect("rgb_normalize").bgr, "bgr=false must not flip to true");
    assert!(!io.classification.expect("classification").apply_softmax, "apply_softmax=false must not flip to true");
    assert_eq!(ext.metadata.get("flag_false"), Some(&serde_json::Value::Bool(false)));
    assert_eq!(ext.metadata.get("flag_true"), Some(&serde_json::Value::Bool(true)));
}
