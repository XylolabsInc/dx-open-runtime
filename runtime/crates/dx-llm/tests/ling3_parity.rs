// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Whole-model parity of the Ling-3.0 runner on the host stand-in: greedy tokens from
//! inclusionAI/Ling-3.0-tiny (revision 9a98e35f) must equal the publisher's layers run in FP32
//! with PyTorch, for two short prompts and 12 new tokens each. Needs the checkpoint and about
//! 20 GB of RAM; run in release:
//!
//! ```sh
//! LING3_CKPT=/path/to/Ling-3.0-tiny cargo test --release -p dx-llm --test ling3_parity -- --ignored
//! ```

use dx_llm::ling3::{host, runner::Runner};

/// (prompt, FP32 greedy continuation). "The capital of France is" and "1, 2, 3, 4, 5,".
const CASES: [(&[u32], &[u32]); 2] = [
    (&[678, 7706, 300, 11406, 341], &[13997, 13, 198, 198, 29615, 11, 268, 2838, 723, 4026, 259, 22365]),
    (
        &[16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220, 20, 11],
        &[220, 21, 11, 220, 22, 11, 220, 23, 11, 220, 24, 11],
    ),
];

#[test]
#[ignore = "needs LING3_CKPT (the Ling-3.0-tiny checkpoint) and a release build"]
fn greedy_tokens_match_the_fp32_reference() {
    let root = std::env::var("LING3_CKPT").expect("set LING3_CKPT");
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(16));
    let (cfg, w, mut npu) = host::load(std::path::Path::new(&root), threads).unwrap();
    let mut r = Runner::new(cfg, w, 64, threads).unwrap();
    for (prompt, want) in CASES {
        r.reset();
        let got = r.generate(&mut npu, prompt, want.len(), None, |_, _| {}).unwrap();
        assert_eq!(got, want, "prompt {prompt:?}");
    }
}
