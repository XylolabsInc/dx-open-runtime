<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Golden data generators

These C++ files produce `../data/*.golden`, the reference values that `golden.rs` and `lfm3_fast.rs` compare the Rust kernels against bit for bit. Cargo does not build them.

`kernels.golden` comes from `build.sh`. It holds the 3.0 C++ runtime's `dot`, `rms`, RoPE rotation and attention value update (`dx_open_llm.cpp` at tag `cpp-runtime-3.0.0`), and the `dot` and `rms` of its `lfm3.cpp`. They were built by GCC 15.2 with `-O3 -DNDEBUG -std=gnu++20 -march=native -fopenmp-simd -DDX_OPEN_SIMD` (`lfm3.cpp` adds `-ffp-contract=off`) and run on an AMD Zen 5 (AVX-512) host. Another compiler or CPU sums in another order, so regenerate only on such a host.

`lfm3_fast.golden` comes from `build_fast.sh`. It holds the AVX2 kernels (`exp256`, `hsum256`, SwiGLU and grouped-query attention) of the LFM3 runtime that produced the published S2 results, built with `g++ -O2 -std=gnu++20 -mavx2 -mfma -ffp-contract=off`. The intrinsics fix every rounding, so any x86-64 host with AVX2 and FMA gives the same file.
