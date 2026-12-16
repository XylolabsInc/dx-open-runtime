<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Golden data generators

Standalone C++ generators (not built by Cargo) producing `../data/*.golden` for bit-exact Rust kernel tests (`golden.rs`, `lfm3_fast.rs`):

- `build.sh` -> `kernels.golden`: `dot`, `rms`, RoPE, and attention value update from `cpp-runtime-3.0.0` `dx_open_llm.cpp`, plus `dot` and `rms` from `lfm3.cpp`. Built with GCC 15.2 `-O3 -DNDEBUG -std=gnu++20 -march=native -fopenmp-simd -DDX_OPEN_SIMD` (`lfm3.cpp` adds `-ffp-contract=off`) on AMD Zen 5 (AVX-512); regenerate only on matching compiler and CPU.
- `build_fast.sh` -> `lfm3_fast.golden`: S2 AVX2 kernels (`exp256`, `hsum256`, SwiGLU, GQA) built with `g++ -O2 -std=gnu++20 -mavx2 -mfma -ffp-contract=off`. Intrinsics fix rounding across any x86-64 AVX2+FMA host.
