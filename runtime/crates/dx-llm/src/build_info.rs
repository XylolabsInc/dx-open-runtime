// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The CPU features this binary was compiled for, and the startup guard the CLIs share.
//!
//! The host math (attention, vectorized `exp`/`tanh`, GELU, norms) relies on AVX2 and FMA being
//! enabled at compile time on x86-64; the repository's `.cargo/config.toml` sets
//! `target-cpu=x86-64-v3`. A build without it still gives the same results but runs the host
//! math several times slower, which once pushed a timed device hold past its deadline. The CLIs
//! therefore log the compiled features at startup and refuse to run on x86-64 without AVX2 and
//! FMA unless `DX_ALLOW_GENERIC_BUILD=1` is set.

use crate::{Error, Result};

/// `(avx2, fma)` as compiled into this binary (always `(true, true)` off x86-64, where the
/// guard does not apply).
pub fn compiled_simd() -> (bool, bool) {
    if cfg!(target_arch = "x86_64") {
        (cfg!(target_feature = "avx2"), cfg!(target_feature = "fma"))
    } else {
        (true, true)
    }
}

/// One line for the startup log: target arch and the compiled SIMD features.
pub fn summary() -> String {
    let (avx2, fma) = compiled_simd();
    format!(
        "build: arch={} avx2={} fma={} avx512f={}",
        std::env::consts::ARCH,
        avx2,
        fma,
        cfg!(target_feature = "avx512f")
    )
}

/// Log [`summary`] to stderr and fail on an x86-64 build without AVX2 and FMA, unless
/// `allow_generic` or `DX_ALLOW_GENERIC_BUILD=1`.
pub fn check(tool: &str, allow_generic: bool) -> Result<()> {
    eprintln!("{tool}: {}", summary());
    let (avx2, fma) = compiled_simd();
    let allowed = allow_generic || std::env::var("DX_ALLOW_GENERIC_BUILD").is_ok_and(|v| v == "1");
    if !(avx2 && fma) && !allowed {
        return Err(Error::invalid(format!(
            "{tool} was built without AVX2/FMA (build from the repository root so .cargo/config.toml \
             sets target-cpu=x86-64-v3), or set DX_ALLOW_GENERIC_BUILD=1 to run it anyway"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_names_the_arch_and_features() {
        let s = summary();
        assert!(s.contains(std::env::consts::ARCH) && s.contains("avx2=") && s.contains("fma="));
    }

    #[test]
    fn override_always_passes() {
        assert!(check("test", true).is_ok());
    }
}
