// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! What every command-line tool shares at its start: `--version` with the dx-open-runtime release
//! and the commit, and the check that the CPU has the instructions the tool was built with.

/// Print the version line and return true when `--version` or `-V` is the first argument.
pub fn printed(tool: &str) -> bool {
    let asked = std::env::args().nth(1).is_some_and(|a| a == "--version" || a == "-V");
    if asked {
        let build = option_env!("DX_OPEN_BUILD").unwrap_or("not a release (commit unknown)");
        println!("{tool}, dx-open-runtime {build}");
    }
    asked
}

/// Stops the tool with one line where AVX2 or FMA is missing or the system does not save the YMM registers. The compiler may use both anywhere,
/// even before `main`, where such a CPU would only report an illegal instruction. The loader calls
/// this from `.init_array` before any code of the tool itself. Tools built for a generic CPU
/// don't have it.
#[cfg(all(target_arch = "x86_64", target_os = "linux", target_feature = "avx2", target_feature = "fma"))]
#[allow(unsafe_code)]
mod cpu {
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    use std::ffi::c_void;

    unsafe extern "C" {
        fn write(fd: i32, buf: *const c_void, count: usize) -> isize;
        fn _exit(status: i32) -> !;
    }

    const FMA: u32 = 1 << 12;
    const OSXSAVE: u32 = 1 << 27;
    const AVX2: u32 = 1 << 5;
    /// The operating system saves the XMM and YMM registers.
    const YMM_STATE: u32 = 0b110;

    #[used]
    #[unsafe(link_section = ".init_array")]
    static CHECK: extern "C" fn() = check;

    // Integer registers only: no float, array or string is built here, so no AVX instruction is needed.
    #[inline(never)]
    extern "C" fn check() {
        let ok = __cpuid(0).eax >= 7
            && __cpuid(1).ecx & (FMA | OSXSAVE) == FMA | OSXSAVE
            && __cpuid_count(7, 0).ebx & AVX2 != 0
            && xcr0() & YMM_STATE == YMM_STATE;
        if !ok {
            const TEXT: &[u8] =
                b"AVX2 and FMA are not available on this PC, but the dx-open-runtime tools need them. No device was opened.\n";
            // SAFETY: TEXT is a valid buffer of the given length; _exit ends the process without
            // running anything else.
            unsafe {
                write(2, TEXT.as_ptr().cast(), TEXT.len());
                _exit(1)
            }
        }
    }

    fn xcr0() -> u32 {
        let low: u32;
        // SAFETY: the caller has checked OSXSAVE, so the CPU has XGETBV; it only reads a register.
        unsafe {
            std::arch::asm!("xgetbv", in("ecx") 0, out("eax") low, out("edx") _, options(nomem, nostack));
        }
        low
    }
}
