// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Best-effort DX-M1 chip temperature telemetry reader with graceful offline no-op.

use std::path::Path;

/// Environment variable allowing tests or custom host setups to point at a temperature sysfs file.
pub const TEMP_PATH_ENV: &str = "DX_PROFILER_TEMP_PATH";

/// Read DX-M1 chip temperature in degrees Celsius from sysfs/hwmon when available.
/// Returns `None` gracefully on offline machines, macOS, or when no sensor node exists.
pub fn read_npu_temp_c() -> Option<f64> {
    if let Ok(custom) = std::env::var(TEMP_PATH_ENV)
        && !custom.is_empty()
    {
        return parse_temp_file(Path::new(&custom));
    }

    #[cfg(target_os = "linux")]
    {
        const DIRECT_PATHS: &[&str] = &[
            "/sys/class/dxrt/dxrt0/temp",
            "/sys/class/dxrt/dxrt0/temperature",
            "/sys/class/dxrt/dxrt0/device/hwmon/hwmon0/temp1_input",
        ];
        for path in DIRECT_PATHS {
            if let Some(c) = parse_temp_file(Path::new(path)) {
                return Some(c);
            }
        }
        if let Ok(entries) = std::fs::read_dir("/sys/class/hwmon") {
            for entry in entries.flatten() {
                let dir = entry.path();
                let Ok(name) = std::fs::read_to_string(dir.join("name")) else {
                    continue;
                };
                let lower = name.trim().to_ascii_lowercase();
                if (lower.contains("dxrt") || lower.contains("dxm1") || lower.contains("deepx"))
                    && let Some(c) = parse_temp_file(&dir.join("temp1_input"))
                {
                    return Some(c);
                }
            }
        }
    }

    None
}

/// Parse a temperature sensor file in either degrees Celsius (`48.5`) or millidegrees (`48500`).
pub fn parse_temp_file(path: &Path) -> Option<f64> {
    let raw = std::fs::read_to_string(path).ok()?;
    let val: f64 = raw.trim().parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    let c = if val.abs() > 1000.0 { val / 1000.0 } else { val };
    (-40.0..=150.0).contains(&c).then_some(c)
}
