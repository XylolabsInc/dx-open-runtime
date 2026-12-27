// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Startup receipts shared by the inference programs.

use dx_rt::{PackedGroupStatus, PathSwitch};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathReceipt {
    pub path: &'static str,
    pub mode: &'static str,
    pub level: &'static str,
    pub source: &'static str,
    pub groups: Option<usize>,
    pub reason: Option<&'static str>,
}

impl PathReceipt {
    pub(crate) fn switched(
        path: &'static str,
        request: PathSwitch,
        mode: &'static str,
        level: &'static str,
        reason: Option<&'static str>,
    ) -> Self {
        let reason = match request {
            PathSwitch::Invalid => Some("invalid_value"),
            _ => reason,
        };
        Self { path, mode, level, source: request.source(), groups: None, reason }
    }

    pub(crate) fn fast(path: &'static str, request: PathSwitch, available: Result<&'static str, &'static str>) -> Self {
        match (request.enabled(false), available) {
            (true, Ok(level)) => Self::switched(path, request, "fast", level, None),
            (true, Err(reason)) => Self::switched(path, request, "default", "reference", Some(reason)),
            (false, _) => Self::switched(path, request, "default", "reference", None),
        }
    }

    pub(crate) fn json(self) -> serde_json::Value {
        let mut value = serde_json::json!({
            "path": self.path, "mode": self.mode, "level": self.level, "source": self.source,
        });
        if let Some(groups) = self.groups {
            value["groups"] = groups.into();
        }
        if let Some(reason) = self.reason {
            value["reason"] = reason.into();
        }
        value
    }

    pub(crate) fn packed(status: PackedGroupStatus) -> Self {
        let active = status.groups != 0;
        let mut receipt = Self::switched(
            "packed_groups",
            status.switch,
            if active { "packed" } else { "default" },
            if active { "npu" } else { "standard" },
            status.reason,
        );
        receipt.groups = Some(status.groups);
        receipt
    }
}

impl fmt::Display for PathReceipt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "path={} mode={} level={} source={}", self.path, self.mode, self.level, self.source)?;
        if let Some(groups) = self.groups {
            write!(f, " groups={groups}")?;
        }
        if let Some(reason) = self.reason {
            write!(f, " reason={reason}")?;
        }
        Ok(())
    }
}

pub(crate) fn host_math() -> PathReceipt {
    PathReceipt {
        path: "host_math",
        mode: "default",
        level: "system-libm",
        source: "build",
        groups: None,
        reason: None,
    }
}

/// The receipt for an invocation whose selected decoder has no packed-group path.
pub fn inactive_packed_groups(reason: &'static str) -> PathReceipt {
    let switch = PathSwitch::read("DX_PACKED_GROUPS");
    PathReceipt::packed(PackedGroupStatus::inactive(switch, reason))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_and_json_use_the_same_receipt_fields() {
        let receipt =
            PathReceipt::packed(PackedGroupStatus { switch: PathSwitch::On, groups: 4, reason: Some("partial") });
        assert_eq!(receipt.to_string(), "path=packed_groups mode=packed level=npu source=env groups=4 reason=partial");
        let invalid = PathReceipt::packed(PackedGroupStatus { switch: PathSwitch::Invalid, groups: 4, reason: None });
        assert_eq!(
            invalid.to_string(),
            "path=packed_groups mode=packed level=npu source=env groups=4 reason=invalid_value"
        );
        assert_eq!(
            receipt.json(),
            serde_json::json!({
                "path":"packed_groups", "mode":"packed", "level":"npu", "source":"env", "groups":4, "reason":"partial"
            })
        );
    }
}
