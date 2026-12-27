// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::ffi::OsStr;

/// The request for a runtime path. Unset and invalid input both use the path's default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PathSwitch {
    #[default]
    Unset,
    Off,
    On,
    Invalid,
}

impl PathSwitch {
    pub fn read(name: &str) -> Self {
        Self::parse(std::env::var_os(name).as_deref())
    }

    pub fn parse(value: Option<&OsStr>) -> Self {
        match value {
            None => Self::Unset,
            Some(value) if value == "0" => Self::Off,
            Some(value) if value == "1" => Self::On,
            Some(_) => Self::Invalid,
        }
    }

    pub fn enabled(self, default: bool) -> bool {
        match self {
            Self::On => true,
            Self::Off => false,
            Self::Unset | Self::Invalid => default,
        }
    }

    pub fn source(self) -> &'static str {
        if self == Self::Unset { "default" } else { "env" }
    }
}
