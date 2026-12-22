// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use dx_llm::{Error, Result};
use std::collections::BTreeSet;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

pub(super) fn prepare_outputs(dir: &Path, clips: &[PathBuf], suffixes: &[&str]) -> Result<()> {
    fs::create_dir_all(dir).map_err(|e| Error::system(&format!("mkdir {}", dir.display()), &e))?;
    let dir = dir.canonicalize().map_err(|e| Error::system(&format!("resolve {}", dir.display()), &e))?;

    let mut inputs = BTreeSet::new();
    for clip in clips {
        // Check both the directory entry and the target when an input is a symlink.
        inputs.extend(clip.canonicalize().ok());
        if let (Some(parent), Some(name)) = (clip.parent(), clip.file_name())
            && let Ok(parent) = parent.join(".").canonicalize()
        {
            inputs.insert(parent.join(name));
        }
    }
    let mut outputs = Vec::new();
    for stem in clips.iter().filter_map(|clip| clip.file_stem()) {
        for suffix in suffixes {
            let mut name = stem.to_os_string();
            name.push(suffix);
            let path = dir.join(name);
            if inputs.contains(&path) {
                return Err(Error::invalid(format!("output {} is also an input file", path.display())));
            }
            outputs.push(path);
        }
    }
    for path in outputs {
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(Error::system(&format!("remove {}", path.display()), &e)),
        }
    }
    Ok(())
}
