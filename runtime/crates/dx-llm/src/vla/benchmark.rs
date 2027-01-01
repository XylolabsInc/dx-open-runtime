// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

pub use super::projection::hostenc_bench::HostEncodingBench;
use super::*;
use std::fs::{File, create_dir, remove_dir_all};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;

const BASE: &str = "\
vla 1
model smolvla
image 512 16 4 2
vision 768 12 12 3072 128 1e-6
prefix 960 16 2560 128 1e-5
expert 720 16 2048 1e-5
attention 15 5 64 10000 2
features 49280 48 6 32 6 32
embedding 30.98386677 30.98386677
flow 10 0.004 4
";

/// Two synthetic cameras through the same vision code used by inference.
#[derive(Debug)]
pub struct VisionBench {
    model: Vla,
    images: [Image; 2],
}

impl VisionBench {
    pub fn new(rows: usize) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        if !matches!(rows, 128 | 256 | 512) {
            return Err("expected 128, 256 or 512 rows".into());
        }
        let mut config = Config::parse(BASE)?;
        config.vision_rows = rows;
        let layout = Layout::new(&config);
        let dir = std::env::temp_dir().join(format!("dx-vla-vision-{}", std::process::id()));
        create_dir(&dir)?;
        let dir = Scratch(dir);
        let path = dir.0.join("host.f32");
        write_host(&path, &layout)?;
        let host = Tensors::open(&path, layout.host.iter().map(|(name, count)| (name.as_str(), *count)))?;
        let projections = projection::mock_projections(&layout)?;
        let model = Vla { config, layout, host, token_embed: None, projections, exact_host_math: false };
        let images = std::array::from_fn(|cam| Image {
            height: 480,
            width: 640,
            pixels: (0..480 * 640 * 3).map(|i| (37 * i + i / 103 + cam * 53) as u8).collect(),
        });
        Ok(Self { model, images })
    }

    pub fn run(&mut self) -> Result<(Timing, u64)> {
        self.run_with(&Off)
    }

    pub fn set_exact_host_math(&mut self, exact: bool) {
        self.model.set_exact_host_math(exact);
    }

    pub fn run_profiled(&mut self) -> Result<(Timing, u64, VisionProfile)> {
        let profile = VisionProfile::default();
        let (time, checksum) = self.run_with(&profile)?;
        Ok((time, checksum, profile))
    }

    fn run_with(&mut self, profile: &impl Measure) -> Result<(Timing, u64)> {
        let Vla { config, layout, host, token_embed, projections, exact_host_math } = &mut self.model;
        let mut runner = Runner {
            attention: None,
            c: config,
            layout,
            host,
            token_embed: token_embed.as_ref(),
            projections: projections.as_mut(),
            exact: *exact_host_math,
        };
        let mut time = Timing::default();
        let start = Instant::now();
        let tokens = runner.vision_cameras(&self.images, &mut time, profile)?;
        time.wall = ms(start);
        let checksum = observation::fingerprint(tokens.iter().flat_map(|v| v.to_le_bytes()));
        Ok((time, checksum))
    }
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = remove_dir_all(&self.0);
    }
}

fn write_host(path: &Path, layout: &Layout) -> std::io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    file.write_all(b"DXVLAF32")?;
    file.write_all(&(layout.host.len() as u64).to_le_bytes())?;
    for (name, count) in &layout.host {
        let mut field = [0u8; 64];
        field[..name.len()].copy_from_slice(name.as_bytes());
        file.write_all(&field)?;
        file.write_all(&(*count as u64).to_le_bytes())?;
    }
    for (id, (name, count)) in layout.host.iter().enumerate() {
        if name.starts_with("vision_") {
            let base = f32::from(name.ends_with("_weight"));
            for i in 0..*count {
                let v = base + 0.002 * (((37 * i + id) % 97) as f32 - 48.0);
                file.write_all(&v.to_le_bytes())?;
            }
        } else {
            file.seek(SeekFrom::Current((4 * count) as i64))?;
        }
    }
    let len = file.stream_position()?;
    file.get_ref().set_len(len)
}
