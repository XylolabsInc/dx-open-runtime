#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Turn pictures into the pixel files that dx_open_vision reads.

The Gemma 4 vision packs have a fixed grid of 48 x 48 patches, so every picture is resized to a
square and a picture that is not square is squeezed. The steps are those of the pack builder: PIL
bicubic to 448 x 448, then the Hugging Face processor's bicubic resize to 768 x 768.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

GRID, PATCH, ROWS = 48, 16, 2520


def pixel_rows(image):
    """[2520][768] FP32 rows in [0, 1]: 2,304 patches of 16 x 16 RGB, then zero padding."""
    if image.mode.startswith(("I", "F")):
        # Pillow clips these values to 0-255 instead of scaling them. The right range depends on the picture.
        raise ValueError(f"{image.filename}: more than 8 bits per channel ({image.mode}); convert it to 8 bits first")
    image = ImageOps.exif_transpose(image).convert("RGB")
    side = GRID * PATCH
    image = image.resize((448, 448), Image.Resampling.BICUBIC).resize((side, side), Image.Resampling.BICUBIC)
    pixels = np.asarray(image, dtype="<f4") / np.float32(255)
    patches = pixels.reshape(GRID, PATCH, GRID, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(GRID * GRID, -1)
    rows = np.zeros((ROWS, patches.shape[1]), dtype="<f4")
    rows[: len(patches)] = patches
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="folder for STEM.f32 and STEM.grid")
    parser.add_argument("image", type=Path, nargs="+")
    args = parser.parse_args()
    if len({path.stem for path in args.image}) != len(args.image):
        parser.error("each picture must have a distinct filename stem")
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        targets = [(args.output / f"{p.stem}.f32", args.output / f"{p.stem}.grid") for p in args.image]
        for target in (t for pair in targets for t in pair):
            if target.exists() or target.is_symlink():
                raise ValueError(f"{target} already exists")
        for path, (pixels, grid) in zip(args.image, targets, strict=True):
            with Image.open(path) as image:
                rows = pixel_rows(image)
            rows.tofile(pixels)
            grid.write_text(f"{GRID} {GRID}\n")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
