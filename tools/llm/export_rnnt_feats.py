#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export unpadded Nemotron 3.5 ASR log-mel files for dx_open_rnnt."""

import argparse
from pathlib import Path

from transformers import AutoProcessor
from transformers.audio_utils import load_audio


def export_clip(processor, path, output):
    rate = processor.feature_extractor.sampling_rate
    audio = load_audio(str(path), sampling_rate=rate)
    batch = processor(audio, sampling_rate=rate, padding=False, return_attention_mask=True, return_tensors="np")
    features = batch["input_features"][0]
    mask = batch["attention_mask"][0]
    if features.ndim != 2 or mask.shape != features.shape[:1]:
        raise ValueError(f"{path}: attention_mask must match the feature frames")

    valid_frames = int((mask == 1).sum())
    if not (mask[:valid_frames] == 1).all() or not (mask[valid_frames:] == 0).all():
        raise ValueError(f"{path}: attention_mask must be a prefix of ones followed by zeros")
    if valid_frames == 0:
        raise ValueError(f"{path}: at least one valid mel frame is required")
    features[:valid_frames].astype("<f4", copy=False).tofile(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="local Hugging Face snapshot")
    parser.add_argument("--output", type=Path, required=True, help="feature output directory")
    parser.add_argument("audio", type=Path, nargs="+")
    args = parser.parse_args()
    if len({path.stem for path in args.audio}) != len(args.audio):
        parser.error("each audio file must have a distinct filename stem")
    try:
        processor = AutoProcessor.from_pretrained(args.snapshot, local_files_only=True)
        args.output.mkdir(parents=True, exist_ok=True)
        for path in args.audio:
            export_clip(processor, path, args.output / f"{path.stem}.f32")
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
