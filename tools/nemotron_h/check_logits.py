#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Trace the Nemotron-H FP32 host backend and compare every row with Transformers."""

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path

import numpy as np


PATHS = {
    "token-by-token": [],
    "p16": ["--prefill", "--prefill-seq", "16"],
    "p128": ["--prefill", "--prefill-seq", "128"],
    "p16+p128": ["--prefill"],
}


def trace(path, shape):
    expected = math.prod(shape) * 4
    if path.stat().st_size != expected:
        raise ValueError(f"{path.name}: expected {expected} bytes, got {path.stat().st_size}")
    return np.memmap(path, mode="r", dtype="<f4", shape=shape)


def compare(reference, actual):
    max_abs = max_rms = 0.0
    top1 = 0
    for start in range(0, len(reference), 8):
        ref, got = reference[start:start + 8], actual[start:start + 8]
        if not (np.isfinite(ref).all() and np.isfinite(got).all()):
            raise ValueError(f"non-finite logits at rows {start} to {start + len(ref) - 1}")
        error = np.subtract(ref, got, dtype=np.float64)
        max_abs = max(max_abs, float(np.abs(error).max()))
        max_rms = max(max_rms, float(np.sqrt(np.square(error).mean(axis=1)).max()))
        top1 += int(np.count_nonzero(ref.argmax(axis=1) == got.argmax(axis=1)))
    return max_abs, max_rms, top1


def check(binary, work, output, ctx, threads, abs_limit, rms_limit):
    fixtures = work / "fixtures"
    manifest = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))
    cases = manifest["cases"]
    if not cases:
        raise ValueError("empty fixture manifest")
    vocab = manifest["vocab"]
    command = [
        str(binary.resolve()), "--pack", str(work / "pack"), "--host-fp32", str(work / "projections.f32"),
        "--trace", "--ctx", str(ctx), "--threads", str(threads),
    ]
    for case, spec in cases.items():
        prompt, decode = spec["prompt_tokens"], spec["decode_tokens"]
        if min(prompt, decode) < 1 or prompt + decode > ctx:
            raise ValueError(f"{case}: need prompt and cached decode rows within --ctx")
        command += ["--ids", str(fixtures / f"{case}.ids")]

    passed = True
    for path, extra in PATHS.items():
        directory = output / path
        subprocess.run([*command, "--output", str(directory), *extra], check=True)
        for case, spec in cases.items():
            prompt, decode = spec["prompt_tokens"], spec["decode_tokens"]
            prefill = ["prefill_batch"] * prompt if extra else ["prefill"] * (prompt - 1) + ["first"]
            with (directory / f"{case}.csv").open(newline="", encoding="utf-8") as stream:
                stages = [row["stage"] for row in csv.DictReader(stream)]
            if stages != prefill + ["decode"] * decode:
                raise ValueError(f"{path} {case}: trace did not run the requested prompt and decode paths")
            shape = (prompt + decode, vocab)
            filename = f"{case}.logits.f32"
            ref = trace(fixtures / filename, shape)
            got = trace(directory / filename, shape)
            for stage, positions in (("prompt", slice(None, prompt)), ("decode", slice(prompt, None))):
                actual, expected = got[positions], ref[positions]
                max_abs, max_rms, top1 = compare(expected, actual)
                ok = max_abs <= abs_limit and max_rms <= rms_limit and top1 == len(expected)
                passed &= ok
                print(f"{path} {case} {stage} max_abs={max_abs:.9e} max_row_rms={max_rms:.9e} "
                      f"top1={top1}/{len(expected)} {'PASS' if ok else 'FAIL'}", flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--max-abs", type=float, default=2e-3)
    parser.add_argument("--max-rms", type=float, default=2e-4)
    args = parser.parse_args()
    if min(args.threads, args.ctx) < 1 or not all(
        math.isfinite(limit) and limit > 0 for limit in (args.max_abs, args.max_rms)
    ):
        parser.error("thread count, context and error limits must be finite and positive")
    try:
        ok = check(args.bin, args.work, args.output, args.ctx, args.threads, args.max_abs, args.max_rms)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
