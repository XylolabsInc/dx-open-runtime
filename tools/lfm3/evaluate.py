#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare complete FP32 logit rows and collect decode timing."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

VOCAB = 128000


def output_rows(path):
    floats = np.memmap(path, mode="r", dtype="<f4")
    if not floats.size or floats.size % VOCAB:
        raise ValueError(f"invalid logit trace {path}")
    return floats.reshape(-1, VOCAB)


def logits(reference_path, observed_path):
    a, b = output_rows(reference_path), output_rows(observed_path)
    if a.shape != b.shape:
        raise ValueError(f"{observed_path} has shape {b.shape}, expected {a.shape}")
    maximum, matches = 0.0, 0
    cosines = []
    for ref, test in zip(a, b, strict=True):
        x, y = ref.astype(np.float64), test.astype(np.float64)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"non-finite logits in {observed_path}")
        maximum = max(maximum, float(np.max(np.abs(x - y))))
        matches += int(x.argmax() == y.argmax())
        cosines.append(float(np.sum(x * y) / (math.sqrt(np.sum(x * x)) * math.sqrt(np.sum(y * y)))))
    return {"rows": len(a), "max_abs_diff": maximum, "top1_matches": matches,
            "mean_cosine": float(np.mean(cosines)), "min_cosine": min(cosines)}


def integer_ids(path):
    return [int(value) for value in path.read_text().split()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("observed", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--generation", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--fp32-gate", action="store_true")
    parser.add_argument("--bit-exact", action="store_true")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    if args.fp32_gate and not args.generation:
        parser.error("the FP32 gate requires unforced generation")
    tokenizer = None
    if args.tokenizer:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))

    names = args.only or [p.name.removesuffix(".logits.f32") for p in sorted(args.reference.glob("*.logits.f32"))]
    if not names:
        raise ValueError("no reference traces")
    checks = {}
    timings = []
    for name in names:
        filename = f"{name}.logits.f32"
        entry = logits(args.reference / filename, args.observed / filename)
        if args.generation:
            expected = [int(value) for value in (args.reference / f"{name}.ids").read_text().splitlines()[1].split()]
            ids = integer_ids(args.generation / f"{name}.tokens")
            entry["greedy_tokens_equal"] = expected == ids
            if tokenizer:
                entry["generation"] = tokenizer.decode(ids, skip_special_tokens=True)
        timing_path = (args.generation or args.observed) / f"{name}.csv"
        if timing_path.is_file():
            with timing_path.open() as stream:
                rows = [row for row in csv.DictReader(stream) if row["stage"] == "decode"]
            timings.extend((float(row["wall_ms"]), float(row["npu_ms"]), float(row["runtime_ms"])) for row in rows)
        checks[name] = entry

    stats = {
        "rows": sum(item["rows"] for item in checks.values()),
        "top1_matches": sum(item["top1_matches"] for item in checks.values()),
        "max_abs_diff": max(item["max_abs_diff"] for item in checks.values()),
        "mean_cosine": sum(item["mean_cosine"] * item["rows"] for item in checks.values()) /
                       sum(item["rows"] for item in checks.values()),
        "min_cosine": min(item["min_cosine"] for item in checks.values()),
        "prompts": checks,
    }
    if timings:
        wall, device, runtime = np.asarray(timings).mean(axis=0)
        stats["decode"] = {
            "tokens": len(timings), "ms_per_token": wall, "tokens_per_sec": 1000.0 / wall,
            "npu_ms": device, "overhead_ms": wall - device, "runtime_ms": runtime,
        }
    if args.fp32_gate:
        stats["fp32_pass"] = (stats["max_abs_diff"] < 1e-4 and stats["top1_matches"] == stats["rows"] and
                              len(checks) >= 8 and all(item["greedy_tokens_equal"] for item in checks.values()))
    args.output.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({key: value for key, value in stats.items() if key != "prompts"}, indent=2))
    if args.fp32_gate and not stats["fp32_pass"]:
        raise SystemExit("FP32 parity gate failed")
    if args.bit_exact and stats["max_abs_diff"] != 0:
        raise SystemExit("vendor and open runtime traces differ")


if __name__ == "__main__":
    main()
