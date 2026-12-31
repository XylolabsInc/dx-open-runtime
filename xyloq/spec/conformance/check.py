#!/usr/bin/env python3
"""Check an implementation against the format corpus using its command-line adapter."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent


def verify_fixture_hashes():
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = HERE / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"fixture digest differs for {name}")


def read_cases():
    cases = json.loads((HERE / "cases.json").read_text())
    actual = {str(p.relative_to(SPEC)) for folder in (
        "examples", "second", "bad", "conformance/vectors/valid", "conformance/vectors/invalid",
    ) for p in (SPEC / folder).glob("*.xyloq")}
    if actual != {case["file"] for case in cases}:
        raise ValueError("case inventory differs")
    for name, digest in {c["file"]: c["sha256"] for c in cases}.items():
        if hashlib.sha256((SPEC / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"fixture digest differs for {name}")
    requests = {str(p.relative_to(SPEC)) for p in (HERE / "vectors/requests").glob("*/*.json")}
    if requests != {case["request"] for case in cases if "request" in case}:
        raise ValueError("request inventory differs")
    return cases


def outcome(reader, case):
    path = str(SPEC / case["file"])
    calls = [("open", ["info", path]), ("verify", ["verify", path])]
    if "request" in case:
        req = (SPEC / case["request"]).read_text()
        calls.append(("admission", ["verify", path, "--request", req]))
    for step, command in calls:
        result = subprocess.run(reader + command, text=True, capture_output=True, timeout=20)
        if result.returncode == 1 and "panicked" not in result.stderr and "Traceback" not in result.stderr:
            return step, result.stderr.strip()
        if result.returncode:
            raise RuntimeError(f"exit {result.returncode} in {step}: {result.stderr.strip()}")
        info = json.loads(result.stdout)
        if case["stage"] == "valid":
            for attr in ("root", "subject"):
                if info.get(attr) != case[attr]:
                    raise ValueError(f"{attr} {info.get(attr)!r} != {case[attr]!r}")
    return "valid", ""


def conformance(reader):
    verify_fixture_hashes()
    counts = Counter()
    failures = 0
    for case in read_cases():
        label = case.get("request", case["file"])
        try:
            stage, diagnostic = outcome(reader, case)
            counts[stage] += 1
            if stage != case["stage"]:
                raise ValueError(f"expected {case['stage']}, got {stage}: {diagnostic}")
        except (ValueError, OSError, subprocess.TimeoutExpired, RuntimeError) as error:
            print(f"MISS {label}: {error}", file=sys.stderr)
            failures += 1
    print(f"{shlex.join(reader)} {sum(counts.values())} decisions "
          + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) + f", failures={failures}")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", nargs=argparse.REMAINDER,
                        help="reader command after --, defaults to python -m xyloq")
    args = parser.parse_args()
    reader = args.reader[1:] if args.reader and args.reader[0] == "--" else args.reader
    if not reader:
        reader = [sys.executable, "-m", "xyloq"]
        pythonpath = str(SPEC.parent / "python")
        if os.environ.get("PYTHONPATH"):
            pythonpath += os.pathsep + os.environ["PYTHONPATH"]
        os.environ["PYTHONPATH"] = pythonpath
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    return bool(conformance(reader))


if __name__ == "__main__":
    raise SystemExit(main())
