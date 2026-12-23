#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Run a pack on the simulated card and judge the result before a card sees it.

    tools/check_pack.py PACK [--vlm] [--ids FILE ...] [--card DIR] [--ref DIR]
                        [--max-kl X] [--min-top1 X] [--fast-math] [-- TOOL OPTIONS]

PACK holds pack/ and graphs/. Without --ids every eval_refs/*.ids in it is a prompt, and each one
needs its recording or reference.
The check fails if

- the simulator refuses a graph or an output uses memory that nothing wrote,
- a logit is NaN or infinite,
- --card is given and a logit differs from that recorded run,
- --ref is given and a limit is missed (mean KL against the FP32 STEM.lp16 and STEM.arg).

A card run and its repetition need the same host arithmetic. The tools write it to run.json in
the output folder, and --card reads it from there. For a recording without run.json, pass
--fast-math if the recorded run used it, or --default-math if it did not. Without --fast-math,
dx_open_vlm also depends on how the C library rounds exp and tanh (glibc 2.39 and 2.43 differ).
A pass says nothing about speed, and a graph that passes can still hang a card.
"""

import argparse
import array
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BUILD = Path("/tmp/dx-build/release")


def fail(text):
    print(f"FAIL: {text}")
    sys.exit(1)


def floats(path):
    data = array.array("f")
    data.frombytes(path.read_bytes())
    if sys.byteorder == "big":
        data.byteswap()
    return data


def stats(path):
    """Rows, summed KL and top-1 hits of one .stats file."""
    text = path.read_text()
    if text.lstrip().startswith("{"):
        d = json.loads(text)
        return d["rows"], d["kl_sum"], d["top1"]
    words = text.split()
    d = dict(zip(words[::2], words[1::2]))
    return int(d["rows"]), float(d["kl_sum"]), int(d["top1"])


def main():
    args = sys.argv[1:]
    extra = []
    if "--" in args:
        i = args.index("--")
        args, extra = args[:i], args[i + 1 :]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pack", type=Path)
    p.add_argument("--vlm", action="store_true", help="use dx_open_vlm_sim (Qwen3-VL, Qwen3.5, Gemma 4, Nemotron-H)")
    p.add_argument("--tool", type=Path, help=f"program to run (default: the one in {BUILD})")
    p.add_argument("--ids", type=Path, action="append", help="prompt file (repeatable)")
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--threads", type=int, default=4, help="host threads of the tool")
    p.add_argument("--card", type=Path, help="output folder of a recorded --trace --continuation-only run")
    p.add_argument("--ref", type=Path, help="folder with FP32 references")
    p.add_argument("--max-kl", type=float)
    p.add_argument("--min-top1", type=float, help="share of rows, 0 to 1")
    p.add_argument("--output", type=Path, help="keep the outputs here (must not exist)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fast-math", action="store_true")
    mode.add_argument("--default-math", action="store_true")
    a = p.parse_args(args)

    if a.card and a.ref:
        p.error("choose one of --card and --ref")
    if (a.max_kl is not None or a.min_top1 is not None) and not a.ref:
        p.error("--max-kl and --min-top1 need --ref")
    name = "dx_open_vlm_sim" if a.vlm else "dx_open_llm_sim"
    tool = (a.tool or BUILD / name).resolve()
    if not tool.is_file():
        p.error(f"{tool} is missing: see docs/device-interface.md, Run without a card")
    pack, graphs = a.pack / "pack", a.pack / "graphs"
    for d in (pack, graphs):
        if not d.is_dir():
            p.error(f"{d} is missing")

    fast, kv, recorded_run = a.fast_math, None, {}
    if a.card:
        info = a.card / "run.json"
        if info.is_file():
            run = recorded_run = json.loads(info.read_text())
            if run["device"] != "card":
                p.error(f"{info} says that the run was {run['device']}, not on a card")
            if run["numerics"] not in ("default", "fast"):
                p.error(f"{info}: numerics {run['numerics']} is not supported here")
            recorded = run["numerics"] == "fast"
            if (a.fast_math and not recorded) or (a.default_math and recorded):
                p.error(f"{info} says numerics {run['numerics']}")
            fast, kv = recorded, run["kv_dtype"]
            if run.get("prefill") and "--prefill" not in extra:
                extra.append("--prefill")
        elif not (a.fast_math or a.default_math):
            p.error(f"{info} is missing: pass --fast-math or --default-math, as in the recorded run")

    ids = a.ids or sorted((a.pack / "eval_refs").glob("*.ids"))
    if not ids:
        p.error("no prompts: pass --ids")
    if len({f.stem for f in ids}) != len(ids):
        p.error("each prompt needs its own file name")
    if "--ids" in extra:
        p.error("pass --ids before --")
    for f in ids:
        folder, ends = (a.card, [".logits.f32"]) if a.card else (a.ref, [".lp16", ".arg"] if a.ref else [])
        for x in [folder / f"{f.stem}{e}" for e in ends]:
            if not x.is_file():
                p.error(f"{x} is missing: record it, or name the prompts to check with --ids")
    if not a.vlm and (graphs / "resident/resident.txt").is_file() and "--hybrid" not in extra:
        extra.append("--hybrid")  # the decoder on the NPU returns no logits

    work = Path(tempfile.mkdtemp(prefix="dx-check-pack-"))
    try:
        out = a.output or work / "out"
        out.mkdir(parents=True)
        cmd = [str(tool), "--pack", str(pack), "--graphs", str(graphs), "--output", str(out)]
        cmd += ["--ctx", str(a.ctx), "--threads", str(a.threads), "--trace"]
        for f in ids:
            lines = f.read_text().splitlines()
            if len(lines) < 2 or not lines[1].strip():
                if a.ref:
                    p.error(f"{f} has no continuation in its second line, so --ref has nothing to score")
                # A trace needs a continuation. One token is enough for the logits after the prompt.
                f = work / f.name
                f.write_text(f"{lines[0] if lines else ''}\n0\n")
            cmd += ["--ids", str(f)]
        cmd += [f"--{'ref' if a.vlm else 'ref-topk'}", str(a.ref)] if a.ref else ["--continuation-only"]
        cmd += ["--fast-math"] if fast else []
        cmd += ["--kv-dtype", kv] if kv and "--kv-dtype" not in extra else []
        print(f"pack {a.pack}: {len(ids)} prompts, host arithmetic {'fast' if fast else 'default'}", flush=True)
        code = subprocess.run(cmd + extra, check=False).returncode
        if code:
            fail(f"{tool.name} ended with exit code {code}")
        mine_run = json.loads((out / "run.json").read_text())
        for key, what in (("arch", "CPU architecture"), ("libm", "C library")):
            if recorded_run.get(key, mine_run[key]) != mine_run[key]:
                print(f"note: the recorded run had another {what}, which can change logits and sometimes a token")
        if a.ref:
            total = [stats(out / f"{f.stem}.stats") for f in ids]
            for f, (rows, kl, top1) in zip(ids, total):
                print(f"{f.stem}: {rows} rows, KL sum {kl:.6f}, top-1 {top1}")
            rows, kl, top1 = (sum(t[i] for t in total) for i in range(3))
            if not math.isfinite(kl):
                fail("the KL is not finite")
            print(f"{rows} rows, mean KL {kl / rows:.5f}, top-1 {top1 / rows:.4f}")
            if a.max_kl is not None and kl / rows > a.max_kl:
                fail(f"mean KL is above {a.max_kl}")
            if a.min_top1 is not None and top1 / rows < a.min_top1:
                fail(f"top-1 is below {a.min_top1}")
        else:
            differ = 0
            for f in ids:
                mine = out / f"{f.stem}.logits.f32"
                values = floats(mine)
                if not values:
                    fail(f"{f.stem}: no logits")
                if not all(map(math.isfinite, values)):
                    fail(f"{f.stem}: a logit is not finite")
                if a.card:
                    theirs = a.card / mine.name
                    if not theirs.is_file():
                        fail(f"{theirs} is missing")
                    if mine.read_bytes() != theirs.read_bytes():
                        other = floats(theirs)
                        n = sum(x != y for x, y in zip(values, other)) + abs(len(values) - len(other))
                        print(f"{f.stem}: {n} of {len(other)} logits differ")
                        differ += 1
            if differ:
                fail(f"{differ} of {len(ids)} prompts differ from the card")
            if a.card:
                print(f"{len(ids)} of {len(ids)} prompts equal the card in every logit")
        judged = a.card or a.max_kl is not None or a.min_top1 is not None
        print("PASS" if judged else "PASS (every graph ran, every logit is finite; accuracy not judged)")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
