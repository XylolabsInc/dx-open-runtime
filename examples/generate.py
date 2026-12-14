#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
"""Encode a rendered prompt, run dx_open_llm, and decode the generated IDs."""

import argparse
import subprocess
from pathlib import Path

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("graphs", type=Path)
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-file", type=Path, help="UTF-8 text with the model's chat template applied")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ctx", type=int, default=1024)
    parser.add_argument("--max-new", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.pack / "tokenizer.json"))
    text = args.prompt if args.prompt_file is None else args.prompt_file.read_text(encoding="utf-8")
    tokens = tokenizer.encode(text, add_special_tokens=False).ids
    if not tokens:
        parser.error("the prompt did not produce any tokens")
    args.output.mkdir(parents=True, exist_ok=True)
    ids = args.output / "prompt.ids"
    ids.write_text(" ".join(map(str, tokens)) + "\n")
    subprocess.run(
        [str(args.runner.resolve()), "--pack", str(args.pack), "--graphs", str(args.graphs),
         "--output", str(args.output), "--ids", str(ids), "--ctx", str(args.ctx),
         "--max-new", str(args.max_new), "--temperature", str(args.temperature), "--seed", str(args.seed)],
        check=True,
    )
    result = map(int, (args.output / "prompt.tokens").read_text().split())
    print(tokenizer.decode(list(result), skip_special_tokens=True))


if __name__ == "__main__":
    main()
