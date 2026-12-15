#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Encode a rendered prompt, generate with the dx_open binding, and decode the new IDs."""

import argparse
from pathlib import Path

import dx_open
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("graphs", type=Path)
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-file", type=Path, help="UTF-8 text with the model's chat template applied")
    parser.add_argument("--lfm3", action="store_true", help="LFM3 pack (layout.txt) instead of dims.txt")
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
    llm = dx_open.Llm(str(args.pack), str(args.graphs), lfm3=args.lfm3, ctx=args.ctx)
    ids = llm.generate(tokens, max_new=args.max_new, temperature=args.temperature, seed=args.seed)
    print(tokenizer.decode(ids, skip_special_tokens=True))


if __name__ == "__main__":
    main()
