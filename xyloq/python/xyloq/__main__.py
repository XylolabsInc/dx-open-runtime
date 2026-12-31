import argparse
import json
import sys
from pathlib import Path

from . import File, TrustPolicy, assemble
from .wire import DEFAULT_BUDGET, parse


def summary(file):
    return {
        "root": file.root, "subject": file.subject, "signer": file.signer, "minor": file.minor,
        "rows": file.index.n, "programs": len(file.dispatch), "file_bytes": file.file_bytes,
        "external_parts": len(file.index.parts) - 1, "manifest_bytes": file.manifest_bytes,
        "index_bytes": len(file.index.data), "dispatch_bytes": file.dispatch_bytes, "open_ns": file.open_ns,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m xyloq")
    parser.add_argument("--version", action="version", version="XyloQ 1.0")
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("info", "verify", "pack", "from-safetensors", "to-safetensors"):
        sub = subs.add_parser(command)
        sub.add_argument("file", type=Path)
        sub.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
        if command in ("pack", "from-safetensors", "to-safetensors"):
            sub.add_argument("output", type=Path)
        if command in ("info", "verify", "to-safetensors"):
            sub.add_argument("--signed-only", action="store_true")
            sub.add_argument("--trust-key", action="append", default=[], type=Path)
            sub.add_argument("--root", type=bytes.fromhex)
        if command == "verify":
            sub.add_argument("--request", type=json.loads)
    args = parser.parse_args(argv)
    try:
        if args.command in ("pack", "from-safetensors"):
            if args.command == "pack":
                with args.file.open("rb") as stream:
                    doc = parse(stream.read(args.budget + 1), strict=False, budget=args.budget)
                file = assemble(args.output, doc, args.budget)
            else:
                from .safetensors import from_safetensors

                file = from_safetensors(args.file, args.output, budget=args.budget)
            with file:
                print(json.dumps(summary(file)))
            return 0
        keys = []
        for path in args.trust_key:
            with path.open("rb") as stream:
                key = stream.read(33)
            if len(key) != 32:
                raise ValueError("public key length")
            keys.append(key)
        policy = TrustPolicy(args.signed_only, args.root, tuple(keys))
        with File(args.file, policy=policy, budget=args.budget) as file:
            if args.command == "verify":
                file.verify()
                if args.request is not None:
                    file.check_request(args.request)
            elif args.command == "to-safetensors":
                from .safetensors import to_safetensors

                to_safetensors(file, args.output)
            print(json.dumps(summary(file)))
        return 0
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        print(f"xyloq: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
