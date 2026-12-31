"""Cross-language writing, fixed-seed properties and reference graph checks."""

import argparse
import concurrent.futures
import io
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile

from graphs import graphs
from stateful import stateful
from xyloq import File, Limit, Malformed, Policy, TrustPolicy, Writer, assemble
from xyloq.safetensors import from_safetensors, inspect, to_safetensors
from xyloq.wire import BLOCK, parse
from xyloq.safetensors import _portable_manifest

SPEC = Path(__file__).resolve().parents[1] / "spec"
SEED = 0x58594C4F


def command(rust, *args, code=0):
    done = subprocess.run([rust, *args], capture_output=True, timeout=20)
    assert done.returncode == code, (args, done.returncode, done.stderr.decode(errors="replace"))
    return done.stdout


def rejects(error, operation):
    try:
        operation()
    except error:
        return
    raise AssertionError(f"{error.__name__} expected")


def cross(root, rust):
    cases = json.loads((SPEC / "conformance/cases.json").read_text())
    paths = sorted({case["file"] for case in cases if case["stage"] == "valid" and "request" not in case})
    count = 0
    for rel in paths:
        src = SPEC / rel
        with File(src) as base:
            if base.signed or base.minor != 0:
                continue
            text = base.text()
            parts = base.index.parts[1:]
        a, b = root / "python.xyloq", root / "rust.xyloq"
        payload = root / "model.json"
        text["rows"] = dict(reversed(tuple(text["rows"].items())))
        payload.write_text(json.dumps(text))
        with assemble(a, parse(payload.read_bytes(), strict=False)) as result:
            assert result.root
        command(rust, "pack", payload, b)
        assert a.read_bytes() == b.read_bytes() == src.read_bytes(), rel
        for name in parts:
            assert (src.parent / name).read_bytes() == (root / name).read_bytes(), (rel, name)
        with File(b) as result:
            assert result.verify() == json.loads(command(rust, "verify", a))["root"]
        count += 1
    print(f"Golden bidirectional writes: {count} models")


def properties(root, rust):
    rng = random.Random(SEED)
    path = root / "property.xyloq"
    ranges = 0
    for case in range(26):
        model = _portable_manifest()
        rows = {"a": ("blob", (), 0, rng.randbytes(BLOCK + 9 if case == 0 else rng.randint(1, 8193))),
                "scope:w": ("i16", (32,), 1, rng.randbytes(64))}
        with Writer(path) as writer:
            for name, (dt, shape, part, raw) in rows.items():
                writer.add_row(name, dt, shape, len(raw), io.BytesIO(raw), part)
            with writer.finish(model) as f:
                assert f.verify() == json.loads(command(rust, "verify", path))["root"]
                for name, (_, _, _, raw) in rows.items():
                    for _ in range(6):
                        a = rng.randrange(len(raw) + 1)
                        b = rng.randint(a, min(len(raw), a + 128))
                        expected = raw[a:b]
                        assert f.read_range(name, a, b - a) == expected
                        assert command(rust, "extract", path, name, "-", str(a), str(b - a)) == expected
                        ranges += 1
                if case == 0:
                    expected = rows["a"][3][BLOCK - 4:BLOCK + 5]
                    assert f.read_range("a", BLOCK - 4, 9) == expected
                    assert command(rust, "extract", path, "a", "-", str(BLOCK - 4), "9") == expected
                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                        assert list(pool.map(lambda _: f.read_range("a", BLOCK - 4, 9), range(80))) == [expected] * 80
    with File(path) as pinned:
        expected = pinned.read("a")
        with Writer(path) as writer:
            writer.add_row("a", "blob", [], 1, io.BytesIO(b"Q"))
            with writer.finish(_portable_manifest()) as fresh:
                assert fresh.read("a") == b"Q"
        assert pinned.read("a") == expected
    with File(path) as f:
        with path.open("r+b") as stream:
            stream.seek(f.base)
            stream.write(b"R")
        rejects(Malformed, lambda: f.read("a"))
        assert command(rust, "verify", path, code=1) == b""
    with Writer(path) as writer:
        rejects(Malformed, lambda: writer.add_row("broken", "blob", [], 2, io.BytesIO(b"x")))
        rejects(Malformed, lambda: writer.finish(_portable_manifest()))
    print(f"Properties: seed 0x{SEED:08x}, 26 models, {ranges} random range pairs, 80 concurrent reads")


def other_contracts(root):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    signed = root / "signed.xyloq"
    key = Ed25519PrivateKey.generate()
    trust = TrustPolicy(require_signature=True, public_keys=(key.public_key().public_bytes_raw(),))
    with Writer(signed) as writer:
        writer.add_row("a", "blob", [], 1, io.BytesIO(b"x"))
        with writer.finish(_portable_manifest(), key) as source:
            assert source.signed and source.read("a") == b"x"
    rejects(Policy, lambda: File(signed))
    with File(signed, policy=trust) as signed_file:
        assert signed_file.verify() == signed_file.root

    with File(SPEC / "conformance/vectors/valid/group.xyloq") as f:
        p = f.schedule("p")
        placements = {6: 0, 7: 0, 8: 0x30000000C, 10: 0x30000001C}
        images = f.relocate("p", p["variants"][0][0], placements)
        for key, data in images.items():
            initial = f.read(p["slots"][key].row)
            assert len(initial) == len(data) and initial != data
        assert images
        rejects(Limit, lambda: f.relocate("p", p["variants"][0][0], placements, image_budget=0))

    initial = root / "input.safetensors"
    converted = root / "converted.xyloq"
    result = root / "roundtrip.safetensors"
    doc = {"1.path 不": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
           "__metadata__": {"key": "opaque"}}
    header = json.dumps(doc).encode()
    initial.write_bytes(struct.pack("<Q", len(header)) + header + b"\x80\x3f\x00\x80")
    with from_safetensors(initial, converted) as file:
        to_safetensors(file, result)
    with result.open("rb") as out:
        rows, metadata = inspect(out)
        assert rows[0].name == "1.path 不" and rows[0].dtype == "bf16" and metadata == {"key": "opaque"}
        out.seek(rows[0].offset)
        assert out.read() == b"\x80\x3f\x00\x80"
    print("Trust policy, relocation and safetensors roundtrip passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rust", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    rust = args.rust.resolve()
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        root = Path(directory).resolve()
        cross(root, rust)
        properties(root, rust)
        other_contracts(root)
    graphs()
    stateful()


if __name__ == "__main__":
    main()
