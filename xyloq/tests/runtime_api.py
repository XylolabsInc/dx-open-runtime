"""XyloQ 1.0 dispatch and external storage through the repository entry points."""
import argparse
import copy
import io
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from integration import command
from xyloq import File, Unsupported, Writer, assemble
from xyloq.safetensors import _portable_manifest
from xyloq.wire import canonical, sha

SCHEDULE = {
    "slots": [[2, 0, 0, 0, 8, "image"],
              [1, 0, 0, 0, 1, ""], [1, 0, 0, 8, 2, ""],
              [1, 0, 0, 16, 2, ""], [1, 0, 0, 24, 2, ""]],
    "patches": [], "tables": [],
    "variants": [[0, [1], [1], [[0, [1], [1], [], [0, 2**32 - 1, [[0, 2**32 - 1, [[7, 0, 0]]]]]]]],
                 [1, [2], [3], [[1, [2], [4], [], None],
                                 [0, [4], [3], [], [0, 2**32 - 1, [[0, 2**32 - 1, [[7, 0, 0]]]]]]]]],
}


def check_stage(root, rust):
    header = root / "future.xyloq"
    for prefix, reason in (
        (b"XYLOQ\r\n\x1a\x02\x00", b"major version"),
        (b"XYLOQ\r\n\x1a\x01\x00\x00\x00\x02", b"hash algorithm"),
        (b"XYLOQ\r\n\x1a\x01\x00\x00\x00\x01\x02", b"signature algorithm"),
    ):
        header.write_bytes(prefix)
        try:
            File(header)
        except Unsupported as exc:
            assert reason.decode() in str(exc)
        else:
            raise AssertionError("unknown prefix interpreted as supported")
        result = subprocess.run([rust, "info", header], capture_output=True, timeout=20)
        assert result.returncode == 1 and b"unsupported" in result.stderr and reason in result.stderr
    release = (Path(__file__).resolve().parents[2] / "VERSION").read_text().strip().removeprefix("v")
    assert command(rust, "--version") == f"xyloq {release} (XyloQ 1.0)\n".encode()
    assert subprocess.check_output([sys.executable, "-m", "xyloq", "--version"], timeout=20) == b"XyloQ 1.0\n"

    manifest = _portable_manifest()
    manifest["requires"]["xyloq/dispatch"] = [1, "1.0"]
    graph = manifest["graph"]
    subject = sha(canonical(["identity", graph["functions"], graph["sets"]])).hex()
    manifest["programs"]["p"] = {"fn": "identity", "target": ["mock/device", 1, 1], "needs": {},
                                  "subject": subject, "promise": "exact", "schedule": "schedule"}
    text = dict(manifest, rows={
        "image": ["blob", [], 0, "00" * 8],
        "schedule": ["blob", [], 0, SCHEDULE],
        "weight": ["u8", [1], 1, "67"],
    })
    model, other = root / "python.xyloq", root / "rust.xyloq"
    source = root / "model.json"
    source.write_text(json.dumps(text))
    with assemble(model, text) as f:
        assert f.program_subject("identity") == subject
        f.verify()
        part = f.index.parts[1]
        assert f.read_range("weight", 0, 1) == b"g"
        request = {"program": "p", "variants": [0, 1], "keys": [], "measurement": False}
        f.check_request(request)
        command(rust, "verify", model, "--request", json.dumps(request))
    command(rust, "pack", source, other)
    assert model.read_bytes() == other.read_bytes()
    with File(other) as rust_written:
        assert rust_written.verify()
        assert rust_written.index.parts[1] == part
    alternate = copy.deepcopy(text)
    alternate["rows"]["before"] = ["blob", [], 1, "00"]
    alternate["rows"]["weight"][2] = 2
    alternate["graph"]["functions"]["drafter"] = copy.deepcopy(graph["functions"]["identity"])
    with assemble(root / "changed.xyloq", alternate) as changed:
        assert changed.index.parts[2] == part
        assert changed.program_subject("identity") == subject
    # A published snapshot may link to content in another directory.
    store = root / "cache"
    store.mkdir()
    for path in (model, root / part):
        target = path.rename(store / path.name)
        path.symlink_to(target)
    with File(model) as linked:
        assert linked.verify()
    command(rust, "verify", model)
    print("Runtime API checks: unequal variant length, in-place ports, shared initializer, stable part name, "
          "independent program subject, symlinks and cross-writing passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rust", type=Path)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.scratch) as directory:
        check_stage(Path(directory).resolve(), args.rust.resolve())
