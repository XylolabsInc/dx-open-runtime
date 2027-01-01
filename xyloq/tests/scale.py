"""A sparse million-row model for bounded metadata and payload checks."""

import hashlib
import json
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys

from xyloq.safetensors import _portable_manifest
from xyloq.wire import ROW, envelope, sha

COUNT = 1_000_000
BUDGET = 112 << 20
DEFAULT_CAP = 160
REFUSAL = 16 << 20


def make(path):
    record = bytearray(64 * COUNT)
    names = bytearray(7 * COUNT)
    for i in range(COUNT):
        ROW.pack_into(record, 64 * i, 7 * i, 0, 0, 0, *([0] * 8), 4096 * i, 1, i)
        names[7 * i:7 * (i + 1)] = f"r{i:06d}".encode()
    data = b"".join((record, names, sha(bytes(4096)) * COUNT))
    del record, names
    doc = _portable_manifest()
    doc["index"] = [COUNT, COUNT, 0, hashlib.sha256(data).hexdigest(), 7 * COUNT]
    head = envelope(doc, data, COUNT * 4096)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write(head)
        file.truncate(len(head) + COUNT * 4096)
    return head[40:72].hex()


def child():
    cap = int(sys.argv[2]) * 1024
    out = subprocess.run(sys.argv[3:], capture_output=True)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    sys.stdout.buffer.write(out.stdout)
    sys.stderr.buffer.write(out.stderr)
    print(f"peak_kib={peak}", file=sys.stderr)
    if peak >= cap:
        print(f"RSS miss: {peak} KiB >= {cap} KiB", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(out.returncode)


def run(command, cap, timeout=30):
    return subprocess.run([sys.executable, __file__, "--child", str(cap), *map(str, command)], capture_output=True,
                          timeout=timeout)


def scale(path, rust, cap):
    expected = make(path)
    result = {}
    for key, cli in (("rust", [rust]), ("python", [sys.executable, "-m", "xyloq"])):
        times, rss = [], []
        for _ in range(6):
            p = run([*cli, "info", path, "--budget", BUDGET], cap)
            assert p.returncode == 0, p.stderr.decode()
            output = json.loads(p.stdout)
            assert output["rows"] == COUNT and output["root"] == expected
            times.append(output["open_ns"])
            rss.append(int(p.stderr.split(b"peak_kib=")[-1]))
        refused = run([*cli, "info", path, "--budget", REFUSAL], cap)
        assert refused.returncode == 1 and b"index budget" in refused.stderr, refused.stderr
        verified = run([*cli, "verify", path, "--budget", BUDGET], cap, 90)
        assert verified.returncode == 0 and json.loads(verified.stdout)["root"] == expected, verified.stderr
        if key == "rust":
            for row in ("r000000", "r500000", "r999999"):
                p = run([*cli, "extract", path, row, "-", "--budget", BUDGET], cap)
                assert p.returncode == 0 and p.stdout == b"\0", p.stderr
        else:
            p = run([sys.executable, "-c",
                     "import sys; from xyloq import Reader; "
                     "f=Reader(sys.argv[1], budget=112<<20); "
                     "assert all(f.read_range(i,0,1)==bytes(1) for i in ('r000000','r500000','r999999'))",
                     path], cap)
            assert p.returncode == 0, p.stderr
        t = median(times[1:])
        assert t < 10_000_000_000, ("open time miss", key, t)
        verify_rss = int(verified.stderr.split(b"peak_kib=")[-1])
        assert max(*rss, verify_rss) < cap * 1024, ("RSS miss", key, rss, verify_rss)
        result[key] = dict(median_ns=t, samples_ns=times[1:], peak_kib=max(rss), verify_peak_kib=verify_rss)
    print(json.dumps(dict(rows=COUNT, file_bytes=path.stat().st_size, allocated_bytes=path.stat().st_blocks * 512,
                          root=expected, budget=BUDGET, cap=cap << 20, refuse_budget=REFUSAL, results=result), indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child()
    else:
        scale(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) == 4 else DEFAULT_CAP)
