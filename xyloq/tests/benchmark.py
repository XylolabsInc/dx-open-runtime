"""Compare warm metadata opens for identical public checkpoint tensors."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from xyloq import File
from xyloq.safetensors import from_safetensors, inspect, to_safetensors

PIN = "5e3f1108e3cb34ee048634875d8482665b65ac713291a7e32396fb18f6ff0063"


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(memoryview(data).cast("B")).hexdigest()


def child(kind, path):
    if kind == "python":
        start = time.perf_counter_ns()
        obj = File(path)
        stop = time.perf_counter_ns()
        obj.close()
    elif kind == "gguf":
        import gguf

        start = time.perf_counter_ns()
        obj = gguf.GGUFReader(path)
        stop = time.perf_counter_ns()
    else:
        import numpy  # Load the NumPy backend before the timer.
        from safetensors import safe_open

        assert numpy.__version__
        start = time.perf_counter_ns()
        with safe_open(path, framework="numpy") as obj:
            obj.keys()
            stop = time.perf_counter_ns()
    print(stop - start)


def safe_receipt(path):
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as reader:
        return {n: (a.dtype.name, a.shape, digest(a)) for n in reader.keys() for a in [reader.get_tensor(n)]}


def make_gguf(source, path):
    import gguf
    from safetensors import safe_open

    writer = gguf.GGUFWriter(path, "distilbert")
    with safe_open(source, framework="numpy") as reader:
        for name in sorted(reader.keys()):
            writer.add_tensor(name, reader.get_tensor(name))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    reader = gguf.GGUFReader(path)
    return {t.name: (t.data.dtype.name, t.data.shape, digest(t.data)) for t in reader.tensors}


def report(source, output, rust):
    assert file_digest(source) == PIN, "public checkpoint digest"
    with source.open("rb") as stream:
        tensors, _ = inspect(stream)
    xylo = output / "distilbert.xyloq"
    gg = output / "distilbert.gguf"
    roundtrip = output / "distilbert-roundtrip.safetensors"
    source_receipt = safe_receipt(source)
    assert len(tensors) == len(source_receipt)
    assert source_receipt == make_gguf(source, gg), "GGUF tensor identity"
    with from_safetensors(source, xylo) as file:
        assert file.index.n == len(source_receipt)
        to_safetensors(file, roundtrip)
    assert source_receipt == safe_receipt(roundtrip), "XyloQ tensor identity"
    results = {}
    for label, path in (("safetensors", source), ("gguf", gg), ("python", xylo), ("rust", xylo)):
        samples = []
        for _ in range(8):
            if label == "rust":
                out = subprocess.check_output([rust, "info", path], text=True, timeout=10)
                row = json.loads(out)
                assert row["rows"] == len(tensors)
                samples.append(row["open_ns"])
            else:
                out = subprocess.check_output([sys.executable, __file__, "--child", label, str(path)],
                                              text=True, timeout=10)
                samples.append(int(out))
        median = statistics.median(samples[1:])
        assert median < 1_000_000_000, (label, "open time miss", median)
        results[label] = dict(bytes=path.stat().st_size, median_ns=median, samples_ns=samples[1:])
    print(json.dumps(dict(tensors=len(tensors), tensor_bytes=sum(t.length for t in tensors),
                          checkpoint_sha256=PIN, formats=results), indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        child(sys.argv[2], Path(sys.argv[3]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("source", type=Path)
        parser.add_argument("output", type=Path)
        parser.add_argument("rust", type=Path)
        args = parser.parse_args()
        report(args.source, args.output, args.rust)
