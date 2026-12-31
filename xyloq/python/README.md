# XyloQ 1.0 Python package

Install the package with Python 3.10 or later. File I/O, text packing and safetensors conversion use the standard library. The `graph` extra installs NumPy for the reference evaluator. The `signatures` extra installs the Ed25519 backend.

```python
from xyloq import Reader

with Reader("spec/examples/exact.xyloq") as model:
    model.verify()
    row = model.row("weight")
    data = model.read_range(row.name, 0, 4)
    for name, program in model.programs():
        plan = model.schedule(name)
        print(name, len(plan["variants"]))
```

The reader uses positional I/O. Multiple threads can read a handle, with `close()` called after they finish. `blocks(name, start, stop)` streams a half-open range using one block at a time. `read_range` returns bytes and checks the requested allocation against the reader budget. The `TrustPolicy` accepts raw public keys, an independently pinned root or a signature requirement.

Use `Writer(path)` as a context manager and add rows in ASCII name order. Each `add_row` takes a dtype, shape, byte length, EOF-terminated binary reader and part number. `finish(manifest, signer=None)` verifies the staged file and returns the published model as a reader.

`from_safetensors` and `to_safetensors` stream plain tensors and preserve their names, types, shapes and supported values. XyloQ represents bfloat16 rows as their two-byte wire values. The reference evaluator uses widened NumPy arrays and rounds bfloat16 results before reuse. Import `VM` and `Session` from `xyloq.core` to run named graph entries. Pass entry names to `Session` to scope its state, and to `reset` to restore those groups.
