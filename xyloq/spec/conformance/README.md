# XyloQ 1.0 conformance

Run the corpus with Python 3.10 or later from the repository root.

```sh
python3 spec/conformance/check.py
python3 spec/conformance/check.py -- /path/to/reader-command
```

The runner appends `info FILE`, `verify FILE` and, where a caller request is supplied, `verify FILE --request JSON`. Each successful call prints a JSON object with `root` and `subject` as lowercase hex and exits 0. A format or policy refusal exits 1 and prints its diagnostic to stderr. The runner applies a 20-second limit to each invocation. An implementation can supply a wrapper that translates these calls to its own interface.

| Expected result | Required behavior |
| --- | --- |
| `open` | Refuse the file during metadata or schedule validation. |
| `verify` | Open it, then refuse its payload or patch template. |
| `admission` | Verify it, then refuse the caller request. |
| `valid` | Accept the requested operations and return the listed root and subject. |

[Cases](cases.json) lists the 370 file and caller decisions with primary file digests. [Fixtures](fixtures/) contains independent graph inputs and outputs. The Python graph checks use the tolerances in [limits.json](limits.json). External parts must sit beside their primary file.
