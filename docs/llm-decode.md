<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# LLM decode

`dx_open_llm` keeps the projection and LM-head graphs of a model on the DX-M1 and runs embeddings, norms, RoPE, attention, SwiGLU and sampling on the host. The [runtime README](../runtime/README.md#llm-decoding) has commands and flags, and [pack layouts](runtime-reference.md#pack-layouts) lists the files of a pack.

## Dense decoder

Each layer has the graphs `qkv`, `o`, `mlp_in` and `mlp_out`. A layer with `lXX_ffn` runs its FFN in one call. Weights of any width work, as long as each graph has the scale tables it was built with ([quantization](runtime-reference.md#weights-and-scales)).

### Sharded projections and the FP32 spin pool

A pack can split a layer's `qkv`, `o` or fused `ffn2` graph into shards `lXX_{qkv,o,ffn2}_sN.dxnn`, numbered from `s0` without gaps, at least two. The runtime runs the shards of a graph together on the NPU cores (v0.1.2 or later). `qkv` and `o` shards hold different output rows; the outputs of `ffn2` shards are summed. All layers with a split `ffn2` need the same number of parts, otherwise the pack is refused.

With `--threads 2` or more, FP32 KV and no prefill graphs, attention runs on worker threads that spin between tokens. The results are the same as with one thread.

### Dense text embeddings

`dx_open_llm --embed` turns a dense pack with prefill graphs and no LM head, for example Qwen3-Embedding-4B, into a text embedder. For each `--ids` file it writes the L2-normalized vector of the last token to `<stem>.embed.f32`, and the times to `<stem>.csv`.

- `--planes 2` runs each projection a second time on the rounding error of its INT8 input. This is more precise and takes twice as many NPU calls.
- `--pack-texts` puts several short texts into one frame. The vectors stay the same, and short texts take less time. `frames.csv` lists the texts, tokens and times of each frame. A text longer than a frame runs alone.

## LFM3 decoder

`--lfm3` runs LFM3-1.7B and the text part of LFM3-VL-2B. Optional `lXX_conv` and `lXX_ffn` graphs fuse the two projections of a ShortConv or FFN; the released W6 pack uses both. `--compat-3.0` selects the host arithmetic of the 3.0 runtime.

## Vocabulary projection

LM-head shards `headNN` hold consecutive vocabulary ranges and run as one group, unless you pass `--no-batch`. After a change to a pack, compare teacher-forced logits before you look at answers ([accuracy checks](vlm-and-prefill.md#accuracy-checks)).

## Ling-3.0 (experimental)

[Ling-3.0-tiny-DEEPX](https://huggingface.co/Xylolabs/Ling-3.0-tiny-DEEPX) decodes at 19 tokens/s with 128 and with 512 prompt tokens on a DX-M1 with firmware 2.8.1, with embeddings, routing, norms, the attention mixers and sampling on the host CPU ([benchmarks](https://huggingface.co/Xylolabs/Ling-3.0-tiny-DEEPX/blob/main/BENCHMARKS.md)). To build a pack yourself, use `ling3_plus.py` of dx-open-compiler v0.2.0 or newer; `--shared-bits 6` and `--cal-ids` give a pack of the same size and similar quality in the simulator, which has not run on a card. Export a pack again if the runner refuses it because `ling3.json` has no `mla_q_rows`.

```sh
dx_open_llm --ling3-host CKPT --ids FILE [--ids FILE ...] [--max-new N] [--threads N] [--ctx N] [--layers N] [--ignore-eos]
dx_open_llm --ling3-sim PACK --ids FILE [--ids FILE ...] [--steps N] [--sim DXCC_SIM] [--threads N] [--trace DIR] [--ctx N] [--host-route]
dx_open_llm --ling3 PACK --ids FILE [--ids FILE ...] [--steps N] [--threads N] [--trace DIR] [--ctx N] [--verify-tables] [--batch] [--batch-packed] [--batch-tails] [--host-route] [--profile] [--ignore-eos]
dx_open_llm --ling3-plan PACK
```

| Mode | Runs |
| --- | --- |
| `--ling3-host` | the publisher's checkpoint folder in FP32 on the CPU |
| `--ling3-sim` | a pack (`ling3.json` or its folder) with `dxcc-sim`; a token takes seconds |
| `--ling3` | a pack on the card |
| `--ling3-plan` | checks the graphs and prints the device memory the pack needs, without a card |

Each `--ids` file has one line of token IDs. Decoding is greedy. The generated IDs go to stdout, and the time to the first token and per later token to stderr.

| Option | Default | Effect |
| --- | --- | --- |
| `--threads`, `--ctx` | 1, 2048 | host threads, context length |
| `--max-new`, `--steps` | 16 | tokens to generate |
| `--ignore-eos` | off | go on after the end-of-text token, for timing |
| `--layers N` | all | run only the first N layers |
| `--sim` or `DXCC_SIM` | `dxcc-sim` on `PATH` | simulator, or the Unix socket of a server that takes the same arguments |
| `--trace DIR` | off | write each call's input and output as raw FP32 files, numbered in call order, to an empty folder; card and simulator use the same names |
| `--verify-tables` | off | read the expert tables back after the upload and stop on a difference |
| `--batch` | off | run calls that share an input as one group; same results; fails if the driver's window is too small for the largest group |
| `--batch-packed` | off | `--batch` with less data copied back per group |
| `--batch-tails` | off | run a projection and its split-off rows as one group |
| `--host-route` | off | run MoE routing and combining on the host even when the pack has NPU router and combine graphs |
| `--profile` | off | print calls, mean wall time, mean time on the card and total per kind of graph |

`--batch-packed` and `--batch-tails` together take 6.9 MB more device memory than `--ling3-plan` prints. A run stops with an error if a graph has probably not written its output.

## Resident Qwen3 decode (experimental)

These graphs need an unreleased compiler: no dx-open-compiler release has `dxcc resident` yet.

The whole decoder of a text-only Qwen3-1.7B or Qwen3-4B runs on the card, and only token IDs come back. `dx_open_llm` uses this mode when the graph folder has a `resident/` folder from `dxcc resident`, or with `--resident-dir DIR` or `--plan`. `--hybrid` turns it off.

```sh
dxcc resident --pack pack --context 256 -o graphs/resident
dx_open_llm --pack pack --graphs graphs --plan
dx_open_llm --pack pack --graphs graphs --ids prompt.ids --max-new 16 --output out
```

- The context is a multiple of 64 from 64 to 2048, at most the pack's RoPE rows. `--ctx` can set a lower limit.
- `--plan` checks the graphs and their total size against the 3.92 GiB of the card without opening it. The card must also support a coherent ABI 3 window that holds a graph's input and output; large contexts can need the larger window of driver 3.2.
- The pack needs per-layer QKV and O graphs with split or fused FFNs, or full mega blocks; a sharded head with its scales; and attention with Q/K RMSNorm, 128 channels per head and no bias. Layer shards, two graph banks and BF16 outliers are not supported.
- Batched prefill, logits, KV types other than FP32, `--async-reap`, `--verify-shared-weights` and profiling are not available.
- `--trace` writes the ID the card selects at each position to `<stem>.argmax`. With `--ref-topk DIR`, `<stem>.stats` has the rows and the top-1 matches with `<stem>.arg`.

To sample with a temperature, compile a noise table with the same seed and at least `max_new * number_of_prompts` rows. A row takes 607,744 bytes on the card. The random stream differs from that of the hybrid decoder.

```sh
dxcc resident --pack pack --context 256 --draws 16 --seed 41 -o sampled
dx_open_llm --pack pack --graphs graphs --resident-dir sampled --temperature 0.7 --seed 41 --max-new 16 --plan
dx_open_llm --pack pack --graphs graphs --resident-dir sampled --temperature 0.7 --seed 41 --max-new 16 --ids prompt.ids --output samples
```

## NPU attention (experimental)

These graphs need an unreleased compiler: no dx-open-compiler release has `dxcc npu-attn` yet.

`--npu-attn DIR` moves attention over the KV cache to the card and leaves the rest of the dense decoder as it is:

```sh
dxcc npu-attn --pack pack --context 256 -o npu-attn
dx_open_llm --pack pack --graphs graphs --npu-attn npu-attn --ctx 256 --plan
dx_open_llm --pack pack --graphs graphs --npu-attn npu-attn --ctx 256 --ids prompt.ids --output out
```

By default each query head is a call. `--npu-attn-group` makes one call per KV head and `--npu-attn-layer` one per layer, which is the fewest calls but needs a window of about 2.1 MB. The mode needs per-layer QKV, O and MLP graphs, FP32 KV and synchronous ABI 3, and runs without prefill graphs. Tokens can differ from host attention when two are nearly tied. `DX_NPU_ATTN_DUMP=FILE` records the attention inputs and outputs of each layer.

## Checking the experimental graphs

The ignored tests replay the calls of both modes in `dxcc-sim`. `DXCC_BIN` is the directory with `dxcc` and `dxcc-sim`:

```sh
cargo test --manifest-path runtime/Cargo.toml -p dx-llm --lib resident::tests -- --ignored --nocapture
cargo test --manifest-path runtime/Cargo.toml -p dx-llm --lib npu_attn::tests -- --ignored --nocapture
```

These options run test graphs on a card and compare the outputs with the simulator's. `--dump FILE` writes the outputs, and `--replay FILE` checks such a file without a card.

| Option | Graphs in `DIR` |
| --- | --- |
| `--arena-probe DIR` | NPU attention |
| `--expert-probe DIR` | routed experts from `dxcc expert-table` (dx-open-compiler v0.2.0 or newer) |
| `--slot-probe DIR` | expert slots from `dxcc expert-slots` (dx-open-compiler v0.2.0 or newer) |
