<!-- SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Nemotron-H packs

`dx_open_vlm` supports the dense hybrid `NVIDIA-Nemotron-3-Nano-4B-BF16`
architecture. DX-M1 runs the projections and the untied LM head. The host
handles embedding lookup, RMSNorm, causal depthwise convolution, Mamba2 state,
causal grouped-query attention, squared ReLU, residuals and token selection.

## Dimensions

`dims.txt` uses one `key value` record per line. `eos` starts with a count,
followed by that many token IDs. The 4B checkpoint uses these dimensions.

```text
kind nemotron_h
layers 42
width 3136
ffn 12544
heads 40
kv_heads 8
head_dim 128
mamba_heads 96
mamba_head_dim 80
state_dim 128
mamba_groups 8
conv_kernel 4
chunk_size 256
eps 0.00001
vocab 131072
eos 1 2
layer_types M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-
position_encoding none
host_floats 1323616
```

Each character in `layer_types` is one complete residual block. `M` is
Mamba2, `*` is attention, and `-` is an MLP. `head_dim` comes from the
configuration and is independent of `width / heads`. The Mamba groups
partition consecutive heads. Attention uses the full causal window and
`position_encoding none`. The runtime uses 128 for `chunk_size` when
the field is absent. It bounds each host scan by both the scan chunk and
the available projection rows.

## Projections

`graphs.txt` uses `NAME INPUT OUTPUT` records. Let `D = width`,
`F = ffn`, `I = mamba_heads * mamba_head_dim`,
`C = I + 2 * mamba_groups * state_dim`, `H = heads`, `K = kv_heads`,
and `P = head_dim`. `LL` is the zero-based, zero-padded layer index.

| Block | Graph | Input | Output | Output order |
| --- | --- | ---: | ---: | --- |
| Mamba | `lLL_in` | D | I+C+mamba_heads | gate z, convolution input x/B/C, time step |
| Mamba | `lLL_out` | I | D | residual branch |
| Attention | `lLL_qkv` | D | (H+2*K)*P | Q, K, V with contiguous heads |
| Attention | `lLL_o` | H*P | D | residual branch |
| MLP | `lLL_up` | D | F | pre-activation |
| MLP | `lLL_down` | F | D | residual branch |
| LM head | `head00`, `head01`, … | D | shard size | contiguous rows of `lm_head.weight` |

The head shards are last and cover the vocabulary in order. Decode graphs
take one FP32 vector and return FP32 outputs, with up to 128 padded output
channels. `scales.f32` is a headerless sequence of finite, positive
little-endian FP32 values. For each graph in manifest order it holds
`INPUT` input scales followed by `OUTPUT` output scales. With
`u = x * in_scale` and `gain = max(1e-8, max(abs(u)))`, the runtime sends
`u / gain` and multiplies the graph output by `out_scale * gain`. The
compiled weights account for the reciprocal scales.

`prefill.txt` uses `NAME_pS INPUT OUTPUT S` records for 16- or 128-row
graphs. Each size covers both projections of every block. `scales_prefill.f32`
stores the scale blocks in manifest order. The FP32 logical layout is
`[channel][row]` in both directions. The runtime computes gains per live
row and zero-pads the unused rows. It chooses the largest size that fits the
remaining prompt, or the smallest size for a partial chunk.
`--prefill` loads both sizes when present. Add `--prefill-seq 16` or
`--prefill-seq 128` to load one set. The scales file covers every record.
Decode and prefill graphs with identical weight payloads share one device
allocation.

`dx_open_vlm --verify-shared-weights` (or `DX_VERIFY_SHARED_WEIGHTS=1`) reads
back those payloads after load and at exit. The execution window takes
exclusive use of the device and blocks legacy reads. The load check runs
before the window is mapped, and the exit check reopens the device after the
session closes. Sessions without a window also check after each prompt.
Sharing assumes each graph writes only to its declared I/O and activation
arena. On the fast path the flag confirms the pack's shared bytes at load
and exit, so changes that are undone between prompts can escape detection.

`graph_map.txt` can override graph filenames, including prefill copies.
`raw.txt` can opt a single-token body graph into the raw FP32 projection
contract. An optional `ffn.txt` record `lLL_ffn D F` replaces an MLP's
decode up and down graphs. Its graph takes the host RMSNorm output and
returns a width-`D` vector computed as `W_down * ReLU(W_up * x)^2`.
It applies its own scale handling and leaves residual addition to the
host. Prefill still uses the separate projections. `--no-fused-ffn`
selects split decode projections.

## Per-token outliers

With `--outliers`, `outliers.txt` lists `NAME K` for each scaled body
projection to correct, including `lLL_down` and `lLL_out`. In manifest
order, `outliers_wt.bf16` stores each listed projection's little-endian
BF16 weights transposed to `[INPUT, OUTPUT]`. A zero `K` still occupies
its matrix in this file. Each prefill copy shares the base graph's `K`
and weight columns.

For each live row the runtime selects the `K` largest `abs(x * in_scale)`
values and zeroes them before computing the device input gain. After
rescales it adds the original input values times those BF16 weight
columns with FP32 arithmetic. An MLP with active outliers uses its split
decode graphs even when `ffn.txt` lists a fused replacement. `raw.txt`
requires zero outliers for the corresponding graph.

## Host tensors

`embed.bf16` is a little-endian row-major `[vocab, D]` BF16 embedding
table. The head uses a separate weight matrix.

`host.f32` stores finite little-endian FP32 values without a header.
For each layer append the pre-norm weight `[D]`. For Mamba layers append
the following tensors in order.

1. `conv1d.weight` `[C, conv_kernel]`, oldest tap first
2. `conv1d.bias` `[C]`
3. `A_log`, `D` and `dt_bias`, each `[mamba_heads]`
4. Gated RMSNorm weight `[I]`

Append the final `norm_f.weight` `[D]` after all blocks.
The 4B pack stores 1,323,616 values (5,294,464 bytes).
The runtime computes `A = -exp(A_log)`. With
`dt = softplus(dt_projection + dt_bias)`, the recurrent update is
`state = exp(dt*A) * state + dt*x*B` and the readout is
`sum(state*C) + D*x`. The runtime multiplies the readout by `SiLU(z)`
before grouped RMSNorm. The checkpoint's `time_step_min` and
`time_step_max` are initialization parameters.

## FP32 host execution

`--host-fp32 projections.f32` maps one unscaled row-major
`[OUTPUT, INPUT]` FP32 matrix per `graphs.txt` record, including the LM
head shards. QKV weights are concatenated along the output dimension.
The default embedding source is `embed.bf16`. An optional `embed.f32`
overrides it in this mode and preserves full-precision embeddings in
fixtures. Real checkpoint weights widen directly from BF16 to FP32.

`--prefill` emulates the row projections on the host. `--prefill-seq`
selects their row count and `--mamba-naive` uses the step recurrence
inside the prompt batches. With `--outliers`, the FP32 backend reads
the same input scales for ranking and multiplies the remaining inputs
by the FP32 weights. It uses the prefill scales when the row manifest
is present, and otherwise emulates the row copies with the decode scales.
Full `--trace` emits one little-endian FP32
logit row per prompt or cached continuation input. With `--prefill` it
emits all prompt rows from the batched path. `--continuation-only`
starts the trace with the last prompt position, which predicts the first
continuation token. `--compare-prefill` compares the last prompt row
against a token-by-token pass.

The [FP32 checkpoint gate](../tools/nemotron_h/README.md) exports the
reference and checks every prompt and cached decode position.

## Memory budget

At load, `dx_open_vlm` reports page-aligned device weights and commands,
the shared I/O arena, the reserved page and the remaining bytes below
3.5 GiB. Before load, the residency check sizes the coherent batch
window up to the ABI 4 ceiling (4 MiB) for eligible graph sets in
automatic and fast modes, and rejects live residency at or above
3.5 GiB after load.
`device_shared_weight_bytes` reports the page-rounded bytes saved.
Set `DX_NO_WEIGHT_SHARE=1` to allocate a weight copy per graph.

The host counters cover the embedding table, `host.f32`, and the
live caches at `--ctx`. Device-backed execution stores cached keys and
values in BF16. `--host-fp32` keeps them in FP32 for reference comparisons.
Each Mamba block stores FP32 SSM state and `conv_kernel - 1` FP32 history
rows. The convolution uses the current input directly for the newest tap.

`host_outlier_bytes` is the size of the mapped `outliers_wt.bf16` when
`--outliers` loads one: BF16 columns for every listed projection, read only
for each token's selected inputs. It is 0 without outliers.
