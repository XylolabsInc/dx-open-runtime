<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Nemotron-H packs

`dx_open_vlm` supports the dense hybrid `NVIDIA-Nemotron-3-Nano-4B-BF16` architecture. DX-M1 runs the projections and untied LM head; host CPU handles embedding lookup, RMSNorm, causal depthwise convolution, Mamba2 state, causal GQA, squared ReLU, residuals, and token selection.

## Dimensions

`dims.txt` uses one `key value` record per line (`eos` starts with a count followed by that many token IDs). Dimensions for the 4B checkpoint:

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

Each character in `layer_types` names one residual block: `M` (Mamba2), `*` (attention), or `-` (MLP). `head_dim` comes from config independently of `width / heads`, Mamba groups partition consecutive heads, and attention uses the full causal window with `position_encoding none`. When `chunk_size` is omitted it defaults to 128, bounding each host scan by both `chunk_size` and the available projection rows.

## Projections

`graphs.txt` holds `NAME INPUT OUTPUT` records. Let `D = width`, `F = ffn`, `I = mamba_heads * mamba_head_dim`, `C = I + 2 * mamba_groups * state_dim`, `H = heads`, `K = kv_heads`, `P = head_dim`, and `LL` be the zero-padded layer index:

| Block | Graph | Input | Output | Output order |
| --- | --- | ---: | ---: | --- |
| Mamba | `lLL_in` | D | I+C+mamba_heads | gate z, conv input x/B/C, time step |
| Mamba | `lLL_out` | I | D | residual branch |
| Attention | `lLL_qkv` | D | (H+2*K)*P | Q, K, V with contiguous heads |
| Attention | `lLL_o` | H*P | D | residual branch |
| MLP | `lLL_up` | D | F | pre-activation |
| MLP | `lLL_down` | F | D | residual branch |
| LM head | `head00`, `head01`, ... | D | shard size | contiguous rows of `lm_head.weight` |

Head shards come last and cover the vocabulary in order. Decode graphs take one FP32 vector and return FP32 outputs (up to 128 padded output channels). `scales.f32` is a headerless sequence of finite, positive little-endian FP32 values storing `INPUT` input scales followed by `OUTPUT` output scales per graph in manifest order: with `u = x * in_scale` and `gain = max(1e-8, max(abs(u)))`, the runtime sends `u / gain` and multiplies the output by `out_scale * gain` (compiled weights carry the reciprocal scales).

`prefill.txt` lists `NAME_pS INPUT OUTPUT S` records for 16- or 128-row graphs covering both projections of every block, with matching scale blocks in `scales_prefill.f32`. Logical FP32 layout is `[channel][row]` in both directions; the runtime computes gains per live row, zero-pads unused rows, and picks the largest width that fits the remaining prompt (or the smallest for a partial tail). `--prefill` loads both sizes when present (`--prefill-seq 16` or `--prefill-seq 128` selects one), and decode/prefill graphs with identical weight payloads share one device allocation.

`dx_open_vlm --verify-shared-weights` (`DX_VERIFY_SHARED_WEIGHTS=1`) reads back shared payloads before mapping the exclusive execution window and again on a fresh fd after closing the session (unmapped sessions also check after each prompt). Weight sharing assumes graphs write only to declared I/O and activation arenas; fast-path checks cover load and exit checkpoints only.

`graph_map.txt` overrides graph filenames (including prefill copies), and `raw.txt` opts a single-token body graph into raw FP32 projection I/O. An optional `ffn.txt` record `lLL_ffn D F` replaces an MLP's decode up/down pair with a fused `W_down * ReLU(W_up * x)^2` graph (handling its own scales while host adds the residual; prefill stays split, and `--no-fused-ffn` forces split decode).

## Per-token outliers

With `--outliers`, `outliers.txt` lists `NAME K` for scaled body projections (including `lLL_down` and `lLL_out`), and `outliers_wt.bf16` stores each listed projection's little-endian BF16 weights transposed to `[INPUT, OUTPUT]` in manifest order (a `K = 0` entry still occupies its matrix; prefill copies share the base graph's `K` and weights).

For each live row, the runtime zeroes the `K` largest `abs(x * in_scale)` entries before computing device gain, then adds the original inputs times those BF16 columns in FP32 after rescaling. Active outliers force split decode graphs even when `ffn.txt` lists a fused replacement; `raw.txt` requires `K = 0`.

## Host tensors

`embed.bf16` is a little-endian row-major `[vocab, D]` BF16 table (separate from the untied LM head). `host.f32` is a headerless sequence of finite little-endian FP32 values: for each layer, the pre-norm weight `[D]`, followed on Mamba layers by:

1. `conv1d.weight` `[C, conv_kernel]`, oldest tap first
2. `conv1d.bias` `[C]`
3. `A_log`, `D`, and `dt_bias`, each `[mamba_heads]`
4. Gated RMSNorm weight `[I]`

Append final `norm_f.weight` `[D]` after all blocks (1,323,616 values / 5,294,464 bytes for the 4B pack). The runtime computes `A = -exp(A_log)`, `dt = softplus(dt_projection + dt_bias)`, `state = exp(dt * A) * state + dt * x * B`, and readout `sum(state * C) + D * x`, then multiplies by `SiLU(z)` before grouped RMSNorm (`time_step_min`/`time_step_max` in checkpoint config are initialization parameters).

## FP32 host execution

`--host-fp32 projections.f32` maps one unscaled row-major `[OUTPUT, INPUT]` FP32 matrix per `graphs.txt` record (including LM-head shards, with QKV concatenated along output). An optional `embed.f32` overrides `embed.bf16` for full-precision fixtures; real checkpoint weights widen directly from BF16 to FP32.

`--prefill` emulates row projections on host (`--prefill-seq` selects width; `--mamba-naive` uses step recurrence inside batches). With `--outliers`, host FP32 reads the same input scales (`scales_prefill.f32` when present, else decode scales) for ranking and multiplies remaining inputs by FP32 weights. `--trace` writes one FP32 logit row per prompt or continuation position (`--continuation-only` starts at the last prompt position; `--compare-prefill` compares the last prompt row against token-by-token decode). See the [FP32 checkpoint gate](../tools/nemotron_h/README.md).

## Memory budget

At load, `dx_open_vlm` prints page-aligned device weights and commands, the shared I/O arena, the reserved page, `device_shared_weight_bytes` saved (`DX_NO_WEIGHT_SHARE=1` disables sharing), and remaining headroom below 3.5 GiB. Before load it sizes the coherent batch window up to the ABI 4 ceiling (4 MiB) where eligible, and rejects live residency at or above 3.5 GiB.

Host counters cover embeddings, `host.f32`, and live caches at `--ctx` (BF16 KV cache on device, FP32 under `--host-fp32`; per-Mamba-block FP32 SSM state plus `conv_kernel - 1` FP32 conv history rows, using the current input directly for the newest tap). `host_outlier_bytes` reports mapped `outliers_wt.bf16` size (`0` without `--outliers`).
