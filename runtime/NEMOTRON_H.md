<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Nemotron-H packs

`dx_open_vlm` runs `NVIDIA-Nemotron-3-Nano-4B-BF16` and models of the same dense hybrid architecture. The card runs the projections and the LM head, the host the rest. All binary files are little-endian, without a header, and all values must be finite.

## Dimensions

`dims.txt` has one `key value` record per line (`eos` is a count and that many token IDs). For the 4B checkpoint:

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

`layer_types` has one character per block: `M` Mamba2, `*` attention, `-` MLP. `chunk_size` defaults to 128.

## Projections

`graphs.txt` holds `NAME INPUT OUTPUT` records. `D` is `width`, `F` is `ffn`, `I = mamba_heads * mamba_head_dim`, `C = I + 2 * mamba_groups * state_dim`, `H = heads`, `K = kv_heads`, `P = head_dim`, and `LL` is the two-digit layer number:

| Graph | Input | Output | Output order |
| --- | ---: | ---: | --- |
| `lLL_in` (Mamba) | D | I+C+mamba_heads | gate z, conv input x/B/C, time step |
| `lLL_out` (Mamba) | I | D | |
| `lLL_qkv` (attention) | D | (H+2*K)*P | Q, K, V, heads one after another |
| `lLL_o` (attention) | H*P | D | |
| `lLL_up` (MLP) | D | F | before the activation |
| `lLL_down` (MLP) | F | D | |
| `head00`, `head01`, ... | D | shard size | consecutive rows of `lm_head.weight` |

The head shards come last. Decode graphs take one FP32 vector and return FP32, with up to 128 padded output channels.

`scales.f32` has `INPUT` input scales and then `OUTPUT` output scales per graph, in the order of `graphs.txt`, all positive FP32. With `u = x * in_scale` and `gain = max(1e-8, max(abs(u)))`, the runtime sends `u / gain` and multiplies the output by `out_scale * gain`. The compiled weights must contain the reciprocal scales.

| Optional file | Record | Use |
| --- | --- | --- |
| `prefill.txt`, `scales_prefill.f32` | `NAME_pS INPUT OUTPUT S` | prefill graphs with 16 or 128 rows for both projections of every block, data as `[channel][row]` |
| `graph_map.txt` | | other filenames for graphs, prefill included |
| `raw.txt` | | single-token graphs with unscaled FP32 input and output |
| `ffn.txt` | `lLL_ffn D F` | one graph `W_down * ReLU(W_up * x)^2` for an MLP in decode; `--no-fused-ffn` ignores it |

`--prefill` uses both row counts if the pack has them; `--prefill-seq 16` or `--prefill-seq 128` selects one.

## Per-token outliers

With `--outliers`, the host computes the `K` largest inputs `abs(x * in_scale)` of each row in FP32 and the card the others. `outliers.txt` lists `NAME K` per projection. `outliers_wt.bf16` holds the BF16 weights of each listed projection as `[INPUT, OUTPUT]`, also for `K = 0`. Prefill graphs use the entry of their decode graph. With active outliers the MLPs run as split graphs, and graphs in `raw.txt` need `K = 0`.

## Host tensors

`embed.bf16` is the `[vocab, D]` embedding table. `host.f32` has the pre-norm weight `[D]` of each layer, on Mamba layers followed by:

1. `conv1d.weight` `[C, conv_kernel]`, oldest tap first
2. `conv1d.bias` `[C]`
3. `A_log`, `D` and `dt_bias`, each `[mamba_heads]`
4. Gated RMSNorm weight `[I]`

`norm_f.weight` `[D]` comes last. For the 4B pack that is 1,323,616 values (5,294,464 bytes).

## FP32 host execution

`--host-fp32 projections.f32` runs the projections on the host, without a card. The file has one unscaled `[OUTPUT, INPUT]` FP32 matrix per record of `graphs.txt`, head shards included. An `embed.f32` in the pack replaces `embed.bf16`.

| Flag | Effect |
| --- | --- |
| `--prefill`, `--prefill-seq` | compute in rows, as the prefill graphs do |
| `--mamba-naive` | update the Mamba state step by step |
| `--trace`, `--continuation-only` | write FP32 logits for every position, or from the last prompt position on |
| `--compare-prefill` | compare the last prompt row with token-by-token decoding |

The [FP32 check](../tools/nemotron_h/README.md) compares this mode with Transformers.

## Memory

At load, `dx_open_vlm` prints the device memory for weights, commands and buffers, the bytes saved by [weight sharing](../docs/runtime-reference.md#weight-sharing), and the host memory for embeddings and caches at `--ctx`. A pack that needs 3.5 GiB or more on the card is refused.
