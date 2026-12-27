# Changelog

## v0.7.3

Gemma-4-E4B can run each fused feed-forward projection across three DX-M1 cores in decode and S16 prefill. Download the three-core text graph bank and use `dx_open_vlm --prefill`. The runtime discovers complete shard sets automatically. The existing whole-graph bank still runs in v0.7.3.

| Gemma-4-E4B on DX-M1 | Published whole graphs | Three-core graphs |
| --- | ---: | ---: |
| Time to first token, 128 input tokens | 1,027.4 ms | 915.1 ms |
| Time per output token | 107.48 ms | 103.39 ms |

These are medians of four card runs per arm after warm-up on 27 December 2026, using firmware 2.8.1 and dxm1-open 3.2.3. Every run produced the same 128 greedy tokens.

- Pack the output of eligible LFM3 prompt FFN and dense decode groups. Each group uses the ordinary transfer layout when its checks fail. Set `DX_PACKED_GROUPS=0` to disable the new layout.
- Add opt-in Qwen3.5 host acceleration and tiled Gemma vision attention. Set `DX_QWEN35_FAST_HOST=1` or `DX_VISION_FAST_ATTN=1` to use them where supported.
- Report selected paths, SIMD levels, fallback reasons and installed FFN and packed group counts at startup and in `run.json`.

Install the prebuilt Linux x86-64 tools from the release checkout.

```sh
./scripts/install.sh --prebuilt --version v0.7.3
```

The prebuilt tools require AVX2 and FMA and glibc 2.39 or newer. For a source install, check out v0.7.3 and run `./scripts/install.sh`.

## v0.7.2

Gemma-4-E2B selects fused two-plane decode when the pack supplies those graphs. The release adds opt-in compact prefill readback, strengthens runtime and model validation, and fixes session recovery for interrupted Ling-3 execution.
