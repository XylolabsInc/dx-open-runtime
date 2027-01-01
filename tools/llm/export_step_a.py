#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Offline Step-A exporter for DX-M1 dense.rs decoder packs.

Adds Step-A NPU graphs and arena tables to an existing pack/graphs directory
from a Hugging Face safetensors checkpoint without rebuilding or modifying any
existing body or LM-head graphs.

Supported pack layouts:
- Mega packs (`l00_mega..l{L-1}_mega.dxnn`): adds `embed.dxnn`,
  `embed_table.bin`, `embed_index.json`, `l00_norm_qkv.dxnn` (with optional
  QKV bias baked in, supporting separate `q/k/v_proj` and fused `qkv_proj`),
  `stage_att.dxnn` + `mega_o_scales_table.bin` (or `stage_att0.dxnn`),
  `head_norm.dxnn` (when `head_scale.f32` exists), `headXX_argmax.dxnn`
  (with `--valid-n` masking on non-64-aligned trailing shards), and
  `argmax_reduce.dxnn`.
- Non-mega / hybrid packs (`lXX_{qkv,o,ffn2,ffn,mlp_in,mlp_out,shortconv}.dxnn`):
  adds `embed.dxnn`, `embed_table.bin`, `embed_index.json`, `rmsnorm.dxnn`,
  `add_rmsnorm.dxnn`, `rmsnorm_table.bin` (`(2*L + 1) * 4 * D` bytes),
  `head_norm.dxnn`, `headXX_argmax.dxnn`, and `argmax_reduce.dxnn`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PackDims:
    layers: int
    width: int
    ffn: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    shard: int
    rotary_rows: int
    qk_norm: bool
    epsilon: float
    eos: tuple[int, ...]
    convolution: tuple[bool, ...]
    filter_len: int
    zoo: bool

    @property
    def query_width(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def qkv_width(self) -> int:
        return self.query_width + 2 * self.kv_width

    @property
    def conv_layers(self) -> int:
        return sum(1 for c in self.convolution if c)

    @property
    def attn_layers(self) -> int:
        return self.layers - self.conv_layers

    @property
    def head_shards(self) -> int:
        return (self.vocab + self.shard - 1) // self.shard


def load_pack_dims(pack_dir: Path) -> PackDims:
    dims_path = pack_dir / "dims.txt"
    tokens = dims_path.read_text(encoding="utf-8").split()
    if len(tokens) < 13:
        raise ValueError(f"{dims_path}: expected at least 13 tokens, got {len(tokens)}")
    layers = int(tokens[0])
    width = int(tokens[1])
    ffn = int(tokens[2])
    heads = int(tokens[3])
    kv_heads = int(tokens[4])
    head_dim = int(tokens[5])
    vocab = int(tokens[6])
    shard = int(tokens[7])
    rotary_rows = int(tokens[8])
    qk_norm = int(tokens[9]) != 0
    epsilon = float(tokens[10])
    n_eos = int(tokens[11])
    eos = tuple(int(tokens[12 + i]) for i in range(n_eos))

    zoo_path = pack_dir / "zoo.txt"
    zoo = zoo_path.is_file()
    if zoo:
        ztok = [int(t) for t in zoo_path.read_text(encoding="utf-8").split()]
        if len(ztok) < 1 + layers:
            raise ValueError(f"{zoo_path}: expected {1 + layers} ints, got {len(ztok)}")
        filter_len = ztok[0]
        convolution = tuple(v != 0 for v in ztok[1 : 1 + layers])
    else:
        filter_len = 0
        convolution = (False,) * layers

    return PackDims(
        layers=layers,
        width=width,
        ffn=ffn,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        vocab=vocab,
        shard=shard,
        rotary_rows=rotary_rows,
        qk_norm=qk_norm,
        epsilon=epsilon,
        eos=eos,
        convolution=convolution,
        filter_len=filter_len,
        zoo=zoo,
    )


class SafetensorsStore:
    """Minimal zero-dependency safetensors reader (single or sharded, BF16/F16/F32)."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._headers: dict[Path, tuple[int, dict[str, Any]]] = {}
        self._weight_map: dict[str, Path] = {}

        index_path = model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            wmap = index.get("weight_map", {})
            for name, rel in wmap.items():
                self._weight_map[name] = model_dir / rel
            for shard_path in sorted(set(self._weight_map.values())):
                self._load_header(shard_path)
        else:
            single = model_dir / "model.safetensors"
            shards = [single] if single.is_file() else sorted(model_dir.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"no .safetensors files found in {model_dir}")
            for shard_path in shards:
                _, hdr = self._load_header(shard_path)
                for name in hdr:
                    if name != "__metadata__":
                        self._weight_map[name] = shard_path

    def _load_header(self, path: Path) -> tuple[int, dict[str, Any]]:
        if path in self._headers:
            return self._headers[path]
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"{path}: truncated safetensors header length")
            hdr_len = struct.unpack("<Q", raw_len)[0]
            hdr_bytes = f.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                raise ValueError(f"{path}: truncated safetensors header")
        hdr = json.loads(hdr_bytes.decode("utf-8"))
        data_offset = 8 + hdr_len
        self._headers[path] = (data_offset, hdr)
        return data_offset, hdr

    def has(self, name: str) -> bool:
        return name in self._weight_map

    def read_f32(self, name: str) -> np.ndarray:
        if name not in self._weight_map:
            raise KeyError(f"tensor '{name}' not found in {self.model_dir}")
        path = self._weight_map[name]
        data_offset, hdr = self._load_header(path)
        meta = hdr[name]
        dtype = meta["dtype"]
        shape = tuple(int(s) for s in meta["shape"])
        start, end = meta["data_offsets"]
        nbytes = int(end) - int(start)
        with path.open("rb") as f:
            f.seek(data_offset + int(start))
            buf = f.read(nbytes)
        if len(buf) != nbytes:
            raise ValueError(f"{path}: truncated tensor '{name}' ({len(buf)} != {nbytes})")

        if dtype == "F32":
            arr = np.frombuffer(buf, dtype="<f4").reshape(shape).astype(np.float32, copy=True)
        elif dtype == "F16":
            arr = np.frombuffer(buf, dtype="<f2").reshape(shape).astype(np.float32)
        elif dtype == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2")
            u32 = u16.astype(np.uint32) << np.uint32(16)
            arr = u32.view(np.float32).reshape(shape).copy()
        else:
            raise ValueError(f"unsupported safetensors dtype '{dtype}' for tensor '{name}'")
        return np.ascontiguousarray(arr, dtype=np.float32)


def read_first_tensor(store: SafetensorsStore, candidates: list[str]) -> tuple[str, np.ndarray]:
    for name in candidates:
        if store.has(name):
            return name, store.read_f32(name)
    raise KeyError(f"none of the expected tensors {candidates} exist in {store.model_dir}")


def detect_mode(graphs_dir: Path, dims: PackDims) -> str:
    if (
        dims.conv_layers == 0
        and (graphs_dir / "l00_mega.dxnn").is_file()
        and not (graphs_dir / "l00_mega_a.dxnn").is_file()
    ):
        return "mega"
    if (graphs_dir / "l00_qkv.dxnn").is_file() or (graphs_dir / "l00_shortconv.dxnn").is_file() or (
        graphs_dir / "l00_qkv_s0.dxnn"
    ).is_file():
        return "layers"
    raise FileNotFoundError(
        f"cannot detect mega or per-layer decode graphs in {graphs_dir} "
        "(expected l00_mega.dxnn, l00_qkv.dxnn, or l00_shortconv.dxnn)"
    )


def extract_embedding(store: SafetensorsStore, dims: PackDims) -> np.ndarray:
    _, emb = read_first_tensor(
        store,
        [
            "model.embed_tokens.weight",
            "transformer.wte.weight",
            "embed_tokens.weight",
        ],
    )
    if emb.ndim != 2:
        raise ValueError(f"expected 2D embedding weight, got shape {emb.shape}")
    if emb.shape[0] < dims.vocab or emb.shape[1] != dims.width:
        raise ValueError(
            f"embedding shape {emb.shape} incompatible with dims.txt [{dims.vocab}, {dims.width}]"
        )
    return np.ascontiguousarray(emb[: dims.vocab, : dims.width], dtype=np.float32)


def extract_layer_norm(store: SafetensorsStore, layer: int, kind: str, width: int) -> np.ndarray:
    if kind == "in":
        candidates = [
            f"model.layers.{layer}.input_layernorm.weight",
            f"model.layers.{layer}.operator_norm.weight",
        ]
    elif kind == "post":
        candidates = [
            f"model.layers.{layer}.post_attention_layernorm.weight",
            f"model.layers.{layer}.ffn_norm.weight",
        ]
    else:
        raise ValueError(f"unknown norm kind '{kind}'")
    _, w = read_first_tensor(store, candidates)
    if w.shape != (width,):
        raise ValueError(f"layer {layer} {kind} norm shape {w.shape} != ({width},)")
    return np.ascontiguousarray(w, dtype=np.float32)


def extract_final_norm(store: SafetensorsStore, width: int) -> np.ndarray:
    _, w = read_first_tensor(
        store,
        [
            "model.norm.weight",
            "model.embedding_norm.weight",
            "transformer.ln_f.weight",
        ],
    )
    if w.shape != (width,):
        raise ValueError(f"final norm shape {w.shape} != ({width},)")
    return np.ascontiguousarray(w, dtype=np.float32)


def extract_l00_qkv(
    store: SafetensorsStore, pack_dir: Path, dims: PackDims
) -> tuple[np.ndarray, np.ndarray | None]:
    prefix = "model.layers.0.self_attn"
    fused_name = f"{prefix}.qkv_proj.weight"
    if store.has(fused_name):
        w = store.read_f32(fused_name)
        bias: np.ndarray | None = None
        if store.has(f"{prefix}.qkv_proj.bias"):
            bias = store.read_f32(f"{prefix}.qkv_proj.bias")
    else:
        wq = store.read_f32(f"{prefix}.q_proj.weight")
        wk = store.read_f32(f"{prefix}.k_proj.weight")
        wv = store.read_f32(f"{prefix}.v_proj.weight")
        w = np.concatenate([wq, wk, wv], axis=0)
        if store.has(f"{prefix}.q_proj.bias"):
            bq = store.read_f32(f"{prefix}.q_proj.bias")
            bk = store.read_f32(f"{prefix}.k_proj.bias")
            bv = store.read_f32(f"{prefix}.v_proj.bias")
            bias = np.concatenate([bq, bk, bv], axis=0)
        else:
            bias = None

    if bias is None:
        bias_file = pack_dir / "qkv_bias.f32"
        if bias_file.is_file():
            raw = np.frombuffer(bias_file.read_bytes(), dtype="<f4")
            if raw.size < dims.qkv_width:
                raise ValueError(f"{bias_file}: has {raw.size} floats, expected >= {dims.qkv_width}")
            bias = np.ascontiguousarray(raw[: dims.qkv_width], dtype=np.float32)

    if w.shape != (dims.qkv_width, dims.width):
        raise ValueError(
            f"layer-0 QKV weight shape {w.shape} != ({dims.qkv_width}, {dims.width})"
        )
    if bias is not None and bias.shape != (dims.qkv_width,):
        raise ValueError(f"layer-0 QKV bias shape {bias.shape} != ({dims.qkv_width},)")
    return np.ascontiguousarray(w, dtype=np.float32), bias


def quantize_rowwise_symmetric(weight: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    if bits not in (2, 4, 5, 6, 7, 8):
        raise ValueError(f"unsupported weight width bits={bits}")
    qmax = (1 << (bits - 1)) - 1
    row_max = np.max(np.abs(weight), axis=1)
    scales = np.where(row_max > 0.0, row_max / float(qmax), 1.0).astype(np.float32)
    q = np.rint(weight / scales[:, None]).clip(-qmax, qmax).astype(np.int8)
    # Zero rows keep scale = 0.0 so 0 * q = 0.
    scales = np.where(row_max > 0.0, scales, 0.0).astype(np.float32)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def build_rmsnorm_table(store: SafetensorsStore, dims: PackDims) -> bytes:
    """Build `(2 * L + 1) * 4 * D` raw FP32 table:
    `[in_norm[0], post_norm[0], in_norm[1], ..., post_norm[L-1], final_norm]`.
    """
    rows: list[np.ndarray] = []
    for i in range(dims.layers):
        rows.append(extract_layer_norm(store, i, "in", dims.width))
        rows.append(extract_layer_norm(store, i, "post", dims.width))
    rows.append(extract_final_norm(store, dims.width))
    table = np.ascontiguousarray(np.stack(rows, axis=0), dtype="<f4")
    return table.tobytes()


def run_dxcc(cmd: list[str], dry_run: bool) -> None:
    if dry_run:
        print("[dry-run]", " ".join(cmd))
        return
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"command failed (exit {res.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )


def export_step_a(
    *,
    model_dir: Path,
    pack_dir: Path,
    graphs_dir: Path,
    dxcc_bin: str,
    bits: int = 8,
    one_plane: bool = False,
    fast_rsqrt: bool = False,
    profile: str = "own",
    dry_run: bool = False,
) -> dict[str, Any]:
    dims = load_pack_dims(pack_dir)
    mode = detect_mode(graphs_dir, dims)

    cfg_path = model_dir / "config.json"
    cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    scale_emb = float(cfg.get("scale_emb", 1.0))
    if not math.isfinite(scale_emb) or scale_emb == 0.0:
        raise ValueError(f"invalid scale_emb={scale_emb} in {cfg_path}")
    tied_embeddings = bool(cfg.get("tie_word_embeddings", True))

    if "hidden_size" in cfg and int(cfg["hidden_size"]) != dims.width:
        raise ValueError(
            f"config.json hidden_size={cfg['hidden_size']} != pack dims.txt width={dims.width}"
        )
    if "num_hidden_layers" in cfg and int(cfg["num_hidden_layers"]) != dims.layers:
        raise ValueError(
            f"config.json num_hidden_layers={cfg['num_hidden_layers']} != pack dims.txt layers={dims.layers}"
        )

    store = SafetensorsStore(model_dir)
    added_files: list[str] = []

    with tempfile.TemporaryDirectory(prefix="step_a_export_") as tmp_str:
        tmp = Path(tmp_str)

        # 1. Embedding lookup graph + 2-plane INT8+scale arena table (with optional scale_emb folded in).
        emb = extract_embedding(store, dims)
        emb_npy = tmp / "embed.npy"
        np.save(emb_npy, emb)
        run_dxcc(
            [
                dxcc_bin,
                "embed-table",
                "--npy",
                str(emb_npy),
                "--scale",
                repr(scale_emb),
                "--out-dir",
                str(graphs_dir),
                "--profile",
                profile,
            ],
            dry_run=dry_run,
        )
        added_files.extend(["embed.dxnn", "embed_table.bin", "embed_index.json"])

        has_qkv_bias = False
        has_mega_o_scales = False

        # 2. Mode-specific Step-A graphs & tables (existing body graphs are NEVER touched).
        if mode == "mega":
            in_norm0 = extract_layer_norm(store, 0, "in", dims.width)
            w_qkv, b_qkv = extract_l00_qkv(store, pack_dir, dims)
            has_qkv_bias = b_qkv is not None
            q_qkv, s_raw = quantize_rowwise_symmetric(w_qkv, bits)
            gamma_peak = float(np.max(np.abs(in_norm0))) if in_norm0.size else 1.0
            inv = 127.0 / max(gamma_peak * 8.0, 1.0)
            s_qkv = (s_raw / float(inv)).astype(np.float32)

            nl_dir = tmp / "l00_norm_qkv"
            nl_dir.mkdir(parents=True, exist_ok=True)
            np.save(nl_dir / "in_norm_gamma.npy", in_norm0)
            np.save(nl_dir / "q.npy", q_qkv)
            np.save(nl_dir / "s.npy", s_qkv)
            if b_qkv is not None:
                np.save(nl_dir / "b.npy", b_qkv)
            (nl_dir / "norm_linear.json").write_text(
                json.dumps(
                    {
                        "eps": dims.epsilon,
                        "inv": inv,
                        "off": 0.0,
                        "k": 256.0,
                        "one_plane": one_plane,
                        "fast_rsqrt": fast_rsqrt,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            nl_cmd = [
                dxcc_bin,
                "norm-linear",
                str(nl_dir),
                "-o",
                str(graphs_dir / "l00_norm_qkv.dxnn"),
                "--bits",
                str(bits),
                "--profile",
                profile,
            ]
            if one_plane:
                nl_cmd.append("--one-plane")
            if fast_rsqrt:
                nl_cmd.append("--fast-rsqrt")
            run_dxcc(nl_cmd, dry_run=dry_run)
            added_files.append("l00_norm_qkv.dxnn")

            o_scales_src = pack_dir / "mega_o_scales.f32"
            if o_scales_src.is_file():
                has_mega_o_scales = True
                expected_o_bytes = dims.attn_layers * 4 * dims.query_width
                actual_o_bytes = o_scales_src.stat().st_size
                if actual_o_bytes != expected_o_bytes:
                    raise ValueError(
                        f"{o_scales_src}: {actual_o_bytes} B != expected {expected_o_bytes} B"
                    )
                if not dry_run:
                    shutil.copyfile(o_scales_src, graphs_dir / "mega_o_scales_table.bin")
                run_dxcc(
                    [
                        dxcc_bin,
                        "stage-scale",
                        "--ch",
                        str(dims.query_width),
                        "-o",
                        str(graphs_dir / "stage_att.dxnn"),
                        "--profile",
                        profile,
                    ],
                    dry_run=dry_run,
                )
                added_files.extend(["stage_att.dxnn", "mega_o_scales_table.bin"])
            else:
                run_dxcc(
                    [
                        dxcc_bin,
                        "stage-copy",
                        "--ch",
                        str(dims.query_width),
                        "-o",
                        str(graphs_dir / "stage_att0.dxnn"),
                        "--profile",
                        profile,
                    ],
                    dry_run=dry_run,
                )
                added_files.append("stage_att0.dxnn")
        else:
            norm_bytes = build_rmsnorm_table(store, dims)
            if not dry_run:
                (graphs_dir / "rmsnorm_table.bin").write_bytes(norm_bytes)
            rms_cmd = [
                dxcc_bin,
                "rmsnorm",
                "--d",
                str(dims.width),
                "--eps",
                repr(dims.epsilon),
                "-o",
                str(graphs_dir / "rmsnorm.dxnn"),
                "--profile",
                profile,
            ]
            add_rms_cmd = [
                dxcc_bin,
                "add-rmsnorm",
                "--d",
                str(dims.width),
                "--eps",
                repr(dims.epsilon),
                "-o",
                str(graphs_dir / "add_rmsnorm.dxnn"),
                "--profile",
                profile,
            ]
            if fast_rsqrt:
                rms_cmd.append("--fast-rsqrt")
                add_rms_cmd.append("--fast-rsqrt")
            run_dxcc(rms_cmd, dry_run=dry_run)
            run_dxcc(add_rms_cmd, dry_run=dry_run)
            added_files.extend(["rmsnorm.dxnn", "add_rmsnorm.dxnn", "rmsnorm_table.bin"])

        # 3. Optional on-NPU head_scale absmax normalization (head_norm.dxnn).
        head_scale_src = pack_dir / "head_scale.f32"
        has_head_scale = head_scale_src.is_file()
        if has_head_scale:
            run_dxcc(
                [
                    dxcc_bin,
                    "head-norm",
                    "--scale",
                    str(head_scale_src),
                    "--dim",
                    str(dims.width),
                    "-o",
                    str(graphs_dir / "head_norm.dxnn"),
                    "--profile",
                    profile,
                ],
                dry_run=dry_run,
            )
            added_files.append("head_norm.dxnn")

        # 4. Per-shard on-NPU greedy argmax (converted from existing headXX.dxnn, masking any
        #    non-64-aligned or partial trailing shard rows with -1e20) + cross-shard argmax_reduce.
        shards = dims.head_shards
        last_valid_n = dims.vocab - (shards - 1) * dims.shard
        for s in range(shards):
            src_head = graphs_dir / f"head{s:02d}.dxnn"
            if not src_head.is_file():
                raise FileNotFoundError(f"missing existing LM head shard {src_head}")
            dst_head = graphs_dir / f"head{s:02d}_argmax.dxnn"
            valid_n = min(dims.shard, dims.vocab - s * dims.shard)
            padded_n = ((valid_n + 63) // 64) * 64
            cmd = [
                dxcc_bin,
                "head-argmax",
                "--from-dxnn",
                str(src_head),
                "-o",
                str(dst_head),
                "--profile",
                profile,
            ]
            # Pass --valid-n whenever live rows are fewer than the padded 64-aligned shard width
            # (e.g., MiniCPM 73448 % 64 = 40, or when head{S-1}.dxnn is padded to dims.shard).
            if valid_n < padded_n or (s + 1 == shards and valid_n < dims.shard):
                cmd.extend(["--valid-n", str(valid_n)])
            run_dxcc(cmd, dry_run=dry_run)
            added_files.append(dst_head.name)

        run_dxcc(
            [
                dxcc_bin,
                "argmax-reduce",
                "--shards",
                str(shards),
                "-o",
                str(graphs_dir / "argmax_reduce.dxnn"),
                "--profile",
                profile,
            ],
            dry_run=dry_run,
        )
        added_files.append("argmax_reduce.dxnn")

    manifest: dict[str, Any] = {
        "version": 1,
        "mode": mode,
        "layers": dims.layers,
        "conv_layers": dims.conv_layers,
        "width": dims.width,
        "query_width": dims.query_width,
        "qkv_width": dims.qkv_width,
        "vocab": dims.vocab,
        "shard": dims.shard,
        "head_shards": dims.head_shards,
        "last_shard_valid_n": last_valid_n,
        "epsilon": dims.epsilon,
        "scale_emb": scale_emb,
        "tied_embeddings": tied_embeddings,
        "has_qkv_bias": has_qkv_bias,
        "has_mega_o_scales": has_mega_o_scales,
        "has_head_scale": has_head_scale,
        "added_files": added_files,
    }
    if not dry_run:
        (graphs_dir / "step_a_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Add DX-M1 Step-A graphs and tables to an existing dense.rs pack without rebuilding body graphs."
    )
    p.add_argument("--model-dir", type=Path, required=True, help="Hugging Face model directory (config.json + *.safetensors)")
    p.add_argument("--pack", type=Path, required=True, help="Existing pack directory (dims.txt, optional zoo.txt, head_scale.f32, mega_o_scales.f32)")
    p.add_argument("--graphs", type=Path, required=True, help="Existing graphs directory to add Step-A graphs/tables into")
    p.add_argument("--dxcc", default="dxcc", help="Path to dxcc compiler binary (default: dxcc)")
    p.add_argument("--bits", type=int, default=8, choices=[2, 4, 5, 6, 7, 8], help="Weight bitwidth for l00_norm_qkv.dxnn (default: 8)")
    p.add_argument("--one-plane", action="store_true", help="Use 1-plane INT8 input for l00_norm_qkv.dxnn (default: 2-plane)")
    p.add_argument("--fast-rsqrt", action="store_true", help="Use 1-table fast rsqrt in Step-A RMSNorm graphs")
    p.add_argument("--profile", default="own", choices=["own", "dxcom"], help="dxcc output profile (default: own)")
    p.add_argument("--dry-run", action="store_true", help="Print dxcc commands without executing or writing files")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = export_step_a(
        model_dir=args.model_dir,
        pack_dir=args.pack,
        graphs_dir=args.graphs,
        dxcc_bin=args.dxcc,
        bits=args.bits,
        one_plane=args.one_plane,
        fast_rsqrt=args.fast_rsqrt,
        profile=args.profile,
        dry_run=args.dry_run,
    )
    print(
        f"step-a export complete: mode={manifest['mode']} added={len(manifest['added_files'])} files "
        f"(shards={manifest['head_shards']}, scale_emb={manifest['scale_emb']}, "
        f"bias={manifest['has_qkv_bias']}, o_scales={manifest['has_mega_o_scales']}, "
        f"head_norm={manifest['has_head_scale']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
