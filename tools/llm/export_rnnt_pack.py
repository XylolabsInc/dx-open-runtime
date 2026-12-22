#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export the host pack for dx_open_rnnt from a Nemotron 3.5 ASR snapshot."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
from safetensors import safe_open


def subsampled(n):
    for _ in range(3):
        n = n // 2 + 1
    return n


class Graph(NamedTuple):
    name: str
    inputs: int
    # A graph can concatenate several source projections in output-channel order.
    projections: tuple[tuple[str, int], ...]
    biased: bool = True


def graph_specs(config):
    enc = config["encoder_config"]
    c, d, f = (enc[key] for key in ("subsampling_conv_channels", "hidden_size", "intermediate_size"))
    h = config["decoder_hidden_size"]
    p = config["prompt_intermediate_size"]
    for i in range(2):
        yield Graph(f"sub_pw{i}", c, ((f"encoder.subsampling.layers.{i}.pointwise_conv", c),))
    yield Graph("sub_linear", c * subsampled(enc["num_mel_bins"]), (("encoder.subsampling.linear", d),))
    attn_bias = enc.get("attention_bias", False)
    conv_bias = enc.get("convolution_bias", False)
    for i in range(enc["num_hidden_layers"]):
        prefix = f"encoder.layers.{i}"
        yield Graph(f"l{i:02}_ff1_1", d, ((f"{prefix}.feed_forward1.linear1", f),), attn_bias)
        yield Graph(f"l{i:02}_ff1_2", f, ((f"{prefix}.feed_forward1.linear2", d),), attn_bias)
        yield Graph(f"l{i:02}_qkv", d, tuple((f"{prefix}.self_attn.{q}_proj", d) for q in "qkv"), attn_bias)
        yield Graph(f"l{i:02}_o", d, ((f"{prefix}.self_attn.o_proj", d),), attn_bias)
        yield Graph(f"l{i:02}_pw1", d, ((f"{prefix}.conv.pointwise_conv1", 2 * d),), conv_bias)
        yield Graph(f"l{i:02}_pw2", d, ((f"{prefix}.conv.pointwise_conv2", d),), conv_bias)
        yield Graph(f"l{i:02}_ff2_1", d, ((f"{prefix}.feed_forward2.linear1", f),), attn_bias)
        yield Graph(f"l{i:02}_ff2_2", f, ((f"{prefix}.feed_forward2.linear2", d),), attn_bias)
    yield Graph("prompt_1", d + config["num_prompts"], (("prompt_projector.linear_1", p),))
    yield Graph("prompt_2", p, (("prompt_projector.linear_2", d),))
    yield Graph("enc_proj", d, (("encoder_projector", h),))
    yield Graph("joint", h, (("joint.head", config["vocab_size"]),))


class Snapshot:
    """Open safetensors shards on demand and load only the tensors used by the host."""

    def __init__(self, path, stack):
        self.path = path
        self.stack = stack
        self.shards = {}
        index = path / "model.safetensors.index.json"
        self.weight_map = json.loads(index.read_text())["weight_map"] if index.is_file() else None

    def shard(self, name):
        file = "model.safetensors" if self.weight_map is None else self.weight_map[name]
        if file not in self.shards:
            self.shards[file] = self.stack.enter_context(safe_open(self.path / file, framework="np"))
        return self.shards[file]

    def tensor(self, name, shape):
        value = self.shard(name).get_tensor(name)
        if value.shape != shape or value.dtype.kind != "f":
            raise ValueError(f"{name}: expected a float tensor of shape {shape}, got {value.dtype} {value.shape}")
        return np.asarray(value, dtype=np.float32)


def write_f32(file, array):
    value = np.asarray(array, dtype="<f4")
    if not np.isfinite(value).all():
        raise ValueError(f"{file.name}: non-finite tensor values")
    value.tofile(file)


def dim_values(config, generation):
    enc = config["encoder_config"]
    heads = enc["num_attention_heads"]
    d = enc["hidden_size"]
    vocab = config["vocab_size"]
    blank = config["blank_token_id"]
    if (
        config["model_type"] != "nemotron3_5_asr"
        or enc["model_type"] != "nemotron_asr_streaming_encoder"
        or config.get("hidden_act", "relu") != "relu"
        or enc.get("hidden_act", "silu") != "silu"
        or enc.get("subsampler_hidden_act", "relu") != "relu"
        or enc.get("scale_input", False)
        or enc["subsampling_factor"] != 8
        or enc["subsampling_conv_kernel_size"] != 3
        or enc["subsampling_conv_stride"] != 2
        or not heads
        or d % 2 != 0
        or d % heads != 0
        or enc.get("num_key_value_heads", heads) != heads
        or enc.get("head_dim", d // heads) != d // heads
    ):
        raise ValueError("unsupported Nemotron 3.5 ASR configuration")

    start = generation.get("decoder_start_token_id", config.get("decoder_start_token_id", blank))
    return (
        enc["num_hidden_layers"], d, enc["intermediate_size"], heads, enc["conv_kernel_size"],
        enc["num_mel_bins"], enc["subsampling_conv_channels"], enc["max_position_embeddings"],
        enc["sliding_window"], enc["default_num_lookahead_tokens"], config["decoder_hidden_size"],
        config["num_decoder_layers"], vocab, blank, start, config["num_prompts"],
        config["prompt_intermediate_size"], config["default_prompt_id"], config["max_symbols_per_step"],
        128, ((vocab + 127) // 128) * 128,
    )


def export_weights(out, snapshot, config, scales):
    enc = config["encoder_config"]
    d = enc["hidden_size"]
    h = config["decoder_hidden_size"]
    c = enc["subsampling_conv_channels"]
    kernel = enc["conv_kernel_size"]
    right = enc["default_num_lookahead_tokens"]
    chunk = right + 1
    left = (enc["sliding_window"] - 1) // chunk * chunk + right
    tensor = snapshot.tensor

    with (out / "subsampling.f32").open("wb") as file:
        for name in ("conv_in", "layers.0.depthwise_conv", "layers.1.depthwise_conv"):
            prefix = f"encoder.subsampling.{name}"
            weight = tensor(f"{prefix}.weight", (c, 1, 3, 3))
            write_f32(file, weight[:, 0].transpose(1, 2, 0))
            write_f32(file, tensor(f"{prefix}.bias", (c,)))

    # Project only relative offsets that can pass the default offline chunk mask.
    inv_freq = 1.0 / (np.float32(10000.0) ** (np.arange(0, d, 2, dtype=np.float32) / np.float32(d)))
    angles = np.arange(-right, left + 1, dtype=np.float32)[:, None] * inv_freq
    pos = np.empty((left + right + 1, d), dtype=np.float32)
    pos[:, 0::2] = np.sin(angles)
    pos[:, 1::2] = np.cos(angles)
    norms = ("norm_feed_forward1", "norm_self_att", "norm_conv", "conv.norm", "norm_feed_forward2", "norm_out")
    with (out / "layers.f32").open("wb") as file:
        for i in range(enc["num_hidden_layers"]):
            prefix = f"encoder.layers.{i}"
            for norm in norms:
                write_f32(file, tensor(f"{prefix}.{norm}.weight", (d,)))
                write_f32(file, tensor(f"{prefix}.{norm}.bias", (d,)))
            bias_shape = (enc["num_attention_heads"], d // enc["num_attention_heads"])
            write_f32(file, tensor(f"{prefix}.self_attn.bias_u", bias_shape))
            write_f32(file, tensor(f"{prefix}.self_attn.bias_v", bias_shape))
            write_f32(file, pos @ tensor(f"{prefix}.self_attn.relative_k_proj.weight", (d, d)).T)
            write_f32(file, tensor(f"{prefix}.conv.depthwise_conv.weight", (d, 1, kernel)))
            bias = tensor(f"{prefix}.conv.depthwise_conv.bias", (d,)) if enc.get("convolution_bias") else np.zeros(d)
            write_f32(file, bias)

    with (out / "predictor.f32").open("wb") as file:
        write_f32(file, tensor("decoder.embedding.weight", (config["vocab_size"], h)))
        for i in range(config["num_decoder_layers"]):
            for name, shape in (
                ("weight_ih", (4 * h, h)), ("weight_hh", (4 * h, h)),
                ("bias_ih", (4 * h,)), ("bias_hh", (4 * h,)),
            ):
                write_f32(file, tensor(f"decoder.lstm.{name}_l{i}", shape))
        write_f32(file, tensor("decoder.decoder_projector.weight", (h, h)))
        write_f32(file, tensor("decoder.decoder_projector.bias", (h,)))

    with (out / "biases.f32").open("wb") as biases, (out / "scales.f32").open("wb") as scale_file:
        for graph in graph_specs(config):
            scale = np.asarray(scales[graph.name], dtype=np.float32)
            if scale.shape != (graph.inputs,) or not (scale > 0).all():
                raise ValueError(f"{graph.name}: expected {graph.inputs} positive input scales")
            write_f32(scale_file, scale)
            for name, width in graph.projections:
                weight_shape = snapshot.shard(f"{name}.weight").get_slice(f"{name}.weight").get_shape()
                if tuple(weight_shape[:2]) != (width, graph.inputs) or any(n != 1 for n in weight_shape[2:]):
                    raise ValueError(f"{name}.weight: incompatible projection shape {weight_shape}")
                bias = tensor(f"{name}.bias", (width,)) if graph.biased else np.zeros(width)
                write_f32(biases, bias)


def export_pack(snapshot, scales_file, output):
    config = json.loads((snapshot / "config.json").read_text())
    gen_path = snapshot / "generation_config.json"
    generation = json.loads(gen_path.read_text()) if gen_path.is_file() else {}
    dims = dim_values(config, generation)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rnnt-pack-", dir=output) as tmp, ExitStack() as stack:
        out = Path(tmp)
        scales = stack.enter_context(np.load(scales_file, allow_pickle=False))
        export_weights(out, Snapshot(snapshot, stack), config, scales)
        files = sorted(out.iterdir())
        dim_file = out / "dims.txt"
        dim_file.write_text("rnnt-v1\n" + " ".join(map(str, dims)) + "\n")
        for file in (*files, dim_file):
            file.replace(output / file.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="local Hugging Face snapshot")
    parser.add_argument("--scales", type=Path, required=True, help="scales.npz from the S128 graph build")
    parser.add_argument("--output", type=Path, required=True, help="runtime pack directory")
    args = parser.parse_args()
    try:
        export_pack(args.snapshot, args.scales, args.output)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
