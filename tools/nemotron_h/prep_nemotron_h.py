#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Export the pinned Nemotron-H checkpoint and CPU FP32 parity fixtures."""

import argparse
import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


REPO = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
REVISION = "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f"
PACK_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "chat_template.jinja", "config.json", "generation_config.json", "LICENSE",
)
LAYER_CODES = {"linear_attention": "M", "full_attention": "*", "mlp": "-"}
HEAD_SHARDS = 32


def load_checkpoint(path):
    from transformers import NemotronHForCausalLM

    model, info = NemotronHForCausalLM.from_pretrained(
        path,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
        use_safetensors=True,
        use_kernels=False,
        output_loading_info=True,
    )
    problems = {key: values for key, values in info.items() if values}
    if problems:
        raise ValueError(f"incomplete Nemotron-H checkpoint load: {problems}")
    if any(param.device.type != "cpu" or param.dtype != torch.float32 for param in model.parameters()):
        raise ValueError("Nemotron-H reference requires CPU FP32 parameters")
    # Some Transformers releases clamp the Mamba2 step at time_step_min instead of using time_step_limit.
    limit = tuple(model.config.time_step_limit)
    mixers = [layer.mixer for layer in model.model.layers if hasattr(layer.mixer, "time_step_limit")]
    if any(tuple(m.time_step_limit) != limit for m in mixers):
        raise ValueError(f"Mamba2 step limit differs from the config's {limit}; use Transformers 5.27.1 or later")
    return model.eval()


def dimensions(config):
    if (
        config.model_type != "nemotron_h" or config.tie_word_embeddings or config.sliding_window is not None
        or config.attention_bias or config.mlp_bias or config.use_bias or config.mamba_proj_bias
        or not config.use_conv_bias or tuple(config.time_step_limit) != (0.0, float("inf"))
        or config.mamba_hidden_act != "silu" or config.mlp_hidden_act != "relu2"
        or getattr(config, "rope_parameters", None) or config.num_nextn_predict_layers
        or config.mamba_ssm_cache_dtype != "float32"
    ):
        raise ValueError("configuration requires operations outside the Nemotron-H pack contract")
    try:
        pattern = "".join(LAYER_CODES[kind] for kind in config.layer_types)
    except KeyError as error:
        raise ValueError(f"unsupported Nemotron-H layer type: {error}") from error
    eos = config.eos_token_id
    return {
        "kind": "nemotron_h", "layers": len(pattern), "width": config.hidden_size,
        "ffn": config.intermediate_size, "heads": config.num_attention_heads,
        "kv_heads": config.num_key_value_heads, "head_dim": config.head_dim,
        "mamba_heads": config.mamba_num_heads, "mamba_head_dim": config.mamba_head_dim,
        "state_dim": config.ssm_state_size, "mamba_groups": config.n_groups,
        "conv_kernel": config.conv_kernel, "chunk_size": config.chunk_size,
        "eps": config.layer_norm_epsilon, "vocab": config.vocab_size,
        "eos": [eos] if isinstance(eos, int) else list(eos), "layer_types": pattern,
        "position_encoding": "none",
    }


def tensor_shape(tensor, shape, name):
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name}: expected {shape}, got {tuple(tensor.shape)}")
    return tensor


def write_fp32(stream, tensor):
    tensor.detach().contiguous().numpy().astype("<f4", copy=False).tofile(stream)


def write_weight_rows(tensor, bf16=None, fp32=None):
    for rows in tensor.detach().split(256):
        bits = rows.to(torch.bfloat16).contiguous()
        if not rows.isfinite().all() or not torch.equal(rows, bits.float()):
            raise ValueError("expected finite weights widened from the BF16 checkpoint")
        if bf16 is not None:
            bits.view(torch.int16).numpy().astype("<i2", copy=False).tofile(bf16)
        if fp32 is not None:
            write_fp32(fp32, rows)


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_pack(work, model, snapshot, dense_bf16=False):
    """Write the runtime pack and sequential projection matrices, without device graphs."""
    dims = dimensions(model.config)
    pack = work / "pack"
    pack.mkdir(parents=True)
    for name in PACK_FILES:
        if (snapshot / name).is_file():
            shutil.copyfile(snapshot / name, pack / name)
    width, vocab, ffn = dims["width"], dims["vocab"], dims["ffn"]
    inner = dims["mamba_heads"] * dims["mamba_head_dim"]
    conv = inner + 2 * dims["mamba_groups"] * dims["state_dim"]
    q = dims["heads"] * dims["head_dim"]
    kv = dims["kv_heads"] * dims["head_dim"]

    emb = tensor_shape(model.get_input_embeddings().weight, (vocab, width), "embedding")
    head = tensor_shape(model.lm_head.weight, (vocab, width), "LM head")
    if emb.data_ptr() == head.data_ptr():
        raise ValueError("Nemotron-H requires an untied LM head")
    with (pack / "embed.bf16").open("wb") as stream:
        write_weight_rows(emb, bf16=stream)

    specs = []
    offset = 0
    dense_file = (work / "dense.bf16").open("wb") if dense_bf16 else nullcontext()
    with dense_file as dense, (work / "projections.f32").open("wb") as fp32, (pack / "host.f32").open("wb") as host:
        def host_tensor(tensor, shape, name):
            tensor_shape(tensor, shape, name)
            if not tensor.isfinite().all():
                raise ValueError(f"{name}: non-finite host parameter")
            write_fp32(host, tensor)

        def projection(name, inputs, outputs, weights):
            nonlocal offset
            for weight in weights:
                write_weight_rows(weight, dense, fp32)
            specs.append({
                "name": name, "group": name, "input": inputs, "output": outputs,
                "offset": offset, "head": False,
            })
            offset += inputs * outputs

        def linear(name, inputs, *parts):
            weights = []
            for module, outputs in parts:
                if module.bias is not None:
                    raise ValueError(f"{name}: linear bias is unsupported")
                weights.append(tensor_shape(module.weight, (outputs, inputs), name))
            projection(name, inputs, sum(outputs for _, outputs in parts), weights)

        for index, (kind, layer) in enumerate(zip(dims["layer_types"], model.model.layers, strict=True)):
            prefix, mixer = f"l{index:02}", layer.mixer
            host_tensor(layer.norm.weight, (width,), f"{prefix} norm")
            if kind == "M":
                heads = dims["mamba_heads"]
                host_tensor(mixer.conv1d.weight, (conv, 1, dims["conv_kernel"]), f"{prefix} conv weight")
                host_tensor(mixer.conv1d.bias, (conv,), f"{prefix} conv bias")
                host_tensor(mixer.A_log, (heads,), f"{prefix} A_log")
                host_tensor(mixer.D, (heads,), f"{prefix} D")
                host_tensor(mixer.dt_bias, (heads,), f"{prefix} dt_bias")
                host_tensor(mixer.norm.weight, (inner,), f"{prefix} gated norm")
                linear(f"{prefix}_in", width, (mixer.in_proj, inner + conv + heads))
                linear(f"{prefix}_out", inner, (mixer.out_proj, width))
            elif kind == "*":
                linear(f"{prefix}_qkv", width, (mixer.q_proj, q), (mixer.k_proj, kv), (mixer.v_proj, kv))
                linear(f"{prefix}_o", q, (mixer.o_proj, width))
            else:
                linear(f"{prefix}_up", width, (mixer.up_proj, ffn))
                linear(f"{prefix}_down", ffn, (mixer.down_proj, width))
        host_tensor(model.model.norm_f.weight, (width,), "final norm")

        shard_rows = ((vocab + 64 * HEAD_SHARDS - 1) // (64 * HEAD_SHARDS)) * 64
        for shard, weights in enumerate(head.split(shard_rows)):
            projection(f"head{shard:02}", width, len(weights), [weights])

    dims["host_floats"] = (
        (dims["layers"] + 1) * width
        + dims["layer_types"].count("M") * (conv * dims["conv_kernel"] + conv + 3 * dims["mamba_heads"] + inner)
    )
    if (pack / "host.f32").stat().st_size != 4 * dims["host_floats"]:
        raise ValueError("host.f32 does not match the runtime tensor count")
    if (work / "projections.f32").stat().st_size != 4 * offset:
        raise ValueError("projections.f32 does not match the graph manifest")
    with (pack / "dims.txt").open("w", encoding="utf-8") as stream:
        for key, value in dims.items():
            if key == "eos":
                value = " ".join(map(str, [len(value), *value]))
            stream.write(f"{key} {value}\n")
    (pack / "graphs.txt").write_text("".join(
        f"{spec['name']} {spec['input']} {spec['output']}\n" for spec in specs
    ), encoding="utf-8")
    json_file(work / "graphs.json", specs)
    json_file(pack / "dims.json", dict(dims, graphs=len(specs), repo=REPO, revision=REVISION))
    return dims


def wiki_ids(tokenizer, path, prompt_tokens, decode_steps):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".ids":
        lines = text.splitlines()
        if len(lines) == 2:
            return tuple(list(map(int, line.split())) for line in lines)
        if len(lines) != 1:
            raise ValueError(f"{path}: expected one or two lines of token IDs")
        ids = list(map(int, lines[0].split()))
    else:
        ids = tokenizer(text, add_special_tokens=True)["input_ids"]
    end = prompt_tokens + decode_steps + 1
    if len(ids) < end:
        raise ValueError(f"{path}: need {end} tokens, found {len(ids)}")
    return ids[:prompt_tokens], ids[prompt_tokens:end]


@torch.inference_mode()
def write_fixture(folder, model, name, prompt, targets, decode_steps):
    """Write logits for all prompt inputs followed by one input at each cached decode step."""
    vocab = model.config.vocab_size
    if not prompt or any(not 0 <= token < vocab for token in prompt):
        raise ValueError(f"{name}: invalid prompt")
    if targets is not None:
        if len(targets) < 2 or any(not 0 <= token < vocab for token in targets):
            raise ValueError(f"{name}: need valid targets for at least one cached decode step")
        decode_steps = len(targets) - 1

    def write_logits(stream, logits):
        if logits.dtype != torch.float32 or logits.device.type != "cpu" or not logits.isfinite().all():
            raise ValueError(f"{name}: expected finite CPU FP32 reference logits")
        write_fp32(stream, logits)

    continuation = []
    with (folder / f"{name}.logits.f32").open("wb") as stream:
        output = model.model(input_ids=torch.tensor([prompt], dtype=torch.long), use_cache=True)
        cache = output.past_key_values
        if cache is None:
            raise ValueError(f"{name}: Transformers did not return a prompt cache")
        for states in output.last_hidden_state[0].split(32):
            logits = model.lm_head(states)
            write_logits(stream, logits)
        next_id = int(logits[-1].argmax())
        for step in range(decode_steps):
            token = next_id if targets is None else targets[step]
            continuation.append(token)
            output = model(
                input_ids=torch.tensor([[token]], dtype=torch.long),
                past_key_values=cache,
                use_cache=True,
            )
            cache = output.past_key_values
            if cache is None:
                raise ValueError(f"{name}: Transformers did not return a cache at decode step {step}")
            write_logits(stream, output.logits[0])
            next_id = int(output.logits[0, -1].argmax())
        # The last token on line two is a label for the last logit row.
        continuation.append(next_id if targets is None else targets[-1])

    (folder / f"{name}.ids").write_text(
        "".join(" ".join(map(str, line)) + "\n" for line in (prompt, continuation)),
        encoding="utf-8",
    )
    return {"prompt_tokens": len(prompt), "decode_tokens": decode_steps}


def export(work, model, tokenizer, snapshot, windows, chat_prompts, prompt_tokens, decode_steps, dense_bf16=False):
    cases = [
        (f"wiki-{i:02}", *wiki_ids(tokenizer, path, prompt_tokens, decode_steps))
        for i, path in enumerate(windows)
    ]
    for i, text in enumerate(chat_prompts):
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, return_dict=True, add_generation_prompt=True,
        )
        cases.append((f"chat-{i:02}", chat["input_ids"], None))

    dims = write_pack(work, model, snapshot, dense_bf16)
    fixtures = work / "fixtures"
    fixtures.mkdir()
    rows = {}
    for name, prompt, targets in cases:
        spec = write_fixture(fixtures, model, name, prompt, targets, decode_steps)
        rows[name] = spec
        print(f"{name}: {spec['prompt_tokens']} prompt rows, {spec['decode_tokens']} cached decode rows", flush=True)
    json_file(fixtures / "manifest.json", {"vocab": dims["vocab"], "cases": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="new or empty export directory")
    parser.add_argument("--wikitext-window", type=Path, action="append", required=True,
                        help="text or token IDs from one WikiText-2 window, repeat for each window")
    parser.add_argument("--chat-prompt", action="append", required=True, help="user message for the checkpoint's template")
    parser.add_argument("--prompt-tokens", type=int, default=257, help="prompt length for plain WikiText-2 windows")
    parser.add_argument("--decode-steps", type=int, default=8)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--cache-dir", type=Path, help="Hugging Face checkpoint cache")
    parser.add_argument("--local-files-only", action="store_true", help="use the pinned cached checkpoint")
    parser.add_argument("--dense-bf16", action="store_true", help="also write the BF16 projection matrices")
    args = parser.parse_args()
    if min(args.threads, args.prompt_tokens, args.decode_steps) < 1:
        parser.error("threads, prompt tokens and decode steps must be positive")
    work = args.work.resolve()
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        parser.error("expected a new or empty work directory")

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    torch.set_default_device("cpu")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    snapshot = Path(snapshot_download(
        REPO, revision=REVISION, allow_patterns=(*PACK_FILES, "model.safetensors"),
        cache_dir=args.cache_dir, local_files_only=args.local_files_only,
    ))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = load_checkpoint(snapshot)
    work.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f"{work.name}-", dir=work.parent) as temporary:
        staging = Path(temporary) / "work"
        export(staging, model, tokenizer, snapshot, args.wikitext_window, args.chat_prompt,
               args.prompt_tokens, args.decode_steps, args.dense_bf16)
        staging.rename(work)


if __name__ == "__main__":
    main()
