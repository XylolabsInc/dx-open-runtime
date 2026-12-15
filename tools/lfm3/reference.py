#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Prepare CPU parity fixtures, activation captures, and the LFM3 host pack."""

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
MODEL_ID = "LiquidAI/LFM3-1.7B"
SOURCE_HASHES = {
    "LICENSE": "4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c",
    "config.json": "8c6ae8b8f6d88c87cfb98cf4b5e34e943d0ee07e24215c4121b3159a46e1399d",
    "configuration_lfm3.py": "176cced35657aedfea7d7002221360582d1c05fcaca882c21508bc3a73b282e5",
    "modeling_lfm3.py": "e8cd5254ea99ce6bd731b57b10908c2e8b5010ce8315341f895a38484885eeab",
    "lfm3_conv.py": "80d4a985382a22774212759248a6b4c737bfbf9c2a47b3dd7f797dda748e4bb4",
    "model.safetensors": "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330",
}
EXPECTED = {
    "architectures": ["Lfm3ForCausalLM"],
    "model_type": "lfm3",
    "hidden_size": 2048,
    "intermediate_size": 7680,
    "num_hidden_layers": 24,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 128,
    "conv_L_cache": 7,
    "conv_bias": False,
    "use_sandwich_norm": True,
    "norm_eps": 1e-5,
    "sliding_window": 256,
    "vocab_size": 128000,
    "tie_word_embeddings": True,
    "bos_token_id": 124894,
    "eos_token_id": 124900,
}
EVAL = {
    "en_capital": "What is the capital of France? Answer with the city name.",
    "en_science": "In one sentence, why does the Moon appear to change shape?",
    "ko_capital": "대한민국의 수도는 어디인가요?",
    "ko_science": "하늘이 파랗게 보이는 이유를 한 문장으로 설명해 주세요.",
    "math_product": "Calculate 17 × 23. Give the number and one line of working.",
    "math_fraction": "What is three quarters of 48? Answer briefly.",
    "code_python": "Write a Python function that reverses a list without changing the input.",
    "code_sql": "Write SQL to count orders by customer_id from a table named orders.",
}
CALIBRATION = [
    ("What is the boiling point of water at sea level?", "Water boils at 100 °C at standard atmospheric pressure."),
    ("Write a short caption for a photo of a rain-soaked street.", "Streetlights reflect off wet pavement after the rain."),
    ("How do you store fresh herbs?", "Wrap the herbs loosely in a damp towel and refrigerate them."),
    ("What is the difference between weather and climate?", "Weather describes short-term conditions, while climate summarizes long-term patterns."),
    ("Name two common ways to travel across a city.", "A bus and a bicycle are two common options."),
    ("달은 지구 주위를 얼마나 자주 도나요?", "달은 약 27.3일에 한 번 지구를 공전합니다."),
    ("비가 그친 뒤 무지개가 생기는 원리를 설명해 주세요.", "햇빛이 물방울 안에서 굴절되고 반사되며 여러 색으로 나뉩니다."),
    ("한글날은 언제인가요?", "대한민국에서 한글날은 10월 9일입니다."),
    ("도서관에서 책을 빌리는 절차를 짧게 알려 주세요.", "회원증을 만든 뒤 빌릴 책과 회원증을 대출 데스크에 제시하세요."),
    ("Solve 4x + 9 = 33.", "Subtract 9 to get 4x = 24, then divide by 4. The answer is 6."),
    ("Find the greatest common divisor of 84 and 36.", "84 = 2 × 36 + 12, and 36 = 3 × 12. The greatest common divisor is 12."),
    ("삼각형의 밑변이 8 cm이고 높이가 5 cm이면 넓이는 얼마인가요?", "넓이는 8 × 5 ÷ 2 = 20 cm²입니다."),
    ("Show how to read a UTF-8 file in Python.", "Use: with open('data.txt', encoding='utf-8') as f:\n    text = f.read()"),
    ("How do I sum the values in a Python dictionary?", "Call sum(mapping.values()) to sum the numeric values."),
    ("Write SQL to list distinct countries from a users table.", "SELECT DISTINCT country FROM users;"),
    ("JavaScript에서 배열의 첫 세 원소를 복사하는 방법은?", "array.slice(0, 3)은 처음 세 원소가 들어 있는 새 배열을 반환합니다."),
]


def ids_for(tokenizer, content, answer=None):
    messages = [{"role": "user", "content": content}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=answer is None,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )["input_ids"]


def group_names(index):
    prefix = f"l{index:02}"
    return [f"{prefix}_{kind}" for kind in ("operator_in", "operator_out", "gate_up", "down")]


def weights_and_host(model, pack, fp32):
    def write(tensor, stream):
        tensor.detach().float().contiguous().numpy().astype("<f4", copy=False).tofile(stream)

    embedding = model.get_input_embeddings().weight
    if embedding.data_ptr() != model.lm_head.weight.data_ptr():
        raise ValueError("expected a tied LM head")
    embedding.detach().to(torch.bfloat16).view(torch.int16).numpy().astype("<i2", copy=False).tofile(
        pack / "embed.bf16"
    )
    staged = fp32.with_suffix(".part")
    with (pack / "host.f32").open("wb") as host, staged.open("wb") as dense:
        for layer in model.model.layers:
            for norm in (layer.operator_norm, layer.post_operator_norm, layer.ffn_norm, layer.post_ffn_norm):
                write(norm.weight, host)
            if layer.is_attention_layer:
                attn = layer.self_attn
                write(attn.q_norm.weight, host)
                write(attn.k_norm.weight, host)
                for projection in (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj, attn.o_proj):
                    write(projection.weight, dense)
            else:
                write(layer.conv.conv.weight, host)
                write(layer.conv.in_proj.weight, dense)
                write(layer.conv.out_proj.weight, dense)
            for projection in (layer.feed_forward.w1, layer.feed_forward.w3, layer.feed_forward.w2):
                write(projection.weight, dense)
        write(model.model.embedding_norm.weight, host)
        for kind in ("full_attention", "sliding_attention"):
            write(getattr(model.model.rotary_emb, f"{kind}_inv_freq"), host)
    staged.replace(fp32)


def attach_capture(model, records):
    handles = []

    def record_input(name, module):
        def record(_module, inputs):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            records[name].append(x.contiguous().clone().numpy())
        handles.append(module.register_forward_pre_hook(record))

    for i, layer in enumerate(model.model.layers):
        names = group_names(i)
        if layer.is_attention_layer:
            record_input(names[0], layer.self_attn.q_proj)
            record_input(names[1], layer.self_attn.o_proj)
        else:
            record_input(names[0], layer.conv.in_proj)
            record_input(names[1], layer.conv.out_proj)
        record_input(names[2], layer.feed_forward.w1)
        record_input(names[3], layer.feed_forward.w2)

    def record_head(_module, _inputs, output):
        records["head"].append(output.detach().squeeze(0).contiguous().clone().numpy())

    handles.append(model.model.embedding_norm.register_forward_hook(record_head))
    return handles


def save_records(folder, records, limit=None):
    folder.mkdir(exist_ok=True)
    for name, parts in records.items():
        value = np.concatenate(parts)
        # Keep ordering deterministic and sample through both context and response tokens.
        if limit is not None and len(value) > limit:
            value = value[np.linspace(0, len(value) - 1, limit, dtype=int)]
        np.save(folder / f"{name}.npy", value)


def save_parity(model, tokenizer, fixtures, new_tokens):
    fixtures.mkdir(exist_ok=True)
    metadata = {}
    for key, text in EVAL.items():
        ids = ids_for(tokenizer, text)
        generated = []
        out = model(ids, position_ids=torch.arange(ids.numel()).unsqueeze(0), use_cache=True)
        logits = list(out.logits[0].numpy())
        for pos in range(new_tokens):
            prediction = int(out.logits[0, -1].argmax())
            generated.append(prediction)
            if prediction == EXPECTED["eos_token_id"] or pos == new_tokens - 1:
                break
            token = torch.tensor([[prediction]])
            out = decode_at(model, token, out.past_key_values, ids.numel() + pos)
            logits.append(out.logits[0, -1].numpy())
        (fixtures / f"{key}.ids").write_text(
            " ".join(map(str, ids[0].tolist())) + "\n" + " ".join(map(str, generated)) + "\n"
        )
        np.asarray(logits, dtype="<f4").tofile(fixtures / f"{key}.logits.f32")
        metadata[key] = {"text": text, "prompt_tokens": ids.numel(), "generated": generated,
                         "completion": tokenizer.decode(generated, skip_special_tokens=True)}
        print(f"reference {key}: {ids.numel()} prompt tokens, {len(generated)} decode rows", flush=True)
    (fixtures / "prompts.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")


def decode_at(model, token, cache, position):
    # Transformers 5.27 reports the length of leading conv layer 0 by default.
    # Pass logical positions explicitly so rotary angles continue after prefill.
    return model(token, position_ids=torch.tensor([[position]]), past_key_values=cache,
                 use_cache=True, logits_to_keep=1)


def save_long(model, tokenizer, fixtures, new_tokens):
    passage = (
        "Mira put a red notebook on the shelf above the desk. The window was open, "
        "and rain tapped on the glass. Later, Mira returned to the room to check her notes. "
    )
    text = passage
    while ids_for(tokenizer, text).numel() < 1024:
        text += passage
    text += "\nWhat color was the notebook? Answer using one word."
    ids = ids_for(tokenizer, text)
    fixtures.mkdir(exist_ok=True)
    out = model(ids, position_ids=torch.arange(ids.numel()).unsqueeze(0), use_cache=True, logits_to_keep=1)
    logits = []
    generated = []
    for pos in range(new_tokens):
        logits.append(out.logits[0, -1].numpy())
        prediction = int(out.logits[0, -1].argmax())
        generated.append(prediction)
        if prediction == EXPECTED["eos_token_id"] or pos == new_tokens - 1:
            break
        out = decode_at(model, torch.tensor([[prediction]]), out.past_key_values, ids.numel() + pos)
    (fixtures / "long.ids").write_text(
        " ".join(map(str, ids[0].tolist())) + "\n" + " ".join(map(str, generated)) + "\n"
    )
    np.asarray(logits, dtype="<f4").tofile(fixtures / "long.logits.f32")
    (fixtures / "long.json").write_text(json.dumps({
        "text": text, "prompt_tokens": ids.numel(), "generated": generated,
        "completion": tokenizer.decode(generated, skip_special_tokens=True),
    }, indent=2) + "\n")
    print(f"reference long: {ids.numel()} prompt tokens, {len(generated)} decode rows", flush=True)


def collect_calibration(model, tokenizer, root):
    records = defaultdict(list)
    handles = attach_capture(model, records)
    for text, answer in CALIBRATION:
        model.model(ids_for(tokenizer, text, answer), use_cache=False)
    save_records(root / "calibration", records)
    (root / "calibration" / "prompts.json").write_text(
        json.dumps(CALIBRATION, indent=2, ensure_ascii=False) + "\n"
    )
    records.clear()
    for name, text in EVAL.items():
        path = root / "fixtures" / f"{name}.ids"
        prompt, continuation = path.read_text().splitlines()
        sample = torch.tensor([[int(t) for t in (prompt + " " + continuation).split()]])
        model.model(sample, use_cache=False)
    save_records(root / "held", records, 24)
    for handle in handles:
        handle.remove()
    print(f"captured {len(records)} projection inputs from {len(CALIBRATION)} calibration conversations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--long-only", action="store_true")
    parser.add_argument("--calibration-only", action="store_true")
    parser.add_argument("--skip-calibration", action="store_true")
    parser.add_argument("--reuse-pack", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(int(os.environ.get("OMP_NUM_THREADS", "1")), 16))
    torch.set_num_interop_threads(1)
    for name, expected in SOURCE_HASHES.items():
        with (args.model / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"{name} does not match revision {REVISION}")
    source = json.loads((args.model / "config.json").read_text())
    for key, value in EXPECTED.items():
        if source[key] != value:
            raise ValueError(f"unexpected configuration field: {key}")
    if Counter(source["layer_types"]) != {"conv": 13, "full_attention": 6, "sliding_attention": 5}:
        raise ValueError("expected the pinned LFM3 layer schedule")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True, dtype=torch.float32,
        attn_implementation="eager",
    ).cpu().eval()
    if type(model).__name__ != "Lfm3ForCausalLM" or any(
        tensor.device.type != "cpu" or tensor.dtype != torch.float32 for tensor in model.parameters()
    ):
        raise ValueError("expected the upstream FP32 model on CPU")
    print(f"loaded {type(model).__name__} with {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    fixtures = args.work / "fixtures"
    with torch.inference_mode():
        if args.long_only:
            save_long(model, tokenizer, args.work / "long-fixtures", args.new_tokens)
            return
        if not args.calibration_only:
            pack = args.work / "artifacts" / "pack"
            pack.mkdir(parents=True, exist_ok=True)
            for name in ("LICENSE", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                         "special_tokens_map.json", "config.json", "generation_config.json"):
                shutil.copyfile(args.model / name, pack / name)
            (pack / "source.json").write_text(json.dumps({
                "model": MODEL_ID, "revision": REVISION, "weights_sha256": SOURCE_HASHES["model.safetensors"],
            }, indent=2) + "\n")
            if not args.reuse_pack:
                weights_and_host(model, pack, args.work / "layers.f32")
            save_parity(model, tokenizer, fixtures, args.new_tokens)
        if not args.skip_calibration:
            collect_calibration(model, tokenizer, args.work)


if __name__ == "__main__":
    main()
