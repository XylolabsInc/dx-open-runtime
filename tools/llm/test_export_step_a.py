#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Unit tests for runtime/tools/llm/export_step_a.py on tiny synthetic safetensors packs."""

from __future__ import annotations

import json
import os
import stat
import struct
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_step_a as exp


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even to BF16
    rounding = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    bf16 = ((u32 + rounding) >> np.uint32(16)).astype("<u2")
    return bf16.tobytes()


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write a valid safetensors file with F32, F16, or BF16 tensors."""
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dtype, arr) in tensors.items():
        if dtype == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif dtype == "F16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        elif dtype == "BF16":
            raw = f32_to_bf16_bytes(arr)
        else:
            raise ValueError(f"unsupported dtype {dtype}")
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def make_stub_dxcc(stub_dir: Path, log_path: Path, capture_dir: Path) -> Path:
    """Create a tiny Python stub acting as `dxcc` that logs invocations and snapshots temp inputs."""
    capture_dir.mkdir(parents=True, exist_ok=True)
    script = stub_dir / "fake_dxcc.py"
    script.write_text(
        textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import json, shutil, sys
            from pathlib import Path

            args = sys.argv[1:]
            sub = args[0]
            log_path = Path({str(log_path)!r})
            cap_dir = Path({str(capture_dir)!r})
            rec = {{"sub": sub, "args": args}}

            if sub == "embed-table":
                npy_p = Path(args[args.index("--npy") + 1])
                out_dir = Path(args[args.index("--out-dir") + 1])
                shutil.copyfile(npy_p, cap_dir / "embed.npy")
                (out_dir / "embed.dxnn").write_bytes(b"FAKE_EMBED")
                (out_dir / "embed_table.bin").write_bytes(b"FAKE_TABLE")
                (out_dir / "embed_index.json").write_text("{{\\"ok\\": true}}")
            elif sub == "norm-linear":
                src_dir = Path(args[1])
                out_p = Path(args[args.index("-o") + 1])
                dst = cap_dir / "norm_linear"
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src_dir, dst)
                out_p.write_bytes(b"FAKE_NORM_LINEAR")
            else:
                out_p = Path(args[args.index("-o") + 1])
                out_p.write_bytes(f"FAKE_{{sub}}".encode("utf-8"))

            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\\n")
            """
        ),
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


class ExportStepATests(unittest.TestCase):
    def test_mega_export_bf16_qkv_bias_o_scales_scale_emb_and_untouched_existing_graphs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_step_a_mega_") as tmp_str:
            root = Path(tmp_str)
            model_dir, pack_dir, graphs_dir = root / "model", root / "pack", root / "graphs"
            model_dir.mkdir()
            pack_dir.mkdir()
            graphs_dir.mkdir()

            # L=2, D=64, F=128, H=2, KV=1, hd=64 (Q=128, QKV=256), V=100, shard=64 (last valid_n=36)
            (pack_dir / "dims.txt").write_text("2 64 128 2 1 64 100 64 16 0 1e-06 1 1\n")
            (pack_dir / "zoo.txt").write_text("0 0 0\n")
            head_scale = np.linspace(0.5, 1.5, 64, dtype="<f4")
            (pack_dir / "head_scale.f32").write_bytes(head_scale.tobytes())
            o_scales = np.linspace(0.25, 0.75, 2 * 128, dtype="<f4")
            (pack_dir / "mega_o_scales.f32").write_bytes(o_scales.tobytes())

            # Existing body & head graphs must stay untouched.
            existing = {
                "l00_mega.dxnn": b"ORIG_L00_MEGA_BYTES",
                "l01_mega.dxnn": b"ORIG_L01_MEGA_BYTES",
                "head00.dxnn": b"ORIG_HEAD00_BYTES",
                "head01.dxnn": b"ORIG_HEAD01_BYTES",
            }
            for name, payload in existing.items():
                (graphs_dir / name).write_bytes(payload)

            rng = np.random.default_rng(7)
            emb = rng.normal(0.0, 0.25, size=(100, 64)).astype(np.float32)
            in_norm0 = rng.uniform(0.6, 1.4, size=(64,)).astype(np.float32)
            wq = rng.normal(0.0, 0.1, size=(128, 64)).astype(np.float32)
            wk = rng.normal(0.0, 0.1, size=(64, 64)).astype(np.float32)
            wv = rng.normal(0.0, 0.1, size=(64, 64)).astype(np.float32)
            bq = rng.normal(0.0, 0.05, size=(128,)).astype(np.float32)
            bk = rng.normal(0.0, 0.05, size=(64,)).astype(np.float32)
            bv = rng.normal(0.0, 0.05, size=(64,)).astype(np.float32)

            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "hidden_size": 64,
                        "num_hidden_layers": 2,
                        "vocab_size": 100,
                        "rms_norm_eps": 1e-6,
                        "tie_word_embeddings": True,
                        "scale_emb": 12.0,
                    }
                )
            )
            write_safetensors(
                model_dir / "model.safetensors",
                {
                    "model.embed_tokens.weight": ("BF16", emb),
                    "model.layers.0.input_layernorm.weight": ("BF16", in_norm0),
                    "model.layers.0.self_attn.q_proj.weight": ("BF16", wq),
                    "model.layers.0.self_attn.k_proj.weight": ("BF16", wk),
                    "model.layers.0.self_attn.v_proj.weight": ("BF16", wv),
                    "model.layers.0.self_attn.q_proj.bias": ("F32", bq),
                    "model.layers.0.self_attn.k_proj.bias": ("F32", bk),
                    "model.layers.0.self_attn.v_proj.bias": ("F32", bv),
                },
            )

            log_path = root / "dxcc.jsonl"
            cap_dir = root / "captured"
            stub = make_stub_dxcc(root, log_path, cap_dir)

            manifest = exp.export_step_a(
                model_dir=model_dir,
                pack_dir=pack_dir,
                graphs_dir=graphs_dir,
                dxcc_bin=str(stub),
                bits=8,
            )

            self.assertEqual(manifest["mode"], "mega")
            self.assertEqual(manifest["scale_emb"], 12.0)
            self.assertTrue(manifest["has_qkv_bias"])
            self.assertTrue(manifest["has_mega_o_scales"])
            self.assertTrue(manifest["has_head_scale"])
            self.assertEqual(manifest["last_shard_valid_n"], 36)

            # Verify existing graphs were NEVER modified or rebuilt.
            for name, payload in existing.items():
                self.assertEqual((graphs_dir / name).read_bytes(), payload)

            # Verify mega_o_scales_table.bin copied verbatim.
            self.assertEqual((graphs_dir / "mega_o_scales_table.bin").read_bytes(), o_scales.tobytes())

            # Verify captured embed.npy matches BF16-decoded embeddings.
            got_emb = np.load(cap_dir / "embed.npy")
            self.assertEqual(got_emb.shape, (100, 64))
            self.assertLess(np.max(np.abs(got_emb - emb)), 2e-2)

            # Verify captured l00_norm_qkv tensors reconstruct W_qkv and bias accurately.
            nl_cfg = json.loads((cap_dir / "norm_linear" / "norm_linear.json").read_text())
            self.assertAlmostEqual(nl_cfg["eps"], 1e-6)
            got_q = np.load(cap_dir / "norm_linear" / "q.npy")
            got_s = np.load(cap_dir / "norm_linear" / "s.npy")
            got_b = np.load(cap_dir / "norm_linear" / "b.npy")
            want_w = np.concatenate([wq, wk, wv], axis=0)
            want_b = np.concatenate([bq, bk, bv], axis=0)
            recon_w = got_q.astype(np.float32) * (got_s * float(nl_cfg["inv"]))[:, None]
            rel_err = np.linalg.norm(recon_w - want_w) / np.linalg.norm(want_w)
            self.assertLess(rel_err, 1.5e-2)
            np.testing.assert_allclose(got_b, want_b, rtol=0, atol=1e-6)

            # Verify exact dxcc invocations (including --scale 12.0, stage-scale, head-norm, --valid-n 36, argmax-reduce).
            calls = [json.loads(line) for line in log_path.read_text().splitlines()]
            subs = [c["sub"] for c in calls]
            self.assertEqual(
                subs,
                ["embed-table", "norm-linear", "stage-scale", "head-norm", "head-argmax", "head-argmax", "argmax-reduce"],
            )
            self.assertIn("12.0", calls[0]["args"])
            self.assertNotIn("--valid-n", calls[4]["args"])
            self.assertEqual(calls[5]["args"][calls[5]["args"].index("--valid-n") + 1], "36")
            self.assertEqual(calls[6]["args"][calls[6]["args"].index("--shards") + 1], "2")

    def test_layers_export_sharded_lfm_norms_and_non64_tail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_step_a_layers_") as tmp_str:
            root = Path(tmp_str)
            model_dir, pack_dir, graphs_dir = root / "model", root / "pack", root / "graphs"
            model_dir.mkdir()
            pack_dir.mkdir()
            graphs_dir.mkdir()

            # Hybrid 2-layer LFM2.5-like pack: layer 0 = ShortConv (filter=3), layer 1 = Attn, V=104 (last valid_n=40)
            (pack_dir / "dims.txt").write_text("2 64 128 1 1 64 104 64 16 0 1e-05 1 1\n")
            (pack_dir / "zoo.txt").write_text("3 1 0\n")
            (pack_dir / "head_scale.f32").write_bytes(np.ones(64, dtype="<f4").tobytes())

            existing = {
                "l00_shortconv.dxnn": b"ORIG_SC",
                "l00_ffn2.dxnn": b"ORIG_F0",
                "l01_qkv.dxnn": b"ORIG_Q1",
                "l01_o.dxnn": b"ORIG_O1",
                "l01_ffn2.dxnn": b"ORIG_F1",
                "head00.dxnn": b"ORIG_H0",
                "head01.dxnn": b"ORIG_H1",
            }
            for name, payload in existing.items():
                (graphs_dir / name).write_bytes(payload)

            rng = np.random.default_rng(11)
            emb = rng.normal(0.0, 0.2, size=(104, 64)).astype(np.float16).astype(np.float32)
            n0_in = rng.uniform(0.5, 1.5, size=(64,)).astype(np.float32)
            n0_post = rng.uniform(0.5, 1.5, size=(64,)).astype(np.float32)
            n1_in = rng.uniform(0.5, 1.5, size=(64,)).astype(np.float32)
            n1_post = rng.uniform(0.5, 1.5, size=(64,)).astype(np.float32)
            n_final = rng.uniform(0.5, 1.5, size=(64,)).astype(np.float32)

            # Sharded safetensors with LFM2.5 norm tensor names.
            shard1 = "model-00001-of-00002.safetensors"
            shard2 = "model-00002-of-00002.safetensors"
            write_safetensors(
                model_dir / shard1,
                {
                    "model.embed_tokens.weight": ("F16", emb),
                    "model.layers.0.operator_norm.weight": ("F32", n0_in),
                    "model.layers.0.ffn_norm.weight": ("F32", n0_post),
                },
            )
            write_safetensors(
                model_dir / shard2,
                {
                    "model.layers.1.operator_norm.weight": ("F32", n1_in),
                    "model.layers.1.ffn_norm.weight": ("F32", n1_post),
                    "model.embedding_norm.weight": ("F32", n_final),
                },
            )
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {},
                        "weight_map": {
                            "model.embed_tokens.weight": shard1,
                            "model.layers.0.operator_norm.weight": shard1,
                            "model.layers.0.ffn_norm.weight": shard1,
                            "model.layers.1.operator_norm.weight": shard2,
                            "model.layers.1.ffn_norm.weight": shard2,
                            "model.embedding_norm.weight": shard2,
                        },
                    }
                )
            )
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "hidden_size": 64,
                        "num_hidden_layers": 2,
                        "vocab_size": 104,
                        "rms_norm_eps": 1e-5,
                        "tie_word_embeddings": False,
                    }
                )
            )

            log_path = root / "dxcc.jsonl"
            cap_dir = root / "captured"
            stub = make_stub_dxcc(root, log_path, cap_dir)

            manifest = exp.export_step_a(
                model_dir=model_dir,
                pack_dir=pack_dir,
                graphs_dir=graphs_dir,
                dxcc_bin=str(stub),
            )

            self.assertEqual(manifest["mode"], "layers")
            self.assertEqual(manifest["conv_layers"], 1)
            self.assertFalse(manifest["tied_embeddings"])
            self.assertEqual(manifest["last_shard_valid_n"], 40)

            for name, payload in existing.items():
                self.assertEqual((graphs_dir / name).read_bytes(), payload)

            # Verify rmsnorm_table.bin has exact (2*L + 1) rows in order.
            table = np.frombuffer((graphs_dir / "rmsnorm_table.bin").read_bytes(), dtype="<f4").reshape(5, 64)
            np.testing.assert_allclose(table[0], n0_in, rtol=0, atol=1e-6)
            np.testing.assert_allclose(table[1], n0_post, rtol=0, atol=1e-6)
            np.testing.assert_allclose(table[2], n1_in, rtol=0, atol=1e-6)
            np.testing.assert_allclose(table[3], n1_post, rtol=0, atol=1e-6)
            np.testing.assert_allclose(table[4], n_final, rtol=0, atol=1e-6)

            calls = [json.loads(line) for line in log_path.read_text().splitlines()]
            subs = [c["sub"] for c in calls]
            self.assertEqual(
                subs,
                ["embed-table", "rmsnorm", "add-rmsnorm", "head-norm", "head-argmax", "head-argmax", "argmax-reduce"],
            )
            self.assertEqual(calls[5]["args"][calls[5]["args"].index("--valid-n") + 1], "40")

    def test_mega_export_fused_phi4_qkv_proj(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_step_a_phi4_") as tmp_str:
            root = Path(tmp_str)
            model_dir, pack_dir, graphs_dir = root / "model", root / "pack", root / "graphs"
            model_dir.mkdir()
            pack_dir.mkdir()
            graphs_dir.mkdir()

            (pack_dir / "dims.txt").write_text("1 64 128 2 1 64 64 64 16 0 1e-05 1 1\n")
            (pack_dir / "zoo.txt").write_text("0 0\n")
            (graphs_dir / "l00_mega.dxnn").write_bytes(b"ORIG_M0")
            (graphs_dir / "head00.dxnn").write_bytes(b"ORIG_H0")

            rng = np.random.default_rng(19)
            emb = rng.normal(0.0, 0.2, size=(64, 64)).astype(np.float32)
            in_norm0 = np.ones(64, dtype=np.float32)
            w_qkv = rng.normal(0.0, 0.1, size=(256, 64)).astype(np.float32)
            write_safetensors(
                model_dir / "model.safetensors",
                {
                    "model.embed_tokens.weight": ("F32", emb),
                    "model.layers.0.input_layernorm.weight": ("F32", in_norm0),
                    "model.layers.0.self_attn.qkv_proj.weight": ("F32", w_qkv),
                },
            )
            (model_dir / "config.json").write_text(
                json.dumps({"hidden_size": 64, "num_hidden_layers": 1, "vocab_size": 64, "rms_norm_eps": 1e-5})
            )

            log_path = root / "dxcc.jsonl"
            cap_dir = root / "captured"
            stub = make_stub_dxcc(root, log_path, cap_dir)
            manifest = exp.export_step_a(
                model_dir=model_dir, pack_dir=pack_dir, graphs_dir=graphs_dir, dxcc_bin=str(stub)
            )
            self.assertEqual(manifest["mode"], "mega")
            self.assertFalse(manifest["has_qkv_bias"])
            self.assertFalse(manifest["has_mega_o_scales"])
            self.assertEqual((graphs_dir / "l00_mega.dxnn").read_bytes(), b"ORIG_M0")
            self.assertEqual((graphs_dir / "head00.dxnn").read_bytes(), b"ORIG_H0")
            got_q = np.load(cap_dir / "norm_linear" / "q.npy")
            self.assertEqual(got_q.shape, (256, 64))


if __name__ == "__main__":
    unittest.main()
