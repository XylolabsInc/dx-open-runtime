# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import io
import runpy
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch


class ExportRnntFeatsTest(unittest.TestCase):
    def run_export(self, output, *audio):
        processor = SimpleNamespace(feature_extractor=SimpleNamespace(sampling_rate=16000))
        load_audio = Mock(side_effect=ValueError("intentional audio failure"))
        modules = {
            "transformers": SimpleNamespace(AutoProcessor=Mock(**{"from_pretrained.return_value": processor})),
            "transformers.audio_utils": SimpleNamespace(load_audio=load_audio),
        }
        script = Path(__file__).with_name("export_rnnt_feats.py")
        args = [str(script), "--snapshot", "unused", "--output", str(output), *map(str, audio)]
        stderr = io.StringIO()
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", args), redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as caught:
                runpy.run_path(str(script), run_name="__main__")
        self.assertEqual(caught.exception.code, 1)
        return stderr.getvalue(), load_audio

    def test_removes_stale_features_for_failed_and_unrun_clips(self):
        with TemporaryDirectory() as scratch:
            output = Path(scratch)
            targets = [output / name for name in ("failed.clip.f32", "later.f32", "unrelated.f32")]
            for path in targets:
                path.write_bytes(b"old")
            error, load_audio = self.run_export(output, "failed.clip.wav", "later.wav")
            self.assertIn("intentional audio failure", error)
            load_audio.assert_called_once_with("failed.clip.wav", sampling_rate=16000)
            self.assertFalse(targets[0].exists())
            self.assertFalse(targets[1].exists())
            self.assertEqual(targets[2].read_bytes(), b"old")

    def test_keeps_an_input_that_overlaps_an_output_path(self):
        with TemporaryDirectory() as scratch:
            output = Path(scratch)
            source = output / "clip.f32"
            source.write_bytes(b"audio")
            error, load_audio = self.run_export(output, source)
            self.assertIn("also an input file", error)
            load_audio.assert_not_called()
            self.assertEqual(source.read_bytes(), b"audio")


if __name__ == "__main__":
    unittest.main()
