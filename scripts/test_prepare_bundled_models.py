"""Focused tests for the pinned offline-model downloader."""
from hashlib import sha256
from io import BytesIO
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("prepare-bundled-models.py")
SPEC = importlib.util.spec_from_file_location("prepare_bundled_models", SCRIPT)
MODELS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODELS)


class BundledModelDownloadTest(unittest.TestCase):
    def test_speaker_model_catalog_includes_configured_mirror(self):
        model = next(m for m in MODELS.catalog() if m["id"] == "speaker-campplus-zh")
        file = model["files"][0]
        self.assertEqual(file["url"], "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
                         "speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx")
        self.assertEqual(file["mirrors"], ["https://www.modelscope.cn/models/Cyletix/cyime-model/"
                                           "resolve/master/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"])

    def test_checksum_mismatch_falls_back_to_pinned_mirror(self):
        expected = b"known pinned model bytes"
        urls = ["https://primary.invalid/model.onnx", "https://mirror.invalid/model.onnx"]
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "model.onnx"
            with patch.object(MODELS.urllib.request, "urlopen",
                              side_effect=[BytesIO(b"changed upstream bytes"), BytesIO(expected)]) as open_url:
                MODELS.download(urls, target, sha256(expected).hexdigest())

            self.assertEqual(target.read_bytes(), expected)
            self.assertEqual([call.args[0] for call in open_url.call_args_list], urls)
            self.assertFalse(target.with_suffix(".onnx.part").exists())

    def test_unverified_download_is_never_kept_as_target_or_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "model.onnx"
            with patch.object(MODELS.urllib.request, "urlopen", return_value=BytesIO(b"wrong bytes")):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    MODELS.download(["https://primary.invalid/model.onnx"], target, "0" * 64)

            self.assertFalse(target.exists())
            self.assertFalse(target.with_suffix(".onnx.part").exists())


if __name__ == "__main__":
    unittest.main()
