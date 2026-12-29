import os
import sys
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "api")]


class _FakeLoadedModel:
    def with_timestamps(self):
        return self


class ModelCacheTests(unittest.TestCase):
    def test_get_model_uses_local_hf_cache_without_leaking_env(self):
        fake_torch = types.SimpleNamespace(
            set_num_threads=lambda *args, **kwargs: None,
            set_num_interop_threads=lambda *args, **kwargs: None,
        )

        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            from pipeline import model

        cache_dir = Path(model.__file__).resolve().parent.parent / "models"

        def fake_load_model(*args, **kwargs):
            self.assertEqual(os.environ["HF_HOME"], cache_dir.as_posix())
            self.assertEqual(os.environ["HF_HUB_CACHE"], cache_dir.as_posix())
            self.assertEqual(os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"], "true")
            return _FakeLoadedModel()

        fake_onnx_asr = types.SimpleNamespace(load_model=fake_load_model)

        with mock.patch.dict(sys.modules, {"onnx_asr": fake_onnx_asr}):
            with mock.patch.object(model, "_configure_torch_threads"):
                with mock.patch.object(model, "_get_providers", return_value=["CPUExecutionProvider"]):
                    with mock.patch.object(model, "_build_session_options", return_value=object()):
                        with mock.patch.dict(os.environ, {}, clear=True):
                            result = model.get_model()

        self.assertIsInstance(result, _FakeLoadedModel)
        self.assertNotIn("HF_HOME", os.environ)
        self.assertNotIn("HF_HUB_CACHE", os.environ)
        self.assertNotIn("HF_HUB_DISABLE_SYMLINKS_WARNING", os.environ)

    def test_faster_whisper_subprocess_inherits_clean_env_after_parakeet_load(self):
        fake_torch = types.SimpleNamespace(
            set_num_threads=lambda *args, **kwargs: None,
            set_num_interop_threads=lambda *args, **kwargs: None,
        )

        def fake_load_model(*args, **kwargs):
            return _FakeLoadedModel()

        fake_onnx_asr = types.SimpleNamespace(load_model=fake_load_model)

        with mock.patch.dict(sys.modules, {"torch": fake_torch, "onnx_asr": fake_onnx_asr}):
            from pipeline import model
            from api.pipelines import faster_whisper_pipeline

        def fake_subprocess_run(cmd, check, env):
            self.assertNotIn("HF_HOME", env)
            self.assertNotIn("HF_HUB_CACHE", env)
            self.assertNotIn("HF_HUB_DISABLE_SYMLINKS_WARNING", env)
            self.assertEqual(env["KMP_DUPLICATE_LIB_OK"], "TRUE")

            output_json = cmd[-1]
            with open(output_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "words": [
                            {
                                "start": 0.0,
                                "end": 0.5,
                                "word": "Hallo",
                                "raw_token": "Hallo",
                                "probability": 1.0,
                                "avg_logprob": 0.0,
                            }
                        ],
                        "model_load_time": 0.0,
                        "transcription_time": 0.0,
                    },
                    f,
                    ensure_ascii=False,
                )

            return types.SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.object(model, "_configure_torch_threads"):
                with mock.patch.object(model, "_get_providers", return_value=["CPUExecutionProvider"]):
                    with mock.patch.object(model, "_build_session_options", return_value=object()):
                        with mock.patch.dict(os.environ, {}, clear=True):
                            with mock.patch.dict(sys.modules, {"onnx_asr": fake_onnx_asr}):
                                model.get_model()

                            with mock.patch.object(faster_whisper_pipeline, "get_duration", return_value=1.0):
                                with mock.patch.object(faster_whisper_pipeline.subprocess, "run", side_effect=fake_subprocess_run):
                                    result = faster_whisper_pipeline.transcribe(
                                        "audio.wav",
                                        "TheChola/whisper-large-v3-turbo-german-faster-whisper",
                                        use_diarization=False,
                                        upload_dir=tmpdir,
                                    )

        self.assertEqual(result["text"], "Hallo")


if __name__ == "__main__":
    unittest.main()