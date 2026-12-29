"""Unit tests for the modular emotion layer — no model downloads.

Verifies the contract that matters for the existing pipeline:
  * a provider annotates segments in place with the documented fields,
  * label normalization buckets model-specific labels for comparison,
  * a failing backend leaves the transcript completely untouched.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.emotion import annotate_emotions
from pipeline.emotion import base, text_emotion


def _result():
    return {
        "text": "Hallo. Mir geht es schlecht.",
        "segments": [
            {"id": 0, "start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "Hallo."},
            {"id": 1, "start": 1.0, "end": 3.0, "speaker": "SPEAKER_01", "text": "Mir geht es schlecht."},
        ],
    }


class EmotionLayerTests(unittest.TestCase):
    def test_normalize_label_buckets_across_vocabularies(self):
        self.assertEqual(base.normalize_label("happiness"), "joy")   # wav2vec2 / emo-DB
        self.assertEqual(base.normalize_label("grief"), "sadness")   # GoEmotions
        self.assertEqual(base.normalize_label("<|ANGRY|>"), "anger")  # SenseVoice markup
        self.assertEqual(base.normalize_label("annoyance"), "anger")
        self.assertEqual(base.normalize_label("totally_unknown"), "other")
        self.assertEqual(base.normalize_label(""), "other")

    def test_text_provider_annotates_in_place(self):
        def fake_run_worker(python_bin, worker, args, *, hf_token=""):
            _in_path, _model, out_path = args
            canned = {
                "results": [
                    {"label": "neutral", "scores": {"neutral": 0.9, "joy": 0.1}},
                    {"label": "sadness", "scores": {"sadness": 0.8, "neutral": 0.2}},
                ],
                "model_load_time": 1.23,
            }
            text_emotion.write_json(out_path, canned)

        with mock.patch.object(text_emotion, "run_worker", fake_run_worker):
            result = _result()
            annotate_emotions(result, wav_path="/dev/null", backend="text", upload_dir="/tmp")

        segs = result["segments"]
        self.assertEqual(segs[0]["emotion"], "neutral")
        self.assertEqual(segs[0]["emotion_raw"], "neutral")
        self.assertEqual(segs[0]["emotion_source"], "text")
        self.assertEqual(segs[1]["emotion"], "sadness")
        self.assertEqual(segs[1]["emotion_scores"]["sadness"], 0.8)
        self.assertEqual(result["emotion_backend"], "text")
        self.assertEqual(result["emotion_model_load_time"], 1.23)

    def test_none_backend_is_a_noop(self):
        result = _result()
        before = [dict(s) for s in result["segments"]]
        annotate_emotions(result, wav_path="/dev/null", backend="none", upload_dir="/tmp")
        self.assertEqual(result["segments"], before)
        self.assertNotIn("emotion_backend", result)

    def test_failing_backend_leaves_transcript_untouched(self):
        def boom(python_bin, worker, args, *, hf_token=""):
            raise RuntimeError("worker exploded")

        with mock.patch.object(text_emotion, "run_worker", boom):
            result = _result()
            before = [dict(s) for s in result["segments"]]
            out = annotate_emotions(result, wav_path="/dev/null", backend="text", upload_dir="/tmp")

        self.assertIs(out, result)                 # same object back
        self.assertEqual(result["segments"], before)  # no emotion fields added
        self.assertNotIn("emotion_backend", result)   # dispatcher swallowed the error


if __name__ == "__main__":
    unittest.main()
