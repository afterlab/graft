"""Tests for the diarization helpers; they need no model weights. Run from the repository root with the plugin's Python
environment:

    python -m unittest discover -s tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from graft_diarize import nodes  # noqa: E402

TURNS = [{"start": 0.0, "end": 5.0, "speaker": "Speaker 1"}, {"start": 6.0, "end": 12.0, "speaker": "Speaker 2"}]


class Helpers(unittest.TestCase):
    def test_speaker_is_the_longest_overlap(self):
        self.assertEqual(nodes.speaker_of(0.0, 5.3, TURNS), "Speaker 1")
        self.assertEqual(nodes.speaker_of(4.0, 9.0, TURNS), "Speaker 2")

    def test_nearest_turn_within_a_second(self):
        self.assertEqual(nodes.speaker_of(5.2, 5.6, TURNS), "Speaker 1")
        self.assertEqual(nodes.speaker_of(30.0, 31.0, TURNS), "")

    def test_names_follow_first_appearance(self):
        raw = [{"start": 0, "end": 1, "speaker": "SPEAKER_01"}, {"start": 1, "end": 2, "speaker": "SPEAKER_00"}]
        self.assertEqual(nodes.rename(raw, "Speaker "), {"SPEAKER_01": "Speaker 1", "SPEAKER_00": "Speaker 2"})
        self.assertEqual(nodes.rename(raw, ""), {"SPEAKER_01": "SPEAKER_01", "SPEAKER_00": "SPEAKER_00"})

    def test_segments_from_cues_or_lists(self):
        self.assertEqual(nodes._segments('[{"start": 1, "end": 2, "text": "a"}]', None, None)[0]["end"], 2.0)
        self.assertEqual(nodes._segments("", [0.0, 3.0], [2.0, 4.0]), [{"start": 0.0, "end": 2.0}, {"start": 3.0, "end": 4.0}])
        self.assertEqual(nodes._segments("", None, None), [])

    def test_networks_are_found_in_the_dicts_of_a_pipeline(self):
        # pyannote.audio 4 keeps its segmentation and embedding inferences in a dict, each holding its network.
        class Inference:
            def __init__(self):
                self.model = torch.nn.Linear(2, 2)

        class Pipeline:
            def __init__(self):
                self._inferences = {"_segmentation": Inference(), "_embedding": Inference()}

        self.assertEqual(len(nodes._networks(Pipeline())), 2)


if __name__ == "__main__":
    unittest.main()
