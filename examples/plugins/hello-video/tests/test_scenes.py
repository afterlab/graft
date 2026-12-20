"""Tests of the scene cuts node, with a video in memory and one in a file (that one needs ffmpeg).

    PYTHONPATH=src python -m unittest discover -s tests
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g
import torch

from example_video.nodes import scene_cuts


class Ctx(SimpleNamespace):
    """The part of the node context the node uses."""

    cancelled = False

    def progress(self, step: int, total: int, activity: str) -> None:
        self.read = (step, total)

    def check_cancelled(self) -> None: ...

    def stream(self, port: str, part: object) -> None:
        self.streamed = [*getattr(self, "streamed", []), (port, part)]


def scenes(*lengths: int) -> torch.Tensor:
    """A black, a white, a black, ... scene of so many frames each."""
    return torch.cat([torch.full((n, 8, 12, 3), float(i % 2)) for i, n in enumerate(lengths)])


class SceneCutsTests(unittest.TestCase):
    def test_the_first_picture_of_every_scene(self):
        ctx = Ctx()
        video = g.VideoValue(frames=scenes(40, 24, 50), fps=8.0)  # cuts inside a piece and on its edge
        out = scene_cuts(ctx, video=video, give="pictures", threshold=0.15)
        self.assertEqual(out["pictures"].tensor[:, 0, 0, 0].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(out["times"], "0.0 s\n5.0 s\n8.0 s\n")
        self.assertEqual(set(out), {"pictures", "times"})
        self.assertEqual(ctx.read, (114, 114))

    def test_every_scene_shows_as_soon_as_it_is_found(self):
        ctx = Ctx()
        video = g.VideoValue(frames=scenes(16, 16), fps=8.0, audio=g.AudioValue(torch.zeros(1, 1, 400), 100))
        out = scene_cuts(ctx, video=video, give="pictures and sound", threshold=0.15)
        self.assertEqual([port for port, _ in ctx.streamed], ["pictures", "times", "sound"] * 2)
        parts = {port: [part for p, part in ctx.streamed if p == port] for port in out}
        self.assertEqual("".join(parts["times"]), out["times"])  # in all, what was streamed is the result
        self.assertTrue(torch.equal(torch.cat([p.tensor for p in parts["pictures"]]), out["pictures"].tensor))
        self.assertTrue(torch.equal(torch.cat([s.waveform for s in parts["sound"]], dim=-1), out["sound"].waveform))

    def test_the_sound_each_scene_starts_with(self):
        video = g.VideoValue(frames=scenes(16, 16), fps=8.0, audio=g.AudioValue(torch.arange(400.0).reshape(1, 1, 400) / 400, 100))
        sound = scene_cuts(Ctx(), video=video, give="pictures and sound", threshold=0.15)["sound"]
        self.assertEqual(sound.sample_rate, 100)
        self.assertTrue(torch.allclose(sound.waveform[0, 0] * 400, torch.cat([torch.arange(0.0, 100), torch.arange(200.0, 300)])))

    def test_a_video_without_sound(self):
        with self.assertRaisesRegex(g.UserError, "no sound"):
            scene_cuts(Ctx(), video=g.VideoValue(frames=scenes(8), fps=8.0), give="pictures and sound", threshold=0.15)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg and ffprobe")
    def test_a_video_that_stays_in_its_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mkv"
            frames = (scenes(30, 40) * 255).byte().numpy().tobytes()
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "12x8", "-r", "10", "-i", "pipe:0", "-c:v", "ffv1", str(path)],
                           input=frames, check=True)
            video = g.VideoValue(frames=None, fps=10.0, source=g.VideoSource(path=path))
            self.assertEqual(scene_cuts(Ctx(), video=video, give="pictures", threshold=0.15)["times"], "0.0 s\n3.0 s\n")


if __name__ == "__main__":
    unittest.main()
