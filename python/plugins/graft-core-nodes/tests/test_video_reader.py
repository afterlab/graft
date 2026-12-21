"""The video reader of the toolkit: the frames and the sound that are asked for, from a file, a lazy value and memory, and no more memory
for a longer clip.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-core-nodes/tests`."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import graft as g
import torch

from graft_core.toolkit.video import open_video

RATE = 48000
FPS = 24


def write_clip(path: Path, frames: int, *, sound: float = 0.0, size: tuple[int, int] = (32, 18)) -> Path:
    """A lossless clip whose frame `k` is grey `2 * k`, with `sound` seconds of a rising tone."""
    width, height = size
    pixels = b"".join(bytes([2 * k]) * (width * height * 3) for k in range(frames))
    tone = ["-f", "lavfi", "-t", str(sound), "-i", f"aevalsrc=t:s={RATE}", "-c:a", "pcm_f32le"] if sound else []
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0",
                    *tone, "-c:v", "png" if path.suffix == ".mov" else "ffv1", str(path)], input=pixels, check=True)
    return path


def greys(frames: torch.Tensor) -> list[int]:
    """The numbers of the frames, by their grey."""
    return [round(float(v) * 255 / 2) for v in frames[:, 0, 0, 0]]


class InMemory(unittest.TestCase):
    def video(self, frames: torch.Tensor) -> g.VideoValue:
        return g.VideoValue(frames=frames, fps=2.0, audio=g.AudioValue(waveform=torch.arange(40.0)[None, None], sample_rate=8, labels=["voice"]))

    def test_a_video_in_memory_reads_the_same_way(self):
        frames = torch.rand(10, 4, 6, 3)
        with open_video(self.video(frames)) as clip:
            self.assertEqual((clip.frame_count, clip.fps, clip.width, clip.height, clip.has_audio), (10, 2.0, 6, 4, True))
            self.assertTrue(torch.equal(clip.frames(2, 5), frames[2:5]))
            self.assertTrue(torch.equal(clip.frames(8, 99), frames[8:]))
            self.assertEqual(tuple(clip.frames(10).shape), (0, 4, 6, 3))
            sound = clip.audio(1, 3)
            self.assertEqual((sound.waveform[0, 0].tolist(), sound.labels), ([4, 5, 6, 7, 8, 9, 10, 11], ["voice"]))

    def test_frames_stored_small_come_as_floats(self):
        bytes_ = torch.full((2, 4, 4, 3), 51, dtype=torch.uint8)
        self.assertTrue(torch.allclose(open_video(self.video(bytes_)).frames(), torch.tensor(0.2)))
        self.assertEqual(open_video(self.video(torch.ones(2, 4, 4, 3, dtype=torch.float16))).frames().dtype, torch.float32)

    def test_a_value_with_nothing_in_it(self):
        with self.assertRaisesRegex(g.UserError, "no frames"):
            open_video(g.VideoValue(frames=None, fps=24.0))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg and ffprobe")
class FromFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)
        cls.mov = write_clip(cls.dir / "clip.mov", 100, sound=3.0)  # the file says how many frames it has; the sound ends before the picture
        cls.mkv = write_clip(cls.dir / "clip.mkv", 100)  # it does not say; no sound

    def test_the_frames_that_are_asked_for(self):
        for path in (self.mov, self.mkv):
            with self.subTest(path.suffix), open_video(path) as clip:
                self.assertEqual((clip.frame_count, clip.fps, clip.width, clip.height), (100, 24.0, 32, 18))
                for start, end in ((0, 5), (5, 9), (40, 43), (2, 4), (97, 120)):  # on, ahead, back, past the end
                    self.assertEqual(greys(clip.frames(start, end)), list(range(start, min(end, 100))))
                self.assertEqual(greys(clip.frames(98)), [98, 99])
                self.assertEqual(clip.frames(100, 105).shape[0], 0)

    def test_the_sound_of_the_frames(self):
        with open_video(str(self.mov)) as clip:
            piece = clip.audio(24, 48)
            self.assertEqual((piece.sample_rate, tuple(piece.waveform.shape)), (RATE, (1, 1, RATE)))
            self.assertTrue(torch.allclose(piece.waveform[0, 0, ::1000], 1 + torch.arange(0, RATE, 1000) / RATE, atol=1e-3))
            pieces = [clip.audio(at, at + 7).waveform for at in range(0, 100, 7)]
            self.assertEqual(sum(p.shape[-1] for p in pieces), round(100 * RATE / FPS))
            self.assertEqual(float(pieces[-1].abs().max()), 0.0)  # after its end: silence
        with open_video(self.mkv) as clip:
            self.assertFalse(clip.has_audio)
            self.assertIsNone(clip.audio(0, 5))

    def test_every_kind_of_value(self):
        path = self.mov
        with open_video(g.FileValue(path=path, mime="video/quicktime")) as clip:
            self.assertEqual(clip.frame_count, 100)
        with open_video(g.VideoValue(frames=None, fps=24.0, source=g.VideoSource(path=path, start=10, end=20))) as clip:
            self.assertEqual((clip.frame_count, greys(clip.frames(1, 3))), (10, [11, 12]))
            self.assertAlmostEqual(float(clip.audio(2, 3).waveform[0, 0, 0]), 0.5, places=3)

    def test_the_value_load_video_gives_is_read_by_the_same_code(self):
        from graft_media import ffmpeg as ff, lazy_video, video_io

        for path, request, want in ((self.mov, video_io.DecodeRequest(start=10, nth=3), list(range(10, 100, 3))),
                                    (self.mkv, video_io.DecodeRequest(start=4, count=5), [4, 5, 6, 7, 8]),
                                    (self.mov, video_io.DecodeRequest(resize="to_width", width=16), list(range(100)))):
            lazy = lazy_video.open_clip(path, ff.probe(path), request)
            with self.subTest(str(request)), open_video(lazy) as clip:
                self.assertEqual((clip.frame_count, clip.fps), (len(want), 24.0 / request.nth))
                self.assertEqual(greys(clip.frames(1, 4)), want[1:4])
                self.assertEqual(clip.width, request.width or 32)
                self.assertFalse(lazy.loaded)  # nothing of it was decoded into the value
                self.assertEqual(greys(lazy.frames), want)
        lazy.audio = None
        self.assertFalse(open_video(lazy).has_audio)

    def test_what_is_no_video_is_refused(self):
        sound = self.dir / "sound.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-t", "1", "-i", "sine", str(sound)], check=True)
        with self.assertRaisesRegex(g.UserError, "no video stream"):
            open_video(sound)
        with self.assertRaisesRegex(g.UserError, "does not exist"):
            open_video(self.dir / "gone.mp4")

    @unittest.skipUnless(sys.platform == "linux", "reads the peak of the process's memory")
    def test_a_long_clip_takes_no_more_memory(self):
        """2000 frames of 640x360 are 5.5 GB as a batch; read 16 at a time they take what the first 16 took."""
        path = self.dir / "long.mkv"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=24", "-frames:v", "2000", "-c:v", "mpeg4", str(path)], check=True)
        code = ("import resource, sys\nfrom graft_core.toolkit.video import open_video\n"
                "peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024\n"
                "with open_video(sys.argv[1]) as clip:\n"
                "    seen = clip.frames(0, 16).shape[0] + clip.frames(16, 32).shape[0]\n    first = peak()\n"
                "    for at in range(32, clip.frame_count, 16):\n        seen += clip.frames(at, at + 16).shape[0]\n"
                "print(seen, peak() - first)")
        done = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        seen, grew = map(int, done.stdout.split()[-2:])
        self.assertEqual(seen, 2000)
        self.assertLess(grew, 250, "MB more than the first two pieces took")


if __name__ == "__main__":
    unittest.main()
