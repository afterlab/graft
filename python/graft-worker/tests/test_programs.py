"""Cancelling a node that runs ffmpeg ends the program at once: nothing hangs on a full or a silent pipe.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(PLUGINS / p / "src") for p in ("graft-core-nodes", "graft-restore", "graft-media", "graft-ltx")]

import graft as g
import torch

from graft_core.video import process
from graft_media import ffmpeg as media
from graft_restore.prepass import ffmpeg as prepass


class Ctx:
    """A task that is cancelled at its `after`-th check, or by hand."""

    def __init__(self, after: int = 0):
        self.after, self.checks, self.cancelled = after, 0, False
        self.log = SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)

    def check_cancelled(self) -> None:
        self.checks += 1
        if self.after and self.checks >= self.after:
            self.cancelled = True
        if self.cancelled:
            raise g.Cancelled()


def outcome(fn, within: float = 15.0):
    """What `fn` raised, and how long it took; a test failure when it is still running after `within` seconds."""
    got: list = []

    def run() -> None:
        try:
            got.append(fn())
        except BaseException as exc:  # noqa: BLE001 - handed to the test
            got.append(exc)

    start = time.monotonic()
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(within)
    if thread.is_alive():
        raise AssertionError(f"still running after {within:.0f} s")
    return got[0], time.monotonic() - start


def silent_program(folder: str) -> str:
    """A stand-in for ffmpeg that never reads, writes or ends by itself."""
    exe = Path(folder) / "ffmpeg"
    exe.write_text("#!/bin/sh\nexec sleep 600\n")
    exe.chmod(0o755)
    return str(exe)


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class PrepassCancel(unittest.TestCase):
    def test_cancel_after_the_first_frame(self):
        frames = torch.rand(40, 360, 640, 3)
        got, _ = outcome(lambda: prepass.filter_frames(Ctx(after=3), frames, "null"))
        self.assertIsInstance(got, g.Cancelled)

    def test_analysis_log_comes_back(self):
        log = prepass.run_discard(Ctx(), torch.zeros(6, 64, 64, 3), "cropdetect=reset=0", what="cropdetect")
        self.assertIn("48", log)

    def test_frames_come_back(self):
        frames = torch.rand(5, 32, 48, 3)
        out = prepass.filter_frames(Ctx(), frames, "null")
        self.assertEqual(tuple(out.shape), (5, 32, 48, 3))
        self.assertLess(float((out - frames).abs().max()), 1e-4)


@unittest.skipIf(os.name == "nt", "the stand-in program is a shell script")
class SilentProgram(unittest.TestCase):
    """A program that gives no output blocks the read; the cancel has to end it from outside."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.exe = silent_program(tmp.name)
        self.file = Path(tmp.name) / "clip.mp4"
        self.file.write_bytes(b"x")

    def cancelled_soon(self, fn) -> None:
        ctx = Ctx()
        threading.Timer(0.5, lambda: setattr(ctx, "cancelled", True)).start()
        got, seconds = outcome(lambda: fn(ctx))
        self.assertIsInstance(got, g.Cancelled)
        self.assertLess(seconds, 5.0)

    def test_prepass_filter(self):
        with mock.patch.object(prepass, "find_ffmpeg", lambda: self.exe):
            self.cancelled_soon(lambda ctx: prepass.filter_frames(ctx, torch.zeros(20, 360, 640, 3), "null"))
            self.cancelled_soon(lambda ctx: prepass.run_discard(ctx, torch.zeros(20, 360, 640, 3), "null", what="test"))

    def test_probe_and_frame_count(self):
        with mock.patch.object(process, "find", lambda tool: self.exe):
            self.cancelled_soon(lambda ctx: media.probe(self.file, ctx))
            self.cancelled_soon(lambda ctx: media.count_frames(self.file, ctx))

    def test_ltx_picture_compression(self):
        from graft_ltx import nodes as ltx

        with mock.patch.object(ltx, "find_ffmpeg", lambda: self.exe), mock.patch.object(ltx, "_encoders", lambda exe: frozenset({"libx264"})):
            self.cancelled_soon(lambda ctx: ltx._crf(torch.zeros(3, 64, 64), 18, ctx))


class PictureGuides(unittest.TestCase):
    """The same graph gives the same guide picture, or says what is missing."""

    def test_the_pack_loads_before_graft_media(self):
        python = PLUGINS.parent
        paths = [python / "graft-sdk" / "src", python / "graft-worker" / "src", PLUGINS / "graft-core-nodes" / "src", PLUGINS / "graft-ltx" / "src"]
        code = f"import sys; sys.path[:0] = {[str(p) for p in paths]!r}; import graft_ltx.nodes; assert 'graft_media' not in sys.modules"
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-800:])

    def setUp(self):
        from graft_ltx import nodes

        self.nodes, self.crf = nodes, nodes._crf
        self.picture = torch.rand(3, 33, 47)

    def test_no_ffmpeg(self):
        def missing():
            raise g.UserError("ffmpeg was not found")

        with mock.patch.object(self.nodes, "find_ffmpeg", missing), self.assertRaisesRegex(g.UserError, "set crf to 0"):
            self.crf(self.picture, 18, Ctx())

    def test_no_libx264(self):
        with mock.patch.object(self.nodes, "find_ffmpeg", lambda: "ffmpeg"), mock.patch.object(self.nodes, "_encoders", lambda exe: frozenset({"mpeg4"})):
            with self.assertRaisesRegex(g.UserError, "no libx264.*set crf to 0"):
                self.crf(self.picture, 18, Ctx())

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_a_picture_is_compressed(self):
        if "libx264" not in self.nodes._encoders(self.nodes.find_ffmpeg()):
            self.skipTest("this ffmpeg has no libx264")
        out = self.crf(self.picture, 18, Ctx())
        self.assertEqual(out.shape, self.picture.shape)
        self.assertFalse(torch.equal(out, self.picture))


if __name__ == "__main__":
    unittest.main()
