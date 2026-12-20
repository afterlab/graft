"""RelayVSR on a card that the whole frame does not fit: the frame runs in overlapping parts, and only then.

Tiny random networks on the CPU; the card is simulated (`test_oom_retry.Card`) and fails with PyTorch's own words when a reference frame's
area needs more than it has."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

PLUGINS = Path(__file__).parents[2] / "plugins"
sys.path[:0] = [str(Path(__file__).parent), str(PLUGINS / "graft-core-nodes" / "src"), str(PLUGINS / "graft-restore" / "src")]

import graft as g
import torch
import torch.nn.functional as F
from graft_worker import _protocol as p
from test_oom_retry import GB, Bench, Card

from graft_restore.relayvsr import config as relay, nodes, pipeline
from graft_restore.relayvsr.flash import RelayFlash
from graft_restore.relayvsr.wan import RelayWan


def randomize(module: torch.nn.Module) -> torch.nn.Module:
    gen = torch.Generator().manual_seed(1)
    for name, w in module.named_parameters():
        noise = torch.randn(w.shape, generator=gen) * 0.2
        w.data = 1 + noise if name.endswith("weight") and w.ndim == 1 else noise
    return module.eval().requires_grad_(False)


def networks(scale: int) -> tuple[RelayWan, RelayFlash]:
    wan = relay.WanConfig(dim=256, heads=8, layers=1, ffn=64, text_dim=16, lq_in=768 if scale == 4 else 192, lq_hidden1=8, lq_hidden2=16,
                          window=(2, 3), scale=scale)
    flash = relay.FlashConfig(dim=128, depth=1, heads=2, kv_heads=1, hidden=32, encoder=(8, 8, 8), head_dim_out=32, video_window=(4, 4),
                              start_window=(4, 4), end_window=(4, 4), condition_window=(4, 4), scale=scale)
    wan, flash = randomize(RelayWan(wan)), randomize(RelayFlash(flash))
    wan.register_buffer("prompt", torch.ones(3, 16), persistent=False)
    return wan, flash


def noise(k: int, shape: tuple[int, ...]) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(k))


def clip(frames: int, h: int, w: int) -> torch.Tensor:
    return torch.rand(frames, h, w, 3, generator=torch.Generator().manual_seed(3))


class Sizes(unittest.TestCase):
    def test_parts_shrink_and_cover_the_frame(self):
        for h, w, stride in ((384, 640, 8), (640, 384, 8), (1080, 1920, 8), (540, 960, 16), (100, 2000, 8), (203, 333, 8)):
            rows, cols = -(-h // stride), -(-w // stride)
            area = rows * cols
            for size in pipeline.part_sizes(h, w, stride):
                self.assertLess(size[0] * size[1], area)
                area = size[0] * size[1]
                seen = torch.zeros(rows, cols)
                for t in pipeline.parts(h, w, stride, size):
                    self.assertEqual((t.y1 - t.y0, t.x1 - t.x0), size)
                    for lead, inside in ((t.lead_y, t.y0), (t.lead_x, t.x0)):
                        self.assertTrue(lead >= pipeline.OVERLAP if inside else lead == 0)
                    seen[t.y0:t.y1, t.x0:t.x1] += 1
                self.assertGreater(float(seen.min()), 0)
            self.assertLessEqual(max(size), pipeline.MIN_PART)

    def test_the_template_starts_with_two_halves(self):
        self.assertEqual(next(pipeline.part_sizes(384, 640, 8)), (48, 44))
        self.assertEqual(len(pipeline.parts(384, 640, 8, (48, 44))), 2)

    def test_a_small_frame_is_not_cut(self):
        self.assertEqual(list(pipeline.part_sizes(192, 192, 8)), [])


class Parts(unittest.TestCase):
    """`pipeline.upscale(part=...)` at x4 and x2, with a frame that is not a multiple of the token grid."""

    def each(self):
        for scale in (4, 2):
            with self.subTest(scale=scale):
                wan, flash = networks(scale)
                h, w = (19 * 32 // scale - 3, 30 * 32 // scale - 5)
                yield scale, wan, flash, clip(4, h, w), next(pipeline.part_sizes(h, w, wan.cfg.stride))

    def run_one(self, wan, flash, frames, part=None, **kw):
        return pipeline.upscale(wan, flash, frames, window=3, noise=noise, prompt=wan.prompt, device=torch.device("cpu"), blend=1, part=part, **kw)

    def test_a_part_gets_its_piece_of_the_noise_and_of_the_frame(self):
        for _scale, wan, flash, frames, part in self.each():
            calls, real = [], wan.step

            def step(stream, z, x, calls=calls, real=real):
                calls.append((stream, stream.frame, z.clone(), x.clone()))
                return real(stream, z, x)

            with mock.patch.object(wan, "step", step):
                self.run_one(wan, flash, frames)
                whole = calls[:]
                calls.clear()
                self.run_one(wan, flash, frames, part)
            grid = pipeline.parts(*frames.shape[1:3], wan.cfg.stride, part)
            self.assertEqual(len(calls), len(whole) * len(grid))
            self.assertEqual(len({id(c[0]) for c in calls}), len(grid))  # a stream for each part
            s = wan.cfg.stride
            for n, t in enumerate(grid):
                for (_, k, z, x), (_, k_whole, z_whole, x_whole) in zip(calls[n * len(whole):], whole):
                    self.assertEqual(k, k_whole)
                    self.assertTrue(torch.equal(z, z_whole[..., t.y0 * 2:t.y1 * 2, t.x0 * 2:t.x1 * 2]))
                    self.assertTrue(torch.equal(x, x_whole[..., t.y0 * s:t.y1 * s, t.x0 * s:t.x1 * s]))

    def test_the_parts_lie_where_they_belong(self):
        """A decoder that only enlarges gives the enlarged clip, whatever the frame is cut into; each part starts without history."""
        for scale, wan, flash, frames, _part in self.each():
            starts = []

            def decode(x, start, end, history, scale=scale, starts=starts):
                starts.append(history is None)
                return F.interpolate(x, scale_factor=scale, mode="nearest"), []

            want = frames.repeat_interleave(scale, 1).repeat_interleave(scale, 2)
            with mock.patch.object(flash, "decode", decode):
                for part in (None, *pipeline.part_sizes(*frames.shape[1:3], wan.cfg.stride)):
                    starts.clear()
                    got = self.run_one(wan, flash, frames, part)
                    self.assertEqual(got.shape, want.shape)
                    self.assertLess(float((got - want).abs().max()), 1e-5)
                    n = len(pipeline.parts(*frames.shape[1:3], wan.cfg.stride, part)) if part else 1
                    self.assertEqual(sum(starts), 2 * n)  # two windows of frames each

    def test_no_step_at_a_seam(self):
        """Inside its own region a part is alone; where two overlap the picture goes from one to the other without a jump."""
        wan, flash = networks(4)
        frames = clip(1, 64, 256)
        part = next(pipeline.part_sizes(64, 256, 8))
        left, right = pipeline.parts(64, 256, 8, part)
        values = iter((0.0, 1.0))

        def decode(x, start, end, history):
            return torch.full((1, 3, x.shape[-2] * 4, x.shape[-1] * 4), next(values) * 2 - 1), []

        with mock.patch.object(flash, "decode", decode):
            row = self.run_one(wan, flash, frames, part)[0, 0, :, 0]
        self.assertTrue(bool((row[:right.x0 * 32] == 0).all()) and bool((row[left.x1 * 32:] == 1).all()))
        self.assertLess(float(row.diff().max()), 1.5 / (pipeline.OVERLAP * 32))
        self.assertGreaterEqual(float(row.diff().min()), 0)


class Held:
    """A streamed model of the simulated card: it holds what it was planned for."""

    removable = True

    def __init__(self, available: int):
        self.replan(available)

    def replan(self, available: int) -> None:
        self.bytes = available
        self.least = available == 0

    def device_bytes(self) -> int:
        return self.bytes

    def remove(self) -> None:
        self.bytes = 0

    def describe(self) -> str:
        return f"{self.bytes} bytes"


class OnTheCard(unittest.TestCase):
    """The node in a worker's executor, with the engine's one retry, on a card of 20 GB with 10 GB of models."""

    def setUp(self):
        self.wan, self.flash = networks(4)
        self.frames = clip(3, 152, 240)  # 19 x 30 tokens
        self.bench = Bench(Card(capacity=20 * GB, others=0))
        self.bench.models.group_offload_hook = lambda _t, _m, _on, _off, available: Held(available)
        self.areas: list[int] = []  # tokens of each reference frame that was asked for
        self.per_token = 0
        self.after = lambda: None
        real = self.wan.step

        def step(stream, z, x):
            self.areas.append(z.shape[-2] * z.shape[-1] // 4)
            self.after()
            self.bench.card.call(self.bench.models, self.areas[-1] * self.per_token)
            return real(stream, z, x)

        self.wan.step = step

    def node(self, ctx, **_kw):
        wan = self.bench.models.get("wan", load=lambda: self.wan, bytes_hint=10 * GB, label="wan")
        flash = self.bench.models.get("flash", load=lambda: self.flash, bytes_hint=GB // 10, label="flash")
        entries = {"wan": wan, "flash": flash}
        handle = lambda key, cfg: g.ModelHandle(descriptor={"scale": 4, "config": cfg.to_json()}, key=key, arch=key)
        with mock.patch.object(self.bench.models, "materialize", lambda h: entries[h.key]), mock.patch.object(nodes, "unread_settings"):
            out = nodes.relayvsr_upscale_video(ctx, model=handle("wan", self.wan.cfg), decoder=handle("flash", self.flash.cfg),
                                               video=g.VideoValue(frames=self.frames, fps=8.0), window=3, blend_frames=1, seed=5, scale=0.0)
        self.out = out["video"].frames
        return {}

    def engine(self):
        return self.bench.engine(fn=self.node)

    def whole(self, part=None) -> torch.Tensor:
        from graft_worker import noise as worker_noise

        return pipeline.upscale(self.wan, self.flash, self.frames, window=3, prompt=self.wan.prompt, device=torch.device("cpu"), blend=1, part=part,
                                noise=lambda k, shape: worker_noise.noise(torch, 5 + k, shape, device=torch.device("cpu")))

    def test_a_frame_that_fits_runs_whole(self):
        self.assertIsInstance(self.engine(), p.WorkerResult)
        self.assertEqual(set(self.areas), {19 * 30})
        self.assertTrue(torch.equal(self.out, self.whole()))

    def test_a_frame_that_fits_with_every_block_streamed_runs_whole(self):
        for need, tries in ((14, 2), (17, 3)):  # the host's retry holds 4 GB of the models, the last try with the whole frame nothing
            with self.subTest(need=need):
                self.setUp()
                self.per_token = need * GB // (19 * 30)
                self.assertIsInstance(self.engine(), p.WorkerResult)
                self.assertEqual(self.areas, [19 * 30] * (tries + 1))  # one reference each, and both of the try that runs
                self.per_token = 0
                self.assertTrue(torch.equal(self.out, self.whole()))

    def test_parts_after_every_try_with_the_whole_frame(self):
        self.per_token = 25 * GB // (19 * 30)
        with self.assertLogs("graft.node", "WARNING") as logs:
            self.assertIsInstance(self.engine(), p.WorkerResult)
        size = next(pipeline.part_sizes(152, 240, 8))
        self.assertIn(f"in 2 overlapping parts of {size[1] * 8}x152", logs.output[0])
        tries = self.areas.index(size[0] * size[1])
        self.assertEqual(self.areas[:tries], [19 * 30] * 3)
        self.per_token = 0
        self.assertTrue(torch.equal(self.out, self.whole(size)))
        steps = [(m.step, m.total) for m in self.bench.sent if isinstance(m, p.Progress)]
        self.assertEqual(steps[-1], (6, 6))

    def test_too_large_parts_get_smaller(self):
        with mock.patch.object(pipeline, "MIN_PART", 10):
            sizes = list(pipeline.part_sizes(152, 240, 8))
            self.per_token = int(19.9 * GB) // (sizes[1][0] * sizes[1][1])
            self.assertIsInstance(self.engine(), p.WorkerResult)
        self.assertEqual(self.areas[-1], sizes[1][0] * sizes[1][1])
        self.assertIn(sizes[0][0] * sizes[0][1], self.areas)

    def test_the_message_when_the_smallest_part_is_too_large(self):
        self.per_token = 30 * GB
        end = self.engine()
        self.assertIsInstance(end, p.WorkerFailed)
        self.assertEqual(end.error.kind, "out_of_memory")
        last = list(pipeline.part_sizes(152, 240, 8))[-1]
        self.assertEqual(self.areas[-1], last[0] * last[1])

    def test_cancel_between_and_in_parts(self):
        self.per_token = 25 * GB // (19 * 30)
        self.after = lambda: self.bench.cancel.set() if self.areas[-1] < 19 * 30 else None
        self.assertIsInstance(self.engine(), p.WorkerCancelled)
        self.assertLess(self.areas[-1], 19 * 30)

    def test_the_hosts_memory_and_other_errors_make_no_parts(self):
        for error in (MemoryError("no host memory"), RuntimeError("DefaultCPUAllocator: can't allocate memory"), ValueError("no")):
            self.areas.clear()
            self.after = mock.Mock(side_effect=error)
            self.assertIsInstance(self.engine(), p.WorkerFailed)
            self.assertEqual(set(self.areas), {19 * 30})


if __name__ == "__main__":
    unittest.main()
