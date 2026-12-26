"""H3 Image to Splat: Ref2VA keyframe guides (packing), relay hires (windowed attention, keyframes that no longer fit, the
upscale step, the sampling it asks for), RelayVSR's detail, camera files and the three templates against the packs' manifests.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests -p test_h3_image_to_splat.py`."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import graft as g
import torch

REPO = Path(__file__).parents[3]
TEMPLATES = ("h3-image-to-splat", "h3-splat-polish", "h3-image-to-splat-one-click")
PACKS = ("graft-core-nodes", "graft-3d", "graft-restore", "graft-detect", "graft-control", "graft-media")


def _collect() -> None:
    from graft import manifest

    for pack in ("graft-core-nodes", "graft-3d", "graft-restore"):
        manifest.collect(REPO / "python" / "plugins" / pack)


class Ref2VAKeyframes(unittest.TestCase):
    def test_keyframe_rows_sit_after_the_text_on_the_clip_clock(self):
        from graft_core.families.h3 import ref2va as R

        blocks = [R.Block("image", 1, 4, 4), R.Block("video", 2, 4, 6)]
        base, n_vis0, n_snd0 = R.positions(10, blocks, 7, 4, 4, 37)
        pos, n_vis, n_snd = R.positions(10, blocks, 7, 4, 4, 37, ("first", "last"))
        per = 4  # (4 / 2) x (4 / 2) rows per latent frame
        self.assertEqual((n_vis, n_snd), (n_vis0 + 2 * per, n_snd0))
        torch.testing.assert_close(pos[:10], base[:10])
        torch.testing.assert_close(pos[10 + 2 * per:], base[10:])  # everything else is where it was without guides
        origin = float(base[10 + n_vis0 + n_snd0 + 2 * 37, 0])  # the generated clip's first frame
        self.assertEqual(float(pos[10, 0]), origin)
        self.assertAlmostEqual(float(pos[10 + per, 0]), origin + 5.0 / 3.0 * (22 - 1), places=9)  # 7 latent frames = 22 frames
        torch.testing.assert_close(pos[10:10 + per, 1:], base[-per:, 1:])  # on the target's grid
        with self.assertRaises(ValueError):
            R.positions(10, blocks, 7, 4, 4, 37, ("middle",))

    def test_guides_must_be_keyframes_at_the_ends(self):
        from graft_core.families.h3.nodes import keyframes_of
        from graft_core.video.guides import FrameGuides, Guide

        pic = torch.rand(1, 32, 32, 3)
        both = FrameGuides((Guide(pic, 0), Guide(pic, -1)))
        self.assertEqual([a for a, _ in keyframes_of(both, 22)], ["first", "last"])
        with self.assertRaises(g.UserError):
            keyframes_of(FrameGuides((Guide(pic, 5),)), 22)
        with self.assertRaises(g.UserError):
            keyframes_of(FrameGuides((Guide(pic, 0, role="reference"),)), 22)


class WindowedAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_windows_are_a_masked_dense_attention(self):
        from graft_core.components import attention
        from graft_core.families.h3.adapter import window_plan, windowed

        frames, per, start = 10, 3, 5
        s = start + frames * per
        q, k, v = (torch.randn(1, 2, s, 16) for _ in range(3))
        with windowed({"window": 2, "anchor_stride": 4}, frames, per):
            got = attention.attention(q, k, v)
        allowed = torch.zeros(s, s, dtype=torch.bool)
        allowed[:start] = True
        allowed[:, :start] = True
        for f0, f1, spans in window_plan(frames, 2, 4):
            for a, b in spans:
                allowed[start + f0 * per:start + f1 * per, start + a * per:start + b * per] = True
        want = attention.attention(q, k, v, mask=allowed)
        torch.testing.assert_close(got, want)
        self.assertFalse(bool(allowed.all()))  # the windows did leave keys out

    def test_the_plan_follows_relay_hires(self):
        from graft_core.families.h3.adapter import window_plan

        # chunks of 4 latent frames, 4 on either side, every 8th frame beyond (ComfyUI-H3-RelayHires _Window(4, 4, 8))
        self.assertEqual(window_plan(20, 4, 8), [(0, 4, [(0, 8), (8, 9), (16, 17)]), (4, 8, [(0, 12), (16, 17)]), (8, 12, [(4, 16), (0, 1), (16, 17)]),
                                                 (12, 16, [(8, 20), (0, 1)]), (16, 20, [(12, 20), (0, 1), (8, 9)])])

    def test_no_window_short_clips_and_other_calls_stay_dense(self):
        from graft_core.components import attention
        from graft_core.families.h3.adapter import windowed

        q, k, v = (torch.randn(1, 2, 20, 16) for _ in range(3))
        dense = attention.attention(q, k, v)
        for spec, frames in (({}, 10), ({"window": 0}, 10), ({"window": 4}, 4)):
            with windowed(spec, frames, 2):
                torch.testing.assert_close(attention.attention(q, k, v), dense)
        with windowed({"window": 1}, 10, 2):
            short = attention.attention(q[:, :, :5], k[:, :, :5], v[:, :, :5])  # the text refiner's own attention
        torch.testing.assert_close(short, attention.attention(q[:, :, :5], k[:, :, :5], v[:, :, :5]))

    def test_an_outer_hook_is_kept_and_restored(self):
        from graft_core.components import attention
        from graft_core.families.h3.adapter import windowed

        seen = []

        def outer(q, k, v, *, mask=None, causal=False, scale=None, run, **_):
            seen.append(q.shape[2])
            return run(q, k, v, mask, causal, scale)

        previous = attention.set_hook(outer)
        try:
            q, k, v = (torch.randn(1, 2, 25, 16) for _ in range(3))
            with windowed({"window": 2, "anchor_stride": 0}, 10, 2):
                attention.attention(q, k, v)
            self.assertTrue(seen and all(n < 25 for n in seen))  # the windows went through it
            self.assertIs(attention.set_hook(outer), outer)  # and it is the hook again
        finally:
            attention.set_hook(previous)


class RelayHires(unittest.TestCase):
    def test_keyframes_of_the_take_size_are_dropped(self):
        from graft_core.conditioning import references
        from graft_core.families.h3.relay import fitting_keyframes

        cond = g.ConditioningValue(arch="h3", entries=[g.CondEntry(cross_attn=torch.zeros(1, 3, 8), extras={"tokens": 3})])
        cond = references.add(cond, torch.ones(1, 24, 1, 4, 4), desc="ref image")
        cond = references.add(cond, torch.ones(1, 24, 1, 4, 4), desc="keyframe first")
        kept, dropped = fitting_keyframes(cond, 6, 6)
        self.assertEqual(dropped, 1)
        self.assertEqual([r.desc for r in references.of(kept.entries[0])], ["ref image"])
        self.assertEqual(kept.entries[0].extras["tokens"], 3)
        same, none = fitting_keyframes(cond, 4, 4)
        self.assertEqual((none, [r.desc for r in references.of(same.entries[0])]), (0, ["ref image", "keyframe first"]))

    def test_the_sound_is_kept_and_the_window_reaches_the_adapter(self):
        from graft_core.families.h3.adapter import WINDOW_KEY
        from graft_core.families.h3.relay import relay_model, sigmas_of

        model = g.ModelHandle(descriptor={"arch": "h3", "sampling": {"per_part": {"video": {"shift": {"mode": "shift", "shift": 2.0}}}}},
                              key="k", arch="h3")
        m = relay_model(model, 4, 8)
        self.assertEqual(m.descriptor["sampling"]["per_part"]["audio"]["denoise"], 0.0)
        self.assertEqual(m.descriptor["sampling"]["per_part"]["video"], {"shift": {"mode": "shift", "shift": 2.0}})
        self.assertEqual(m.descriptor[WINDOW_KEY], {"window": 4, "anchor_stride": 8})
        self.assertNotIn(WINDOW_KEY, relay_model(model, 0, 8).descriptor)
        self.assertNotIn("audio", model.descriptor["sampling"]["per_part"])
        torch.testing.assert_close(torch.tensor(sigmas_of(0.82, 3)), torch.tensor([0.82, 0.82 * 2 / 3, 0.82 / 3, 0.0]))

    def test_a_2_mp_take_runs_the_wide_layers_in_pieces(self):
        """124 frames at 1056 x 1888 with a LoRA beside the layers ran out of memory on 24 GB: 77,000 rows are under the length
        from which the network runs in pieces by itself."""
        from graft_core.families.h3.adapter import H3Adapter
        from graft_core.families.h3.relay import relay_model
        from graft_core.families.minimax_dit import network
        from graft_core.family.registry import find_family

        family, shape = find_family("h3"), (1, 24, 37, 118, 66)
        model = g.ModelHandle(descriptor={"arch": "h3"}, key="k", arch="h3")
        relay = relay_model(model, 0, 8).descriptor
        self.assertLess(family.activation(shape, 1, relay), family.activation(shape, 1, model.descriptor) / 2)

        torch.manual_seed(0)
        cfg = network.NetConfig(layers=1, hidden=32, heads=2, head_dim=128, mlp_hidden=48, refiner_layers=1, text_dim=8, table_points=5, audio_dim=32)
        net = network.MiniMaxDiT(cfg).eval()
        for p in net.parameters():
            torch.nn.init.normal_(p, std=0.1)
        net.to(torch.bfloat16)
        x = {"video": torch.randn(1, 24, 7, 4, 4), "audio": torch.randn(1, 64, 37)}
        entry = g.CondEntry(cross_attn=torch.randn(1, 3, 8), extras={})
        t = {"video": torch.tensor([0.5]), "audio": torch.tensor([0.5])}
        seen: list[int] = []
        net.blocks[0].mlp.fc1.register_forward_hook(lambda _m, a, _o: seen.append(a[0].shape[1]))
        with torch.inference_mode(), mock.patch.object(network, "PIECE_ROWS", 50):
            whole = H3Adapter(net, torch.device("cpu"), dict(model.descriptor))(x, t, [entry])
            parts = H3Adapter(net, torch.device("cpu"), dict(relay))(x, t, [entry])
        self.assertEqual(seen[0], sum(seen[1:]))
        self.assertGreater(len(seen), 2)
        torch.testing.assert_close(parts["video"], whole["video"], rtol=0, atol=1e-2)  # bf16 on small random weights

    def test_frames_go_through_the_upscale_model_then_to_the_size(self):
        from graft_core.families.h3 import relay

        calls = []

        def fake_upscale(ctx, model, image, tile, overlap, progress=True):
            calls.append(image.shape[0])
            return image.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)

        frames = torch.rand(10, 8, 12, 3)
        ctx = mock.Mock()
        with mock.patch("graft_core.image.upscale.upscale_image", fake_upscale), mock.patch("graft_core.image.upscale.release_after_use") as rel:
            up = relay.target_frames(ctx, frames, 18, 12, upscale_model=object())
        self.assertEqual(tuple(up.shape), (10, 12, 18, 3))
        self.assertEqual(calls, [8, 2])  # eight frames at a time
        rel.assert_called_once()
        down = relay.target_frames(ctx, frames, 24, 16)
        self.assertEqual(tuple(down.shape), (10, 16, 24, 3))
        self.assertTrue(bool((down >= 0).all() and (down <= 1).all()))


class RelayVSRDetail(unittest.TestCase):
    def test_detail_blends_the_decoder_output_with_bicubic(self):
        import torch.nn.functional as F

        from graft_restore.relayvsr.nodes import keep_detail

        frames = torch.rand(3, 6, 8, 3)
        out = torch.rand(3, 12, 16, 3)
        base = F.interpolate(frames.permute(0, 3, 1, 2), size=(12, 16), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
        torch.testing.assert_close(keep_detail(frames, out.clone(), 0.0), base.clamp(0, 1))
        torch.testing.assert_close(keep_detail(frames, out.clone(), 0.5), (base + 0.5 * (out - base)).clamp(0, 1))

    def test_detail_takes_the_frames_to_the_decoder_output(self):
        from graft_restore.relayvsr.nodes import keep_detail

        # The decoder's frames are on the card, the input frames in memory (meta stands in for the card here).
        out = keep_detail(torch.rand(3, 6, 8, 3), torch.empty(3, 12, 16, 3, device="meta", dtype=torch.float16), 0.5)
        self.assertEqual((out.device.type, out.dtype, tuple(out.shape)), ("meta", torch.float16, (3, 12, 16, 3)))


class CameraFiles(unittest.TestCase):
    def test_cameras_survive_a_file(self):
        from graft_3d.splat.nodes import read_cameras, write_cameras
        from graft_core.toolkit.cameras import Cameras

        n = 5
        view = torch.eye(4).repeat(n, 1, 1)
        view[:, :3, 3] = torch.randn(n, 3)
        k = torch.tensor([[100.0, 0, 32], [0, 100.0, 24], [0, 0, 1]]).repeat(n, 1, 1)
        cams = Cameras(view, k, 64, 48, groups=[3, 2], solved=[True, False, True, True, True], points=torch.randn(7, 3), colors=torch.rand(7, 3),
                       name="orbit")
        with tempfile.TemporaryDirectory() as d:
            path = write_cameras(cams, Path(d) / "c.cameras.safetensors")
            back = read_cameras(path)
            for key in ("viewmats", "intrinsics"):
                torch.testing.assert_close(getattr(back, key), getattr(cams, key))
            self.assertIsNone(back.points)  # the seed points (and a solve's depth) are not kept
            self.assertEqual((back.width, back.height, back.groups, back.name), (64, 48, [3, 2], "orbit"))
            self.assertEqual(back.solved.tolist(), cams.solved.tolist())
            from safetensors.torch import save_file

            other = Path(d) / "model.safetensors"
            save_file({"w": torch.zeros(2)}, str(other))
            with self.assertRaises(g.UserError):
                read_cameras(other)


class Templates(unittest.TestCase):
    """The templates name nodes the packs have, at their versions, with inputs they take and values inside their limits."""

    @classmethod
    def setUpClass(cls):
        cls.specs = {}
        for pack in PACKS:
            m = json.loads((REPO / "python" / "plugins" / pack / "graft-plugin.json").read_text(encoding="utf-8"))
            for n in m["nodes"]:
                cls.specs[f"{m['name']}@{n['version']}/{n['id']}"] = n

    def test_templates_fit_the_manifests(self):
        for name in TEMPLATES:
            doc = json.loads((REPO / "assets" / "templates" / f"{name}.graft").read_text(encoding="utf-8"))
            with self.subTest(name):
                self.assertTrue(doc["meta"]["title"].startswith("H3 Image to Splat "))
                self.assertIn("h3_image_to_splat", doc["meta"]["tags"])
                nodes = doc["nodes"]
                for nid, node in nodes.items():
                    spec = self.specs.get(node["type"])
                    self.assertIsNotNone(spec, f"{nid}: {node['type']}")
                    ports = {p["name"]: p for p in spec["inputs"]}
                    for port, value in node["inputs"].items():
                        p = ports.get(port.split(".")[0])
                        self.assertIsNotNone(p, f"{nid}.{port}")
                        if "from" in value:
                            src, out = value["from"].split(":")
                            self.assertIn(out, [o["name"] for o in self.specs[nodes[src]["type"]]["outputs"]], f"{nid}.{port}")
                            self.assertLess(list(nodes).index(src), list(nodes).index(nid))
                            continue
                        c = p.get("constraints") or {}
                        v = value["value"]
                        if c.get("choices"):
                            self.assertIn(v, c["choices"], f"{nid}.{port}")
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            self.assertGreaterEqual(v, c.get("min", v), f"{nid}.{port}")
                            self.assertLessEqual(v, c.get("max", v), f"{nid}.{port}")
                    for p in spec["inputs"]:
                        if not p.get("optional") and p.get("default") is None:
                            self.assertTrue(any(k.split(".")[0] == p["name"] for k in node["inputs"]), f"{nid}: {p['name']} missing")

    def test_the_authors_settings(self):
        one = json.loads((REPO / "assets" / "templates" / "h3-image-to-splat-one-click.graft").read_text(encoding="utf-8"))["nodes"]
        val = lambda nid, port: one[nid]["inputs"][port]["value"]  # noqa: E731
        self.assertEqual([val("n_train", k) for k in ("steps", "sh_degree", "cap_max", "pose_refine", "antialiased")], [3000, 1, 450000, True, True])
        self.assertEqual([val("n_proxy", k) for k in ("steps", "cap_max")], [6000, 200000])
        self.assertEqual([val("n_finetune", k) for k in ("steps", "cap_max")], [3000, 650000])
        self.assertEqual([val("n_guides", k) for k in ("mode", "high_elevation", "overhead_peak", "low_elevation")], ["depth_clay", 45, 84, -42])
        relays = [n for n in one if n.endswith("_relay")]
        self.assertEqual(len(relays), 5)
        self.assertEqual(sorted(val(n, "sigma_start") for n in relays), [0.82, 0.82, 0.82, 0.82, 0.85])
        self.assertTrue(all((val(n, "steps"), val(n, "window"), val(n, "anchor_stride")) == (3, 4, 8) for n in relays))
        for r in ("high", "overhead", "low"):
            guides = one[f"n_{r}_cond"]["inputs"]["guides"]["from"]
            self.assertEqual(guides, f"n_{r}_last:guides")
            self.assertEqual((val(f"n_{r}_first", "frame_index"), val(f"n_{r}_last", "frame_index")), (0, -1))

    def test_both_trainings_take_3000_steps_and_their_schedule(self):
        """3,000 steps in the node, its title and the template's input; and what the trainer makes of the node's values is the schedule of
        3,000 steps, as in the runs of the family page: nothing is cut off in the middle of a longer one."""
        from graft_3d.splat import nodes as N

        # When growth starts and ends, the centres' last learning rate against the first, the cameras' first refined step and last rate.
        base, polish = (500, 2400, 0.01, 500, 0.1), (200, 2400, 0.01, None, None)
        trainings = {"h3-image-to-splat": {"n_train": base}, "h3-splat-polish": {"n_finetune": polish},
                     "h3-image-to-splat-one-click": {"n_train": base, "n_finetune": polish}}
        self.assertEqual(set(trainings), set(TEMPLATES))
        for name, nodes in trainings.items():
            doc = json.loads((REPO / "assets" / "templates" / f"{name}.graft").read_text(encoding="utf-8"))
            defaults = {bind: i["default"] for i in doc["interface"]["inputs"] for bind in i["bind"] if "default" in i}
            for nid, want in nodes.items():
                with self.subTest(name, node=nid):
                    node = doc["nodes"][nid]
                    self.assertEqual((node["inputs"]["steps"]["value"], defaults[f"{nid}:steps"]), (3000, 3000))
                    self.assertIn("3,000 steps", node["title"])
                    run = N.train_splat if nid == "n_train" else N.finetune_splat
                    links = {"cameras": None, "frames": None, **({} if nid == "n_train" else {"splat": mock.Mock(count=1)})}
                    with mock.patch.object(N, "_training", side_effect=lambda ctx, cams, frames, mattes, s, init: s):
                        settings = run(None, **links, **{k: v["value"] for k, v in node["inputs"].items() if "value" in v})
                    self.assertEqual((settings.steps, settings.sh_degree), (3000, 1))
                    got = self.schedule(settings, fine_tune=nid == "n_finetune")
                    self.assertEqual(got[:2] + got[3:4], want[:2] + want[3:4])
                    self.assertAlmostEqual(got[2], want[2], places=6)
                    self.assertEqual(got[4] is None, want[4] is None)
                    if want[4] is not None:
                        self.assertAlmostEqual(got[4], want[4], places=6)

    def schedule(self, settings, fine_tune):
        """What a run with these settings sets up before its first step."""
        from graft_3d.splat import train as T
        from graft_3d.splat.value import Splat
        from graft_core.toolkit.cameras import Cameras

        class Ready(Exception):
            pass

        def log(message):
            if message.startswith("training "):
                raise Ready

        gen = torch.Generator().manual_seed(0)
        points = torch.randn(60, 3, generator=gen)
        view = torch.eye(4).repeat(13, 1, 1)
        view[:, 2, 3] = 3 + torch.arange(13) * 0.1
        cams = Cameras(view, torch.eye(3).repeat(13, 1, 1), 8, 8, points=points, colors=torch.full((60, 3), 0.5))
        quats = torch.tensor([[1.0, 0, 0, 0]]).repeat(60, 1)
        splat = Splat(points, torch.full((60, 3), -3.0), quats, torch.zeros(60), torch.zeros(60, 3), None, axes="opencv")
        decays = mock.Mock(wraps=torch.optim.lr_scheduler.ExponentialLR)
        with mock.patch.object(torch.optim.lr_scheduler, "ExponentialLR", decays), mock.patch.object(T, "MCMC", wraps=T.MCMC) as growth:
            with self.assertRaises(Ready):
                T.train(range(13), cams, settings, device=torch.device("cpu"), init=splat if fine_tune else None, log=log)
        gammas = [c.kwargs["gamma"] for c in decays.call_args_list]
        grow = growth.call_args.kwargs
        pose = (settings.pose_start, gammas[1] ** (settings.steps - settings.pose_start)) if settings.pose_refine else (None, None)
        self.assertEqual(len(gammas), 2 if settings.pose_refine else 1)
        return grow["refine_start_iter"], grow["refine_stop_iter"], gammas[0] ** settings.steps, *pose


if __name__ == "__main__":
    unittest.main()
