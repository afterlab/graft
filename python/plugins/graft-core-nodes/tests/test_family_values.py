"""What a node keeps of the value it changes, the frame rule and frame rate of every video family, and what a family does with references,
joined prompts and prompt schedules. Tiny networks, CPU only.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-core-nodes/tests`."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import graft as g
import torch

from graft_core.conditioning import nodes as conditioning
from graft_core.conditioning.prompt import is_scheduled, parse_schedule
from graft_core.families.h3 import nodes as h3_nodes
from graft_core.families.h3_image import nodes as h3_image_nodes
from graft_core.families.wan import nodes as wan_nodes
from graft_core.family import latent as family_latent
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, families, find_family
from graft_core.image import batch
from graft_core.image.info import latent_info
from graft_core.latent import nodes as latents
from graft_core.latent.av import nodes as av
from graft_core.text.schedule import KEY, PromptSchedule, schedulable
from graft_core.video import context as context_windows
from graft_core.video import frames as video_frames
from graft_core.video import nodes as video

LOG = logging.getLogger("graft.test")
LOG.propagate = False
REPO = Path(__file__).resolve().parents[4]
BUILT_IN = [f for f in families() if f.adapter.__module__.startswith("graft_core.")]


def context(**more):
    return SimpleNamespace(log=LOG, check_cancelled=lambda: None, memory_mode="auto", device="cpu", **more)


def joint(frames: int = 39, size: int = 64) -> g.LatentValue:
    made = av.empty_av_latent(context(), arch="h3", width=size, height=size, frames=frames, fps=24.0, seconds=1.0, batch=1)["latent"]
    made.batch_index = [3]
    return made


def clip(value: float = 0.0, batch_size: int = 1, **fields) -> g.LatentValue:
    return g.LatentValue(samples=torch.full((batch_size, 16, 3, 8, 8), value), arch="wan21", **fields)


class LatentTools(unittest.TestCase):
    def assert_sound_kept(self, before: g.LatentValue, after: g.LatentValue):
        self.assertEqual(list(after.parts), ["video", "audio"])
        self.assertIs(after.parts["audio"], before.parts["audio"])
        self.assertIs(after.parts["video"], after.samples)
        self.assertEqual((after.fps, after.sample_rate, after.batch_index), (before.fps, before.sample_rate, before.batch_index))

    def test_resizing_a_joint_latent_keeps_its_sound(self):
        before = joint()
        before.part_masks = {"video": torch.ones(1, 1, 12, 4, 4), "audio": torch.zeros(1, 1, 65)}
        after = latents.latent_upscale(context(), latent=before, method="bilinear", mode="by_factor", factor=2.0, width=0, height=0)["latent"]
        self.assertEqual(tuple(after.samples.shape), (1, 24, 12, 8, 8))
        self.assert_sound_kept(before, after)
        self.assertEqual(tuple(after.part_masks["video"].shape), (1, 1, 12, 8, 8))
        self.assertIs(after.part_masks["audio"], before.part_masks["audio"])

    def test_a_mask_on_a_joint_latent_is_the_pictures(self):
        before = joint()
        before.part_masks = {"video": torch.ones(1, 1, 12, 4, 4)}
        after = latents.set_latent_noise_mask(context(), latent=before, mask=g.MaskValue(torch.zeros(1, 64, 64)))["latent"]
        self.assert_sound_kept(before, after)
        self.assertEqual(float(after.noise_mask.max()), 0.0)
        self.assertEqual(float(after.part_masks["video"].max()), 0.0)

    def test_one_tensor_tools_send_a_joint_latent_to_split(self):
        for run in (lambda: latents.latent_batch(context(), items=[joint(), joint()]),
                    lambda: batch._split(joint()), lambda: batch._join([joint(), joint()])):
            with self.assertRaisesRegex(g.UserError, "Split audio-video latent.*Join audio-video latent"):
                run()

    def test_a_batch_keeps_the_rate_and_the_numbers(self):
        out = latents.latent_batch(context(), items=[clip(fps=16.0, batch_index=[4]), clip(1.0, 2)])["latent"]
        self.assertEqual((out.fps, out.batch_index), (16.0, [4, 0, 1]))
        with self.assertLogs("graft.test", "WARNING"):
            self.assertEqual(latents.latent_batch(context(), items=[clip(fps=16.0), clip(fps=24.0)])["latent"].fps, 16.0)

    def test_a_batch_of_sound_with_one_mask(self):
        sound = [g.LatentValue(samples=torch.zeros(1, 64, 40), arch="h3", sample_rate=32000) for _ in range(2)]
        sound[0].noise_mask = torch.zeros(1, 1, 40)
        out = latents.latent_batch(context(), items=sound)["latent"]
        self.assertEqual((tuple(out.noise_mask.shape), out.sample_rate), ((2, 1, 40), 32000))
        self.assertEqual(out.noise_mask.flatten(1).mean(1).tolist(), [0.0, 1.0])

    def test_a_batch_through_a_list_keeps_every_field(self):
        parts = batch._split(clip(batch_size=2, fps=16.0, batch_index=[7, 9]))
        self.assertEqual([(p.fps, p.batch_index) for p in parts], [(16.0, [7]), (16.0, [9])])
        whole = batch._join(parts)
        self.assertEqual((whole.fps, whole.batch_index, whole.samples.shape[0]), (16.0, [7, 9], 2))


class FrameRules(unittest.TestCase):
    def test_h3_latents_of_both_nodes_have_the_same_sizes(self):
        for frames in range(22, 346, 5):
            own = h3_nodes.empty_minimax_h3_latent(context(), width=64, height=64, frames=frames, batch=1)
            shared = joint(frames)
            self.assertEqual({k: tuple(v.shape) for k, v in shared.parts.items()}, {k: tuple(v.shape) for k, v in own["latent"].parts.items()}, frames)
            self.assertEqual(latent_info(context(), latent=shared)["frames"], own["frames"])

    def test_every_rule_gives_whole_chunks(self):
        for family in families():
            layout = family.layout()
            layout = (layout.parts or {}).get("video", layout)
            if layout.kind != "video":
                continue
            rule = video_frames.rule_of(layout)
            self.assertIsNotNone(rule, family.arch)
            for frames in range(1, 200):
                with self.subTest(family=family.arch, frames=frames):
                    cells = family_latent.frames_to_latents(layout, frames)
                    real = family_latent.latents_to_frames(layout, cells)
                    self.assertEqual((real - rule.b) % rule.a, 0)
                    self.assertEqual((cells - rule.d) % rule.c, 0)
                    self.assertEqual(video_frames.latent_frames(layout, real), cells)
                    self.assertLess(abs(real - frames), max(rule.a, rule.b))

    def test_the_vaes_decode_the_frames_the_rule_says(self):
        from graft_core.components.vae import wan as wan_vae
        from graft_core.families.h3 import video_vae
        from graft_core_dev.families import h3

        wan21 = wan_vae.WanVAE(wan_vae.WanVaeConfig(16, 8, 8, (1, 2, 4, 4), 1, (False, True, True), 3, 3, 3, False, True))
        wan22 = wan_vae.WanVAE(wan_vae.WanVaeConfig(48, 8, 12, (1, 2, 4, 4), 2, (False, True, True), 12, 12, 3, True, True, patch=2))
        for arch, decode, module in (("wan21", wan_vae.decode, wan21), ("wan22", wan_vae.decode, wan22), ("h3", video_vae.decode, h3.modules(0)[0])):
            layout = find_family(arch).layout()
            layout = (layout.parts or {}).get("video", layout)
            for frames in (22, 39):
                with self.subTest(arch=arch, frames=frames), torch.inference_mode():
                    cells = family_latent.frames_to_latents(layout, frames)
                    out = decode(module.eval(), torch.zeros(1, layout.channels, cells, 4, 4))
                    self.assertEqual(out.shape[2], family_latent.latents_to_frames(layout, cells))


class FrameRates(unittest.TestCase):
    def test_every_video_family_says_its_rate(self):
        rates = {f.arch: f.layout().fps for f in families() if f.layout().kind in ("video", "av")}
        self.assertNotIn(None, rates.values(), rates)
        self.assertEqual((rates["wan21"], rates["wan22"], rates["h3"]), (16.0, 24.0, 24.0))

    def decoded(self, latent: g.LatentValue, fps: float = 0.0) -> float:
        from graft_core.components.vae import wan as wan_vae

        module = wan_vae.WanVAE(wan_vae.WanVaeConfig(16, 8, 8, (1, 2, 4, 4), 1, (False, True, True), 3, 3, 3, False, True)).eval()
        models = SimpleNamespace(materialize=lambda _h: SimpleNamespace(module=module), use=lambda *_a, **_k: nullcontext())
        vae = g.ModelHandle(descriptor={"vae": "wan21", "arch": "wan21"}, key="k", arch="wan21")
        with torch.inference_mode():
            return video.vae_decode_video(context(models=models), vae=vae, latent=latent, fps=fps, tiled=False, tile_size=512, overlap=64,
                                          temporal_chunk=0)["video"].fps

    def test_an_empty_latent_plays_at_the_family_s_rate(self):
        latent = latents.empty_latent(context(), arch="wan21", preset="custom", width=32, height=32, batch=1, frames=5)["latent"]
        self.assertEqual(latent.fps, 16.0)
        self.assertEqual(self.decoded(latent), 16.0)
        self.assertEqual(self.decoded(latent, fps=30.0), 30.0)
        latent.fps = None
        self.assertEqual(self.decoded(latent), 16.0)
        latent.fps = 12.0
        self.assertEqual(self.decoded(latent), 12.0)


def words(arch: str, length: int, value: float = 1.0, **extras) -> g.ConditioningValue:
    return g.ConditioningValue(arch=arch, entries=[g.CondEntry(cross_attn=torch.full((1, length, 8), float(value)), extras=extras)])


class References(unittest.TestCase):
    def add(self, arch: str) -> g.ConditioningValue:
        return conditioning.reference_latent(context(), conditioning=words(arch, 4), latent=g.LatentValue(samples=torch.zeros(1, 4, 8, 8), arch=arch))["conditioning"]

    def test_every_built_in_family_says_whether_it_reads_them(self):
        self.assertEqual([f.arch for f in BUILT_IN if f.references is None], [])

    def test_a_family_that_does_not_read_them_says_so(self):
        for family in BUILT_IN:
            with self.subTest(family=family.arch):
                if family.reference_nodes:  # it would misread them: its own nodes say what each picture is
                    with self.assertRaisesRegex(g.UserError, "takes its reference pictures from"):
                        self.add(family.arch)
                elif family.references:
                    self.assertIn("references", self.add(family.arch).entries[0].extras)
                else:  # the run goes on as before, without the picture
                    with self.assertLogs("graft.test", "WARNING") as seen:
                        self.assertNotIn("references", self.add(family.arch).entries[0].extras)
                    self.assertIn("Reference latent did nothing in this run", seen.output[0])

    def test_a_family_that_does_not_say_warns(self):
        family = FamilySpec(arch="silent", title="Silent", latent=LatentLayout(kind="image", channels=4, spatial=8),
                            sampling=lambda _a: SamplingDefaults(kind="flow"), adapter=lambda *_a: None)
        with mock.patch.object(conditioning, "find_family", return_value=family), self.assertLogs("graft.test", "WARNING") as seen:
            self.add("silent")
        self.assertIn("Silent does not say", seen.output[0])


class JoinedPrompts(unittest.TestCase):
    def join(self, arch: str, a: dict, b: dict) -> g.CondEntry:
        return conditioning.conditioning_concat(context(), **{"to": words(arch, 3, **a), "from": words(arch, 2, **b)})["conditioning"].entries[0]

    def test_tags_grow_with_the_tokens(self):
        entry = self.join("h3_image", {"token_tags": torch.tensor([0, 1, 1])}, {})
        self.assertEqual(entry.cross_attn.shape[1], 5)
        self.assertEqual(entry.extras["token_tags"].tolist(), [0, 1, 1, 1, 1])
        self.assertEqual(self.join("h3_image", {}, {"token_tags": torch.tensor([0, 1])}).extras["token_tags"].tolist(), [1, 1, 1, 0, 1])

    def test_masks_grow_with_the_tokens(self):
        mask = {"attention_mask": torch.tensor([[0, 1, 1]])}
        self.assertEqual(self.join("zimage", mask, {}).extras["attention_mask"].tolist(), [[0, 1, 1, 1, 1]])
        self.assertEqual(self.join("zimage", mask, {"attention_mask": torch.tensor([[1, 0]])}).extras["attention_mask"].tolist(), [[0, 1, 1, 1, 0]])

    def test_the_slots_of_the_second_prompt_count(self):
        slots = self.join("qwen_image21", {}, {"qwen_image21.slots": torch.tensor([True, False])}).extras["qwen_image21.slots"]
        self.assertEqual((slots.dtype, slots.tolist()), (torch.bool, [False, False, False, True, False]))

    def test_what_is_not_per_token_stays(self):
        self.assertEqual(self.join("sdxl", {"time_ids": torch.ones(1, 6)}, {"time_ids": torch.zeros(1, 6)}).extras["time_ids"].tolist(), [[1.0] * 6])


class ContextWindows(unittest.TestCase):
    def test_a_picture_model_says_why_they_do_nothing(self):
        info = lambda shape: SimpleNamespace(arch="sdxl", latent_shape=shape, ctx=context())  # noqa: E731
        self.assertIn("this model makes no clip", context_windows._factory(info((1, 4, 8, 8)), {}).idle())
        windows = context_windows._factory(info((1, 16, 41, 8, 8)), {})
        self.assertIn("no longer than one window", windows.idle())  # nothing cut yet
        windows.model_call(lambda x, *_: x, torch.zeros(1, 16, 41, 8, 8), torch.zeros(1), None, [], {})
        self.assertIsNone(windows.idle())


class Schedules(unittest.TestCase):
    def test_time_codes_and_json_are_text(self):
        for text in ("[00:05] a fox", "[00:00-00:02] a fox", "[0:05 - 0:08.5] x", "[01:02:03] x", '[{"box": "1|2", "n":3}]'):
            self.assertEqual((is_scheduled(parse_schedule(text)), "".join(parse_schedule(text))), (False, text))
        for text in ("[fox:cat:5]", "[fox:cat:0.5]", "[fox:3]", "[fox::4]", "[a|b]"):
            self.assertTrue(is_scheduled(parse_schedule(text)), text)

    def encoded(self, text: str, **options) -> list[str]:
        seen = []

        @schedulable("text", **options)
        def encode(ctx, *, text):
            seen.append(text)
            return {"conditioning": words("h3", len(text))}

        encode(context(), text=text)
        return seen

    def test_a_sampler_that_cannot_switch_warns_and_reads_the_text(self):
        with self.assertLogs("graft.test", "WARNING") as seen:
            self.assertEqual(self.encoded("a [fox:cat:0.5]", switches=False), ["a [fox:cat:0.5]"])
        self.assertIn("cannot change its prompt", seen.output[0])
        with self.assertNoLogs("graft.test", "WARNING"):
            self.encoded("[00:05] a [quiet] fox", switches=False)

    def test_an_encoder_that_reads_the_text_as_written_gets_no_backslashes(self):
        self.assertEqual(self.encoded(r"a \[fox:cat:5\]", literal=True), ["a [fox:cat:5]"])
        self.assertEqual(self.encoded(r"C:\[new] [fox|\[cat\]]", literal=True), ["C:[new] fox", "C:[new] [cat]"])
        self.assertEqual(self.encoded(r"C:\[new]", literal=True), [r"C:\[new]"])

    def test_every_family_encodes_schedules_or_says_so(self):
        wrapped = [wan_nodes.text_encode_wan, h3_image_nodes.text_encode_minimax_h3_image, h3_image_nodes.text_encode_minimax_h3_image_edit,
                   h3_nodes.text_encode_minimax_h3, h3_nodes.text_encode_minimax_h3_keyframes, h3_nodes.text_encode_minimax_h3_references]
        self.assertEqual([f.__name__ for f in wrapped if not hasattr(f, "__wrapped__")], [])

    def test_what_only_the_first_prompt_has_does_not_stay(self):
        @schedulable("text")
        def encode(ctx, *, text):
            return {"conditioning": words("wan21", 4, value=len(text), **({"glyph": torch.ones(1, 2, 4)} if "fox" in text else {}))}

        row = encode(context(), text="[fox:a cat:1]")["conditioning"].entries[0]
        run = PromptSchedule(SimpleNamespace(device="cpu", sigmas=torch.tensor([1.0, 0.5, 0.0]), ctx=context()), [row])
        self.assertIs(run.variant(row, 1, 2), row)
        second = run.variant(row, 2, 2)
        self.assertNotIn("glyph", second.extras)
        self.assertEqual(float(second.cross_attn.mean()), 5.0)

    def test_extras_made_anew_at_every_step_do_not_take_another_prompt_s_place(self):
        run = PromptSchedule(SimpleNamespace(device="cpu", sigmas=torch.tensor([1.0, 0.5, 0.0]), ctx=context()), [])
        for step in range(50):
            value = float(step)
            row = g.CondEntry(cross_attn=torch.zeros(1, 4, 8), extras={KEY: {"texts": {"text": "[a:b:0]"}, "variants": [{"text": "a"}, {"text": "b"}], "shape": [4, 8]},
                                                                       f"{KEY}.1.cross_attn": torch.full((1, 4, 8), value)})
            self.assertEqual(float(run.variant(row, 1, 2).cross_attn.mean()), value)


SWITCH = """
import sys, tempfile
from pathlib import Path

import torch

from graft_core_dev.families import wan
from graft_core_dev.tiny import chain

repo = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as tmp:
    files = wan.write(Path(tmp) / "wan", 0, repo)
    host = chain.host_for(repo / wan.PLUGIN)
    steps = [s for s in wan.chains(files)["t2v"] if s["id"] != "decode"]

    def sampled(text):
        plan = [{**s, "inputs": {**s["inputs"], "text": text}} if s["id"] == "cond" else s for s in steps]
        return chain.run(host, plan).outputs["sample.latent"].value.samples

    fox, cat, both = sampled("a red fox"), sampled("a red cat"), sampled("a red [fox:cat:2]")
    assert not torch.equal(fox, cat), "the prompt does nothing"
    assert not torch.equal(both, fox) and not torch.equal(both, cat), "the prompt does not switch"
    assert torch.equal(sampled("a red [fox:cat:0]"), cat) and torch.equal(sampled("a red [fox:cat:4]"), fox), "the switch is at the wrong step"
"""


class WanSchedule(unittest.TestCase):
    def test_the_prompt_switches_at_its_step(self):
        """A tiny Wan network sampled through the worker's code path (in a process of its own: the worker imports the pack in its order)."""
        done = subprocess.run([sys.executable, "-c", SWITCH, str(REPO)], capture_output=True, text=True, env=os.environ)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
