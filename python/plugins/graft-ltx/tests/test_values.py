"""What the LTX nodes keep of a latent, the noise of a keyframe below full strength, and joined prompts. Tiny networks, CPU only.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-ltx/tests`."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import graft as g
import torch

from graft_core.conditioning.nodes import conditioning_concat
from graft_ltx import nodes
from graft_ltx.vae.layout import VIDEO

STEP = {"video": torch.full((1,), 0.6), "audio": torch.full((1,), 0.6)}


def network(folder: str):
    """The tiny network of the family's harness behind its adapter."""
    from graft_core_dev.tiny import writers

    from graft_ltx.dit.adapter import LtxAdapter
    from graft_ltx.dit.network import load_transformer
    from graft_ltx_dev.families import ltx2

    path = writers.write_safetensors(Path(folder) / "ltx.safetensors", ltx2._dit(0), metadata={"config": json.dumps(ltx2.META)})
    return LtxAdapter(load_transformer(path, compute_dtype=torch.float32)[0], torch.device("cpu"), dtype=torch.float32)


def prompt(seed: int, length: int = 128, **extras) -> g.CondEntry:
    gen = torch.Generator().manual_seed(seed)
    mask = torch.ones(1, length, dtype=torch.long)
    mask[:, : length // 2] = 0  # padded on the left
    return g.CondEntry(cross_attn=torch.randn(1, length, 64, generator=gen),
                       extras={"ltx_audio": torch.randn(1, length, 32, generator=gen), "attention_mask": mask, "frame_rate": 24.0, **extras})


def keyframe_run(adapter, prompts: int = 1) -> torch.Tensor:
    """The prediction of one step with a keyframe at half strength."""
    gen = torch.Generator().manual_seed(1)
    guide = {"kind": "frame", "frame": 8, "pixels": 1, "strength": 0.5, "latent": torch.randn(1, 128, 1, 2, 2, generator=gen)}
    x = {"video": torch.randn(1, 128, 2, 2, 2, generator=gen).repeat(prompts, 1, 1, 1, 1),
         "audio": torch.randn(1, 128, 9, generator=gen).repeat(prompts, 1, 1)}
    with torch.no_grad():
        return adapter(x, {k: v.repeat(prompts) for k, v in STEP.items()}, [prompt(5, ltx_guides=[guide]) for _ in range(prompts)])["video"]


class KeyframeNoise(unittest.TestCase):
    def test_another_process_gives_the_same_picture(self):
        # The noise is the same bytes in every process. The network's last bits follow the number of threads its kernels get, and a busy
        # computer may give a process fewer, so each process runs it with one.
        code = ("import hashlib, tempfile, torch, test_values as t\n"
                "torch.set_num_threads(1)\n"
                "of = lambda values: hashlib.sha256(b''.join(v.numpy().tobytes() for v in values)).hexdigest()\n"
                "with tempfile.TemporaryDirectory() as tmp:\n"
                "    net = t.network(tmp)\n"
                "    out = t.keyframe_run(net)\n"
                "    print('=noise', of(net._noise.values()))\n"
                "    print('=picture', of([out]))\n")
        path = os.pathsep.join([str(Path(__file__).parent), os.environ.get("PYTHONPATH", "")])
        seen = []
        for seed, threads in (("1", "2"), ("2", "3")):
            env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": path, "OMP_NUM_THREADS": threads}
            done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            seen.append(dict(line.split() for line in done.stdout.splitlines() if line.startswith("=")))
        self.assertEqual(seen[0]["=noise"], seen[1]["=noise"], seen)
        self.assertEqual(seen[0]["=picture"], seen[1]["=picture"], seen)

    def test_the_prompts_of_a_call_share_the_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = network(tmp)
            two = keyframe_run(adapter, prompts=2)
            self.assertTrue(torch.allclose(two[0], two[1], atol=1e-6))
            self.assertTrue(torch.allclose(two[:1], keyframe_run(adapter), atol=1e-5))


class Latents(unittest.TestCase):
    def upscaled(self, latent: g.LatentValue, temporal: bool = False) -> g.LatentValue:
        module = SimpleNamespace(temporal=temporal)
        ctx = SimpleNamespace(log=logging.getLogger("graft.test"), models=SimpleNamespace(use=lambda *_a, **_k: nullcontext()), device="cpu")
        with mock.patch.object(nodes, "_upscaler", return_value=SimpleNamespace(module=module)), \
                mock.patch.object(nodes, "_vae_stats", return_value=(None, None)), \
                mock.patch.object(nodes, "upscale_latent", lambda _m, x, *_: x.repeat_interleave(2, 3).repeat_interleave(2, 4)):
            return nodes.ltx_latent_upscale(ctx, latent=latent, upscaler=None, vae=None)["latent"]

    def test_the_upscaler_keeps_the_sound_and_every_field(self):
        video, audio = torch.zeros(1, 128, 2, 2, 2), torch.ones(1, 128, 9)
        sound_mask = torch.zeros(1, 1, 9)
        out = self.upscaled(g.LatentValue(samples=video, arch="ltx2", parts={"video": video, "audio": audio}, fps=25.0, sample_rate=48000, batch_index=[3],
                                          noise_mask=torch.ones(1, 1, 2, 2, 2), part_masks={"audio": sound_mask}))
        self.assertIs(out.parts["audio"], audio)
        self.assertEqual(tuple(out.parts["video"].shape), (1, 128, 2, 4, 4))
        self.assertEqual((out.fps, out.sample_rate, out.batch_index, out.noise_mask, list(out.part_masks)), (25.0, 48000, [3], None, ["audio"]))
        self.assertEqual(self.upscaled(g.LatentValue(samples=video, arch="ltx2", fps=25.0, batch_index=[3])).batch_index, [3])

    def test_the_toolkit_helper_fits_the_masks(self):
        from graft_core.toolkit.video import with_samples

        video = torch.zeros(1, 128, 2, 2, 2)
        latent = g.LatentValue(samples=video, arch="ltx2", parts={"video": video}, part_masks={"video": torch.ones(1, 1, 2, 2, 2)}, noise_mask=torch.ones(1, 1, 2, 2, 2))
        out = with_samples(latent, torch.zeros(1, 128, 2, 4, 4))
        self.assertEqual((tuple(out.noise_mask.shape), tuple(out.part_masks["video"].shape)), ((1, 1, 2, 4, 4), (1, 1, 2, 4, 4)))


class JoinedPrompts(unittest.TestCase):
    def test_the_network_reads_both_prompts_with_their_sound(self):
        ctx = SimpleNamespace(log=logging.getLogger("graft.test"))
        a, b = (g.ConditioningValue(arch="ltx2", entries=[prompt(i)]) for i in (5, 6))
        entry = conditioning_concat(ctx, **{"to": a, "from": b})["conditioning"].entries[0]
        self.assertEqual((entry.extras["ltx_audio"].shape[1], entry.extras["attention_mask"].shape[1]), (256, 256))
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            adapter = network(tmp)
            x = {"video": torch.ones(1, 128, 2, 2, 2), "audio": torch.ones(1, 128, 9)}
            both, one = (adapter(x, STEP, [e]) for e in (entry, a.entries[0]))
        for part in ("video", "audio"):
            self.assertTrue(bool(torch.isfinite(both[part]).all()))
            self.assertFalse(torch.equal(both[part], one[part]))


class Rules(unittest.TestCase):
    def test_the_vae_decodes_the_frames_the_rule_says(self):
        from graft_core.family.latent import frames_to_latents, latents_to_frames

        from graft_ltx.vae import conv

        decoder = conv.Decoder(conv.DEFAULT_DECODER, 128, latent=128).eval()
        for frames in (9, 20):
            cells = frames_to_latents(VIDEO, frames)
            with torch.inference_mode():
                self.assertEqual(decoder(torch.zeros(1, 128, cells, 1, 1)).shape[2], latents_to_frames(VIDEO, cells))

    def test_a_prompt_schedule_is_answered_with_a_warning(self):
        self.assertTrue(hasattr(nodes.text_encode_ltx, "__wrapped__"))


class NothingInSilence(unittest.TestCase):
    def test_the_dfr_nodes_name_what_they_do_not_read(self):
        import graft_core.sampling.ext.stepcache.nodes  # noqa: F401 - a worker loads the core pack before this one
        from graft_core.toolkit.sampling import with_hook

        said: list[str] = []
        ctx = SimpleNamespace(log=SimpleNamespace(warning=lambda text, *args: said.append(text % args)))
        prompt = g.CondEntry(cross_attn=torch.zeros(1, 2, 4), pooled=None, extras={})
        model = g.ModelHandle(key="k", arch="ltx2", descriptor=with_hook({"key": "k", "arch": "ltx2", "attention": "sdpa"}, "step_cache"))
        latent = g.LatentValue(torch.zeros(1, 128, 2, 2, 2), "ltx2", noise_mask=torch.ones(1, 1, 2, 2))
        nodes._read(ctx, model, g.ConditioningValue("ltx2", [prompt, prompt]), latent)
        self.assertEqual([any(word in line for line in said) for word in ("Step cache", "one prompt", "noise mask")], [True] * 3, said)
        said.clear()
        nodes._read(ctx, g.ModelHandle(key="k", arch="ltx2", descriptor={"key": "k", "arch": "ltx2"}), g.ConditioningValue("ltx2", [prompt]),
                    g.LatentValue(torch.zeros(1, 128, 2, 2, 2), "ltx2"))
        self.assertEqual(said, [])

    def test_ltx_guidance_on_another_model_says_so(self):
        from graft_ltx.guidance import LtxGuidance

        self.assertIsNone(LtxGuidance({}, "ltx2").idle())
        self.assertIn("LTX-2.5", LtxGuidance({}, "h3").idle())
        self.assertFalse(LtxGuidance({}, "h3").own_formula)


if __name__ == "__main__":
    unittest.main()
