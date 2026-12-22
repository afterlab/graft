"""SANA-Video 2.5 without weights: the sigmas and updates of both samplers against the release's sampler (`sana25_release.py`), its
guidance rule, the text recipe, the prompt format, the latent sizes and what the loader reads of a file.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-ltx/tests`."""

from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import graft as g
import torch

from graft_core.sampling.joint import parts_of
from graft_core.sampling.samplers import find_sampler
from graft_core.sampling.space import FLOW
from graft_core.sampling.run import Request
from graft_core.sampling.state import PartSigmas, PartState
from graft_core.toolkit.family import find_family

from graft_ltx.sana25 import family as F
from graft_ltx.sana25 import loaders as L
from graft_ltx.sana25 import nodes as N
from graft_ltx.sana25 import prompt as P
from graft_ltx.sana25 import sampler as S
from graft_ltx.sana25 import text as T
from graft_ltx.sana25.network import NetConfig, SanaVideo25

HAVE_DIFFUSERS = importlib.util.find_spec("diffusers") is not None


def release():
    spec = importlib.util.spec_from_file_location("sana25_release", Path(__file__).with_name("sana25_release.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def part_sigmas(variant: str, shapes: dict[str, tuple[int, ...]], steps: int) -> dict[str, torch.Tensor]:
    """The schedules a Sampler gives both parts of a latent of these shapes, as the loader's descriptor sets them."""
    model = g.ModelHandle(descriptor={"sampling": F.sampling_block(variant)}, key="sana", arch=F.ARCH)
    latent = g.LatentValue(samples=torch.zeros(shapes["video"]), arch=F.ARCH, parts={k: torch.zeros(s) for k, s in shapes.items()})
    req = Request(seed=0, steps=steps, cfg=1.0, sampler=F.SAMPLERS[variant], scheduler=F.SCHEDULERS[variant], denoise=1.0)
    return {k: p.sigmas for k, p in parts_of(find_family(F.ARCH), model, latent, req).items()}


SIZES = ((1344, 768, 5), (768, 1344, 10), (1344, 768, 15), (256, 128, 1), (2048, 1152, 15))


@unittest.skipUnless(HAVE_DIFFUSERS, "the release reference imports diffusers' rotary helper")
class SameSigmasAsRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R = release()

    def test_few_step_video_and_audio_sigmas(self):
        R = self.R
        for (w, h, sec) in SIZES:
            shapes = N.latent_shapes(w, h, sec)
            tokens = math.prod(shapes["video"][2:])
            for steps in (8, 4):
                with self.subTest(size=(w, h, sec), steps=steps):
                    got = part_sigmas("fewstep", shapes, steps)
                    cfg = R.FewStepSamplerConfig(steps=steps)
                    k = R.fewstep_video_shift(tokens, cfg)
                    video = torch.tensor(R.FEWSTEP_VIDEO_SIGMAS[steps] + (0.0,), dtype=torch.float64)
                    audio = R.shift_sigma(R.shift_sigma(video, 1.0 / k), cfg.audio_shift)
                    torch.testing.assert_close(got["video"], video.float(), rtol=0, atol=0)
                    torch.testing.assert_close(got["audio"], audio.float(), rtol=0, atol=2e-7)

    def test_base_sigmas(self):
        R = self.R
        for steps in (30, 12):
            with self.subTest(steps=steps):
                got = part_sigmas("base", N.latent_shapes(1344, 768, 5), steps)
                clock = torch.linspace(1, 0, steps + 1)
                cfg = R.AVSamplerConfig(steps=steps)
                torch.testing.assert_close(got["video"], R.shift_sigma(clock, cfg.video_shift), rtol=0, atol=2e-7)
                torch.testing.assert_close(got["audio"], R.shift_sigma(clock, cfg.audio_shift), rtol=0, atol=2e-7)


class Replay:
    """The release's step noise (one generator, video then audio each step) as Graft's `noise.ancestral()`."""

    def __init__(self, shapes: dict[str, tuple[int, ...]], seed: int):
        self.gen = torch.Generator().manual_seed(seed + 7919)
        self.shapes = shapes

    def ancestral(self) -> PartState:
        return PartState({k: torch.randn(self.shapes[k], generator=self.gen, dtype=torch.float32) for k in ("video", "audio")})


def toy_model(fewstep: bool):
    """A velocity of both parts that depends on the input, its sigma and the text (cond vs empty), batch-first as the release's."""
    def model(video, audio, sv, sa, text, mask, fps, target_video_sigma=None, target_audio_sigma=None):
        if fewstep != (target_video_sigma is not None):
            raise AssertionError("target sigmas")
        t = float(text.float().mean())
        v = torch.tanh(video * (1.0 + sv.view(-1, 1, 1, 1, 1))) + 0.3 * t - 0.2 * video
        a = torch.sin(audio * (0.5 + sa.view(-1, 1, 1))) - 0.1 * t
        return v.float(), a.float()
    return model


@unittest.skipUnless(HAVE_DIFFUSERS, "the release reference imports diffusers' rotary helper")
class SameUpdatesAsRelease(unittest.TestCase):
    """The latents both samplers end at, on a toy model with the release's noise draws."""

    @classmethod
    def setUpClass(cls):
        cls.R = release()

    def graft_denoise(self, model, text, null, sigmas_ms, guidance=None):
        """Graft's denoise for a joint latent: x0 = x - sigma v of each part (the token layout of the audio as the adapter makes it), the
        unconditional pass only while the base model's CFG runs (the family's cfg truncation), mixed by the guidance hook."""
        fps = torch.full((1,), 24.0)

        def call(x, s, txt):
            zero = torch.zeros(1)
            extra = {"target_video_sigma": zero, "target_audio_sigma": zero} if guidance is None else {}
            v, a = model(x["video"], x["audio"].transpose(1, 2), s["video"].reshape(1), s["audio"].reshape(1), txt, None, fps, **extra)
            return PartState({"video": x["video"] - s["video"] * v, "audio": x["audio"] - s["audio"] * a.transpose(1, 2)})

        def denoise(x, s):
            cond = call(x, s, text)
            if guidance is None:
                return cond
            uncond = None if float(s["video"]) < F.CFG_FROM else call(x, s, null)
            return guidance.mix(NS(x=x, sigma=s, cfg=F.BASE_CFG, cond=cond, uncond=uncond))

        return denoise

    def start(self, seed: int = 42):
        shapes = {"video": (1, 128, 2, 2, 3), "audio": (1, 64, 40)}
        video, audio = self.R.initial_noise(shapes["video"], (1, 40, 64), seed, "cpu")
        return shapes, video, audio

    def test_few_step(self):
        R = self.R
        shapes, video, audio = self.start()
        text = torch.full((1, 3, 8), 0.5)
        for steps in (8, 4):
            with self.subTest(steps=steps):
                want_v, want_a = R.sample_av_fewstep(toy_model(True), video.clone(), audio.clone(), text, None, 24, R.FewStepSamplerConfig(steps=steps), 42)
                sig = part_sigmas("fewstep", shapes, steps)
                x = PartState({"video": video.clone(), "audio": audio.clone().transpose(1, 2)})
                noise = Replay({"video": shapes["video"], "audio": (1, 40, 64)}, 42)
                out = find_sampler("lcm")(self.graft_denoise(toy_model(True), text, None, None), x, PartSigmas(sig),
                                          noise=NS(ancestral=lambda: noise.ancestral().map(lambda t: t if t.ndim == 5 else t.transpose(1, 2))),
                                          space=FLOW)
                torch.testing.assert_close(out["video"], want_v, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(out["audio"].transpose(1, 2), want_a, rtol=1e-5, atol=1e-5)

    def test_base(self):
        R = self.R
        shapes, video, audio = self.start(7)
        text, null = torch.full((1, 3, 8), 0.5), torch.full((1, 3, 8), -0.25)
        steps = 30
        mask = torch.ones(1, 3, dtype=torch.bool)
        want_v, want_a = R.sample_av(toy_model(False), video.clone(), audio.clone(), text, mask, null, mask, 24, R.AVSamplerConfig(steps=steps), 7)
        sig = part_sigmas("base", shapes, steps)
        x = PartState({"video": video.clone(), "audio": audio.clone().transpose(1, 2)})
        noise = Replay({"video": shapes["video"], "audio": (1, 40, 64)}, 7)
        guidance = S.SanaGuidance({}, F.ARCH)
        out = find_sampler(F.SAMPLERS["base"])(self.graft_denoise(toy_model(False), text, null, None, guidance), x, PartSigmas(sig),
                                                noise=NS(ancestral=lambda: noise.ancestral().map(lambda t: t if t.ndim == 5 else t.transpose(1, 2))),
                                                space=FLOW)
        torch.testing.assert_close(out["video"], want_v, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(out["audio"].transpose(1, 2), want_a, rtol=1e-4, atol=1e-4)


class Guidance(unittest.TestCase):
    def test_the_scales_by_sigma(self):
        p = S.DEFAULTS
        self.assertEqual([S.video_scale(6.0, s, p) for s in (1.0, 0.9, 0.85, 0.5, 0.49)], [3.0, 3.0, 6.0, 6.0, 1.0])
        self.assertEqual([S.audio_scale(s, p) for s in (1.0, 0.3, 0.29)], [7.0, 7.0, 1.0])

    def test_audio_guidance_has_ended_where_the_unconditional_pass_stops(self):
        """cfg_truncation stops the unconditional pass below video sigma 0.5; the release's audio CFG (sigma >= 0.3) is over by then."""
        sig = part_sigmas("base", N.latent_shapes(1344, 768, 5), 30)
        for sv, sa in zip(sig["video"].tolist(), sig["audio"].tolist()):
            if 0 < sv < F.CFG_FROM:
                self.assertLess(sa, 0.3)

    def test_other_families_keep_their_formula(self):
        self.assertIsNone(S.SanaGuidance({}, "ltx2").mix(NS(cond=PartState({"video": torch.zeros(1)}), uncond=None)))


class Text(unittest.TestCase):
    def test_the_recipe(self):
        self.assertEqual(T.RECIPE.taps.layers, (6, 12, 18, 24, 30, 36))
        self.assertEqual(T.RECIPE.taps.combine, "concat")
        self.assertFalse(T.RECIPE.taps.prenorm_last)
        self.assertEqual(T.RECIPE.drop_prefix, "system")
        rendered = T.RECIPE.render("a cat", None, None)
        self.assertEqual(rendered.text, T.TEMPLATE.format("a cat"))
        self.assertEqual(rendered.extras["prefix"], T.TEMPLATE.split("{}")[0])

    def test_the_family_reads_sanas_qwen3_vl_4b(self):
        slot = find_family(F.ARCH).text[0]
        self.assertEqual((slot.runtime, slot.subtype, slot.options["recipe"]), ("decoder_llm", "qwen3vl_4b", T.RECIPE_ID))


class Prompt(unittest.TestCase):
    def test_plain_text_becomes_the_description(self):
        self.assertEqual(P.format_prompt("a dog runs"), "integrated_multimodal_description: a dog runs")
        self.assertEqual(P.format_prompt(""), "")

    def test_sections_are_parsed_and_joined_as_released(self):
        text = "integrated_multimodal_description: A. overall_soundscape: B non_diegetic_music: N/A"
        self.assertEqual(P.parse(text), {P.FIELDS[0]: "A.", P.FIELDS[1]: "B", P.FIELDS[2]: "N/A"})
        self.assertEqual(P.format_prompt(text), "integrated_multimodal_description: A.\n\noverall_soundscape: B\n\nnon_diegetic_music: N/A")

    def test_compose_writes_shots_speakers_and_lines(self):
        text = P.compose(["Live-action, a chef tastes a sauce.", "A medium close-up of a sous chef."],
                         speakers=["the head chef with a deep voice", "the young woman with a quick voice"],
                         lines=[[P.Line(1, "Almost there.")], [P.Line(2, "Got it, chef.")]], cut_times=[5.0], soundscape="Pans sizzle.")
        self.assertEqual(text, "integrated_multimodal_description: [Shot 1] Live-action, a chef tastes a sauce. the head chef with a deep voice (S1) "
                               "says: <d>[English] Almost there.</d> [Shot 2] At 00:05.000, the camera cuts to a medium close-up of a sous chef. "
                               "the young woman with a quick voice (S2) says: <d>[English] Got it, chef.</d> " + P.NO_SUBTITLES +
                               "\n\noverall_soundscape: Pans sizzle.\n\nnon_diegetic_music: N/A")

    def test_the_prompt_node_reads_its_lines(self):
        out = N.sana_video_prompt(None, shots="A man waves.\n\nA woman smiles.", speakers="a man with a calm voice\na woman",
                                  lines="S1: Hello.\n2 S2 (French): Bonjour.", soundscape="", music="Soft piano.", seconds=10)["text"]
        self.assertIn("(S1) says: <d>[English] Hello.</d>", out)
        self.assertIn("[Shot 2] At 00:05.000, the camera cuts to", out)
        self.assertIn("<d>[French] Bonjour.</d>", out)
        self.assertTrue(out.endswith("non_diegetic_music: Soft piano."))
        with self.assertRaisesRegex(g.UserError, "S<n>"):
            N.sana_video_prompt(None, shots="A.", speakers="x", lines="hello", soundscape="", music="", seconds=5)

    def test_write_prompt_refuses_without_a_model(self):
        with self.assertRaisesRegex(g.UserError, "instruct model"):
            N.write_sana_video_prompt(None, idea="a violinist in the rain", seconds=5)

    def test_the_rewriter_answer_falls_back_to_the_idea(self):
        self.assertEqual(P.read_answer("no sections here", "a cat"), "integrated_multimodal_description: a cat")


class Latent(unittest.TestCase):
    def test_the_releases_shapes(self):
        self.assertEqual(N.latent_shapes(1344, 768, 5), {"video": (1, 128, 16, 24, 42), "audio": (1, 64, 200)})
        self.assertEqual(N.latent_shapes(768, 1344, 10)["video"], (1, 128, 31, 42, 24))
        self.assertEqual(N.latent_shapes(1344, 768, 15)["audio"], (1, 64, 600))

    def test_sides_are_multiples_of_32(self):
        with self.assertRaisesRegex(g.UserError, "multiples of 32"):
            N.latent_shapes(1340, 768, 5)


def tiny_header(fewstep: bool, prefix: str = "") -> dict:
    cfg = NetConfig(depth=4, hidden_size=64, num_heads=4, in_channels=128, linear_head_dim=16, softmax_head_dim=32, text_channels=48,
                    text_group_channels=16, attn_res_block_size=2, fewstep=fewstep)
    from graft_ltx.sana25.audio import AudioConfig

    cfg = NetConfig(**{**cfg.__dict__, "audio": AudioConfig(latent_channels=64, hidden_size=32, depth=4, num_heads=4, video_hidden_size=64, text_channels=48)})
    with torch.device("meta"):
        model = SanaVideo25(cfg)
    return {prefix + k: NS(dtype="BF16", shape=tuple(v.shape)) for k, v in model.state_dict().items()}


class Files(unittest.TestCase):
    def test_base_and_few_step_are_told_by_the_tensors(self):
        self.assertEqual(L.detect(tiny_header(True), {}, "x.safetensors").variant, "fewstep")
        self.assertEqual(L.detect(tiny_header(False), {}, "x.safetensors").variant, "base")

    def test_metadata_and_name_are_checked_against_them(self):
        meta = {"base_checkpoint": "checkpoints/SANA_Video_2.5_fewstep.safetensors"}
        info = L.detect(tiny_header(True), meta, "repack.safetensors")
        self.assertEqual((info.told, info.disagrees), ("metadata", ""))
        info = L.detect(tiny_header(True), {}, "SANA_Video_2.5_fewstep.safetensors")
        self.assertEqual(info.told, "file name")
        info = L.detect(tiny_header(False), {}, "my_fewstep_copy.safetensors")
        self.assertEqual(info.variant, "base")
        self.assertIn("its file name says fewstep", info.disagrees)

    def test_other_layouts_are_refused_with_a_sentence(self):
        with self.assertRaisesRegex(L.NotSanaVideo25, "under 'model.diffusion_model.'"):
            L.detect(tiny_header(True, "model.diffusion_model."), {})
        with self.assertRaisesRegex(L.NotSanaVideo25, "diffusers or SANA-Video 2.0"):
            L.detect({"blocks.0.attn.qkv.weight": NS(dtype="BF16", shape=(3, 1))}, {})
        with self.assertRaisesRegex(L.NotSanaVideo25, "not a SANA-Video 2.5 transformer"):
            L.detect({"encoder.conv_in.weight": NS(dtype="BF16", shape=(3, 1))}, {})

    def test_the_vaes_read_the_ltx_and_h3_files(self):
        from graft_core.toolkit.family import vae_for

        self.assertEqual(vae_for({"vae": F.VIDEO_VAE_ID}).reads, "ltx2.video")
        self.assertEqual(vae_for({"vae": F.AUDIO_VAE_ID}).reads, "h3_audio")
        self.assertEqual(find_family(F.ARCH).vaes, (F.AUDIO_VAE_ID,))

    def test_the_video_decoder_drops_the_closing_frame(self):
        from unittest import mock

        with mock.patch.object(L.ltx_vae, "decode", return_value=torch.zeros(1, 3, 121, 4, 4)):
            self.assertEqual(L._decode_video(None, torch.zeros(1, 128, 16, 1, 1)).shape[2], 120)
        with mock.patch.object(L.ltx_vae, "decode", return_value=torch.zeros(1, 3, 1, 4, 4)):
            self.assertEqual(L._decode_video(None, torch.zeros(1, 128, 1, 1, 1)).shape[2], 1)



class Memory(unittest.TestCase):
    def test_the_activation_estimate_covers_what_a_15_s_clip_used(self):
        from graft_ltx.sana25 import family as F

        latent = (1, 128, 46, 24, 42)  # 1344x768, 15 s: 361 frames in 46 latent frames
        self.assertGreaterEqual(F.SPEC.activation(latent, 1, {}), int(9.6e9))  # the run's peak minus its plan


if __name__ == "__main__":
    unittest.main()
