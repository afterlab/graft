"""One sampling path for single and joint latents: settings that used to be lost, dropped or crash."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import graft as g

from graft_core.components import attention
from graft_core.families.wan.humo.guidance import HuMoGuidance
from graft_core.families.wan.infinitetalk.guidance import TalkGuidance
from graft_core.sampling import settings
from graft_core.sampling.run import with_call
from graft_core_dev import settings_matrix as matrix
from graft_core_dev.own_process import own_process

PAG, APG = ("PerturbedAttentionGuidance", dict(scale=3.0)), ("AdaptiveProjectedGuidance", matrix.MODEL["AdaptiveProjectedGuidance"])


class JointLatents(unittest.TestCase):
    """MiniMax H3 (two sigma schedules) and LTX-2.5 (one)."""

    def test_settings_act_on_a_joint_latent(self):
        acts = {"h3": ("VariationSeed", "SetFlowShift", "PerturbedAttentionGuidance", "SkipLayerGuidance", "DetailDaemon", "StepCache"),
                "ltx2": ("VariationSeed", "PerturbedAttentionGuidance", "SkipLayerGuidance", "DetailDaemon", "AdaptiveProjectedGuidance", "CFGZeroStar",
                         "FreSca", "TangentialDampingCFG", "MahiroGuidance")}
        for arch, nodes in acts.items():
            with matrix.case(arch) as case:
                base = case.sample(id="base")
                for node in nodes:
                    with self.subTest(family=arch, node=node):
                        self.assertNotEqual(case.on_model(node, **matrix.MODEL[node]), base)

    def test_the_attention_backend_and_compiled_blocks_are_in_force(self):
        from graft_core.sampling.ext.compile import regional

        with matrix.case("h3") as case, mock.patch.object(attention, "using", wraps=attention.using) as used, \
                mock.patch.object(regional, "using", wraps=regional.using) as compiled:
            case.on_model("ModelAttention", backend="sdpa")
            self.assertEqual([c.args[0] for c in used.call_args_list], ["sdpa"])
            case.on_model("CompileModel", mode="blocks")
            self.assertEqual(compiled.call_args_list[-1].args[1].get("compile", {}).get("mode"), "blocks")

    def test_a_backend_that_is_not_installed_is_named(self):
        with matrix.case("sd15") as case, matrix.warnings() as told, mock.patch.object(attention, "_installed", lambda: (False, False, False)):
            plain = case.sample()
            self.assertEqual(case.on_model("ModelAttention", backend="sage"), plain)
            self.assertTrue(any(t.startswith("Model attention did nothing") for t in told), told)

    def test_a_distilled_model_runs_one_pass_and_says_so(self):
        for arch in ("h3", "h3_image"):
            with self.subTest(family=arch), matrix.case(arch) as case, matrix.warnings() as told:
                plain = case.sample(negative=None, cfg=1.0)
                told.clear()
                self.assertEqual(case.sample(cfg=6.0), plain)
                self.assertEqual(len([t for t in told if t.startswith("CFG 6 and the negative prompt did nothing")]), 1, told)

    def test_a_second_model_is_named_not_refused(self):
        for arch in ("h3", "zimage"):
            with self.subTest(family=arch), matrix.case(arch) as case, matrix.warnings() as told:
                plain = case.sample()
                self.assertEqual(case.sample(model_2=case.inputs["model"], cfg_2=9.0), plain)
                self.assertTrue(any("second expert did nothing" in t for t in told), told)


class NoFalseAlarm(unittest.TestCase):
    """A family's own guidance that is the plain CFG for these values is not called idle."""

    def test_infinitetalk_with_both_scales_equal(self):
        step = SimpleNamespace(cfg=4.0, cond=1.0, uncond=0.0, positive=[g.CondEntry(None, None, {"wan_talk_cfg": {"audio_cfg": 4.0}})])
        for used, said in ((False, None), (True, "")):
            talk = TalkGuidance(SimpleNamespace(device="cpu"))
            if used:
                self.assertIsNone(talk.mix(step))
            self.assertEqual(talk.idle(), said)

    def test_humo_with_text_alone(self):
        info = SimpleNamespace(network=None)
        self.assertEqual([HuMoGuidance(info, p).idle() for p in ({}, {"image": True}, {"audio": True})], ["", None, None])

    def test_the_ledger_keeps_quiet(self):
        said = []
        for idle in ("", "a reason"):
            ledger = settings.Ledger(SimpleNamespace(log=SimpleNamespace(warning=lambda text, *a: said.append(text % a))))
            ledger.add(SimpleNamespace(mix=lambda step: None, idle=lambda idle=idle: idle), "X")
            ledger.report(None)
        self.assertEqual(len(said), 1, said)
        self.assertIn("a reason", said[0])


class CfgFormulas(unittest.TestCase):
    def both(self, case: matrix.Case, *nodes: tuple[str, dict], **inputs) -> str:
        source = case.inputs["model"]
        for i, (node, values) in enumerate(nodes):
            case.step(f"on{i}", node, model=source, **values)
            source = {"$from": f"on{i}.model"}
        return case.sample(model=source, **inputs)

    def test_rescale_and_added_guidance_stay_with_another_formula(self):
        with matrix.case("wan21") as case:
            alone = self.both(case, APG)
            self.assertNotEqual(self.both(case, APG, cfg_rescale=0.7), alone)
            self.assertNotEqual(self.both(case, PAG, APG), alone)
            self.assertEqual(self.both(case, PAG, APG), self.both(case, APG, PAG))

    def test_a_family_with_its_own_formula_keeps_what_is_added(self):
        with matrix.case("wan21.infinitetalk") as case, matrix.warnings() as told:
            plain = case.sample()
            self.assertNotEqual(case.sample(cfg_rescale=0.7), plain)
            for node in ("PerturbedAttentionGuidance", "SkipLayerGuidance", "MahiroGuidance"):
                with self.subTest(node=node):
                    self.assertNotEqual(case.on_model(node, **matrix.MODEL[node]), plain)
            told.clear()
            self.assertEqual(self.both(case, APG), plain)
            self.assertTrue(any(t.startswith("APG did nothing") and "InfiniteTalk" in t for t in told), told)

    def test_perp_neg_keeps_the_family_formula(self):
        """With the empty prompt equal to the negative one it is plain CFG, whatever the family's formula."""
        for arch in ("zimage", "krea2", "moss", "qwen_image", "sd15"):
            # One prompt per call: Krea 2 rounds differently when a shorter prompt is padded beside a longer one.
            with self.subTest(family=arch), matrix.case(arch) as case, mock.patch("graft_core.sampling.run.cfg_batch", lambda *_: 1):
                case.step("set", "PerpNegGuidance", positive=case.inputs["positive"], empty=case.inputs["negative"], neg_scale=1.0)
                got, plain = (case.step("sampled", "Sampler", **{**case.inputs, **over})["latent"].samples
                              for over in ({"positive": {"$from": "set.positive"}}, {}))
                self.assertLess(float((got - plain).abs().max()), 1e-5)

    def test_attention_guidance_finds_the_layers_of_qwen_image_21(self):
        with matrix.case("qwen_image21") as case, matrix.warnings() as told:
            plain = case.sample()
            for node in ("PerturbedAttentionGuidance", "SkipLayerGuidance"):
                self.assertNotEqual(case.on_model(node, **matrix.MODEL[node]), plain, node)
            self.assertEqual(case.conditioning("NormalizedAttentionGuidance"), plain)
            self.assertTrue(any(t.startswith("NAG did nothing") for t in told), told)


class MemoryEstimate(unittest.TestCase):
    def test_the_estimate_counts_the_prompts_the_run_reads(self):
        import torch

        side = [g.CondEntry(cross_attn=torch.zeros(1, 4, 8), pooled=None, extras={})]
        for arch, cfg, prompts in (("zimage", 0.0, 1), ("zimage", 1.0, 2), ("krea2", 0.0, 1), ("h3_image", 6.0, 1), ("h3", 6.0, 1), ("sdxl", 1.0, 1),
                                   ("sdxl", 6.0, 2)):
            with self.subTest(family=arch, cfg=cfg):
                self.assertEqual(len(with_call({"arch": arch}, side, side, cfg, False)["call"]["prompts"]), prompts)


class OwnSampler(unittest.TestCase):
    def test_what_a_node_with_its_own_sampler_does_not_read_is_named(self):
        from graft_core.sampling.settings import note
        from graft_core.toolkit.sampling import unread_settings, with_hook

        said: list[str] = []
        ctx = SimpleNamespace(log=SimpleNamespace(warning=lambda text, *args: said.append(text % args)))
        descriptor = note(with_hook({"key": "k", "arch": "ace_step"}, "step_cache", threshold=0.1), "attention", "Model attention", "sdpa")
        model = g.ModelHandle(key="k", arch="ace_step", descriptor=descriptor)
        unread_settings(ctx, model, None, reads=["attention"])
        self.assertEqual(len(said), 1)
        self.assertIn("Step cache does nothing here", said[0])
        unread_settings(ctx, model)
        self.assertIn("Step cache and Model attention do nothing here", said[1])


load_tests = own_process(__file__)

if __name__ == "__main__":
    unittest.main()
