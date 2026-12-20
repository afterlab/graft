"""One sampling path for single and joint latents: settings that used to be lost, dropped or crash."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import graft as g

from graft_core.components import attention
from graft_core.families.wan.humo.guidance import HuMoGuidance
from graft_core.families.wan.infinitetalk.guidance import TalkGuidance
from graft_core.sampling import settings
from graft_core.sampling.run import with_call
from graft_core.sampling.state import PartState
from graft_core_dev import settings_matrix as matrix
from graft_core_dev.own_process import own_process

PAG, APG = ("PerturbedAttentionGuidance", dict(scale=3.0)), ("AdaptiveProjectedGuidance", matrix.MODEL["AdaptiveProjectedGuidance"])


class JointLatents(unittest.TestCase):
    """MiniMax H3 (two sigma schedules) and LTX-2.5 (one)."""

    def test_settings_act_on_a_joint_latent(self):
        acts = {"h3": ("VariationSeed", "SetFlowShift", "PerturbedAttentionGuidance", "SkipLayerGuidance", "DetailDaemon", "StepCache"),
                "ltx2": ("VariationSeed", "PerturbedAttentionGuidance", "SkipLayerGuidance", "DetailDaemon", "AdaptiveProjectedGuidance", "CFGZeroStar",
                         "FreSca", "TangentialDampingCFG")}
        for arch, nodes in acts.items():
            with matrix.case(arch) as case:
                base = case.sample(id="base")
                for node in nodes:
                    with self.subTest(family=arch, node=node):
                        self.assertNotEqual(case.on_model(node, **matrix.MODEL[node]), base)

    def test_mahiro_acts_on_a_joint_latent(self):
        # Not through the tiny network: its two predictions are so close that the effect is a rounding, which some processors round away.
        from graft_core.sampling.ext.guiders.methods import Mahiro

        draw = torch.Generator().manual_seed(0)
        cond, uncond = (PartState({"video": torch.randn(1, 8, 2, 4, 4, generator=draw), "audio": torch.randn(1, 4, 16, generator=draw)}) for _ in range(2))
        guided = uncond + (cond - uncond) * 3.0
        got = Mahiro.guide(SimpleNamespace(_cfg_input=None), SimpleNamespace(cond=cond, uncond=uncond, guided=guided, cfg=3.0, _cfg_input=None))
        for part in ("video", "audio"):
            self.assertGreater((got[part] - guided[part]).abs().max().item(), 0.1, part)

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

    def test_a_model_without_cfg_runs_one_pass_and_says_so(self):
        with matrix.case("h3_image") as case, matrix.warnings() as told:
            plain = case.sample(negative=None, cfg=1.0)
            told.clear()
            self.assertEqual(case.sample(cfg=6.0), plain)
            self.assertEqual(len([t for t in told if t.startswith("CFG 6 and the negative prompt did nothing")]), 1, told)

    def test_cfg_on_a_distilled_model_acts_and_says_what_it_costs(self):
        with matrix.case("h3") as case, matrix.warnings() as told:
            plain = case.sample(negative=None, cfg=1.0)
            self.assertEqual(told, [])
            self.assertNotEqual(case.sample(cfg=6.0), plain)
            self.assertEqual(len(told), 1, told)
            self.assertTrue(told[0].startswith("CFG 6 with a negative prompt runs two passes a step, and MiniMax H3 is distilled for one"), told)
            for inputs, named in ((dict(cfg=1.0), "The negative prompt"), (dict(cfg=6.0, negative=None), "CFG 6")):
                told.clear()
                self.assertEqual(case.sample(**inputs), plain)
                self.assertEqual([t.startswith(f"{named} did nothing in this run: MiniMax H3 is distilled") for t in told], [True], told)

    def test_a_second_model_is_named_not_refused(self):
        for arch in ("h3", "zimage"):
            with self.subTest(family=arch), matrix.case(arch) as case, matrix.warnings() as told:
                plain = case.sample()
                self.assertEqual(case.sample(model_2=case.inputs["model"], cfg_2=9.0), plain)
                self.assertTrue(any("second expert did nothing" in t for t in told), told)


class OutOfMemory(unittest.TestCase):
    def test_the_model_manager_sees_the_error(self):
        """The sampler ended the use of the model as if the run had gone well, so the retry knew nothing of the failure."""
        import torch
        from graft_worker.models import ModelManager

        from graft_core.sampling.guidance import Guided

        for arch in ("sd15", "h3"):  # one tensor, and a joint latent
            with self.subTest(family=arch), matrix.case(arch) as case, mock.patch.object(ModelManager, "_learn", autospec=True) as learn:
                plain = case.sample()
                learn.assert_not_called()
                error = torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.34 GiB.")
                with mock.patch.object(Guided, "__call__", side_effect=error), self.assertRaises(matrix.Refused) as caught:
                    case.sample(id="fails")
                self.assertEqual(caught.exception.kind, "out_of_memory")
                self.assertEqual([(c.args[3], c.args[4]) for c in learn.call_args_list], [(error, True)])
                self.assertEqual(case.sample(), plain)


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
            self.assertTrue(any(t.startswith("APG (adaptive projected guidance) did nothing") and "InfiniteTalk" in t for t in told), told)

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
            self.assertTrue(any(t.startswith("NAG (normalized attention guidance) did nothing") for t in told), told)


class OneScale(unittest.TestCase):
    """Z-Image and Krea 2 count CFG as every other model. The first major of their loaders counts from 0, as the alphas did."""

    LOADERS = {"zimage": "LoadZImageModel", "krea2": "LoadKrea2Model"}

    def run_both(self, case: matrix.Case, arch: str, old_cfg: float, new_cfg: float, *nodes: tuple[str, dict], positive: str | None = None, **inputs) -> list[str]:
        """The Sampler's result with the first major at `old_cfg` and with the new loader at `new_cfg`."""
        out = []
        load = next(s for s in case.steps if s["node"] == self.LOADERS[arch])
        for loader, cfg in ((f"{load['node']}@1", old_cfg), (load["node"], new_cfg)):
            case.step("loader", loader, **load["inputs"])
            source = {"$from": "loader.model"}
            for i, (node, values) in enumerate(nodes):
                case.step(f"on{i}", node, model=source, **values)
                source = {"$from": f"on{i}.model"}
            out.append(case.sample(model=source, cfg=cfg, **({"positive": {"$from": positive}} if positive else {}), **inputs))
        return out

    def test_one_more_on_the_new_loader_is_the_same_picture(self):
        wired = {"plain": (), "SLG": (("SkipLayerGuidance", matrix.MODEL["SkipLayerGuidance"]),), "PAG": (PAG,),
                 "PAG and APG": (PAG, APG), **{n: ((n, matrix.MODEL[n]),) for n in ("AdaptiveProjectedGuidance", "CFGZeroStar", "FreSca", "TangentialDampingCFG")}}
        for arch in self.LOADERS:
            with matrix.case(arch) as case:
                seen = set()
                for name, nodes in wired.items():
                    for inputs in ({}, {"cfg_rescale": 0.7}):
                        with self.subTest(family=arch, wired=name, **inputs):
                            old, new = self.run_both(case, arch, 3.5, 4.5, *nodes, **inputs)
                            self.assertEqual(old, new)
                            seen.add(new)
                self.assertEqual(len(seen), 2 * len(wired))  # every setting acted
                case.step("nag", "NormalizedAttentionGuidance", positive=case.inputs["positive"], negative=case.inputs["negative"], scale=8.0, tau=2.5, alpha=0.5)
                for old_cfg in (0.0, 0.1, 1.0, 2.2, 3.3, 7.0):
                    with self.subTest(family=arch, cfg=old_cfg):
                        old, new = self.run_both(case, arch, old_cfg, round(old_cfg + 1, 6), positive="nag.positive")
                        self.assertEqual(old, new)

    def test_cfg_1_is_one_pass(self):
        for arch in self.LOADERS:
            with self.subTest(family=arch), matrix.case(arch) as case, matrix.warnings() as told:
                old, new = self.run_both(case, arch, 0.0, 1.0)
                self.assertEqual([old, new], [case.sample(cfg=1.0, negative=None)] * 2)
                self.assertEqual(told, [])
                old, _ = self.run_both(case, arch, 1.0, 2.0)
                self.assertNotEqual(old, new)
                self.run_both(case, arch, 3.0, 3.0, negative=None)
                self.assertEqual([t.rpartition("set CFG to ")[2] for t in told], ["0.", "1."])  # each in its own numbers

    def test_perp_neg_had_the_common_scale_before(self):
        for arch in self.LOADERS:
            with matrix.case(arch) as case:
                case.step("set", "PerpNegGuidance", positive=case.inputs["positive"], empty=case.inputs["negative"], neg_scale=0.5)
                for old_cfg, new_cfg in ((0.0, 1.0), (3.5, 3.5)):
                    with self.subTest(family=arch, cfg=old_cfg):
                        old, new = self.run_both(case, arch, old_cfg, new_cfg, positive="set.positive")
                        self.assertEqual(old, new)
                old, new = self.run_both(case, arch, 1.0, 1.0, positive="set.positive")
                self.assertNotEqual(old, new)  # two passes before, one now: the migration keeps the first major there

    def test_mahiro_reads_the_number_itself(self):
        for arch in self.LOADERS:
            with self.subTest(family=arch), matrix.case(arch) as case:
                old, new = self.run_both(case, arch, 3.5, 4.5, ("MahiroGuidance", {}))
                self.assertNotEqual(old, new)  # so the migration keeps the first major behind it

    def test_the_text_in_a_picture_has_the_common_scale(self):
        import json

        from graft_core.image.runinfo import RunInfo

        def text(version: str, cfg: float, loader: str) -> str:
            nodes = {"load": {"type": f"graft.core@{version}/{loader}", "inputs": {}},
                     "lora": {"type": "graft.core@1.0/LoadLoRA", "inputs": {"model": {"from": "load:model"}}},
                     "s": {"type": "graft.core@1.1/Sampler", "inputs": {"model": {"from": "lora:model"}, "cfg": {"value": cfg}}},
                     "d": {"type": "graft.core@1.0/VAEDecode", "inputs": {"latent": {"from": "s:latent"}}},
                     "save": {"type": "graft.core@1.0/SaveImage", "inputs": {"images": {"from": "d:image"}}}}
            return RunInfo(json.dumps({"nodes": nodes}), None, None, "png").parameters(64, 64)

        for loader in self.LOADERS.values():
            self.assertIn("CFG scale: 1,", text("2.0", 1.0, loader))
            self.assertIn("CFG scale: 4.5,", text("2.0", 4.5, loader))
            self.assertIn("CFG scale: 4.5,", text("1.0", 3.5, loader))
        self.assertIn("CFG scale: 6,", text("1.0", 6.0, "LoadCheckpoint"))

    def test_the_formula_is_the_release_s_bit_for_bit(self):
        import torch

        from graft_core.sampling.guidance import GuidanceSpec, Guided

        cond, uncond = torch.randn(2, 1, 16, 8, 8, generator=torch.Generator().manual_seed(1)).unbind()
        for tenth in range(0, 291):
            s = tenth / 10
            guided = Guided(None, None, [], [], cfg=s + 1.0, guidance=GuidanceSpec(mode="from_cond"))
            self.assertTrue(torch.equal(guided._mix(cond, uncond, None, None), cond + (cond - uncond) * s), s)


class MemoryEstimate(unittest.TestCase):
    def test_the_estimate_counts_the_prompts_the_run_reads(self):
        import torch

        side = [g.CondEntry(cross_attn=torch.zeros(1, 4, 8), pooled=None, extras={})]
        for arch, cfg, prompts in (("zimage", 1.0, 1), ("zimage", 4.5, 2), ("krea2", 1.0, 1), ("h3_image", 6.0, 1), ("h3", 6.0, 2), ("sdxl", 1.0, 1),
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
