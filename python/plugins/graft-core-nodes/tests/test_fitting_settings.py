"""The Sampler settings that fit each family (#171): the manifest's `sampling` blocks are the code's values, every family that
samples with the Sampler has one, and a family's variant words read a file name as its own loader does."""

from __future__ import annotations

import importlib
import json
import pkgutil
import sys
import unittest
from pathlib import Path

from graft_core.family import fitting as F
from graft_core.family.registry import families, find_family
from graft_core.sampling.samplers import SAMPLERS
from graft_core.sampling.schedulers import SCHEDULERS

REPO = Path(__file__).resolve().parents[4]
PACKS = REPO / "python/plugins"
# Packs whose models never meet the Sampler: their own nodes sample them (music and sound).
OWN_SAMPLING = {"graft-music"}


def setUpModule() -> None:
    # Every family module of the packs, as a worker that loads them has them (some register only with their nodes).
    for src in sorted(PACKS.glob("*/src/*/__init__.py")):
        package = importlib.import_module(src.parent.name)
        for info in pkgutil.walk_packages(package.__path__, f"{package.__name__}."):
            if info.name.rpartition(".")[2] == "family":
                importlib.import_module(info.name)


def manifests() -> dict[str, dict]:
    return {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted(PACKS.glob("*/graft-plugin.json"))}


def archs() -> dict[str, dict]:
    return {a["id"]: a for pack, m in manifests().items() for a in m["archs"] if pack not in OWN_SAMPLING}


def own_sampling() -> set[str]:
    """The families of the packs that sample on their own."""
    return {f.arch for pack in OWN_SAMPLING for a in manifests()[pack]["archs"] if (f := find_family(a["id"])) is not None}


def of_a_pack(family) -> bool:
    """A family a pack registers (not one a test of this process made up)."""
    module = sys.modules.get(getattr(family.sampling, "__module__", ""))
    return "/src/" in Path(getattr(module, "__file__", None) or "").as_posix()


def block_of(arch: str, table: dict[str, dict]) -> dict | None:
    """The arch's own block, else its nearest parent's (as the app reads it)."""
    while arch:
        if (own := table.get(arch, {}).get("sampling")) is not None:
            return own
        arch = arch.rpartition(".")[0]
    return None


def names(arch: str) -> list[str]:
    """File names of an arch the repository knows: its declared downloads and the files templates name."""
    out = [m.get("file") or m.get("name") or "" for pack in manifests().values() for m in pack.get("models", [])
           if str(m.get("arch", "")).split(".")[0] == arch]
    return [n for n in out if n and n != "*"]


class EveryFamily(unittest.TestCase):
    def test_every_family_that_samples_with_the_sampler_has_settings_and_they_are_the_codes(self):
        table = archs()
        seen = set()
        for arch in table:
            family = find_family(arch)
            if family is None:
                continue
            seen.add(family.arch)
            block = block_of(arch, table)
            with self.subTest(arch=arch):
                self.assertIsNotNone(block, f"{arch} has no sampling block: g.arch_spec(..., sampling=fitting(...))")
                want = F.values(family.sampling(arch))
                if family.arch == "ltx2":
                    # The family's defaults are the distilled schedule (a model without a sampling block of its own); a file the
                    # loader cannot place by its name is dev, and so are the settings of the block.
                    from graft_ltx import family as ltx

                    want |= {"steps": ltx.DEV_STEPS, "cfg": ltx.DEV_CFG}
                self.assertEqual({k: block[k] for k in F.VALUES}, want)
        registered = {f.arch for f in families() if of_a_pack(f)} - own_sampling()
        self.assertEqual(registered - seen, set(), "a family without an arch in any manifest")

    def test_the_values_are_ones_the_sampler_takes(self):
        for arch, spec in archs().items():
            blocks = [b for b in [spec.get("sampling")] if b] + [v for b in [spec.get("sampling") or {}] for v in b.get("variants", [])]
            for b in blocks:
                with self.subTest(arch=arch, variant=b.get("name")):
                    self.assertIn(b["sampler"], SAMPLERS)
                    self.assertIn(b["scheduler"], SCHEDULERS)
                    self.assertTrue(1 <= b["steps"] <= 200 and 0.0 <= b["cfg"] <= 30.0, b)

    def test_sdxl_is_set_to_the_samplers_own_defaults(self):
        self.assertEqual({k: archs()["sdxl"]["sampling"][k] for k in F.VALUES}, {"steps": 28, "cfg": 6.0, "sampler": "euler", "scheduler": "normal"})

    def test_a_variant_named_on_a_loader_is_one_of_its_choices(self):
        nodes = [n for m in manifests().values() for n in m["nodes"]]
        for node in nodes:
            variant = next((p for p in node["inputs"] if p["name"] == "variant"), None)
            bound = next((t["kind"].get("arch", {}).get("bound") for t in node.get("type_params", []) if isinstance(t.get("kind"), dict)), None)
            block = block_of(bound, archs()) if bound else None
            if variant is None or not block or not block.get("variants"):
                continue
            with self.subTest(node=node["id"]):
                choices = set(variant["constraints"]["choices"]) - {"auto"}
                self.assertLessEqual({v["name"] for v in block["variants"]}, choices)


class VariantWords(unittest.TestCase):
    """The words and patterns of a block read a file name as the family's own loader does (its `variant_of`)."""

    def check(self, arch: str, own, corpus: list[str], main: str) -> None:
        """`own`: the family's variant of a file name; `main`: the variant its block's own values are (no variant found)."""
        block = archs()[arch]["sampling"]
        for name in [*corpus, *names(arch)]:
            with self.subTest(name=name):
                found = F.variant_by_name(block, name)
                self.assertEqual(found["name"] if found else main, own(name))

    def test_zimage(self):
        from graft_core.families.zimage.checkpoint import variant_of
        from graft_core.families.zimage.config import VARIANTS

        corpus = ["z_image_turbo_bf16.safetensors", "Z-Image-Turbo-Q8_0.gguf", "z_image_bf16.safetensors", "z_image_int8_convrot.safetensors",
                  "z-image-Q4_K_M.gguf", "z_image_fp8_e4m3fn.safetensors", "Z-Image-Base-fp8.safetensors", "zimage/base_finetune.safetensors",
                  "zimage_distilled.safetensors", "my_anime_finetune.safetensors", "baseline_mix.safetensors", "z_image_nvfp4.safetensors"]
        self.check("zimage", variant_of, corpus, main="turbo")
        block = archs()["zimage"]["sampling"]
        for v in block["variants"]:
            self.assertEqual((v["steps"], v["cfg"]), (VARIANTS[v["name"]]["steps"], VARIANTS[v["name"]]["cfg"]))
        self.assertEqual((block["steps"], block["cfg"]), (VARIANTS["turbo"]["steps"], VARIANTS["turbo"]["cfg"]))

    def test_krea2(self):
        from graft_core.families.krea2 import config as C
        from graft_core.families.krea2.inspect import variant_of

        self.check("krea2", variant_of, ["krea2_turbo_bf16.safetensors", "Krea-2-Turbo-Q8_0.gguf", "krea2_raw_bf16.safetensors", "krea_2.safetensors"],
                   main="raw")
        v = {x["name"]: x for x in archs()["krea2"]["sampling"]["variants"]}
        self.assertEqual((v["turbo"]["steps"], v["turbo"]["cfg"], v["raw"]["steps"], v["raw"]["cfg"]),
                         (C.TURBO_STEPS, C.TURBO_CFG, C.RAW_STEPS, C.RAW_CFG))

    def test_qwen_image21(self):
        from graft_core.families.qwen_image21 import config as C
        from graft_core.families.qwen_image21.inspect import variant_of

        self.check("qwen_image21", variant_of, ["qwen_image_2.1_turbo_bf16.safetensors", "Qwen-Image-2.1-Q4_K_M.gguf", "qwen_image21_base_fp8.safetensors"],
                   main="base")
        v = {x["name"]: x["steps"] for x in archs()["qwen_image21"]["sampling"]["variants"]}
        self.assertEqual(v, {"turbo": C.TURBO_STEPS, **{k: len(s) for k, s in C.STEP_SIGMAS.items()}})
        self.assertEqual(archs()["qwen_image21"]["sampling"]["steps"], C.BASE_STEPS)

    def test_the_apps_name_reading(self):
        self.assertEqual(F.name_key("models/Z-Image-Turbo.Q8_0.gguf"), "z_image_turbo.q8_0")  # only the last extension, as Path.stem
        self.assertEqual(F.name_key("C:\\models\\SD-XL_base_1.0.safetensors"), "sd_xl_base_1.0")
        block = {"variants": [{"name": "a", "words": ["720p i2v"]}, {"name": "b", "pattern": "^x"}]}
        self.assertEqual(F.variant_by_name(block, "HY_i2v_720p.safetensors")["name"], "a")
        self.assertIsNone(F.variant_by_name(block, "HY_720p.safetensors"))
        self.assertEqual(F.variant_by_name(block, "x1.gguf")["name"], "b")


if __name__ == "__main__":
    unittest.main()
