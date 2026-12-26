"""Dust on tiny random weights of our own: the prompt as the model card lays it out (header keys in their order, the size given one
way, pictures fitted on white), the file in ComfyUI's single-file form (the language model, the vision tower and lm_head, int8 with
convrot rotation as Sandflow ships it) read by Load LLM, the first logits beside transformers' own Qwen3.5 on the same prompt and
pictures, Write Sand3D program's attempts (greedy, then 0.2 to 0.6 with the seed), the declared downloads and the templates.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-core-nodes/tests -p "test_dust*"`."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import graft as g
import numpy as np
import torch
from PIL import Image

from graft_core.families.dust import nodes as N
from graft_core.families.dust import prompt as P

REPO = Path(__file__).resolve().parents[4]
TEMPLATES = ("dust-image-to-3d", "dust-views-to-3d", "dust-text-to-3d")
HEAD = '{"task":"generate","lang":"sand3d","version":"1.x.x","form":"parts","joints":false}'


class Prompt(unittest.TestCase):
    def test_the_header_keys_are_in_the_cards_order(self):
        self.assertEqual(P.header(), HEAD)
        self.assertEqual(P.header("flat", True, largest_dimension=250.0),
                         '{"task":"generate","lang":"sand3d","version":"1.x.x","form":"flat","joints":true,"largest_dimension":250}')
        box = P.parse_bbox("-10, -20, 0, 10 20 42.5")
        self.assertEqual(P.header(bbox=box), HEAD[:-1] + ',"bbox":{"min":[-10,-20,0],"max":[10,20,42.5]}}')
        self.assertEqual(list(json.loads(P.header(bbox=box))), ["task", "lang", "version", "form", "joints", "bbox"])

    def test_the_size_is_given_one_way_and_refused_with_a_sentence(self):
        box = P.parse_bbox("0 0 0 1 1 1")
        with self.assertRaisesRegex(ValueError, "^give the size as bbox or as largest_dimension, not both"):
            P.header(bbox=box, largest_dimension=100)
        for bad in ("1 2 3", "0 0 0 1 1 x", "0 0 5 1 1 1"):
            with self.assertRaises(ValueError):
                P.parse_bbox(bad)
        self.assertIsNone(P.parse_bbox("  "))
        with self.assertRaises(ValueError):
            P.header("solid")

    def test_the_prompt_is_the_cards(self):
        image = "<|vision_start|><|image_pad|><|vision_end|>"
        system = "<|im_start|>system\nYou are a Sandflow 3D model.<|im_end|>\n"
        self.assertEqual(P.prompt(HEAD, 2), f"{system}<|im_start|>user\n{HEAD}\n\n{image}\n{image}<|im_end|>\n<|im_start|>assistant\n")
        self.assertEqual(P.prompt(HEAD, 0, "  A stool.\n\nThree legs.\n"),
                         f"{system}<|im_start|>user\n{HEAD}\n\nA stool.\n\nThree legs.<|im_end|>\n<|im_start|>assistant\n")
        self.assertNotIn("<think>", P.prompt(HEAD, 1))
        for views, text in ((1, "and a text"), (5, ""), (0, " ")):
            with self.assertRaises(ValueError):
                P.prompt(HEAD, views, text)

    def test_pictures_fit_in_512_squared_on_sides_of_32(self):
        # The card's fit(): sides rounded to 32, then scaled down by the area when larger than 512 x 512 (Python rounds 38.5 to 38).
        cases = {(384, 384): (384, 384), (1024, 1024): (512, 512), (1232, 384): (896, 256), (100, 50): (96, 64), (20, 20): (32, 32),
                 (1920, 1080): (672, 384), (500, 520): (512, 512)}
        for size, want in cases.items():
            with self.subTest(size=size):
                got = P.fit_size(*size)
                self.assertEqual(got, want)
                self.assertTrue(got[0] * got[1] <= 512 * 512 and got[0] % 32 == 0 and got[1] % 32 == 0)
        with self.assertRaises(ValueError):
            P.fit_size(1, 300)

    def test_transparency_becomes_white(self):
        rgba = Image.new("RGBA", (64, 40), (200, 10, 10, 0))
        rgba.paste((0, 0, 255, 255), (0, 0, 32, 40))
        fitted = np.asarray(P.fit(rgba))
        self.assertEqual(fitted.shape, (32, 64, 3))
        self.assertTrue((fitted[:, -4:] == 255).all() and (fitted[:, :8, 2] > 200).all() and (fitted[:, :8, 0] < 30).all())

    def test_the_attempts_are_greedy_then_up_to_0_6(self):
        self.assertEqual([P.temperature(k) for k in range(6)], [0.0, 0.2, 0.4, 0.6, 0.6, 0.6])


def picture(seed: int, w: int = 70, h: int = 50) -> torch.Tensor:
    return torch.rand(1, h, w, 3, generator=torch.Generator().manual_seed(seed))


class Ctx:
    """Enough of a node context: logs, the text streamed, progress, cancel and the model manager."""

    def __init__(self):
        self.device = None
        self.lines: list[str] = []
        self.log = SimpleNamespace(info=lambda f, *a: self.lines.append(f % a), warning=lambda f, *a: self.lines.append(f % a))
        self.streamed: list[str] = []
        entries = {}

        class Models:
            def get(_, key, *, load, **kw):
                if key not in entries:
                    entries[key] = SimpleNamespace(module=load(), key=key)
                return entries[key]

            def materialize(_, handle):
                return entries[handle.key]

        self.models = Models()

    def resolve_model(self, ref):
        return Path(ref.path)

    def check_cancelled(self):
        pass

    def progress(self, *a):
        pass

    def stream(self, port, text):
        self.streamed.append(text)


@contextmanager
def _use(c, handle, **kw):
    yield c.models.materialize(handle)


def _dust_layout_int8(src: Path, dst: Path) -> Path:
    """The tiny model in Sandflow's int8 form: every 2-D weight of the language model (the embedding table too), lm_head and the vision
    tower's blocks int8 with convrot rotation and a comfy_quant tensor each; the merger, the patch and position embeddings and the
    norms in bf16, as dust-research-v1-9b_int8_convrot.safetensors holds them."""
    from safetensors.torch import load_file

    from graft_core_dev.tiny.writers import write_quantized

    tensors = load_file(str(src))
    layers = [k[: -len(".weight")] for k, v in tensors.items() if k.endswith(".weight") and v.ndim == 2
              and (k.startswith("model.language_model.") or k == "lm_head.weight" or k.startswith("model.visual.blocks."))
              and "norm" not in k]
    return write_quantized(dst, tensors, "int8", layers=layers, convrot=16)  # Sandflow's groups: 256 and 64; tiny widths take 16


class Files(unittest.TestCase):
    """The ComfyUI single files, bf16 and Sandflow's int8, built from one tiny Qwen3.5 with its vision tower."""

    @classmethod
    def setUpClass(cls):
        from graft_core_dev.vision_check import tiny_vl, write_vl

        cls.dir = Path(tempfile.mkdtemp(prefix="graft-dust-"))
        cls.model = tiny_vl("qwen3_5", seed=3)
        cls.bf16 = write_vl("qwen3_5", cls.model, cls.dir)["vl"]
        cls.int8 = _dust_layout_int8(cls.bf16, cls.dir / "dust-tiny_int8_convrot.safetensors")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def load(self, ctx: Ctx, path: Path) -> g.ModelHandle:
        from graft_core.text import nodes as T
        from graft_core.text.generate import load_llm

        ref = SimpleNamespace(path=str(path), name=path.name, sha256="")
        loader = lambda desc: load_llm(desc["path"], storage=desc.get("storage", "auto"), prefer=desc.get("encoder"))  # noqa: E731
        with mock.patch.object(g, "lookup_loader", lambda name: loader):
            return T.load_llm_node(ctx, file=ref, weight_dtype="auto", device="cpu")["llm"]

    def write(self, ctx: Ctx, llm: g.ModelHandle, prompt: str, views: list, **kw) -> dict:
        with mock.patch("graft_core.loras.engine.use_model", _use):
            return N.write_sand3d_program(ctx, llm=llm, prompt=prompt, views=views, **{"max_tokens": 5, **kw})

    def test_load_llm_reads_sandflows_int8_file_with_its_vision_tower(self):
        from graft_core.text.registry import inspect

        for path, storage in ((self.bf16, "bf16"), (self.int8, "int8")):
            with self.subTest(path.name):
                info = inspect(path, prefer="qwen3_5")
                self.assertEqual((info.family, info.vision, info.lm_head, info.storage), ("qwen3_5", True, True, storage))
                self.assertEqual(info.quant, "comfy_quant" if storage == "int8" else None)
                self.assertEqual(self.load(Ctx(), path).descriptor["encoder"], "qwen3_5")

    @torch.inference_mode()
    def test_the_first_logits_are_transformers_qwen3_5_on_the_same_prompt_and_pictures(self):
        from graft_core.text.generate import load_llm
        from graft_core.text.vision.processing import expand, processor, to_pil

        pics = [P.fit(to_pil(picture(1)[0]).convert("RGBA")), P.fit(to_pil(picture(2, 40, 90)[0]).convert("RGBA"))]
        text = P.prompt(HEAD, 2)
        ids, types, vision = expand("qwen3_5", text, pics)
        inputs = processor("qwen3_5")(text=[text], images=pics, return_tensors="pt")
        self.assertEqual(ids, inputs["input_ids"][0].tolist(), "the release's processor tokenises the card's prompt")
        hidden = self.model(**inputs).last_hidden_state[0, -1].float()
        want = hidden @ self.model.language_model.embed_tokens.weight.float().T  # write_vl ties lm_head to the embeddings
        for path, tol in ((self.bf16, 0.02), (self.int8, 0.08)):
            with self.subTest(path.name):
                llm = load_llm(path)
                with llm.looking((vision, types)):
                    got = llm.step(torch.tensor([ids]), None)[0]
                self.assertLess(float((got - want).abs().max() / want.abs().max()), tol)
                if path == self.bf16:
                    self.assertEqual(int(got.argmax()), int(want.argmax()))

    def test_the_attempts_greedy_then_sampled_with_the_seed(self):
        ctx = Ctx()
        llm = self.load(ctx, self.int8)
        out = N.dust_prompt(ctx, image_a=g.ImageValue(picture(4)), text="")
        prompt, views = out["prompt"], out["views"]
        self.assertEqual(prompt.count("<|image_pad|>"), 1)
        self.assertEqual(tuple(views[0].tensor.shape), (1, 64, 64, 3))  # 70 x 50 fitted: 64 x 64
        first, again = self.write(ctx, llm, prompt, views), self.write(ctx, llm, prompt, views)
        self.assertEqual(first["program"], again["program"], "greedy: the same program every run")
        self.assertTrue(first["log"].startswith("attempt 1: greedy; about "), first["log"])
        hot = [self.write(ctx, llm, prompt, views, attempt=3, seed=s, max_tokens=12)["program"] for s in (5, 5, 6)]
        self.assertEqual(hot[0], hot[1], "a seed gives the same program")
        self.assertNotEqual(hot[0], hot[2], "another seed another one")
        self.assertIn("attempt 4: temperature 0.6, seed 6", ctx.lines[-1])
        self.assertTrue(ctx.streamed, "the program shows on the node while it is written")
        text = self.write(ctx, llm, N.dust_prompt(ctx, text="A stool with three legs.")["prompt"], [])
        self.assertTrue(text["log"].startswith("attempt 1: greedy"))

    def test_the_prompt_and_the_views_must_agree(self):
        ctx = Ctx()
        llm = self.load(ctx, self.int8)
        prompt = N.dust_prompt(ctx, text="A lamp.")["prompt"]
        with self.assertRaisesRegex(g.UserError, "the prompt has 0 picture"):
            self.write(ctx, llm, prompt, [g.ImageValue(picture(1))])
        other = SimpleNamespace(descriptor={"encoder": "qwen3", "path": str(self.int8)})
        with self.assertRaisesRegex(g.UserError, "needs Dust"):
            self.write(ctx, other, prompt, [])


class PromptNode(unittest.TestCase):
    def test_pictures_or_a_text_and_one_size(self):
        ctx = Ctx()
        pic = g.ImageValue(picture(1))
        with self.assertRaisesRegex(g.UserError, "pictures or a text, not both"):
            N.dust_prompt(ctx, image_a=pic, text="a chair")
        with self.assertRaisesRegex(g.UserError, "needs a picture or a text"):
            N.dust_prompt(ctx, text=" ")
        with self.assertRaisesRegex(g.UserError, "^give the size as bbox or as largest_dimension, not both"):
            N.dust_prompt(ctx, text="a chair", largest_dimension=300.0, bbox="0 0 0 1 1 1")
        four = N.dust_prompt(ctx, **{f"image_{v}": pic for v in "abcd"}, joints=True, largest_dimension=120.0)
        self.assertEqual(four["prompt"].count("<|vision_start|><|image_pad|><|vision_end|>"), 4)
        self.assertEqual(four["header"], HEAD.replace('"joints":false', '"joints":true')[:-1] + ',"largest_dimension":120}')

    def test_the_alpha_of_a_view_is_white(self):
        black = g.ImageValue(torch.zeros(1, 32, 32, 3))
        alpha = torch.ones(1, 32, 32)
        alpha[:, :, 16:] = 0.0  # Load image's mask: 1 = opaque
        view = N.dust_prompt(Ctx(), image_a=black, alpha_a=g.MaskValue(alpha))["views"][0].tensor[0]
        self.assertTrue(bool((view[:, :12] < 0.05).all()) and bool((view[:, 20:] > 0.95).all()))


class Declared(unittest.TestCase):
    def test_the_six_files_are_declared_non_commercial_and_the_templates_name_the_9b_int8(self):
        manifest = json.loads((REPO / "python/plugins/graft-core-nodes/graft-plugin.json").read_text(encoding="utf-8"))
        dust = {m["id"]: m for m in manifest["models"] if m["id"].startswith("dust-")}
        self.assertEqual(sorted(dust), ["dust-2b-bf16", "dust-4b-bf16", "dust-4b-int8", "dust-9b-bf16", "dust-9b-int8", "dust-9b-w4a8"])
        for m in dust.values():
            self.assertEqual(m["license"]["name"], "cc-by-nc-4.0")
            self.assertEqual(m["source"]["revision"], "661eb1441408f8989e78e9b1c923aac6bd4bf538")
            self.assertEqual(len(m["files"][0]["sha256"]), 64)
        self.assertEqual(dust["dust-9b-int8"]["files"][0]["size"], 9471072260)
        for name in TEMPLATES:
            doc = json.loads((REPO / f"assets/templates/{name}.graft").read_text(encoding="utf-8"))
            files = [n["inputs"]["file"]["value"]["name"] for n in doc["nodes"].values() if n["type"].endswith("/LoadLLM")]
            self.assertEqual(files, ["*dust-research-v1-9b_int8_convrot*"], name)  # the slot the 9B int8 download fills


class Templates(unittest.TestCase):
    def test_each_retries_until_its_program_runs_in_graft_sand3d(self):
        for name in TEMPLATES:
            with self.subTest(name):
                doc = json.loads((REPO / f"assets/templates/{name}.graft").read_text(encoding="utf-8"))
                self.assertIn("graft.sand3d", doc["requires"]["plugins"])
                kinds = {n["type"].split("/")[-1]: n for n in doc["nodes"].values()}
                retry = kinds["Retry"]
                self.assertEqual(retry["inputs"]["max_attempts"]["value"], 4)
                body = doc["subgraphs"][retry["props"]["body"]]
                inner = {n["type"].split("/")[-1]: (k, n) for k, n in body["nodes"].items()}
                write_id, write = inner["WriteSand3DProgram"]
                check_id, check = inner["CheckSand3DProgram"]
                self.assertEqual(write["inputs"]["attempt"], {"from": "$in:attempt"})
                self.assertEqual(write["inputs"]["seed"], {"from": "$in:seed"})
                self.assertEqual(check["inputs"]["program"], {"from": f"{write_id}:program"})
                outs = {o["name"]: o["from"] for o in body["outputs"]}
                self.assertEqual(outs["accept"], f"{check_id}:runs")
                self.assertEqual(kinds["RunSand3DProgram"]["inputs"]["program"]["from"].split(":")[1], "program")
                self.assertIn("SaveSand3DModel", kinds)
                views = sum(1 for k in kinds["DustPrompt"]["inputs"] if k.startswith("image_"))
                self.assertEqual(views, {"dust-image-to-3d": 1, "dust-views-to-3d": 4, "dust-text-to-3d": 0}[name])


if __name__ == "__main__":
    unittest.main()
