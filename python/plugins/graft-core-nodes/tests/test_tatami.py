"""Comfy Tatami on tiny random weights of our own: Marigold v2's step against the release's code (tests/tatami_reference.py), what is made
of the decoded pictures, seamless tiling (a picture rolled around the edges gives the same picture rolled; off changes nothing) on
the Qwen-Image and H3-Image networks and the VAEs, Load conditioning, Offset image, the whole node, the declared downloads and the templates.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-core-nodes/tests -p "test_tatami*"`."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import graft as g
import torch
from safetensors.torch import save_file

import tatami_reference as ref
from graft_core.components.vae import wan
from graft_core.components.vae.registry import vae_for
from graft_core.conditioning import load as cond_load
from graft_core.families.h3_image.adapter import H3ImageAdapter
from graft_core.families.qwen_image import config as C
from graft_core.families.qwen_image import marigold as M
from graft_core.families.qwen_image.adapter import QwenImageAdapter
from graft_core.families.qwen_image.network import QwenImageTransformer
from graft_core.image.offset import image_offset
from graft_core.seamless import vae as SV
from graft_core.seamless import wrap
from graft_core_dev import settings_matrix
from graft_core_dev.families import h3_image as H3
from graft_core_dev.families import qwen_image as Q

REPO = Path(__file__).resolve().parents[4]
BOTH = {"x": True, "y": True}
CTX = SimpleNamespace(log=SimpleNamespace(info=lambda *a: None, warning=lambda *a: None))


def qwen(seed: int = 0, layers: int = 2, dtype=torch.float32) -> QwenImageTransformer:
    torch.manual_seed(seed)
    net = QwenImageTransformer(replace(Q.tiny_network().net_config, num_layers=layers))
    net.load_state_dict({k: v * 4 if k.endswith("weight") and v.ndim == 2 else v for k, v in Q._weights(net).items()})
    return net.to(dtype).eval()


def prompt(length: int = 7, width: int = 256, seed: int = 5) -> g.ConditioningValue:
    gen = torch.Generator().manual_seed(seed)
    return g.ConditioningValue(arch="qwen_image", entries=[g.CondEntry(cross_attn=torch.randn(1, length, width, generator=gen))])


def noise(*shape: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def descriptor(dtype: str = "fp32", **more) -> dict:
    return {"compute_dtype": dtype, "arch": "qwen_image", **more}


class Marigold(unittest.TestCase):
    def test_the_step_equals_the_release(self):
        from diffusers import QwenImageTransformer2DModel

        for dtype, name, tolerance in ((torch.float32, "fp32", 2e-5), (torch.bfloat16, "bf16", 3e-2)):
            with self.subTest(name), torch.inference_mode():
                ours = qwen(3, dtype=dtype)
                keys = ("num_layers", "attention_head_dim", "num_attention_heads", "joint_attention_dim", "in_channels", "out_channels", "patch_size",
                        "axes_dims_rope")
                theirs = QwenImageTransformer2DModel(**{k: getattr(ours.net_config, k) for k in keys}).to(dtype).eval()
                theirs.load_state_dict(ours.state_dict())
                x, cond = noise(2, 16, 8, 12), prompt()
                embeds = cond.entries[0].cross_attn
                want = ref.step(theirs, x[:, :, None], embeds.expand(2, -1, -1), torch.ones(2, embeds.shape[1]), run_dtype=dtype)[:, :, 0]
                got = M.one_step(M.network_of(ours, torch.device("cpu"), descriptor(name)), x, cond)
                self.assertGreater(float((want - x).abs().mean()), 0.05)  # the step does something
                torch.testing.assert_close(got, want, rtol=0, atol=tolerance)

    def test_the_time_of_the_step_is_the_trainings(self):
        self.assertEqual(float(torch.tensor(499.0, dtype=torch.bfloat16) / 1000.0), M.SIGMAS[0])

    def test_the_pictures_become_maps_as_released(self):
        decoded = noise(2, 3, 9, 11).clamp(-1, 1)
        decoded[0, :, 0, 0] = 0
        picture = ((decoded + 1) / 2).permute(0, 2, 3, 1)
        torch.testing.assert_close(M.unit_normals(picture) * 2 - 1, ref.normals(decoded).permute(0, 2, 3, 1), rtol=0, atol=1e-5)
        depth = ref.depth(decoded)
        far, near = depth.amax(dim=(1, 2, 3), keepdim=True), depth.amin(dim=(1, 2, 3), keepdim=True)
        height = M.inverted_range(picture)
        torch.testing.assert_close(height[..., 0], ((far - depth) / (far - near))[:, 0], rtol=0, atol=1e-5)
        self.assertEqual((float(height.min()), float(height.max())), (0.0, 1.0))
        self.assertTrue(torch.isfinite(M.inverted_range(torch.full((1, 4, 4, 3), 0.3))).all())  # a flat picture
        linear = ref.albedo(decoded).permute(0, 2, 3, 1)
        back = M.srgb(picture)
        torch.testing.assert_close(torch.where(back <= 0.04045, back / 12.92, ((back + 0.055) / 1.055) ** 2.4), linear, rtol=0, atol=1e-5)
        torch.testing.assert_close(M.grey(picture)[..., 2], picture.mean(-1))

    def test_the_maps_use_what_the_release_pairs(self):
        self.assertEqual({m.name: (m.lora.removeprefix("comfy_tatami_").removesuffix(".safetensors"), m.model) for m in M.MAPS},
                         {"base_color": ("basecolor", "albedo"), "roughness": ("roughness", "albedo"), "normal": ("normal", "normals"),
                          "height": ("height", "depth"), "ao": ("ao", "depth")})

    def test_the_2509_files_are_told_by_name(self):
        for name in ("qwen_image_edit_2509_int8_convrot.safetensors", "Qwen-Image-Edit-2509-Q4_K_M.gguf"):
            self.assertEqual(C.variant_of(name, "auto", False, False), "edit_2509")
        self.assertEqual(C.variant_of("qwen_image_edit_2511_int8_convrot.safetensors", "auto", False, False), "edit_2511")
        self.assertEqual(C.variant_of("qwen-image-2512-Q4_K_M.gguf", "auto", False, False), "2512")


class Wrap(unittest.TestCase):
    def test_every_token_is_asked_once_and_sees_the_nearest_copies(self):
        for n in (1, 2, 3, 5, 8, 13, 64):
            for layer in range(6):
                blocks = wrap.axis_blocks(n, True, layer, 0)
                self.assertEqual(sorted(torch.cat([b[0] for b in blocks]).tolist()), list(range(n)))
                for index, copies, shift in blocks:
                    middle = shift + (n - 1) / 2
                    away = torch.arange(n) + copies * n - middle
                    self.assertLessEqual(float(away.abs().max()), n / 2)
                    self.assertLessEqual(float(away[index].abs().max()), n / 2)
        self.assertEqual(len(wrap.axis_blocks(64, False, 3, 0)), 1)

    def test_the_block_borders_move_from_layer_to_layer(self):
        starts = {int(wrap.axis_blocks(64, True, layer, 0)[0][0][0]) for layer in range(16)}
        self.assertGreater(len(starts), 10)

    def rolled(self, call, x: torch.Tensor, cells: tuple[int, int]) -> float:
        """How far the result of a rolled latent is from the rolled result, against the result's own size."""
        out = call(x)
        moved = call(torch.roll(x, cells, dims=(-2, -1)))
        return float((torch.roll(out, cells, dims=(-2, -1)) - moved).abs().max() / out.abs().max())

    def test_a_qwen_picture_wraps(self):
        x, cond = noise(1, 16, 32, 16), prompt()
        one, two = qwen(layers=1), qwen(layers=3)

        def call(net, **more):
            net_of = QwenImageAdapter(net, torch.device("cpu"), descriptor(**more))
            return lambda x: net_of(x, torch.tensor(0.5), cond.entries)

        with torch.inference_mode():
            # One layer: exact for a roll by whole blocks. Deeper, the prompt's tokens have looked at the picture from their own fixed place.
            self.assertLess(self.rolled(call(one, seamless=BOTH), x, (8, 4)), 2e-5)
            plain = self.rolled(call(two), x, (8, 4))
            self.assertLess(self.rolled(call(two, seamless=BOTH), x, (8, 4)), plain / 5)
            for tile, cells, other in (({"x": True, "y": False}, (0, 4), (8, 0)), ({"x": False, "y": True}, (8, 0), (0, 4))):
                self.assertLess(self.rolled(call(one, seamless=tile), x, cells), 2e-5)
                self.assertGreater(self.rolled(call(one, seamless=tile), x, other), 1e-2)
            off = call(two, seamless={"x": False, "y": False})(x)
            self.assertTrue(torch.equal(off, call(two)(x)))

    def test_references_of_the_same_size_wrap_and_others_do_not_stop_it(self):
        from graft_core.conditioning import references

        net = qwen(layers=1)
        x = noise(1, 16, 16, 16)
        call = QwenImageAdapter(net, torch.device("cpu"), descriptor(seamless=BOTH))
        with torch.inference_mode():
            for size in ((16, 16), (8, 24)):
                cond = references.add(prompt(), noise(1, 16, *size, seed=8))
                self.assertEqual(tuple(call(x, torch.tensor(0.5), cond.entries).shape), tuple(x.shape))
            a, b = x, noise(1, 16, 16, 16, seed=8)
            cells = (4, 4)
            out = call(a, torch.tensor(0.5), references.add(prompt(), b).entries)
            moved = call(torch.roll(a, cells, (-2, -1)), torch.tensor(0.5), references.add(prompt(), torch.roll(b, cells, (-2, -1))).entries)
        torch.testing.assert_close(torch.roll(out, cells, (-2, -1)), moved, rtol=0, atol=1e-4)

    def test_an_h3_picture_wraps(self):
        net = H3.tiny_network()
        net.load_state_dict({k: v.float() for k, v in H3.tiny_weights(0).items()}, strict=False)
        net = net.float().eval()
        net.head_layout = "residual"
        cond = [g.CondEntry(cross_attn=noise(1, 6, H3.TINY["text_dim"]))]
        x = noise(1, 24, 16, 32)

        def call(**more):
            adapter = H3ImageAdapter(net, torch.device("cpu"), {"compute_dtype": "fp32", "arch": "h3_image", **more})
            return lambda x: adapter(x, torch.tensor(0.5), cond)

        with torch.inference_mode():
            plain = self.rolled(call(), x, (4, 8))
            self.assertLess(self.rolled(call(seamless=BOTH), x, (4, 8)), plain / 5)
            self.assertTrue(torch.equal(call()(x), call(seamless={"x": False, "y": False})(x)))


class Vae(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.module = wan.WanVAE(wan.WanVaeConfig(16, 8, 8, (1, 2, 4, 4), 1, (False, True, True), 3, 3, 3, False, True)).eval()

    def test_a_picture_is_continued_and_closed(self):
        x = noise(1, 2, 5, 7)
        wide = SV.continued(x, (True, False), 9)
        self.assertEqual(tuple(wide.shape), (1, 2, 5, 25))
        torch.testing.assert_close(wide[..., 9:16], x)
        torch.testing.assert_close(wide[..., 16:23], x)
        torch.testing.assert_close(SV.closed(SV.continued(x, (True, True), 9), (True, True), 9, 4), x)
        self.assertEqual(SV.padded_shape({"seamless": {"x": True, "y": False}}, (1, 16, 8, 8)), (1, 16, 8, 8 + 2 * SV.BORDER))
        self.assertEqual(SV.padded_shape({}, (1, 16, 8, 8)), (1, 16, 8, 8))

    def test_encode_and_decode_have_no_seam(self):
        desc = {"vae": "wan21", "arch": "qwen_image"}
        for role, x, cells in (("decode", noise(1, 16, 32, 32), (7, 13)), ("encode", torch.rand(1, 3, 128, 128, generator=torch.Generator().manual_seed(2)), (40, 72))):
            step = 8 if role == "decode" else 1 / 8
            errors = {}
            for name, more in (("plain", {}), ("seamless", {"seamless": BOTH})):
                run = getattr(vae_for({**desc, **more}), role)
                out = run(self.module, x)
                moved = run(self.module, torch.roll(x, cells, (-2, -1)))
                back = torch.roll(moved, tuple(-int(c * step) for c in cells), (-2, -1))
                errors[name] = float((out - back).abs().max())
            with self.subTest(role, **errors):
                self.assertLess(errors["seamless"], errors["plain"] / 10)
        self.assertEqual(vae_for({**desc, "seamless": {"x": False, "y": False}}), vae_for(desc))


class Files(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="graft-tatami-"))
        self.ctx = SimpleNamespace(log=CTX.log, resolve_model=lambda ref: Path(ref.path))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def load(self, tensors: dict, name: str = "c.safetensors"):
        path = self.dir / name
        save_file(tensors, str(path), metadata={"format": "pt"})
        return cond_load.load_conditioning(self.ctx, file=g.ModelFileRef(path=str(path), name=name))["conditioning"]

    def test_a_stored_prompt_is_loaded(self):
        t = noise(1, 338, 3584).to(torch.bfloat16)
        got = self.load({"conditioning": t})
        self.assertEqual((got.arch, len(got.entries)), ("qwen_image", 1))
        self.assertTrue(torch.equal(got.entries[0].cross_attn, t.float()))

    def test_other_files_are_refused_with_a_reason(self):
        for tensors, why in (({"emb_params": noise(4, 768)}, "no tensor named conditioning"), ({"conditioning": noise(338, 3584)}, "shape"),
                             ({"conditioning": noise(1, 8, 768)}, "768 wide"), ({"conditioning": torch.full((1, 2, 3584), float("nan"))}, "finite")):
            with self.subTest(why), self.assertRaisesRegex(Exception, why):
                self.load(tensors)
        with self.assertRaisesRegex(g.UserError, "safetensors"):
            (self.dir / "c.pt").write_bytes(b"x")
            cond_load.load_conditioning(self.ctx, file=g.ModelFileRef(path=str(self.dir / "c.pt"), name="c.pt"))

    def test_a_picture_is_offset_around_its_edges(self):
        x = torch.arange(4 * 6 * 3, dtype=torch.float32).reshape(1, 4, 6, 3) / 72
        out = image_offset(CTX, image=g.ImageValue(x), x=50.0, y=50.0)["image"].tensor
        self.assertTrue(torch.equal(out[0, 2, 3], x[0, 0, 0]))
        self.assertTrue(torch.equal(image_offset(CTX, image=g.ImageValue(out), x=-50.0, y=50.0)["image"].tensor, x))


class Node(unittest.TestCase):
    """The nodes through a worker, on the Qwen-Image family's tiny files."""

    @classmethod
    def setUpClass(cls):
        cls.context = settings_matrix.case("qwen_image")
        cls.case = cls.context.__enter__()
        cls.model = Path(cls.case.host.value(cls.case.values["load.model"]).descriptor["path"])
        cls.lora = cls.model.parent / "tiny-qwen-image-lora-peft.safetensors"

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def run_node(self, id: str, picture: torch.Tensor, variant: str = "edit_2509", **inputs) -> dict[str, torch.Tensor]:
        c = self.case
        file = {"path": str(self.model), "name": self.model.name, "kind": "diffusion_model", "arch": "qwen_image"}
        c.step("edit", "LoadQwenImageModel", file=file, variant=variant)
        image = c.host.resident(g.ImageValue(picture), "Image")
        loras = {f"{m.name}_lora": {"path": str(self.lora), "name": self.lora.name, "kind": "lora", "arch": "qwen_image"} for m in M.MAPS}
        cond, vae = {"$from": "cond.conditioning"}, {"$from": "vae.vae"}
        out = c.step(id, "ImageToMaterialTatami", image=image, model={"$from": "edit.model"}, albedo=cond, depth=cond, normals=cond, albedo_vae=vae,
                     depth_vae=vae, normals_vae=vae, **{"tile_x": True, "tile_y": True, **loras, **inputs})
        return {k: v.tensor for k, v in out.items()}

    def test_one_picture_gives_five_maps(self):
        picture = torch.rand(1, 64, 96, 3, generator=torch.Generator().manual_seed(3))
        with settings_matrix.warnings() as said:
            out = self.run_node("maps", picture)
        self.assertEqual(said, [])
        self.assertEqual(list(out), ["base_color", "normal", "height", "roughness", "ao"])
        for name, t in out.items():
            self.assertEqual(tuple(t.shape), (1, 64, 96, 3), name)
            self.assertTrue(bool((t >= 0).all() and (t <= 1).all()), name)
        lengths = torch.linalg.vector_norm(out["normal"] * 2 - 1, dim=-1)
        torch.testing.assert_close(lengths, torch.ones_like(lengths), rtol=0, atol=1e-4)
        self.assertEqual((float(out["height"].min()), float(out["height"].max())), (0.0, 1.0))
        flat = self.run_node("flat", picture, tile_x=False, tile_y=False)
        self.assertFalse(torch.equal(flat["roughness"], out["roughness"]))

    def test_the_loras_and_the_steps_are_what_the_parts_give(self):
        """The node's roughness against the step written out: encode, LoRA, one step, decode, grey."""
        picture = torch.rand(1, 64, 64, 3, generator=torch.Generator().manual_seed(4))
        c = self.case
        got = self.run_node("whole", picture, tile_x=False, tile_y=False)["roughness"]
        lora = {"path": str(self.lora), "name": self.lora.name, "kind": "lora", "arch": "qwen_image"}
        c.step("patched", "LoadLoRA", model={"$from": "edit.model"}, lora=lora, strength_model=1.0, strength_clip=0.0)
        start = c.step("start", "VAEEncode", vae={"$from": "vae.vae"}, image=c.host.resident(g.ImageValue(picture), "Image"), tiled=False, tile_size=512)["latent"]
        handle = c.host.value(c.values["patched.model"])
        from graft_core.loras.engine import use_model

        ctx = SimpleNamespace(models=c.host.models, memory_mode="auto", log=CTX.log)
        with torch.inference_mode(), use_model(ctx, handle) as entry:
            made = M.one_step(M.network_of(entry.module, torch.device("cpu"), handle.descriptor), start.samples, c.host.value(c.values["cond.conditioning"]))
        c.host.resident(replace(start, samples=made), "Latent<qwen_image>")
        vae = c.host.value(c.values["vae.vae"])
        entry = c.host.models.materialize(vae)
        with c.host.models.use(entry):
            decoded = vae_for(vae.descriptor).decode(entry.module, made)
        torch.testing.assert_close(got, M.grey(decoded.permute(0, 2, 3, 1)), rtol=0, atol=2e-3)

    def test_another_size_is_resized_not_cropped(self):
        out = self.run_node("odd", torch.rand(1, 70, 61, 3))
        self.assertEqual(tuple(out["ao"].shape), (1, 64, 64, 3))

    def test_another_model_is_named(self):
        with settings_matrix.warnings() as said:
            self.run_node("other", torch.rand(1, 32, 32, 3), variant="2512")
        self.assertIn("Qwen-Image-Edit 2509", " ".join(said))

    def test_seamless_tiling_refuses_other_models_and_off_is_off(self):
        c = self.case
        base = c.sample(id="plain")
        c.step("off", "SeamlessTiling", model={"$from": "load.model"}, tile_x=False, tile_y=False)
        self.assertEqual(c.sample(id="with_off", model={"$from": "off.model"}), base)
        c.step("on", "SeamlessTiling", model={"$from": "load.model"}, tile_x=True, tile_y=True)
        self.assertNotEqual(c.sample(id="with_on", model={"$from": "on.model"}), base)
        with settings_matrix.case("anima") as other, self.assertRaisesRegex(settings_matrix.Refused, "Qwen-Image"):
            other.step("on", "SeamlessTiling", model=other.inputs["model"], tile_x=True, tile_y=True)


class Declared(unittest.TestCase):
    def test_the_files_of_the_workflow_are_declared_and_open(self):
        manifest = json.loads((REPO / "python/plugins/graft-core-nodes/graft-plugin.json").read_text(encoding="utf-8"))
        ours = {d["id"]: d for d in manifest["models"] if d["id"].startswith(("tatami-", "marigold-v2-", "qwen-image-edit-2509-"))}
        self.assertEqual(len(ours), 2 + 5 + 3 + 3)
        for d in ours.values():
            self.assertEqual((d["license"]["name"].lower(), bool(d.get("gated"))), ("apache-2.0", False), d["id"])
        names = " ".join(f["path"] for d in ours.values() for f in d["files"])
        for m in M.MAPS:
            self.assertIn(m.lora, names)

    def test_both_templates_make_the_same_material(self):
        for name in ("image", "text"):
            with self.subTest(name):
                doc = json.loads((REPO / f"assets/templates/tatami-{name}-to-material.graft").read_text(encoding="utf-8"))
                nodes = {n["type"].rpartition("/")[2]: n["inputs"] for n in doc["nodes"].values()}
                maps, made = nodes["ImageToMaterialTatami"], nodes["MakeMaterial"]
                for m in M.MAPS:
                    self.assertIn(m.lora.removesuffix(".safetensors"), maps[f"{m.name}_lora"]["value"]["name"])
                    self.assertTrue(made[m.name]["from"].endswith(f":{m.name}"))
                self.assertLessEqual({"PreviewMaterial", "SaveMaterial"}, set(nodes))
        self.assertEqual((nodes["Sampler"]["steps"]["value"], nodes["Sampler"]["cfg"]["value"]), (6, 1))
        self.assertLessEqual({"SeamlessTiling", "SeamlessTilingVAE", "ImageOffset"}, set(nodes))


if __name__ == "__main__":
    unittest.main()
