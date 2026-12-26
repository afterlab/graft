"""Image to material (Tatami) and Seamless tiling through a worker, on the Qwen-Image family's tiny files. The parts are tested in
test_tatami.py."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import graft as g
import torch
from graft_core_dev import settings_matrix
from graft_core_dev.own_process import own_process


def marigold():
    """Imported once the pack is loaded: the worker imports its modules in its own order."""
    from graft_core.families.qwen_image import marigold

    return marigold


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
        loras = {f"{m.name}_lora": {"path": str(self.lora), "name": self.lora.name, "kind": "lora", "arch": "qwen_image"} for m in marigold().MAPS}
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
        from graft_core.components.vae import registry
        from graft_core.loras.engine import use_model

        ctx = SimpleNamespace(models=c.host.models, memory_mode="auto", log=SimpleNamespace(info=print, warning=print))
        with torch.inference_mode(), use_model(ctx, handle) as entry:
            made = marigold().one_step(marigold().network_of(entry.module, torch.device("cpu"), handle.descriptor), start.samples, c.host.value(c.values["cond.conditioning"]))
        c.host.resident(replace(start, samples=made), "Latent<qwen_image>")
        vae = c.host.value(c.values["vae.vae"])
        entry = c.host.models.materialize(vae)
        with c.host.models.use(entry):
            decoded = registry.vae_for(vae.descriptor).decode(entry.module, made)
        torch.testing.assert_close(got, marigold().grey(decoded.permute(0, 2, 3, 1)), rtol=0, atol=2e-3)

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


load_tests = own_process(__file__)

if __name__ == "__main__":
    unittest.main()
