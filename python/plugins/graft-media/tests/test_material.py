"""The material nodes: making a material from maps, splitting it, the folder it is saved in, loading it back, and the
value crossing processes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g
import numpy as np
import torch
from graft.opaque_registry import from_bundle, to_bundle
from PIL import Image

from graft_media.material import folder, nodes
from graft_media.material.value import MAPS, Material


class Context:
    def __init__(self, root: Path) -> None:
        self.root, self.count = root, 0

    def temp_path(self, suffix: str) -> Path:
        self.count += 1
        return self.root / f"t{self.count}{suffix}"

    def sink(self):
        return SimpleNamespace(output_dir=str(self.root / "out"), filename_prefix="graft")

    def emit_file(self, path: Path, mime: str, *, meta=None):
        return SimpleNamespace(path=str(path), mime=mime, meta=meta)


def picture(h: int = 4, w: int = 6, value: float | None = None, seed: int = 0) -> torch.Tensor:
    if value is not None:
        return torch.full((1, h, w, 3), value)
    return torch.rand(1, h, w, 3, generator=torch.Generator().manual_seed(seed))


def make(ctx, **kw):
    args = {"base_color": picture(seed=1), "normal_convention": "opengl", "tiling": 1, **kw}
    return nodes.make_material(ctx, **args)["material"]


class Materials(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.ctx = Context(self.dir)

    def test_missing_maps_get_the_documented_values_and_no_metallic(self):
        m = make(self.ctx)
        self.assertEqual(sorted(m.maps), sorted(MAPS[:-1]))
        self.assertTrue(torch.equal(m.maps["normal"][0, 0], torch.tensor([0.5, 0.5, 1.0])))
        for key, value in (("height", 0.5), ("roughness", 0.5), ("ao", 1.0)):
            self.assertTrue(torch.all(m.maps[key] == value), key)
        parts = nodes.split_material(self.ctx, material=m)
        self.assertTrue(torch.all(parts["metallic"] == 0))
        self.assertEqual(tuple(parts["ao"].shape), (1, 4, 6, 3))

    def test_maps_are_resized_to_the_base_colour_and_batches_refused(self):
        m = make(self.ctx, roughness=picture(8, 12, value=0.25), normal=picture(2, 2, value=0.5))
        self.assertEqual(tuple(m.maps["roughness"].shape), (4, 6))
        self.assertEqual(tuple(m.maps["normal"].shape), (4, 6, 3))
        with self.assertRaisesRegex(g.UserError, "one picture per map"):
            make(self.ctx, ao=torch.zeros(2, 4, 6, 3))
        with self.assertRaisesRegex(g.UserError, "normal_convention"):
            make(self.ctx, normal_convention="vulkan")

    def test_save_writes_the_folder_and_load_reads_the_same_material(self):
        m = make(self.ctx, height=picture(seed=2), metallic=picture(value=1.0), normal=picture(seed=3),
                 normal_convention="directx", tiling=3)
        saved = nodes.save_material(self.ctx, material=m, filename_prefix="tex/brick")["file"]
        path = Path(saved.path)
        self.assertEqual(path, self.dir / "out" / "tex" / "brick_00001" / "material.json")
        self.assertEqual(saved.mime, "application/vnd.graft.material+json")
        names = sorted(p.name for p in path.parent.iterdir())
        self.assertEqual(names, sorted(["material.json"] + [f"brick_00001_{k}.png" for k in MAPS]))
        self.assertTrue(path.read_text().startswith('{\n  "format": "graft.material"'))
        doc = json.loads(path.read_text())
        self.assertEqual((doc["normal_convention"], doc["tiling"], doc["color_space"]), ("directx", 3, {"basecolor": "srgb"}))
        with Image.open(path.parent / "brick_00001_height.png") as height:
            self.assertEqual(np.array(height).dtype, np.uint16)
        loaded = nodes.load_material(self.ctx, file=SimpleNamespace(path=str(path)))["material"]
        self.assertEqual((loaded.normal_convention, loaded.tiling), ("directx", 3))
        for key, t in m.maps.items():
            step = 1 / 65535 if key == "height" else 1 / 255
            self.assertLessEqual(float((loaded.maps[key] - t).abs().max()), step, key)
        # Saving what was loaded writes the same pixels: the round trip is exact.
        again = Path(nodes.save_material(self.ctx, material=loaded, filename_prefix="tex/brick")["file"].path)
        self.assertEqual(again.parent.name, "brick_00002")
        for key in MAPS:
            with Image.open(path.parent / f"brick_00001_{key}.png") as a, Image.open(again.parent / f"brick_00002_{key}.png") as b:
                self.assertTrue(np.array_equal(np.array(a), np.array(b)), key)

    def test_preview_writes_only_to_the_temporary_folder(self):
        shown = nodes.preview_material(self.ctx, material=make(self.ctx))["file"]
        self.assertEqual(Path(shown.path).name, "material.json")
        self.assertEqual(shown.meta["role"], "preview")
        self.assertEqual(folder.read(Path(shown.path)).width, 6)
        self.assertFalse((self.dir / "out").exists())

    def test_what_is_not_a_material_is_refused(self):
        saved = Path(nodes.save_material(self.ctx, material=make(self.ctx), filename_prefix="m")["file"].path)
        good = json.loads(saved.read_text())
        for change, say in [({"format": "other"}, "not a Graft material"), ({"version": 2}, "newer"),
                            ({"maps": {**good["maps"], "ao": "../x.png"}}, "not a file name"),
                            ({"maps": {**good["maps"], "ao": "gone.png"}}, "does not exist"),
                            ({"maps": {"basecolor": good["maps"]["basecolor"]}}, "names no normal map")]:
            saved.write_text(json.dumps({**good, **change}))
            with self.subTest(say=say), self.assertRaisesRegex(g.UserError, say):
                folder.read(saved)

    def test_the_value_crosses_processes_unchanged(self):
        m = make(self.ctx, metallic=picture(value=0.5), tiling=2)
        bundle = to_bundle(m)
        self.assertEqual(bundle.kind, "graft.media.material")
        back = from_bundle(bundle.kind, bundle.tensors, bundle.meta)
        self.assertIsInstance(back, Material)
        self.assertEqual((back.tiling, sorted(back.maps)), (2, sorted(m.maps)))
        self.assertTrue(all(torch.equal(back.maps[k], m.maps[k]) for k in m.maps))


if __name__ == "__main__":
    unittest.main()
