"""The toy nodes run end to end on the CPU, with stand-ins for the parts of the context they use: the model manager, noise, steps.

    PYTHONPATH=src python -m unittest discover -s tests
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g
import torch

from example_toy import nodes

PLUGIN = Path(__file__).resolve().parents[1]


class Models:
    """A model manager for tests: keeps what a loader registered and hands the module back. The real one also places it."""

    def __init__(self):
        self.loads = {}

    def get(self, key, *, load, **_):
        self.loads.setdefault(key, SimpleNamespace(key=key, module=load()))
        return self.loads[key]

    def materialize(self, handle):
        return self.loads[handle.key]

    @contextlib.contextmanager
    def use(self, *entries, **_):
        yield


class Ctx:
    """What the toy nodes use of the context. `resolve_model` is the identity: the tests hand over paths."""

    log = logging.getLogger("test")

    def __init__(self):
        self.models = Models()
        self.steps = []

    def resolve_model(self, ref):
        return Path(ref.path)

    def noise(self, seed, shape):
        return torch.randn(shape, generator=torch.Generator().manual_seed(seed))

    def step_callback(self, total, *, arch=None):
        return lambda i, x0: self.steps.append(i)


class ToyNodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        spec = importlib.util.spec_from_file_location("make_weights", PLUGIN / "tools" / "make_weights.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with contextlib.redirect_stdout(io.StringIO()):
            module.main(cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def model(self, ctx, name="toy-denoiser.safetensors"):
        ref = g.ModelFileRef(path=str(self.folder / name), sha256="", name=name, kind="toy_denoiser", arch="toydiff")
        return nodes.load_toy_model(ctx, file=ref)["model"]

    def sample(self, ctx, model, **inputs):
        inputs = {"seed": 1, "steps": 4, "width": 16, "height": 16, "sigma_max": 1.0, "delay_ms": 0, **inputs}
        return nodes.toy_sample(ctx, model=model, **inputs)["image"].tensor

    def test_the_loader_returns_a_handle_that_the_manager_can_rebuild(self):
        ctx = Ctx()
        handle = self.model(ctx)
        self.assertEqual((handle.arch, handle.descriptor["storage"]), ("toydiff", "bf16"))
        self.assertIn(handle.key, ctx.models.loads)

    def test_the_sampler_gives_a_picture_and_reports_every_step(self):
        ctx = Ctx()
        image = self.sample(ctx, self.model(ctx))
        self.assertEqual(image.shape, (1, 16, 16, 3))
        self.assertTrue(torch.isfinite(image).all())
        self.assertEqual(ctx.steps, [0, 1, 2, 3])

    def test_the_same_seed_gives_the_same_picture(self):
        ctx = Ctx()
        model = self.model(ctx)
        self.assertTrue(torch.equal(self.sample(ctx, model), self.sample(ctx, model)))
        self.assertFalse(torch.equal(self.sample(ctx, model), self.sample(ctx, model, seed=2)))

    def test_a_lora_changes_the_picture_and_leaves_the_base_alone(self):
        ctx = Ctx()
        model = self.model(ctx)
        lora = g.ModelFileRef(path=str(self.folder / "toy-palette-lora.safetensors"), sha256="", name="lora", kind="lora", arch="toydiff")
        patched = nodes.load_toy_lora(ctx, model=model, lora=lora, strength=1.0)["model"]
        self.assertEqual(patched.key, model.key)
        self.assertFalse(torch.equal(self.sample(ctx, model), self.sample(ctx, patched)))
        self.assertTrue(torch.equal(self.sample(ctx, model), self.sample(ctx, model)))


if __name__ == "__main__":
    unittest.main()
