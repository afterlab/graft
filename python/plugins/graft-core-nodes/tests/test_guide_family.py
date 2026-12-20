"""The family of docs/porting-a-model.md, step 3, in code: the guide quotes this file, and the shared Sampler runs it here on the CPU.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-core-nodes/tests`."""

from __future__ import annotations

import contextlib
import logging
import unittest
from types import SimpleNamespace

import graft as g
import torch
from graft_core.toolkit.family import FamilySpec, LatentLayout, SamplingDefaults, register_family
from graft_core.toolkit.sampling import expand_batch


class TinyNet(torch.nn.Module):
    """A stand-in for the network of a paper: noisy latent, time and text in, velocity out."""

    def __init__(self, dim: int = 16, channels: int = 4):
        super().__init__()
        self.image_in, self.text_in, self.out = torch.nn.Linear(channels, dim), torch.nn.Linear(dim, dim), torch.nn.Linear(dim, channels)

    def forward(self, x, t, text, mask):
        said = (self.text_in(text) * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return self.out(torch.tanh(self.image_in(x.movedim(1, -1)) + said[:, None, None] + t[:, None, None, None])).movedim(-1, 1)


class TinyNetAdapter:
    """One call of the network for the shared Sampler."""

    reads = ()  # no input of another node: the Sampler then names a node whose input does nothing here

    def __init__(self, module, device, descriptor):
        self.module, self.device = module, device
        self.dtype = torch.bfloat16 if descriptor.get("compute_dtype") == "bf16" else torch.float32

    def __call__(self, x_in, t, entries, extra=None):
        b = x_in.shape[0] // len(entries)  # x_in holds the latent once per entry: [entries * b, C, h, w]
        text = torch.cat([expand_batch(e.cross_attn, b) for e in entries]).to(self.device, self.dtype)
        ones = torch.ones(1, text.shape[1])
        mask = torch.cat([expand_batch(e.extras.get("attention_mask", ones), b) for e in entries]).to(self.device, self.dtype)
        time = t.reshape(1).expand(x_in.shape[0]).to(self.device, self.dtype)  # flow: sigma, 1 = noise, 0 = picture
        return self.module(x_in.to(self.dtype), time, text, mask).float()  # velocity = noise - picture


register_family(FamilySpec(
    arch="acme_tinynet",
    title="TinyNet",
    latent=LatentLayout(kind="image", channels=4, spatial=8, pixel_multiple=8),
    sampling=lambda arch: SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "fixed", "mu": 1.0}, steps=20, cfg=4.0),
    adapter=TinyNetAdapter,
))


def conditioning(tokens: torch.Tensor, mask: torch.Tensor) -> g.ConditioningValue:
    """What the family's encode node returns: the text as [1, L, D], and which tokens count as [1, L]."""
    return g.ConditioningValue("acme_tinynet", entries=[g.CondEntry(cross_attn=tokens, pooled=None, extras={"attention_mask": mask})])


class Models:
    """The model manager as the Sampler sees it: one model, which is loaded."""

    host_copies = None

    def __init__(self, module):
        self.entry = SimpleNamespace(module=module, tier="gpu")

    def materialize(self, handle):
        return self.entry

    @contextlib.contextmanager
    def use(self, *entries, **_):
        yield


class GuideFamily(unittest.TestCase):
    def sample(self, **inputs) -> torch.Tensor:
        from graft_core.sampling.nodes import sampler

        torch.manual_seed(0)
        ctx = SimpleNamespace(
            log=logging.getLogger("graft.test"), models=Models(TinyNet().eval()), device="cpu", memory_mode="auto", oom_retry=False, cancelled=False,
            check_cancelled=lambda: None, progress=lambda *a, **k: None, preview=lambda *a, **k: None,
            noise=lambda seed, shape: torch.randn(shape, generator=torch.Generator().manual_seed(seed)),
            step_callback=lambda total, arch=None: lambda i, x0: None)
        values = {"model": g.ModelHandle({"loader": "acme_tinynet.net", "key": "k", "arch": "acme_tinynet"}, "k", "acme_tinynet"),
                  "positive": conditioning(torch.ones(1, 5, 16), torch.ones(1, 5)), "negative": conditioning(torch.zeros(1, 3, 16), torch.ones(1, 3)),
                  "latent": g.LatentValue(torch.zeros(2, 4, 8, 8), "acme_tinynet"), "seed": 1, "steps": 4, "cfg": 4.0, **inputs}
        for port in sampler.__graft_spec__["inputs"]:
            values.setdefault(port["name"], port.get("default"))
        return sampler(ctx, **values)["latent"].samples

    def test_the_shared_sampler_runs_the_family(self):
        out = self.sample()
        self.assertEqual(tuple(out.shape), (2, 4, 8, 8))
        self.assertTrue(torch.isfinite(out).all())

    def test_masked_tokens_do_not_count(self):
        padded = torch.cat([torch.ones(1, 5, 16), torch.full((1, 4, 16), 9.0)], dim=1)
        same = conditioning(padded, torch.tensor([[1.0] * 5 + [0.0] * 4]))
        self.assertTrue(torch.allclose(self.sample(), self.sample(positive=same), atol=1e-5))
        self.assertFalse(torch.allclose(self.sample(), self.sample(cfg=1.0)))


if __name__ == "__main__":
    unittest.main()
