"""Tiny Loxi-Edit of our own for the tests: two experts of a small Wan 2.1 text-to-video network with random weights as a
function of each tensor's name (so the release's network and ours get the same ones), and the inputs of the streaming loop the
fixture was made from (tests/data/loxi_release_tiny.json, written by tests/loxi_make_fixture.py from the release's own code)."""

from __future__ import annotations

import math
import zlib

import torch

CONFIG = dict(dim=64, ffn_dim=128, num_heads=2, num_layers=2, text_dim=32, freq_dim=256, in_dim=16, out_dim=16)
HEIGHT, WIDTH = 32, 48  # pixels: a 4 x 6 latent, 2 x 3 tokens per latent frame
CHUNKS = 9  # starts 0, 2, 3, ..., 9: the cache fills at 5 and shifts from 6 on, three times
CONTEXT_TOKENS = 5
SEED = 43
EXPERTS = ("high", "low")


def tensor(expert: str, name: str, shape) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1000003 * (1 + EXPERTS.index(expert)) + zlib.crc32(name.encode()))
    r = torch.randn(shape, generator=gen, dtype=torch.float64)
    if name.endswith("modulation"):
        out = 0.1 * r
    elif name.endswith((".norm_q.weight", ".norm_k.weight", ".norm3.weight")):
        out = 1 + 0.1 * r
    elif len(shape) >= 2:
        out = r * (0.8 / math.sqrt(math.prod(shape[1:])))
    else:
        out = 0.02 * r
    return out.float()


def state(expert: str, module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: tensor(expert, k, tuple(v.shape)) for k, v in module.state_dict().items()}


def summary(cache: torch.Tensor) -> dict[str, list[float]]:
    """What the fixture keeps of a step's key cache `[layers, 1, N, heads, head_dim]`: per layer a random projection and the mean."""
    gen = torch.Generator().manual_seed(11)
    x = cache.detach().double()
    proj = torch.randn(x.shape[1:], generator=gen, dtype=torch.float64)
    return {"proj": (x * proj).flatten(1).sum(1).tolist(), "mean": x.flatten(1).mean(1).tolist()}


def inputs() -> dict[str, torch.Tensor]:
    """The context, the reference latent and the driving latents (one per chunk, two for the first)."""
    gen = torch.Generator().manual_seed(5)
    h, w = HEIGHT // 8, WIDTH // 8
    return {"context": torch.randn(1, CONTEXT_TOKENS, CONFIG["text_dim"], generator=gen),
            "reference": torch.randn(16, 1, h, w, generator=gen), "driving": torch.randn(16, CHUNKS + 1, h, w, generator=gen)}
