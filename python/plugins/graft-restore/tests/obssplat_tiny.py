"""Tiny ObsSplat of our own for the tests: the configuration, random weights as a function of each tensor's name and shape (so the
release's network and ours get the same ones), and the clip the fixture was made from (tests/data/obssplat_release_tiny.safetensors,
written by tests/obssplat_make_fixture.py from the release's own code)."""

from __future__ import annotations

import math
import zlib

import torch

CONFIG = {"feat_ch": 16, "motion_width": 16, "motion_depth": 3, "num_knots": 6, "vis_knots": 4, "payload_ch": 4, "fusion_embed": 8,
          "decoder_width": 16, "decoder_blocks": 2, "raft_iters": 2, "render_chunk": 8}
SEED = 7
CLIP = (5, 16, 24)  # frames, height, width
LONG = 24  # frames of the streamed clip (two windows of 20)
TARGETS = {"x4": ([0, 1, 3], [0.0, 0.5, 0.25], 4), "x8": ([2], [0.75], 8), "x6": ([3], [0.5], 6), "x2": ([1], [0.0], 2)}


def tensor(name: str, shape, dtype: torch.dtype) -> torch.Tensor:
    """The tensor `name` of the tiny model: random, scaled by its fan-in (norm weights near 1, batch-norm variances positive)."""
    gen = torch.Generator().manual_seed(SEED * 1000003 + zlib.crc32(name.encode()))
    if not dtype.is_floating_point:
        return torch.zeros(shape, dtype=dtype)
    r = torch.randn(shape, generator=gen, dtype=torch.float64)
    leaf = name.rsplit(".", 1)[-1]
    if leaf == "running_var":
        out = 1 + 0.1 * r.abs()
    elif leaf == "running_mean":
        out = 0.1 * r
    elif len(shape) >= 2:
        out = r / math.sqrt(math.prod(shape[1:]))
    elif "norm" in name and leaf == "weight":
        out = 1 + 0.1 * r
    else:
        out = 0.05 * r
    return out.to(dtype)


def layout(module: torch.nn.Module) -> str:
    """A hash of the state dict's names and shapes in order (the fixture records the release's)."""
    import hashlib
    import json

    return hashlib.sha256(json.dumps([[k, list(v.shape)] for k, v in module.state_dict().items()]).encode()).hexdigest()


def state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: tensor(k, tuple(v.shape), v.dtype) for k, v in module.state_dict().items()}


def clip(frames: int, height: int, width: int, seed: int = 3) -> torch.Tensor:
    """`[1, T, 3, H, W]` in 0..1: smooth colour fields moving by a pixel or two per frame, with some noise."""
    gen = torch.Generator().manual_seed(seed)
    ys, xs = torch.meshgrid(torch.arange(height, dtype=torch.float32), torch.arange(width, dtype=torch.float32), indexing="ij")
    out = []
    for t in range(frames):
        x, y = xs - 1.3 * t, ys + 0.7 * t
        f = torch.stack([0.5 + 0.4 * torch.sin(x / 3.1 + c) * torch.cos(y / 4.3 - c) for c in range(3)])
        out.append((f + 0.03 * torch.randn(f.shape, generator=gen)).clamp(0, 1))
    return torch.stack(out)[None]


def exposure(frames: int) -> torch.Tensor:
    """(e, known) per frame: known for the even frames."""
    return torch.tensor([[0.5, 1.0] if t % 2 == 0 else [0.0, 0.0] for t in range(frames)], dtype=torch.float32)[None]


def projection(shape, seed: int = 11) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=gen, dtype=torch.float64)


def summary(name: str, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """What the fixture keeps of an output `[N, ...]`: per item a random projection and the mean (float64), and an 8 x 8 crop of the
    last two dimensions of the first, middle and last item."""
    x = x.detach().double()
    h, w = x.shape[-2:]
    y0, x0 = max(0, h // 2 - 4), max(0, w // 2 - 4)
    items = sorted({0, len(x) // 2, len(x) - 1})
    return {f"{name}.proj": (x * projection(x.shape[1:])).flatten(1).sum(1), f"{name}.mean": x.flatten(1).mean(1),
            f"{name}.crop": x[items, ..., y0:y0 + 8, x0:x0 + 8].float().contiguous()}
