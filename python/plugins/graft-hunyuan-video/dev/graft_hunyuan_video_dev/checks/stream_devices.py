"""The HunyuanVideo 1.5 VAE computes on the card when its weights are streamed to it, also with none of them resident:
whole, partly and fully streamed on the stand-in card it gives the plain CPU run's result."""

from __future__ import annotations

import torch


def run(family, ctx) -> list[str]:
    if family.NAME != "hunyuan_video15":
        return []
    from graft_core_dev.checks.stream_devices import same
    from graft_hunyuan_video import vae

    problems: list[str] = []
    clip = torch.rand(1, 3, 5, 32, 32, generator=torch.Generator().manual_seed(1))
    same(problems, "HunyuanVideo 1.5 VAE", lambda: family._tiny_vae(1).eval().requires_grad_(False),
         lambda m: [z := vae.encode(m, clip), vae.decode(m, z)])
    return problems
