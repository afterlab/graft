"""The sampler's live preview finds the tiny HunyuanVideo 1.5 decoder by this family's arch id and decodes a latent of its
shape (32 channels, 16 pixels per latent pixel) with it."""

from __future__ import annotations


def run(family, ctx) -> list[str]:
    import torch
    from graft_worker import taehv

    from graft_hunyuan_video.config import ARCH, LATENT_CHANNELS, SPATIAL

    name = taehv.weight_name(ARCH)
    if name != "taehv1_5":
        return [f"the live preview looks for {name!r} for {ARCH}, not taehv1_5"]
    torch.manual_seed(0)
    net = taehv._build(torch, [8, 8, 8, 8], LATENT_CHANNELS, [1, 2, 2], 2, taehv.SPACE_UP)
    frame = taehv.first_frame(torch, taehv.Decoder(torch, net.state_dict()), torch.randn(1, LATENT_CHANNELS, 2, 3, 5))
    want = (3 * SPATIAL, 5 * SPATIAL, 3)
    return [] if tuple(frame.shape) == want else [f"a 5x3 latent previews as {tuple(frame.shape)}, not {want}"]
