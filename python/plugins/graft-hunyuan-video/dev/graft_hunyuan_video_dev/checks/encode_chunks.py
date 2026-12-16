"""A clip encoded in time chunks gives the latents of the whole clip: the latents a chunk starts over with (its first one holds one
frame, not four) come from the chunk before."""

from __future__ import annotations


def run(family, ctx) -> list[str]:
    import torch
    from torch import nn

    from graft_hunyuan_video import vae

    class Encoder(nn.Module):
        """Each latent is the mean of its frames, the first of a call is marked."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            frames = (x[:, :1, :, ::16, ::16] + 1) / 2
            rest = frames[:, :, 1:].unflatten(2, (-1, 4)).mean(3)
            return torch.cat([frames[:, :, :1] - 1000, rest], dim=2).expand(-1, 64, -1, -1, -1)

    module = nn.Module()
    module.encoder, module.decoder = Encoder(), nn.Linear(1, 1)
    clip = torch.arange(121.0).view(1, 1, -1, 1, 1).expand(1, 3, -1, 32, 32)
    whole = vae.encode(module, clip, temporal_chunk=31)
    problems = []
    for chunk in (16, 8, 5):
        got = vae.encode(module, clip, temporal_chunk=chunk)
        if got.shape != whole.shape or not torch.allclose(got, whole):
            problems.append(f"121 frames in chunks of {chunk} latent frames are not the latents of the whole clip")
    return problems
