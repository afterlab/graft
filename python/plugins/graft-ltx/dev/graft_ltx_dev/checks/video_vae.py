"""The LTX-2.5 video VAE in pieces gives the result it gives in one pass, on tiny random networks:

- the convolutional encoder and decoder a few frames at a time (what a long or large clip, or a card that also holds the
  transformer, gets), for every chunk length and for clips shorter than the decoder looks ahead;
- both decoders with their weights streamed block by block, as on a card with little free memory;
- the diffusion decoder's neighbourhood attention in blocks against one attention under the mask of the whole grid, with
  windows cut off at the borders, windows larger than the grid, and a batch of two.
"""

from __future__ import annotations

import torch


def _conv() -> list[str]:
    from graft_ltx.vae import conv

    problems = []
    torch.manual_seed(0)
    encoder = conv.Encoder(conv.DEFAULT_ENCODER, base=16, latent=8).eval()
    decoders = [conv.Decoder(conv.DEFAULT_DECODER, 64, latent=8, residual=residual).eval() for residual in (False, True)]
    for latents in (1, 2, 3, 7, 16):
        x = torch.randn(1, 3, (latents - 1) * 8 + 1, 64, 32)
        z = encoder(x)
        for frames in (8, 16, 40):
            got = conv.encode_chunked(encoder, x, frames)
            if got.shape != z.shape or not torch.allclose(got, z, atol=1e-4):
                problems.append(f"encoding {x.shape[2]} frames {frames} at a time differs from one pass")
        for decoder in decoders:
            want = decoder(z)
            for frames in (1, 2, 5):
                got = conv.decode_chunked(decoder, z, frames)
                if got.shape != want.shape or not torch.allclose(got, want, atol=1e-4):
                    problems.append(f"decoding {latents} latent frames {frames} at a time differs from one pass")
    return problems


def _streamed() -> list[str]:
    from graft_worker.models import offload

    from graft_ltx.vae import conv, diffusion

    torch.manual_seed(2)
    plain = conv.Decoder(conv.DEFAULT_DECODER, 256, latent=8).eval()
    config = {"stage_channels": [128, 64, 32, 32, 32], "stage_depths": [2, 1, 1, 1, 2], "head_dim": 16, "patch_size": 4, "in_channels": 8,
              "stage_kernels": [[3, 3, 3]] * 4, "stage5_kernel": [5, 5, 5], "timestep_scale_multiplier": 1000.0, "t_emb_dim": 32,
              "upsamples": [[[1, 2, 2], 2], [[2, 1, 1], 2], [[2, 2, 2], 1], [[2, 2, 2], 1]]}
    diff = diffusion.DiffusionDecoder(config).eval()
    z = torch.randn(1, 8, 5, 3, 3)
    tiles = {"tile": (16, 64, 64), "stride": (8, 32, 32)}
    problems = []
    for name, module, run in (("convolutional", plain, lambda: conv.decode_chunked(plain, z, 2)), ("diffusion", diff, lambda: diff(z)),
                              ("diffusion, in tiles,", diff, lambda: diff.tiled(z, **tiles))):
        want = run()
        blocks = offload._find_blocks(torch, module)
        seen: set[int] = set()
        hooks = [b.register_forward_pre_hook(lambda m, _a: seen.add(id(m))) for b in blocks]
        run()
        for h in hooks:
            h.remove()
        if len(seen) != len(blocks):
            problems.append(f"{name} decoder: {len(blocks) - len(seen)} of {len(blocks)} streamed blocks are never called")
            continue
        handle = offload.install(torch, module, torch.device("cpu"), "cpu", available=0)
        if not torch.allclose(run(), want, atol=1e-5):
            problems.append(f"{name} decoder with streamed weights differs")
        handle.remove()
    return problems


def _windows() -> list[str]:
    from graft_core.components.attention import attention
    from graft_ltx.vae import diffusion

    problems = []
    gen = torch.Generator().manual_seed(1)
    for batch, grid, kernel in ((1, (5, 17, 10), (3, 5, 5)), (2, (9, 12, 13), (11, 11, 11)), (1, (2, 3, 30), (3, 7, 7)), (1, (14, 16, 16), (11, 11, 11))):
        q, k, v = (torch.randn(batch, *grid, 2, 12, generator=gen) for _ in range(3))
        flat = [a.flatten(1, 3).transpose(1, 2) for a in (q, k, v)]
        want = attention(*flat, mask=diffusion.dense_mask(*grid, kernel, q.device), scale=1.0).transpose(1, 2).reshape(batch, *grid, 24)
        got = diffusion.windowed_attend(q, k, v, kernel)
        if got.shape != want.shape or not torch.allclose(got, want, atol=1e-5):
            problems.append(f"neighbourhood attention in blocks differs from the masked one on a grid of {grid}, window {kernel}")
    return problems


def run(family, ctx) -> list[str]:
    if family.NAME != "ltx2":
        return []
    with torch.no_grad():
        return _conv() + _streamed() + _windows()
