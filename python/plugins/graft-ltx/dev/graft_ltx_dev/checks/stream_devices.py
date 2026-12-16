"""The LTX-2.5 VAEs and the latent upscaler compute on the card when their weights are streamed to it, also with none of
them resident: whole, partly and fully streamed on the stand-in card they give the plain CPU run's result."""

from __future__ import annotations

import torch


def run(family, ctx) -> list[str]:
    if family.NAME != "ltx2":
        return []
    from graft_core_dev.checks.stream_devices import same
    from graft_ltx.audio import model as audio
    from graft_ltx.upscale import model as upscale
    from graft_ltx.vae import model as video

    files, problems = ctx["files"], []
    gen = torch.Generator().manual_seed(1)
    clip, sound = torch.rand(1, 3, 9, 64, 64, generator=gen), torch.randn(1, 2, 9600, generator=gen) * 0.1
    latent, mean, std = torch.randn(1, 128, 2, 2, 2, generator=gen), torch.zeros(128), torch.ones(128)

    def load(module, key: str, **kw):
        return lambda: module.load({"path": str(files[key]), "dtype": "fp32", **kw})

    same(problems, "LTX-2.5 video VAE", load(video, "vae"), lambda m: [z := video.encode(m, clip), video.decode(m, z)])
    same(problems, "LTX-2.5 audio VAE", load(audio, "avae"), lambda m: [z := audio.encode(m, sound), audio.decode(m, z)])
    same(problems, "LTX-2.5 latent upscaler", lambda: upscale.load(str(files["spatial"]), torch.float32), lambda m: upscale.upscale(m, latent, mean, std))
    return problems
