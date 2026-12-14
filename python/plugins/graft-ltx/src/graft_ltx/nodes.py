"""LTX-2.5 nodes: the latent upscaler. The VAEs register themselves in the VAE registry on import, so Load VAE, VAE encode /
decode and the audio twins serve them."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_ltx import family as _family  # noqa: F401  (declares the architecture)
from graft_ltx.audio import model as _audio_vae  # noqa: F401  (registers the audio VAE)
from graft_ltx.upscale import model as _up
from graft_ltx.vae import model as _video_vae  # noqa: F401  (registers the video VAE)
from graft_ltx.vae.layout import ARCH

_Z = [-1, 128, 3, 3, 3]
g.model_rule("vae", arch=ARCH, capabilities=["encoder"], description="LTX-2.5 video VAE",
             tensors=[{"name": "encoder.conv_in.conv.weight", "shape": [-1, 48, 3, 3, 3]},
                      {"name": "decoder.conv_in.conv.weight", "shape": [-1, 128, 3, 3, 3]},
                      {"name": "per_channel_statistics.mean-of-means", "shape": [128]}])
g.model_rule("vae", arch=ARCH, capabilities=["encoder"], description="LTX-2.5 video VAE (diffusion decoder)",
             tensors=[{"name": "encoder.conv_in.conv.weight", "shape": [-1, 48, 3, 3, 3]},
                      {"name": "decoder.det_stages.0.0.attn.qkv.weight", "shape": [-1, -1]},
                      {"name": "decoder.diff_blocks.0.attn.qkv.weight", "shape": [-1, -1]}])
g.model_rule("vae", arch=ARCH, capabilities=["encoder"], description="LTX-2.5 audio VAE with vocoder",
             tensors=[{"name": "audio_vae.encoder.conv_in.conv.weight", "shape": [-1, 2, 3, 3]},
                      {"name": "vocoder.vocoder.conv_pre.weight", "shape": [-1, 128, 7]},
                      {"name": "vocoder.bwe_generator.conv_pre.weight", "shape": [-1, 128, 7]}])
g.model_rule("latent_upscaler", arch=ARCH, description="LTX-2.5 latent upscaler",
             tensors=[{"name": "initial_conv.weight", "shape": [-1, 128, 3, 3, 3]},
                      {"name": "final_conv.weight", "shape": [128, -1, 3, 3, 3]}])


@g.node(
    id="LTXLatentUpscale",
    version="1.0",
    title="LTX latent upscale",
    category="video/ltx",
    keywords=["LTXVLatentUpsampler", "latent upsampler", "spatial upscale", "temporal upscale", "ltx", "x2"],
    description="Double an LTX-2.5 video latent with a latent upscaler: the spatial upscaler doubles height and width (run the "
                "second sampling stage at 2x), the temporal one doubles the frames. The latent is denormalised with the VAE's "
                "statistics, upscaled and normalised again, so give the VAE the latent came from.",
    type_params={"A": g.arch()},
    inputs=[
        In("latent", "Latent<A>"),
        In("upscaler", "ModelFile<latent_upscaler>", widget=g.w.model("latent_upscaler")),
        In("vae", "Vae<A>", label="VAE", description="The LTX-2.5 video VAE (only its latent statistics are used)."),
        g.residency_input(),
    ],
    outputs=[Out("latent", "Latent<A>")],
    device="gpu",
    models=["vae"],
)
def ltx_latent_upscale(ctx: g.Context, *, latent: g.LatentValue, upscaler: g.ModelFileRef, vae: g.ModelHandle, residency: str = "auto") -> dict:
    from graft_core.image.tensors import compute_device

    samples = latent.samples
    if samples.ndim == 4:
        samples = samples.unsqueeze(2)
    if samples.ndim != 5 or samples.shape[1] != 128:
        raise g.UserError(f"the LTX latent upscaler takes a video latent [B, 128, F, H, W], got {tuple(latent.samples.shape)}")
    path = Path(ctx.resolve_model(upscaler))
    key = f"graft.ltx.upscaler:{upscaler.sha256 or path}"
    entry = ctx.models.get(key, arch=ARCH, label=upscaler.name or path.name, residency=residency,
                           load=lambda: _load(path))
    vae_entry = ctx.models.materialize(vae)
    device = compute_device(ctx)
    with ctx.models.use(vae_entry):
        mean, std = vae_entry.module.latents_mean.clone(), vae_entry.module.latents_std.clone()
    with ctx.models.use(entry, device=device):
        out = upscale_latent(entry.module, samples, mean, std)
    ctx.log.info("LTX latent upscale: %s -> %s", tuple(samples.shape), tuple(out.shape))
    fps = latent.fps * 2 if getattr(entry.module, "temporal", False) and latent.fps else latent.fps
    return {"latent": g.LatentValue(samples=out.cpu(), arch=latent.arch, fps=fps)}


def _load(path: Path):
    return _up.load(str(path), torch.bfloat16)


def upscale_latent(module, samples: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return _up.upscale(module, samples, mean, std)
