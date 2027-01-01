"""Wan MAGREF reference to video: the conditioning node. The model is the Wan 2.1 I2V 14B layout (Load Wan model); the
latent, sampler and decoder are the shared ones."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.components.vae.registry import vae_for
from graft_core.families.wan.adapter import CLIP_KEY, CONCAT_KEY
from graft_core.families.wan.magref import compose
from graft_core.families.wan.nodes import _clip_descriptor, clip_features
from graft_core.family.descriptor import handle
from graft_core.family.latent import latents_to_frames, shape_for
from graft_core.family.registry import find_family
from graft_core.sampling.settings import with_inputs

FPS = 16.0
SHIFT = 3.0  # MAGREF generate.py: sample_shift 3 (the release notes recommend 3 at 480p)


def pictures_of(images: list[g.ImageValue] | g.ImageValue | None) -> list[torch.Tensor]:
    """Every picture of every input, in order (a batch counts as several pictures; one unindexed input is a list of one)."""
    if images is None:
        return []
    if isinstance(images, g.ImageValue):
        images = [images]
    return [frame for image in images if image is not None for frame in image.tensor]


def region_frame_mask(region: torch.Tensor, frames: int, latents: int) -> torch.Tensor:
    """The frame mask `[1, 4, T, h, w]`: the latent region mask on pixel frame 0 (folded 4 times into latent frame 0, as
    the reference's I2V mask), 0 on every other frame."""
    lh, lw = region.shape
    m = torch.zeros(1, frames, lh, lw)
    m[:, 0] = region
    m = torch.cat([m[:, :1].repeat(1, 4, 1, 1), m[:, 1:]], dim=1)
    return m.view(1, latents, 4, lh, lw).transpose(1, 2).contiguous()


@g.node(
    id="WanMagrefToVideo",
    references=g.refs.slots(picture=["references"]),
    version="1.1",
    title="Wan MAGREF reference to video",
    category="conditioning/video",
    keywords=["MAGREF", "magref", "reference to video", "subject to video", "multi subject", "any reference", "subject consistency",
              "character reference", "wan"],
    description="Reference-to-video conditioning for Wan MAGREF (a Wan 2.1 I2V 14B model: load it with Load Wan model). Up to "
                "eight subject pictures (people, objects, a background) are laid out on one white canvas at the video size, "
                "in the order given, each scaled to fit its block with white padding; the canvas is encoded as the first "
                "frame with the region mask of the pictures, and its CLIP ViT-H features feed the image branch, on both "
                "prompts. Describe how the subjects appear and move in the prompt. The latent is the clip to sample.",
    type_params={"A": g.arch()},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>"),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("clip_vision", "ModelFile<clip_vision>", label="CLIP vision", widget=g.w.model("clip_vision"),
           description="CLIP ViT-H/14 (clip_vision_h), as for Wan 2.1 image to video."),
        In("references", "Image", variadic=(1, compose.MAX_PICTURES),
           description="Subject pictures, at most 8 in all (a batch counts as several); a transparent background is made white."),
        In("width", "Int", default=832, min=32, max=4096, step=16),
        In("height", "Int", default=480, min=32, max=4096, step=16),
        In("frames", "Int", default=81, min=1, max=1025, step=4, description="Pixel frames (4n+1).", was=["length"]),
        In("batch", "Int", default=1, min=1, max=16, advanced=True),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>"), Out("latent", "Latent<A>"),
             Out("canvas", "Image", label="reference canvas")],
    device="gpu",
    models=["vae", "clip_vision"],
)
def wan_magref_to_video(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, vae: g.ModelHandle,
                        clip_vision: g.ModelFileRef, references: list[g.ImageValue], width: int, height: int, frames: int,
                        batch: int) -> dict:
    arch = vae.arch
    if arch != "wan21":
        raise g.UserError(f"Wan MAGREF takes the Wan 2.1 VAE (Load VAE with family wan21), got {arch}")
    layout = find_family(arch).layout(arch)
    mult = layout.pixel_multiple
    if width % mult or height % mult:
        raise g.UserError(f"Wan needs sides that are multiples of {mult}, got {width}x{height}")
    pictures = pictures_of(references)
    if not pictures:
        raise g.UserError("Wan MAGREF needs at least one reference picture")
    if len(pictures) > compose.MAX_PICTURES:
        raise g.UserError(f"Wan MAGREF lays out at most {compose.MAX_PICTURES} pictures, got {len(pictures)}")
    shape = tuple(shape_for(layout, batch=batch, width=width, height=height, frames=frames))
    latents, lh, lw = (int(n) for n in shape[2:])
    asked, frames = frames, latents_to_frames(layout, latents)
    if frames != asked:
        ctx.log.info("%d frames rounded down to %d (4n+1)", asked, frames)
    board, region = compose.canvas(pictures, width, height)
    codec = vae_for(vae.descriptor)
    entry = ctx.models.materialize(vae)
    clip = torch.full((frames, height, width, 3), 0.5)  # 0 in the VAE's -1..1 range: the reference's zero frames
    clip[0] = board
    with ctx.models.use(entry):
        y = codec.encode(entry.module, clip.permute(3, 0, 1, 2).unsqueeze(0).contiguous(), check=ctx.check_cancelled).float().cpu()
    del clip
    mask = region_frame_mask(compose.latent_mask(region, layout.spatial)[:lh, :lw], frames, latents)
    extras: dict[str, Any] = {CONCAT_KEY: torch.cat([mask, y[:, :, :latents]], dim=1)}  # [1, 20, T, h, w]
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    cv = ctx.models.materialize(handle(_clip_descriptor(ctx, clip_vision, device)))
    with ctx.models.use(cv, device=device), torch.inference_mode():
        extras[CLIP_KEY] = clip_features(cv.module, board[None])
    ctx.log.info("Wan MAGREF: %d reference picture%s on a %dx%d canvas (%d blocks), %d frames (%d latent frames), region %.0f%% "
                 "of the canvas; sigma shift %g is the release's default at 480p", len(pictures), "" if len(pictures) == 1 else "s",
                 width, height, len(compose.layout(len(pictures), width, height)), frames, latents, 100.0 * float(region.mean()), SHIFT)

    def add(cond: g.ConditioningValue) -> g.ConditioningValue:
        return g.ConditioningValue(arch=cond.arch, entries=[with_inputs(e, "Wan MAGREF reference to video", extras, CONCAT_KEY) for e in cond.entries])

    return {"positive": add(positive), "negative": add(negative),
            "latent": g.LatentValue(samples=torch.zeros(shape), arch=arch, fps=FPS), "canvas": g.ImageValue(tensor=board[None].contiguous())}
