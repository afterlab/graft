"""The tiled upscale itself: scale the image, re-render every tile through VAE encode, sampler and VAE decode,
paste it back feathered, then run the seam-fix passes over the result."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import graft as g
import torch

from graft_core.family.registry import find_family
from graft_core.image.scale import resize_image
from graft_core.image.upscale import release_after_use, upscale_image
from graft_core.latent.nodes import pixel_multiple
from graft_core.loras.engine import use_model
from graft_core.sampling.extensions import Region
from graft_core.sampling.run import Request, sample
from graft_core.tiled.blend import paste_mask, reflect_to_multiple
from graft_core.tiled.grid import Rect, build_passes
from graft_core.tiled.vae import TileCodec


@dataclass
class Settings:
    upscale_by: float
    tile_width: int
    tile_height: int
    tile_padding: int
    mask_blur: int
    seam_fix: str
    seam_fix_denoise: float
    seam_fix_width: int
    seam_fix_padding: int
    seed: int
    steps: int
    cfg: float
    sampler: str
    scheduler: str
    denoise: float


class TileProgress:
    """Wraps the task context so the sampler's per-step progress counts steps over every tile of every pass."""

    def __init__(self, ctx: g.Context, total: int):
        self._ctx, self.total, self.done = ctx, total, 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ctx, name)

    def step_callback(self, total: int, *, arch: str | None = None):
        base = self.done
        self.done = base + total

        def cb(step: int, x0: Any = None) -> None:
            self._ctx.progress(base + step + 1, self.total, "tile")
            self._ctx.check_cancelled()

        return cb


def scaled_base(ctx: g.Context, image: torch.Tensor, factor: float, upscale_model: Any) -> torch.Tensor:
    """The image at `factor` times its size: through the upscale model first when there is one."""
    h, w = image.shape[1:3]
    tw, th = max(1, round(w * factor)), max(1, round(h * factor))
    if upscale_model is not None:
        image = upscale_image(ctx, upscale_model, image, 512, 32)
        release_after_use(ctx, upscale_model)
    return resize_image(image, tw, th, "lanczos")


def render_rect(ctx: Any, codec: TileCodec, model: g.ModelHandle, positive: Any, negative: Any, out: torch.Tensor,
                core: Rect, *, padding: int, render: tuple[int, int], blur: int, fade: str, denoise: float, seed: int, s: Settings) -> None:
    """Re-render one rectangle of `out` (`[H, W, 3]`, edited in place) with `padding` pixels of context, in a crop of at least
    `render` (width, height), and paste it (`fade`: `paste_mask`). The sampler gets the crop as its region in the upscaled frame (control maps given for the whole
    picture are cut to it)."""
    height, width = out.shape[:2]
    crop = core.grown(padding, width, height).at_least(*render, width, height)
    src = out[crop.y : crop.y1, crop.x : crop.x1]
    # Tile sides padded to what the family takes (8 for SD, 16 for 2x2-packed DiTs, 32 for some).
    x, ph, pw = reflect_to_multiple(src.permute(2, 0, 1)[None].contiguous(), pixel_multiple(model.arch))
    latent = g.LatentValue(samples=codec.encode(x), arch=model.arch)
    if any(render):  # only the strip is new: its surroundings stay as they are, so it takes their colours
        hold = torch.zeros(1, 1, *x.shape[2:])
        around = core.grown(padding, width, height)
        hold[..., around.y - crop.y : around.y1 - crop.y, around.x - crop.x : around.x1 - crop.x] = 1.0
        latent.noise_mask = hold
    req = Request(seed=seed, steps=s.steps, cfg=s.cfg, sampler=s.sampler, scheduler=s.scheduler, denoise=denoise)
    region = Region(crop.x, crop.y, crop.w, crop.h, width, height)
    done = sample(ctx, model=model, positive=positive, negative=negative, latent=latent, req=req, region=region)
    rendered = codec.decode(done.samples)[0].permute(1, 2, 0)[: crop.h, : crop.w]
    mask = paste_mask(crop, core, width, height, blur, fade)[..., None]
    out[crop.y : crop.y1, crop.x : crop.x1] = src + (rendered - src) * mask


def tiled_upscale(ctx: g.Context, *, image: torch.Tensor, model: g.ModelHandle, positive: Any, negative: Any, vae: g.ModelHandle,
                  upscale_model: Any, tiled_decode: bool, s: Settings) -> torch.Tensor:
    """`image` `[B, H, W, 3]` to `[B, H', W', 3]` with `H' = round(H * upscale_by)`."""
    if s.upscale_by <= 0:
        raise g.UserError("upscale_by must be greater than 0")
    family = find_family(model.arch)
    if family is not None and family.layout(model.arch).kind != "image":
        raise g.UserError(f"Tiled upscale works on pictures, and {family.title} makes clips: use an upscale node for video")
    base = scaled_base(ctx, image, s.upscale_by, upscale_model)
    b, height, width, _ = base.shape
    passes = build_passes(width, height, s.tile_width, s.tile_height, s.seam_fix, s.seam_fix_width)
    per_frame = sum(len(p.rects) for p in passes)
    ctx.log.info("tiled upscale %dx%d -> %dx%d: %s", image.shape[2], image.shape[1], width, height,
                 ", ".join(f"{p.name} {len(p.rects)}" for p in passes))
    progress = TileProgress(ctx, b * per_frame * s.steps)
    results = []
    codec = TileCodec(progress, vae, tiled_decode=tiled_decode)
    with codec.active(), use_model(ctx, model):
        for i in range(b):
            out = base[i].clone()
            n = 0
            for p in passes:
                denoise = getattr(s, p.denoise_key)
                padding = getattr(s, p.padding_key)
                blur = min(s.mask_blur, padding)
                for rect in p.rects:
                    render_rect(progress, codec, model, positive, negative, out, rect, padding=padding, render=p.render, blur=blur,
                                fade=p.fade, denoise=denoise, seed=s.seed + i * per_frame + n, s=s)
                    n += 1
                    progress.check_cancelled()
                    ctx.preview(g.ImageValue(out[None]))
            results.append(out)
    return torch.stack(results)
