"""The TiledUpscale node (node-catalog.md section 2, rules in 4.7)."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.image.tensors import rgb_of
from graft_core.sampling.samplers import SAMPLERS
from graft_core.sampling.schedulers import SCHEDULERS
from graft_core.tiled.grid import SEAM_MODES
from graft_core.tiled.run import Settings, tiled_upscale


@g.node(
    id="TiledUpscale",
    version="1.1",
    title="Tiled upscale",
    category="image/upscale",
    keywords=["UltimateSDUpscale", "ultimate sd upscale", "sd upscale", "tiled diffusion", "upscale in tiles"],
    description="Upscale an image and re-render it tile by tile at a low denoise (Ultimate-SD-Upscale style): each tile "
                "with its context goes through VAE encode, the sampler and VAE decode and is pasted back with a feathered "
                "mask. Seam fix modes re-render the tile boundaries afterwards: band (a strip along each seam), "
                "half_tile (tiles centred on the seams), half_tile_intersections (plus tiles on the crossings). "
                "Tile k uses seed + k.",
    type_params={"A": g.arch()},
    inputs=[
        In("image", "Image"),
        In("model", "Model<A>"),
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>", optional=True),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("upscale_model", "Opaque<graft.core.upscale_model>", optional=True,
           description="Upscales first (then Lanczos to the exact size); without it the image is scaled with Lanczos."),
        In("upscale_by", "Float", default=2.0, min=1.0, max=8.0, step=0.05),
        In("tile_width", "Int", default=1024, min=256, max=4096, step=8),
        In("tile_height", "Int", default=1024, min=256, max=4096, step=8),
        In("tile_padding", "Int", default=32, min=0, max=512, step=8, description="Context rendered around every tile."),
        In("mask_blur", "Int", default=8, min=0, max=128, description="Feather width of the paste (capped at the padding)."),
        In("seam_fix", "String", default="none", choices=SEAM_MODES),
        In("seam_fix_denoise", "Float", default=0.35, min=0.0, max=1.0, step=0.01),
        In("seam_fix_width", "Int", default=64, min=8, max=512, step=8, description="Strip width of the band mode."),
        In("seam_fix_padding", "Int", default=32, min=0, max=512, step=8),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("steps", "Int", default=20, min=1, max=200, widget=g.w.slider()),
        In("cfg", "Float", label="CFG", default=6.0, min=0.0, max=30.0, step=0.1,
           description="Classifier-free guidance scale, the same for every model: 1 runs one pass and does not read the negative prompt."),
        In("sampler", "String", default="dpmpp_2m", choices=list(SAMPLERS), plugin_choices="samplers"),
        In("scheduler", "String", default="karras", choices=list(SCHEDULERS)),
        In("denoise", "Float", default=0.35, min=0.0, max=1.0, step=0.01),
        In("tiled_decode", "Bool", default=False, widget=g.w.toggle(), advanced=True, description="Decode each tile with the VAE's own tiling (less memory)."),
    ],
    outputs=[Out("image", "Image")],
    device="gpu",
    models=["model", "vae", "upscale_model"],
    chain=True,
    cache="disk",
)
def tiled_upscale_node(ctx: g.Context, *, image, model, positive, negative, vae, upscale_model, upscale_by, tile_width, tile_height,
                       tile_padding, mask_blur, seam_fix, seam_fix_denoise, seam_fix_width, seam_fix_padding, seed, steps, cfg,
                       sampler, scheduler, denoise, tiled_decode) -> dict:
    settings = Settings(upscale_by=upscale_by, tile_width=tile_width, tile_height=tile_height, tile_padding=tile_padding,
                        mask_blur=mask_blur, seam_fix=seam_fix, seam_fix_denoise=seam_fix_denoise, seam_fix_width=seam_fix_width,
                        seam_fix_padding=seam_fix_padding, seed=seed, steps=steps, cfg=cfg, sampler=sampler,
                        scheduler=scheduler, denoise=denoise)
    out = tiled_upscale(ctx, image=rgb_of(image), model=model, positive=positive, negative=negative, vae=vae,
                        upscale_model=upscale_model, tiled_decode=tiled_decode, s=settings)
    return {"image": g.ImageValue(out)}
