"""Info nodes: sizes and counts of an image, a mask or a latent as plain numbers."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.image.tensors import mask_of

SPATIAL_DEFAULT = 8  # pixels per latent cell when the architecture's layout is not registered


def _layout(arch: str):
    """The architecture's `LatentLayout` when the family registry knows it, else None."""
    try:
        from graft_core.family.registry import family_for

        layout = family_for(arch).latent
        return layout(arch) if callable(layout) else layout
    except Exception:  # noqa: BLE001 - no registry in this build, or an architecture it does not know
        return None


@g.node(
    id="ImageInfo",
    version="1.0",
    title="Image info",
    category="image/info",
    keywords=["image size", "width height", "dimensions", "get size", "image batch size"],
    description="The width, height, batch size and channel count of an image, as numbers to wire into other nodes.",
    inputs=[In("image", "Image")],
    outputs=[Out("width", "Int"), Out("height", "Int"), Out("batch", "Int"), Out("channels", "Int")],
    device="cpu",
)
def image_info(ctx: g.Context, *, image) -> dict:
    t = image.tensor if isinstance(image, g.ImageValue) else image
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.ndim != 4:
        raise g.UserError(f"image must have shape [batch, height, width, channels], got {tuple(t.shape)}")
    b, h, w, c = t.shape
    return {"width": int(w), "height": int(h), "batch": int(b), "channels": int(c)}


@g.node(
    id="MaskInfo",
    version="1.0",
    title="Mask info",
    category="mask/info",
    keywords=["mask size", "width height", "dimensions", "mask batch size"],
    description="The width, height and batch size of a mask, as numbers to wire into other nodes.",
    inputs=[In("mask", "Mask")],
    outputs=[Out("width", "Int"), Out("height", "Int"), Out("batch", "Int")],
    device="cpu",
)
def mask_info(ctx: g.Context, *, mask) -> dict:
    b, h, w = mask_of(mask).shape
    return {"width": int(w), "height": int(h), "batch": int(b)}


@g.node(
    id="LatentInfo",
    version="1.0",
    title="Latent info",
    category="latent/info",
    keywords=["latent size", "width height", "dimensions", "frames", "seconds", "latent batch size"],
    description="The size of a latent in pixels, its batch size, channel count and architecture. Video and audio latents "
                "also report their frame count and length in seconds, read from the architecture's latent layout "
                "(frames and seconds are 0 for a still-image latent; seconds is 0 when the layout has no frame rate).",
    type_params={"A": g.arch()},
    inputs=[In("latent", "Latent<A>")],
    outputs=[
        Out("width", "Int", label="pixel width"),
        Out("height", "Int", label="pixel height"),
        Out("batch", "Int"),
        Out("frames", "Int"),
        Out("seconds", "Float"),
        Out("channels", "Int"),
        Out("arch", "String"),
    ],
    device="cpu",
)
def latent_info(ctx: g.Context, *, latent: g.LatentValue) -> dict:
    s = latent.samples
    if s.ndim < 3:
        raise g.UserError(f"the latent has shape {tuple(s.shape)}; expected [batch, channels, ...]")
    layout = _layout(latent.arch)
    spatial = getattr(layout, "spatial", None) or SPATIAL_DEFAULT
    kind = getattr(layout, "kind", "video" if s.ndim == 5 else "image")
    width, height = (int(s.shape[-1]) * spatial, int(s.shape[-2]) * spatial) if s.ndim >= 4 else (0, 0)
    frames, seconds = 0, 0.0
    if s.ndim == 5:
        cells = int(s.shape[2])
        temporal = getattr(layout, "temporal", 1) or 1
        frames = (cells - 1) * temporal + 1 if getattr(layout, "frames_rule", None) else cells * temporal
        fps = getattr(layout, "fps", None)
        seconds = frames / fps if fps else 0.0
    elif s.ndim == 3 or kind == "audio":
        rate = getattr(layout, "audio_rate", None)
        frames = int(s.shape[-1])
        seconds = frames / rate if rate else 0.0
    return {"width": width, "height": height, "batch": int(s.shape[0]), "frames": frames, "seconds": float(seconds),
            "channels": int(s.shape[1]), "arch": latent.arch}
