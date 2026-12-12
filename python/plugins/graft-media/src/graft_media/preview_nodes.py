"""PreviewMask and PreviewLatent: PNG previews of masks (plain or tinted over an image) and of latents (no VAE)."""

from __future__ import annotations

from pathlib import Path

import graft as lx
import numpy as np
import torch
from graft import In, Out
from graft_worker import preview as wpreview
from PIL import Image

from graft_core.image.tensors import MAX_SIDE, check_side, mask_of, rgb_of
from graft_media import common

LATENT_SCALE = 8  # latent cell to pixels (both SDXL and FLUX use an 8x VAE)


def parse_color(text: str) -> tuple[float, float, float, float]:
    """`#RGB`, `#RRGGBB` or `#RRGGBBAA` as 0..1 floats (alpha 1 when absent)."""
    h = text.strip().lstrip("#")
    if len(h) in (3, 4):
        h = "".join(c * 2 for c in h)
    if len(h) not in (6, 8) or any(c not in "0123456789abcdefABCDEF" for c in h):
        raise lx.UserError(f"color {text!r} is not #RRGGBB or #RRGGBBAA")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in range(0, len(h), 2)]
    return (vals[0], vals[1], vals[2], vals[3] if len(vals) == 4 else 1.0)


def emit_png(ctx: lx.Context, img: Image.Image, role: str) -> lx.FileValue:
    path = ctx.temp_path(".png")
    img.save(path, "PNG", compress_level=1)
    return ctx.emit_file(path, "image/png", meta={"mime": "image/png", "width": img.width, "height": img.height, "role": role})


def png_of(array: np.ndarray, mode: str) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(array), mode)


def u8(t: torch.Tensor) -> np.ndarray:
    return (t.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


@lx.node(
    id="PreviewMask",
    version="1.0",
    title="Preview mask",
    category="preview",
    keywords=["MaskPreview", "show mask", "view mask"],
    description="Show a mask as an 8-bit grayscale PNG (white = 1), or, in overlay mode, as the image with the mask tinted on top "
                "(the colour's alpha scales the tint). Masks of a different size than the image are resized to it; a batch of one repeats.",
    inputs=[
        In("mask", "Mask"),
        In("image", "Image", optional=True, description="The picture the overlay is drawn on; required by overlay mode."),
        In("mode", "String", default="mask", choices=["mask", "overlay"]),
        In("color", "String", default="#FF3B30AA", widget=lx.w.color(alpha=True), description="Overlay tint, #RRGGBBAA."),
    ],
    outputs=[Out("files", "List<File<image/png>>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def preview_mask(ctx: lx.Context, *, mask, image, mode, color) -> dict:
    m = mask_of(mask).cpu()
    if mode == "mask":
        check_side(m.shape[2], m.shape[1], "the mask")
        return {"files": [emit_png(ctx, png_of(u8(m[i]), "L"), "mask") for i in range(m.shape[0])]}
    if image is None:
        raise lx.UserError("PreviewMask overlay mode needs an image: connect `image` or switch mode to mask")
    img = rgb_of(image).cpu()
    r, g, b, a = parse_color(color)
    n = max(m.shape[0], img.shape[0])
    tint = torch.tensor([r, g, b])
    files = []
    for i in range(n):
        base, mi = img[min(i, img.shape[0] - 1)], m[min(i, m.shape[0] - 1)]
        if mi.shape != base.shape[:2]:
            mi = torch.nn.functional.interpolate(mi[None, None], size=base.shape[:2], mode="bilinear", align_corners=False)[0, 0]
        k = (mi.clamp(0, 1) * a).unsqueeze(-1)
        files.append(emit_png(ctx, png_of(u8(base * (1 - k) + tint * k), "RGB"), "overlay"))
    return {"files": files}


def _ensure_matrices(arch: str) -> None:
    """The worker loads each plugin's `preview_matrices.json` at init; outside a worker (a gate) load the core pack's file."""
    if wpreview.matrix_for(arch) is not None:
        return
    import graft_core

    wpreview.load_matrices(Path(graft_core.__file__).resolve().parents[2])


@lx.node(
    id="PreviewLatent",
    version="1.0",
    title="Preview latent",
    category="preview",
    keywords=["LatentPreview", "show latent"],
    description="A fast approximate picture of a latent, with no VAE: the architecture's latent-to-RGB map (the core pack's fitted "
                "preview maps), enlarged 8x with bilinear filtering. Colours and detail are approximate; use a VAE decode for the real image. "
                "An architecture without a map shows structure only.",
    inputs=[In("latent", "Latent<A>")],
    outputs=[Out("files", "List<File<image/png>>")],
    type_params={"A": lx.arch()},
    device="cpu",
    cache="none",
    output_node=True,
)
def preview_latent(ctx: lx.Context, *, latent) -> dict:
    s = latent.samples
    if s.ndim != 4:
        raise lx.UserError(f"latent must be [batch, channels, height, width], got {tuple(s.shape)}")
    _ensure_matrices(latent.arch)
    w, h = s.shape[3] * LATENT_SCALE, s.shape[2] * LATENT_SCALE
    check_side(w, h, "the preview")
    files = []
    for i in range(s.shape[0]):
        lw, lh, raw = wpreview.latent_rgb(s[i : i + 1], latent.arch, MAX_SIDE)
        small = Image.frombytes("RGB", (lw, lh), raw)
        files.append(emit_png(ctx, small.resize((lw * LATENT_SCALE, lh * LATENT_SCALE), Image.Resampling.BILINEAR), "latent_preview"))
    return {"files": files}
