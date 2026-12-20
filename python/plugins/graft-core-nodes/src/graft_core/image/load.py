"""LoadImage: an image file (and an optional painted mask) as an image and a mask."""

from __future__ import annotations

import warnings
from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import In, Out
from PIL import Image, ImageOps

from graft_core.image.encode import to_srgb
from graft_core.image.scale import resize_mask
from graft_core.image.tensors import check_side, pil_to_tensor

MAX_FRAMES = 256


def open_image(path: Path) -> Image.Image:
    """Open an image file; decompression bombs and unreadable files are user errors."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(path)
            if getattr(img, "n_frames", 1) == 1:
                img.load()
        return img
    except (OSError, Image.DecompressionBombError, Image.DecompressionBombWarning, ValueError) as exc:
        raise g.UserError(f"cannot read the image {path.name}: {exc}") from exc


def _alpha(img: Image.Image) -> np.ndarray | None:
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        return np.asarray(img.convert("RGBA").getchannel("A"), dtype=np.float32) / 255.0
    return None


def load_frames(path: Path, *, apply_icc: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
    """`(image [B, H, W, 3], alpha [B, H, W] or None)`; every frame of an animation (up to MAX_FRAMES). A file with an
    embedded colour profile is converted to sRGB unless `apply_icc` is false."""
    img = open_image(path)
    frames, alphas, size = [], [], None
    for i in range(min(getattr(img, "n_frames", 1), MAX_FRAMES)):
        img.seek(i)
        frame = ImageOps.exif_transpose(img.copy())
        if apply_icc:
            frame = to_srgb(frame)
        if size is None:
            size = frame.size
        elif frame.size != size:
            break
        frames.append(pil_to_tensor(frame))
        a = _alpha(frame)
        alphas.append(None if a is None else torch.from_numpy(a))
    if size is None:
        raise g.UserError(f"{path.name} holds no frames")
    check_side(*size, what=path.name)
    alpha = torch.stack(alphas) if all(a is not None for a in alphas) else None
    return torch.stack(frames), alpha


def load_painted_mask(path: Path) -> torch.Tensor:
    """A painted mask PNG as `[1, H, W]`: its alpha when it has transparency (painted = opaque), else its luminance."""
    img = open_image(path)
    a = _alpha(img)
    if a is not None and float(a.min()) < 1.0:
        return torch.from_numpy(a).unsqueeze(0)
    return torch.from_numpy(np.asarray(img.convert("L"), dtype=np.float32) / 255.0).unsqueeze(0)


@g.node(
    id="LoadImage",
    version="1.1",
    title="Load image",
    category="image/io",
    keywords=["LoadImage", "open image", "import image"],
    description="Read an image file. The mask comes from the painted mask file when there is one (painted or white = "
                "selected). Otherwise mask_from decides: 'alpha' returns the file's alpha (1 = opaque, 1 everywhere when "
                "the file has none), so a saved transparent PNG loads back as the same image and mask pair; 'selection' "
                "returns transparent = selected, empty when there is no transparency. AVIF, TIFF and 16-bit grayscale files load too "
                "(16-bit colour PNG and TIFF are read at 8 bits).",
    inputs=[
        In("file", "File<image/*>", widget=g.w.image()),
        In("mask_file", "File<image/png>", optional=True, widget=g.w.mask_painter("file")),
        In("icc", "String", default="convert to sRGB", choices=["convert to sRGB", "ignore"], advanced=True,
           description="convert to sRGB: a file with an embedded colour profile (AdobeRGB, Display P3, CMYK, ...) is converted so it "
                       "looks the same as in other viewers. ignore: use the stored values as they are."),
        In("mask_from", "String", default="alpha", choices=["alpha", "selection"], advanced=True,
           description="alpha: the file's alpha as the mask (1 = opaque). selection: transparent pixels are selected."),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask")],
    device="cpu",
    comfy=g.comfy("LoadImage", inputs={"image": "file"}, outputs=["image", "mask"], widgets=["file", "~upload"]),
)
def load_image(ctx: g.Context, *, file, mask_file, mask_from="alpha", icc="convert to sRGB") -> dict:
    image, alpha = load_frames(Path(file.path), apply_icc=icc != "ignore")
    b, h, w, _ = image.shape
    if mask_file is not None:
        mask = load_painted_mask(Path(mask_file.path))
        if tuple(mask.shape[1:]) != (h, w):
            mask = resize_mask(mask, w, h)
        mask = mask.expand(b, h, w).contiguous()
    elif mask_from == "alpha":
        mask = alpha if alpha is not None else torch.ones(b, h, w)
    elif alpha is not None:
        mask = 1.0 - alpha
    else:
        mask = torch.zeros(b, h, w)
    return {"image": g.ImageValue(image), "mask": g.MaskValue(mask)}
