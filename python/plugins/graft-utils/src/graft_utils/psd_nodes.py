"""Save layers as PSD and Load PSD: Photoshop files with one RGBA pixel layer per image (Qwen-Image-Layered output and the like)."""

from __future__ import annotations

from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_core.toolkit.saving import SAVE_FOLDER, next_path, safe_prefix
from graft_utils import psd

MIME = "image/vnd.adobe.photoshop"


def _to_u8(t: torch.Tensor) -> np.ndarray:
    return (t.detach().float().clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


@g.node(
    id="SaveLayersPSD", version="1.1", title="Save layers as PSD",
    category="image/io",
    keywords=["psd", "photoshop", "layers", "layered", "qwen image layered", "save layers"],
    description="Write a list of RGBA layers (for example from Qwen-Image-Layered decode) to a .psd file, one pixel layer each, "
                "top layer first, with the names you give. Pass the layers' alphas when the images carry only RGB. Offsets place "
                "layers of different sizes on the canvas; without them every layer sits at the top left. The canvas is the largest "
                "extent unless you set a size. Opens in Photoshop, Krita, GIMP, Affinity and Photopea.",
    inputs=[
        In("layers", "List<Image>", description="Top layer first."),
        In("alphas", "List<Mask>", optional=True, description="One alpha per layer (1 = opaque); overrides any alpha in the images."),
        In("names", "List<String>", optional=True, description="Layer names; missing ones become 'Layer N'."),
        In("offsets_x", "List<Int>", optional=True, advanced=True),
        In("offsets_y", "List<Int>", optional=True, advanced=True),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used.", was=["filename"]),
        SAVE_FOLDER,
        In("width", "Int", default=0, min=0, max=psd.MAX_SIDE, advanced=True, description="Canvas width; 0 = fit the layers."),
        In("height", "Int", default=0, min=0, max=psd.MAX_SIDE, advanced=True, description="Canvas height; 0 = fit the layers."),
    ],
    outputs=[Out("file", "File<image/vnd.adobe.photoshop>"), Out("report", "String")],
    device="cpu", cache="none", output_node=True,
)
def save_layers_psd(ctx: g.Context, *, layers, alphas, names, offsets_x, offsets_y, filename_prefix, folder="", width, height) -> dict:
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("Save layers as PSD is an output node; the host gave it no output folder")
    if not layers:
        raise g.UserError("Save layers as PSD needs at least one layer")
    out: list[psd.PsdLayer] = []
    for i, img in enumerate(layers):
        ctx.check_cancelled()
        t = img.tensor if isinstance(img, g.ImageValue) else img
        if t.ndim == 4:
            t = t[0]
        if t.ndim != 3 or t.shape[-1] < 3:
            raise g.UserError(f"layer {i + 1} must be an image [height, width, 3 or 4]")
        rgb = _to_u8(t[..., :3])
        if alphas is not None and i < len(alphas):
            m = alphas[i].tensor if isinstance(alphas[i], g.MaskValue) else alphas[i]
            m = m[0] if m.ndim == 3 else m
            if tuple(m.shape) != tuple(t.shape[:2]):
                raise g.UserError(f"alpha {i + 1} is {m.shape[1]}x{m.shape[0]} but layer {i + 1} is {t.shape[1]}x{t.shape[0]}")
            a = _to_u8(m)
        elif t.shape[-1] == 4:
            a = _to_u8(t[..., 3])
        else:
            a = np.full(rgb.shape[:2], 255, np.uint8)
        name = str(names[i]) if names is not None and i < len(names) and str(names[i]).strip() else f"Layer {i + 1}"
        left = int(offsets_x[i]) if offsets_x is not None and i < len(offsets_x) else 0
        top = int(offsets_y[i]) if offsets_y is not None and i < len(offsets_y) else 0
        out.append(psd.PsdLayer(name, left, top, np.concatenate([rgb, a[..., None]], axis=-1)))
    w = int(width) or max(max(l.left, 0) + l.rgba.shape[1] for l in out)
    h = int(height) or max(max(l.top, 0) + l.rgba.shape[0] for l in out)
    sub, stem = safe_prefix(filename_prefix, sink.filename_prefix or "graft")
    folder = Path(sink.output_dir) / sub if sub else Path(sink.output_dir)
    path = next_path(folder, stem, "psd")
    try:
        psd.write_psd(path, out, w, h)
    except ValueError as e:
        raise g.UserError(str(e)) from e
    size = path.stat().st_size
    ctx.log.info(f"saved {path.name} ({len(out)} layers, {size / 1024:.2f} KB)")
    f = ctx.emit_file(path, MIME, meta={"width": w, "height": h, "layers": len(out), "bytes": size})
    return {"file": f, "report": f"{path.name} ({len(out)} layers, {w}x{h}, {size / 1024:.2f} KB)"}


@g.node(
    id="LoadPSD", version="1.0", title="Load PSD",
    category="image/io",
    keywords=["psd", "photoshop", "layers", "import psd", "open psd"],
    description="Read a .psd file into its pixel layers, top layer first: the RGB image of each layer, its alpha (1 = opaque), its "
                "name and its position on the canvas. Groups and adjustment layers are skipped. A file without layers gives its "
                "flattened image as one layer. 8 and 16 bit RGB or grayscale files load; layer sizes can differ, so use the offsets "
                "to place them.",
    inputs=[In("file", "File<image/vnd.adobe.photoshop>", widget=g.w.file("psd"))],
    outputs=[Out("layers", "List<Image>"), Out("alphas", "List<Mask>"), Out("names", "List<String>"),
             Out("offsets_x", "List<Int>"), Out("offsets_y", "List<Int>"),
             Out("width", "Int"), Out("height", "Int"), Out("count", "Int")],
    device="cpu",
)
def load_psd(ctx: g.Context, *, file) -> dict:
    try:
        layers, w, h = psd.read_psd(Path(file.path))
    except (psd.PsdError, ValueError, OSError) as e:
        raise g.UserError(f"cannot read the PSD: {e}") from e
    imgs = [g.ImageValue(torch.from_numpy(l.rgba[..., :3].astype(np.float32) / 255.0)[None].contiguous()) for l in layers]
    masks = [g.MaskValue(torch.from_numpy(l.rgba[..., 3].astype(np.float32) / 255.0)[None].contiguous()) for l in layers]
    return {"layers": imgs, "alphas": masks, "names": [l.name for l in layers],
            "offsets_x": [l.left for l in layers], "offsets_y": [l.top for l in layers],
            "width": w, "height": h, "count": len(layers)}
