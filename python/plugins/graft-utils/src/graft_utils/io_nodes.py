"""Compress and Save: write images to the output folder as JPEG, PNG or WebP with a quality setting.

Logic ported from the MIT-licensed isekai-comfy-node pack (see NOTICE).
"""

from __future__ import annotations

from pathlib import Path

import graft as g
from graft import In, Out

from graft_core.toolkit.saving import SAVE_FOLDER, next_path, png_info, safe_prefix
from graft_core.toolkit.images import rgb_of, to_pil
from graft_utils.common import slider

FORMATS = {"jpeg": ("jpg", "image/jpeg"), "png": ("png", "image/png"), "webp": ("webp", "image/webp")}


def save_kwargs(fmt: str, quality: int) -> dict:
    """PNG: quality maps to the zlib level (100 = fastest, 1 = smallest); JPEG: quality; WebP: quality, lossless from 95."""
    if fmt == "png":
        return {"compress_level": max(0, min(9, int((100 - quality) / 11)))}  # no optimize=True: it would force level 9
    if fmt == "jpeg":
        return {"quality": quality, "optimize": True}
    return {"quality": quality, "lossless": quality >= 95}


@g.node(
    id="CompressAndSave", version="1.1", title="Compress and save",
    category="image/io",
    keywords=["jpeg", "webp", "save compressed", "quality", "SaveImage"], description="Save every image of the batch to the output folder as `<filename_prefix>_NNNNN.<ext>` in JPEG, PNG or WebP. Quality is 1-100: "
                "JPEG and WebP quality (WebP is lossless from 95), for PNG it sets the compression effort (100 = fastest and largest, the pixels are never "
                "changed). PNG files embed the run manifest and graph like Save image. Reports every file with its size.",
    inputs=[
        In("images", "Image"),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used.", was=["filename"]),
        SAVE_FOLDER,
        In("format", "String", default="jpeg", choices=list(FORMATS)),
        In("quality", "Int", default=90, min=1, max=100, step=1, widget=slider()),
    ],
    outputs=[Out("files", "List<File<image/*>>"), Out("report", "String")],
    device="cpu", cache="none", output_node=True,
)
def compress_and_save(ctx: g.Context, *, images, filename_prefix, folder="", format, quality) -> dict:
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("Compress and save is an output node; the host gave it no output folder")
    ext, mime = FORMATS[format]
    sub, stem = safe_prefix(filename_prefix, sink.filename_prefix or "graft")
    folder = Path(sink.output_dir) / sub if sub else Path(sink.output_dir)
    kwargs = save_kwargs(format, int(quality))
    if format == "png":
        kwargs["pnginfo"] = png_info(sink.manifest_json, sink.graph_json)
    files, report = [], []
    for i, frame in enumerate(rgb_of(images)):
        ctx.check_cancelled()
        path = next_path(folder, stem, ext)
        to_pil(frame).save(path, format=format.upper(), **kwargs)
        size = path.stat().st_size
        report.append(f"{path.name} ({size / 1024:.2f} KB)")
        ctx.log.info(f"saved {path.name} ({size / 1024:.2f} KB)")
        files.append(ctx.emit_file(path, mime, meta={"width": int(frame.shape[1]), "height": int(frame.shape[0]), "index": i, "bytes": size}))
    return {"files": files, "report": "\n".join(report)}
