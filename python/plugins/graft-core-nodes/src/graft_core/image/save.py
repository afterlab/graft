"""SaveImage and PreviewImage. A saved PNG carries the run manifest and the resolved graph as two compressed
iTXt chunks (`graft.manifest`, `graft.graph`), so dropping the file on the app restores the workflow."""

from __future__ import annotations

import re
from pathlib import Path

import graft as g
from graft import In, Out
from PIL import Image, PngImagePlugin

from graft_core.image.alpha import fit_alpha
from graft_core.image.tensors import rgb_of, to_pil, to_pil_rgba

MANIFEST_KEY = "graft.manifest"
GRAPH_KEY = "graft.graph"
FORMATS = {"png": ("png", "image/png"), "webp": ("webp", "image/webp"), "jpeg": ("jpg", "image/jpeg")}
_SEGMENT = re.compile(r"[^A-Za-z0-9._ -]+")


# Windows refuses these device names as a file or folder name, with or without an extension (`CON`, `nul.txt`).
_RESERVED = re.compile(r"^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[0-9¹²³]|LPT[0-9¹²³])(?:\..*)?$", re.IGNORECASE)


def _unreserved(segment: str) -> str:
    """`segment` with an underscore in front when Windows would read it as a device name."""
    return f"_{segment}" if _RESERVED.match(segment) else segment


def safe_prefix(prefix: str, fallback: str) -> tuple[str, str]:
    """Split a prefix into a relative sub-folder and a file stem. Only plain segments survive: no drive, no
    absolute root, no `.` or `..`, so a graph can never write outside the output folder."""
    parts = [_SEGMENT.sub("_", s).strip(" .") for s in re.split(r"[\\/]+", prefix or "")]
    parts = [s for s in parts if s]
    if not parts:
        parts = [_SEGMENT.sub("_", fallback).strip(" .") or "image"]
    parts = [_unreserved(s) for s in parts]
    return "/".join(parts[:-1]), parts[-1]


def png_info(manifest_json: str | None, graph_json: str | None) -> PngImagePlugin.PngInfo:
    info = PngImagePlugin.PngInfo()
    for key, text in ((MANIFEST_KEY, manifest_json), (GRAPH_KEY, graph_json)):
        if text:
            info.add_itxt(key, text, zip=True)
    return info


def next_path(folder: Path, stem: str, ext: str) -> Path:
    """The first free `<stem>_NNNNN.<ext>` after the highest existing number; the file is created exclusively."""
    folder.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(stem)}_(\d+)\.{re.escape(ext)}$")
    n = max((int(m.group(1)) for p in folder.iterdir() if (m := pattern.match(p.name))), default=0) + 1
    while True:
        path = folder / f"{stem}_{n:05d}.{ext}"
        try:
            path.touch(exist_ok=False)
            return path
        except FileExistsError:
            n += 1


def _write(img: Image.Image, path: Path, fmt: str, quality: int, info: PngImagePlugin.PngInfo | None, level: int = 6) -> None:
    if fmt == "png":
        img.save(path, "PNG", pnginfo=info, compress_level=level)
    elif fmt == "webp":
        img.save(path, "WEBP", quality=quality, lossless=quality >= 100, method=4)
    else:
        img.save(path, "JPEG", quality=quality, subsampling=0 if quality >= 90 else 2, optimize=True)


@g.node(
    id="SaveImage",
    version="1.0",
    title="Save image",
    category="image/io",
    keywords=["SaveImage", "write image", "export png", "output image"],
    description="Write every image of the batch to the output folder as `<prefix>_NNNNN.<format>`. PNG files embed the "
                "run manifest and the graph (iTXt chunks graft.manifest and graft.graph); webp and jpeg carry no "
                "embedded workflow, only the sidecar manifest the app writes. An alpha mask (1 = opaque) makes png and "
                "webp files transparent; jpeg cannot hold it and ignores it.",
    inputs=[
        In("images", "Image"),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        In("format", "String", default="png", choices=list(FORMATS)),
        In("quality", "Int", default=95, min=1, max=100, advanced=True, description="webp and jpeg quality (100 = lossless webp)."),
        In("alpha", "Mask", optional=True, description="Transparency, 1 = opaque. Saved in png and webp; ignored for jpeg."),
    ],
    outputs=[Out("files", "List<File<image/*>>")],
    device="cpu",
    cache="none",
    output_node=True,
    comfy=g.comfy("SaveImage", inputs={"images": "images"}, outputs=[], widgets=["filename_prefix"]),
)
def save_image(ctx: g.Context, *, images, filename_prefix, format, quality, alpha=None) -> dict:
    if format not in FORMATS:
        raise g.UserError(f"format must be one of {list(FORMATS)}, got {format!r}")
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("SaveImage is an output node; the host gave it no output folder")
    ext, mime = FORMATS[format]
    sub, stem = safe_prefix(filename_prefix, sink.get("filename_prefix") or "graft")
    folder = Path(sink["output_dir"]) / sub if sub else Path(sink["output_dir"])
    info = png_info(sink.get("manifest_json"), sink.get("graph_json")) if format == "png" else None
    batch = rgb_of(images)
    if alpha is not None and format == "jpeg":
        ctx.log.warning("jpeg cannot hold transparency: the alpha mask is ignored (use png or webp)")
        alpha = None
    alphas = None if alpha is None else fit_alpha(alpha, *batch.shape[:3])
    files = []
    for i, frame in enumerate(batch):
        ctx.check_cancelled()
        path = next_path(folder, stem, ext)
        _write(to_pil(frame) if alphas is None else to_pil_rgba(frame, alphas[i]), path, format, quality, info)
        files.append(ctx.emit_file(path, mime, meta={"width": int(frame.shape[1]), "height": int(frame.shape[0]), "index": i}))
    return {"files": files}


@g.node(
    id="PreviewImage",
    version="1.0",
    title="Preview image",
    category="preview",
    keywords=["PreviewImage", "show image", "view image"],
    description="Show images in the viewer without saving them to the output folder (temporary PNG files, no embedded graph).",
    inputs=[In("images", "Image"), In("alpha", "Mask", optional=True, description="Transparency, 1 = opaque; kept in the preview file.")],
    outputs=[Out("files", "List<File<image/png>>")],
    device="cpu",
    cache="none",
    output_node=True,
    comfy=g.comfy("PreviewImage", inputs={"images": "images"}, outputs=[], widgets=[]),
)
def preview_image(ctx: g.Context, *, images, alpha=None) -> dict:
    batch = rgb_of(images)
    alphas = None if alpha is None else fit_alpha(alpha, *batch.shape[:3])
    files = []
    for i, frame in enumerate(batch):
        ctx.check_cancelled()
        path = ctx.temp_path(".png")
        (to_pil(frame) if alphas is None else to_pil_rgba(frame, alphas[i])).save(path, "PNG", compress_level=1)
        files.append(ctx.emit_file(path, "image/png", meta={"width": int(frame.shape[1]), "height": int(frame.shape[0]), "index": i}))
    return {"files": files}
