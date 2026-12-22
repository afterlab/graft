"""Load splat, Save splat, Preview splat and Render splat: 3D Gaussian splats in and out of a workflow."""

from __future__ import annotations

import math
from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_3d.splat import rasterize
from graft_3d.splat.ply import PlyError, read_ply, write_ply
from graft_3d.splat.spz import SpzError, read_spz, write_spz
from graft_3d.splat.value import KIND, MIME, Splat
from graft_core.toolkit.saving import SAVE_FOLDER, next_path, safe_prefix

SPLAT = f"Opaque<{KIND}>"
SPLAT_FILE = f"File<{MIME}>"
FORMATS = ("ply", "spz")


def read_splat(path: Path) -> Splat:
    """A .ply or .spz file, told apart by its first bytes (the extension can be wrong)."""
    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(4)
    if head.startswith(b"ply"):
        return read_ply(path)
    if head[:2] == b"\x1f\x8b":
        return read_spz(path)
    raise g.UserError(f"{path.name} is neither a PLY nor an SPZ splat")


def write_splat(splat: Splat, path: Path, format: str) -> Path:
    return write_ply(splat, path) if format == "ply" else write_spz(splat, path)


def file_meta(splat: Splat, path: Path, **more) -> dict:
    return {"mime": MIME, "count": splat.count, "sh_degree": splat.sh_degree, "axes": splat.axes, "up": list(splat.up),
            "format": path.suffix.lstrip("."), "bytes": path.stat().st_size, **more}


def _hex(color: str) -> tuple[float, float, float]:
    c = color.lstrip("#")
    if len(c) not in (6, 8):
        raise g.UserError(f"background must be #RRGGBB, got {color!r}")
    return tuple(int(c[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _device(ctx: g.Context) -> torch.device:
    return torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")


@g.node(
    id="LoadSplat",
    version="1.0",
    title="Load splat",
    category="3d/splat",
    keywords=["gaussian splat", "3dgs", "ply", "spz", "open splat", "import splat"],
    description="Read 3D Gaussians from a standard 3DGS binary PLY (the INRIA layout) or an SPZ file. A PLY is read in OpenCV axes "
                "(as 3DGS training writes them) unless Graft's own comment in it says otherwise; an SPZ is read in OpenGL axes, "
                "as the format stores them. A mesh or point-cloud PLY, or a damaged file, is refused with the reason.",
    inputs=[In("file", SPLAT_FILE, widget=g.w.file(*FORMATS), extensions=list(FORMATS))],
    outputs=[Out("splat", SPLAT), Out("count", "Int")],
    device="cpu",
    cache="memory",
)
def load_splat(ctx: g.Context, *, file) -> dict:
    try:
        splat = read_splat(Path(file.path))
    except (PlyError, SpzError, OSError) as e:
        raise g.UserError(str(e)) from e
    ctx.log.info("%s: %s", Path(file.path).name, splat.summary())
    return {"splat": splat, "count": splat.count}


@g.node(
    id="SaveSplat",
    version="1.0",
    title="Save splat",
    category="3d/splat",
    keywords=["export splat", "gaussian splat", "3dgs", "ply", "spz", "save 3d"],
    description="Write the Gaussians to `<prefix>_NNNNN.ply` (the standard 3DGS binary PLY that splat viewers and editors read) or "
                "`.spz` (Niantic's compressed format, about a tenth of the size, in OpenGL axes) in the output folder. With "
                "`poster`, a PNG preview is written beside it.",
    inputs=[
        In("splat", SPLAT),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        SAVE_FOLDER,
        In("format", "String", default="ply", choices=list(FORMATS)),
        In("poster", "Bool", default=True, description="Also write `<file>.png`, a 512 px preview from the front."),
    ],
    outputs=[Out("file", SPLAT_FILE)],
    device="any",
    cache="none",
    output_node=True,
)
def save_splat(ctx: g.Context, *, splat: Splat, filename_prefix, folder="", format, poster) -> dict:
    if format not in FORMATS:
        raise g.UserError(f"format must be one of {list(FORMATS)}, got {format!r}")
    if splat.count == 0:
        raise g.UserError("the splat has no Gaussians; there is nothing to save")
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("Save splat is an output node; the host gave it no output folder")
    sub, stem = safe_prefix(filename_prefix, sink.filename_prefix or "graft")
    out = Path(sink.output_dir)
    path = next_path(out / sub if sub else out, stem, format)
    written = [path]
    try:
        write_splat(splat, path, format)
        if poster:
            from PIL import Image

            cam = rasterize.orbit_camera(splat, yaw=0.0, pitch=0.0, fov=0.70, width=512, height=512)
            img, _ = rasterize.render(splat, cam, (0.129, 0.129, 0.141), device=_device(ctx), check=ctx.check_cancelled)
            png = path.with_name(path.name + ".png")
            Image.fromarray((img.numpy() * 255 + 0.5).astype("uint8")).save(png)
            written.append(png)
    except BaseException:
        for p in written:
            p.unlink(missing_ok=True)
        raise
    ctx.log.info("%s: %s", path.name, splat.summary())
    return {"file": ctx.emit_file(path, MIME, meta=file_meta(splat, path, files=[p.name for p in written]))}


@g.node(
    id="PreviewSplat",
    version="1.0",
    title="Preview splat",
    category="preview",
    keywords=["view splat", "gaussian splat", "3dgs", "show splat"],
    description="Show the Gaussians in the splat viewer (the node's picture and the Outputs panel, where it orbits, pans and zooms) "
                "without saving them: a temporary PLY.",
    inputs=[In("splat", SPLAT)],
    outputs=[Out("file", SPLAT_FILE)],
    device="cpu",
    cache="none",
    output_node=True,
)
def preview_splat(ctx: g.Context, *, splat: Splat) -> dict:
    if splat.count == 0:
        raise g.UserError("the splat has no Gaussians; there is nothing to show")
    path = ctx.temp_path(".ply")
    try:
        write_ply(splat, path)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return {"file": ctx.emit_file(path, MIME, meta=file_meta(splat, path, role="preview"))}


@g.node(
    id="RenderSplat",
    version="1.0",
    title="Render splat",
    category="3d/splat",
    keywords=["splat orbit", "turntable", "gaussian splat render", "3dgs render", "splat video", "novel view"],
    description="Pictures of the Gaussians from orbit cameras around their centre: one (`frames` 1) or an orbit of `frames` views "
                "turning `turn` degrees about the up axis, as an image batch, the coverage mask and a video. A pure PyTorch "
                "rasteriser (CPU or CUDA) that draws by the splat viewer's rules.",
    inputs=[
        In("splat", SPLAT),
        In("frames", "Int", default=1, min=1, max=720, description="1 = a single picture; more = evenly spaced orbit views."),
        In("width", "Int", default=512, min=16, max=4096, step=8),
        In("height", "Int", default=512, min=16, max=4096, step=8),
        In("yaw", "Float", default=0.0, min=-360.0, max=360.0, step=1.0,
           description="Start angle about the up axis, degrees; 0 looks along the scene's forward axis (where a photo's camera was)."),
        In("pitch", "Float", default=0.0, min=-89.0, max=89.0, step=1.0, description="Camera elevation, degrees."),
        In("turn", "Float", default=360.0, min=-1080.0, max=1080.0, step=5.0, description="Degrees the orbit turns over its frames."),
        In("fov", "Float", default=40.0, min=5.0, max=150.0, step=1.0, label="FOV", description="Across the shorter side, degrees."),
        In("zoom", "Float", default=1.0, min=0.05, max=50.0, step=0.05, description="1 frames the whole scene; more comes closer."),
        In("background", "String", default="#212124", widget=g.w.color()),
        In("fps", "Float", default=24.0, min=1.0, max=120.0, step=1.0, advanced=True, description="Frame rate of the video output."),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask"), Out("video", "Video")],
    device="any",
    cache="memory",
)
def render_splat(ctx: g.Context, *, splat: Splat, frames, width, height, yaw, pitch, turn, fov, zoom, background, fps) -> dict:
    if splat.count == 0:
        raise g.UserError("the splat has no Gaussians; there is nothing to render")
    frames, bg, dev = int(frames), _hex(background), _device(ctx)
    images, masks = [], []
    for i in range(frames):
        ctx.check_cancelled()
        angle = math.radians(float(yaw) + float(turn) * i / frames)
        cam = rasterize.orbit_camera(splat, yaw=angle, pitch=math.radians(float(pitch)), fov=math.radians(float(fov)),
                                     width=int(width), height=int(height), zoom=float(zoom))
        img, alpha = rasterize.render(splat, cam, bg, device=dev, check=ctx.check_cancelled)
        images.append(img)
        masks.append(alpha)
        ctx.progress(i + 1, frames, "render")
    image = torch.stack(images)
    return {"image": g.ImageValue(image), "mask": g.MaskValue(torch.stack(masks)), "video": g.VideoValue(frames=image, fps=float(fps))}
