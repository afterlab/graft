"""Apple Sharp nodes: load the release checkpoint, read a photo's focal length, turn one photo into metric 3D Gaussians, and render
the release's camera moves through them.

Sharp (Apple, arXiv 2512.10685) regresses about 1.2 million Gaussians from one photo in one forward pass: two layers of them on a
768 x 768 grid, laid on its own two-layer metric depth. The splat is in metres, in the photo's camera (OpenCV axes: x right, y down,
z forward, the camera at the origin), so the camera can move by real distances. The weights are under Apple's Machine Learning
Research Model licence: research only, not for commercial use.
"""

from __future__ import annotations

import math
from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_3d.sharp import loaders
from graft_3d.sharp.network import linear_to_srgb, predict
from graft_3d.splat import rasterize
from graft_3d.splat.nodes import SPLAT, _device, _hex
from graft_3d.splat.value import Splat
from graft_core.toolkit.images import load_frames, rgb_of

MODEL = f"Model<{loaders.ARCH}>"
SH_C0 = 0.28209479177387814
FALLBACK_MM = 30.0  # ml-sharp's focal length when a photo says none (utils/io.py)
MOVES = ("rotate forward", "rotate", "swipe", "shake")
# Memory a prediction needs beside the weights (activations at 1536 x 1536 and the Gaussians), fp32: 3.9 GiB measured.
WORKSPACE = 5 * 1024**3

g.arch_spec(loaders.ARCH, "Apple Sharp")
_REPO, _REV = "apple/Sharp", "50753d96c1f7ad0bae4184ddfb6aa98bca975f29"
g.declare_model(id="apple-sharp", title="Apple Sharp (photo to 3D Gaussians)", kind="mesh_model", arch=loaders.ARCH,
                license={"name": "Apple Machine Learning Research Model License", "url": "https://huggingface.co/apple/Sharp/blob/main/LICENSE",
                         "note": "research only, non-commercial use"},
                huggingface={"repo": _REPO, "revision": _REV, "patterns": ["sharp_2572gikvuh.pt"]},
                files=[{"path": "sharp_2572gikvuh.pt", "size": 2809738232,
                        "sha256": "94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d"}])


def focal_px(focal_mm: float, width: int, height: int) -> float:
    """A 35 mm equivalent focal length in pixels of a picture (ml-sharp's convert_focallength: over the diagonals)."""
    return focal_mm * math.hypot(width, height) / math.hypot(36.0, 24.0)


def exif_focal_mm(path: Path) -> float | None:
    """The 35 mm equivalent focal length a photo's EXIF gives, by ml-sharp's rules (utils/io.py load_rgb): FocalLengthIn35mmFilm, else
    FocalLength (times 8.4 below 10 mm, a phone's real focal length); None when it gives neither."""
    from PIL import ExifTags, Image, TiffTags

    with Image.open(path) as img:
        exif = img.getexif()
        tags = {ExifTags.TAGS[k]: v for k, v in exif.get_ifd(0x8769).items() if k in ExifTags.TAGS}
        tags.update({TiffTags.TAGS_V2[k].name: v for k, v in exif.items() if k in TiffTags.TAGS_V2})
    f = tags.get("FocalLengthIn35mmFilm", tags.get("FocalLenIn35mmFilm"))
    if f is None or float(f) < 1:
        f = tags.get("FocalLength")
        if f is None:
            return None
        f = float(f)
        if f < 10.0:
            f *= 8.4
    return float(f)


@g.node(
    id="LoadSharp",
    version="1.0",
    title="Load Apple Sharp",
    category="loaders/3d",
    keywords=["sharp", "apple sharp", "ml-sharp", "gaussian splat", "3dgs", "photo to 3d", "view synthesis", "monocular", "load diffusion model", "UNETLoader"],
    description="Read Apple Sharp from the release's checkpoint (sharp_2572gikvuh.pt, 2.8 GB). The file is a PyTorch pickle and is opened "
                "only with the weights-only reader: tensors alone, no code runs; anything else, or another model's file, is refused with "
                "the reason. Sharp computes in fp32, as the release does. The weights are under Apple's Machine Learning Research Model "
                "licence: research only, not for commercial use.",
    inputs=[In("file", "ModelFile<mesh_model>", widget=g.w.model("mesh_model", loaders.ARCH)), g.residency_input()],
    outputs=[Out("model", MODEL)],
    device="cpu",
    cache="memory",
)
def load_sharp(ctx: g.Context, *, file, residency: str = "auto") -> dict:
    d = g.with_residency(loaders.describe(Path(ctx.resolve_model(file)), ref=file), residency)
    c = d["config"]
    ctx.log.info("%s: Apple Sharp, ViT %d x %d at %d px, %d layers of Gaussians, fp32", d["name"], c["depth"], c["embed_dim"],
                 4 * c["vit_size"], c["layers"])
    return {"model": g.ModelHandle(descriptor=d, key=d["key"], arch=loaders.ARCH)}


@g.node(
    id="LoadPhotoFocalLength",
    version="1.0",
    title="Load photo and focal length",
    category="3d/splat",
    keywords=["exif", "focal length", "camera", "field of view", "load image", "photo", "sharp"],
    description="Read a photo and the focal length its camera wrote in it (EXIF), for nodes that need the camera, such as Image to "
                "splat (Sharp). The focal length is the 35 mm equivalent: FocalLengthIn35mmFilm, else FocalLength (a value below 10 mm "
                "is a phone's real focal length and is multiplied by 8.4), else 30 mm, as Apple's Sharp reads it; from_exif says whether "
                "the photo had one. fov is the matching angle across the photo's width. The picture is read as Load image reads it "
                "(turned upright by its EXIF orientation).",
    inputs=[In("file", "File<image/*>", widget=g.w.image())],
    outputs=[Out("image", "Image"), Out("focal_mm", "Float"), Out("fov", "Float"), Out("from_exif", "Bool")],
    device="cpu",
)
def load_photo_focal_length(ctx: g.Context, *, file) -> dict:
    path = Path(file.path)
    image, _ = load_frames(path)
    image = image[:1]
    try:
        found = exif_focal_mm(path)
    except (OSError, ValueError, TypeError, ZeroDivisionError):
        found = None
    focal = FALLBACK_MM if found is None else found
    h, w = image.shape[1:3]
    fov = math.degrees(2 * math.atan(w / 2 / focal_px(focal, w, h)))
    ctx.log.info("%s: %d x %d, focal length %.1f mm (35 mm equivalent%s), %.1f degrees across", path.name, w, h, focal,
                 "" if found is not None else ", none in the photo: Sharp's default", fov)
    return {"image": g.ImageValue(image), "focal_mm": float(focal), "fov": float(fov), "from_exif": found is not None}


def to_splat(means: torch.Tensor, quats: torch.Tensor, scales: torch.Tensor, colors: torch.Tensor, opacities: torch.Tensor) -> Splat:
    """Sharp's Gaussians as a Splat, written as the release's save_ply writes them: linear colours turned to sRGB for the degree-0
    harmonic (what splat viewers show), log scales, opacity logits."""
    sh0 = (linear_to_srgb(colors.clamp(0, 1)) - 0.5) / SH_C0
    o = opacities.clamp(1e-6, 1 - 1e-6)
    return Splat(means, scales.clamp_min(1e-12).log(), quats, torch.log(o / (1 - o)), sh0, axes="opencv", name="sharp")


@g.node(
    id="ImageToSplatSharp",
    version="1.0",
    title="Image to splat (Sharp)",
    category="3d/splat",
    keywords=["sharp", "apple sharp", "photo to splat", "gaussian splat", "3dgs", "view synthesis", "novel view", "depth", "metric"],
    description="Turn one photo into about 1.2 million 3D Gaussians in one pass of Apple Sharp: the photo is stretched to 1536 x 1536 "
                "as the release does, Sharp predicts a two-layer metric depth and two layers of Gaussians on a 768 x 768 grid, and "
                "they are placed in metres through the photo's own camera. The splat is in OpenCV axes (x right, y down, z forward) "
                "with the photo's camera at the origin looking along +z, so a camera can move from there by real distances (Render "
                "splat camera move; fov, width and height are the photo's camera for it). The camera comes from focal_mm (35 mm equivalent, as Load photo and focal length reads it from "
                "the photo) or, when above 0, fov. Views near the photo's look best: what the photo does not show is guessed.",
    inputs=[
        In("model", MODEL),
        In("image", "Image"),
        In("focal_mm", "Float", default=FALLBACK_MM, min=1.0, max=2000.0, step=0.5, label="Focal length (mm)",
           description="35 mm equivalent focal length of the photo's camera; 30 when unknown, as the release assumes."),
        In("fov", "Float", default=0.0, min=0.0, max=170.0, step=0.5, label="FOV",
           description="Field of view across the photo's width, degrees; 0 = from the focal length."),
    ],
    outputs=[Out("splat", SPLAT), Out("fov", "Float"), Out("width", "Int"), Out("height", "Int"), Out("count", "Int")],
    device="gpu", models=["model"],
    cache="memory",
)
def image_to_splat_sharp(ctx: g.Context, *, model, image, focal_mm, fov) -> dict:
    if model.descriptor.get("loader") != loaders.LOADER:
        raise g.UserError("model must come from Load Apple Sharp")
    frames = rgb_of(image)
    if frames.shape[0] != 1:
        raise g.UserError(f"Sharp takes one photo, got a batch of {frames.shape[0]}")
    h, w = frames.shape[1:3]
    f_px = w / 2 / math.tan(math.radians(float(fov)) / 2) if float(fov) > 0 else focal_px(float(focal_mm), w, h)
    entry = ctx.models.materialize(model)
    with ctx.models.use(entry, workspace=WORKSPACE):
        ctx.progress(0, 1, "predict")
        means, quats, scales, colors, opacities = predict(entry.module, frames[0].float().clamp(0, 1), f_px)
    ctx.check_cancelled()
    splat = to_splat(means, quats, scales, colors, opacities)
    depth = means[:, 2]
    ctx.log.info("Sharp: %d x %d photo at %.0f px focal length (%.1f degrees across), %s; depth %.2f to %.2f m (1%% to 99%%)", w, h, f_px,
                 math.degrees(2 * math.atan(w / 2 / f_px)), splat.summary(), float(depth.quantile(0.01)), float(depth.quantile(0.99)))
    return {"splat": splat, "fov": math.degrees(2 * math.atan(w / 2 / f_px)), "width": int(w), "height": int(h), "count": splat.count}


def eye_path(move: str, frames: int, lateral: float, medial: float) -> list[tuple[float, float, float]]:
    """ml-sharp's trajectories (utils/camera.py create_eye_trajectory_*), metres from the photo's camera."""
    t = [i / (frames - 1) if frames > 1 else 0.0 for i in range(frames)]
    if move == "rotate forward":
        return [(lateral * math.sin(2 * math.pi * s), 0.0, medial * (1 - math.cos(2 * math.pi * s)) / 2) for s in t]
    if move == "rotate":
        return [(lateral * math.sin(2 * math.pi * s), lateral * math.cos(2 * math.pi * s), 0.0) for s in t]
    if move == "swipe":
        return [(-lateral + 2 * lateral * s, 0.0, 0.0) for s in t]
    half = frames // 2
    a = [i / (half - 1) if half > 1 else 0.0 for i in range(half)]
    b = [i / (frames - half - 1) if frames - half > 1 else 0.0 for i in range(frames - half)]
    return [(lateral * math.sin(2 * math.pi * s), 0.0, 0.0) for s in a] + [(0.0, lateral * math.sin(2 * math.pi * s), 0.0) for s in b]


def look_at(eye: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """World to camera (OpenCV) from `eye` towards `target` with -y up (camera.create_camera_matrix, inverse)."""
    front = torch.nn.functional.normalize(target - eye, dim=0)
    right = torch.nn.functional.normalize(torch.linalg.cross(front, torch.tensor([0.0, -1.0, 0.0])), dim=0)
    down = torch.linalg.cross(front, right)
    r = torch.stack([right, down, front])
    view = torch.eye(4)
    view[:3, :3] = r
    view[:3, 3] = -(r @ eye)
    return view


@g.node(
    id="RenderSplatCameraMove",
    version="1.0",
    title="Render splat camera move",
    category="3d/splat",
    keywords=["sharp", "camera move", "parallax", "dolly", "swipe", "shake", "novel view", "splat video", "gaussian splat render"],
    description="Move a camera by real distances from where a photo was taken and film the Gaussians, as Apple Sharp's release renders "
                "its videos: rotate forward (side to side while moving in and out), rotate (a circle facing the scene), swipe (left to "
                "right) or shake (side to side, then up and down). The camera starts at the origin looking along +z (OpenCV axes, as "
                "Image to splat (Sharp) gives the splat) and keeps looking at a point at the scene's near depth (its 10th percentile, "
                "at least 2 m). How far it moves follows the nearest part of the scene: sideways disparity times the view's diagonal "
                "times that depth, forward zoom times that depth. Pictures, coverage mask and video; CPU or CUDA.",
    inputs=[
        In("splat", SPLAT),
        In("move", "String", default="rotate forward", choices=list(MOVES)),
        In("frames", "Int", default=60, min=2, max=720),
        In("width", "Int", default=768, min=16, max=4096),
        In("height", "Int", default=512, min=16, max=4096),
        In("fov", "Float", default=60.0, min=5.0, max=170.0, step=0.5, label="FOV",
           description="Across the width, degrees: the photo's own (Image to splat (Sharp) gives it) keeps the first frame as the photo."),
        In("disparity", "Float", default=0.08, min=0.0, max=1.0, step=0.01, advanced=True,
           description="Sideways reach, as the release's max_disparity."),
        In("zoom", "Float", default=0.15, min=0.0, max=1.0, step=0.01, advanced=True, description="Forward reach, as the release's max_zoom."),
        In("background", "String", default="#000000", widget=g.w.color()),
        In("fps", "Float", default=30.0, min=1.0, max=120.0, step=1.0, advanced=True),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask"), Out("video", "Video")],
    device="any",
    cache="memory",
)
def render_splat_camera_move(ctx: g.Context, *, splat: Splat, move, frames, width, height, fov, disparity, zoom, background, fps) -> dict:
    if splat.count == 0:
        raise g.UserError("the splat has no Gaussians; there is nothing to render")
    if move not in MOVES:
        raise g.UserError(f"move must be one of {list(MOVES)}, got {move!r}")
    splat = splat.with_axes("opencv")
    depths = splat.means[:, 2][splat.means[:, 2] > 0]
    if depths.numel() == 0:
        raise g.UserError("no Gaussian is in front of the camera (+z); this splat was not made from a photo at the origin")
    # torch.quantile takes at most 2^24 values; a larger splat is read every n-th Gaussian.
    near, focus = (float(v) for v in torch.quantile(depths[:: depths.numel() // 16_000_000 + 1], torch.tensor([0.001, 0.1])))
    w, h, frames = int(width), int(height), int(frames)
    f = w / 2 / math.tan(math.radians(float(fov)) / 2)
    reach = float(disparity) * math.hypot(w / f, h / f) * near
    target = torch.tensor([0.0, 0.0, max(2.0, focus)])
    bg, dev = _hex(background), _device(ctx)
    images, masks = [], []
    for i, eye in enumerate(eye_path(move, frames, reach, float(zoom) * near)):
        ctx.check_cancelled()
        cam = rasterize.Camera(look_at(torch.tensor(eye), target), f, f, (w - 1) / 2, (h - 1) / 2, w, h, near=near * 1e-3)
        img, alpha = rasterize.render(splat, cam, bg, device=dev, check=ctx.check_cancelled)
        images.append(img)
        masks.append(alpha)
        ctx.progress(i + 1, frames, "render")
    ctx.log.info("%s: %d frames, %.3f m sideways, %.3f m forward, looking at %.2f m", move, frames, reach, float(zoom) * near, float(target[2]))
    image = torch.stack(images)
    return {"image": g.ImageValue(image), "mask": g.MaskValue(torch.stack(masks)), "video": g.VideoValue(frames=image, fps=float(fps))}

