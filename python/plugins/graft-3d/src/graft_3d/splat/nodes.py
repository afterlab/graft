"""Load splat, Save splat, Preview splat and Render splat: 3D Gaussian splats in and out of a workflow. Train splat and Fine-tune splat:
Gaussians from frames with known cameras (Solve cameras, graft.control). Render splat camera rings, Render splat camera guides and
Splat reference views: the pictures a splat's next stage is drawn from (the ComfyUI-H3-Splat workflow). Save cameras and Load
cameras: the cameras of a splat in a file, for its next stage in another workflow."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_3d.splat import rasterize
from graft_3d.splat import renders as RD
from graft_3d.splat import train as T
from graft_3d.splat.ply import PlyError, read_ply, write_ply
from graft_3d.splat.spz import SpzError, read_spz, write_spz
from graft_3d.splat.value import KIND, MIME, Splat
from graft_core.toolkit.cameras import CAMERAS, Cameras
from graft_core.toolkit.saving import SAVE_FOLDER, next_path, safe_prefix

SPLAT = f"Opaque<{KIND}>"
SPLAT_FILE = f"File<{MIME}>"
CAMERAS_TY = f"Opaque<{CAMERAS}>"
GUIDE_MODES = ("depth_clay", "rgb")
RINGS = 6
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
    writes="session",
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


def _frames_for(cams: Cameras, frames, mattes) -> tuple[torch.Tensor, torch.Tensor]:
    """The frames `[N, H, W, 3]` and mattes `[N, H, W]` for the cameras, checked against them (no matte: all foreground)."""
    img = frames.tensor[..., :3].detach().float().cpu()
    if img.shape[0] != cams.count or img.shape[1:3] != (cams.height, cams.width):
        raise g.UserError(f"the frames are {img.shape[0]} of {img.shape[2]} x {img.shape[1]}, the cameras {cams.count} of {cams.width} x "
                          f"{cams.height}; give the frames the cameras were solved or rendered for")
    if mattes is None:
        return img, torch.ones(img.shape[:3])
    m = mattes.tensor.detach().float().cpu()
    if m.shape != img.shape[:3]:
        raise g.UserError(f"the mattes are {tuple(m.shape)}, the frames {tuple(img.shape[:3])}")
    return img, m


def _training(ctx: g.Context, cams: Cameras, frames, mattes, settings: T.Settings, init: Splat | None) -> dict:
    img, m = _frames_for(cams, frames, mattes)
    folder = ctx.temp_path(".frames")
    dev = _device(ctx)
    try:
        store = T.FrameStore(folder, img, m)
        del img, m
        res = T.train(store, cams, settings, device=dev, init=init, check=ctx.check_cancelled,
                      progress=lambda i, n: ctx.progress(i, n, "training"), log=lambda msg: ctx.log.info("%s", msg))
    except ValueError as e:
        raise g.UserError(str(e)) from e
    finally:
        store = None
        shutil.rmtree(folder, ignore_errors=True)
    grid = RD.views_grid(res.splat, res.cameras, dev, ctx.check_cancelled)
    held = f"held-out PSNR {res.held_psnr:.2f} dB over {len(res.held)} frames" if res.held_psnr is not None else "no held-out frames"
    info = (f"{res.splat.count} Gaussians after pruning {res.pruned}, {settings.steps} steps on {len(res.trained)} frames, {held}, "
            f"train PSNR {res.train_psnr:.2f} dB")
    ctx.log.info("%s", info)
    return {"splat": res.splat, "cameras": res.cameras, "views": g.ImageValue(torch.from_numpy(grid).float().div_(255.0)[None]),
            "held_psnr": float(res.held_psnr) if res.held_psnr is not None else 0.0, "info": info}


TRAINING_INPUTS = [
    In("cameras", CAMERAS_TY, description="The frames' cameras (Solve cameras, or a render's cameras)."),
    In("frames", "Image", description="The frames the cameras belong to, in their order (Solve cameras' frames output)."),
    In("mattes", "Mask", optional=True, description="The subject's matte per frame (BiRefNet); trained against, and the PSNR is measured in it."),
]


@g.node(
    id="TrainSplat",
    version="1.0",
    title="Train splat",
    category="3d/splat",
    keywords=["gaussian splat training", "3dgs", "mcmc", "train gaussians", "orbit to splat", "video to splat", "h3 splat"],
    description="3D Gaussians fitted to frames with known cameras: MCMC 3DGS (Gaussians relocated and added up to a cap, positions "
                "nudged by noise) with antialiasing, a silhouette loss against the mattes, opacity and scale regularisation and pose "
                "refinement, started from Solve cameras' seed points; every 12th frame is held out for a PSNR. The result stands "
                "upright with the first camera in front, and the refined cameras come out in the same frame. A pure-PyTorch "
                "rasteriser; the frames are read from disk one at a time.",
    inputs=[
        *TRAINING_INPUTS,
        In("steps", "Int", default=30000, min=10, max=200000, step=100, description="6,000 for a coarse proxy, 30,000 for a full run."),
        In("sh_degree", "Int", default=1, min=0, max=3, label="SH degree",
           description="Spherical-harmonic degree; 1 keeps generated videos' small view inconsistencies from turning into blotches."),
        In("cap_max", "Int", default=450000, min=1000, max=5000000, step=1000, description="Gaussians at most."),
        In("alpha_weight", "Float", default=0.15, min=0.0, max=1.0, step=0.01, description="Weight of the silhouette loss."),
        In("pose_refine", "Bool", default=True, description="Refine the cameras while training (from step 500)."),
        In("antialiased", "Bool", default=True, description="Mip-Splatting's 2D filter with its opacity compensation."),
        In("all_frames", "Bool", default=False, description="Also train on the frames between the solved ones (their cameras placed between)."),
        In("seed", "Int", default=0, min=0, max=2**31 - 1),
        In("opacity_reg", "Float", default=0.01, min=0.0, max=1.0, step=0.001, advanced=True),
        In("scale_reg", "Float", default=0.01, min=0.0, max=1.0, step=0.001, advanced=True),
    ],
    outputs=[Out("splat", SPLAT), Out("cameras", CAMERAS_TY, description="The refined cameras in the splat's upright frame."),
             Out("views", "Image", description="Six azimuths by five elevations."), Out("held_psnr", "Float", label="held-out PSNR"),
             Out("info", "String")],
    device="any",
    cache="memory",
)
def train_splat(ctx: g.Context, *, cameras: Cameras, frames, mattes=None, steps: int = 30000, sh_degree: int = 1, cap_max: int = 450000,
                alpha_weight: float = 0.15, pose_refine: bool = True, antialiased: bool = True, all_frames: bool = False, seed: int = 0,
                opacity_reg: float = 0.01, scale_reg: float = 0.01) -> dict:
    s = T.Settings(steps=int(steps), sh_degree=int(sh_degree), cap_max=int(cap_max), alpha_weight=float(alpha_weight),
                   pose_refine=bool(pose_refine), antialiased=bool(antialiased), all_frames=bool(all_frames), seed=int(seed),
                   opacity_reg=float(opacity_reg), scale_reg=float(scale_reg))
    return _training(ctx, cameras, frames, mattes, s, None)


@g.node(
    id="FinetuneSplat",
    version="1.0",
    title="Fine-tune splat",
    category="3d/splat",
    keywords=["polish splat", "refine splat", "gaussian splat fine-tune", "stage 2", "h3 splat"],
    description="Go on training a splat on new frames with their cameras, such as camera rings redrawn sharper and re-matted (the "
                "second stage of the H3 splat workflow): every frame is used, MCMC grows the Gaussians up to the cap, the centres "
                "start at 0.35 of the first run's rate, and the cameras stay as given unless pose_refine is on.",
    inputs=[
        In("splat", SPLAT),
        *TRAINING_INPUTS,
        In("steps", "Int", default=30000, min=10, max=200000, step=100),
        In("sh_degree", "Int", default=1, min=0, max=3, label="SH degree"),
        In("cap_max", "Int", default=650000, min=1000, max=5000000, step=1000),
        In("alpha_weight", "Float", default=0.20, min=0.0, max=1.0, step=0.01),
        In("pose_refine", "Bool", default=False, description="Gently refine the cameras (rate 5e-5 from step 1,000), for a newly generated ring."),
        In("seed", "Int", default=0, min=0, max=2**31 - 1),
    ],
    outputs=[Out("splat", SPLAT), Out("cameras", CAMERAS_TY), Out("views", "Image"), Out("held_psnr", "Float", label="held-out PSNR"),
             Out("info", "String")],
    device="any",
    cache="memory",
)
def finetune_splat(ctx: g.Context, *, splat: Splat, cameras: Cameras, frames, mattes=None, steps: int = 30000, sh_degree: int = 1,
                   cap_max: int = 650000, alpha_weight: float = 0.20, pose_refine: bool = False, seed: int = 0) -> dict:
    if splat.count == 0:
        raise g.UserError("the splat has no Gaussians to fine-tune")
    s = T.Settings(steps=int(steps), sh_degree=int(sh_degree), cap_max=int(cap_max), alpha_weight=float(alpha_weight),
                   pose_refine=bool(pose_refine), pose_lr=5e-5, pose_start=1000, all_frames=True, seed=int(seed), lr_mult=0.35,
                   refine_start=200)
    return _training(ctx, cameras, frames, mattes, s, splat)


def _video(frames: np.ndarray, fps: float = 24.0) -> g.VideoValue:
    return g.VideoValue(frames=torch.from_numpy(frames).float().div_(255.0), fps=fps)


@g.node(
    id="RenderSplatRings",
    version="1.0",
    title="Render splat camera rings",
    category="3d/splat",
    keywords=["splat orbit", "camera rings", "polish rings", "redraw rings", "h3 splat", "consistency polish"],
    description="Pictures of a trained splat along its cameras: one ring per video the cameras came from (resampled to ring_length "
                "frames), and a close orbit of the head and upper body that waves from -15 to +25 degrees, for redrawing sharper "
                "and fine-tuning on. Rings past the last are its first frame. The rings' cameras come out for Fine-tune splat.",
    inputs=[
        In("splat", SPLAT),
        In("cameras", CAMERAS_TY, description="The trained splat's cameras (Train splat's cameras output)."),
        In("width", "Int", default=768, min=64, max=4096, step=32),
        In("height", "Int", default=1152, min=64, max=4096, step=32),
        In("ring_length", "Int", default=124, min=2, max=720, description="Frames per ring."),
        In("head_ring", "Bool", default=True, description="Add the close, waving orbit of the head and upper body."),
    ],
    outputs=[*[Out(f"ring_{i}", "Image") for i in range(1, RINGS + 1)], Out("frames", "Image", description="Every ring, in order."),
             Out("cameras", CAMERAS_TY, description="The rings' cameras, one group per ring.")],
    device="any",
    cache="memory",
)
def render_splat_rings(ctx: g.Context, *, splat: Splat, cameras: Cameras, width: int = 768, height: int = 1152, ring_length: int = 124,
                       head_ring: bool = True) -> dict:
    if splat.count == 0:
        raise g.UserError("the splat has no Gaussians to render")
    if len(cameras.groups) + bool(head_ring) > RINGS:
        raise g.UserError(f"at most {RINGS} rings: the cameras have {len(cameras.groups)} videos")
    try:
        rings, cams = RD.rings(splat, cameras, length=int(ring_length), width=int(width), height=int(height), head_ring=bool(head_ring),
                               device=_device(ctx), check=ctx.check_cancelled, progress=lambda i, n: ctx.progress(i, n, "render"))
    except ValueError as e:
        raise g.UserError(str(e)) from e
    imgs = [torch.from_numpy(r).float().div_(255.0) for r in rings]
    out = {f"ring_{i + 1}": g.ImageValue(imgs[i] if i < len(imgs) else imgs[0][:1]) for i in range(RINGS)}
    return {**out, "frames": g.ImageValue(torch.cat(imgs)), "cameras": cams}


@g.node(
    id="RenderSplatGuides",
    version="1.0",
    title="Render splat camera guides",
    category="3d/splat",
    keywords=["camera guide", "depth clay", "guide video", "overhead orbit", "under orbit", "h3 splat", "camera control"],
    description="Guide videos of a (coarse) splat for orbits a video model cannot find by itself: high (45 degrees), overhead (65 "
                "up to 84 and back) and low (-42, under a floorless subject), in depth clay (shape without colour, so unseen sides do "
                "not bleed) or colour, 480 px high, and each orbit's first frame as a colour still 1152 px high to anchor it.",
    inputs=[
        In("splat", SPLAT),
        In("cameras", CAMERAS_TY, description="The splat's cameras (their first video sets the up, the front and the distance)."),
        In("length", "Int", default=124, min=2, max=720, description="Frames per orbit."),
        In("mode", "String", default="depth_clay", choices=list(GUIDE_MODES)),
        In("high_elevation", "Float", default=45.0, min=15.0, max=70.0, step=1.0),
        In("overhead_peak", "Float", default=84.0, min=65.0, max=88.0, step=1.0),
        In("low_elevation", "Float", default=-42.0, min=-65.0, max=-10.0, step=1.0, description="-42 under a floorless subject, -22 over a floor."),
        In("fps", "Float", default=24.0, min=1.0, max=120.0, step=1.0, advanced=True),
    ],
    outputs=[Out("high_guide", "Video"), Out("high_f0", "Image"), Out("overhead_guide", "Video"), Out("overhead_f0", "Image"),
             Out("low_guide", "Video"), Out("low_f0", "Image"), Out("cameras", CAMERAS_TY, description="The three orbits' cameras.")],
    device="any",
    cache="memory",
)
def render_splat_guides(ctx: g.Context, *, splat: Splat, cameras: Cameras, length: int = 124, mode: str = "depth_clay",
                        high_elevation: float = 45.0, overhead_peak: float = 84.0, low_elevation: float = -42.0, fps: float = 24.0) -> dict:
    if mode not in GUIDE_MODES:
        raise g.UserError(f"mode must be one of {list(GUIDE_MODES)}, got {mode!r}")
    if splat.count == 0:
        raise g.UserError("the splat has no Gaussians to render")
    try:
        out, cams = RD.guides(splat, cameras, length=int(length), mode=mode, high=float(high_elevation), overhead_peak=float(overhead_peak),
                              low=float(low_elevation), device=_device(ctx), check=ctx.check_cancelled,
                              progress=lambda i, n: ctx.progress(i, n, "render"))
    except ValueError as e:
        raise g.UserError(str(e)) from e
    res = {"cameras": cams}
    for name, (frames, still) in out.items():
        res[f"{name}_guide"] = _video(frames, float(fps))
        res[f"{name}_f0"] = g.ImageValue(torch.from_numpy(still).float().div_(255.0)[None])
    return res


@g.node(
    id="SplatReferenceViews",
    version="1.0",
    title="Splat reference views",
    category="3d/splat",
    keywords=["reference views", "turnaround", "character sheet", "face crop", "head grid", "h3 splat"],
    description="From the first video of solved or trained cameras: the frames nearest the front, right, back and left, the face of "
                "a clean picture cut where the front frame's head is, a grid of six head crops (front, front-right, right, back, "
                "left, front-left) and a sheet of the picture with the right, back and left frames, on neutral grey.",
    inputs=[
        In("cameras", CAMERAS_TY),
        In("frames", "Image"),
        In("mattes", "Mask"),
        In("picture", "Image", description="The clean opening picture (background removed): the sharpest front and face."),
        In("head_size", "Float", default=0.34, min=0.15, max=0.6, step=0.01, description="The head's share of the matte's height."),
    ],
    outputs=[Out("front", "Image"), Out("right", "Image"), Out("back", "Image"), Out("left", "Image"), Out("face_front", "Image"),
             Out("face_grid", "Image"), Out("body_sheet", "Image")],
    device="cpu",
    cache="memory",
)
def splat_reference_views(ctx: g.Context, *, cameras: Cameras, frames, mattes, picture, head_size: float = 0.34) -> dict:
    img, m = _frames_for(cameras, frames, mattes)
    ring = cameras.groups[0]
    u8 = (img[:ring] * 255).round().to(torch.uint8).numpy()
    mk = (m[:ring] * 255).round().to(torch.uint8).numpy()
    pic = (picture.tensor[0, ..., :3].detach().float().cpu().clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    centre = cameras.points.median(dim=0).values if cameras.points is not None else torch.zeros(3)
    try:
        out = RD.reference_views(cameras, u8, mk, pic, float(head_size), centre)
    except ValueError as e:
        raise g.UserError(str(e)) from e
    return {k: g.ImageValue(torch.from_numpy(np.ascontiguousarray(v)).float().div_(255.0)[None]) for k, v in out.items()}



# -- camera files and the H3 splat workflow's downloads -----------------------------------------------------------------------

CAMERAS_MIME = "application/vnd.graft.cameras+safetensors"
CAMERAS_FILE = f"File<{CAMERAS_MIME}>"
_CAMERAS_TAG = "graft.core.cameras"


def write_cameras(cams: Cameras, path: Path) -> Path:
    """Cameras as one safetensors file: their tensors, and their sizes and groups as JSON in the header (no pickle). What renders and
    fine-tuning from a splat need: the cameras, their size, groups and solved frames; the solve's depth, confidence and seed points (some
    100 MB for 72 frames, used to start training) stay out."""
    import json

    from safetensors.torch import save_file

    tensors, meta = Cameras(cams.viewmats, cams.intrinsics, cams.width, cams.height, groups=cams.groups, solved=cams.solved,
                            name=cams.name).to_bundle()
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path), metadata={"format": _CAMERAS_TAG, "cameras": json.dumps(meta)})
    return path


def read_cameras(path: Path) -> Cameras:
    import json

    from safetensors import safe_open

    try:
        with safe_open(str(path), framework="pt") as f:
            head = f.metadata() or {}
            if head.get("format") != _CAMERAS_TAG:
                raise g.UserError(f"{Path(path).name} is not a cameras file written by Save cameras")
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        return Cameras.from_bundle(tensors, json.loads(head["cameras"]))
    except (OSError, ValueError, KeyError) as e:
        raise g.UserError(f"{Path(path).name}: {e}") from e


@g.node(
    id="SaveCameras",
    version="1.0",
    title="Save cameras",
    category="3d/splat",
    keywords=["save cameras", "camera poses", "poses file", "h3 splat", "export cameras"],
    description="Write cameras (Solve cameras, Train splat's refined cameras) to `<prefix>_NNNNN.cameras.safetensors` in the output "
                "folder: every frame's pose and intrinsics, the frame size, the videos they came from and the solved frames, so that a "
                "later workflow can render and fine-tune the splat they belong to (Load cameras). A solve's depth and seed points are "
                "not kept.",
    inputs=[
        In("cameras", CAMERAS_TY),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        SAVE_FOLDER,
    ],
    outputs=[Out("file", CAMERAS_FILE)],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_cameras(ctx: g.Context, *, cameras: Cameras, filename_prefix, folder="") -> dict:
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("Save cameras is an output node; the host gave it no output folder")
    sub, stem = safe_prefix(filename_prefix, sink.filename_prefix or "graft")
    out = Path(sink.output_dir)
    path = next_path(out / sub if sub else out, stem, "cameras.safetensors")
    write_cameras(cameras, path)
    ctx.log.info("%s: %s", path.name, cameras.summary())
    return {"file": ctx.emit_file(path, CAMERAS_MIME, meta={"mime": CAMERAS_MIME, "count": cameras.count, "bytes": path.stat().st_size})}


@g.node(
    id="LoadCameras",
    version="1.0",
    title="Load cameras",
    category="3d/splat",
    keywords=["load cameras", "camera poses", "poses file", "h3 splat", "import cameras"],
    description="Read cameras written by Save cameras (a .cameras.safetensors file).",
    inputs=[In("file", CAMERAS_FILE, widget=g.w.file("safetensors"), extensions=["safetensors"])],
    outputs=[Out("cameras", CAMERAS_TY), Out("count", "Int")],
    device="cpu",
    cache="memory",
)
def load_cameras(ctx: g.Context, *, file) -> dict:
    cams = read_cameras(Path(file.path))
    ctx.log.info("%s: %s", Path(file.path).name, cams.summary())
    return {"cameras": cams, "count": cams.count}


# The H3 Image to Splat workflow's stage 2 (docs/families/h3-image-to-splat.md): the few-step LoRA its relay-hires rings run with,
# and the x2 upscaler they are enlarged with first.
_H3 = {"name": "minimax-h3-community-license", "url": "https://huggingface.co/MiniMaxAI/MiniMax-H3",
       "note": "the repository states no licence; made from MiniMax H3, whose licence applies: not for the EU, the UK, South Korea or "
               "the US; permission needed above 20 million USD yearly revenue"}
_DMAD = "loras/minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors"
g.declare_model(id="minimax-h3-dmad-4step-lora", title="MiniMax H3 DMAD 4-step LoRA (Kijai, relay hires)", kind="lora", arch="h3",
                license=_H3, huggingface={"repo": "Kijai/MiniMax-H3-experimental", "revision": "43680538b2fc75274b1852b41b1e9cc7956b5dfb",
                                          "patterns": [_DMAD]},
                files=[{"path": _DMAD, "size": 366647000, "sha256": "ddfdd94f4c9a0f32bf3649bb8e98ca20db572e4db6bcd9cca546a5b33ea32d11"}])
g.declare_model(id="realesrgan-x2plus", title="Real-ESRGAN x2plus (upscaler for the relay-hires rings)", kind="upscale",
                license={"name": "bsd-3-clause", "url": "https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE"},
                files=[{"path": "RealESRGAN_x2plus.pth", "size": 67061725, "sha256": "c830d067d54fc767b9543a8432f36d91bc2de313584e8bbfe4ac26a47339e899",
                        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"}])
