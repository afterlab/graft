"""Wan Fun nodes: Load Wan Fun model (Fun Control and Control-Camera, 5B and A14B), Wan Fun control (the control video,
start / end pictures, reference picture and camera trajectory as the network's conditioning) and Wan Fun camera (a
preset camera move as a trajectory). Text, VAE, Sampler and video decode are the shared Wan ones."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.components.vae.registry import vae_for
from graft_core.families.wan.fun import camera as cam
from graft_core.families.wan.fun import loaders
from graft_core.families.wan.fun.network import KEY, MASK
from graft_core.families.wan.inspect import NotWan
from graft_core.families.wan.nodes import fit, frame_mask
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.family.latent import shape_for
from graft_core.family.registry import find_family
from graft_core.loading.state_dict import WeightsFormatError

ARCHS = ("wan21", "wan22")
FPS = {"wan21": 16.0, "wan22": 24.0}
EXPERTS = ["auto", "high_noise", "low_noise"]
MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
SHIFT, CFG, STEPS = 5.0, 6.0, 50  # VideoX-Fun's Wan 2.2 Fun examples: Flow (Euler) at shift 5, guidance 6, 50 steps
BOUNDARY = 0.9  # A14B expert hand-off (wan_civitai_i2v.yaml)
MOVES = list(cam.MOVES)
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1}

_PREFIXES = ["", "model.diffusion_model.", "diffusion_model."]
RULES = [g.model_rule("diffusion_model", arch=arch, prefixes=_PREFIXES, description=f"Wan 2.2 Fun {what}",
                      tensors=[{"name": "patch_embedding.weight", "shape": [None, in_dim, 1, 2, 2]}, *extra,
                               {"name": "head.modulation", "shape": [1, 2, None]}])
         for arch, in_dim, what, extra in (
             ("wan21", 52, "Control A14B", [{"name": "ref_conv.weight", "shape": [None, 16, 2, 2]}]),
             ("wan22", 148, "Control 5B", [{"name": "ref_conv.weight", "shape": [None, 48, 2, 2]}]),
             ("wan21", 36, "Control-Camera A14B", [{"name": "control_adapter.conv.weight", "shape": [None, None, 2, 2]}]),
             ("wan22", 100, "Control-Camera 5B", [{"name": "control_adapter.conv.weight", "shape": [None, None, 2, 2]}]))]


def sampling_block(size: str) -> dict:
    block: dict[str, Any] = {"kind": "flow", "prediction": "flow", "shift": {"mode": "shift", "shift": SHIFT}}
    if size == "A14B":
        block["experts"] = [{"role": "high", "from_t": 1.0, "until_t": BOUNDARY, "cfg": CFG},
                            {"role": "low", "from_t": BOUNDARY, "until_t": 0.0, "cfg": CFG}]
    return block


def _role(name: str, chosen: str) -> str:
    if chosen in ("high_noise", "low_noise"):
        return chosen.split("_")[0]
    low = name.lower()
    if any(w in low for w in ("low_noise", "lownoise", "low-noise", "_low.", "-low.", "_low_", "-low-")):
        return "low"
    return "high"


@g.node(
    id="LoadWanFun",
    version="1.0",
    title="Load Wan Fun model",
    category="loaders/diffusion-model",
    keywords=["wan fun", "fun control", "fun camera", "control camera", "videox-fun", "wan2.2 fun", "control video", "camera control",
              "UNETLoader"],
    description="Load a Wan 2.2 Fun network from a single file: Fun Control (a control video such as depth, pose, canny or "
                "lines, plus an optional reference picture) or Fun Control-Camera (a camera trajectory), for 5B (Wan 2.2 VAE) "
                "or A14B (Wan 2.1 VAE, a high-noise and a low-noise expert: wire the high-noise one to the Sampler's model and "
                "the low-noise one to model_2). Quantised files and GGUF stay as stored. Condition it with Wan Fun control.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model")),
        In("expert", "String", default="auto", choices=EXPERTS,
           description="A14B only: auto reads high_noise / low_noise from the file name (high when it says neither)."),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the file). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_wan_fun(ctx: g.Context, *, file: g.ModelFileRef, expert: str, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if expert not in EXPERTS or weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"expert must be one of {EXPERTS}, weight_dtype one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = loaders.inspect(path)
    except (NotWan, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    cfg = info.config
    arch = "wan22" if cfg.out_dim == 48 else "wan21"
    role = _role(name, expert) if info.size == "A14B" else None
    size = path.stat().st_size
    nbytes = size if weight_dtype == "auto" or info.base.gguf or info.base.quant else \
        int(size * _BYTES[weight_dtype] / _BYTES.get(info.base.storage, 2))
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=arch,
                     nbytes=nbytes, expert=role, sampling=sampling_block(info.size), compute_dtype="bf16", weight_dtype=weight_dtype,
                     storage=info.base.storage, memory_mode=memory_mode, dim=cfg.dim, ffn_dim=cfg.ffn_dim, model_type=cfg.model_type,
                     fun=info.kind)
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: Wan 2.2 Fun %s %s%s, %d blocks, width %d, %d input channels (control %d), reference %s, camera %s, "
                 "file storage %s%s; defaults: shift %g, %d steps, CFG %g, %g fps", name, "Control" if info.kind == "control" else
                 "Control-Camera", info.size, f" {role}-noise expert" if role else "", cfg.num_layers, cfg.dim, cfg.in_dim,
                 cfg.control_channels, "yes" if cfg.ref_dim else "no", f"yes (unshuffle {cfg.camera_down})" if cfg.camera_dim else "no",
                 info.base.storage, f" ({info.base.quant})" if info.base.quant else "", SHIFT, STEPS, CFG, FPS[arch])
    if role == "low":
        ctx.log.info("this is the low-noise expert: wire it to the Sampler's model_2 and the high-noise expert to model")
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=arch,
                   residency=residency)
    return {"model": handle(desc)}


def fit_frames(images: g.ImageValue, width: int, height: int, frames: int) -> torch.Tensor:
    """`[frames, H, W, 3]` in 0..1: each picture scaled to cover width x height and centre-cropped, cut to `frames` or
    held on its last picture."""
    x = images.tensor[..., :3].float()
    x = torch.cat([x, x[-1:].expand(frames - x.shape[0], *x.shape[1:])]) if x.shape[0] < frames else x[:frames]
    x = x.permute(0, 3, 1, 2)
    h, w = x.shape[-2:]
    scale = max(width / w, height / h)
    nh, nw = max(height, round(h * scale)), max(width, round(w * scale))
    if (nh, nw) != (h, w):
        x = torch.cat([F.interpolate(c, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True) for c in x.split(16)])
    top, left = (nh - height) // 2, (nw - width) // 2
    return x[:, :, top:top + height, left:left + width].clamp(0, 1).permute(0, 2, 3, 1).contiguous()


@g.node(
    id="WanFunControl",
    version="1.0",
    title="Wan Fun control",
    category="conditioning/video",
    keywords=["Wan22FunControlToVideo", "WanFunControlToVideo", "WanCameraImageToVideo", "fun control", "control video", "depth video",
              "pose video", "camera", "reference image", "wan fun"],
    description="Conditioning for the Wan 2.2 Fun networks (Load Wan Fun model), on both prompts. control_video: the control "
                "frames (depth, pose, canny, lines ... from the preprocessors, one picture per frame) for Fun Control. "
                "start_image / end_image: pictures the clip starts / ends on. reference_image: a picture whose look the clip "
                "takes (Fun Control). camera: a trajectory from Wan Fun camera (Control-Camera). What the loaded network does "
                "not read is ignored. The latent is the clip to sample: length pixel frames (4n+1).",
    type_params={"A": g.arch()},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>"),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("control_video", "Image", optional=True, description="Control frames; fewer than length: the last one is held."),
        In("start_image", "Image", optional=True),
        In("end_image", "Image", optional=True),
        In("reference_image", "Image", optional=True, description="Fun Control: the look to follow (a zero latent when absent, as upstream)."),
        In("camera", "String", optional=True, description="Control-Camera: a camera trajectory (Wan Fun camera)."),
        In("width", "Int", default=832, min=32, max=4096, step=16),
        In("height", "Int", default=480, min=32, max=4096, step=16),
        In("length", "Int", default=81, min=1, max=1025, step=4, description="Pixel frames (4n+1)."),
        In("batch", "Int", default=1, min=1, max=16, advanced=True),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>"), Out("latent", "Latent<A>")],
    device="gpu",
    models=["vae"],
)
def wan_fun_control(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, vae: g.ModelHandle, width: int,
                    height: int, length: int, batch: int, control_video: g.ImageValue | None = None, start_image: g.ImageValue | None = None,
                    end_image: g.ImageValue | None = None, reference_image: g.ImageValue | None = None, camera: str | None = None) -> dict:
    arch = vae.arch
    if arch not in ARCHS:
        raise g.UserError(f"Wan Fun control takes a Wan VAE (Load VAE with family wan21 for A14B or wan22 for 5B), got {arch}")
    layout = find_family(arch).layout(arch)
    mult = layout.pixel_multiple
    if width % mult or height % mult:
        raise g.UserError(f"Wan Fun ({arch}) needs sides that are multiples of {mult}, got {width}x{height}")
    if end_image is not None and start_image is None:
        raise g.UserError("an end picture needs a start picture as well")
    shape = tuple(shape_for(layout, batch=batch, width=width, height=height, frames=length))
    latents, lh, lw = (int(n) for n in shape[2:])
    frames = (latents - 1) * 4 + 1
    if frames != length:
        ctx.log.info("length %d rounded down to %d frames (4n+1)", length, frames)
    if end_image is not None and frames < 5:
        raise g.UserError("a start and an end picture need at least 5 frames")
    codec = vae_for(vae.descriptor)
    entry = ctx.models.materialize(vae)

    def encode(clip: torch.Tensor) -> torch.Tensor:  # [F, H, W, 3] in 0..1 -> [1, C, T, h, w]
        with ctx.models.use(entry):
            return codec.encode(entry.module, clip.permute(3, 0, 1, 2).unsqueeze(0).contiguous(), check=ctx.check_cancelled).float().cpu()

    fun: dict[str, Any] = {"control": None, "ref": None, "camera": None}
    said = []
    if control_video is not None:
        n = int(control_video.tensor.shape[0])
        fun["control"] = encode(fit_frames(control_video, width, height, frames))[:, :, :latents]
        said.append(f"control video ({n} pictures{', last held' if n < frames else ''})")
    channels = int(layout.channels)
    samples, mask = torch.zeros(shape), None
    if start_image is not None:
        clip = torch.full((frames, height, width, 3), 0.5)  # gray: 0 in the VAE's -1..1 range, as upstream's masked video
        clip[0] = fit(start_image, width, height)
        keep = [0]
        if end_image is not None:
            clip[-1] = fit(end_image, width, height)
            keep.append(frames - 1)
        fun["masked"] = encode(clip)[:, :, :latents]
        del clip
        fun["mask"] = frame_mask(frames, latents, lh, lw, keep)
        said.append("start and end pictures" if end_image is not None else "start picture")
        if arch == "wan22":  # 5B: the start picture is latent frame 0, kept clean (model time 0 on its tokens), as upstream
            samples[:, :, :1] = fun["masked"][:, :, :1]
            mask = torch.ones(1, 1, latents, lh, lw)
            mask[:, :, 0] = 0.0
    else:
        fun["masked"] = torch.zeros(1, channels, latents, lh, lw)
        fun["mask"] = torch.zeros(1, MASK, latents, lh, lw)
    if reference_image is not None:
        fun["ref"] = encode(fit(reference_image, width, height)[None])[:, :, 0]
        said.append("reference picture")
    if camera:
        try:
            rows = cam.parse(camera)
        except (ValueError, TypeError) as err:
            raise g.UserError(f"camera: {err}") from err
        fun["camera"] = torch.tensor(rows, dtype=torch.float64)[None]
        said.append(f"camera trajectory ({len(rows)} frames{', last held' if len(rows) < frames else ''})")
    ctx.log.info("Wan Fun control: %s; %d frames %dx%d (%d latent frames)", ", ".join(said) or "nothing (text to video)", frames, width,
                 height, latents)

    def add(cond: g.ConditioningValue) -> g.ConditioningValue:
        return g.ConditioningValue(arch=cond.arch, entries=[replace(e, extras={**(e.extras or {}), KEY: fun}) for e in cond.entries])

    latent = g.LatentValue(samples=samples, arch=arch, noise_mask=mask, fps=FPS[arch]) if mask is not None else \
        g.LatentValue(samples=samples, arch=arch, fps=FPS[arch])
    return {"positive": add(positive), "negative": add(negative), "latent": latent}


@g.node(
    id="WanFunCamera",
    version="1.0",
    title="Wan Fun camera",
    category="conditioning/video",
    keywords=["camera move", "camera trajectory", "CameraBasic", "pan", "zoom", "orbit", "rotate", "camera control", "fun camera"],
    description="A camera trajectory for Wan Fun Control-Camera: one preset move, or two at once (their rotations and "
                "translations add), reached at the end of the clip at speed 1. Wire it to camera on Wan Fun control. The "
                "trajectory text can also be written by hand: JSON rows of fx fy cx cy 0 0 and a 3 x 4 world-to-camera matrix.",
    inputs=[
        In("move", "String", default="zoom in", choices=MOVES),
        In("move_2", "String", default="static", choices=MOVES, description="A second move made at the same time (static: none)."),
        In("speed", "Float", default=1.0, min=0.0, max=10.0, step=0.05),
        In("frames", "Int", default=81, min=1, max=1025, step=4, description="Pixel frames (the clip's length)."),
        In("fx", "Float", default=cam.DEFAULT_FX, min=0.01, max=10.0, step=0.001, advanced=True, description="Focal length / width (1280 x 720 frame)."),
        In("fy", "Float", default=cam.DEFAULT_FY, min=0.01, max=10.0, step=0.001, advanced=True, description="Focal length / height."),
        In("cx", "Float", default=cam.DEFAULT_CX, min=0.0, max=1.0, step=0.01, advanced=True),
        In("cy", "Float", default=cam.DEFAULT_CY, min=0.0, max=1.0, step=0.01, advanced=True),
    ],
    outputs=[Out("camera", "String", label="camera trajectory")],
    device="cpu",
)
def wan_fun_camera(ctx: g.Context, *, move: str, move_2: str, speed: float, frames: int, fx: float = cam.DEFAULT_FX,
                   fy: float = cam.DEFAULT_FY, cx: float = cam.DEFAULT_CX, cy: float = cam.DEFAULT_CY) -> dict:
    import json

    if move not in cam.MOVES or move_2 not in cam.MOVES:
        raise g.UserError(f"move must be one of {MOVES}")
    rows = cam.preset([move, move_2], int(frames), float(speed), fx, fy, cx, cy)
    return {"camera": json.dumps([[round(v, 9) for v in r] for r in rows])}

