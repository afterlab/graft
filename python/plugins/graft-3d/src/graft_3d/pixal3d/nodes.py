"""Pixal3D nodes: load a stage and the encoder, prepare the image prompt (one view or several posed views), sample the
sparse structure, then the shape and texture latents on D1's TRELLIS.2 values.

Pixal3D (TencentARC, MIT) keeps the TRELLIS.2 cascade and its latent spaces but conditions every stage on DINOv3 features
back-projected onto the voxels through the prompt's camera (pixel-aligned), plus the global DINOv3 tokens. Each stage has
its own encoder setting, as in the release: sparse structure 512 px without upsampling, shape 512 at 512 px with a 512 px
NAF map, shape 1024 at 1024 px with 512 px, texture at 1024 px with 1024 px. The sparse structure uses TRELLIS's decoder
(the release ships the same file); the latents are TRELLIS.2 latents, decoded by the TRELLIS.2 decoders. Each stage takes
its own seed; the sampler defaults are the release's.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_3d.mesh.nodes import VOXELS
from graft_3d.mesh.voxels import Voxels
from graft_3d.pixal3d import camera, loaders
from graft_3d.pixal3d import encoder as conditioner
from graft_3d.pixal3d.flow import ProjContext
from graft_3d.pixal3d.values import PROMPT_KIND, Pixal3DPrompt
from graft_3d.trellis2.sampler import sample
from graft_3d.trellis2.values import LATENT_KIND, Trellis2Latent, draw
from graft_core.toolkit.images import mask_of, rgb_of
from graft_core.toolkit.sampling import unread_settings

MODEL = "Model<pixal3d>"
ENCODER = "Model<pixal3d_encoder>"
DECODER = "Model<trellis2>"
PROMPT = f"Opaque<{PROMPT_KIND}>"
LATENT = f"Opaque<{LATENT_KIND}>"
_PIPELINE = json.loads((Path(__file__).parent / "configs" / "pipeline.json").read_text(encoding="utf-8"))
# Encoder image size and NAF map size per stage (the release's IMAGE_COND_CONFIGS).
_ENCODE = {"ss_flow": (512, 512), "shape_512": (512, 512), "shape_1024": (1024, 512), "tex_1024": (1024, 1024)}
_SAMPLER = {"ss_flow": "sparse_structure", "shape_512": "shape_slat", "shape_1024": "shape_slat", "tex_1024": "tex_slat"}

g.arch_spec("pixal3d", "Pixal3D", latent={"channels": 32, "downscale": 16})
g.arch_spec("pixal3d_encoder", "Pixal3D image encoder", latent={"channels": 1024, "downscale": 16})
g.category_label("3d/pixal3d", "Pixal3D")
_FLOW_TENSORS = [{"name": "t_embedder.mlp.0.weight", "shape": [-1, 256]}, {"name": "blocks.0.cross_attn.proj_linear.weight"},
                 {"name": "blocks.0.cross_attn.cross_attn_block.to_kv.weight"}]
for _sub, _cin in (("ss_flow", 8), ("shape_flow", 32), ("tex_flow", 64)):
    g.model_rule("mesh_model", arch="pixal3d", subtype=_sub, description=f"Pixal3D {_sub.replace('_', ' ')} transformer (one stage)",
                 tensors=[*_FLOW_TENSORS, {"name": "input_layer.weight", "shape": [-1, _cin]}])
g.model_rule("mesh_model", arch="pixal3d", subtype="all_stages", description="Pixal3D, every stage in one file (repackaged)",
             tensors=[{"name": "model.structure_model.blocks.0.cross_attn.proj_linear.weight"},
                      {"name": "model.shape2txt.input_layer.weight", "shape": [-1, 64]}, {"name": "model.img2shape_512.input_layer.weight"}])
_REPO, _REV = "Comfy-Org/Pixal3D", "18e1dedea2294d98e81a74897e6e760fb268ac07"
_MIT = {"name": "mit", "url": "https://huggingface.co/TencentARC/Pixal3D"}
for _id, _title, _path, _size, _sha in (
        ("pixal3d-bf16", "Pixal3D, every stage (bf16)", "diffusion_models/pixal3d_bf16.safetensors", 10999317704,
         "5f3cd67b7ff9104d810754bcd89e47a6c2393e41f8c0a808d0dead37802d85fe"),
        ("pixal3d-multiview-bf16", "Pixal3D multi-view, every stage (bf16)", "diffusion_models/pixal3d_multiview_bf16.safetensors", 10999317704,
         "302d00adb453f089c87ea083ebde2c9087bc259170d17910136ad1d8231f49a3")):
    g.declare_model(id=_id, title=_title, kind="mesh_model", arch="pixal3d", license=_MIT,
                    huggingface={"repo": _REPO, "revision": _REV, "patterns": [_path]}, files=[{"path": _path, "size": _size, "sha256": _sha}])
g.declare_model(id="pixal3d-dinov3-naf", title="DINOv3 ViT-L/16 with the NAF upsampler (Pixal3D encoder)", kind="image_encoder", arch="dinov3",
                license={"name": "DINOv3 License (NAF: Apache-2.0)", "url": "https://huggingface.co/Comfy-Org/Pixal3D"},
                huggingface={"repo": _REPO, "revision": _REV, "patterns": ["clip_vision/dino_v3_L_naf_fp32.safetensors"]},
                files=[{"path": "clip_vision/dino_v3_L_naf_fp32.safetensors", "size": 1215214176,
                        "sha256": "4ad2ec4e0879a5b5b04cd97325cc37da954a7b6edca5170b86510f17f2b2290f"}])


def _norm(which: str) -> tuple[torch.Tensor, torch.Tensor]:
    n = _PIPELINE[f"{which}_slat_normalization"]
    return torch.tensor(n["mean"])[None], torch.tensor(n["std"])[None]


def _stage(handle: g.ModelHandle, want: tuple[str, ...], port: str) -> str:
    got = handle.descriptor.get("stage")
    if got not in want:
        raise g.UserError(f"{port} must be a Pixal3D {' or '.join(w.replace('_', ' ') for w in want)} stage, got {str(got).replace('_', ' ')}")
    return got


def _sampler_inputs(which: str) -> list[In]:
    p = _PIPELINE[f"{which}_sampler"]["params"]
    return [
        In("seed", "Seed", default=g.seed("fixed", 42), widget=g.w.seed()),
        In("steps", "Int", default=int(p["steps"]), min=1, max=100, widget=g.w.slider()),
        In("cfg", "Float", default=float(p["guidance_strength"]), min=0.0, max=20.0, step=0.1, label="CFG",
           description="Classifier-free guidance strength inside the guidance interval (1 = no negative pass).", was=["guidance"]),
        In("cfg_rescale", "Float", default=float(p["guidance_rescale"]), min=0.0, max=1.0, step=0.05, advanced=True,
           description="Pulls the guided prediction's spread back towards the conditional one (0 = off).", was=["guidance_rescale"]),
        In("cfg_start", "Float", default=float(p["guidance_interval"][0]), min=0.0, max=1.0, step=0.05, advanced=True,
           description="Guidance applies while the flow time t (1 = noise, 0 = done) is between start and end.", was=["guidance_start"]),
        In("cfg_end", "Float", default=float(p["guidance_interval"][1]), min=0.0, max=1.0, step=0.05, advanced=True, was=["guidance_end"]),
        In("rescale_t", "Float", default=float(p["rescale_t"]), min=0.1, max=20.0, step=0.1, advanced=True, label="Time warp",
           description="Spends more steps near the noise end (1 = uniform)."),
    ]


_ENCODE_INPUTS = [
    In("image_size", "Int", default=0, min=0, max=2048, step=16, advanced=True,
       description="Encoder input size in px (0 = the release's for this stage: 512, or 1024 for the 1024 stages)."),
    In("upsample", "Int", default=0, min=0, max=2048, step=16, advanced=True,
       description="NAF feature map size in px (0 = the release's for this stage); a multiple of image_size / 16."),
]


def _params(steps, cfg, cfg_rescale, cfg_start, cfg_end, rescale_t) -> dict:
    return {"steps": int(steps), "guidance": float(cfg), "guidance_rescale": float(cfg_rescale),
            "interval": (float(guidance_start), float(guidance_end)), "rescale_t": float(rescale_t)}


def _steps(ctx: g.Context, total: int):
    step = ctx.step_callback(total)
    return lambda i: step(i)


def _sparse_std(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean()
    return ((x * x).mean() - mean * mean).sqrt()


def _context(ctx: g.Context, enc: g.ModelHandle, prompt: Pixal3DPrompt, flow: g.ModelHandle, grid: int, coords: torch.Tensor | None,
             image_size: int, upsample: int) -> ProjContext:
    stage = flow.descriptor["stage"]
    size = int(image_size) or _ENCODE[stage][0]
    hidden = int(enc.descriptor["config"]["hidden_size"])
    proj_in = int(flow.descriptor["config"]["proj_in"])
    if proj_in == hidden:
        up = 0
    elif proj_in == 2 * hidden:
        up = int(upsample) or _ENCODE[stage][1]
    else:
        raise g.UserError(f"the {stage} stage takes {proj_in} projected channels; this encoder gives {hidden} (or {2 * hidden} with NAF)")
    patch = int(enc.descriptor["config"]["patch_size"])
    if size % patch or (up and up % (size // patch)):
        raise g.UserError(f"image_size {size} must be a multiple of the {patch} px patch, and upsample {up} a multiple of {size // patch}")
    entry = ctx.models.materialize(enc)
    with ctx.models.use(entry):
        device = next(entry.module.parameters()).device
        glob, proj = conditioner.condition(entry.module, prompt.images(size).to(device), prompt.c2w, prompt.fov, prompt.mesh_scale, grid=grid,
                                       coords=coords, upsample=up)
    ctx.log.info("Pixal3D %s context: %d view(s) at %d px%s, %d cells of %d^3, %d channels", stage, prompt.views, size,
                 f", NAF {up} px" if up else "", proj.shape[0], grid, proj.shape[1])
    return ProjContext(glob.float().cpu(), proj.float().cpu()[None])


@g.node(
    id="LoadPixal3DModel",
    version="1.0",
    title="Load Pixal3D model",
    category="loaders/3d",
    keywords=[
        "pixal3d", "image to 3d", "pixel aligned", "sparse structure", "structured latent", "multiview", "load diffusion model",
        "UNETLoader",
    ],
    description="Read one Pixal3D stage: the sparse-structure flow, the shape flow (512 or 1024) or the texture flow (1024). A "
                "repackaged file holds all four stages; choose one. Multi-view checkpoints load the same way. `auto` computes in "
                "bf16 on a GPU (the release's precision) and fp32 on a CPU-only machine.",
    inputs=[
        In("file", "ModelFile<mesh_model>", widget=g.w.model("mesh_model", "pixal3d")),
        In("stage", "String", default="auto", choices=["auto", *loaders.STAGES],
           description="auto for a one-stage file; for the all-stages file the stage to read."),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("model", MODEL), Out("stage", "String")],
    device="cpu",
    cache="memory",
)
def load_pixal3d_model(ctx: g.Context, *, file, stage, dtype, residency: str = "auto") -> dict:
    path = Path(ctx.resolve_model(file))
    descriptor = g.with_residency(loaders.describe(path, ref=file, stage=stage, dtype=dtype), residency)
    cfg = descriptor["config"]["flow"]
    ctx.log.info("%s: Pixal3D %s (%s-view weights), %d blocks x %d, projected %d, compute %s", path.name, descriptor["stage"], descriptor["views"],
                 cfg["num_blocks"], cfg["model_channels"], descriptor["config"]["proj_in"], descriptor["dtype"])
    return {"model": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=loaders.ARCH), "stage": descriptor["stage"]}


@g.node(
    id="LoadPixal3DEncoder",
    version="1.1",
    title="Load Pixal3D encoder",
    category="loaders/3d",
    keywords=["pixal3d", "dinov3", "naf", "feature upsampler", "image encoder"],
    description="Read the Pixal3D image encoder: DINOv3 ViT-L/16 with the NAF feature upsampler in one safetensors file "
                "(dino_v3_L_naf). A DINOv3 file without NAF only serves the sparse-structure stage.",
    inputs=[
        In("file", "ModelFile<image_encoder>", widget=g.w.model("image_encoder", "dinov3")),
        In("dtype", "String", default="auto", choices=["auto", *conditioner.DTYPES], advanced=True,
           description="DINOv3's precision (auto: fp32, as the release); NAF always runs in fp32."),
        g.residency_input(),
    ],
    outputs=[Out("encoder", ENCODER)],
    device="cpu",
    cache="memory",
)
def load_pixal3d_encoder(ctx: g.Context, *, file, dtype, residency: str = "auto") -> dict:
    dtype = "fp32" if dtype == "auto" else dtype
    path = Path(ctx.resolve_model(file))
    descriptor = g.with_residency(conditioner.describe(path, ref=file, dtype=dtype), residency)
    descriptor["arch"] = "pixal3d_encoder"
    c = descriptor["config"]
    ctx.log.info("%s: DINOv3 %d layers x %d, patch %d, %s, %s", path.name, c["num_hidden_layers"], c["hidden_size"], c["patch_size"], dtype,
                 "with NAF" if descriptor["naf"] else "no NAF")
    return {"encoder": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch="pixal3d_encoder")}


def _rgba(ctx: g.Context, frames: torch.Tensor, mask, mask_is: str) -> np.ndarray:
    """`[V, H, W, 4]` uint8 of the images and their object alpha (opaque without a mask)."""
    rgb = (frames.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    if mask is None:
        ctx.log.warning("no mask: the whole image is the prompt; Pixal3D expects one object on a removed background")
        alpha = np.full(rgb.shape[:3], 255, dtype=np.uint8)
    else:
        a = mask_of(mask)
        if mask_is == "background":
            a = 1.0 - a
        elif mask_is != "object":
            raise g.UserError(f"mask_is must be object or background, got {mask_is!r}")
        if a.shape[0] == 1 and frames.shape[0] > 1:
            a = a.expand(frames.shape[0], -1, -1)
        if tuple(a.shape) != tuple(frames.shape[:3]):
            raise g.UserError(f"the mask is {tuple(a.shape)} but the images are {tuple(frames.shape[:3])} (batch, height, width)")
        alpha = (a.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    return np.concatenate([rgb, alpha[..., None]], axis=-1)


def prepare_single(rgba: np.ndarray, *, margin: float = 1.1) -> np.ndarray:
    """The release's single-image preparation (`Pixal3DImageTo3DPipeline.preprocess_image`): at most 1024 px, a square crop of
    `margin` x the object's box (alpha > 0.8) around its centre, composited on black. Returns `[H, W, 3]` uint8."""
    from PIL import Image

    pil = Image.fromarray(rgba, "RGBA")
    scale = min(1.0, 1024 / max(pil.size))
    if scale < 1:
        pil = pil.resize((int(pil.width * scale), int(pil.height * scale)), Image.Resampling.LANCZOS)
    arr = np.array(pil)
    ys, xs = np.nonzero(arr[:, :, 3] > 0.8 * 255)
    if xs.size == 0:
        raise g.UserError("the mask leaves nothing of the object (no pixel above 0.8); remove the background first")
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    size = int(max(x1 - x0, y1 - y0) * margin)
    out = np.array(pil.crop((cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2))).astype(np.float32) / 255
    out = out[:, :, :3] * out[:, :, 3:4]
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


@g.node(
    id="Pixal3DImagePrompt",
    version="1.0",
    title="Pixal3D image prompt",
    category="3d/pixal3d",
    keywords=["pixal3d", "image prompt", "camera", "field of view", "single view"],
    description="One object image as the Pixal3D prompt: cropped square around the object (1.1 x its box), composited on black, "
                "with the camera Pixal3D projects through. The field of view is that of the cropped square, not of the whole photo, "
                "and it is not estimated: 20 degrees is a good start, and the template uses it. Remove the background first (a "
                "background-removal node gives the mask).",
    inputs=[
        In("image", "Image"),
        In("mask", "Mask", optional=True, description="The object's alpha, or its inverse (see mask_is)."),
        In("mask_is", "String", default="object", choices=["object", "background"],
           description="object: 1 = object, as a background-removal node or Load image (a PNG's transparency) gives it. "
                       "background: 1 = background."),
        In("fov", "Float", default=round(math.degrees(camera.DEFAULT_FOV), 2), min=1.0, max=120.0, step=0.1, label="Field of view",
           description="Horizontal field of view in degrees of the square around the object, which is narrower than the photo's. Product "
                       "pictures and shots from a distance: 10 to 20. A phone photo: about 40 when the object fills half of its width, 25 "
                       "when it fills a third. Too wide a value bends the object and can leave loose parts beside it."),
        In("mesh_scale", "Float", default=1.0, min=0.25, max=4.0, step=0.05, advanced=True,
           description="Object scale in the unit cube (the release uses 1)."),
    ],
    outputs=[Out("prompt", PROMPT), Out("image", "Image")],
    device="cpu",
    cache="memory",
)
def pixal3d_image_prompt(ctx: g.Context, *, image, mask=None, mask_is="object", fov, mesh_scale=1.0) -> dict:
    frames = rgb_of(image)
    if frames.shape[0] != 1:
        raise g.UserError(f"Pixal3D image prompt takes one image, got a batch of {frames.shape[0]}; use the multi-view prompt for posed views")
    rgb = prepare_single(_rgba(ctx, frames, mask, mask_is)[0])
    fov_rad = math.radians(float(fov))
    distance = camera.distance_for_fov(fov_rad, float(mesh_scale), 512)
    pixels = np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.uint8)], axis=-1)[None]
    prompt = Pixal3DPrompt(torch.from_numpy(pixels), camera.front(distance)[None], torch.tensor([fov_rad]), float(mesh_scale), "single")
    ctx.log.info("Pixal3D prompt %dx%d, fov %.2f deg, camera distance %.4f", rgb.shape[1], rgb.shape[0], float(fov), distance)
    return {"prompt": prompt, "image": g.ImageValue(torch.from_numpy(rgb.astype(np.float32) / 255)[None])}


def _angles(text: str, count: int, what: str) -> list[float]:
    parts = [p for p in str(text).replace(";", ",").split(",") if p.strip()]
    if not parts:
        return [0.0] * count
    try:
        values = [float(p) for p in parts]
    except ValueError:
        raise g.UserError(f"{what} must be numbers in degrees separated by commas, got {text!r}") from None
    if len(values) != count:
        raise g.UserError(f"{what} lists {len(values)} angle(s) for {count} view(s)")
    return values


@g.node(
    id="Pixal3DMultiViewPrompt",
    version="1.0",
    title="Pixal3D multi-view prompt",
    category="3d/pixal3d",
    keywords=["pixal3d", "multiview", "multi view", "turnaround", "posed views", "camera"],
    description="Several posed views of one object as the Pixal3D prompt, for the multi-view checkpoints. The first view is the "
                "main (front) one; each view sits on an orbit around the object at its azimuth (degrees about the up axis; 90 = "
                "seen from the object's right) and elevation, all with the same field of view and distance. The views are used as "
                "framed (square images, the object centred), premultiplied by their mask.",
    inputs=[
        In("images", "Image", variadic=(1, 16), description="The views, main view first (each input one image or a batch)."),
        In("masks", "Mask", variadic=(0, 16), description="The objects' alphas, one per view in the same order, or their inverses (see "
                                                          "mask_is); none = the views are used whole."),
        In("mask_is", "String", default="object", choices=["object", "background"]),
        In("azimuths", "String", default="0, 90, 180, 270", description="One azimuth per view in degrees, comma-separated."),
        In("elevations", "String", default="", description="One elevation per view in degrees (empty = all 0)."),
        In("fov", "Float", default=20.0, min=1.0, max=120.0, step=0.1, label="Field of view", description="Horizontal field of view in degrees."),
        In("distance", "Float", default=0.0, min=0.0, max=100.0, step=0.01,
           description="Camera distance from the object's centre (unit cube); 0 = the distance at which the object fills the frame."),
        In("mesh_scale", "Float", default=1.0, min=0.25, max=4.0, step=0.05, advanced=True),
    ],
    outputs=[Out("prompt", PROMPT)],
    device="cpu",
    cache="memory",
)
def pixal3d_multiview_prompt(ctx: g.Context, *, images, masks=None, mask_is="object", azimuths, elevations, fov, distance, mesh_scale=1.0) -> dict:
    items = images if isinstance(images, list) else [images]
    frames = [rgb_of(v, f"images[{i}]") for i, v in enumerate(items)]
    if any(f.shape[1:] != frames[0].shape[1:] for f in frames):
        raise g.UserError("the views must all have the same size")
    frames = torch.cat(frames)
    mask_items = [m for m in (masks if isinstance(masks, list) else [masks]) if m is not None]
    masks = g.MaskValue(torch.cat([mask_of(m, f"masks[{i}]") for i, m in enumerate(mask_items)])) if mask_items else None
    views = int(frames.shape[0])
    if frames.shape[1] != frames.shape[2]:
        ctx.log.warning("the views are %dx%d, not square; they are stretched to a square as the release does", frames.shape[2], frames.shape[1])
    az = _angles(azimuths, views, "azimuths")
    el = _angles(elevations, views, "elevations")
    fov_rad = math.radians(float(fov))
    d = float(distance) or camera.distance_for_fov(fov_rad, float(mesh_scale), 512)
    rgba = _rgba(ctx, frames, masks, mask_is)
    c2w = camera.relative(torch.stack([camera.orbit(a, e, d) for a, e in zip(az, el)]))
    prompt = Pixal3DPrompt(torch.from_numpy(rgba), c2w, torch.full((views,), fov_rad), float(mesh_scale), "multi")
    ctx.log.info("Pixal3D multi-view prompt: %d views (azimuths %s), fov %.2f deg, distance %.4f", views, az, float(fov), d)
    return {"prompt": prompt}


@g.node(
    id="Pixal3DSparseStructure",
    version="1.1",
    title="Pixal3D sparse structure",
    category="3d/pixal3d",
    keywords=["occupancy", "voxels", "sparse structure flow", "pixal3d"],
    description="Sample the coarse occupancy of the object, aligned with the prompt's pixels: the sparse-structure flow denoises a "
                "16^3 latent conditioned on the back-projected features, TRELLIS's decoder turns it into 64^3 occupancy, max-pooled "
                "to `resolution` (32, as the release).",
    inputs=[
        In("flow", MODEL, description="The Pixal3D sparse-structure flow."),
        In("decoder", DECODER, description="The TRELLIS sparse-structure decoder (Load TRELLIS.2 model)."),
        In("encoder", ENCODER),
        In("prompt", PROMPT),
        *_sampler_inputs("sparse_structure"),
        In("resolution", "Int", default=32, min=4, max=64, step=4, description="Grid of the occupied cells (32 in the release)."),
        *_ENCODE_INPUTS,
    ],
    outputs=[Out("voxels", VOXELS), Out("count", "Int")],
    device="gpu", models=["flow", "decoder", "encoder"], chain=True,
    cache="memory",
)
def pixal3d_sparse_structure(ctx: g.Context, *, flow, decoder, encoder, prompt, seed, steps, cfg, cfg_rescale, cfg_start,
                             cfg_end, rescale_t, resolution, image_size=0, upsample=0) -> dict:
    unread_settings(ctx, flow, decoder, encoder)
    _stage(flow, ("ss_flow",), "flow")
    if decoder.descriptor.get("stage") != "ss_decoder":
        raise g.UserError("decoder must be the TRELLIS sparse-structure decoder (ss_dec_conv3d_16l8)")
    cfg = flow.descriptor["config"]["flow"]
    grid, cin = int(cfg["resolution"]), int(cfg["in_channels"])
    cond = _context(ctx, encoder, prompt, flow, grid, None, image_size, upsample)
    noise = ctx.noise(int(seed), (1, cin, grid, grid, grid))
    f_entry = ctx.models.materialize(flow)
    with ctx.models.use(f_entry):
        model = f_entry.module
        device = next(model.parameters()).device
        c = cond.to(device)
        z = sample(lambda x, t, k: model(x, t, k), noise.to(device), c, c.zeros(), batch=1, steps=int(steps), guidance=float(cfg),
                   guidance_rescale=float(cfg_rescale), interval=(float(cfg_start), float(cfg_end)), rescale_t=float(rescale_t),
                   on_step=_steps(ctx, int(steps)))
    d_entry = ctx.models.materialize(decoder)
    with ctx.models.use(d_entry):
        dec = d_entry.module
        occupied = dec(z.to(next(dec.parameters()).device).float()) > 0
    size = occupied.shape[2]
    if resolution > size or size % resolution:
        raise g.UserError(f"resolution {resolution} does not divide the decoder's {size}^3 occupancy")
    if resolution != size:
        r = size // resolution
        occupied = torch.nn.functional.max_pool3d(occupied.float(), r, r, 0) > 0.5
    coords = torch.argwhere(occupied[0, 0]).int().cpu()
    if coords.shape[0] == 0:
        raise g.UserError("the sparse structure is empty (no occupied cell); try another seed, field of view or a clearer object image")
    ctx.log.info("Pixal3D sparse structure: %d of %d^3 cells occupied (latent mean %.4f std %.4f)", coords.shape[0], resolution,
                 float(z.mean()), float(z.std()))
    return {"voxels": Voxels(coords, int(resolution), up="y", drawn=noise.numel()), "count": int(coords.shape[0])}


def _slat(ctx: g.Context, flow: g.ModelHandle, cond: ProjContext, coords: torch.Tensor, noise: torch.Tensor, concat: torch.Tensor | None,
          params: dict) -> torch.Tensor:
    entry = ctx.models.materialize(flow)
    with ctx.models.use(entry):
        model = entry.module
        device = next(model.parameters()).device
        c = cond.to(device)
        full = torch.cat([torch.zeros(coords.shape[0], 1, dtype=torch.int32), coords], dim=1).to(device)
        extra = None if concat is None else concat.to(device)
        out = sample(lambda x, t, k: model(x, full, t, ProjContext(k.tokens, k.proj[0]), extra), noise.to(device), c, c.zeros(), batch=1,
                     std=_sparse_std, on_step=_steps(ctx, params["steps"]), **params)
    return out.float().cpu()


@g.node(
    id="Pixal3DShapeLatent",
    version="1.1",
    title="Pixal3D shape latent",
    category="3d/pixal3d",
    keywords=["structured latent", "shape flow", "geometry latent", "pixal3d"],
    description="Sample the TRELLIS.2 shape latent on the occupied cells with a Pixal3D shape flow: 512 on the 32^3 sparse "
                "structure, 1024 on the upsampled cells of a 512 shape (64^3 to 96^3). The result is denormalised, ready for the "
                "TRELLIS.2 shape decoder.",
    inputs=[
        In("flow", MODEL, description="A Pixal3D shape flow (512 or 1024)."),
        In("encoder", ENCODER),
        In("prompt", PROMPT),
        In("voxels", VOXELS),
        *_sampler_inputs("shape_slat"),
        *_ENCODE_INPUTS,
    ],
    outputs=[Out("latent", LATENT)],
    device="gpu", models=["flow", "encoder"], chain=True,
    cache="memory",
)
def pixal3d_shape_latent(ctx: g.Context, *, flow, encoder, prompt, voxels, seed, steps, cfg, cfg_rescale, cfg_start, cfg_end,
                         rescale_t, image_size=0, upsample=0) -> dict:
    unread_settings(ctx, flow, encoder)
    _stage(flow, ("shape_512", "shape_1024"), "flow")
    if len(voxels) == 0:
        raise g.UserError("the voxel set is empty")
    cond = _context(ctx, encoder, prompt, flow, voxels.resolution, voxels.coords, image_size, upsample)
    noise, drawn = draw(ctx, seed, voxels.drawn, len(voxels), int(flow.descriptor["config"]["flow"]["in_channels"]))
    feats = _slat(ctx, flow, cond, voxels.coords, noise, None, _params(steps, cfg, cfg_rescale, cfg_start, cfg_end, rescale_t))
    mean, std = _norm("shape")
    latent = Trellis2Latent(feats * std + mean, voxels.coords, voxels.resolution, "shape", 16 * voxels.resolution, drawn, voxels.up)
    ctx.log.info("Pixal3D %s at %d", latent.stats(), latent.resolution)
    return {"latent": latent}


@g.node(
    id="Pixal3DTextureLatent",
    version="1.1",
    title="Pixal3D texture latent",
    category="3d/pixal3d",
    keywords=["structured latent", "texture flow", "pbr latent", "material latent", "pixal3d"],
    description="Sample the TRELLIS.2 texture (PBR) latent from a shape latent with the Pixal3D texture flow (trained for the "
                "1024 cascade's cells). The result is denormalised, ready for the TRELLIS.2 texture decoder.",
    inputs=[
        In("flow", MODEL, description="The Pixal3D texture flow (1024)."),
        In("encoder", ENCODER),
        In("prompt", PROMPT),
        In("shape", LATENT, description="The shape latent."),
        *_sampler_inputs("tex_slat"),
        *_ENCODE_INPUTS,
    ],
    outputs=[Out("latent", LATENT)],
    device="gpu", models=["flow", "encoder"], chain=True,
    cache="memory",
)
def pixal3d_texture_latent(ctx: g.Context, *, flow, encoder, prompt, shape, seed, steps, cfg, cfg_rescale, cfg_start, cfg_end,
                           rescale_t, image_size=0, upsample=0) -> dict:
    unread_settings(ctx, flow, encoder)
    _stage(flow, ("tex_1024",), "flow")
    if shape.kind != "shape":
        raise g.UserError("shape must be a shape latent (from Pixal3D or TRELLIS.2 shape latent)")
    cfg = flow.descriptor["config"]["flow"]
    mean, std = _norm("shape")
    shape_norm = (shape.feats - mean) / std
    extra = int(cfg["in_channels"]) - shape_norm.shape[1]
    if extra <= 0:
        raise g.UserError(f"this texture flow takes {cfg['in_channels']} channels, not more than the shape latent's {shape_norm.shape[1]}")
    cond = _context(ctx, encoder, prompt, flow, shape.grid, shape.coords, image_size, upsample)
    noise, drawn = draw(ctx, seed, shape.drawn, len(shape), extra)
    feats = _slat(ctx, flow, cond, shape.coords, noise, shape_norm, _params(steps, cfg, cfg_rescale, cfg_start, cfg_end, rescale_t))
    t_mean, t_std = _norm("tex")
    latent = Trellis2Latent(feats * t_std + t_mean, shape.coords, shape.grid, "texture", shape.resolution, drawn, shape.up)
    ctx.log.info("Pixal3D %s at %d", latent.stats(), latent.resolution)
    return {"latent": latent}
