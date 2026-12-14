"""TRELLIS.2 nodes: load a stage, encode the image prompt, sample the sparse structure, then the shape and texture latents.

The 512 pipeline of the release: DINOv3 tokens of the prompt at 512 px; the sparse-structure flow (12 steps, CFG 7.5,
rescale 0.7, interval 0.6-1.0, time warp 5) and its decoder give a 64^3 occupancy, max-pooled to 32^3; the shape flow
(12 steps, CFG 7.5, rescale 0.5, interval 0.6-1.0, warp 3) samples 32 features per cell; the texture flow (12 steps, CFG
1.0, interval 0.6-0.9, warp 3) samples 32 more from the normalised shape latent. Decoding the latents to a mesh and PBR
voxels is the next stage's (the SC-VAE decoders). Each stage takes its own seed.
"""

from __future__ import annotations

import json
from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_3d.mesh.nodes import VOXELS
from graft_3d.mesh.voxels import Voxels
from graft_3d.trellis2 import dino, loaders
from graft_3d.trellis2.sampler import sample
from graft_3d.trellis2.values import COND_KIND, LATENT_KIND, Trellis2Cond, Trellis2Latent
from graft_core.image.tensors import mask_of, rgb_of

MODEL = "Model<trellis2>"
ENCODER = "Model<dinov3>"
COND = f"Opaque<{COND_KIND}>"
LATENT = f"Opaque<{LATENT_KIND}>"
_PIPELINE = json.loads((Path(__file__).parent / "configs" / "pipeline.json").read_text(encoding="utf-8"))


def _norm(which: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    n = _PIPELINE[f"{which}_slat_normalization"]
    return torch.tensor(n["mean"], device=device)[None], torch.tensor(n["std"], device=device)[None]


def _stage(handle: g.ModelHandle, want: str, port: str) -> None:
    got = handle.descriptor.get("stage")
    if got != want:
        raise g.UserError(f"{port} must be a TRELLIS.2 {want.replace('_', ' ')} checkpoint, got a {str(got).replace('_', ' ')} one")


def _sampler_inputs(which: str) -> list[In]:
    p = _PIPELINE[f"{which}_sampler"]["params"]
    return [
        In("seed", "Seed", default=g.seed("fixed", 42), widget=g.w.seed()),
        In("steps", "Int", default=int(p["steps"]), min=1, max=100, widget=g.w.slider()),
        In("guidance", "Float", default=float(p["guidance_strength"]), min=0.0, max=20.0, step=0.1, label="CFG",
           description="Classifier-free guidance strength inside the guidance interval (1 = no negative pass)."),
        In("guidance_rescale", "Float", default=float(p["guidance_rescale"]), min=0.0, max=1.0, step=0.05, advanced=True,
           description="Pulls the guided prediction's spread back towards the conditional one (0 = off)."),
        In("guidance_start", "Float", default=float(p["guidance_interval"][0]), min=0.0, max=1.0, step=0.05, advanced=True,
           description="Guidance applies while the flow time t (1 = noise, 0 = done) is between start and end."),
        In("guidance_end", "Float", default=float(p["guidance_interval"][1]), min=0.0, max=1.0, step=0.05, advanced=True),
        In("rescale_t", "Float", default=float(p["rescale_t"]), min=0.1, max=20.0, step=0.1, advanced=True, label="Time warp",
           description="Spends more steps near the noise end (1 = uniform)."),
    ]


@g.node(
    id="LoadTrellis2Model",
    version="1.0",
    title="Load TRELLIS.2 model",
    category="loaders/3d",
    keywords=["trellis", "trellis2", "image to 3d", "sparse structure", "structured latent"],
    description="Read one TRELLIS.2 checkpoint: the sparse-structure flow or its decoder, or a shape or texture flow (512 or 1024). "
                "The stage and network size come from the file. `auto` keeps the release's compute precision (bf16 flows, fp16 "
                "decoder) on a GPU and uses fp32 on a CPU-only machine.",
    inputs=[
        In("file", "ModelFile<mesh_model>", widget=g.w.model("mesh_model", "trellis2")),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("model", MODEL), Out("stage", "String")],
    device="cpu",
    cache="memory",
)
def load_trellis2_model(ctx: g.Context, *, file, dtype, residency: str = "auto") -> dict:
    path = Path(ctx.resolve_model(file))
    descriptor = g.with_residency(loaders.describe(path, ref=file, dtype=dtype), residency)
    cfg = descriptor["config"]
    ctx.log.info("%s: TRELLIS.2 %s, %s, compute %s", path.name, descriptor["stage"],
                 f"{cfg['num_blocks']} blocks x {cfg['model_channels']}" if "num_blocks" in cfg else f"channels {cfg['channels']}",
                 descriptor["dtype"])
    return {"model": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=loaders.ARCH), "stage": descriptor["stage"]}


@g.node(
    id="LoadDINOv3",
    version="1.0",
    title="Load DINOv3 encoder",
    category="loaders/3d",
    keywords=["dinov3", "dino", "image encoder", "vision encoder", "trellis conditioning"],
    description="Read a DINOv3 ViT image encoder folder (Hugging Face layout: config.json and one safetensors file), the image "
                "conditioner of TRELLIS.2 (ViT-L/16).",
    inputs=[
        In("folder", "ModelDir<image_encoder>", widget=g.w.model("image_encoder", "dinov3")),
        In("dtype", "String", default="fp32", choices=list(dino.DTYPES), advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("encoder", ENCODER)],
    device="cpu",
    cache="memory",
)
def load_dinov3(ctx: g.Context, *, folder, dtype, residency: str = "auto") -> dict:
    descriptor = g.with_residency(dino.describe(folder, dtype), residency)
    c = descriptor["config"]
    ctx.log.info("%s: DINOv3 %d layers x %d, patch %d, %s", descriptor["name"], c.get("num_hidden_layers", 0), c.get("hidden_size", 0),
                 c.get("patch_size", 0), dtype)
    return {"encoder": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=dino.ARCH)}


@g.node(
    id="Trellis2EncodeImage",
    version="1.0",
    title="TRELLIS.2 encode image",
    category="3d/trellis2",
    keywords=["image prompt", "image conditioning", "dinov3 features", "trellis"],
    description="The image prompt of TRELLIS.2: DINOv3 tokens of the object. With a mask (alpha, 1 = object) the image is "
                "cropped to the object, square, and premultiplied, as the release does; without one it is used whole, so remove "
                "the background first (a background-removal node gives the mask). 512 px feeds the 512 stages, 1024 the 1024 ones.",
    inputs=[
        In("encoder", ENCODER),
        In("image", "Image"),
        In("mask", "Mask", optional=True, description="The object's alpha, or its inverse (see mask_is)."),
        In("mask_is", "String", default="object", choices=["object", "background"],
           description="object: 1 = object (background-removal output). background: 1 = background, as Load image's mask from a "
                       "PNG's transparency."),
        In("resolution", "Int", default=512, min=512, max=1024, step=512, description="512 for the 512 stages, 1024 for the 1024 ones."),
        In("crop", "Bool", default=True, advanced=True, description="Crop to the mask's bounding box (alpha > 0.8)."),
    ],
    outputs=[Out("conditioning", COND)],
    device="gpu", models=["encoder"],
    cache="memory",
)
def trellis2_encode_image(ctx: g.Context, *, encoder, image, mask=None, mask_is="object", resolution, crop) -> dict:
    frames = rgb_of(image)
    if frames.shape[0] != 1:
        raise g.UserError(f"TRELLIS.2 takes one image prompt, got a batch of {frames.shape[0]}; convert the batch to a list and map over it")
    alpha = None
    if mask is not None:
        alpha = mask_of(mask)[0]
        if mask_is == "background":
            alpha = 1.0 - alpha
        elif mask_is != "object":
            raise g.UserError(f"mask_is must be object or background, got {mask_is!r}")
        if alpha.shape != frames.shape[1:3]:
            raise g.UserError(f"the mask is {alpha.shape[1]}x{alpha.shape[0]} but the image is {frames.shape[2]}x{frames.shape[1]}")
    else:
        ctx.log.warning("no mask: the whole image is the prompt; TRELLIS.2 expects one object on a removed background")
    if int(resolution) % 16:
        raise g.UserError(f"resolution must be a multiple of the 16 px patch, got {resolution}")
    pixels, box = dino.prepare(frames[0], alpha, int(resolution), crop=bool(crop))
    entry = ctx.models.materialize(encoder)
    with ctx.models.use(entry):
        device = next(entry.module.parameters()).device
        tokens = dino.features(entry.module, pixels.to(device))
    ctx.log.info("DINOv3 tokens %s at %d px%s", tuple(tokens.shape), resolution, f", crop box {box}" if box else "")
    return {"conditioning": Trellis2Cond(tokens.cpu(), int(resolution))}


def _steps(ctx: g.Context, total: int):
    step = ctx.step_callback(total)
    return lambda i: step(i)


@g.node(
    id="Trellis2SparseStructure",
    version="1.0",
    title="TRELLIS.2 sparse structure",
    category="3d/trellis2",
    keywords=["occupancy", "voxels", "sparse structure flow", "trellis"],
    description="Sample the coarse occupancy of the object: the sparse-structure flow denoises a 16^3 latent, the decoder turns it "
                "into 64^3 occupancy, max-pooled to `resolution` (32 for the 512 stages, 64 for 1024).",
    inputs=[
        In("flow", MODEL, description="The sparse-structure flow checkpoint."),
        In("decoder", MODEL, description="The sparse-structure decoder checkpoint."),
        In("conditioning", COND),
        *_sampler_inputs("sparse_structure"),
        In("resolution", "Int", default=32, min=4, max=64, step=4, description="Grid of the occupied cells: 32 (512 output) or 64 (1024)."),
    ],
    outputs=[Out("voxels", VOXELS), Out("count", "Int")],
    device="gpu", models=["flow", "decoder"], chain=True,
    cache="memory",
)
def trellis2_sparse_structure(ctx: g.Context, *, flow, decoder, conditioning, seed, steps, guidance, guidance_rescale, guidance_start,
                              guidance_end, rescale_t, resolution) -> dict:
    _stage(flow, "ss_flow", "flow")
    _stage(decoder, "ss_decoder", "decoder")
    grid = int(flow.descriptor["config"]["resolution"])
    cin = int(flow.descriptor["config"]["in_channels"])
    noise = ctx.noise(int(seed), (1, cin, grid, grid, grid))
    f_entry = ctx.models.materialize(flow)
    with ctx.models.use(f_entry):
        model = f_entry.module
        device = next(model.parameters()).device
        cond = conditioning.tokens.to(device)
        z = sample(lambda x, t, c: model(x, t, c), noise.to(device), cond, torch.zeros_like(cond), batch=1, steps=int(steps),
                   guidance=float(guidance), guidance_rescale=float(guidance_rescale), interval=(float(guidance_start), float(guidance_end)),
                   rescale_t=float(rescale_t), on_step=_steps(ctx, int(steps)))
    d_entry = ctx.models.materialize(decoder)
    with ctx.models.use(d_entry):
        dec = d_entry.module
        logits = dec(z.to(next(dec.parameters()).device).float())
    occupied = logits > 0
    size = occupied.shape[2]
    if resolution > size or size % resolution:
        raise g.UserError(f"resolution {resolution} does not divide the decoder's {size}^3 occupancy")
    if resolution != size:
        r = size // resolution
        occupied = torch.nn.functional.max_pool3d(occupied.float(), r, r, 0) > 0.5
    coords = torch.argwhere(occupied[0, 0]).int().cpu()
    if coords.shape[0] == 0:
        raise g.UserError("the sparse structure is empty (no occupied cell); try another seed or a clearer object image")
    ctx.log.info("sparse structure: %d of %d^3 cells occupied (decoder %d^3, latent mean %.4f std %.4f)", coords.shape[0], resolution, size,
                 float(z.mean()), float(z.std()))
    return {"voxels": Voxels(coords, int(resolution)), "count": int(coords.shape[0])}


def _sparse_std(x: torch.Tensor) -> torch.Tensor:
    """Population standard deviation over every feature of the (single) sample, as the release's sparse tensors compute it."""
    mean = x.mean()
    return ((x * x).mean() - mean * mean).sqrt()


def _slat(ctx: g.Context, flow: g.ModelHandle, conditioning: Trellis2Cond, coords: torch.Tensor, noise: torch.Tensor, concat: torch.Tensor | None,
          params: dict) -> torch.Tensor:
    entry = ctx.models.materialize(flow)
    with ctx.models.use(entry):
        model = entry.module
        device = next(model.parameters()).device
        cond = conditioning.tokens.to(device)
        full = torch.cat([torch.zeros(coords.shape[0], 1, dtype=torch.int32), coords], dim=1).to(device)
        extra = None if concat is None else concat.to(device)
        out = sample(lambda x, t, c: model(x, full, t, c, extra), noise.to(device), cond, torch.zeros_like(cond), batch=1,
                     std=_sparse_std, on_step=_steps(ctx, params["steps"]), **{k: v for k, v in params.items()})
    return out.float().cpu()


def _params(steps, guidance, guidance_rescale, guidance_start, guidance_end, rescale_t) -> dict:
    return {"steps": int(steps), "guidance": float(guidance), "guidance_rescale": float(guidance_rescale),
            "interval": (float(guidance_start), float(guidance_end)), "rescale_t": float(rescale_t)}


@g.node(
    id="Trellis2ShapeLatent",
    version="1.0",
    title="TRELLIS.2 shape latent",
    category="3d/trellis2",
    keywords=["structured latent", "shape flow", "geometry latent", "trellis"],
    description="Sample the shape latent on the occupied cells with the shape flow (512 for a 32^3 structure, 1024 for 64^3). "
                "The result is denormalised, ready for the shape decoder.",
    inputs=[
        In("flow", MODEL, description="A shape flow checkpoint (512 or 1024)."),
        In("conditioning", COND),
        In("voxels", VOXELS),
        *_sampler_inputs("shape_slat"),
    ],
    outputs=[Out("latent", LATENT)],
    device="gpu", models=["flow"], chain=True,
    cache="memory",
)
def trellis2_shape_latent(ctx: g.Context, *, flow, conditioning, voxels, seed, steps, guidance, guidance_rescale, guidance_start, guidance_end,
                          rescale_t) -> dict:
    _stage(flow, "shape_flow", "flow")
    if len(voxels) == 0:
        raise g.UserError("the voxel set is empty")
    cfg = flow.descriptor["config"]
    noise = ctx.noise(int(seed), (len(voxels), int(cfg["in_channels"])))
    feats = _slat(ctx, flow, conditioning, voxels.coords, noise, None, _params(steps, guidance, guidance_rescale, guidance_start, guidance_end, rescale_t))
    mean, std = _norm("shape", torch.device("cpu"))
    latent = Trellis2Latent(feats * std + mean, voxels.coords, voxels.resolution, "shape", 16 * voxels.resolution)
    ctx.log.info("%s at %d", latent.stats(), latent.resolution)
    return {"latent": latent}


@g.node(
    id="Trellis2TextureLatent",
    version="1.0",
    title="TRELLIS.2 texture latent",
    category="3d/trellis2",
    keywords=["structured latent", "texture flow", "pbr latent", "material latent", "trellis"],
    description="Sample the texture (PBR) latent from the shape latent with the texture flow of the same resolution. The result is "
                "denormalised, ready for the texture decoder.",
    inputs=[
        In("flow", MODEL, description="A texture flow checkpoint (512 or 1024)."),
        In("conditioning", COND),
        In("shape", LATENT, description="The shape latent."),
        *_sampler_inputs("tex_slat"),
    ],
    outputs=[Out("latent", LATENT)],
    device="gpu", models=["flow"], chain=True,
    cache="memory",
)
def trellis2_texture_latent(ctx: g.Context, *, flow, conditioning, shape, seed, steps, guidance, guidance_rescale, guidance_start, guidance_end,
                            rescale_t) -> dict:
    _stage(flow, "tex_flow", "flow")
    if shape.kind != "shape":
        raise g.UserError("shape must be a shape latent (from TRELLIS.2 shape latent)")
    cfg = flow.descriptor["config"]
    mean, std = _norm("shape", torch.device("cpu"))
    shape_norm = (shape.feats - mean) / std
    extra = int(cfg["in_channels"]) - shape_norm.shape[1]
    if extra <= 0:
        raise g.UserError(f"this texture flow takes {cfg['in_channels']} channels, not more than the shape latent's {shape_norm.shape[1]}")
    noise = ctx.noise(int(seed), (len(shape), extra))
    feats = _slat(ctx, flow, conditioning, shape.coords, noise, shape_norm, _params(steps, guidance, guidance_rescale, guidance_start, guidance_end, rescale_t))
    t_mean, t_std = _norm("tex", torch.device("cpu"))
    latent = Trellis2Latent(feats * t_std + t_mean, shape.coords, shape.grid, "texture", shape.resolution)
    ctx.log.info("%s at %d", latent.stats(), latent.resolution)
    return {"latent": latent}
