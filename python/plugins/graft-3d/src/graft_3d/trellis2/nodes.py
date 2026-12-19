"""TRELLIS.2 nodes: load a stage, encode the image prompt, sample the sparse structure, then the shape and texture latents.

The 512 pipeline of the release: DINOv3 tokens of the prompt at 512 px; the sparse-structure flow (12 steps, CFG 7.5,
rescale 0.7, interval 0.6-1.0, time warp 5) and its decoder give a 64^3 occupancy, max-pooled to 32^3; the shape flow
(12 steps, CFG 7.5, rescale 0.5, interval 0.6-1.0, warp 3) samples 32 features per cell; the texture flow (12 steps, CFG
1.0, interval 0.6-0.9, warp 3) samples 32 more from the normalised shape latent. The SC-VAE decoders turn the shape latent
into an O-Voxel (and its dual-grid surface) on a 16x finer grid and the texture latent into PBR attributes on the same
cells. The 1024 cascade samples the shape at 512, grows its cells with the shape decoder and samples again with the 1024
flow. Each stage takes its own seed and draws its noise after the stages before it, so one seed for all gives the release's noise. The textured mesh node is the release's GLB export: clean-up, simplification, UV
atlas and PBR texture bake from the O-Voxel.
"""

from __future__ import annotations

import json
from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_3d.mesh.nodes import MESH, VOXELS
from graft_3d.mesh.voxels import Voxels
from graft_3d.trellis2 import dino, export, loaders
from graft_3d.trellis2.ovoxel import KIND as OVOXEL_KIND
from graft_3d.trellis2.ovoxel import OVoxel, to_mesh
from graft_3d.trellis2.sampler import sample
from graft_3d.trellis2.sc_vae import shape_fields
from graft_3d.trellis2.sparse import Sparse
from graft_3d.trellis2.values import COND_KIND, LATENT_KIND, Trellis2Cond, Trellis2Latent, draw
from graft_core.toolkit.images import mask_of, rgb_of
from graft_core.toolkit.sampling import unread_settings

MODEL = "Model<trellis2>"
ENCODER = "Model<dinov3>"
COND = f"Opaque<{COND_KIND}>"
LATENT = f"Opaque<{LATENT_KIND}>"
OVOXEL = f"Opaque<{OVOXEL_KIND}>"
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


@g.node(
    id="LoadTrellis2Model",
    version="1.0",
    title="Load TRELLIS.2 model",
    category="loaders/3d",
    keywords=["trellis", "trellis2", "image to 3d", "sparse structure", "structured latent", "load diffusion model", "UNETLoader"],
    description="Read one TRELLIS.2 checkpoint: the sparse-structure flow or its decoder, a shape or texture flow (512 or 1024), "
                "or the shape or texture decoder (SC-VAE). The stage and network size come from the file. `auto` keeps the "
                "release's compute precision (bf16 flows, fp16 decoders) on a GPU and uses fp32 on a CPU-only machine.",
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
    if descriptor["stage"] in loaders.SC_VAES:
        size = f"levels {cfg['model_channels']}, blocks {cfg['num_blocks']}"
    elif "num_blocks" in cfg:
        size = f"{cfg['num_blocks']} blocks x {cfg['model_channels']}"
    else:
        size = f"channels {cfg['channels']}"
    ctx.log.info("%s: TRELLIS.2 %s, %s, compute %s", path.name, descriptor["stage"], size, descriptor["dtype"])
    return {"model": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=loaders.ARCH), "stage": descriptor["stage"]}


@g.node(
    id="LoadDINOv3",
    version="1.1",
    title="Load DINOv3 encoder",
    category="loaders/3d",
    keywords=["dinov3", "dino", "image encoder", "vision encoder", "trellis conditioning"],
    description="Read a DINOv3 ViT image encoder folder (Hugging Face layout: config.json and one safetensors file), the image "
                "conditioner of TRELLIS.2 (ViT-L/16).",
    inputs=[
        In("folder", "ModelDir<image_encoder>", widget=g.w.model("image_encoder", "dinov3")),
        In("dtype", "String", default="auto", choices=["auto", *dino.DTYPES], advanced=True, description="auto: fp32, as the release."),
        g.residency_input(),
    ],
    outputs=[Out("encoder", ENCODER)],
    device="cpu",
    cache="memory",
)
def load_dinov3(ctx: g.Context, *, folder, dtype, residency: str = "auto") -> dict:
    dtype = "fp32" if dtype == "auto" else dtype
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
           description="object: 1 = object, as a background-removal node or Load image (a PNG's transparency) gives it. "
                       "background: 1 = background."),
        In("resolution", "Int", default=512, min=512, max=1024, step=512, description="512 for the 512 stages, 1024 for the 1024 ones."),
        In("crop", "Bool", default=True, advanced=True, description="Crop to the mask's bounding box (alpha > 0.8)."),
    ],
    outputs=[Out("conditioning", COND)],
    device="gpu", models=["encoder"],
    cache="memory",
)
def trellis2_encode_image(ctx: g.Context, *, encoder, image, mask=None, mask_is="object", resolution, crop) -> dict:
    unread_settings(ctx, encoder)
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
    version="1.1",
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
def trellis2_sparse_structure(ctx: g.Context, *, flow, decoder, conditioning, seed, steps, cfg, cfg_rescale, cfg_start,
                              cfg_end, rescale_t, resolution) -> dict:
    unread_settings(ctx, flow, decoder)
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
                   guidance=float(cfg), guidance_rescale=float(cfg_rescale), interval=(float(cfg_start), float(cfg_end)),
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
    return {"voxels": Voxels(coords, int(resolution), drawn=noise.numel()), "count": int(coords.shape[0])}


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


def _params(steps, cfg, cfg_rescale, cfg_start, cfg_end, rescale_t) -> dict:
    return {"steps": int(steps), "guidance": float(cfg), "guidance_rescale": float(cfg_rescale),
            "interval": (float(guidance_start), float(guidance_end)), "rescale_t": float(rescale_t)}


@g.node(
    id="Trellis2ShapeLatent",
    version="1.1",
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
def trellis2_shape_latent(ctx: g.Context, *, flow, conditioning, voxels, seed, steps, cfg, cfg_rescale, cfg_start, cfg_end,
                          rescale_t) -> dict:
    unread_settings(ctx, flow)
    _stage(flow, "shape_flow", "flow")
    if len(voxels) == 0:
        raise g.UserError("the voxel set is empty")
    cfg = flow.descriptor["config"]
    noise, drawn = draw(ctx, seed, voxels.drawn, len(voxels), int(cfg["in_channels"]))
    feats = _slat(ctx, flow, conditioning, voxels.coords, noise, None, _params(steps, cfg, cfg_rescale, cfg_start, cfg_end, rescale_t))
    mean, std = _norm("shape", torch.device("cpu"))
    latent = Trellis2Latent(feats * std + mean, voxels.coords, voxels.resolution, "shape", 16 * voxels.resolution, drawn, voxels.up)
    ctx.log.info("%s at %d", latent.stats(), latent.resolution)
    return {"latent": latent}


@g.node(
    id="Trellis2TextureLatent",
    version="1.1",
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
def trellis2_texture_latent(ctx: g.Context, *, flow, conditioning, shape, seed, steps, cfg, cfg_rescale, cfg_start, cfg_end,
                            rescale_t) -> dict:
    unread_settings(ctx, flow)
    _stage(flow, "tex_flow", "flow")
    if shape.kind != "shape":
        raise g.UserError("shape must be a shape latent (from TRELLIS.2 shape latent)")
    cfg = flow.descriptor["config"]
    mean, std = _norm("shape", torch.device("cpu"))
    shape_norm = (shape.feats - mean) / std
    extra = int(cfg["in_channels"]) - shape_norm.shape[1]
    if extra <= 0:
        raise g.UserError(f"this texture flow takes {cfg['in_channels']} channels, not more than the shape latent's {shape_norm.shape[1]}")
    noise, drawn = draw(ctx, seed, shape.drawn, len(shape), extra)
    feats = _slat(ctx, flow, conditioning, shape.coords, noise, shape_norm, _params(steps, cfg, cfg_rescale, cfg_start, cfg_end, rescale_t))
    t_mean, t_std = _norm("tex", torch.device("cpu"))
    latent = Trellis2Latent(feats * t_std + t_mean, shape.coords, shape.grid, "texture", shape.resolution, drawn, shape.up)
    ctx.log.info("%s at %d", latent.stats(), latent.resolution)
    return {"latent": latent}


def _decode(ctx: g.Context, decoder: g.ModelHandle, latent: Trellis2Latent, guide: list[torch.Tensor] | None):
    entry = ctx.models.materialize(decoder)
    with ctx.models.use(entry), torch.no_grad():
        dec = entry.module
        device = next(dec.parameters()).device
        h, subs = dec(Sparse(latent.feats.to(device), latent.coords.to(device)), guide)
    return h, subs, dec.cfg, device


@g.node(
    id="Trellis2DecodeShape",
    version="1.0",
    title="TRELLIS.2 decode shape",
    category="3d/trellis2",
    keywords=["sc-vae", "shape decoder", "o-voxel", "flexible dual grid", "latent to mesh", "trellis"],
    description="Decode a shape latent with the shape decoder (SC-VAE) into an O-Voxel on a grid 16 times finer (512 or "
                "1024): which cells the surface passes through, a dual vertex per cell and the quads joining them. The mesh "
                "output is that surface, untextured and not yet cleaned (no hole filling or simplification). The O-Voxel feeds "
                "the texture decoder.",
    inputs=[
        In("decoder", MODEL, description="The shape decoder checkpoint (shape_dec_next_dc_f16c32)."),
        In("latent", LATENT, description="A shape latent."),
    ],
    outputs=[Out("ovoxel", OVOXEL), Out("mesh", MESH), Out("vertices", "Int"), Out("faces", "Int")],
    device="gpu", models=["decoder"], chain=True,
    cache="memory",
)
def trellis2_decode_shape(ctx: g.Context, *, decoder, latent) -> dict:
    unread_settings(ctx, decoder)
    _stage(decoder, "shape_decoder", "decoder")
    if latent.kind != "shape":
        raise g.UserError("latent must be a shape latent (from TRELLIS.2 shape latent)")
    h, subs, cfg, device = _decode(ctx, decoder, latent, None)
    resolution = latent.grid * cfg.upscale
    if resolution != latent.resolution:
        ctx.log.warning("the latent was sampled for %d but decodes at %d", latent.resolution, resolution)
    if len(h) == 0:
        raise g.UserError("the shape decoder kept no cell; the latent does not describe a surface")
    dual, crossed, split = shape_fields(h.feats, cfg.voxel_margin)
    ov = OVoxel(h.coords, resolution, dual, crossed, split, latent_coords=latent.coords, subdivisions=subs, up=latent.up)
    mesh = to_mesh(ov, device)
    ctx.log.info("O-Voxel: %d cells of %d^3 from %d latent tokens; surface %d vertices, %d faces", len(ov), resolution, len(latent),
                 mesh.num_vertices, mesh.num_faces)
    return {"ovoxel": ov, "mesh": mesh, "vertices": mesh.num_vertices, "faces": mesh.num_faces}


@g.node(
    id="Trellis2DecodeTexture",
    version="1.0",
    title="TRELLIS.2 decode texture",
    category="3d/trellis2",
    keywords=["sc-vae", "texture decoder", "pbr voxels", "base colour", "metallic roughness", "trellis"],
    description="Decode a texture latent with the texture decoder (SC-VAE) into PBR attributes (base colour, metallic, "
                "roughness, alpha) on the cells of the shape's O-Voxel; the decoder follows the shape decoder's subdivisions, so "
                "the texture latent must come from this shape latent. The mesh output is the shape's surface with the base "
                "colour and alpha as vertex colours and metallic / roughness as vertex attributes.",
    inputs=[
        In("decoder", MODEL, description="The texture decoder checkpoint (tex_dec_next_dc_f16c32)."),
        In("latent", LATENT, description="A texture latent."),
        In("shape", OVOXEL, description="The O-Voxel of TRELLIS.2 decode shape for the same object."),
    ],
    outputs=[Out("ovoxel", OVOXEL), Out("mesh", MESH)],
    device="gpu", models=["decoder"], chain=True,
    cache="memory",
)
def trellis2_decode_texture(ctx: g.Context, *, decoder, latent, shape) -> dict:
    unread_settings(ctx, decoder)
    _stage(decoder, "tex_decoder", "decoder")
    if latent.kind != "texture":
        raise g.UserError("latent must be a texture latent (from TRELLIS.2 texture latent)")
    if shape.latent_coords is None or not shape.subdivisions:
        raise g.UserError("shape must be the O-Voxel of TRELLIS.2 decode shape (it carries the subdivisions the texture follows)")
    if not torch.equal(latent.coords, shape.latent_coords):
        raise g.UserError("the texture latent was not sampled on the shape latent this O-Voxel was decoded from")
    h, _, _, device = _decode(ctx, decoder, latent, shape.subdivisions)
    coords = h.coords.cpu().to(torch.int32)
    if not torch.equal(coords, shape.coords):
        raise g.UserError("the texture decoder's cells differ from the shape's; decode the shape with the matching shape decoder")
    ov = shape.with_attrs(h.feats.cpu() * 0.5 + 0.5)
    mesh = to_mesh(ov, device)
    a = ov.attrs.clamp(0, 1)
    ctx.log.info("PBR voxels: %d cells; mean base colour %s, metallic %.3f, roughness %.3f, alpha %.3f", len(ov),
                 [round(float(v), 3) for v in a[:, 0:3].mean(0)], float(a[:, 3].mean()), float(a[:, 4].mean()), float(a[:, 5].mean()))
    return {"ovoxel": ov, "mesh": mesh}


def _pool(fine: torch.Tensor, lr: int, grid: int, up: str) -> torch.Tensor:
    """The cells of a `grid`^3 lattice that hold the cells `fine [N, 3]` of an `lr`^3 one. TRELLIS.2 numbers the cell a point
    falls into; Pixal3D's lattice (y up) has its points from face to face of the cube and takes the nearest."""
    at = (fine.float() + 0.5) / lr
    return ((at * (grid - 1)).round() if up == "y" else at * grid).int().unique(dim=0)


@g.node(
    id="Trellis2UpsampleStructure",
    version="1.0",
    title="TRELLIS.2 upsample structure",
    category="3d/trellis2",
    keywords=["cascade", "1024", "1536", "high resolution", "shape decoder upsample", "trellis"],
    description="The first step of the release's 1024 / 1536 cascade: the shape decoder grows the cells of a 512 shape latent "
                "and they are pooled to the grid of the target resolution (64 for 1024, 96 for 1536). Sample the shape latent "
                "again on them with the 1024 shape flow and 1024 conditioning. For 1536, the resolution steps down by 128 "
                "while the cells exceed max_tokens (never below 1024).",
    inputs=[
        In("decoder", MODEL, description="The shape decoder checkpoint."),
        In("latent", LATENT, description="The 512 shape latent."),
        In("resolution", "Int", default=1024, min=1024, max=1536, step=512, description="1024 or 1536."),
        In("max_tokens", "Int", default=49152, min=1024, max=262144, advanced=True,
           description="Largest cell count to sample at the target resolution (the release's default)."),
    ],
    outputs=[Out("voxels", VOXELS), Out("resolution", "Int"), Out("count", "Int")],
    device="gpu", models=["decoder"],
    cache="memory",
)
def trellis2_upsample_structure(ctx: g.Context, *, decoder, latent, resolution, max_tokens) -> dict:
    unread_settings(ctx, decoder)
    _stage(decoder, "shape_decoder", "decoder")
    if latent.kind != "shape":
        raise g.UserError("latent must be a shape latent (from TRELLIS.2 shape latent)")
    resolution = int(resolution)
    if resolution not in (1024, 1536):
        raise g.UserError(f"resolution must be 1024 or 1536, got {resolution}")
    entry = ctx.models.materialize(decoder)
    with ctx.models.use(entry), torch.no_grad():
        dec = entry.module
        device = next(dec.parameters()).device
        fine = dec.upsample_coords(Sparse(latent.feats.to(device), latent.coords.to(device))).float()
        up = dec.cfg.upscale
    lr = latent.grid * up
    hr = resolution
    while True:
        coords = _pool(fine, lr, hr // up, latent.up)
        if coords.shape[0] < int(max_tokens) or hr == 1024:
            break
        hr -= 128
    if hr != resolution:
        ctx.log.warning("too many cells for %d: the resolution is reduced to %d", resolution, hr)
    ctx.log.info("cascade: %d latent cells at %d grow to %d cells at %d (grid %d)", len(latent), latent.resolution, coords.shape[0], hr, hr // up)
    return {"voxels": Voxels(coords.cpu(), hr // up, up=latent.up, drawn=latent.drawn), "resolution": hr, "count": int(coords.shape[0])}


@g.node(
    id="Trellis2TexturedMesh",
    version="1.0",
    title="TRELLIS.2 textured mesh",
    category="3d/trellis2",
    keywords=["glb export", "uv unwrap", "texture bake", "pbr textures", "simplify", "decimate", "fill holes", "trellis"],
    description="The release's GLB export of an O-Voxel: the dual-grid surface is cleaned (degenerate and duplicate "
                "faces, floating parts), taken apart where more than two faces share an edge, wound consistently and outwards, small holes are filled, and it is simplified "
                "to the target face count; then it is UV-unwrapped into one atlas (xatlas; surfaces of many loose sheets, such as fur, by box projection) and the O-Voxel's PBR attributes are "
                "baked into a base colour + alpha texture and a metallic-roughness texture. Save it with Save mesh (GLB). Without "
                "PBR attributes (the O-Voxel of decode shape) the cleaned, simplified surface comes out untextured.",
    inputs=[
        In("ovoxel", OVOXEL, description="The O-Voxel of TRELLIS.2 decode texture (or decode shape, for geometry only)."),
        In("target_faces", "Int", default=500000, min=100, max=4000000, step=1000, label="Target faces",
           description="Simplify to at most this many triangles (the release's app default is 500,000). UV unwrapping runs on the CPU "
                       "and takes longer the more faces are kept."),
        In("texture_size", "Int", default=2048, min=256, max=8192, step=256, description="Width and height of both textures, in texels."),
        In("fill_holes", "Float", default=0.03, min=0.0, max=1.0, step=0.005, advanced=True, label="Fill holes up to",
           description="Largest hole perimeter that is closed, in object units (the object spans a unit cube); 0 = off."),
        In("min_part_area", "Float", default=0.00001, min=0.0, max=0.1, step=0.00001, advanced=True, label="Smallest part",
           description="Floating parts with a smaller surface area are removed (object units squared); 0 = keep all."),
        In("double_sided", "Bool", default=True, advanced=True, description="Mark the material double-sided, as the release does."),
    ],
    outputs=[Out("mesh", MESH), Out("vertices", "Int"), Out("faces", "Int")],
    device="any",
    cache="memory",
)
def trellis2_textured_mesh(ctx: g.Context, *, ovoxel, target_faces, texture_size, fill_holes, min_part_area, double_sided) -> dict:
    if len(ovoxel) == 0:
        raise g.UserError("the O-Voxel has no cells")
    if ovoxel.attrs is None:
        ctx.log.warning("the O-Voxel has no PBR attributes (decode texture gives them): the mesh is not textured")
    opts = export.ExportOptions(target_faces=int(target_faces), texture_size=int(texture_size), fill_holes=float(fill_holes),
                                min_part_area=float(min_part_area), double_sided=bool(double_sided))
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    if device.type != "cpu":
        ctx.models.trim(export.workspace(ovoxel, opts))
    try:
        with torch.no_grad():
            mesh = export.textured_mesh(ovoxel, opts, device, log=ctx.log.info, check=ctx.check_cancelled)
    except ValueError as e:
        raise g.UserError(str(e)) from e
    ctx.log.info("textured mesh: %s", mesh.summary())
    return {"mesh": mesh, "vertices": mesh.num_vertices, "faces": mesh.num_faces}
