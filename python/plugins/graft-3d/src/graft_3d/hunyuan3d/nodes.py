"""Hunyuan3D 2.1 shape nodes: load the model file, encode the image prompt, sample the shape latent, decode it to a mesh.

The release's defaults: the object centred on white with a 0.15 border at the DINOv2 input size (518 px), 50 flow steps
with CFG 5, and the latent decoded on a 256-cell grid over [-1.01, 1.01]^3 (384 for finer detail) and extracted at
level 0 with marching cubes. The mesh is y-up.
"""

from __future__ import annotations

from pathlib import Path

import graft as g
from graft import In, Out

from graft_3d.hunyuan3d import loaders
from graft_3d.hunyuan3d.config import BOX, Conventions
from graft_3d.hunyuan3d.image import features, prepare
from graft_3d.hunyuan3d.mcubes import marching_cubes, signed_volume
from graft_3d.hunyuan3d.sampler import sample
from graft_3d.hunyuan3d.vae import decode_volume
from graft_3d.hunyuan3d.values import COND_KIND, LATENT_KIND, Hunyuan3DCond, Hunyuan3DLatent
from graft_3d.mesh.mesh import Mesh
from graft_3d.mesh.nodes import MESH
from graft_core.toolkit.descriptors import handle
from graft_core.toolkit.images import mask_of, rgb_of
from graft_core.toolkit.sampling import unread_settings

MODEL = f"Model<{loaders.ARCH}>"
VAE = f"Model<{loaders.VAE_ARCH}>"
ENCODER = f"Model<{loaders.DINO_ARCH}>"
COND = f"Opaque<{COND_KIND}>"
LATENT = f"Opaque<{LATENT_KIND}>"


def _part(h: g.ModelHandle, want: str, port: str) -> None:
    if h.descriptor.get("part") != want:
        raise g.UserError(f"{port} must be the {want} output of Load Hunyuan3D 2.1, got {h.descriptor.get('part')!r}")


@g.node(
    id="LoadHunyuan3D",
    version="1.0",
    title="Load Hunyuan3D 2.1",
    category="loaders/3d",
    keywords=[
        "hunyuan3d", "hunyuan 3d", "image to 3d", "shape", "mesh generation", "dit", "shapevae", "load diffusion model", "UNETLoader",
    ],
    description="Read a Hunyuan3D 2.1 shape model file: the flow-matching DiT, the ShapeVAE and the DINOv2 image encoder are "
                "all in it (single-file safetensors, or the release's .ckpt read weights-only). auto computes in fp16 on a GPU "
                "and fp32 on a CPU-only machine. The weights carry the Tencent Hunyuan community licence.",
    inputs=[
        In("file", "ModelFile<mesh_model>", widget=g.w.model("mesh_model", loaders.ARCH)),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("model", MODEL), Out("vae", VAE), Out("encoder", ENCODER)],
    device="cpu",
    cache="memory",
)
def load_hunyuan3d(ctx: g.Context, *, file, dtype, residency: str = "auto") -> dict:
    path = Path(ctx.resolve_model(file))
    parts = loaders.describe(path, ref=file, dtype=dtype)
    c = parts["dit"]["config"]
    ctx.log.info("%s: Hunyuan3D 2.1 DiT %d blocks x %d (%d MoE, %d experts), VAE %d layers x %d, DINOv2 %d px, %s", path.name, c["depth"],
                 c["hidden"], len(c["moe_layers"]), c["num_experts"], parts["vae"]["config"]["decoder_layers"], parts["vae"]["config"]["width"],
                 parts["dino"]["config"]["image_size"], parts["dit"]["dtype"])
    return {"model": handle(g.with_residency(parts["dit"], residency)), "vae": handle(g.with_residency(parts["vae"], residency)),
            "encoder": handle(g.with_residency(parts["dino"], residency))}


@g.node(
    id="Hunyuan3DEncodeImage",
    version="1.0",
    title="Hunyuan3D encode image",
    category="3d/hunyuan3d",
    keywords=["image prompt", "image conditioning", "dinov2 features", "hunyuan3d"],
    description="The image prompt of Hunyuan3D 2.1: DINOv2 tokens of the object. With a mask the object is cropped, centred on "
                "white with a border and resized, as the release prepares it; without one the whole image is the object, so "
                "remove the background first (a background-removal node gives the mask).",
    inputs=[
        In("encoder", ENCODER),
        In("image", "Image"),
        In("mask", "Mask", optional=True, description="The object's alpha, or its inverse (see mask_is)."),
        In("mask_is", "String", default="object", choices=["object", "background"],
           description="object: 1 = object, as a background-removal node or Load image (a PNG's transparency) gives it. "
                       "background: 1 = background."),
        In("border_ratio", "Float", default=0.15, min=0.0, max=0.5, step=0.01, advanced=True,
           description="Empty margin around the object, as a fraction of the square input."),
    ],
    outputs=[Out("conditioning", COND)],
    device="gpu", models=["encoder"],
    cache="memory",
)
def hunyuan3d_encode_image(ctx: g.Context, *, encoder, image, mask=None, mask_is="object", border_ratio=0.15) -> dict:
    unread_settings(ctx, encoder)
    _part(encoder, "dino", "encoder")
    frames = rgb_of(image)
    if frames.shape[0] != 1:
        raise g.UserError(f"Hunyuan3D takes one image prompt, got a batch of {frames.shape[0]}; convert the batch to a list and map over it")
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
        ctx.log.warning("no mask: the whole image is the prompt; Hunyuan3D expects one object on a removed background")
    size = int(encoder.descriptor["config"]["image_size"])
    pixels = prepare(frames[0], alpha, size, float(border_ratio))
    entry = ctx.models.materialize(encoder)
    with ctx.models.use(entry):
        tokens = features(entry.module, pixels)
    ctx.log.info("DINOv2 tokens %s at %d px", tuple(tokens.shape), size)
    return {"conditioning": Hunyuan3DCond(tokens.cpu())}


@g.node(
    id="Hunyuan3DShapeLatent",
    version="1.1",
    title="Hunyuan3D shape latent",
    category="3d/hunyuan3d",
    keywords=["shape latent", "flow matching", "dit", "vecset", "hunyuan3d"],
    description="Sample the shape latent (4096 tokens) from the image conditioning with the Hunyuan3D 2.1 DiT: flow-matching "
                "Euler steps with classifier-free guidance against an all-zero negative.",
    inputs=[
        In("model", MODEL),
        In("conditioning", COND),
        In("seed", "Seed", default=g.seed("fixed", 42), widget=g.w.seed()),
        In("steps", "Int", default=50, min=2, max=200, widget=g.w.slider()),
        In("cfg", "Float", default=5.0, min=1.0, max=20.0, step=0.1, label="CFG",
           description="Classifier-free guidance strength (1 = no negative pass).", was=["guidance"]),
    ],
    outputs=[Out("latent", LATENT)],
    device="gpu", models=["model"], chain=True,
    cache="memory",
)
def hunyuan3d_shape_latent(ctx: g.Context, *, model, conditioning, seed, steps, cfg) -> dict:
    unread_settings(ctx, model)
    _part(model, "dit", "model")
    net_cfg = model.descriptor["config"]
    noise = ctx.noise(int(seed), (1, int(net_cfg["num_latents"]), int(net_cfg["in_channels"])))
    conv = Conventions.from_json(net_cfg.get("conv"))
    entry = ctx.models.materialize(model)
    step = ctx.step_callback(int(steps) - 1)
    with ctx.models.use(entry):
        net = entry.module
        device = g.module_device(net)
        z = sample(net, noise.to(device), conditioning.tokens.to(device), steps=int(steps), guidance=float(cfg),
                   noise_at_zero=conv.noise_at_zero, on_step=lambda i, _x: step(i))
    latent = Hunyuan3DLatent(z.cpu())
    ctx.log.info("shape latent %s", latent.stats())
    return {"latent": latent}


@g.node(
    id="Hunyuan3DDecodeShape",
    version="1.0",
    title="Hunyuan3D decode shape",
    category="3d/hunyuan3d",
    keywords=["shapevae", "marching cubes", "mesh extraction", "sdf", "hunyuan3d"],
    description="Decode a Hunyuan3D shape latent to a triangle mesh: the ShapeVAE evaluates the shape's field on a cubic grid "
                "over [-1.01, 1.01]^3 and marching cubes extracts the surface at the iso level. 256 cells per side is the "
                "default; 384 or 512 give finer detail for more time and memory.",
    inputs=[
        In("vae", VAE),
        In("latent", LATENT),
        In("resolution", "Int", default=256, min=16, max=512, step=16, description="Grid cells per side."),
        In("level", "Float", default=0.0, min=-1.0, max=1.0, step=0.01, advanced=True, description="Iso level of the field (0 = the surface)."),
        In("chunk", "Int", default=65536, min=1024, max=1048576, step=1024, advanced=True,
           description="Grid points decoded per pass (larger is faster and uses more memory)."),
    ],
    outputs=[Out("mesh", MESH), Out("vertices", "Int"), Out("faces", "Int")],
    device="gpu", models=["vae"],
    cache="memory",
)
def hunyuan3d_decode_shape(ctx: g.Context, *, vae, latent, resolution, level=0.0, chunk=65536) -> dict:
    unread_settings(ctx, vae)
    _part(vae, "vae", "vae")
    scale = float(vae.descriptor["config"]["scale_factor"])
    entry = ctx.models.materialize(vae)
    r = int(resolution)

    def on_chunk(c: int, n: int) -> None:
        ctx.progress(c + 1, n, "decode")
        ctx.check_cancelled()

    with ctx.models.use(entry, workspace=int(chunk) * int(vae.descriptor["config"]["mlp_hidden"]) * 4 * 2):
        values = decode_volume(entry.module, latent.latents / scale, r, chunk=int(chunk), on_chunk=on_chunk)
        inside = float((values > float(level)).float().mean())
        lo, hi = float(values.min()), float(values.max())
        verts, faces = marching_cubes(values, float(level), lo=-BOX, hi=BOX)
    verts, faces = verts.cpu(), faces.cpu()
    if faces.shape[0] == 0:
        raise g.UserError(f"the decoded field has no surface at level {level} ({inside:.1%} of the grid inside); try another seed or level")
    if signed_volume(verts, faces) < 0:  # the field is negative inside: turn the faces outwards
        faces = faces[:, [0, 2, 1]]
    mesh = Mesh(verts, faces, up="y", name="hunyuan3d")
    ctx.log.info("mesh: %d vertices, %d faces from a %d^3 grid (%.1f%% inside, field %.3f..%.3f)", mesh.num_vertices, mesh.num_faces, r,
                 100 * inside, lo, hi)
    return {"mesh": mesh, "vertices": mesh.num_vertices, "faces": mesh.num_faces}
