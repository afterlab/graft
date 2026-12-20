"""Hunyuan3D 2.1 paint nodes: load the paint folder and DINOv2, render the views of a mesh, generate the PBR views, bake them.

A shape mesh (Hunyuan3D decode shape, or any mesh) is rendered from six orthographic views as normal and position maps;
the multi-view UNet paints albedo and metallic-roughness views from those and the image prompt; the views are baked back
into UV textures on the mesh, which Save mesh writes as a PBR GLB. Upscaling the views before the bake (Upscale image with
model, e.g. Real-ESRGAN x4) gives sharper textures. The weights carry the Tencent Hunyuan community licence.
"""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_3d.hunyuan3d.paint import loaders
from graft_3d.hunyuan3d.paint.bake import bake
from graft_3d.hunyuan3d.paint.config import ARCH, DINO_ARCH, VAE_ARCH, Conventions, scheduler_config
from graft_3d.hunyuan3d.paint.pipeline import decode, dino_features, encode, geometry, gltf_metallic_roughness, reference_image
from graft_3d.hunyuan3d.paint.pipeline import paint as run_paint
from graft_3d.hunyuan3d.paint.views import DEFAULT_VIEWS, FRONT, KIND, PaintViews, parse_views, render
from graft_3d.mesh.mesh import Mesh
from graft_3d.mesh.nodes import MESH
from graft_core.toolkit.descriptors import handle
from graft_core.toolkit.images import mask_of, rgb_of
from graft_core.toolkit.sampling import unread_settings

PAINT = f"Model<{ARCH}>"
VAE = f"Model<{VAE_ARCH}>"
ENCODER = f"Model<{DINO_ARCH}>"
VIEWS = f"Opaque<{KIND}>"

g.arch_spec(ARCH, "Hunyuan3D 2.1 paint", latent={"channels": 4, "downscale": 8})
g.arch_spec(VAE_ARCH, "Hunyuan3D 2.1 paint VAE", latent={"channels": 4, "downscale": 8})
g.category_label("3d/hunyuan3d", "Hunyuan3D")
g.model_rule("mesh_model", arch=ARCH, folder=True, description="Hunyuan3D 2.1 paint folder (multi-view PBR UNet, reference UNet, VAE)",
             config={"_class_name": "HunyuanPaintPipeline"}, files=["unet/diffusion_pytorch_model.*", "vae/diffusion_pytorch_model.*"])
g.model_rule("image_encoder", arch=DINO_ARCH, folder=True, description="DINOv2 ViT image encoder (Hugging Face folder)",
             config={"model_type": "dinov2"}, files=["config.json", "*.safetensors"])
g.declare_model(id="dinov2-giant", title="DINOv2 ViT-g/14 image encoder (Hunyuan3D paint)", kind="image_encoder", arch=DINO_ARCH, folder=True,
                license={"name": "apache-2.0", "url": "https://huggingface.co/facebook/dinov2-giant"},
                huggingface={"repo": "facebook/dinov2-giant", "revision": "611a9d42f2335e0f921f1e313ad3c1b7178d206d",
                             "patterns": ["config.json", "preprocessor_config.json", "model.safetensors"]},
                files=[{"path": "config.json", "size": 548, "sha256": "15d2e68b709674c0eb9bb5cc8b73e57ebe9a169a425bef224f46ae10053806a2"},
                       {"path": "preprocessor_config.json", "size": 436, "sha256": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828"},
                       {"path": "model.safetensors", "size": 4546005432, "sha256": "917d3c470db999d32a312f8542149be91c7cbac61ee8fb4b67ae3d82b79ce21f"}])


# The paint folder sits in the release's repo under hunyuan3d-paintpbr-v2-1/; only the files the nodes read are fetched (not the
# text and image encoder folders or the 2 GB fp32 copies), each from its own URL, installed in one folder of that name.
_TENCENT_REPO, _TENCENT_REV, _PAINT = "tencent/Hunyuan3D-2.1", "0b94677654c57bb9a6b6845cd7b704ccf551d327", "hunyuan3d-paintpbr-v2-1"
TENCENT_LICENSE = {
    "name": "Tencent Hunyuan 3D 2.1 Community License",
    "url": "https://huggingface.co/tencent/Hunyuan3D-2.1/blob/main/LICENSE",
    "note": "Not licensed in the European Union, the United Kingdom and South Korea. A licence from Tencent is needed once your products "
            "pass 1 million monthly active users. You may not use the model or its output to improve any other AI model.",
}
g.declare_model(id=_PAINT, title="Hunyuan3D 2.1 paint (multi-view PBR UNet, VAE)", kind="mesh_model", arch=ARCH, folder=True, license=TENCENT_LICENSE,
                huggingface={"repo": _TENCENT_REPO, "revision": _TENCENT_REV},
                files=[{"path": _p, "size": _n, "sha256": _h, "url": f"https://huggingface.co/{_TENCENT_REPO}/resolve/{_TENCENT_REV}/{_PAINT}/{_p}"}
                       for _p, _n, _h in (
                           ("model_index.json", 617, "5b4d5d7cf32171ae93cbed10e2b775419cc2a7cd23c2c2442657c357f454801c"),
                           ("scheduler/scheduler_config.json", 387, "9a6a7268e4d7c1bc5000450927070e338dc57a51f4530078627c88f5828e792d"),
                           ("unet/config.json", 911, "ce0c6d379e3b1d3e1f79338de70c80a1e36f17a6372439a8249b6fb0dfa1b608"),
                           ("unet/diffusion_pytorch_model.bin", 3925293863, "675a1b5cd0098b2002637c443946529c03c5cd54427f40245263350feb3dd5b8"),
                           ("vae/config.json", 553, "424117cb534ce03497c41305ed868980123917b2b6abba4bbaa615e968772903"),
                           ("vae/diffusion_pytorch_model.bin", 334707217, "1b4889b6b1d4ce7ae320a02dedaeff1780ad77d415ea0d744b476155c6377ddc"))])
# The upscaler for the painted views (Upscale image with model); a release file with no published hash, computed on download.
g.declare_model(id="realesrgan-x4plus", title="Real-ESRGAN x4plus (upscaler for the painted views)", kind="upscale",
                license={"name": "bsd-3-clause", "url": "https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE"},
                files=[{"path": "RealESRGAN_x4plus.pth", "size": 67040989, "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
                        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"}])


def _part(h: g.ModelHandle, want: str, port: str) -> None:
    if h.descriptor.get("part") != want:
        raise g.UserError(f"{port} must be the {want} output of Load Hunyuan3D 2.1 paint, got {h.descriptor.get('part')!r}")


@g.node(
    id="LoadHunyuan3DPaint",
    version="1.0",
    title="Load Hunyuan3D 2.1 paint",
    category="loaders/3d",
    keywords=[
        "hunyuan3d", "hunyuan 3d paint", "texture generation", "pbr texture", "multiview", "paintpbr", "dinov2",
        "load diffusion model", "UNETLoader",
    ],
    description="Read the Hunyuan3D 2.1 paint folder (hunyuan3d-paintpbr-v2-1: the multi-view PBR UNet with its reference UNet, and "
                "the VAE; its text and image encoder folders are not used) and the DINOv2 ViT-g/14 folder the paint model reads "
                "the image prompt with. auto computes in fp16 on a GPU and fp32 on a CPU-only machine. The paint weights carry the "
                "Tencent Hunyuan community licence.",
    inputs=[
        In("folder", "ModelDir<mesh_model>", widget=g.w.model("mesh_model", ARCH)),
        In("dino", "ModelDir<image_encoder>", widget=g.w.model("image_encoder", DINO_ARCH), description="facebook/dinov2-giant."),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("paint", PAINT), Out("vae", VAE), Out("encoder", ENCODER)],
    device="cpu",
    cache="memory",
)
def load_hunyuan3d_paint(ctx: g.Context, *, folder, dino, dtype, residency: str = "auto") -> dict:
    parts = loaders.describe(Path(folder.path), ref=folder, dtype=dtype)
    enc = loaders.describe_dino(Path(dino.path), ref=dino, dtype=dtype)
    want, got = parts["paint"]["config"]["dino_dim"], enc["config"].get("hidden_size")
    if got != want:
        raise g.UserError(f"the paint model reads {want}-wide DINOv2 features (ViT-g/14, facebook/dinov2-giant) but {Path(dino.path).name} "
                          f"is {got} wide")
    main = parts["paint"]["config"]["main"]
    ctx.log.info("%s: Hunyuan3D 2.1 paint UNet (%d input channels, widths %s) + reference UNet, DINOv2 %d layers x %d, %s",
                 Path(folder.path).name, main["in_channels"], main["block_out_channels"], enc["config"].get("num_hidden_layers", 0), got,
                 parts["paint"]["dtype"])
    return {"paint": handle(g.with_residency(parts["paint"], residency)), "vae": handle(g.with_residency(parts["vae"], residency)),
            "encoder": handle(g.with_residency(enc, residency))}


@g.node(
    id="Hunyuan3DPaintViews",
    version="1.0",
    title="Hunyuan3D paint views",
    category="3d/hunyuan3d",
    keywords=["multiview render", "normal map", "position map", "texture views", "hunyuan3d paint"],
    description="Render the views the paint model textures: orthographic cameras around the mesh (fitted to [-1, 1]^3), with its "
                "normal and position maps. Views are azimuth:elevation pairs in degrees; azimuth 0 looks at the side named by "
                "front (the side the image prompt shows). The default is front, right, back, left, top and bottom.",
    inputs=[
        In("mesh", MESH),
        In("views", "String", default=DEFAULT_VIEWS, description="azimuth:elevation pairs in degrees, comma separated."),
        In("front", "String", default="+z", choices=list(FRONT), description="The mesh axis the object faces (y is up)."),
        In("resolution", "Int", default=512, min=64, max=1024, step=64, description="Pixels per view (512 is the model's size)."),
    ],
    outputs=[Out("views", VIEWS), Out("normals", "Image"), Out("positions", "Image")],
    device="any",
    cache="memory",
)
def hunyuan3d_paint_views(ctx: g.Context, *, mesh: Mesh, views, front, resolution) -> dict:
    if mesh.num_faces == 0:
        raise g.UserError("the mesh has no faces; there is nothing to paint")
    m = mesh.y_up()
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    out = render(m.vertices, m.faces, parse_views(views), str(front), int(resolution), Conventions(), device=device)
    ctx.log.info("%d paint views at %d px, %.1f%% object pixels", out.count, out.size, 100.0 * float(out.mask.float().mean()))
    return {"views": out, "normals": g.ImageValue(out.normal), "positions": g.ImageValue(out.position)}


@g.node(
    id="Hunyuan3DPaint",
    version="1.1",
    title="Hunyuan3D paint",
    category="3d/hunyuan3d",
    keywords=["texture generation", "pbr", "albedo", "metallic roughness", "multiview diffusion", "hunyuan3d paint"],
    description="Paint the views of a mesh from an image prompt with the Hunyuan3D 2.1 multi-view PBR model: albedo and "
                "metallic-roughness (glTF packing: G roughness, B metallic) per view, in the views' order. With a mask the object "
                "is cropped and centred on white, as for the shape model; without one the whole image is the object.",
    inputs=[
        In("paint", PAINT),
        In("vae", VAE),
        In("encoder", ENCODER),
        In("views", VIEWS),
        In("image", "Image"),
        In("mask", "Mask", optional=True, description="The object's alpha, or its inverse (see mask_is)."),
        In("mask_is", "String", default="object", choices=["object", "background"],
           description="object: 1 = object, as a background-removal node or Load image (a PNG's transparency) gives it. "
                       "background: 1 = background."),
        In("seed", "Seed", default=g.seed("fixed", 42), widget=g.w.seed()),
        In("steps", "Int", default=30, min=2, max=100, widget=g.w.slider()),
        In("cfg", "Float", default=3.0, min=1.0, max=10.0, step=0.1, label="CFG",
           description="Classifier-free guidance on the image prompt (1 = one pass per step). 2 keeps the picture's colours; 3 and above make them "
                       "more saturated and darker.", was=["guidance"]),
    ],
    outputs=[Out("albedo", "Image"), Out("metallic_roughness", "Image")],
    device="gpu", models=["paint", "vae", "encoder"], chain=True,
    cache="memory",
)
def hunyuan3d_paint(ctx: g.Context, *, paint: g.ModelHandle, vae: g.ModelHandle, encoder: g.ModelHandle, views: PaintViews, image, mask=None,
                    mask_is="object", seed, steps, cfg) -> dict:
    unread_settings(ctx, paint, vae, encoder)
    _part(paint, "paint", "paint")
    _part(vae, "vae", "vae")
    if encoder.descriptor.get("part") != "dino" or encoder.descriptor.get("loader") != loaders.LOADERS["dino"]:
        raise g.UserError("encoder must be the encoder output of Load Hunyuan3D 2.1 paint (DINOv2 ViT-g/14)")
    conv = Conventions.from_json(views.conv)
    frames = rgb_of(image)
    if frames.shape[0] != 1:
        raise g.UserError(f"Hunyuan3D paint takes one image prompt, got a batch of {frames.shape[0]}")
    alpha = None
    if mask is not None:
        alpha = mask_of(mask)[0]
        alpha = 1.0 - alpha if mask_is == "background" else alpha
        if alpha.shape != frames.shape[1:3]:
            raise g.UserError(f"the mask is {alpha.shape[1]}x{alpha.shape[0]} but the image is {frames.shape[2]}x{frames.shape[1]}")
    else:
        ctx.log.warning("no mask: the whole image is the prompt; Hunyuan3D paint expects one object on a removed background")
    ref = reference_image(frames[0], alpha, views.size)

    v_entry = ctx.models.materialize(vae)
    with ctx.models.use(v_entry):
        geo = geometry(v_entry.module, views, conv)
        ref_latent = encode(v_entry.module, ref[None])
    d_entry = ctx.models.materialize(encoder)
    with ctx.models.use(d_entry):
        feats = dino_features(d_entry.module, ref, conv)
    n = views.count
    noise = ctx.noise(int(seed), (2 * n, 4, geo.shape[-2], geo.shape[-1]))
    step = ctx.step_callback(int(steps) - 1)
    p_entry = ctx.models.materialize(paint)
    with ctx.models.use(p_entry, workspace=6 << 30):
        net = p_entry.module
        device = next(net.parameters()).device
        lat = run_paint(net, geo.to(device), views, ref_latent.to(device), feats.to(device), noise.to(device), scheduler_config(Path(paint.descriptor["folder"])),
                    conv, steps=int(steps), guidance=float(cfg), on_step=lambda i, _x: (step(i), ctx.check_cancelled()))
    with ctx.models.use(v_entry):
        images = decode(v_entry.module, lat.flatten(0, 1))
    albedo, mr = images[:n], gltf_metallic_roughness(images[n:])
    ctx.log.info("painted %d views at %d px (%d steps, CFG %.1f); albedo mean %.3f, roughness mean %.3f, metallic mean %.3f", n, views.size, int(steps),
                 float(cfg), float(albedo.mean()), float(mr[..., 1][views.mask].mean()), float(mr[..., 2][views.mask].mean()))
    return {"albedo": g.ImageValue(albedo), "metallic_roughness": g.ImageValue(mr)}


@g.node(
    id="Hunyuan3DBakeTexture",
    version="1.0",
    title="Hunyuan3D bake texture",
    category="3d/hunyuan3d",
    keywords=["texture bake", "uv unwrap", "back projection", "pbr glb", "hunyuan3d paint"],
    description="Bake painted views into UV textures on the mesh they were rendered from: xatlas unwrap, depth-tested "
                "back-projection of every view (views facing the surface weigh more), unseen texels filled from the "
                "surface around them, seams padded. Put Clean up mesh before the views and this node: a generated mesh of "
                "100 000 faces unwraps in seconds and into far fewer charts than the raw one. The views may be upscaled first. The result carries a base-colour texture and, "
                "when given, a metallic-roughness texture (glTF PBR).",
    inputs=[
        In("mesh", MESH),
        In("views", VIEWS),
        In("albedo", "Image"),
        In("metallic_roughness", "Image", optional=True),
        In("texture_size", "Int", default=2048, min=256, max=8192, step=256),
        In("front_weight", "Float", default=1.0, min=0.1, max=10.0, step=0.1, advanced=True,
           description="Extra weight of the first (front) view, which follows the image prompt most closely."),
    ],
    outputs=[Out("mesh", MESH), Out("coverage", "Float")],
    device="any",
    cache="memory",
)
def hunyuan3d_bake_texture(ctx: g.Context, *, mesh: Mesh, views: PaintViews, albedo, metallic_roughness=None, texture_size=2048,
                           front_weight=1.0) -> dict:
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    stages = ["unwrap", "uv maps", "base_color", "metallic_roughness"]

    def progress(stage: str) -> None:
        ctx.progress(stages.index(stage) + 1, len(stages), stage)
        ctx.check_cancelled()

    try:
        out, summary = bake(mesh, views, rgb_of(albedo), None if metallic_roughness is None else rgb_of(metallic_roughness), size=int(texture_size),
                            front_weight=float(front_weight), device=device, progress=progress)
    except ValueError as err:
        raise g.UserError(str(err)) from err
    ctx.log.info("baked %s: %d charts, %.1f%% of the atlas used, %.1f%% of the texels seen by a view", out.summary(), summary["charts"],
                 100 * summary["atlas_utilization"], 100 * summary["coverage"])
    return {"mesh": out, "coverage": float(summary["coverage"])}
