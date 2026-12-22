"""Direct3D-V3 nodes: load the stages and the image encoder, then refine a coarse mesh with a picture through the cascade.

Direct3D-V3 (DreamTech and Nanjing University, MIT) does not make a shape from nothing: it takes a coarse mesh aligned with
the picture (TRELLIS.2's, in Graft's template) and resamples its surface as raw SDF voxels at 512, then 1024, then 1536
cells per side, each stage starting from the last one's surface. A white clay render or a normal map of the picture gives
finer relief than the photo itself. The mesh comes out y-up in the unit cube, simplified to a face budget.
"""

from __future__ import annotations

import time
from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_3d.direct3d import encoder as conditioner
from graft_3d.direct3d import loaders
from graft_3d.direct3d.fill import fill_holes
from graft_3d.direct3d.sampler import sample_x0
from graft_3d.direct3d.sparse_mc import sparse_marching_cubes
from graft_3d.direct3d.voxelize import mesh_patches
from graft_3d.mesh.clean import compact
from graft_3d.mesh.mesh import Mesh
from graft_3d.mesh.nodes import MESH
from graft_3d.mesh.simplify import simplify
from graft_core.toolkit.images import mask_of, rgb_of
from graft_core.toolkit.sampling import unread_settings

MODEL = f"Model<{loaders.ARCH}>"
MAX_TOKENS = 150_000
TARGET_FACES = 2_000_000
BYTES_PER_TOKEN = 80_000  # activations of one forward pass at 1536 wide (11 skip tensors, the MLP, attention), bf16

g.arch_spec(loaders.ARCH, "Direct3D-V3")
g.category_label("3d/direct3d", "Direct3D-V3")
g.model_rule("mesh_model", arch=loaders.ARCH, description="Direct3D-V3 sparse SDF transformer (one stage of the 512 / 1024 / 1536 cascade)",
             tensors=[{"name": "x_embedder.weight"}, {"name": "blocks.0.attn2.to_k.weight"},
                      {"name": "decoder.res_blocks.0.compact_proj.weight"}, {"name": "decoder.input_proj.weight"}])
_REPO, _REV = "Comfy-Org/Direct3D-v3", "87eb28efa85057d6b2b4843b2641b22df8ede363"
_MIT = {"name": "mit", "url": "https://huggingface.co/wushuang98/Direct3D-V3-1.1"}
for _res, _size, _sha in ((512, 3041896250, "3a68b77e940f4a682e91f7ae588cfd82e51d9fcd9311c81bac0a5dffe4f185d4"),
                          (1024, 3041896250, "be7c985be1f7634f482ed81cc832bc8cba8efd734e5c450b5804cbfe835c142f"),
                          (1536, 3041896250, "5219c9d9f03b9212246c7683da1ea77cb679d340fc9f152329c42b698baae094")):
    _path = f"diffusion_models/direct3d_v3_1.1_{_res}_bf16.safetensors"
    g.declare_model(id=f"direct3d-v3-1.1-{_res}", title=f"Direct3D-V3 1.1, {_res} stage (bf16)", kind="mesh_model", arch=loaders.ARCH,
                    license=_MIT, huggingface={"repo": _REPO, "revision": _REV, "patterns": [_path]},
                    files=[{"path": _path, "size": _size, "sha256": _sha}])
g.declare_model(id="direct3d-v3-dinov3-vith16plus", title="DINOv3 ViT-H+/16 (Direct3D-V3 image encoder, bf16)", kind="image_encoder",
                arch="dinov3", license={"name": "DINOv3 License", "url": "https://ai.meta.com/resources/models-and-libraries/dinov3-license/"},
                huggingface={"repo": _REPO, "revision": _REV, "patterns": ["clip_vision/dino_v3_vit_h_bf16.safetensors"]},
                files=[{"path": "clip_vision/dino_v3_vit_h_bf16.safetensors", "size": 1681247696,
                        "sha256": "a29ef35101a16966972a0d50732a6f3a608ff7cfffb2afa9bbe9007cb842cc53"}])


def _stage_input(res: int, optional: bool) -> In:
    return In(f"stage_{res}", "ModelFile<mesh_model>", label=f"{res} stage", optional=optional, widget=g.w.model("mesh_model", loaders.ARCH),
              description=f"The {res} stage file (direct3d_v3_*_{res}_*)." + ("" if not optional else f" Needed to refine at {res} or finer."))


@g.node(
    id="LoadDirect3DV3",
    version="1.0",
    title="Load Direct3D-V3",
    category="loaders/3d",
    keywords=["direct3d", "direct3d-v3", "mesh refinement", "sdf", "sparse voxels", "image to 3d", "dinov3", "load diffusion model",
              "UNETLoader"],
    description="Read the Direct3D-V3 stages (one file each for 512, 1024 and 1536 cells per side; 1.1 or 1.0, bf16, fp16 or the "
                "release's fp32, told apart by their shapes) and its image encoder, DINOv3 ViT-H+/16. The cascade runs the stages up "
                "to the resolution asked for, so only the 512 stage is required. auto computes in bf16 (1.0: fp16) on a GPU and fp32 "
                "on a CPU-only machine. Code and weights MIT; DINOv3 under Meta's DINOv3 licence.",
    inputs=[
        _stage_input(512, False),
        _stage_input(1024, True),
        _stage_input(1536, True),
        In("encoder", "ModelFile<image_encoder>", widget=g.w.model("image_encoder", "dinov3"),
           description="DINOv3 ViT-H+/16 (dino_v3_vit_h); Direct3D-V3 reads four of its layers."),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("model", MODEL)],
    device="cpu",
    cache="memory",
)
def load_direct3d_v3(ctx: g.Context, *, stage_512, stage_1024=None, stage_1536=None, encoder, dtype, residency: str = "auto") -> dict:
    stages = {}
    for res, ref in ((512, stage_512), (1024, stage_1024), (1536, stage_1536)):
        if ref is None:
            continue
        d = g.with_residency(loaders.describe(Path(ctx.resolve_model(ref)), res, ref=ref, dtype=dtype), residency)
        c = d["config"]
        ctx.log.info("%s: Direct3D-V3 %s, %d stage, %d blocks x %d, decoder %d, compute %s", d["name"], d["version"], res, c["depth"],
                     c["hidden_size"], c["decoder_hidden_size"], d["dtype"])
        stages[str(res)] = d
    versions = {d["version"] for d in stages.values()}
    if len(versions) > 1:
        ctx.log.warning("the stages come from different releases (%s); each was trained on the previous stage of its own", ", ".join(sorted(versions)))
    enc_dtype = "fp32" if not torch.cuda.is_available() else (dtype if dtype in ("bf16", "fp16") else "bf16")
    enc = g.with_residency(conditioner.describe(Path(ctx.resolve_model(encoder)), ref=encoder, dtype=enc_dtype), residency)
    context = 4 * int(enc["config"]["hidden_size"])
    for d in stages.values():
        if d["config"]["context_dim"] != context:
            raise g.UserError(f"the {d['resolution']} stage reads {d['config']['context_dim']} image channels, but four layers of this "
                              f"encoder give {context}; use DINOv3 ViT-H+/16")
    ctx.log.info("%s: DINOv3 %d layers x %d, %s", enc["name"], enc["config"]["num_hidden_layers"], enc["config"]["hidden_size"], enc["dtype"])
    keys = "|".join([*(d["key"] for d in stages.values()), enc["key"]])
    descriptor = {"loader": loaders.LOADER, "key": f"direct3d_v3_set:{keys}", "arch": loaders.ARCH, "name": stages["512"]["name"],
                  "bytes": max(d["bytes"] for d in stages.values()) + enc["bytes"], "stages": stages, "encoder": enc}
    return {"model": g.ModelHandle(descriptor=descriptor, key=descriptor["key"], arch=loaders.ARCH)}


def _part(d: dict) -> g.ModelHandle:
    return g.ModelHandle(descriptor=d, key=d["key"], arch=d["arch"])


def _alpha(ctx: g.Context, frames: torch.Tensor, mask, mask_is: str) -> np.ndarray | None:
    if mask is None:
        ctx.log.warning("no mask: the whole picture is the reference; Direct3D-V3 expects one object on a removed background")
        return None
    a = mask_of(mask)[0]
    if mask_is == "background":
        a = 1.0 - a
    elif mask_is != "object":
        raise g.UserError(f"mask_is must be object or background, got {mask_is!r}")
    if tuple(a.shape) != tuple(frames.shape[1:3]):
        raise g.UserError(f"the mask is {a.shape[1]}x{a.shape[0]} but the picture is {frames.shape[2]}x{frames.shape[1]}")
    return (a.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)  # truncated, as the release's ToPILImage does


@g.node(
    id="Direct3DV3Refine",
    version="1.0",
    title="Direct3D-V3 refine mesh",
    category="3d/direct3d",
    keywords=["direct3d", "direct3d-v3", "refine mesh", "mesh detail", "sdf", "sparse voxels", "image to 3d", "cascade", "marching cubes"],
    description="Resample a coarse mesh at high detail, guided by a picture of the same object from the same view: the mesh is "
                "voxelised into occupied 8^3 patches, the sparse DiT predicts their SDF from noise in a few steps (x0 prediction with "
                "guidance), sparse marching cubes and hole filling give the surface, and each stage of the cascade (512, 1024, 1536 "
                "cells per side) refines the last one's surface. The coarse mesh (TRELLIS.2's, or any mesh aligned with the picture: "
                "y up, its front towards the viewer) sets the shape; the picture sets the detail, and a white clay render or a "
                "normal map of it gives more relief than the photo. The mesh comes out y-up in the unit cube.",
    inputs=[
        In("model", MODEL),
        In("image", "Image", description="The reference picture, from the coarse mesh's front view."),
        In("mask", "Mask", optional=True, description="The object's alpha, or its inverse (see mask_is)."),
        In("mask_is", "String", default="object", choices=["object", "background"],
           description="object: 1 = object, as a background-removal node or Load image (a PNG's transparency) gives it. background: 1 = background."),
        In("mesh", MESH, description="The coarse mesh, aligned with the picture."),
        In("resolution", "Int", default=1024, min=512, max=1536, step=512,
           description="The last stage of the cascade: 512 runs one stage, 1024 two, 1536 all three."),
        In("seed", "Seed", default=g.seed("fixed", 2026), widget=g.w.seed()),
        *[In(f"steps_{r}", "Int", default=loaders.STAGES[r]["steps"], min=1, max=100, label=f"Steps {r}", advanced=r != 1024,
             description=f"Sampling steps of the {r} stage.") for r in loaders.RESOLUTIONS],
        *[In(f"cfg_{r}", "Float", default=loaders.STAGES[r]["cfg"], min=0.0, max=20.0, step=0.1, label=f"CFG {r}", advanced=r != 1024,
             description=f"Guidance of the {r} stage against an empty picture (1 = no negative pass).") for r in loaders.RESOLUTIONS],
        In("cfg_start", "Float", default=loaders.STAGES[512]["interval"][0], min=0.0, max=1.0, step=0.05, advanced=True,
           description="Guidance applies while the time t (0 = noise, 1 = done) is above start and below end (from the beginning when start is 0); every stage."),
        In("cfg_end", "Float", default=loaders.STAGES[512]["interval"][1], min=0.0, max=1.0, step=0.05, advanced=True),
        In("max_tokens", "Int", default=MAX_TOKENS, min=1000, max=1_000_000, step=1000, advanced=True,
           description="Most occupied patches a stage takes; above it the mesh is shrunk in the grid until it fits (less detail, less memory)."),
        In("target_faces", "Int", default=TARGET_FACES, min=0, max=20_000_000, step=10_000,
           description="Simplify the result to at most this many triangles; 0 = keep all."),
    ],
    outputs=[Out("mesh", MESH), Out("vertices", "Int"), Out("faces", "Int")],
    device="gpu", models=["model"],
    cache="memory",
)
def direct3d_v3_refine(ctx: g.Context, *, model, image, mask=None, mask_is="object", mesh: Mesh, resolution, seed, steps_512, steps_1024,
                       steps_1536, cfg_512, cfg_1024, cfg_1536, cfg_start, cfg_end, max_tokens, target_faces) -> dict:
    unread_settings(ctx, model)
    stages = model.descriptor.get("stages")
    if not stages:
        raise g.UserError("model must come from Load Direct3D-V3")
    resolution = int(resolution)
    run = [r for r in loaders.RESOLUTIONS if r <= resolution]
    missing = [r for r in run if str(r) not in stages]
    if missing:
        raise g.UserError(f"refining at {resolution} runs the {', '.join(map(str, run))} stages; Load Direct3D-V3 has no "
                          f"{' or '.join(map(str, missing))} stage file")
    if target_faces and int(target_faces) < 10_000:
        raise g.UserError("target_faces must be 0 (keep all) or at least 10000")
    if mesh.num_faces == 0:
        raise g.UserError("the coarse mesh has no triangles")
    frames = rgb_of(image)
    if frames.shape[0] != 1:
        raise g.UserError(f"Direct3D-V3 takes one reference picture, got a batch of {frames.shape[0]}")
    rgb = (frames[0].clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    pixels = conditioner.prepare(rgb, _alpha(ctx, frames, mask, mask_is))
    steps = {512: int(steps_512), 1024: int(steps_1024), 1536: int(steps_1536)}
    cfgs = {512: float(cfg_512), 1024: float(cfg_1024), 1536: float(cfg_1536)}
    total, done = sum(steps[r] for r in run), 0
    generator = ctx.generator(int(seed))
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    coarse = mesh.y_up()
    vertices, faces = coarse.vertices.to(device), coarse.faces.to(device)
    enc_entry = ctx.models.materialize(_part(model.descriptor["encoder"]))
    for res in run:
        d = stages[str(res)]
        stage = loaders.STAGES[res]
        patch = int(d["config"]["patch_size"])
        started = time.monotonic()
        try:
            coords, scale = mesh_patches(vertices, faces, res, patch, int(max_tokens), log=ctx.log.info)
        except ValueError as err:
            raise g.UserError(f"Direct3D-V3 {res}: {err}") from None
        with ctx.models.use(enc_entry):
            context = conditioner.features(enc_entry.module, pixels, stage["image_size"])
        entry = ctx.models.materialize(_part(d))
        with ctx.models.use(entry, workspace=coords.shape[0] * BYTES_PER_TOKEN):
            net = entry.module
            run_device = g.module_device(net)
            coords = coords.to(run_device)
            windows, rope = net.prepare(coords, stage["window"], stage["shift"])
            base = done

            def on_step(i: int) -> None:
                ctx.progress(base + i + 1, total, "sample", f"{res} stage")
                ctx.check_cancelled()

            sdf = sample_x0(lambda x, t, c: net(x, t, c, windows, rope), (coords.shape[0], patch**3 * net.cfg.in_channels),
                            context.to(run_device), generator, steps=steps[res], cfg=cfgs[res], interval=(float(cfg_start), float(cfg_end)),
                            clamp=stage["clamp"], device=run_device, on_step=on_step)
            del windows, rope, context
        done += steps[res]
        try:
            vertices, faces = sparse_marching_cubes(sdf, coords, res, patch, stage["level"])
        except ValueError as err:
            raise g.UserError(f"Direct3D-V3 {res}: {err}; try another seed or a picture that matches the mesh") from None
        del sdf
        before = faces.shape[0]
        faces = fill_holes(vertices, faces, max_edge=0.30)
        ctx.log.info("Direct3D-V3 %d: %d patches (mesh scale %.3f), %d steps, CFG %.1f, %d vertices, %d faces (%+d from hole filling), %.1f s",
                     res, coords.shape[0], scale, steps[res], cfgs[res], vertices.shape[0], faces.shape[0], faces.shape[0] - before,
                     time.monotonic() - started)
    if target_faces and faces.shape[0] > int(target_faces):
        def check(nf: int, rnd: int) -> None:
            ctx.progress(1, 1, "simplify", f"{nf} faces")
            ctx.check_cancelled()

        n = faces.shape[0]
        vertices, faces, _ = simplify(vertices, faces, int(target_faces), check=check)
        vertices, faces = compact(vertices, faces)
        ctx.log.info("simplified %d -> %d faces", n, faces.shape[0])
    out = Mesh(vertices.float().cpu(), faces.cpu(), up="y", name="direct3d_v3")
    return {"mesh": out, "vertices": out.num_vertices, "faces": out.num_faces}
