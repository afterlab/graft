"""Apple FLiTo nodes: load the model folder, and turn one picture of an object into 3D Gaussians or into a coloured mesh.

FLiTo (Apple, arXiv 2612.29504, ICLR 2027) generates LiTo's latent tokens from a picture in one mean-flow step; LiTo's decoders turn
them into about 870,000 view-dependent Gaussians (spherical harmonics up to degree 3) on the occupied cells of a 64^3 grid, and into
an SDF mesh through FlexiCubes, coloured from the Gaussians. The object must be cut out: the mask is its alpha. Both results are in
OpenGL axes (y up, the picture's camera in front, the object inside [-1, 1]^3). The weights are under Apple's Machine Learning
Research Model licence: research only, not for commercial use.
"""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_3d.flito import image, loaders, run
from graft_3d.flito.gaussians import to_splat
from graft_3d.flito.mesh import to_mesh
from graft_3d.mesh.nodes import MESH
from graft_3d.splat.nodes import SPLAT
from graft_core.toolkit.images import mask_of, rgb_of

MODEL = f"Model<{loaders.ARCH}>"
# Memory a picture needs beside the weights (2.5 GiB in bf16), measured on the published example: the Gaussians 0.3 GiB, the mesh (its
# 256^3 sparse convolutions and FlexiCubes' grid) 4.8 GiB.
SPLAT_WORKSPACE = 1024**3
MESH_WORKSPACE = 5 * 1024**3 + 512 * 1024**2

g.arch_spec(loaders.ARCH, "Apple FLiTo")
g.model_rule("mesh_model", arch=loaders.ARCH, folder=True,
             description="Apple FLiTo (diffusers folder: DINOv2 encoder, image adapter, transformer, LiTo voxel, occupancy, Gaussian and mesh decoders)",
             files=["modular_model_index.json", "transformer/config.json", "transformer/*.safetensors", "image_encoder/*.safetensors",
                    "image_adapter/*.safetensors", "voxel_decoder/*.safetensors", "occupancy_decoder/*.safetensors",
                    "gaussian_decoder/*.safetensors"])
_REV = "8c8ad1a573a4ffe0ce035eaeb544d8cb9e66a09b"
_FILES = (
    ("modular_model_index.json", 1678, "5dadea0234d0726296ba01a9a50907fbf16a4c6fd2e10e47004a7b4ed0da8b34"),
    ("LICENSE", 5815, "343c50837f76e2536440b8fd0faf5038cf75e883b49334b79a2f826f55510c5b"),
    ("LICENSE_DINOv2", 11358, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    ("LICENSE_TRELLIS", 1141, "c2cfccb812fe482101a8f04597dfc5a9991a6b2748266c47ac91b6a5aae15383"),
    ("image_encoder/config.json", 1003, "03eee42f646659a9480f8911a81fdd81efeedd7ff39083c8e36398068daf72f5"),
    ("image_encoder/model.safetensors", 1217539376, "edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b"),
    ("image_adapter/config.json", 221, "43ca3b33228d6da7f99b2c44f09322dff50de54a186bbd1ac550e45aea39e8ec"),
    ("image_adapter/diffusion_pytorch_model.safetensors", 3236128, "25b6b088508a3d8b36de94ba8ca09afcf6a14e9f16d3e702a23ba0bb49bc8537"),
    ("transformer/config.json", 302, "ccb69d874ce294dffc50cf128feac4968f7002026ddc894447372bd8d0b993f1"),
    ("transformer/diffusion_pytorch_model.safetensors", 2908216168, "2f0b6316d88c492529ac11729372cdb39d673ddb9e3e77e8106304fc227c51e0"),
    ("voxel_decoder/config.json", 280, "6f349cf1ffe3a79be76409ee16b4c63827670c172221d3eedcb466346c63ba5e"),
    ("voxel_decoder/diffusion_pytorch_model.safetensors", 211915224, "6b42ff36dcf27a32391f7bfc43ffa1542f91dea98ec7196e48e02d4706999a24"),
    ("occupancy_decoder/config.json", 233, "66ba5b68f82469dfb32652b93c7350733c77558a55897e5a5d3745c7c24aa82e"),
    ("occupancy_decoder/diffusion_pytorch_model.safetensors", 294691668, "7aa122e0ea083a199a441669657ae187225cb801bcd6c3db79fec896db1948bf"),
    ("gaussian_decoder/config.json", 433, "ac4b5b131963b08cf9b60a58796ea2ae5fcaf0ae00c648a8952d8d0713935a26"),
    ("gaussian_decoder/diffusion_pytorch_model.safetensors", 309283352, "ae962fd94ed28bf532c98f068d55ba0eaca28368459f13a7ed0b3a829cc69e86"),
    ("mesh_voxel_decoder/config.json", 280, "6f349cf1ffe3a79be76409ee16b4c63827670c172221d3eedcb466346c63ba5e"),
    ("mesh_voxel_decoder/diffusion_pytorch_model.safetensors", 211915224, "eef9d013cae4d68516337050253da52f148e7a263bb2735a0b2ebed3a749a137"),
    ("mesh_decoder/config.json", 362, "21a518eda5ae0962d7a02e67dcca7dbd5ae72d2f524591cbd06ee87ca5029025"),
    ("mesh_decoder/diffusion_pytorch_model.safetensors", 306073900, "acf4f3a5e10ac4459c6d90d3b1ac79e2881948f066c7f234f9488f558b1b4f17"),
)
g.declare_model(id=loaders.FOLDER, title="Apple FLiTo 1-step (picture to 3D Gaussians and mesh)", kind="mesh_model", arch=loaders.ARCH,
                folder=True,
                license={"name": "Apple Machine Learning Research Model License",
                         "url": f"https://huggingface.co/{loaders.REPO}/blob/{_REV}/LICENSE",
                         "note": "research only, non-commercial use; the DINOv2 encoder is Apache-2.0, the occupancy decoder (from TRELLIS) MIT"},
                huggingface={"repo": loaders.REPO, "revision": _REV, "patterns": [p for p, _, _ in _FILES]},
                files=[{"path": p, "size": n, "sha256": h} for p, n, h in _FILES])


def _picture(image_value, mask_value, fill_ratio: float) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    frames = rgb_of(image_value)
    if frames.shape[0] != 1:
        raise g.UserError(f"FLiTo takes one picture, got a batch of {frames.shape[0]}; convert the batch to a list and map over it")
    alpha = mask_of(mask_value)
    if alpha.shape[0] != 1:
        raise g.UserError(f"FLiTo takes one mask, got a batch of {alpha.shape[0]}")
    if alpha.shape[1:] != frames.shape[1:3]:
        raise g.UserError(f"the mask is {alpha.shape[2]}x{alpha.shape[1]} but the picture is {frames.shape[2]}x{frames.shape[1]}")
    if not 0.05 <= float(fill_ratio) <= 1.0:
        raise g.UserError(f"fill_ratio must be between 0.05 and 1, got {fill_ratio}")
    try:
        return image.prepare(frames[0], alpha[0], float(fill_ratio))
    except ValueError as err:
        raise g.UserError(f"{err}; Remove background gives the mask, or Load image reads it from a PNG's transparency") from err


_INPUTS = [
    In("model", MODEL),
    In("image", "Image", description="One picture of one object."),
    In("mask", "Mask", description="The object's alpha (1 = object): Remove background gives it, or Load image reads it from a PNG's "
                                   "transparency. FLiTo sees the object on black."),
    In("seed", "Seed", default=g.seed("fixed", 42), widget=g.w.seed()),
    In("fill_ratio", "Float", default=0.8, min=0.05, max=1.0, step=0.01, advanced=True,
       description="How much of the square the object fills; the square is centred on the picture's centre, so keep the object near it."),
    In("occupancy_threshold", "Float", default=0.5, min=0.01, max=0.99, step=0.01, advanced=True,
       description="How sure the model must be that a cell of the 64^3 grid belongs to the object; lower keeps more cells."),
]


def _prepare(ctx: g.Context, model: g.ModelHandle, image_value, mask_value, seed, fill_ratio):
    if model.descriptor.get("loader") != loaders.LOADER:
        raise g.UserError("model must come from Load Apple FLiTo")
    rgba, box = _picture(image_value, mask_value, fill_ratio)
    t = model.descriptor["configs"]["transformer"]
    noise = ctx.noise(int(seed), (1, int(t.get("num_latents", 8192)), int(t.get("latent_channels", 32))))
    entry = ctx.models.materialize(model)
    return entry, rgba, box, noise


@g.node(
    id="LoadFLiTo",
    version="1.0",
    title="Load Apple FLiTo",
    category="loaders/3d",
    keywords=["flito", "apple flito", "lito", "image to 3d", "gaussian splat", "3dgs", "mesh", "load diffusion model", "UNETLoader"],
    description="Read Apple FLiTo from its diffusers folder (flito_1step_diffusers, 5.5 GB of safetensors: the DINOv2 encoder, the "
                "image adapter, the transformer and LiTo's decoders); every part is checked against its config. Apple's own release "
                "is Lightning checkpoints (.ckpt pickles) and is refused with the reason. auto computes in bf16 on a GPU, as the "
                "published examples were made, and in fp32 on the CPU. The weights are under Apple's Machine Learning Research Model "
                "licence: research only, not for commercial use.",
    inputs=[
        In("folder", "ModelDir<mesh_model>", widget=g.w.model("mesh_model", loaders.ARCH)),
        In("dtype", "String", default="auto", choices=["auto", *loaders.DTYPES], advanced=True,
           description="auto: bf16 on a GPU, fp32 on the CPU."),
        g.residency_input(),
    ],
    outputs=[Out("model", MODEL)],
    device="cpu",
    cache="memory",
)
def load_flito(ctx: g.Context, *, folder, dtype, residency: str = "auto") -> dict:
    d = g.with_residency(loaders.describe(folder, dtype), residency)
    t = d["configs"]["transformer"]
    ctx.log.info("%s: Apple FLiTo, transformer %d x %d, %s%s", d["name"], t.get("num_layers", 0), t.get("hidden_dim", 0), d["dtype"],
                 "" if d["mesh"] else ", no mesh decoders (splats only)")
    return {"model": g.ModelHandle(descriptor=d, key=d["key"], arch=loaders.ARCH)}


@g.node(
    id="ImageToSplatFLiTo",
    version="1.0",
    title="Image to splat (FLiTo)",
    category="3d/splat",
    keywords=["flito", "apple flito", "image to splat", "image to 3d", "gaussian splat", "3dgs", "object", "one step"],
    description="Turn a picture of one object into 3D Gaussians with Apple FLiTo in one step: the object (cut out by the mask) is "
                "centred in a 518 x 518 square, FLiTo generates LiTo's latent tokens from noise of the seed, and LiTo's decoders place "
                "64 Gaussians with view-dependent colour (spherical harmonics of degree 3) in every occupied cell of a 64^3 grid, "
                "about 870,000 for an object. The splat is in OpenGL axes: y up, the picture's camera in front (+z), the object inside "
                "[-1, 1]^3. The back is guessed.",
    inputs=_INPUTS,
    outputs=[Out("splat", SPLAT), Out("count", "Int")],
    device="gpu", models=["model"],
    cache="memory",
)
def image_to_splat_flito(ctx: g.Context, *, model, image, mask, seed, fill_ratio, occupancy_threshold) -> dict:
    entry, rgba, box, noise = _prepare(ctx, model, image, mask, seed, fill_ratio)
    with ctx.models.use(entry, workspace=SPLAT_WORKSPACE):
        ctx.progress(0, 2, "generate")
        lat = run.latents(entry.module, rgba, noise)
        ctx.check_cancelled()
        ctx.progress(1, 2, "Gaussians")
        try:
            gs = run.gaussians(entry.module, lat, float(occupancy_threshold))
        except ValueError as err:
            raise g.UserError(f"{err}; try another seed, a clearer picture or a lower occupancy_threshold") from err
    splat = to_splat(gs)
    ctx.progress(2, 2, "Gaussians")
    ctx.log.info("FLiTo: crop %s of the picture, seed %d; %s", box, int(seed), splat.summary())
    return {"splat": splat, "count": splat.count}


@g.node(
    id="ImageToMeshFLiTo",
    version="1.0",
    title="Image to mesh (FLiTo)",
    category="3d/mesh",
    keywords=["flito", "apple flito", "image to mesh", "image to 3d", "sdf", "flexicubes", "glb", "object", "one step"],
    description="Turn a picture of one object into a triangle mesh with Apple FLiTo in one step: as Image to splat (FLiTo), then LiTo's "
                "mesh decoder gives an SDF on a 256^3 grid around the occupied cells and FlexiCubes makes its surface; each vertex "
                "takes the colour of its nearest Gaussians. The mesh is dense (about a million faces for an object; Clean up mesh can "
                "simplify it), y up with the picture's camera in front, the object inside [-1, 1]^3, so it stands upright in a GLB. "
                "Needs a folder with the mesh decoders.",
    inputs=_INPUTS,
    outputs=[Out("mesh", MESH), Out("faces", "Int")],
    device="gpu", models=["model"],
    cache="memory",
)
def image_to_mesh_flito(ctx: g.Context, *, model, image, mask, seed, fill_ratio, occupancy_threshold) -> dict:
    if not model.descriptor.get("mesh", False):
        raise g.UserError(f"{model.descriptor.get('name', 'this FLiTo folder')} has no mesh decoders (mesh_voxel_decoder/, mesh_decoder/); "
                          f"the folder {loaders.FOLDER} from {loaders.REPO} has them")
    entry, rgba, box, noise = _prepare(ctx, model, image, mask, seed, fill_ratio)
    with ctx.models.use(entry, workspace=MESH_WORKSPACE):
        ctx.progress(0, 3, "generate")
        lat = run.latents(entry.module, rgba, noise)
        ctx.check_cancelled()
        ctx.progress(1, 3, "Gaussians")
        try:
            gs = run.gaussians(entry.module, lat, float(occupancy_threshold))
            ctx.check_cancelled()
            ctx.progress(2, 3, "mesh")
            vertices, faces, colors = run.mesh(entry.module, lat, gs, float(occupancy_threshold))
        except ValueError as err:
            raise g.UserError(f"{err}; try another seed, a clearer picture or a lower occupancy_threshold") from err
    mesh = to_mesh(vertices, faces, colors)
    ctx.progress(3, 3, "mesh")
    ctx.log.info("FLiTo: crop %s of the picture, seed %d; mesh %s", box, int(seed), mesh.summary())
    return {"mesh": mesh, "faces": mesh.num_faces}
