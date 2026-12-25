"""Image to material (Tatami): five maps of a texture with Comfy Tatami's LoRAs on Qwen-Image-Edit 2509 (`marigold`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.components.vae.registry import vae_for
from graft_core.families.qwen_image import marigold as M
from graft_core.families.qwen_image.family import ARCH
from graft_core.family.descriptor import file_identity
from graft_core.family.registry import find_family
from graft_core.loras.engine import plan, require_ok, use_model, with_patch
from graft_core.sampling import settings
from graft_core.seamless.nodes import tiling
from graft_core.seamless.wrap import tiled_axes

STEP = 16  # the picture's sides
WRAPPED = 2.2  # what a call of the wrapping network takes, against the family's estimate (measured at 1024 and 2048 pixels, rounded up)
LABELS = {"base_color": "Base colour", "normal": "Normal", "height": "Height", "roughness": "Roughness", "ao": "AO"}


def _lora_input(m: M.Map) -> In:
    return In(f"{m.name}_lora", "ModelFile<lora>", label=f"{LABELS[m.name]} LoRA", widget=g.w.model("lora", (ARCH,)), description=f"{m.lora}")


def _fitted(ctx: g.Context, image: g.ImageValue) -> torch.Tensor:
    """[B, 3, H, W] with sides the model takes; resized, not cropped, so that a picture that tiles still does."""
    x = image.tensor[..., :3].permute(0, 3, 1, 2).float()
    h, w = x.shape[-2:]
    th, tw = max(STEP, round(h / STEP) * STEP), max(STEP, round(w / STEP) * STEP)
    if (th, tw) == (h, w):
        return x.contiguous()
    ctx.log.info("the picture is resized from %dx%d to %dx%d (multiples of %d)", w, h, tw, th, STEP)
    return torch.nn.functional.interpolate(x, size=(th, tw), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)


def _with_lora(ctx: g.Context, model: g.ModelHandle, ref: g.ModelFileRef) -> g.ModelHandle:
    path = ctx.resolve_model(ref)
    name = ref.name or path.name
    patch = {"kind": "lora", "file": {"sha256": file_identity(ref, path), "path": str(path), "name": name}, "strength": 1.0,
             "targets": find_family(ARCH).lora_component, "apply": "auto"}
    planned, report = plan(model, patch, clip=False)
    require_ok(report, name)
    if not planned:
        raise g.UserError(f"{name}: no part of this LoRA fits a Qwen-Image model")
    return with_patch(model, patch, clip=False)


@g.node(
    id="ImageToMaterialTatami",
    version="1.0",
    title="Image to material (Tatami)",
    category="image/io",
    keywords=["pbr", "texture", "svbrdf", "marigold", "comfy tatami", "normal map", "height map", "roughness", "albedo", "delight", "maps"],
    description="Make the five maps of a PBR material from one picture of a surface, seen straight from above: base colour (without light and "
                "shadow), normal, height, roughness and ambient occlusion. Comfy Tatami's five LoRAs run on Qwen-Image-Edit 2509, one "
                "step each, at the picture's own size (made for 1024 to 2048 pixels). Tile keeps the maps seamless when the picture is; "
                "turn it off for a picture whose edges do not join. Put the maps together with Make material: the normal map is "
                "OpenGL (green points up).",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[
        In("image", "Image", description="One picture of a surface."),
        In("model", "Model<A>", description="Qwen-Image-Edit 2509."),
        *(_lora_input(m) for m in M.MAPS),
        In("albedo", "Conditioning<A>", label="Albedo conditioning", description="marigold_v2_albedo_conditioning.safetensors"),
        In("depth", "Conditioning<A>", label="Depth conditioning", description="marigold_v2_depth_conditioning.safetensors"),
        In("normals", "Conditioning<A>", label="Normals conditioning", description="marigold_v2_normals_conditioning.safetensors"),
        In("albedo_vae", "Vae<A>", label="Albedo VAE", requires=["encoder"], description="marigold_v2_albedo_vae.safetensors"),
        In("depth_vae", "Vae<A>", label="Depth VAE", requires=["encoder"], description="marigold_v2_depth_log_stage2_vae.safetensors"),
        In("normals_vae", "Vae<A>", label="Normals VAE", requires=["encoder"], description="marigold_v2_normals_vae.safetensors"),
        In("tile_x", "Bool", default=True, widget=g.w.toggle(), label="Tile left to right", description="The picture's left and right edges join."),
        In("tile_y", "Bool", default=True, widget=g.w.toggle(), label="Tile top to bottom", description="The picture's top and bottom edges join."),
    ],
    outputs=[
        Out("base_color", "Image", label="Base colour", description="sRGB."),
        Out("normal", "Image", description="Unit vectors, OpenGL (green points up)."),
        Out("height", "Image", description="White is the highest point, black the lowest."),
        Out("roughness", "Image"),
        Out("ao", "Image", label="AO"),
    ],
    device="gpu",
    models=["model", "albedo_vae", "depth_vae", "normals_vae"],
)
def image_to_material(ctx: g.Context, *, image: g.ImageValue, model: g.ModelHandle, albedo: g.ConditioningValue, depth: g.ConditioningValue,
                      normals: g.ConditioningValue, albedo_vae: g.ModelHandle, depth_vae: g.ModelHandle, normals_vae: g.ModelHandle,
                      tile_x: bool, tile_y: bool, **files: g.ModelFileRef) -> dict:
    variant = model.descriptor.get("variant")
    if variant == "layered":
        raise g.Unsupported("Image to material (Tatami) runs on Qwen-Image-Edit 2509, not on Qwen-Image-Layered")
    if variant != "edit_2509":
        settings.tell(ctx, "Comfy Tatami's LoRAs are made for Qwen-Image-Edit 2509, and this is another Qwen-Image model: expect wrong maps. "
                           "If it is the 2509 model, set the variant on Load Qwen-Image model.")
    prompts = {"albedo": albedo, "depth": depth, "normals": normals}
    settings.unread(ctx, model, *prompts.values(), reads=("seamless", "attention"))
    before = tiled_axes(model.descriptor) or (False, False)
    tile = (tile_x or before[0], tile_y or before[1])
    model = tiling(model, "Image to material (Tatami)", *tile)
    vaes = {k: tiling(v, "Image to material (Tatami)", *tile) for k, v in {"albedo": albedo_vae, "depth": depth_vae, "normals": normals_vae}.items()}
    for k, v in vaes.items():
        if not v.descriptor.get("can_encode", True):
            raise g.UserError(f"the {k} VAE has no encoder")
    patched = {m.name: _with_lora(ctx, model, files[f"{m.name}_lora"]) for m in M.MAPS}  # all five, before anything runs
    pictures = _fitted(ctx, image)

    starts = {}
    for k, v in vaes.items():
        entry = ctx.models.materialize(v)
        with ctx.models.use(entry):
            starts[k] = vae_for(v.descriptor).encode(entry.module, pictures, check=ctx.check_cancelled).float().cpu()
    made = {m.name: _run(ctx, patched[m.name], starts[m.model], prompts[m.model], i, m.name) for i, m in enumerate(M.MAPS)}
    out: dict[str, Any] = {}
    for k, v in vaes.items():
        entry = ctx.models.materialize(v)
        codec = vae_for(v.descriptor)
        shape = tuple(starts[k].shape)
        with ctx.models.use(entry, workspace=codec.workspace(shape, entry.module) if codec.workspace else 0):
            for m in (m for m in M.MAPS if m.model == k):
                picture = codec.decode(entry.module, made[m.name], check=ctx.check_cancelled)
                out[m.name] = g.ImageValue(m.finish(picture.float().cpu().permute(0, 2, 3, 1)).contiguous())
    return out


def _run(ctx: g.Context, model: g.ModelHandle, latent: torch.Tensor, prompt: g.ConditioningValue, i: int, name: str) -> torch.Tensor:
    """One map's step on every picture of the batch."""
    from graft_core.components import attention
    from graft_core.sampling.run import call_bytes, idle_models_leave

    family, device = find_family(ARCH), ctx.device
    shape = (1, *latent.shape[1:])
    planned = {**model.descriptor, "variant": "base"}  # the estimate of an edit model counts two reference pictures; there are none here
    # Beside a quantised model the LoRA stays on the card for the call, and these are large (rank 128, 1.7 GB).
    need = call_bytes(family, shape, planned)
    need = int(need * (WRAPPED if tiled_axes(model.descriptor) else 1)) + sum(Path(p["file"]["path"]).stat().st_size for p in model.descriptor["patches"])
    out = []
    with attention.using(model.descriptor.get("attention")), torch.inference_mode(), use_model(ctx, model, activation=need) as entry:
        idle_models_leave(ctx, family, shape, planned, device)
        network = M.network_of(entry.module, device, model.descriptor)
        for n, x in enumerate(latent.split(1)):
            ctx.check_cancelled()
            out.append(M.one_step(network, x.to(device), prompt).float().cpu())
            ctx.progress(i * len(latent) + n + 1, len(M.MAPS) * len(latent), "sample", LABELS[name])
    return torch.cat(out)
