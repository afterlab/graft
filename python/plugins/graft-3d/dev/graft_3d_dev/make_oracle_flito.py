"""Writes oracle_flito.py: OzzyGT/flito_custom_blocks (Apache-2.0, the FLiTo port Graft's graft_3d.flito is adapted from) cut down to its
model code, with diffusers' base classes replaced by the few lines the tests need, so the tests can hold Graft's FLiTo equal to it on
tiny random weights without diffusers.

    python python/plugins/graft-3d/dev/graft_3d_dev/make_oracle_flito.py <flito_custom_blocks checkout>

The pipeline blocks (diffusers' ModularPipelineBlocks) are left out; oracle_pipeline() at the end repeats their __call__ bodies.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

ORDER = ["transformer_flito.py", "layers_flito.py", "image_adapter_flito.py", "voxel_decoder_flito.py", "occupancy_decoder_flito.py",
         "gaussian_decoder_flito.py", "mesh_decoder_flito.py", "mesh_flito.py", "encoders.py", "decoders.py"]

SHIMS = '''
import dataclasses
import functools
from dataclasses import dataclass
import inspect
import types
from typing import List, Optional, Tuple

import numpy as np
import PIL.Image
import PIL.ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_3d.flito.flexicubes import FlexiCubes  # the same NVIDIA FlexiCubes file as the blocks' flexicubes_flito.py


class ModelMixin(nn.Module):
    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype


class ConfigMixin:
    pass


def register_to_config(init):
    @functools.wraps(init)
    def wrapper(self, *args, **kwargs):
        init(self, *args, **kwargs)
        bound = inspect.signature(init).bind(self, *args, **kwargs)
        bound.apply_defaults()
        values = dict(bound.arguments)
        values.pop("self")
        self.config = types.SimpleNamespace(**values)
    return wrapper


class AttentionModuleMixin:
    def set_processor(self, processor) -> None:
        self.processor = processor


class AttentionMixin:
    pass


def dispatch_attention_fn(query, key, value, attn_mask=None, backend=None, parallel_config=None):
    """diffusers' native backend: scaled dot-product attention over [B, S, H, D]."""
    out = F.scaled_dot_product_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=attn_mask)
    return out.transpose(1, 2)


class TimestepEmbedding(nn.Module):
    """diffusers.models.embeddings.TimestepEmbedding (Apache-2.0), as FLiTo uses it (linear, SiLU, linear)."""

    def __init__(self, in_channels: int, time_embed_dim: int, act_fn: str = "silu"):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, sample):
        return self.linear_2(self.act(self.linear_1(sample)))


@dataclasses.dataclass
class Transformer2DModelOutput:
    sample: torch.Tensor


class BaseOutput:
    pass
'''

GLUE = '''

# ---- oracle_pipeline: the bodies of the blocks' __call__ (encoders.py, denoise.py, decoders.py), one image ----
LATENT_MEAN, LATENT_STD = 0.0661, 1.6464


@torch.no_grad()
def oracle_pipeline(parts: dict, image: PIL.Image.Image, latents: torch.Tensor, fill_ratio: float = 0.8, occupancy_threshold: float = 0.5,
                    use_mesh: bool = False, num_inference_steps: int = 1):
    encoder, adapter, transformer = parts["image_encoder"], parts["image_adapter"], parts["transformer"]
    # FLiToImageInputStep
    cond_rgba = torch.from_numpy(np.stack([prepare_rgba(image, fill_ratio)])).permute(0, 3, 1, 2).contiguous()
    # FLiToImageEncodeStep
    rgba = cond_rgba.float().to(latents.device)
    alpha = rgba[:, 3:4]
    pixel_values = adapter.normalize(rgba[:, :3] * alpha)
    hidden_states = encoder(pixel_values=pixel_values.to(encoder.dtype), output_hidden_states=True).hidden_states
    image_embeds = adapter(list(hidden_states), pixel_values, alpha)
    # FLiToMeanFlowDenoiseStep
    latents = latents.to(torch.float32)
    image_embeds = image_embeds.to(transformer.dtype)
    timesteps = torch.linspace(0, 1, num_inference_steps + 1, device=latents.device)
    for i in range(num_inference_steps):
        t_start, t_end = timesteps[i : i + 1], timesteps[i + 1 : i + 2]
        velocity = transformer(hidden_states=latents.to(transformer.dtype), encoder_hidden_states=image_embeds, timestep=t_start,
                               timestep_end=t_end, return_dict=False)[0]
        latents = latents + (t_end - t_start) * velocity.float()
    # FLiToDecodeGaussiansStep
    voxel_decoder, occupancy_decoder, gaussian_decoder = parts["voxel_decoder"], parts["occupancy_decoder"], parts["gaussian_decoder"]
    lat = latents.float() * LATENT_STD + LATENT_MEAN
    structure = voxel_decoder(lat.to(voxel_decoder.dtype))
    logits = occupancy_decoder(structure).float()
    occupancy = logits[:, 0].sigmoid() >= occupancy_threshold
    voxels = occupied_voxel_centers(occupancy)
    if any(v.shape[0] == 0 for v in voxels):  # the port raises here; the tests probe the latents with such a threshold
        return {"cond_rgba": cond_rgba, "image_embeds": image_embeds, "latents": latents, "occupancy": occupancy}
    gaussians = gaussian_decoder(lat.to(gaussian_decoder.dtype), voxels)
    out = {"cond_rgba": cond_rgba, "image_embeds": image_embeds, "latents": latents, "occupancy": occupancy, "gaussians": gaussians}
    if use_mesh:
        # FLiToDecodeMeshStep
        mesh_voxel_decoder, mesh_decoder = parts["mesh_voxel_decoder"], parts["mesh_decoder"]
        structure = mesh_voxel_decoder(lat.to(mesh_voxel_decoder.dtype))
        logits = occupancy_decoder(structure).float()
        occ = logits[:, 0].sigmoid() >= occupancy_threshold
        cells = [torch.nonzero(grid.permute(2, 1, 0)) for grid in occ]
        features = mesh_decoder(lat.to(mesh_decoder.dtype), cells)
        resolution = occ.shape[-1] * 2 ** len(mesh_decoder.config.upsample_channels)
        meshes = []
        for (coords, feats), g in zip(features, gaussians):
            vertices, faces = extract_mesh(coords, feats, resolution)
            colors = nearest_gaussian_colors(vertices, g.xyz, g.sh, g.opacities)
            meshes.append(FLiToMesh(vertices=vertices, faces=faces, vertex_colors=colors))
        out.update(mesh_occupancy=occ, features=features, mesh=meshes)
    return out
'''


def body(path: Path) -> str:
    """The file without its imports (the shims and the files before it define what they import) and without its pipeline classes
    (encoders.py, decoders.py: replaced by oracle_pipeline)."""
    text = path.read_text(encoding="utf-8")
    cut = re.search(r"^class FLiTo\w+Step\(", text, re.M)
    if cut:
        text = text[: cut.start()]
    lines = text.splitlines()
    drop = set()
    for node in ast.parse(text).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            drop.update(range(node.lineno - 1, node.end_lineno))
    return "\n".join(line for i, line in enumerate(lines) if i not in drop).rstrip() + "\n"


def main(src: Path) -> None:
    sha = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    out = [f'"""OzzyGT/flito_custom_blocks at {sha} (Apache-2.0; Copyright 2026 The HuggingFace Team), its model code cut down for the',
           "tests of graft_3d.flito. Written by make_oracle_flito.py: do not edit by hand.", '"""', "", "import math", "import json",
           "import struct", SHIMS]
    for name in ORDER:
        out.append(f"\n# ======== {name} ========\n")
        out.append(body(src / name))
    out.append(GLUE)
    target = Path(__file__).with_name("oracle_flito.py")
    target.write_text("\n".join(out), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
