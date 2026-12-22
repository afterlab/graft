# Adapted from OzzyGT/flito_custom_blocks (Copyright 2026 The HuggingFace Team, Apache-2.0), denoise.py and decoders.py; see SOURCE.md.
"""FLiTo's steps on one picture: image tokens, the mean-flow step from noise (t = 0) to the latent tokens (t = 1), and their decoding to
Gaussians and to a mesh. The released 1-step model is distilled for one step.
"""

from __future__ import annotations

import torch

from graft_3d.flito import image
from graft_3d.flito.gaussians import Gaussians, occupied_centres
from graft_3d.flito.loaders import FLiTo
from graft_3d.flito.mesh import extract_mesh, nearest_gaussian_colors

# The generator's latent normalisation (the release's latent_mean and latent_std).
LATENT_MEAN = 0.0661
LATENT_STD = 1.6464
STEPS = 1


def _device(model: FLiTo) -> torch.device:
    return model.transformer.proj_out.weight.device


@torch.no_grad()
def latents(model: FLiTo, rgba: torch.Tensor, noise: torch.Tensor, steps: int = STEPS) -> torch.Tensor:
    """Straight RGBA `[1, 4, 518, 518]` and noise `[1, 8192, 32]` -> the unnormalised latent tokens `[1, 8192, 32]` (float32)."""
    dev = _device(model)
    cond = image.tokens(model.image_encoder, model.image_adapter, rgba.to(dev))
    x = noise.to(dev, torch.float32)
    dtype = model.transformer.proj_out.weight.dtype
    ts = torch.linspace(0, 1, steps + 1, device=dev)
    for i in range(steps):
        t, t_end = ts[i : i + 1], ts[i + 1 : i + 2]
        x = x + (t_end - t) * model.transformer(x.to(dtype), cond.to(dtype), t, t_end).float()
    return x * LATENT_STD + LATENT_MEAN


def occupancy(voxel_decoder: torch.nn.Module, occupancy_decoder: torch.nn.Module, lat: torch.Tensor, threshold: float) -> torch.Tensor:
    """`[64, 64, 64]` bool grid (axes z, y, x) of one object."""
    logits = occupancy_decoder(voxel_decoder(lat)).float()
    return logits[0, 0].sigmoid() >= threshold


@torch.no_grad()
def gaussians(model: FLiTo, lat: torch.Tensor, threshold: float = 0.5) -> Gaussians:
    occ = occupancy(model.voxel_decoder, model.occupancy_decoder, lat, threshold)
    voxels = occupied_centres(occ)
    if voxels.shape[0] == 0:
        raise ValueError("no voxel is occupied: the generated object is empty")
    return model.gaussian_decoder(lat[0], voxels)


@torch.no_grad()
def mesh(model: FLiTo, lat: torch.Tensor, g: Gaussians, threshold: float = 0.5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The surface (vertices and faces in the LiTo frame) and each vertex's sRGB colour from the Gaussians."""
    occ = occupancy(model.mesh_voxel_decoder, model.occupancy_decoder, lat, threshold)
    # The occupancy's axes are (z, y, x); the mesh decoder takes voxels (i, j, k) along (x, y, z).
    cells = torch.nonzero(occ.permute(2, 1, 0))
    if cells.shape[0] == 0:
        raise ValueError("no voxel of the mesh is occupied: the generated object is empty")
    coords, feats = model.mesh_decoder(lat[0], cells)
    resolution = occ.shape[-1] * 2 ** len(model.mesh_decoder.cfg.upsample_channels)
    vertices, faces = extract_mesh(coords, feats, resolution)
    if faces.shape[0] == 0:
        raise ValueError("FlexiCubes found no surface in the mesh decoder's field")
    colors = nearest_gaussian_colors(vertices, g.xyz.to(vertices.device), g.sh.to(vertices.device), g.opacities.to(vertices.device))
    return vertices, faces, colors
