# Adapted from OzzyGT/flito_custom_blocks (Copyright 2026 The HuggingFace Team, Apache-2.0), mesh_decoder_flito.py and mesh_flito.py; see SOURCE.md.
"""The LiTo mesh decoder and the mesh FLiTo gives.

The mesh voxel decoder and the occupancy decoder give the occupied 64^3 voxels; they attend to the latent tokens as in the Gaussian
decoder, then each is split twice into its 8 children (to 256^3) with sparse 3x3x3 convolutions. Every fine voxel gets 101 FlexiCubes
features: 8 corner SDFs, 8 corner offsets, 21 cube weights and 8 corner colours and normals. FlexiCubes (flexicubes.py) makes the SDF's
surface; each vertex takes the colour of its nearest Gaussians. The mesh is turned as the splat is (OpenGL axes, y up, the picture's
camera in front), so it stands upright in glTF viewers and faces as the picture does.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_3d.flito.flexicubes import FlexiCubes
from graft_3d.flito.gaussians import TURN, DecoderBlock, Gaussians
from graft_3d.flito.layers import Fourier, OutputHead, window_partition
from graft_3d.mesh.mesh import Mesh

# The 8 children of a voxel at twice the resolution, (x, y, z) lexicographic.
CHILDREN = torch.tensor([[x, y, z] for x in range(2) for y in range(2) for z in range(2)])
# FlexiCubes' corner order of a cube, as (i, j, k) offsets.
CUBE_CORNERS = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
SH_C0 = 0.28209479177387814


@dataclass(frozen=True)
class MeshConfig:
    latent_channels: int = 32
    hidden_dim: int = 512
    num_layers: int = 6
    num_attention_heads: int = 16
    num_self_attention: int = 2
    mlp_ratio: int = 4
    num_pos_freqs: int = 32
    max_pos_freq_log2: float = 12.0
    window_size: float = 0.25
    upsample_channels: tuple[int, ...] = (128, 64)
    out_channels: int = 101

    def to_json(self) -> dict:
        return asdict(self)


class SubmanifoldConv3d(nn.Module):
    """A 3x3x3 convolution at the active voxels only, reading only active neighbours (float32)."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cout, cin, 3, 3, 3))
        self.bias = nn.Parameter(torch.empty(cout))

    def forward(self, feats: torch.Tensor, neighbours: torch.Tensor) -> torch.Tensor:
        """`feats [V, cin]` float32; `neighbours [27, V]`: the row of each voxel's neighbour at (dx, dy, dz), -1 where inactive."""
        w = self.weight.float()
        out = feats.new_zeros(feats.shape[0], w.shape[0])
        for offset, rows in enumerate(neighbours):
            found = rows >= 0
            dx, dy, dz = offset // 9, offset // 3 % 3, offset % 3
            out[found] += feats[rows[found]] @ w[:, :, dx, dy, dz].t()
        return out + self.bias.float()


def voxel_neighbours(coords: torch.Tensor, resolution: int) -> torch.Tensor:
    """`[V, 3]` voxels of a resolution^3 grid -> `[27, V]` neighbour rows (-1 where inactive)."""
    index = torch.full((resolution + 2,) * 3, -1, dtype=torch.long, device=coords.device)
    shifted = coords.long() + 1
    index[shifted[:, 0], shifted[:, 1], shifted[:, 2]] = torch.arange(coords.shape[0], device=coords.device)
    offsets = torch.tensor([[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)], device=coords.device)
    n = shifted[None] + offsets[:, None]
    return index[n[..., 0], n[..., 1], n[..., 2]]


def group_norm(norm: nn.GroupNorm, feats: torch.Tensor) -> torch.Tensor:
    """GroupNorm over all the voxels of one object, in float32."""
    return F.group_norm(feats.t()[None], norm.num_groups, norm.weight.float(), norm.bias.float(), norm.eps)[0].t()


class SubdivideBlock3d(nn.Module):
    """Norm and SiLU, each voxel split into its 8 children, then a residual pair of 3x3x3 convolutions."""

    def __init__(self, cin: int, cout: int, groups: int = 32):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, cin, eps=1e-5)
        self.conv1 = SubmanifoldConv3d(cin, cout)
        self.norm2 = nn.GroupNorm(groups, cout, eps=1e-5)
        self.conv2 = SubmanifoldConv3d(cout, cout)
        self.skip = nn.Linear(cin, cout)

    def forward(self, feats: torch.Tensor, coords: torch.Tensor, resolution: int) -> tuple[torch.Tensor, torch.Tensor]:
        """`[V, cin]` float32 at voxels of a resolution^3 grid -> `[8 V, cout]` at their children (rows 8 i to 8 i + 7 for voxel i)."""
        coords = (coords[:, None] * 2 + CHILDREN.to(coords)[None]).reshape(-1, 3)
        neighbours = voxel_neighbours(coords, 2 * resolution)
        h = F.silu(group_norm(self.norm1, feats)).repeat_interleave(8, dim=0)
        h = self.conv1(h, neighbours)
        h = self.conv2(F.silu(group_norm(self.norm2, h)), neighbours)
        return h + F.linear(feats.repeat_interleave(8, dim=0), self.skip.weight.float(), self.skip.bias.float()), coords


class MeshDecoder(nn.Module):
    def __init__(self, cfg: MeshConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        self.pos_embed = Fourier(cfg.num_pos_freqs, 0, cfg.max_pos_freq_log2, include_input=False)
        self.query_proj = nn.Linear(3 + self.pos_embed.out_dim, d)
        self.query_head = OutputHead(d, d, mlp_bias=True)
        self.blocks = nn.ModuleList([DecoderBlock(d, cfg.latent_channels, cfg.num_attention_heads, cfg.num_self_attention, cfg.mlp_ratio,
                                                  mlp_bias=True) for _ in range(cfg.num_layers)])
        ch = (d, *cfg.upsample_channels)
        self.upsample = nn.ModuleList([SubdivideBlock3d(ch[i], ch[i + 1]) for i in range(len(cfg.upsample_channels))])
        self.proj_out = nn.Linear(ch[-1], cfg.out_channels)

    def forward(self, latents: torch.Tensor, voxels: torch.Tensor, resolution: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
        """One object: latent tokens `[N, C]`, occupied voxels `[V, 3]` (i, j, k along x, y, z) of the resolution^3 grid -> the fine
        voxels `[V 4^n, 3]` and their float32 FlexiCubes features."""
        cfg = self.cfg
        dtype = self.query_proj.weight.dtype
        latents = latents.to(dtype)
        centres = (voxels.float() + 0.5) * (2.0 / resolution) - 1
        queries = self.query_head(self.query_proj(torch.cat([centres, self.pos_embed(centres)], dim=-1).to(dtype)))
        parts = [window_partition(centres, cfg.window_size, 0.5 * (i % 2) * cfg.window_size) for i in range(cfg.num_self_attention)]
        for block in self.blocks:
            queries = block(queries, latents, parts)
        feats, coords, res = queries.float(), voxels, resolution
        for block in self.upsample:
            feats, coords = block(feats, coords, res)
            res *= 2
        return coords, F.linear(feats, self.proj_out.weight.float(), self.proj_out.bias.float())


@torch.no_grad()
def extract_mesh(coords: torch.Tensor, feats: torch.Tensor, resolution: int, extent: float = 2.0) -> tuple[torch.Tensor, torch.Tensor]:
    """The FlexiCubes surface of one object's fine voxels `[V, 3]` (i, j, k of a resolution^3 grid spanning a cube of side `extent`)
    and their features `[V, 101]` -> float32 vertices `[P, 3]` and int64 faces `[F, 3]` in the LiTo frame. Corners shared by voxels
    take the mean of their values; outside the voxels the SDF is +1 and the weights 0, so FlexiCubes sees only the box around the voxels
    with 2 cubes of margin."""
    device = feats.device
    coords, feats = coords.long(), feats.float()
    sdf = feats[:, 0:8].reshape(-1, 8, 1) - 1.0 / resolution
    deform = feats[:, 8:32].reshape(-1, 8, 3)
    weights = feats[:, 32:53]
    color = feats[:, 53:101].reshape(-1, 8, 6)
    attrs = torch.cat([sdf, deform, color], dim=-1)
    corners = (coords[:, None] + CUBE_CORNERS.to(coords)[None]).reshape(-1, 3)
    corners, inverse = torch.unique(corners, dim=0, return_inverse=True)
    ch = attrs.shape[-1]
    attrs = torch.zeros(corners.shape[0], ch, device=device).scatter_reduce(0, inverse[:, None].expand(-1, ch), attrs.reshape(-1, ch),
                                                                            reduce="mean", include_self=False)
    low = (coords.min(dim=0).values - 2).clamp(min=0)
    high = (coords.max(dim=0).values + 2).clamp(max=resolution - 1)
    cubes = (high - low + 1).tolist()
    verts = [s + 1 for s in cubes]
    grid_attrs = torch.zeros(verts + [ch], device=device)
    grid_attrs[..., 0] = 1
    local = corners - low
    grid_attrs[local[:, 0], local[:, 1], local[:, 2]] = attrs
    grid_attrs = grid_attrs.reshape(-1, ch)
    grid_weights = torch.zeros(cubes + [weights.shape[-1]], device=device)
    local = coords - low
    grid_weights[local[:, 0], local[:, 1], local[:, 2]] = weights
    grid_weights = grid_weights.reshape(-1, weights.shape[-1])
    axes = [torch.arange(s, device=device) for s in verts]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3) + low
    positions = (grid / resolution - 0.5 + (1 - 1e-8) / (resolution * 2) * torch.tanh(grid_attrs[:, 1:4])) * extent
    ids = torch.arange(grid.shape[0], device=device).reshape(verts)
    first = ids[: cubes[0], : cubes[1], : cubes[2]].reshape(-1)
    off = CUBE_CORNERS.to(device)
    off = (off[:, 0] * verts[1] + off[:, 1]) * verts[2] + off[:, 2]
    vertices, faces, _, _ = FlexiCubes(device=device)(
        voxelgrid_vertices=positions, scalar_field=grid_attrs[:, 0], cube_idx=first[:, None] + off[None], resolution=cubes,
        beta=grid_weights[:, :12], alpha=grid_weights[:, 12:20], gamma_f=grid_weights[:, 20], voxelgrid_colors=grid_attrs[:, 4:],
        training=False)
    return vertices, faces.long()


# Rings of grid cells searched around a vertex before it is compared with every Gaussian: a ring r looks at (2r + 1)^3 cells.
RINGS = 3


@torch.no_grad()
def nearest_gaussian_colors(vertices: torch.Tensor, xyz: torch.Tensor, sh: torch.Tensor, opacities: torch.Tensor, k: int = 8) -> torch.Tensor:
    """Each vertex's display (sRGB) colour `[P, 3]` in [0, 1]: the mean of its `k` nearest Gaussians' base colours (degree 0), weighted
    by opacity / (distance + 1e-3). The neighbours are found exactly on a uniform grid: a vertex whose k-th neighbour is not proven by
    the cells searched is searched again with a wider ring, up to `RINGS`; what is left then (a vertex far from every Gaussian) is
    compared with every Gaussian, a chunk of vertices at a time."""
    k = min(k, xyz.shape[0])
    vertices, xyz = vertices.float(), xyz.float()
    cell = 2.0 / 128
    lower = torch.minimum(vertices.min(0).values, xyz.min(0).values)
    g_cells = ((xyz - lower) / cell).long()
    size = int(torch.maximum(((vertices - lower) / cell).long().max(), g_cells.max())) + 1
    g_keys = (g_cells[:, 0] * size + g_cells[:, 1]) * size + g_cells[:, 2]
    order = torch.argsort(g_keys)
    sorted_keys = g_keys[order]
    dev = vertices.device
    nearest_idx = torch.empty(vertices.shape[0], k, dtype=torch.long, device=dev)
    pending = torch.arange(vertices.shape[0], device=dev)
    ring = 1
    while pending.numel() > 0 and ring <= RINGS:
        r = torch.arange(-ring, ring + 1, device=dev)
        offsets = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), dim=-1).reshape(-1, 3)
        found = torch.zeros(pending.numel(), dtype=torch.bool, device=dev)
        for chunk in torch.split(torch.arange(pending.numel(), device=dev), 16384):
            points = vertices[pending[chunk]]
            cells = ((points - lower) / cell).long()[:, None] + offsets[None]
            valid = ((cells >= 0) & (cells < size)).all(-1)
            keys = (cells[..., 0] * size + cells[..., 1]) * size + cells[..., 2]
            start = torch.searchsorted(sorted_keys, keys)
            count = torch.where(valid, torch.searchsorted(sorted_keys, keys, right=True) - start, 0)
            total = count.sum(1)
            pair_vertex = torch.repeat_interleave(torch.arange(points.shape[0], device=dev), total)
            cell_of_pair = torch.repeat_interleave(start.reshape(-1), count.reshape(-1))
            first = torch.repeat_interleave(torch.cumsum(count.reshape(-1), 0) - count.reshape(-1), count.reshape(-1))
            pair_gauss = order[cell_of_pair + torch.arange(cell_of_pair.numel(), device=dev) - first]
            dist = (points[pair_vertex] - xyz[pair_gauss]).norm(dim=-1)
            rank = torch.argsort(dist)
            rank = rank[torch.argsort(pair_vertex[rank], stable=True)]
            starts = torch.cumsum(total, 0) - total
            enough = total >= k
            slots = starts[enough][:, None] + torch.arange(k, device=dev)[None]
            nearest = pair_gauss[rank[slots]]
            kth = dist[rank[slots[:, -1]]]
            local = (points[enough] - lower) / cell
            margin = torch.minimum(local - local.floor(), local.floor() + 1 - local).min(-1).values + (ring - 1)
            exact = kth <= margin * cell
            rows = chunk[enough][exact]
            nearest_idx[pending[rows]] = nearest[exact]
            found[rows] = True
        pending = pending[~found]
        ring += 1
    for chunk in torch.split(pending, max(1, 2**24 // xyz.shape[0])):
        nearest_idx[chunk] = torch.cdist(vertices[chunk], xyz).topk(k, dim=1, largest=False).indices
    dist = (vertices[:, None].double() - xyz[nearest_idx].double()).norm(dim=-1)
    weight = opacities.reshape(-1)[nearest_idx].double() / (dist + 1e-3)
    rgb = (sh[:, 0].float() * SH_C0 + 0.5).clamp(0, 1)[nearest_idx].double()
    return ((weight[..., None] * rgb).sum(1) / weight.sum(1, keepdim=True).clamp(min=1e-8)).float()


def to_mesh(vertices: torch.Tensor, faces: torch.Tensor, srgb: torch.Tensor | None, name: str = "flito") -> Mesh:
    """The surface as a Mesh in the splat's frame (OpenGL axes, y up, the picture's camera in front), vertex colours made linear."""
    v = (vertices.detach().double().cpu() @ TURN.T).float()
    colors = None
    if srgb is not None:
        s = srgb.detach().double().clamp(0, 1).cpu()
        colors = torch.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4).float()
    return Mesh(v, faces.detach().cpu(), colors=colors, material={"metallic_factor": 0.0, "roughness_factor": 0.8}, up="y", name=name)
