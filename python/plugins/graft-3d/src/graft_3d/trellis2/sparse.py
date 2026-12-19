"""Sparse voxel tensors and the operations of the TRELLIS.2 SC-VAE decoders, in plain PyTorch (no flex_gemm, spconv or
torchsparse; ported from microsoft/TRELLIS.2 `trellis2/modules/sparse/`, MIT; see SOURCE.md).

A `Sparse` holds one object: `feats [N, C]` on the occupied cells `coords [N, 3]` (int, x y z) of a cubic grid. The
submanifold 3x3x3 convolution gathers the 27 neighbours of every cell (missing ones read zeros) and runs one matrix
product per chunk of cells; it equals a dense `Conv3d` (padding 1) read back at the occupied cells, with the release's
weight layout `[out, 3, 3, 3, in]` (kernel axes in coordinate order). The neighbour map of a cell set is built once and
shared by every convolution on that set.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Offsets of the 27 neighbours in the kernel's flattened order (first kernel axis = first coordinate).
OFFSETS = torch.tensor([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)], dtype=torch.long)
# Elements gathered per chunk of the convolution (bounds the im2col buffer: 2^26 elements = 128 MB in fp16).
CHUNK_ELEMENTS = 1 << 26


class Sparse:
    """Features on the occupied cells of one object; `cache` holds the neighbour map of `coords`."""

    __slots__ = ("feats", "coords", "cache")

    def __init__(self, feats: torch.Tensor, coords: torch.Tensor, cache: dict | None = None):
        if feats.ndim != 2 or coords.ndim != 2 or coords.shape[1] != 3 or feats.shape[0] != coords.shape[0]:
            raise ValueError(f"sparse tensor: feats {tuple(feats.shape)} and coords {tuple(coords.shape)} do not fit")
        self.feats, self.coords = feats, coords
        self.cache = {} if cache is None else cache

    def __len__(self) -> int:
        return int(self.coords.shape[0])

    def replace(self, feats: torch.Tensor) -> "Sparse":
        """The same cells (and neighbour map) with other features."""
        return Sparse(feats, self.coords, self.cache)

    def neighbors(self) -> torch.Tensor:
        """`[N, 27]` int32 row index of each neighbour, `N` where the neighbour cell is empty."""
        if "neighbors" not in self.cache:
            self.cache["neighbors"] = neighbor_map(self.coords)
        return self.cache["neighbors"]


class CellIndex:
    """Row lookup of cells: sorted keys and a binary search stand in for the release's CUDA hash map."""

    def __init__(self, coords: torch.Tensor):
        c = coords.long()
        self.n = c.shape[0]
        self.lo = (c.min(0).values if self.n else torch.zeros(3, dtype=torch.long, device=c.device)) - 1
        self.size = (int((c - self.lo).max()) + 2) if self.n else 1
        self.keys, self.order = self._key(c).sort()

    def _key(self, c: torch.Tensor) -> torch.Tensor:
        c = c - self.lo
        return (c[:, 0] * self.size + c[:, 1]) * self.size + c[:, 2]

    def __call__(self, queries: torch.Tensor) -> torch.Tensor:
        """Row of each query cell (`[..., 3]` -> `[...]` int64), -1 where the cell is not occupied."""
        shape = queries.shape[:-1]
        q = queries.reshape(-1, 3).long().to(self.keys.device)
        if self.n == 0:
            return torch.full(shape, -1, dtype=torch.long, device=q.device)
        inside = ((q - self.lo >= 0) & (q - self.lo < self.size)).all(dim=1)
        qk = self._key(q)
        pos = torch.searchsorted(self.keys, qk).clamp_(max=self.n - 1)
        hit = inside & (self.keys[pos] == qk)
        return torch.where(hit, self.order[pos], torch.full_like(pos, -1)).reshape(shape)


def neighbor_map(coords: torch.Tensor) -> torch.Tensor:
    n = coords.shape[0]
    index = CellIndex(coords)
    c = coords.long()
    rows = []
    for off in OFFSETS.to(c.device):
        idx = index(c + off)
        rows.append(torch.where(idx < 0, torch.full_like(idx, n), idx))
    return torch.stack(rows, dim=1).to(torch.int32)


class SubMConv3d(nn.Module):
    """Submanifold 3x3x3 convolution: the output lives on the input's cells. Weight `[out, 3, 3, 3, in]`."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        if kernel_size != 3:
            raise ValueError("only 3x3x3 submanifold convolutions are used by TRELLIS.2")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.weight = nn.Parameter(torch.empty(out_channels, 3, 3, 3, in_channels))
        self.bias = nn.Parameter(torch.empty(out_channels))

    def forward(self, x: Sparse) -> Sparse:
        nbr = x.neighbors()
        w = self.weight
        feats = x.feats.to(w.dtype)
        padded = torch.cat([feats, feats.new_zeros(1, feats.shape[1])])
        flat = w.reshape(w.shape[0], -1)
        n = len(x)
        out = feats.new_empty(n, w.shape[0])
        step = max(1, CHUNK_ELEMENTS // flat.shape[1])
        for s in range(0, n, step):
            cols = padded[nbr[s : s + step].long()].reshape(-1, flat.shape[1])
            out[s : s + step] = F.linear(cols, flat, self.bias)
        return x.replace(out)


def channel_to_space(x: Sparse, subdivision: torch.Tensor) -> Sparse:
    """Split every cell into its children on the grid twice as fine: `subdivision [N, 8]` (bool) names the children kept
    (child `k` sits at offset `(k & 1, k >> 1 & 1, k >> 2 & 1)`); each child takes its eighth of the cell's channels."""
    sub = subdivision.to(torch.bool)
    n, c = x.feats.shape
    if c % 8:
        raise ValueError(f"channel-to-space needs a multiple of 8 channels, got {c}")
    count = sub.sum(dim=1)
    child = sub.nonzero()[:, 1]
    parent = torch.repeat_interleave(torch.arange(n, device=x.feats.device), count, output_size=child.shape[0])
    offset = torch.stack([child & 1, (child >> 1) & 1, (child >> 2) & 1], dim=1)
    coords = x.coords[parent].long() * 2 + offset
    feats = x.feats.reshape(n * 8, c // 8)[parent * 8 + child]
    return Sparse(feats, coords.to(x.coords.dtype))
