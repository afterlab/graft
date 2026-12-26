"""A picture that wraps in a diffusion transformer with rotary positions (our own design).

RoPE tells two tokens apart by the distance of their positions, so a token at the left edge sees one at the right edge as the
farthest there is. Here every picture token is asked from a frame in which it has no edge near it: the queries of the picture go
in blocks (`BLOCKS` along an axis that tiles), and for each block every picture token takes the position of its copy nearest to
the block's middle, one period to the left or right where that is nearer. A block sees the same surroundings wherever it lies, the
edge of the grid included. The text keeps its place beside the block (its positions move with the block's middle), so no part of
the picture is nearer to the prompt than another. The text's own queries, and pictures of another size (references), see the plain
positions. No token leaves the sequence and no size changes; it costs one attention call per block over the same keys.

Between two blocks the frame jumps by a block's width. The blocks lie elsewhere in every layer (`GOLDEN`, a low-discrepancy
sequence), so no such border stays in one place.

`Grids` describes one call's sequence; the network asks it for `blocks(layer)` and turns the moves into its own rotations;
`attend` runs the attention.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from graft_core.components.attention import attention

BLOCKS = 4  # query blocks along a tiled axis
GOLDEN = (0.6180339887498949, 0.7548776662466927)  # per axis: how far the blocks move from layer to layer, in block widths


def axis_blocks(n: int, tiled: bool, layer: int, which: int) -> list[tuple[torch.Tensor, torch.Tensor, float]]:
    """The query blocks of one axis of `n` tokens: (the block's tokens, per token of the axis how many periods its nearest copy is
    away, how far the block's middle is from the axis' middle in tokens)."""
    at = torch.arange(n)
    if not tiled or n < 2:
        return [(at, torch.zeros(n, dtype=torch.long), 0.0)]
    count = min(BLOCKS, n)
    start = int(n / count * ((layer + 1) * GOLDEN[which] % 1.0))
    edges = [start + i * n // count for i in range(count + 1)]
    out = []
    for a, b in zip(edges, edges[1:]):
        middle = a + b - 1  # twice the middle, so that it is a whole number
        copies = -torch.div(2 * at - middle + n, 2 * n, rounding_mode="floor")
        out.append((torch.arange(a, b) % n, copies, (middle - (n - 1)) / 2))
    return out


@dataclass(frozen=True)
class Grids:
    """One call's sequence: `total` tokens, `text` the span of the prompt's, `grids` the pictures as (first token, rows, columns);
    `made` the index of the one being made; the ones of its size wrap. `tile`: whether the picture tiles along x and y."""

    total: int
    text: tuple[int, int]
    grids: tuple[tuple[int, int, int], ...]
    made: int
    tile: tuple[bool, bool]

    def _wrapped(self) -> list[int]:
        h, w = self.grids[self.made][1:]
        return [start for start, rows, cols in self.grids if (rows, cols) == (h, w)]

    def rest(self, device: Any = None) -> torch.Tensor:
        """The tokens whose queries see the plain positions."""
        h, w = self.grids[self.made][1:]
        keep = torch.ones(self.total, dtype=torch.bool)
        for start in self._wrapped():
            keep[start:start + h * w] = False
        return keep.nonzero()[:, 0].to(device)

    def blocks(self, layer: int, device: Any = None) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per block its query tokens and how far every token of the sequence moves, [total, 2] (rows, columns) in tokens (float64)."""
        h, w = self.grids[self.made][1:]
        starts = self._wrapped()
        out = []
        for rows, up, dy in axis_blocks(h, self.tile[1], layer, 0):
            for cols, left, dx in axis_blocks(w, self.tile[0], layer, 1):
                move = torch.zeros(self.total, 2, dtype=torch.float64)
                move[self.text[0]:self.text[1]] = torch.tensor([dy, dx], dtype=torch.float64)
                grid = torch.stack([(up * h)[:, None].expand(h, w), (left * w)[None, :].expand(h, w)], dim=-1).reshape(h * w, 2).double()
                for start in starts:
                    move[start:start + h * w] = grid
                index = (rows[:, None] * w + cols[None, :]).reshape(-1)
                out.append((torch.cat([start + index for start in starts]).to(device), move.to(device)))
        return out


def tiled_axes(descriptor: dict[str, Any]) -> tuple[bool, bool] | None:
    """The axes (x, y) a model or VAE descriptor tiles along; None when it does not tile."""
    value = descriptor.get("seamless") or {}
    tile = (bool(value.get("x")), bool(value.get("y")))
    return tile if any(tile) else None


Rope = tuple[torch.Tensor, ...]


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, plain: Rope, rest: torch.Tensor, blocks: list[tuple[torch.Tensor, Rope]],
           rotate: Callable[..., torch.Tensor], *, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Attention [B, S, H, D] over a sequence with a wrapping picture: `q` and `k` not rotated yet, `plain` the sequence's rotation and
    `blocks` each block's queries and rotation (tensors with one row per token); `rotate(x, *rope)` applies one."""
    out = torch.empty_like(v)
    if rest.numel():
        out[:, rest] = attention(rotate(q[:, rest], *(r[rest] for r in plain)), rotate(k, *plain), v, mask=mask, layout="bshd").to(v.dtype)
    for index, rope in blocks:
        out[:, index] = attention(rotate(q[:, index], *(r[index] for r in rope)), rotate(k, *rope), v, mask=mask, layout="bshd").to(v.dtype)
    return out
