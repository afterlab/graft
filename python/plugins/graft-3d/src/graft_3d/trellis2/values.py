"""Opaque values between the TRELLIS.2 stages: the image conditioning and the structured latents."""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_3d.mesh.mesh import digest

COND_KIND = "graft.mesh3d.trellis2_cond"
LATENT_KIND = "graft.mesh3d.trellis2_latent"


def draw(ctx: g.Context, seed: int, after: int, rows: int, channels: int) -> tuple[torch.Tensor, int]:
    """Noise `[rows, channels]` from `seed` that comes after the `after` values the earlier stages took from theirs, and the
    count with these. The release draws every stage from one generator, so one seed for all stages gives its noise. Starting
    each stage at the first value instead gives the texture flow the very noise the shape latent came from, which it has never
    seen in training: the colours and materials go wrong."""
    total = after + rows * channels
    return ctx.noise(int(seed), (total,))[after:].reshape(rows, channels), total


@g.opaque(COND_KIND)
class Trellis2Cond:
    """DINOv3 tokens `[1, L, C]` (layer-normed, float32) of one image prompt at `resolution` px. The negative is zeros."""

    def __init__(self, tokens: torch.Tensor, resolution: int):
        tokens = torch.as_tensor(tokens).detach().to("cpu", torch.float32)
        if tokens.ndim != 3:
            raise ValueError(f"TRELLIS.2 conditioning must be [B, L, C], got {tuple(tokens.shape)}")
        self.tokens, self.resolution = tokens.contiguous(), int(resolution)

    def __repr__(self) -> str:
        return f"Trellis2Cond({tuple(self.tokens.shape)} at {self.resolution} px, {digest(*self.to_bundle())})"

    def to_bundle(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return {"tokens": self.tokens}, {"resolution": self.resolution}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "Trellis2Cond":
        return cls(tensors["tokens"], int(meta["resolution"]))


@g.opaque(LATENT_KIND)
class Trellis2Latent:
    """A structured latent of one object: `feats [N, C]` (denormalised, as the decoders take them) on the occupied cells
    `coords [N, 3]` of a `grid`^3 lattice; `kind` is `shape` or `texture`, `resolution` the output resolution the
    latent was sampled for (512 or 1024: 16 x the grid). `drawn` counts the noise values this stage and the ones before it
    took from their seed (see `draw`). `up` is the cells' up axis: z as TRELLIS.2 samples them, y for Pixal3D."""

    def __init__(self, feats: torch.Tensor, coords: torch.Tensor, grid: int, kind: str, resolution: int, drawn: int = 0, up: str = "z"):
        feats = torch.as_tensor(feats).detach().to("cpu", torch.float32)
        coords = torch.as_tensor(coords).detach().to("cpu", torch.int32)
        if feats.ndim != 2 or coords.ndim != 2 or coords.shape[1] != 3 or feats.shape[0] != coords.shape[0]:
            raise ValueError(f"TRELLIS.2 latent: feats {tuple(feats.shape)} and coords {tuple(coords.shape)} do not fit")
        if kind not in ("shape", "texture"):
            raise ValueError(f"TRELLIS.2 latent kind must be shape or texture, got {kind!r}")
        self.feats, self.coords, self.grid, self.kind, self.resolution = feats.contiguous(), coords.contiguous(), int(grid), kind, int(resolution)
        self.drawn, self.up = int(drawn), up

    def __len__(self) -> int:
        return int(self.coords.shape[0])

    def stats(self) -> str:
        f = self.feats
        return f"{self.kind} latent {len(self)} tokens x {f.shape[1]} ch, mean {f.mean():.4f}, std {f.std():.4f}, min {f.min():.3f}, max {f.max():.3f}"

    def __repr__(self) -> str:
        return f"Trellis2Latent({self.kind}, {len(self)} x {self.feats.shape[1]} on {self.grid}^3, {digest(*self.to_bundle())})"

    def to_bundle(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return {"feats": self.feats, "coords": self.coords}, {"grid": self.grid, "kind": self.kind, "resolution": self.resolution,
                                                              "drawn": self.drawn, "up": self.up}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "Trellis2Latent":
        return cls(tensors["feats"], tensors["coords"], int(meta["grid"]), str(meta["kind"]), int(meta["resolution"]), int(meta.get("drawn", 0)),
                   str(meta.get("up", "z")))
