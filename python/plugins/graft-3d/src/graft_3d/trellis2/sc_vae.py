"""The TRELLIS.2 SC-VAE decoders (ported from microsoft/TRELLIS.2 `trellis2/models/sc_vaes/{sparse_unet_vae,fdg_vae}.py`,
MIT; see SOURCE.md): sparse U-Net decoders that turn a 32-channel structured latent on a 32^3 (or 64^3) grid into
voxels on a grid 16 times finer, through four channel-to-space levels (1024 -> 512 -> 256 -> 128 -> 64 channels) of
ConvNeXt blocks.

- The **shape** decoder (`FlexiDualGridVaeDecoder`, 7 outputs) predicts at every level which of a cell's 8 children
  exist, and gives each final cell a flexible-dual-grid vertex (3), its three edge-crossing flags (3) and a quad split
  weight (1): the O-Voxel shape.
- The **texture** decoder (`SparseUnetVaeDecoder`, 6 outputs) follows the shape decoder's subdivisions and gives each
  final cell its PBR attributes: base colour (3), metallic, roughness, alpha.

Sparse convolutions are the plain-PyTorch gather of `sparse.py`. The encoders are not part of generation and are not
ported.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_3d.trellis2.sparse import Sparse, SubMConv3d, channel_to_space

PBR_LAYOUT = {"base_color": (0, 3), "metallic": (3, 4), "roughness": (4, 5), "alpha": (5, 6)}


@dataclass(frozen=True)
class ScVaeConfig:
    stage: str  # shape_decoder | tex_decoder
    latent_channels: int
    out_channels: int
    model_channels: tuple[int, ...]
    num_blocks: tuple[int, ...]
    mlp_hidden: tuple[int, ...]
    pred_subdiv: bool
    voxel_margin: float = 0.5

    @property
    def upscale(self) -> int:
        return 2 ** (len(self.model_channels) - 1)

    def to_json(self) -> dict:
        return {**asdict(self), "model_channels": list(self.model_channels), "num_blocks": list(self.num_blocks), "mlp_hidden": list(self.mlp_hidden)}

    @classmethod
    def from_json(cls, raw: dict) -> "ScVaeConfig":
        return cls(**{**raw, "model_channels": tuple(raw["model_channels"]), "num_blocks": tuple(raw["num_blocks"]),
                      "mlp_hidden": tuple(raw["mlp_hidden"])})


class LayerNorm32(nn.LayerNorm):
    """LayerNorm computed in float32, returned in the input's dtype."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).to(x.dtype)


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels: int, hidden: int):
        super().__init__()
        self.norm = LayerNorm32(channels, eps=1e-6)
        self.conv = SubMConv3d(channels, channels, 3)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.SiLU(), nn.Linear(hidden, channels))

    def forward(self, x: Sparse) -> Sparse:
        h = self.conv(x).feats
        h = self.mlp(self.norm(h))
        return x.replace(h + x.feats)


class ChannelToSpaceBlock(nn.Module):
    """Residual block that doubles the grid: `channels` -> `out_channels` on the kept children of every cell."""

    def __init__(self, channels: int, out_channels: int, pred_subdiv: bool = True):
        super().__init__()
        self.channels, self.out_channels = channels, out_channels
        self.norm1 = LayerNorm32(channels, eps=1e-6)
        self.norm2 = LayerNorm32(out_channels, eps=1e-6, elementwise_affine=False)
        self.conv1 = SubMConv3d(channels, out_channels * 8, 3)
        self.conv2 = SubMConv3d(out_channels, out_channels, 3)
        self.to_subdiv = nn.Linear(channels, 8) if pred_subdiv else None

    def forward(self, x: Sparse, subdivision: torch.Tensor | None = None) -> tuple[Sparse, torch.Tensor]:
        if self.to_subdiv is not None:
            subdivision = self.to_subdiv(x.feats.to(self.to_subdiv.weight.dtype)) > 0
        if subdivision is None:
            raise ValueError("this decoder follows the shape decoder's subdivisions; none were given")
        if subdivision.shape != (len(x), 8):
            raise ValueError(f"subdivision must be [{len(x)}, 8], got {tuple(subdivision.shape)}")
        h = self.conv1(x.replace(F.silu(self.norm1(x.feats))))
        h = channel_to_space(h, subdivision)
        skip = channel_to_space(x, subdivision).feats.repeat_interleave(self.out_channels // (self.channels // 8), dim=1)
        h = self.conv2(h.replace(F.silu(self.norm2(h.feats))))
        return h.replace(h.feats + skip.to(h.feats.dtype)), subdivision.to(torch.bool)


class ScVaeDecoder(nn.Module):
    def __init__(self, cfg: ScVaeConfig, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.cfg, self.dtype = cfg, dtype
        ch = cfg.model_channels
        self.from_latent = nn.Linear(cfg.latent_channels, ch[0])
        self.output_layer = nn.Linear(ch[-1], cfg.out_channels)
        levels = []
        for i, c in enumerate(ch):
            level = nn.ModuleList([ConvNeXtBlock(c, cfg.mlp_hidden[i]) for _ in range(cfg.num_blocks[i])])
            if i < len(ch) - 1:
                level.append(ChannelToSpaceBlock(c, ch[i + 1], cfg.pred_subdiv))
            levels.append(level)
        self.blocks = nn.ModuleList(levels)

    def _run(self, x: Sparse, guide: list[torch.Tensor] | None, stop: int | None) -> tuple[Sparse, list[torch.Tensor]]:
        if not self.cfg.pred_subdiv and (guide is None or len(guide) != len(self.blocks) - 1):
            raise ValueError(f"this decoder needs the shape decoder's {len(self.blocks) - 1} subdivisions")
        h = x.replace(self.from_latent(x.feats.to(self.from_latent.weight.dtype)).to(self.dtype))
        subs: list[torch.Tensor] = []
        for i, level in enumerate(self.blocks):
            if i == stop:
                break
            for block in level:
                if isinstance(block, ChannelToSpaceBlock):
                    h, sub = block(h, None if self.cfg.pred_subdiv else guide[i].to(h.feats.device))
                    subs.append(sub)
                else:
                    h = block(h)
        return h, subs

    def forward(self, x: Sparse, guide: list[torch.Tensor] | None = None) -> tuple[Sparse, list[torch.Tensor]]:
        """Decoded features `[M, out]` (float32) on the cells of the grid `upscale` times finer, and the subdivision masks
        of every level (predicted, or the `guide` ones)."""
        h, subs = self._run(x, guide, None)
        f = F.layer_norm(h.feats.float(), h.feats.shape[-1:])
        return h.replace(self.output_layer(f.to(self.output_layer.weight.dtype)).float()), subs

    @torch.no_grad()
    def upsample_coords(self, x: Sparse) -> torch.Tensor:
        """The cells the shape decoder grows from a latent (the release's `upsample`, the 1024 cascade's first step)."""
        if not self.cfg.pred_subdiv:
            raise ValueError("only the shape decoder predicts subdivisions")
        h, _ = self._run(x, None, len(self.blocks) - 1)  # every channel-to-space level, without the last level's blocks
        return h.coords


def shape_fields(feats: torch.Tensor, margin: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual vertex offsets in the cell `[M, 3]`, edge-crossing flags `[M, 3]` and quad split weights `[M, 1]` of the
    shape decoder's output."""
    f = feats.float()
    return (1 + 2 * margin) * torch.sigmoid(f[:, 0:3]) - margin, f[:, 3:6] > 0, F.softplus(f[:, 6:7])
