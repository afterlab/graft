"""The VACE context branch (ali-vilab/VACE `vace/models/wan/modules/model.py`, Apache-2.0; the same layout in the Wan 2.2
VACE Fun A14B release of aigc-apps/VideoX-Fun, Apache-2.0) as a patch on the shared Wan network.

Names are the release's: `vace_patch_embedding` (a Conv3d from the 96-channel VACE context, the inactive and reactive
video latents of 16 channels each and the 64-channel 8 x 8 pixel mask, to the network width, with the network's patch
size) and `vace_blocks.<k>` (Wan blocks with text cross-attention; block 0 adds `before_proj(c)` to the network's
patch-embedded tokens, every block returns `after_proj(c)` as the hint of base block `layers[k]`). The releases do not
store the layer list: it is evenly spaced from 0 (1.3B: 15 hints over 30 blocks, every second; 14B and A14B: 8 over 40,
every fifth), which `layers_for` reads from the counts.

The blocks are Graft's own `WanBlock` (the attention call site, float32 norms and modulation), so a hint is computed
exactly as the base network computes a block. `VaceBlock.forward` runs the projections inside the block's own call, so
weight streaming moves them with the block.

`VaceWanModel` is W1a's `WanModel` holding the branch's weights beside its own (one module per file, so each Wan 2.2
A14B expert is placed, streamed and offloaded with its own branch); its forward attaches the branch at the network's
patch points (`patch.points`) for that call and detaches it after. The network's code is not changed (seam SM2).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import nn

from typing import Any

from graft_core import patches
from graft_core.families.wan.network import WanBlock, WanConfig, WanModel, _dtype_for, _lin
from graft_core.families.wan.vace.patch import KEY

CONTEXT_CHANNELS = 96  # 2 x 16 latent channels + 8 x 8 mask channels
MASK_CHANNELS = 64


def layers_for(count: int, num_layers: int) -> tuple[int, ...]:
    """The base blocks that take a hint: `count` evenly spaced from 0 over `num_layers`."""
    if count < 1 or num_layers % count:
        raise ValueError(f"{count} VACE blocks do not divide {num_layers} network blocks evenly")
    step = num_layers // count
    return tuple(range(0, num_layers, step))


@dataclass(frozen=True)
class VaceConfig:
    block: WanConfig  # sizes of the VACE blocks (the base network's, without an image branch)
    layers: tuple[int, ...]
    in_dim: int = CONTEXT_CHANNELS


class VaceBlock(WanBlock):
    """A Wan block on the context tokens; the first one adds `before_proj(c)` to the network's tokens `x`."""

    def __init__(self, cfg: WanConfig, first: bool):
        super().__init__(cfg)
        if first:
            self.before_proj = nn.Linear(cfg.dim, cfg.dim)
        self.after_proj = nn.Linear(cfg.dim, cfg.dim)

    def forward(self, c: torch.Tensor, x: torch.Tensor | None, e0: torch.Tensor, context: torch.Tensor, img_len: int,
                freqs: tuple[torch.Tensor, torch.Tensor], dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """`c` and `x` `[B, N, dim]` float32; returns the new context tokens and the hint (float32)."""
        if hasattr(self, "before_proj"):
            c = _lin(self.before_proj, c.to(dtype), dtype).float() + x
        c = super().forward(c, e0, context, img_len, freqs, dtype)
        return c, _lin(self.after_proj, c.to(dtype), dtype).float()


class VaceWanModel(WanModel):
    """The Wan network with its VACE branch (`vace_patch_embedding`, `vace_blocks`: the file's names)."""

    reads = (KEY,)

    def __init__(self, cfg: WanConfig, vace: VaceConfig):
        super().__init__(cfg)
        self.vace_config = vace
        b = replace(vace.block, img_dim=None, img_pos=None)
        self.vace_patch_embedding = nn.Conv3d(vace.in_dim, b.dim, kernel_size=b.patch, stride=b.patch)
        self.vace_blocks = nn.ModuleList([VaceBlock(b, i == 0) for i in range(len(vace.layers))])

    def embed(self, context: torch.Tensor, seq: int, dtype: torch.dtype) -> torch.Tensor:
        """`[B, 96, T, h, w]` -> context tokens `[B, seq, dim]` float32, zero-padded to the network's sequence (the
        reference pads a shorter context with zero tokens)."""
        pe = self.vace_patch_embedding
        c = pe(context.to(_dtype_for(pe, dtype))).flatten(2).transpose(1, 2).float()
        if c.shape[1] > seq:
            raise ValueError(f"the VACE context has {c.shape[1]} tokens, the latent {seq}")
        if c.shape[1] < seq:
            c = torch.cat([c, c.new_zeros(c.shape[0], seq - c.shape[1], c.shape[2])], dim=1)
        return c

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        from graft_core.families.wan.vace.patch import points

        detach = [patches.attach(name, fn) for name, fn in points(self).items()]
        try:
            return super().forward(*args, **kwargs)
        finally:
            for d in reversed(detach):
                d()
