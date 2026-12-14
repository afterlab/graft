"""SD 1.x ControlNet residuals and T2I-Adapter features for one network call (contract section 8).

The same row bookkeeping as the SDXL path (`sdxl_control`): the UNet is called on `n` conditioning entries at once and
every active control adds its output into the rows of its entry, scaled by strength and optional mask.

- A ControlNet (family `sd15`) runs once per group of rows that share it, on the entry's text context (an SD 1.x UNet has
  no pooled text or size ids), and its residuals go to `down_block_additional_residuals` / `mid_block_additional_residual`.
- A T2I-Adapter (family `t2i_adapter`) maps its hint to four feature maps once (not per step: the features do not depend on
  the time or the text) and they go to `down_intrablock_additional_residuals`, one tensor per down block. A one-channel
  adapter (sketch, canny) reads the luminance of the hint.
- Both kinds can be active in one call; rows without an active control get zeros; with nothing active the call gets no
  extra arguments at all, so the UNet runs exactly as without controls.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_control import hint as hints
from graft_control.control_base import ControlsBase, expand_rows
from graft_control.controls import Control
from graft_control.sdxl_control import DOWN, MID

INTRA = "down_intrablock_additional_residuals"
SD15_FAMILIES = ("sd15", "t2i_adapter")
T2I = "t2i_adapter"
LUMA = (0.299, 0.587, 0.114)


class Sd15Controls(ControlsBase):
    """Residual kwargs for SD 1.x UNet calls; `modules` maps descriptor keys to modules on `device`."""

    families = SD15_FAMILIES
    network = "SD 1.x UNet"

    def _controlnet(self, c: Control, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, hint: torch.Tensor):
        module = self.modules[c.model["key"]]
        down, mid = module(x, t.to(self.device).float().expand(x.shape[0]), encoder_hidden_states=context, controlnet_cond=hint,
                           conditioning_scale=1.0, return_dict=False)
        self.forwards += 1
        return list(down), mid

    def _features(self, c: Control, hint: torch.Tensor, b: int) -> list[torch.Tensor]:
        """The adapter's feature maps for a hint (batch of `b` rows), computed once per hint and size."""
        key = ("t2i", c.model["key"], tuple(hint.shape), hint.data_ptr(), b)
        if key not in self._prepared:
            module = self.modules[c.model["key"]]
            rows = hints.batch_rows(hint, b)
            if int(module.config.in_channels) == 1:
                weights = torch.tensor(LUMA, device=rows.device, dtype=rows.dtype).view(1, 3, 1, 1)
                rows = (rows * weights).sum(dim=1, keepdim=True)
            self._prepared[key] = [f.detach() for f in module(rows)]
            self.forwards += 1
        return self._prepared[key]

    def _scaled(self, res: torch.Tensor, c: Control, b: int, latent: tuple[int, int]) -> torch.Tensor:
        piece = res * c.strength
        mask = self.mask_at(c, tuple(res.shape[-2:]), latent)
        return piece if mask is None else piece * hints.batch_rows(mask, b, "control mask").to(piece.dtype)

    def kwargs(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[g.CondEntry]) -> dict[str, Any]:
        """UNet kwargs for `x_in` (`[len(rows) * B, 4, h, w]`, already scaled by c_in) at model time `t` / `sigma`;
        empty when no control is active on any row."""
        n = len(rows)
        b = x_in.shape[0] // n
        h, w = x_in.shape[-2:]
        groups = self.groups(rows, sigma)
        if not groups:
            return {}
        down_sum: list[torch.Tensor] | None = None
        mid_sum: torch.Tensor | None = None
        intra_sum: list[torch.Tensor] | None = None
        dev = self.device
        for members in groups:
            first = members[0][1]
            dt = self.dtype_of(first)
            hint = self.pixel_hint(first, w * 8, h * 8)
            sl = [slice(r * b, (r + 1) * b) for r, _ in members]
            acc_dt = self.out_dtype or dt
            if first.family == T2I:
                feats = self._features(first, hint, b)
                if intra_sum is None:
                    intra_sum = [torch.zeros((x_in.shape[0], *f.shape[1:]), device=dev, dtype=acc_dt) for f in feats]
                for (_, c), s in zip(members, sl):
                    for acc, f in zip(intra_sum, feats):
                        acc[s] += self._scaled(f.to(acc.dtype), c, b, (h, w))
                continue
            x = torch.cat([x_in[s] for s in sl]).to(dev, dt)
            context = torch.cat([expand_rows(rows[r].cross_attn, b) for r, _ in members]).to(dev, dt)
            hint_rows = torch.cat([hints.batch_rows(hint, b)] * len(members))
            down, mid = self._controlnet(first, x, t, context, hint_rows)
            if down_sum is None:
                acc_dt = self.out_dtype or down[0].dtype
                down_sum = [torch.zeros((x_in.shape[0], *d.shape[1:]), device=dev, dtype=acc_dt) for d in down]
                mid_sum = torch.zeros((x_in.shape[0], *mid.shape[1:]), device=dev, dtype=acc_dt)
            for k, ((_, c), s) in enumerate(zip(members, sl)):
                part = slice(k * b, (k + 1) * b)
                for acc, res in zip([*down_sum, mid_sum], [*down, mid]):
                    acc[s] += self._scaled(res[part].to(acc.dtype), c, b, (h, w))
        out: dict[str, Any] = {}
        if down_sum is not None:
            out.update({DOWN: tuple(down_sum), MID: mid_sum})
        if intra_sum is not None:
            out[INTRA] = intra_sum
        return out
