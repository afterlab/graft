"""SDXL ControlNet residuals for one network call on a batch of conditioning rows (contract section 8).

The sampler calls the UNet on `n` conditioning entries at once (`x_in` is `[n * B, 4, h, w]`, one slice of
`B` rows per entry). For every control of every entry whose sigma window is active, the ControlNet runs on
that entry's rows with the entry's own text context, pooled embedding and size ids (the same inputs the
UNet gets), and its residuals are scaled by the control's strength and optional mask and added into the
rows of that entry. Rows of entries without (active) controls get zeros. Several controls on one entry
(chained ApplyControlNet) are summed, each with its own strength, mask and window.

- Union models run one forward per control with the control's type: a one-hot `control_type` vector and
  its index (the single-condition path, as the reference implementation applies union controls).
- Rows that share a control run in one forward (`control_base`); strength and mask are applied per row.
- A control at strength 0 is skipped (no forward); when no control is active the call gets no residual
  arguments at all, so the UNet runs exactly as without controls.
- Hints are prepared once per (control, latent size) for the run: cut to the sampler's region, resized per
  `resize` to the latent's pixel size, moved to the device in the ControlNet's compute dtype.
- Each ControlNet runs in its own compute dtype (fp16, bf16, or fp16 for fp8 storage); the summed residuals
  are returned in `out_dtype` (the UNet's), so stacked controls of different dtypes add up cleanly.
"""

from __future__ import annotations

from typing import Any

import leaxer as lx
import torch

from leaxer_control import hint as hints
from leaxer_control.control_base import ControlsBase, expand_rows
from leaxer_control.controls import UNION_FAMILIES, Control
from leaxer_core.sampling.models import size_ids

DOWN = "down_block_additional_residuals"
MID = "mid_block_additional_residual"
SDXL_FAMILIES = ("sdxl", "sdxl_union")


class SdxlControls(ControlsBase):
    """Residual kwargs for UNet calls; `modules` maps ControlNet descriptor keys to modules on `device`."""

    families = SDXL_FAMILIES
    network = "SDXL UNet"

    def _forward(self, c: Control, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, pooled: torch.Tensor,
                 ids: torch.Tensor, hint: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        module = self.modules[c.model["key"]]
        added = {"text_embeds": pooled, "time_ids": ids}
        timestep = t.to(self.device).float().expand(x.shape[0])
        if c.family in UNION_FAMILIES:
            if c.control_type is None:
                raise lx.UserError("a union ControlNet needs a control_type")
            onehot = torch.zeros(x.shape[0], module.config.num_control_type, device=self.device, dtype=self.dtype_of(c))
            onehot[:, int(c.control_type)] = 1.0
            down, mid = module(x, timestep, encoder_hidden_states=context, controlnet_cond=[hint], control_type=onehot,
                               control_type_idx=[int(c.control_type)], conditioning_scale=1.0, added_cond_kwargs=added,
                               return_dict=False)
        else:
            down, mid = module(x, timestep, encoder_hidden_states=context, controlnet_cond=hint, conditioning_scale=1.0,
                               added_cond_kwargs=added, return_dict=False)
        self.forwards += 1
        return list(down), mid

    def kwargs(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[lx.CondEntry]) -> dict[str, Any]:
        """UNet residual kwargs for `x_in` (`[len(rows) * B, 4, h, w]`, already scaled by c_in) at model time
        `t` / `sigma`; empty when no control is active on any row."""
        n = len(rows)
        b = x_in.shape[0] // n
        h, w = x_in.shape[-2:]
        groups = self.groups(rows, sigma)
        if not groups:
            return {}
        down_sum: list[torch.Tensor] | None = None
        mid_sum: torch.Tensor | None = None
        dev = self.device
        for members in groups:
            first = members[0][1]
            dt = self.dtype_of(first)
            hint = self.pixel_hint(first, w * 8, h * 8)
            sl = [slice(r * b, (r + 1) * b) for r, _ in members]
            x = torch.cat([x_in[s] for s in sl]).to(dev, dt)
            context = torch.cat([expand_rows(rows[r].cross_attn, b) for r, _ in members]).to(dev, dt)
            pooled = torch.cat([expand_rows(rows[r].pooled, b) for r, _ in members]).to(dev, dt)
            ids = torch.cat([expand_rows(torch.as_tensor(rows[r].extras.get("time_ids", size_ids(h * 8, w * 8))).reshape(-1, 6), b)
                             for r, _ in members]).to(dev, dt)
            hint_rows = torch.cat([hints.batch_rows(hint, b)] * len(members))
            down, mid = self._forward(first, x, t, context, pooled, ids, hint_rows)
            if down_sum is None:
                acc_dt = self.out_dtype or down[0].dtype
                down_sum = [torch.zeros((x_in.shape[0], *d.shape[1:]), device=dev, dtype=acc_dt) for d in down]
                mid_sum = torch.zeros((x_in.shape[0], *mid.shape[1:]), device=dev, dtype=acc_dt)
            for k, ((r, c), s) in enumerate(zip(members, sl)):
                part = slice(k * b, (k + 1) * b)
                for acc, res in zip([*down_sum, mid_sum], [*down, mid]):
                    piece = res[part].to(acc.dtype) * c.strength
                    mask = self.mask_at(c, tuple(res.shape[-2:]), (h, w))
                    acc[s] += piece if mask is None else piece * hints.batch_rows(mask, b, "control mask").to(acc.dtype)
        return {DOWN: tuple(down_sum), MID: mid_sum}
