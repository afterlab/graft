"""SDXL ControlNet residuals for one network call on a batch of conditioning rows (contract section 8).

The sampler calls the UNet on `n` conditioning entries at once (`x_in` is `[n * B, 4, h, w]`, one slice of
`B` rows per entry). For every control of every entry whose sigma window is active, the ControlNet runs on
that entry's rows with the entry's own text context, pooled embedding and size ids (the same inputs the
UNet gets), and its residuals are scaled by the control's strength and optional mask and added into the
rows of that entry. Rows of entries without (active) controls get zeros. Several controls on one entry
(chained ApplyControlNet) are summed, each with its own strength, mask and window.

- Union models run one forward per control with the control's type: a one-hot `control_type` vector and
  its index (the single-condition path, as the reference implementation applies union controls).
- Rows that share a control (same model, same hint tensor, same type, e.g. the positive and the negative
  side after one ApplyControlNet) run in one forward; strength and mask are applied per row afterwards.
- A control at strength 0 is skipped (no forward); when no control is active the call gets no residual
  arguments at all, so the UNet runs exactly as without controls.
- Hints are prepared once per (control, latent size) for the run: cut to the sampler's region, resized per
  `resize` to the latent's pixel size, moved to the device in the ControlNet's compute dtype.
- Each ControlNet runs in its own compute dtype (fp16, bf16, or fp16 for fp8 storage); the summed residuals
  are returned in `out_dtype` (the UNet's), so stacked controls of different dtypes add up cleanly.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import leaxer as lx
import torch
import torch.nn.functional as F

from leaxer_control import hint as hints
from leaxer_control.controls import UNION_FAMILIES, Control, controls_of
from leaxer_control.window import Window
from leaxer_core.sampling.model_sampling import ModelSampling
from leaxer_core.sampling.models import size_ids

DOWN = "down_block_additional_residuals"
MID = "mid_block_additional_residual"
SDXL_FAMILIES = ("sdxl", "sdxl_union")


def _ident(t: torch.Tensor) -> tuple:
    """Identity of a hint or mask tensor: entries that got the same control share its storage (copies of an
    entry's extras keep the tensor), so the positive and negative side of one ApplyControlNet group."""
    return (t.data_ptr(), tuple(t.shape), t.dtype)


def _expand(t: torch.Tensor, b: int) -> torch.Tensor:
    return t.expand(b, *t.shape[1:]) if t.shape[0] == 1 else t


class SdxlControls:
    """Residual kwargs for UNet calls; `modules` maps ControlNet descriptor keys to modules on `device`."""

    def __init__(self, modules: Mapping[str, torch.nn.Module], ms: ModelSampling, device: torch.device, *,
                 dtype: torch.dtype = torch.float16, region: hints.RegionLike | None = None,
                 dtypes: Mapping[str, torch.dtype] | None = None, out_dtype: torch.dtype | None = None):
        self.modules, self.ms, self.device, self.dtype, self.region = dict(modules), ms, torch.device(device), dtype, region
        self.dtypes, self.out_dtype = dict(dtypes or {}), out_dtype
        self.sizes: set[tuple[int, int]] = set()  # hint sizes prepared in this run (evidence and logs)
        self._parsed: dict[int, tuple[lx.CondEntry, list[Control]]] = {}
        self._windows: dict[tuple[float, float], Window] = {}
        self._prepared: dict[tuple, torch.Tensor] = {}
        self.forwards = 0

    # -- per-entry state --

    def _controls(self, entry: lx.CondEntry) -> list[Control]:
        hit = self._parsed.get(id(entry))
        if hit is None or hit[0] is not entry:
            controls = controls_of(entry)
            for c in controls:
                if c.family not in SDXL_FAMILIES:
                    raise lx.UserError(f"a {c.family} ControlNet cannot drive an SDXL UNet")
                if c.model["key"] not in self.modules:
                    raise lx.ModelLoadError(f"ControlNet {c.model.get('name', c.model['key'])} is not loaded for this run")
            hit = self._parsed[id(entry)] = (entry, controls)
        return hit[1]

    def _active(self, c: Control, sigma: torch.Tensor) -> bool:
        if c.strength == 0.0:
            return False
        key = (c.start_percent, c.end_percent)
        if key not in self._windows:
            self._windows[key] = Window.of(self.ms, *key)
        return self._windows[key].active(sigma)

    def dtype_of(self, c: Control) -> torch.dtype:
        return self.dtypes.get(c.model["key"], self.dtype)

    def _hint(self, c: Control, width: int, height: int) -> torch.Tensor:
        dt = self.dtype_of(c)
        key = ("hint", _ident(c.hint), c.resize, width, height, dt)
        if key not in self._prepared:
            self._prepared[key] = hints.prepare(c.hint, width, height, c.resize, self.region).to(self.device, dt)
            self.sizes.add((width, height))
        return self._prepared[key]

    def _mask(self, c: Control, b: int, size: tuple[int, int], latent: tuple[int, int]) -> torch.Tensor | None:
        if c.mask is None:
            return None
        key = ("mask", _ident(torch.as_tensor(c.mask)), c.resize, latent, size)
        if key not in self._prepared:
            m = hints.prepare(torch.as_tensor(c.mask), latent[1] * 8, latent[0] * 8, c.resize, self.region)
            m = F.interpolate(m, size=size, mode="bilinear", align_corners=False, antialias=True)
            self._prepared[key] = m.to(self.device, torch.float32)
        return hints.batch_rows(self._prepared[key], b, "control mask")

    # -- the call --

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
        groups: dict[tuple, list[tuple[int, Control]]] = {}
        for r, entry in enumerate(rows):
            for c in self._controls(entry):
                if self._active(c, sigma):
                    groups.setdefault((c.model["key"], _ident(c.hint), c.control_type, c.resize), []).append((r, c))
        if not groups:
            return {}
        down_sum: list[torch.Tensor] | None = None
        mid_sum: torch.Tensor | None = None
        dev = self.device
        for members in groups.values():
            first = members[0][1]
            dt = self.dtype_of(first)
            hint = self._hint(first, w * 8, h * 8)
            sl = [slice(r * b, (r + 1) * b) for r, _ in members]
            x = torch.cat([x_in[s] for s in sl]).to(dev, dt)
            context = torch.cat([_expand(rows[r].cross_attn, b) for r, _ in members]).to(dev, dt)
            pooled = torch.cat([_expand(rows[r].pooled, b) for r, _ in members]).to(dev, dt)
            ids = torch.cat([_expand(torch.as_tensor(rows[r].extras.get("time_ids", size_ids(h * 8, w * 8))).reshape(-1, 6), b)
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
                    mask = self._mask(c, b, tuple(res.shape[-2:]), (h, w))
                    acc[s] += piece if mask is None else piece * mask.to(acc.dtype)
        return {DOWN: tuple(down_sum), MID: mid_sum}
