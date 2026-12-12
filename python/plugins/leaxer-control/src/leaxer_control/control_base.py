"""What the SDXL and FLUX control computations share: parsing an entry's controls, sigma windows, hint and mask
preparation per latent size, and grouping the rows of one network call by the control they share.

A network call batches `n` conditioning entries (`x_in` is `[n * B, C, h, w]`, one slice of `B` rows per
entry). Rows sharing a control (same model, same hint tensor, same type and resize, e.g. the positive and the
negative side after one ApplyControlNet) form one group and run in one ControlNet forward; strength and mask are
applied per row afterwards. A control at strength 0 or outside its window is not active (no forward).
"""

from __future__ import annotations

from collections.abc import Mapping

import leaxer as lx
import torch
import torch.nn.functional as F

from leaxer_control import hint as hints
from leaxer_control.controls import Control, controls_of
from leaxer_control.window import Window
from leaxer_core.sampling.model_sampling import ModelSampling

Group = list[tuple[int, Control]]  # (row index of the entry in the call, its control)


def ident(t: torch.Tensor) -> tuple:
    """Identity of a hint or mask tensor: entries that got the same control share its storage (copies of an
    entry's extras keep the tensor), so the positive and negative side of one ApplyControlNet group."""
    return (t.data_ptr(), tuple(t.shape), t.dtype)


def expand_rows(t: torch.Tensor, b: int) -> torch.Tensor:
    return t.expand(b, *t.shape[1:]) if t.shape[0] == 1 else t


class ControlsBase:
    """Per-run control state; `modules` maps ControlNet descriptor keys to live modules on `device`."""

    families: tuple[str, ...] = ()
    network = "network"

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

    def _controls(self, entry: lx.CondEntry) -> list[Control]:
        hit = self._parsed.get(id(entry))
        if hit is None or hit[0] is not entry:
            controls = controls_of(entry)
            for c in controls:
                if c.family not in self.families:
                    raise lx.UserError(f"a {c.family} ControlNet cannot drive this {self.network}")
                if c.strength != 0.0 and c.model["key"] not in self.modules:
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

    def groups(self, rows: list[lx.CondEntry], sigma: torch.Tensor) -> list[Group]:
        """The active controls of the call's entries, grouped by the control they share (first-use order)."""
        out: dict[tuple, Group] = {}
        for r, entry in enumerate(rows):
            for c in self._controls(entry):
                if self._active(c, sigma):
                    out.setdefault((c.model["key"], ident(c.hint), c.control_type, c.resize), []).append((r, c))
        return list(out.values())

    def pixel_hint(self, c: Control, width: int, height: int) -> torch.Tensor:
        """The hint `[B or 1, 3, height, width]` in 0..1 on the device in the control's dtype, cut to the region."""
        dt = self.dtype_of(c)
        key = ("hint", ident(c.hint), c.resize, width, height, dt)
        if key not in self._prepared:
            self._prepared[key] = hints.prepare(c.hint, width, height, c.resize, self.region).to(self.device, dt)
            self.sizes.add((width, height))
        return self._prepared[key]

    def mask_at(self, c: Control, size: tuple[int, int], latent: tuple[int, int]) -> torch.Tensor | None:
        """The control's mask `[B or 1, 1, *size]` (float32, device): cut and resized like the hint at the
        latent's pixel size, then resampled to `size` (a residual's resolution)."""
        if c.mask is None:
            return None
        key = ("mask", ident(torch.as_tensor(c.mask)), c.resize, latent, size)
        if key not in self._prepared:
            m = hints.prepare(torch.as_tensor(c.mask), latent[1] * 8, latent[0] * 8, c.resize, self.region)
            m = F.interpolate(m, size=size, mode="bilinear", align_corners=False, antialias=True)
            self._prepared[key] = m.to(self.device, torch.float32)
        return self._prepared[key]
