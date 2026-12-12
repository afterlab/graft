"""The `control` sampler extension (contract control-media.md section 8): ControlNets inside every sampling path.

The core sampler (`leaxer_core.sampling.extensions`, lane nodes) builds one extension per registered extras key
present on any conditioning entry of a run. For `control` the factory reads the controls of every entry
(`controls.controls_of`) and returns None when none has a non-zero strength, so a plain render runs exactly as
without this plugin. Otherwise the run's state is:

- `entries()`: one model-manager entry per distinct ControlNet descriptor (by key), joined to the sampler's own
  `use` scope, so the ControlNets are resident with the UNet and follow the same memory mode (`gpu`,
  `model_offload` moves them with the network, `sequential_offload` group-offloads them the same way);
- `install()`: binds the live modules (after the manager placed them) to an `SdxlControls` for this run, with the
  run's region (a tile or a detection crop: hints and masks are cut to it), the compute dtype per ControlNet and
  the UNet's dtype for the residual sums; hints are prepared once per latent size (a hires pass gets its own);
- `kwargs()`: batch-aligned `down_block_additional_residuals` / `mid_block_additional_residual` for the rows of
  one network call (zeros for rows without an active control; an empty dict when nothing is active, so the UNet
  call is unchanged), each control windowed by `percent_to_sigma`;
- `restore()`: logs what ran and drops the per-run state (no module is changed, nothing outlives the run).

`register_control()` registers the factory when the core pack has the hook; `REGISTERED` says whether it did.
ApplyControlNet refuses to add a control the sampler would silently ignore.
"""

from __future__ import annotations

from typing import Any

import leaxer as lx
import torch

from leaxer_control import hint as hints
from leaxer_control.controls import KEY, controls_of
from leaxer_control.loaders.controlnet import compute_dtype
from leaxer_control.sdxl_control import SDXL_FAMILIES, SdxlControls

REGISTERED = False


def active_descriptors(entries: list[lx.CondEntry]) -> list[dict[str, Any]]:
    """The distinct ControlNet descriptors of the controls with a non-zero strength (first-use order)."""
    seen: dict[str, dict[str, Any]] = {}
    for e in entries:
        for c in controls_of(e):
            if c.strength != 0.0:
                seen.setdefault(c.model["key"], c.model)
    return list(seen.values())


class ControlExtension:
    """Per-run state of the control extension (module docstring)."""

    def __init__(self, info: Any, descriptors: list[dict[str, Any]]):
        self.info, self.descriptors = info, descriptors
        models = info.ctx.models
        self._entries = [models.materialize(lx.ModelHandle(descriptor=d, key=d["key"], arch=d["arch"])) for d in descriptors]
        self.controls: SdxlControls | None = None
        self.calls = 0

    def entries(self) -> list[Any]:
        return list(self._entries)

    def install(self) -> None:
        info = self.info
        modules = {d["key"]: e.module for d, e in zip(self.descriptors, self._entries)}
        dtypes = {d["key"]: compute_dtype(d["dtype"]) for d in self.descriptors}
        self.controls = SdxlControls(modules, info.ms, info.device, region=info.region, dtypes=dtypes, out_dtype=info.dtype)
        names = ", ".join(f"{d.get('name', d['key'][:12])} ({d['dtype']})" for d in self.descriptors)
        info.ctx.log.info("control: %d ControlNet(s) on %s: %s", len(self.descriptors), hints.describe(info.region), names)

    def kwargs(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[lx.CondEntry]) -> dict[str, Any]:
        if self.controls is None:
            raise RuntimeError("the control extension was called before install()")
        self.calls += 1
        return self.controls.kwargs(x_in, t, sigma, rows)

    def restore(self) -> None:
        if self.controls is not None:
            sizes = ", ".join(f"{w}x{h}" for w, h in sorted(self.controls.sizes)) or "none"
            self.info.ctx.log.info("control: %d ControlNet forwards over %d UNet calls; hints prepared at %s",
                                   self.controls.forwards, self.calls, sizes)
        self.controls = None


def control_factory(info: Any, entries: list[lx.CondEntry]) -> ControlExtension | None:
    """The `control` extension for one sampler run, or None when no control would change it."""
    descriptors = active_descriptors(entries)
    if not descriptors:
        return None
    families = {d["family"] for d in descriptors}
    if info.arch != "sdxl" or not families <= set(SDXL_FAMILIES):
        raise lx.Unsupported(f"{', '.join(sorted(families))} ControlNets cannot drive a {info.arch} model in this release of leaxer.control")
    return ControlExtension(info, descriptors)


def register_control() -> bool:
    """Register the factory on the core sampler's hook; False when the core pack has no hook."""
    global REGISTERED
    try:
        from leaxer_core.sampling import extensions
    except ImportError:
        return False
    extensions.register(KEY, control_factory)
    REGISTERED = True
    return True


register_control()
