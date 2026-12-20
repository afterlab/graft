"""The `control` sampler extension (contract control-media.md section 8): ControlNets inside every sampling path.

The core sampler (`graft_core.toolkit.sampling`, lane nodes) builds one extension per registered extras key
present on any conditioning entry of a run. For `control` the factory reads the controls of every entry
(`controls.controls_of`) and returns None when none has a non-zero strength, so a plain render runs exactly as
without this plugin. Otherwise the run's state is:

- `entries()`: one model-manager entry per distinct ControlNet descriptor (by key), joined to the sampler's own
  `use` scope, so the ControlNets are resident with the UNet and follow the same memory mode (`gpu`,
  `model_offload` moves them with the network, `sequential_offload` group-offloads them the same way);
- `install()`: binds the live modules (after the manager placed them) to an `SdxlControls` for this run, with the
  run's region (a tile or a detection crop: hints and masks are cut to it), the compute dtype per ControlNet and
  the UNet's dtype for the residual sums; hints are prepared once per latent size (a hires pass gets its own);
- `kwargs()`: batch-aligned residuals for the rows of one network call (zeros for rows without an active
  control; an empty dict when nothing is active, so the network call is unchanged), each control windowed by
  `percent_to_sigma`: SDXL `down_block_additional_residuals` / `mid_block_additional_residual`
  (`sdxl_control`), SD 1.x the same plus the T2I-Adapter features in `down_intrablock_additional_residuals` (`sd15_control`), FLUX `controlnet_block_samples` / `controlnet_single_block_samples` expanded to the
  transformer's block counts (`flux_control`; diffusers-layout hints are VAE-encoded when the run is built);
- `restore()`: logs what ran and drops the per-run state (no module is changed, nothing outlives the run).

`register_control()` registers the factory when the core pack has the hook; `REGISTERED` says whether it did.
ApplyControlNet refuses to add a control the sampler would silently ignore.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_control import hint as hints
from graft_control.controls import KEY, controls_of
from graft_control.flux_control import FluxControls, encode_latent_hints
from graft_control.loaders import compute_of
from graft_control.loaders.flux_controlnet import FLUX_FAMILIES
from graft_control.sd15_control import SD15_FAMILIES, Sd15Controls
from graft_control.sdxl_control import SDXL_FAMILIES, SdxlControls

REGISTERED = False


def active_descriptors(entries: list[g.CondEntry]) -> list[dict[str, Any]]:
    """The distinct ControlNet descriptors of the controls with a non-zero strength (first-use order)."""
    seen: dict[str, dict[str, Any]] = {}
    for e in entries:
        for c in controls_of(e):
            if c.strength != 0.0:
                seen.setdefault(c.model["key"], c.model)
    return list(seen.values())


class ControlExtension:
    """Per-run state of the control extension (module docstring)."""

    def __init__(self, info: Any, descriptors: list[dict[str, Any]], rows: list[g.CondEntry] | None = None):
        self.info, self.descriptors = info, descriptors
        self.flux = info.arch.startswith("flux1")
        # diffusers-layout FLUX hints are VAE latents: encoded now, before the network and ControlNets are placed.
        self.latents = encode_latent_hints(info.ctx, rows or [], info.latent_shape, info.region) if self.flux else {}
        models = info.ctx.models
        self._entries = [models.materialize(g.ModelHandle(descriptor=d, key=d["key"], arch=d["arch"])) for d in descriptors]
        self.sd15 = info.arch == "sd15"
        self.controls: SdxlControls | Sd15Controls | FluxControls | None = None
        self.calls = 0

    def entries(self) -> list[Any]:
        return list(self._entries)

    def install(self) -> None:
        info = self.info
        modules = {d["key"]: e.module for d, e in zip(self.descriptors, self._entries)}
        dtypes = {d["key"]: compute_of(d) for d in self.descriptors}
        if self.flux:
            self.controls = FluxControls(modules, info.ms, info.device, region=info.region, dtypes=dtypes, out_dtype=info.dtype,
                                         latents=self.latents)
        else:
            cls = Sd15Controls if self.sd15 else SdxlControls
            self.controls = cls(modules, info.ms, info.device, region=info.region, dtypes=dtypes, out_dtype=info.dtype)
        names = ", ".join(f"{d.get('name', d['key'][:12])} ({d['dtype']})" for d in self.descriptors)
        info.ctx.log.info("control: %d ControlNet(s) on %s: %s", len(self.descriptors), hints.describe(info.region), names)

    def kwargs(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[g.CondEntry]) -> dict[str, Any]:
        if self.controls is None:
            raise RuntimeError("the control extension was called before install()")
        self.calls += 1
        return self.controls.kwargs(x_in, t, sigma, rows)

    def restore(self) -> None:
        if self.controls is not None:
            sizes = ", ".join(f"{w}x{h}" for w, h in sorted(self.controls.sizes)) or "none"
            self.info.ctx.log.info("control: %d ControlNet forwards over %d %s calls; hints prepared at %s",
                                   self.controls.forwards, self.calls, "transformer" if self.flux else "UNet", sizes)
        self.controls = None


def control_factory(info: Any, entries: list[g.CondEntry]) -> ControlExtension | None:
    """The `control` extension for one sampler run, or None when no control would change it."""
    descriptors = active_descriptors(entries)
    if not descriptors:
        return None
    families = {d["family"] for d in descriptors}
    allowed = FLUX_FAMILIES if info.arch.startswith("flux1") else SDXL_FAMILIES if info.arch == "sdxl" else SD15_FAMILIES if info.arch == "sd15" else ()
    if not families <= set(allowed):
        raise g.Unsupported(f"{', '.join(sorted(families))} ControlNets cannot drive a {info.arch} model")
    return ControlExtension(info, descriptors, entries)


def register_control() -> bool:
    """Register the factory on the core sampler's hook; False when the core pack has no hook."""
    global REGISTERED
    try:
        from graft_core.toolkit import sampling as extensions
    except ImportError:
        return False
    extensions.register_extension(KEY, control_factory, title="Apply ControlNet")
    REGISTERED = True
    return True


register_control()
