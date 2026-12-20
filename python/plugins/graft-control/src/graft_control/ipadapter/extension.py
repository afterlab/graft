"""The `ip_adapter` sampler extension (contract control-media.md section 8): IP-Adapters inside every sampling path.

The core sampler builds one extension per registered extras key present on any entry of a run. For `ip_adapter`
the factory reads every entry's adapters and returns None when none has a weight that could change the output, so
a plain render runs exactly as without this plugin. Otherwise:

- `entries()`: one model-manager entry per distinct adapter (its per-layer key/value projections), joined to the
  sampler's `use` scope so they are resident with the UNet and follow its memory mode;
- `install()`: checks that each adapter fits the network, then swaps the decoupled-attention processors onto every
  cross-attention layer of an SDXL or SD 1.x UNet (`attention`; InstantID and PuLID-SDXL records ride on the same processors) or
  every double block of a FLUX.1 transformer (`flux_attention`, plus the regional composite hooks that make an attention
  mask confine the reference); PuLID-FLUX records get their own forward hooks on the blocks (`pulid.flux`); on any
  failure the originals are back before it raises;
- `kwargs()`: plans the call (which adapter applies to which rows, the per-layer weights, the sigma window) and
  returns no keyword arguments (the processors read the plan), so it merges with ControlNet residuals as they are;
- `restore()`: puts the original processors back (the sampler calls it in `finally`) and logs what ran.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_control import hint as hints
from graft_control.ipadapter import attention, flux_attention, flux_regional
from graft_control.ipadapter.records import INSTANTID, KEY, PULID_FLUX, PULID_SDXL, adapters_of
from graft_control.ipadapter.weights import flux_blocks
from graft_control.loaders.ipadapter import FLUX_XLABS, SD15_FAMILIES, SDXL_FAMILIES
from graft_control.pulid import flux as pulid_flux

SDXL_ALL = (*SDXL_FAMILIES, INSTANTID, PULID_SDXL)  # all ride on the UNet's cross-attention layers
FLUX_ALL = (FLUX_XLABS, PULID_FLUX)
SD15_ALL = SD15_FAMILIES  # plain decoupled attention on the SD 1.x UNet's 16 cross-attention layers

REGISTERED = False


def _could_change(a: Any) -> bool:
    return a.weight != 0.0 or (a.weight_type == "style_and_composition" and a.weight_composition != 0.0)


def active_descriptors(entries: list[g.CondEntry]) -> list[dict[str, Any]]:
    """The distinct adapter layer descriptors of the adapters that could change the output (first-use order)."""
    seen: dict[str, dict[str, Any]] = {}
    for e in entries:
        for a in adapters_of(e):
            if _could_change(a):
                seen.setdefault(a.model["key"], a.model)
    return list(seen.values())


class IpAdapterExtension:
    def __init__(self, info: Any, descriptors: list[dict[str, Any]]):
        self.info, self.descriptors = info, descriptors
        self.flux = info.arch.startswith("flux1")
        models = info.ctx.models
        self._entries = [models.materialize(g.ModelHandle(descriptor=d, key=d["key"], arch=d["arch"])) for d in descriptors]
        self.run: attention.IpRun | None = None
        self.originals: dict[str, Any] | None = None
        self.regional: flux_regional.RegionalComposite | None = None
        self.pulid: pulid_flux.PulidFluxRun | None = None

    def entries(self) -> list[Any]:
        return list(self._entries)

    def install(self) -> None:
        info = self.info
        network = info.network
        modules = {d["key"]: e.module for d, e in zip(self.descriptors, self._entries)}
        if self.flux:
            pulid = {d["key"]: modules.pop(d["key"]) for d in self.descriptors if d["family"] == PULID_FLUX}
            if pulid:
                self.pulid = pulid_flux.PulidFluxRun(network, pulid, info.ms, info.device, region=info.region)
                info.ctx.log.info("ip_adapter: %d PuLID adapter(s) on %s", len(pulid), self.pulid.where)
            if not modules:
                return
        if self.flux:
            names = flux_attention.double_names(network)
            flux_attention.check_fit(network, names, modules, {d["key"]: int(d["token_dim"]) for d in self.descriptors})
            self.run = attention.IpRun(modules, info.ms, info.device, names, region=info.region, blocks=flux_blocks(len(names)),
                                       families={FLUX_XLABS})
            self.originals = attention.install(network, self.run, flux_attention.FluxIpProcessor)
            try:
                self.regional = flux_regional.RegionalComposite(network, self.run)
            except Exception:
                attention.restore(network, self.originals)
                self.originals = None
                raise
            where = f"the image stream of {len(names)} double blocks (masked slots composited per region)"
        else:
            names = attention.cross_attention_names(network)
            attention.check_fit(network, names, modules)
            self.run = attention.IpRun(modules, info.ms, info.device, names, region=info.region)
            self.originals = attention.install(network, self.run)
            where = f"{len(names)} cross-attention layers ({self.run.blocks[0].count if self.run.blocks else 0} transformers)"
        info.ctx.log.info("ip_adapter: %d adapter(s) on %s, %s: %s", len(modules), where, hints.describe(info.region),
                          ", ".join(f"{d.get('name', d['key'][:12])} ({d['family']}, {d['dtype']})" for d in self.descriptors
                                    if d["key"] in modules))

    def kwargs(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[g.CondEntry]) -> dict[str, Any]:
        if self.run is None and self.pulid is None:
            raise RuntimeError("the ip_adapter extension was called before install()")
        if self.run is not None:
            self.run.plan(x_in, sigma, rows)
        if self.pulid is not None:
            self.pulid.plan(x_in, sigma, rows)
        return {}

    def restore(self) -> None:
        if self.pulid is not None:
            self.pulid.remove()
            r = self.pulid.run
            self.info.ctx.log.info("ip_adapter: PuLID hooks removed; identity in %d of %d transformer calls (%d injections)",
                                   r.active_calls, r.calls, r.applied)
            self.pulid = None
        passes = 0
        if self.regional is not None:
            self.regional.remove()
            passes, self.regional = self.regional.passes, None
        if self.originals is not None:
            attention.restore(self.info.network, self.originals)
            self.originals = None
        if self.run is not None:
            r = self.run
            self.info.ctx.log.info("ip_adapter: processors restored; image attention in %d of %d network calls (%d layer applications)",
                                   r.active_calls, r.calls, r.applied)
            if passes:
                self.info.ctx.log.info("ip_adapter: masked adapters confined by %d extra transformer pass(es) (one per masked slot "
                                       "and call)", passes)
            r.parts = []
        self.run = None


def ip_adapter_factory(info: Any, entries: list[g.CondEntry]) -> IpAdapterExtension | None:
    """The `ip_adapter` extension for one sampler run, or None when no adapter would change it."""
    descriptors = active_descriptors(entries)
    if not descriptors:
        return None
    families = {d["family"] for d in descriptors}
    allowed = (set(FLUX_ALL) if info.arch.startswith("flux1") else set(SDXL_ALL) if info.arch == "sdxl"
               else set(SD15_ALL) if info.arch == "sd15" else set())
    if not families <= allowed:
        raise g.Unsupported(f"{', '.join(sorted(families))} IP-Adapters cannot drive a {info.arch} model in this build")
    return IpAdapterExtension(info, descriptors)


def register_ip_adapter() -> bool:
    """Register the factory on the core sampler's hook; False when the core pack has no hook."""
    global REGISTERED
    try:
        from graft_core.toolkit import sampling as extensions
    except ImportError:
        return False
    extensions.register_extension(KEY, ip_adapter_factory, title="Apply IP-Adapter / Apply PuLID (SDXL, FLUX.1)")
    REGISTERED = True
    return True


register_ip_adapter()
