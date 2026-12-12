"""The `ip_adapter` sampler extension (contract control-media.md section 8): IP-Adapters inside every sampling path.

The core sampler builds one extension per registered extras key present on any entry of a run. For `ip_adapter`
the factory reads every entry's adapters and returns None when none has a weight that could change the output, so
a plain render runs exactly as without this plugin. Otherwise:

- `entries()`: one model-manager entry per distinct adapter (its per-layer key/value projections), joined to the
  sampler's `use` scope so they are resident with the UNet and follow its memory mode;
- `install()`: checks that each adapter fits the UNet, then swaps the decoupled-attention processors onto every
  cross-attention layer (`attention.install`); on any failure the originals are back before it raises;
- `kwargs()`: plans the call (which adapter applies to which rows, the per-layer weights, the sigma window) and
  returns no keyword arguments (the processors read the plan), so it merges with ControlNet residuals as they are;
- `restore()`: puts the original processors back (the sampler calls it in `finally`) and logs what ran.
"""

from __future__ import annotations

from typing import Any

import leaxer as lx
import torch

from leaxer_control import hint as hints
from leaxer_control.ipadapter import attention
from leaxer_control.ipadapter.records import KEY, adapters_of
from leaxer_control.loaders.ipadapter import SDXL_FAMILIES

REGISTERED = False


def _could_change(a: Any) -> bool:
    return a.weight != 0.0 or (a.weight_type == "style_and_composition" and a.weight_composition != 0.0)


def active_descriptors(entries: list[lx.CondEntry]) -> list[dict[str, Any]]:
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
        models = info.ctx.models
        self._entries = [models.materialize(lx.ModelHandle(descriptor=d, key=d["key"], arch=d["arch"])) for d in descriptors]
        self.run: attention.IpRun | None = None
        self.originals: dict[str, Any] | None = None

    def entries(self) -> list[Any]:
        return list(self._entries)

    def install(self) -> None:
        info = self.info
        network = info.network
        names = attention.cross_attention_names(network)
        modules = {d["key"]: e.module for d, e in zip(self.descriptors, self._entries)}
        attention.check_fit(network, names, modules)
        self.run = attention.IpRun(modules, info.ms, info.device, names, region=info.region)
        self.originals = attention.install(network, self.run)
        info.ctx.log.info("ip_adapter: %d adapter(s) on %d cross-attention layers (%d transformers), %s: %s", len(modules), len(names),
                          self.run.blocks[0].count if self.run.blocks else 0, hints.describe(info.region),
                          ", ".join(f"{d.get('name', d['key'][:12])} ({d['family']}, {d['dtype']})" for d in self.descriptors))

    def kwargs(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[lx.CondEntry]) -> dict[str, Any]:
        if self.run is None:
            raise RuntimeError("the ip_adapter extension was called before install()")
        self.run.plan(x_in, sigma, rows)
        return {}

    def restore(self) -> None:
        if self.originals is not None:
            attention.restore(self.info.network, self.originals)
            self.originals = None
        if self.run is not None:
            r = self.run
            self.info.ctx.log.info("ip_adapter: processors restored; image attention in %d of %d UNet calls (%d layer applications)",
                                   r.active_calls, r.calls, r.applied)
            r.parts = []
        self.run = None


def ip_adapter_factory(info: Any, entries: list[lx.CondEntry]) -> IpAdapterExtension | None:
    """The `ip_adapter` extension for one sampler run, or None when no adapter would change it."""
    descriptors = active_descriptors(entries)
    if not descriptors:
        return None
    families = {d["family"] for d in descriptors}
    if info.arch != "sdxl" or not families <= set(SDXL_FAMILIES):
        raise lx.Unsupported(f"{', '.join(sorted(families))} IP-Adapters cannot drive a {info.arch} model in this build")
    return IpAdapterExtension(info, descriptors)


def register_ip_adapter() -> bool:
    """Register the factory on the core sampler's hook; False when the core pack has no hook."""
    global REGISTERED
    try:
        from leaxer_core.sampling import extensions
    except ImportError:
        return False
    extensions.register(KEY, ip_adapter_factory)
    REGISTERED = True
    return True


register_ip_adapter()
