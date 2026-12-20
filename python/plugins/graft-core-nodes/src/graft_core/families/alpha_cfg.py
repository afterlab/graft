"""The CFG scale Z-Image and Krea 2 had in the alphas. Only the first major of their loaders uses it: a workflow whose CFG comes over a
wire keeps that loader, because a number that arrives during the run cannot be rewritten when the workflow is opened.

There CFG s meant c + s (c - u), which is CFG s + 1 of every other model: 0 ran one pass. Perp-Neg was the exception, it always used the
common scale."""

from __future__ import annotations

import math
from typing import Any

from graft_core.sampling import extensions

HOOK = "alpha_cfg"


class AlphaCfg:
    def _cfg(self, cfg: float, positive: list[Any]) -> float:  # not for plugins: `Extension` does not have it
        if any("perp_neg" in (e.extras or {}) for e in positive):
            # 0 was the one pass, and 1 ran both sides: the next number above 1 does, with the same result
            return {0.0: 1.0, 1.0: math.nextafter(1.0, 2.0)}.get(cfg, cfg)
        return cfg + 1.0


extensions.register_hook(HOOK, lambda info, params: AlphaCfg(), title="The CFG scale of an older loader")


def first_major(title: str) -> dict[str, str]:
    """The texts of the first major of the loader `title`, as `g.node` takes them."""
    return {
        "title": f"{title} (older CFG scale)",
        "deprecated": "it counts CFG from 0, so CFG 3.5 here is 4.5 on every other model. A workflow keeps it when its CFG comes over a wire, or when "
                      f"Perp-Neg or Mahiro guidance reads the number. To change, place a new {title} and raise the CFG by 1",
        "description": f"Loads a model as {title} does, with the CFG scale of the Graft 0.1.0 alphas: 0 is one pass per step, and every number is one "
                       "lower than on other models. Workflows saved by an alpha keep it where their CFG cannot be raised by 1 when they are opened, so "
                       "that their pictures stay the same.",
    }


def with_alpha_cfg(descriptor: dict[str, Any]) -> dict[str, Any]:
    return extensions.with_hook(descriptor, HOOK)
