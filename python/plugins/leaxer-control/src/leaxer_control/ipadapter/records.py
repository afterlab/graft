"""IP-Adapters on conditioning entries (contract control-media.md section 5.4).

`CondEntry.extras` carries only top-level tensors or JSON, so an entry's adapters are one JSON list plus flat tensors:

- `ip_adapter`: JSON list in application order: `{"model": <layers descriptor>, "family", "weight", "weight_type",
  "weight_composition", "start_percent", "end_percent"}`;
- `ip_adapter.<i>.tokens`: `[1, n, dim]` float32 image tokens for this side (uncond tokens on the negative);
- `ip_adapter.<i>.mask`: optional `[1, H, W]` float32, frame space.

Appending never mutates an entry: a new entry with a copied extras dict is returned.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import leaxer as lx
import torch

from leaxer_control.ipadapter.weights import WEIGHT_TYPES

KEY = "ip_adapter"


@dataclass(frozen=True)
class IpAdapter:
    model: dict[str, Any]
    family: str
    tokens: torch.Tensor
    weight: float = 1.0
    weight_type: str = "linear"
    weight_composition: float = 1.0
    start_percent: float = 0.0
    end_percent: float = 1.0
    mask: torch.Tensor | None = None

    def record(self) -> dict[str, Any]:
        return {"model": self.model, "family": self.family, "weight": float(self.weight), "weight_type": self.weight_type,
                "weight_composition": float(self.weight_composition), "start_percent": float(self.start_percent),
                "end_percent": float(self.end_percent)}


def _check(a: IpAdapter) -> None:
    if a.weight_type not in WEIGHT_TYPES:
        raise lx.UserError(f"weight_type must be one of {list(WEIGHT_TYPES)}, got {a.weight_type!r}")
    if not 0.0 <= a.start_percent <= a.end_percent <= 1.0:
        raise lx.UserError(f"need 0 <= start_percent <= end_percent <= 1, got {a.start_percent} and {a.end_percent}")
    if a.tokens.ndim != 3 or a.tokens.shape[0] != 1:
        raise lx.UserError(f"IP-Adapter tokens must be [1, n, dim], got {tuple(a.tokens.shape)}")
    if a.mask is not None and (a.mask.ndim != 3 or a.mask.shape[0] != 1):
        raise lx.UserError(f"an IP-Adapter mask must be [1, height, width], got {tuple(a.mask.shape)}")


def _records(entry: lx.CondEntry) -> list[dict[str, Any]]:
    raw = (entry.extras or {}).get(KEY)
    if raw is None:
        return []
    return json.loads(raw) if isinstance(raw, (str, bytes)) else list(raw)


def with_adapter(entry: lx.CondEntry, adapter: IpAdapter) -> lx.CondEntry:
    """A copy of `entry` with `adapter` appended to its list."""
    _check(adapter)
    extras = dict(entry.extras or {})
    records = _records(entry)
    i = len(records)
    extras[KEY] = [*records, adapter.record()]
    extras[f"{KEY}.{i}.tokens"] = adapter.tokens.detach().to("cpu", torch.float32).contiguous()
    if adapter.mask is not None:
        extras[f"{KEY}.{i}.mask"] = adapter.mask.detach().to("cpu", torch.float32).contiguous()
    return lx.CondEntry(cross_attn=entry.cross_attn, pooled=entry.pooled, extras=extras)


def with_adapter_all(cond: lx.ConditioningValue, adapter: IpAdapter) -> lx.ConditioningValue:
    return lx.ConditioningValue(arch=cond.arch, entries=[with_adapter(e, adapter) for e in cond.entries])


def adapters_of(entry: lx.CondEntry) -> list[IpAdapter]:
    """The adapters of an entry, in application order."""
    extras = entry.extras or {}
    out = []
    for i, r in enumerate(_records(entry)):
        tokens = extras.get(f"{KEY}.{i}.tokens")
        if tokens is None:
            raise lx.UserError(f"conditioning IP-Adapter {i} has no tokens ({KEY}.{i}.tokens)")
        mask = extras.get(f"{KEY}.{i}.mask")
        out.append(IpAdapter(model=r["model"], family=r["family"], tokens=torch.as_tensor(tokens), weight=float(r.get("weight", 1.0)),
                             weight_type=r.get("weight_type", "linear"), weight_composition=float(r.get("weight_composition", 1.0)),
                             start_percent=float(r.get("start_percent", 0.0)), end_percent=float(r.get("end_percent", 1.0)),
                             mask=None if mask is None else torch.as_tensor(mask)))
    return out
