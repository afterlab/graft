"""Controls on conditioning entries (contract control-media.md section 5.4).

`CondEntry.extras` carries only top-level tensors or JSON (the worker's bundle codec), so the list of
controls of an entry is one JSON key plus flat tensor keys:

- `control`: JSON list in application order, one object per control:
  `{"model": <descriptor>, "family", "strength", "start_percent", "end_percent", "control_type": <int>|null,
  "resize", "vae": <descriptor>|null}`;
- `control.<i>.hint`: tensor `[B or 1, H, W, 3]` float32 0..1 on the CPU, frame space;
- `control.<i>.mask`: optional tensor `[B or 1, H, W]` float32.

Appending never mutates an entry: a new entry with a copied `extras` dict is returned, so a conditioning
value used elsewhere keeps its own list.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import graft as g
import torch

from graft_control.hint import RESIZE_MODES

KEY = "control"
FAMILIES = ("sdxl", "sdxl_union", "sd15", "t2i_adapter", "flux_xlabs", "flux_diffusers")
UNION_FAMILIES = ("sdxl_union",)
# Control types of the eight-type SDXL union releases, ProMax included (index = position in their task embedding):
# 0 openpose, 1 depth, 2 thick lines (hed, pidinet, scribble, ted at 512), 3 thin lines (canny, lineart, anime line art,
# mlsd, ted at 1280), 4 normal, 5 segmentation, 6 tile, 7 repaint. The extra names match the preprocessor modes.
UNION_TYPES = {"openpose": 0, "depth": 1, "hed": 2, "softedge": 2, "scribble": 2, "pidinet": 2, "canny": 3, "lineart": 3,
               "lineart_anime": 3, "mlsd": 3, "normal": 4, "segment": 5, "seg": 5, "tile": 6, "repaint": 7}
# Modes of the FLUX diffusers-layout union releases that carry a mode embedder (index = row of
# `controlnet_mode_embedder`): canny 0, tile 1, depth 2, blur 3, pose 4, gray 5, low quality 6. The names of this
# node's `control_type` that have a mode there; a union release without the embedder takes no type at all.
FLUX_UNION_MODES = {"canny": 0, "tile": 1, "depth": 2, "openpose": 4}


@dataclass(frozen=True)
class Control:
    model: dict[str, Any]
    family: str
    hint: torch.Tensor
    strength: float = 1.0
    start_percent: float = 0.0
    end_percent: float = 1.0
    control_type: int | None = None
    resize: str = "crop"
    mask: torch.Tensor | None = None
    vae: dict[str, Any] | None = None

    def record(self) -> dict[str, Any]:
        return {"model": self.model, "family": self.family, "strength": float(self.strength),
                "start_percent": float(self.start_percent), "end_percent": float(self.end_percent),
                "control_type": self.control_type, "resize": self.resize, "vae": self.vae}


def control_type_index(name: str, family: str, log: Any = None, modes: int = 0) -> int | None:
    """The union type index for a `control_type` input; None for single-type models (`auto` on a union
    model is an error, a type on a single-type model is not needed, which a log line says). `modes` is the mode count of
    a FLUX diffusers-layout union ControlNet (0 when it has no mode embedder: it reads the map as it is)."""
    name = (name or "auto").strip().lower()
    if family == "flux_diffusers" and modes:
        table = {k: v for k, v in FLUX_UNION_MODES.items() if v < modes}
        if name not in table:
            raise g.UserError(f"this FLUX union ControlNet needs a control_type, one of {sorted(table)}; got {name!r}")
        return table[name]
    if family not in UNION_FAMILIES:
        if name != "auto" and log is not None:
            why = "tells the kind from the map itself" if family == "flux_diffusers" else "was trained for one kind of map"
            log.info("control_type %s is not needed here: this ControlNet %s (only union ControlNets take a type)", name, why)
        return None
    if name == "auto":
        raise g.UserError(f"this union ControlNet needs a control_type, one of {sorted(UNION_TYPES)}")
    if name not in UNION_TYPES:
        raise g.UserError(f"control_type must be auto or one of {sorted(UNION_TYPES)}, got {name!r}")
    return UNION_TYPES[name]


def _check(c: Control) -> None:
    if c.family not in FAMILIES:
        raise g.UserError(f"unknown ControlNet family {c.family!r}")
    if c.resize not in RESIZE_MODES:
        raise g.UserError(f"resize must be one of {list(RESIZE_MODES)}, got {c.resize!r}")
    if not 0.0 <= c.start_percent <= c.end_percent <= 1.0:
        raise g.UserError(f"need 0 <= start_percent <= end_percent <= 1, got {c.start_percent} and {c.end_percent}")
    if c.hint.ndim != 4 or c.hint.shape[-1] != 3:
        raise g.UserError(f"a control hint must be an image [batch, height, width, 3], got {tuple(c.hint.shape)}")
    if c.mask is not None and c.mask.ndim != 3:
        raise g.UserError(f"a control mask must be [batch, height, width], got {tuple(c.mask.shape)}")


def _records(entry: g.CondEntry) -> list[dict[str, Any]]:
    raw = (entry.extras or {}).get(KEY)
    if raw is None:
        return []
    return json.loads(raw) if isinstance(raw, (str, bytes)) else list(raw)


def with_control(entry: g.CondEntry, control: Control) -> g.CondEntry:
    """A copy of `entry` with `control` appended to its list."""
    _check(control)
    extras = dict(entry.extras or {})
    records = _records(entry)
    i = len(records)
    extras[KEY] = [*records, control.record()]
    extras[f"{KEY}.{i}.hint"] = control.hint.detach().to("cpu", torch.float32).contiguous()
    if control.mask is not None:
        extras[f"{KEY}.{i}.mask"] = control.mask.detach().to("cpu", torch.float32).contiguous()
    return g.CondEntry(cross_attn=entry.cross_attn, pooled=entry.pooled, extras=extras)


def with_control_all(cond: g.ConditioningValue, control: Control) -> g.ConditioningValue:
    """Every entry of a conditioning value with one more control (what ApplyControlNet does per side)."""
    return g.ConditioningValue(arch=cond.arch, entries=[with_control(e, control) for e in cond.entries])


def controls_of(entry: g.CondEntry) -> list[Control]:
    """The controls of an entry, in application order."""
    extras = entry.extras or {}
    out = []
    for i, r in enumerate(_records(entry)):
        hint = extras.get(f"{KEY}.{i}.hint")
        if hint is None:
            raise g.UserError(f"conditioning control {i} has no hint tensor ({KEY}.{i}.hint)")
        out.append(Control(model=r["model"], family=r["family"], hint=torch.as_tensor(hint), strength=float(r.get("strength", 1.0)),
                           start_percent=float(r.get("start_percent", 0.0)), end_percent=float(r.get("end_percent", 1.0)),
                           control_type=r.get("control_type"), resize=r.get("resize", "crop"),
                           mask=extras.get(f"{KEY}.{i}.mask"), vae=r.get("vae")))
    return out


def models_of(entries: list[g.CondEntry]) -> list[dict[str, Any]]:
    """The distinct ControlNet descriptors used by `entries` (by manager key, first use order)."""
    seen: dict[str, dict[str, Any]] = {}
    for e in entries:
        for r in _records(e):
            seen.setdefault(r["model"]["key"], r["model"])
    return list(seen.values())
