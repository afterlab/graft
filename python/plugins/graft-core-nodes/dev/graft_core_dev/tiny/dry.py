"""Dry load: a header against the network a family builds for it, without reading tensor data.

`dry_load(header, build, convert)`: `build(shapes)` returns the family's network on the meta device (config from
shapes), `convert(shapes)` maps the file's names to the network's (identity by default); the report lists missing,
unexpected and shape-mismatched keys and the quant formats `components.quant.detect_scheme` reads from the header.
A header-only file is proven by a clean report.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DryReport:
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    mismatched: list[str] = field(default_factory=list)
    formats: dict[str, int] = field(default_factory=dict)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unexpected or self.mismatched or self.error)

    def summary(self) -> str:
        if self.error:
            return f"error: {self.error}"
        text = (f"missing {len(self.missing)}, unexpected {len(self.unexpected)}, mismatched {len(self.mismatched)}, "
                f"formats {dict(sorted(self.formats.items()))}")
        for label, items in (("missing", self.missing), ("unexpected", self.unexpected), ("mismatched", self.mismatched)):
            if items:
                text += f"; {label}: {', '.join(items[:4])}{' ...' if len(items) > 4 else ''}"
        return text


@dataclass(frozen=True)
class Info:
    dtype: str
    shape: tuple[int, ...]


def read_captured(path: Path) -> dict[str, Info]:
    """A captured safetensors header (JSON) as name -> (dtype, shape)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: Info(v["dtype"], tuple(v["shape"])) for k, v in raw.items() if k != "__metadata__"}


def dry_load(header: dict[str, Any], build: Callable[[dict[str, tuple[int, ...]]], Any],
             convert: Callable[[dict[str, tuple[int, ...]]], dict[str, tuple[int, ...]]] | None = None) -> DryReport:
    import torch

    from graft_core.components.quant import UnsupportedFormat, detect_scheme

    report = DryReport()
    shapes = {k: tuple(getattr(v, "shape", v[1] if isinstance(v, (tuple, list)) else ())) for k, v in header.items()}
    try:
        report.formats = dict(Counter(s.fmt for s in detect_scheme(header).values()))
    except UnsupportedFormat as err:
        report.error = f"quant format: {err}"
        return report
    named = convert(shapes) if convert else shapes
    with torch.device("meta"):
        module = build(shapes)
    want = {k: tuple(v.shape) for k, v in module.state_dict().items()}
    report.missing = sorted(set(want) - set(named))
    report.unexpected = sorted(set(named) - set(want))
    report.mismatched = sorted(f"{k}: file {named[k]}, network {want[k]}" for k in set(want) & set(named) if named[k] != want[k])
    return report
