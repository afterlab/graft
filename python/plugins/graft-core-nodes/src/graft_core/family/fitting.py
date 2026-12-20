"""The Sampler settings that fit a family's models (#171): the `sampling` block of an `archs` entry in the manifest
(`ArchSpec.sampling`, `g.arch_spec(..., sampling=...)`). When a model is wired into a new Sampler, the app writes these
steps, CFG, sampler and scheduler into the inputs that are unset or still hold what fitted the model wired before
(crates/graft-graph/src/fitting.rs); the Sampler's own defaults stay 28 / 6 / euler / normal, so old workflows are unchanged.

A family's block is made from its `SamplingDefaults` (the values for a file no variant word matches) and its variants, in
the order the app tries them: the loader's `variant` setting names one, else the first whose `words` or `pattern` the file
name has. `variant_by_name` is the app's rule, for the tests that hold a family's words to its own `variant_of`."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from graft_core.family.registry import SamplingDefaults

VALUES = ("steps", "cfg", "sampler", "scheduler")


def values(of: SamplingDefaults | Mapping[str, Any]) -> dict[str, Any]:
    """Steps, CFG, sampler and scheduler of a family's defaults or of a mapping that has them (others are `SamplingDefaults`'s)."""
    d = of if isinstance(of, SamplingDefaults) else SamplingDefaults(kind="flow", **{k: of[k] for k in VALUES if k in of})
    return {"steps": int(d.steps), "cfg": float(d.cfg), "sampler": str(d.sampler), "scheduler": str(d.scheduler)}


def variant(name: str, of: SamplingDefaults | Mapping[str, Any], *, words: Iterable[str] = (), pattern: str | None = None) -> dict[str, Any]:
    """One variant of a block: the loader's `variant` choice `name`, how a file name shows it and its values."""
    out: dict[str, Any] = {"name": name}
    if words := [w for w in words]:
        out["words"] = words
    if pattern:
        out["pattern"] = pattern
    return out | values(of)


def fitting(defaults: SamplingDefaults, variants: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """The `sampling` block of an architecture: the values of `defaults` and the variants (from `variant`) in order."""
    block = values(defaults)
    if variants := [dict(v) for v in variants]:
        block["variants"] = variants
    return block


def name_key(name: str) -> str:
    """A file name as the words are read in it: the last part, without its extension, in lower case, `-` as `_`."""
    base = PureWindowsPath(PurePosixPath(name).name).name
    stem = base.rsplit(".", 1)[0] if "." in base else base
    return stem.lower().replace("-", "_")


def variant_by_name(block: Mapping[str, Any], name: str) -> dict[str, Any] | None:
    """The first variant whose words or pattern the file name has (graft_graph::fitting::variant_by_name)."""
    key = name_key(name)
    for v in block.get("variants", []):
        if any(w.split() and all(part.lower() in key for part in w.split()) for w in v.get("words", [])):
            return dict(v)
        if v.get("pattern") and re.search(v["pattern"], key):
            return dict(v)
    return None
