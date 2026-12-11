"""Resident values <-> tensor bundles (named tensors + JSON metadata). One codec per value class; the
JSON `meta` says which one (`value`), so the receiving side rebuilds the right class. Models are
descriptors and never travel as bytes. Opaque values go through the SDK's registry (no pickle)."""

from __future__ import annotations

import json
from typing import Any

import leaxer as lx
from leaxer import opaque_registry

FORMAT = 1


def _is_tensor(v: Any) -> bool:
    return hasattr(v, "shape") and hasattr(v, "dtype")


def to_bundle(value: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Named tensors and the JSON metadata that rebuilds `value`."""
    meta: dict[str, Any] = {"format": FORMAT}
    if isinstance(value, lx.ImageValue):
        return {"image": value.tensor}, {**meta, "value": "image"}
    if isinstance(value, lx.MaskValue):
        return {"mask": value.tensor}, {**meta, "value": "mask"}
    if isinstance(value, lx.LatentValue):
        tensors = {"samples": value.samples}
        if value.noise_mask is not None:
            tensors["noise_mask"] = value.noise_mask
        return tensors, {**meta, "value": "latent", "arch": value.arch, "batch_index": value.batch_index}
    if isinstance(value, lx.ConditioningValue):
        return _conditioning_out(value, meta)
    if isinstance(value, lx.ModelHandle):
        raise lx.Unsupported("a model is a descriptor: it moves without bytes and is never exported")
    if opaque_registry.kind_of(value):
        b = opaque_registry.to_bundle(value)
        return b.tensors, {**meta, "value": "opaque", "kind": b.kind, "bundle": b.meta}
    if _is_tensor(value):
        return {"tensor": value}, {**meta, "value": "tensor"}
    raise lx.Unsupported(f"a {type(value).__name__} cannot be transferred as a tensor bundle")


def _conditioning_out(value: lx.ConditioningValue, meta: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    tensors: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    for i, e in enumerate(value.entries):
        tensors[f"{i}.cross_attn"] = e.cross_attn
        if e.pooled is not None:
            tensors[f"{i}.pooled"] = e.pooled
        tensor_extras = [k for k, v in e.extras.items() if _is_tensor(v)]
        for k in tensor_extras:
            tensors[f"{i}.x.{k}"] = e.extras[k]
        plain = {k: v for k, v in e.extras.items() if k not in tensor_extras}
        try:
            json.dumps(plain, allow_nan=False)
        except (TypeError, ValueError) as err:
            raise lx.Unsupported(f"conditioning entry {i} has extras that are neither tensors nor JSON: {err}") from None
        entries.append({"pooled": e.pooled is not None, "tensor_extras": tensor_extras, "extras": plain})
    return tensors, {**meta, "value": "conditioning", "arch": value.arch, "entries": entries}


def from_bundle(tensors: dict[str, Any], meta: Any) -> Any:
    """The value a bundle describes."""
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise lx.UserError("the bundle has no recognisable metadata")
    kind = meta.get("value")
    try:
        if kind == "image":
            return lx.ImageValue(tensors["image"])
        if kind == "mask":
            return lx.MaskValue(tensors["mask"])
        if kind == "latent":
            index = meta.get("batch_index")
            if index is not None and not (isinstance(index, list) and all(isinstance(i, int) for i in index)):
                raise lx.UserError("latent batch_index must be a list of integers")
            return lx.LatentValue(samples=tensors["samples"], arch=str(meta["arch"]), noise_mask=tensors.get("noise_mask"), batch_index=index)
        if kind == "conditioning":
            return _conditioning_in(tensors, meta)
        if kind == "opaque":
            return opaque_registry.from_bundle(str(meta["kind"]), tensors, meta.get("bundle") or {})
        if kind == "tensor":
            return tensors["tensor"]
    except KeyError as e:
        raise lx.UserError(f"the {kind} bundle lacks {e.args[0]!r}") from None
    raise lx.UserError(f"unknown bundle value {kind!r}")


def _conditioning_in(tensors: dict[str, Any], meta: dict[str, Any]) -> lx.ConditioningValue:
    entries = []
    for i, e in enumerate(meta["entries"]):
        extras = dict(e.get("extras") or {})
        for k in e.get("tensor_extras", []):
            extras[k] = tensors[f"{i}.x.{k}"]
        entries.append(lx.CondEntry(cross_attn=tensors[f"{i}.cross_attn"], pooled=tensors[f"{i}.pooled"] if e.get("pooled") else None, extras=extras))
    return lx.ConditioningValue(arch=str(meta["arch"]), entries=entries)
