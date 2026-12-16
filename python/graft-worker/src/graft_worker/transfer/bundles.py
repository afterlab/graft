"""Resident values <-> tensor bundles (named tensors + JSON metadata). One codec per value class; the
JSON `meta` says which one (`value`), so the receiving side rebuilds the right class. Models are
descriptors and never travel as bytes. Opaque values go through the SDK's registry (no pickle)."""

from __future__ import annotations

import json
from typing import Any

import graft as g
from graft import opaque_registry

FORMAT = 1


def _is_tensor(v: Any) -> bool:
    return hasattr(v, "shape") and hasattr(v, "dtype")


def to_bundle(value: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Named tensors and the JSON metadata that rebuilds `value`."""
    meta: dict[str, Any] = {"format": FORMAT}
    if isinstance(value, g.ImageValue):
        return {"image": value.tensor}, {**meta, "value": "image"}
    if isinstance(value, g.MaskValue):
        return {"mask": value.tensor}, {**meta, "value": "mask"}
    if isinstance(value, g.LatentValue):
        tensors = {"samples": value.samples}
        if value.noise_mask is not None:
            tensors["noise_mask"] = value.noise_mask
        out = {**meta, "value": "latent", "arch": value.arch, "batch_index": value.batch_index}
        if value.parts:  # a joint latent: one tensor per named part, in order
            for name, t in value.parts.items():
                tensors[f"part.{name}"] = t
            out["parts"] = list(value.parts)
        if value.part_masks:  # per-part noise masks of a joint latent
            for name, t in value.part_masks.items():
                tensors[f"part_mask.{name}"] = t
            out["part_masks"] = list(value.part_masks)
        if value.fps is not None:
            out["fps"] = value.fps
        if value.sample_rate is not None:
            out["sample_rate"] = value.sample_rate
        return tensors, out
    if isinstance(value, g.AudioValue):
        return {"waveform": value.waveform}, {**meta, "value": "audio", "sample_rate": value.sample_rate, "labels": value.labels}
    if isinstance(value, g.VideoValue):
        return _video_out(value, meta)
    if isinstance(value, g.ConditioningValue):
        return _conditioning_out(value, meta)
    if isinstance(value, g.ModelHandle):
        raise g.Unsupported("a model is a descriptor: it moves without bytes and is never exported")
    if opaque_registry.kind_of(value):
        b = opaque_registry.to_bundle(value)
        return b.tensors, {**meta, "value": "opaque", "kind": b.kind, "bundle": b.meta}
    if _is_tensor(value):
        return {"tensor": value}, {**meta, "value": "tensor"}
    raise g.Unsupported(f"a {type(value).__name__} cannot be transferred as a tensor bundle")


def _video_out(value: g.VideoValue, meta: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    if value.frames is None:
        raise g.Unsupported("a video that is still a lazy file source cannot be transferred as tensors; read its frames first")
    tensors = {"frames": value.frames}
    out: dict[str, Any] = {**meta, "value": "video", "fps": value.fps, "fps_num": value.fps_num, "fps_den": value.fps_den, "audio": None}
    if value.audio is not None:
        tensors["audio"] = value.audio.waveform
        out["audio"] = {"sample_rate": value.audio.sample_rate, "labels": value.audio.labels}
    return tensors, out


def _int_or_none(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _video_in(tensors: dict[str, Any], meta: dict[str, Any]) -> g.VideoValue:
    audio = None
    if isinstance(meta.get("audio"), dict):
        a = meta["audio"]
        labels = a.get("labels")
        audio = g.AudioValue(waveform=tensors["audio"], sample_rate=int(a["sample_rate"]),
                             labels=[str(s) for s in labels] if isinstance(labels, list) else None)
    return g.VideoValue(frames=tensors["frames"], fps=float(meta["fps"]), audio=audio,
                        fps_num=_int_or_none(meta.get("fps_num")), fps_den=_int_or_none(meta.get("fps_den")))


def _conditioning_out(value: g.ConditioningValue, meta: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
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
            raise g.Unsupported(f"conditioning entry {i} has extras that are neither tensors nor JSON: {err}") from None
        entries.append({"pooled": e.pooled is not None, "tensor_extras": tensor_extras, "extras": plain})
    return tensors, {**meta, "value": "conditioning", "arch": value.arch, "entries": entries}


def from_bundle(tensors: dict[str, Any], meta: Any) -> Any:
    """The value a bundle describes."""
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        raise g.UserError("the bundle has no recognisable metadata")
    kind = meta.get("value")
    try:
        if kind == "image":
            return g.ImageValue(tensors["image"])
        if kind == "mask":
            return g.MaskValue(tensors["mask"])
        if kind == "latent":
            index = meta.get("batch_index")
            if index is not None and not (isinstance(index, list) and all(isinstance(i, int) for i in index)):
                raise g.UserError("latent batch_index must be a list of integers")
            names = meta.get("parts")
            if names is not None and not (isinstance(names, list) and all(isinstance(n, str) for n in names)):
                raise g.UserError("latent parts must be a list of names")
            masked = meta.get("part_masks")
            if masked is not None and not (isinstance(masked, list) and all(isinstance(n, str) for n in masked)):
                raise g.UserError("latent part_masks must be a list of names")
            fps, rate = meta.get("fps"), meta.get("sample_rate")
            return g.LatentValue(samples=tensors["samples"], arch=str(meta["arch"]), noise_mask=tensors.get("noise_mask"), batch_index=index,
                                 parts={n: tensors[f"part.{n}"] for n in names} if names else None,
                                 part_masks={n: tensors[f"part_mask.{n}"] for n in masked} if masked else None,
                                 fps=float(fps) if isinstance(fps, (int, float)) else None, sample_rate=_int_or_none(rate))
        if kind == "audio":
            labels = meta.get("labels")
            return g.AudioValue(waveform=tensors["waveform"], sample_rate=int(meta["sample_rate"]),
                                labels=[str(s) for s in labels] if isinstance(labels, list) else None)
        if kind == "video":
            return _video_in(tensors, meta)
        if kind == "conditioning":
            return _conditioning_in(tensors, meta)
        if kind == "opaque":
            return opaque_registry.from_bundle(str(meta["kind"]), tensors, meta.get("bundle") or {})
        if kind == "tensor":
            return tensors["tensor"]
    except KeyError as e:
        raise g.UserError(f"the {kind} bundle lacks {e.args[0]!r}") from None
    raise g.UserError(f"unknown bundle value {kind!r}")


def _conditioning_in(tensors: dict[str, Any], meta: dict[str, Any]) -> g.ConditioningValue:
    entries = []
    for i, e in enumerate(meta["entries"]):
        extras = dict(e.get("extras") or {})
        for k in e.get("tensor_extras", []):
            extras[k] = tensors[f"{i}.x.{k}"]
        entries.append(g.CondEntry(cross_attn=tensors[f"{i}.cross_attn"], pooled=tensors[f"{i}.pooled"] if e.get("pooled") else None, extras=extras))
    return g.ConditioningValue(arch=str(meta["arch"]), entries=entries)
