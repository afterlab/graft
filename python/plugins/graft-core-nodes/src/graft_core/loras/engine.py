"""Patched model use: the one place nodes take a model or clip handle into a forward pass.

A handle's descriptor lists its patches in order (node-catalog.md 4.3):
`{"kind": "lora", "file": {"sha256", "path", "name"}, "strength", "targets": "unet" | "transformer" | "clip",
"apply": "auto" | "side" | "bake"}`. The handle keeps the base `key` (the model manager's entry, so the base weights stay
resident and shared) and gains `patched_key` (base key + patches + strengths) naming the patched weights.
`use_model` materialises the base entry, pins and places it for the call, and brings the live module to exactly
the descriptor's patch set (`apply.sync`): a handle without patches gets the base back.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import graft as g
from torch import nn

from graft_core.components.quant import matmul_bytes
from graft_core.loading.memory import call_workspace, make_room, memory_override, resolve_mode, streamed_when_tight
from graft_core.loras.apply import Patch, sync
from graft_core.loras.files import LoraFileError, read_lora
from graft_core.loras.mapping import MappingReport, Planned
from graft_core.family.registry import find_family
from graft_core.loras.targets import TargetIndex, clip_indexes, family_of, model_index

CLIP_PARTS = ("clip_l", "clip_g", "t5")
MODEL_NAMESPACES = ("model",)
CLIP_NAMESPACES = ("te1", "te2")


def is_clip(descriptor: dict[str, Any]) -> bool:
    return descriptor.get("lora_role") == "clip"


def target_index(handle: g.ModelHandle, *, clip: bool) -> tuple[TargetIndex, tuple, tuple[str, ...]]:
    """The index a handle's patches resolve against, its cache key, and the file namespaces it takes."""
    family = family_of(handle.arch)
    if clip:
        indexes = clip_indexes(handle.arch)
        return TargetIndex(family, indexes), ("clip", handle.arch), tuple(indexes) or CLIP_NAMESPACES
    base = handle.descriptor.get("path")
    if not base:
        raise g.Unsupported(f"{handle.descriptor.get('name', handle.key)}: the model descriptor names no weights file to map LoRA keys on")
    return TargetIndex(family, {"model": model_index(handle.arch, base)}), ("model", handle.arch, str(base)), MODEL_NAMESPACES


def plan(handle: g.ModelHandle, patch: dict[str, Any], *, clip: bool) -> tuple[list[Planned], MappingReport]:
    """Where each adapter of the patch's file lands on the model (`clip`: on its text encoder), and the report of what did not."""
    index, key, namespaces = target_index(handle, clip=clip)
    file = patch["file"]
    try:
        loaded = read_lora(file["path"], file["sha256"])
    except LoraFileError as err:
        raise g.ModelLoadError(str(err)) from err
    return loaded.plan(index, namespaces, key)


def require_ok(report: MappingReport, name: str) -> None:
    """Stop with the report's problems, the file named, unless every key of the file was mapped."""
    if not report.ok:
        raise g.UserError(f"{name}: {report.summary()}\n  " + "\n  ".join(report.problems()))


def components(root: nn.Module, arch: str) -> dict[str, nn.Module]:
    """Component name -> module: the text towers of a clip entry (CLIP-L / CLIP-G / T5 and the family's text slots, the
    attribute names LoadTextEncoder uses), else the diffusion network itself."""
    spec = find_family(arch)
    names = (*CLIP_PARTS, *(s.name for s in (spec.text if spec is not None else ())))
    towers = {n: getattr(root, n) for n in names if isinstance(getattr(root, n, None), nn.Module)}
    if towers:
        return towers
    return {spec.lora_component if spec is not None else "unet": root}


def _patches(handle: g.ModelHandle, clip: bool) -> list[Patch]:
    out = []
    for p in handle.descriptor.get("patches") or []:
        planned, report = plan(handle, p, clip=clip)
        require_ok(report, p["file"].get("name") or p["file"]["sha256"][:12])
        how = p.get("apply", "auto")
        side, bake = how == "side", how == "bake"
        out.append(Patch((p["file"]["sha256"], float(p["strength"]), how), planned, float(p["strength"]), side, bake))
    return out


@contextmanager
def use_model(ctx: g.Context, handle: g.ModelHandle, *, device: Any = None, joined: Sequence[Any] = (), activation: int = 0) -> Iterator[Any]:
    """`ctx.models.use` for one handle, with its patch set applied; yields the manager entry. `joined`: more manager
    entries (sampler extension weights) placed in the same use, so the memory mode plans them with the network.
    `activation`: the bytes a call of the network needs beside them (`call_workspace`), without what native int8 layers add."""
    entry = ctx.models.materialize(handle)
    mode = resolve_mode(ctx, handle.descriptor)
    with memory_override(ctx, mode):
        if activation:
            activation += matmul_bytes(entry.module)
        workspace = call_workspace(ctx, (entry, *joined), activation)
        with streamed_when_tight(ctx, handle.descriptor, mode, workspace):
            make_room(ctx, entry, *joined, device=device, workspace=workspace)
            with ctx.models.use(entry, *joined, device=device, workspace=workspace):
                clip = is_clip(handle.descriptor)
                root = entry.module
                sync(root, components(root, handle.arch), _patches(handle, clip), str(handle.descriptor.get("name") or handle.key),
                     hooks=getattr(entry, "hooks", None), host_copies=ctx.models.host_copies)
                yield entry


def patched_key(base_key: str, patches: list[dict[str, Any]]) -> str:
    body = json.dumps([[p["file"]["sha256"], p["strength"], p.get("apply", "auto")] for p in patches], separators=(",", ":"))
    return f"{base_key}+lora:{hashlib.sha256(body.encode()).hexdigest()[:16]}"


def with_patch(handle: g.ModelHandle, patch: dict[str, Any], *, clip: bool) -> g.ModelHandle:
    """A new handle on the same base entry with `patch` appended (the source handle is not changed)."""
    descriptor = dict(handle.descriptor)
    patches = [*(descriptor.get("patches") or []), patch]
    descriptor.update(patches=patches, patched_key=patched_key(handle.key, patches), lora_role="clip" if clip else "model")
    return g.ModelHandle(descriptor=descriptor, key=handle.key, arch=handle.arch)
