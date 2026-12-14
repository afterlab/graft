"""Shared loading helpers: read a file's tensors under a prefix, assign them to a meta-device module."""

from __future__ import annotations

import json
from typing import Any

import graft as g
import torch
from torch import nn

VAE_PREFIXES = ("first_stage_model.", "vae.", "ae.")


def read_state(path: str, prefix: str | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Every tensor of a safetensors file under `prefix` (prefix removed; None looks for a VAE prefix), and the file's metadata with `config` parsed."""
    from graft_core.loading.state_dict import open_state_dict, read_header

    _, meta = read_header(path)
    state = open_state_dict(path)
    if prefix is None:
        prefix = next((p for p in VAE_PREFIXES if any(k.startswith(p) for k in state)), "")
    state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    return state, parse_meta(meta)


def parse_meta(meta: dict[str, Any]) -> dict[str, Any]:
    out = dict(meta)
    raw = out.get("config")
    if isinstance(raw, str):
        try:
            out["config"] = json.loads(raw)
        except ValueError:
            out["config"] = {}
    elif not isinstance(raw, dict):
        out["config"] = {}
    return out


def assign(module: nn.Module, state: dict[str, torch.Tensor], dtype: torch.dtype, *, name: str, what: str,
           float32: tuple[str, ...] = (), skip: tuple[str, ...] = ()) -> nn.Module:
    """Assign a file's tensors to a module built on the meta device; every key must match. Floating tensors take `dtype`
    (those whose key contains one of `float32` stay float32). Buffers absent from the file (`skip`) are left to the caller."""
    want = module.state_dict()
    missing = sorted(set(want) - set(state) - set(skip))
    unexpected = sorted(set(state) - set(want))
    if missing or unexpected:
        raise g.ModelLoadError(f"{name}: does not match the {what} layout (missing {missing[:3]}, unexpected {unexpected[:3]})")
    out = {}
    for key in want:
        if key not in state:
            continue
        t = state[key]
        if t.is_floating_point():
            t = t.to(torch.float32 if any(n in key for n in float32) else dtype)
        out[key] = t
    module.load_state_dict(out, strict=False, assign=True)
    return module


def block_kind(config: dict[str, Any], *names: str) -> Any:
    cur: Any = config
    for n in names:
        if not isinstance(cur, dict) or n not in cur:
            return None
        cur = cur[n]
    return cur
