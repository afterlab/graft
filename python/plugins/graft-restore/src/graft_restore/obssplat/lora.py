# SPDX-License-Identifier: Apache-2.0
# Adapted from latrixlabs/obs-splat (Apache-2.0); see SOURCE.md.
"""ObsSplat LoRA adapters (`obssplat_lora` v1), merged into the base weights in FP32 before the model is built, from `obssplat/lora.py`.

An adapter file holds FP32 `<module>.lora_A` / `<module>.lora_B` tensors with `format = "obssplat_lora"`, `format_version = "1"`,
`lora_config` (rank, alpha, ...) and `base_model_config` (the configuration it was trained on) in its metadata. A linear layer's update
is B @ A, a convolution's einsum('or,rihw->oihw', B, A); both scaled by strength · alpha / rank.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

FORMAT = "obssplat_lora"
FORMAT_VERSION = "1"


def read_metadata(path: str | Path) -> dict[str, str]:
    """The adapter's metadata; ValueError with a sentence for any other file."""
    path = Path(path)
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path.name} is not an ObsSplat LoRA file (format {meta.get('format')!r}, an ObsSplat adapter says {FORMAT!r})")
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path.name}: LoRA format version {meta.get('format_version')!r}; this version of Graft reads version {FORMAT_VERSION}")
    if "lora_config" not in meta:
        raise ValueError(f"{path.name}: its metadata has no lora_config (rank and alpha)")
    return meta


def merge(base: dict[str, torch.Tensor], path: str | Path, strength: float, base_config=None) -> dict[str, torch.Tensor]:
    """A new state dict: `base` with the adapter at `path` merged in FP32 (base tensors are not changed). `base_config`: the model's
    `ObsSplatConfig`; an adapter trained on another one is refused."""
    from graft_restore.obssplat.network import ObsSplatConfig

    meta = read_metadata(path)
    name = Path(path).name
    if base_config is not None and "base_model_config" in meta and ObsSplatConfig.from_dict(json.loads(meta["base_model_config"])) != base_config:
        raise ValueError(f"{name} was trained on another ObsSplat configuration than this model's")
    lcfg = json.loads(meta["lora_config"])
    factor = float(strength) * float(lcfg["alpha"]) / float(lcfg["rank"])
    with safe_open(str(path), framework="pt", device="cpu") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    prefixes = sorted(k[:-len(".lora_A")] for k in tensors if k.endswith(".lora_A"))
    if not prefixes:
        raise ValueError(f"{name} holds no .lora_A tensors")
    merged = dict(base)
    for prefix in prefixes:
        a_key, b_key, w_key = f"{prefix}.lora_A", f"{prefix}.lora_B", f"{prefix}.weight"
        if b_key not in tensors:
            raise ValueError(f"{name}: {b_key} is missing beside {a_key}")
        if w_key not in merged:
            raise ValueError(f"{name}: the model has no {w_key} for the adapter's {prefix}")
        a, b = tensors[a_key].float(), tensors[b_key].float()
        weight = merged[w_key]
        if a.ndim == 2 and b.ndim == 2:
            delta = b @ a
        elif a.ndim == 4 and b.ndim == 4:
            delta = torch.einsum("or,rihw->oihw", b.squeeze(-1).squeeze(-1), a)
        else:
            raise ValueError(f"{name}: unsupported LoRA tensor ranks for {prefix}: A {tuple(a.shape)}, B {tuple(b.shape)}")
        if delta.shape != weight.shape:
            raise ValueError(f"{name}: the update of {prefix} is {tuple(delta.shape)}, its weight {tuple(weight.shape)}")
        merged[w_key] = (weight.float() + delta * factor).to(weight.dtype)
    return merged
