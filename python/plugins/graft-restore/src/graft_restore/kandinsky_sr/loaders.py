"""Kandinsky ImageSR bundle folders: the descriptor from the transformer's header and the folder's config files, and the
model loader. The linears compute in the chosen dtype; the baked tables, norms and the output modulation stay float32."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn as nn

from graft_core.toolkit.descriptors import auto_dtype
from graft_core.toolkit.weights import LoadError, assign_weights, empty_module, open_state_dict, read_header
from graft_restore.kandinsky_sr.config import SRConfig, folder_config, weights_file

LOADER = "graft_restore.kandinsky_sr"
ARCH = "kandinsky_imagesr"
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def variant(cfg: SRConfig) -> str:
    return "2.0 Flash" if cfg.flash else "2.0"


def describe(ref: g.ModelDirRef | str | Path, dtype: str = "auto") -> dict[str, Any]:
    folder = Path(getattr(ref, "path", ref))
    name = getattr(ref, "name", None) or folder.name
    try:
        path = weights_file(folder)
    except FileNotFoundError as err:
        raise g.ModelLoadError(str(err)) from err
    header, _ = read_header(path)
    shapes = {k: tuple(t.shape) for k, t in header.items()}
    try:
        cfg = folder_config(folder, shapes)
    except (KeyError, ValueError) as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    dt = auto_dtype(dtype, DTYPES)
    identity = getattr(ref, "sha256", None) or str(path)
    nbytes = sum(torch.Size(s).numel() for s in shapes.values()) * DTYPES[dt].itemsize
    return {"loader": LOADER, "key": f"{LOADER}:{identity}:{dt}", "arch": ARCH, "name": name, "bytes": nbytes, "path": str(path),
            "sha256": identity, "dtype": dt, "variant": variant(cfg), "config": cfg.to_json()}


def _kept(key: str) -> bool:
    """Tensors that stay float32: the tables, norm scales, the bridge bias and the output modulation."""
    return key.endswith(("_table", "_norm.weight", "bridge_bias")) or key.startswith("out_layer.modulation.")


def load_from(path: str | Path, cfg: SRConfig, dtype: torch.dtype, name: str = "Kandinsky ImageSR") -> nn.Module:
    from graft_restore.kandinsky_sr.network import KandinskySR

    module = empty_module(lambda: KandinskySR(cfg, dtype))
    state = {k: v.to(torch.float32 if _kept(k) else dtype) for k, v in open_state_dict(path).items()}
    try:
        assign_weights(module, state, device="cpu")
    except LoadError as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    return module.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]) -> nn.Module:
    return load_from(descriptor["path"], SRConfig.from_json(descriptor["config"]), DTYPES[descriptor["dtype"]],
                     descriptor.get("name", "Kandinsky ImageSR"))
