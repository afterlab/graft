"""The Loxi-Edit folder (the release's checkpoint layout: `high_noise_model/`, `low_noise_model/` and `replace.npz`) and the
model loader of its two experts.

Each expert is a Wan 2.1 T2V 1.3B network with nothing of its own in the file, so the folder tells the release apart: the two
experts, each a single weights file in its folder (bf16 as released, or any storage the Wan loader reads: fp16, scaled fp8,
comfy_quant formats, GGUF), and the text context `replace.npz` (a numpy archive with one `context` array, read without pickle).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import numpy as np
import torch
from torch import nn

from graft_core.families.wan import inspect as wi
from graft_core.families.wan.loxi.network import LoxiModel
from graft_core.families.wan.network import STORED, float32_regions

ARCH = "loxi_edit"
LOADER = "graft_core.loxi_edit_dit"
EXPERTS = ("high_noise_model", "low_noise_model")
CONTEXT = "replace.npz"
WEIGHTS = ("*.safetensors", "*.gguf")
_COMPUTE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def expert_file(root: Path, expert: str) -> Path:
    found = sorted(p for pattern in WEIGHTS for p in (root / expert).glob(pattern))
    if len(found) != 1:
        what = "no weights file" if not found else f"{len(found)} weights files ({', '.join(p.name for p in found)})"
        raise g.ModelLoadError(f"{root.name}/{expert} has {what}: a Loxi-Edit folder holds one file per expert, as released")
    return found[0]


def check_expert(path: Path, name: str) -> wi.FileInfo:
    """The file's Wan facts; a file that is not a Wan 2.1 text-to-video network (16 channels in and out, no image branch) is refused."""
    try:
        info = wi.inspect(path)
    except (wi.NotWan, ValueError, KeyError) as err:
        raise g.ModelLoadError(f"{name}: {err}") from err
    cfg = info.config
    if cfg.model_type != "t2v" or cfg.in_dim != 16 or cfg.out_dim != 16:
        raise g.ModelLoadError(f"{name}: a Loxi-Edit expert is a Wan 2.1 text-to-video network (16 latent channels in and out), this "
                               f"file is a {cfg.model_type} network with {cfg.in_dim} input channels")
    return info


def read_context(path: Path) -> torch.Tensor:
    """`replace.npz`'s `context` `[1, L, text_dim]` as float32; the archive is read without pickle (an object array is refused)."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            if "context" not in archive.files:
                raise g.ModelLoadError(f"{path.name} has no 'context' array (it has {', '.join(archive.files) or 'none'})")
            value = archive["context"]
    except ValueError as err:  # numpy: "Object arrays cannot be loaded when allow_pickle=False"
        raise g.ModelLoadError(f"{path.name}: {err}; Graft reads the context without pickle") from err
    if value.ndim != 3 or value.shape[0] != 1 or not np.issubdtype(value.dtype, np.floating):
        raise g.ModelLoadError(f"{path.name}: the context is {value.dtype} {tuple(value.shape)}, expected float [1, tokens, width]")
    return torch.from_numpy(np.ascontiguousarray(value)).float()


def _descriptor(path: Path, info: wi.FileInfo, name: str, identity: str, part: str) -> dict[str, Any]:
    return {"loader": LOADER, "key": f"{LOADER}:{identity}:{part}", "arch": ARCH, "name": f"{name} ({part.replace('_', ' ')})",
            "bytes": path.stat().st_size, "path": str(path), "sha256": f"{identity}:{part}", "dtype": info.storage, "storage": info.storage,
            "compute_dtype": "bf16", "expert": part}


def describe(folder: g.ModelDirRef | str | Path) -> dict[str, Any]:
    """The high-noise expert's descriptor, with the low-noise one under `low` and the context's path under `context`."""
    root = Path(getattr(folder, "path", folder))
    name = getattr(folder, "name", None) or root.name
    identity = getattr(folder, "sha256", None) or str(root)
    files = {expert: expert_file(root, expert) for expert in EXPERTS}
    infos = {expert: check_expert(path, f"{name}/{expert}/{path.name}") for expert, path in files.items()}
    high, low = (infos[e].config for e in EXPERTS)
    if high != low:
        raise g.ModelLoadError(f"{name}: the two experts have different sizes ({high.dim} x {high.num_layers} and {low.dim} x {low.num_layers})")
    context = root / CONTEXT
    if not context.is_file():
        raise g.ModelLoadError(f"{name} has no {CONTEXT} (the release's text context, from its code repository)")
    width = read_context(context).shape[-1]
    if width != high.text_dim:
        raise g.ModelLoadError(f"{name}: the context is {width} wide, the experts read {high.text_dim}")
    desc = _descriptor(files[EXPERTS[0]], infos[EXPERTS[0]], name, identity, "high_noise")
    desc["low"] = _descriptor(files[EXPERTS[1]], infos[EXPERTS[1]], name, identity, "low_noise")
    desc["context"] = str(context)
    desc["config"] = {"dim": high.dim, "layers": high.num_layers, "heads": high.num_heads}
    return desc


def build(path: str, *, compute_dtype: torch.dtype = torch.bfloat16, device: str = "cpu") -> nn.Module:
    from graft_core.components.quant import read_quant_state
    from graft_core.families.wan.loaders import convert
    from graft_core.loading.meta import empty_module
    from graft_core.loading.quant import load_quantized

    info = wi.inspect(path)
    model = empty_module(lambda: LoxiModel(info.config))
    state = convert(read_quant_state(path, prefixes=[info.prefix] if info.prefix else None), info)
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, stored=STORED)
    float32_regions(model)
    model.compute_dtype = compute_dtype
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_expert(descriptor: dict[str, Any]) -> nn.Module:
    return build(descriptor["path"], compute_dtype=_COMPUTE.get(str(descriptor.get("compute_dtype", "bf16")), torch.bfloat16))
