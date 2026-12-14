"""Pixal3D checkpoints: stage and config from the header, descriptors and the model loader.

Two layouts: the release's one file per stage (`ckpts/ss_flow_img_dit_1_3B_64_bf16`, `slat_flow_img2shape_dit_1_3B_{512,1024}_bf16`,
`slat_flow_imgshape2tex_dit_1_3B_1024_bf16`, their `_mv` multi-view twins; stored as float32), and the repackaged single file
with all four stages under `model.structure_model.`, `model.img2shape_512.`, `model.img2shape.` (1024) and
`model.shape2txt.` (texture, 1024), stored as bf16. Widths, depths and heads come from the shapes (the TRELLIS.2 rules on the
cross-attention renamed), the projected width from `proj_linear`; a sibling `.json` is read for the grid size and must agree.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn as nn

from graft_3d.pixal3d.flow import build
from graft_3d.trellis2 import loaders as t2
from graft_3d.trellis2.flow import FlowConfig
from graft_core.family.descriptor import file_identity
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.state_dict import open_state_dict, read_header

LOADER = "graft_3d.pixal3d"
ARCH = "pixal3d"
STAGES = ("ss_flow", "shape_512", "shape_1024", "tex_1024")
COMBINED = {"model.structure_model.": "ss_flow", "model.img2shape_512.": "shape_512", "model.img2shape.": "shape_1024",
            "model.shape2txt.": "tex_1024"}
DTYPES = t2.DTYPES
_IGNORED = ("rope_phases",)  # a buffer the release saves with the sparse-structure flow; recomputed here
_PROJ = "blocks.0.cross_attn.proj_linear.weight"


def combined_stages(header: dict[str, Any]) -> dict[str, str]:
    """Stage -> key prefix of the stages in a repackaged single file (empty for a one-stage file)."""
    return {stage: prefix for prefix, stage in COMBINED.items() if prefix + _PROJ in header}


def is_pixal3d(header: dict[str, Any]) -> bool:
    return _PROJ in header or bool(combined_stages(header))


def _renamed(shapes: dict[str, Any]) -> dict[str, Any]:
    """The TRELLIS.2 names of a Pixal3D header (cross-attention unwrapped, the projections and saved buffers dropped)."""
    return {k.replace("cross_attn.cross_attn_block.", "cross_attn."): v for k, v in shapes.items()
            if ".proj_linear." not in k and k not in _IGNORED}


def _sibling(path: Path) -> dict[str, Any]:
    cfg = Path(path).with_suffix(".json")
    try:
        return dict(json.loads(cfg.read_text(encoding="utf-8")).get("args", {})) if cfg.is_file() else {}
    except (OSError, ValueError):
        return {}


def _stage_of_file(base: str, name: str, sibling: dict[str, Any]) -> str:
    if base == "ss_flow":
        return "ss_flow"
    res = sibling.get("resolution")
    hi = int(res) >= 64 if res is not None else "_512" not in name
    if base == "tex_flow":
        if not hi:
            raise g.Unsupported(f"{name}: a 512 Pixal3D texture flow is not part of the release; only the 1024 one is supported")
        return "tex_1024"
    return "shape_1024" if hi else "shape_512"


def describe(path: Path, *, ref: g.ModelFileRef | None = None, stage: str = "auto", dtype: str = "auto") -> dict[str, Any]:
    """The descriptor of one Pixal3D stage (header only; nothing is loaded)."""
    path = Path(path)
    header, _ = read_header(path)
    combined = combined_stages(header)
    if combined:
        if stage == "auto":
            raise g.UserError(f"{path.name} holds every Pixal3D stage ({', '.join(combined)}); choose the stage to load")
        if stage not in combined:
            raise g.UserError(f"{path.name} has no {stage} stage (it has {', '.join(combined)})")
        prefix, sibling = combined[stage], {}
    elif _PROJ in header:
        prefix, sibling = "", _sibling(path)
    else:
        raise g.ModelLoadError(f"{path.name} is not a Pixal3D checkpoint (no projection layers)")
    shapes = {k[len(prefix):]: v for k, v in header.items() if k.startswith(prefix)}
    if any(k.endswith((".comfy_quant", ".weight_scale")) for k in shapes):
        raise g.Unsupported(f"{path.name} is a scaled int8 (convrot) checkpoint, which Graft does not load yet; use the bf16 file")
    base = t2.stage_of(_renamed(shapes))
    if base not in ("ss_flow", "shape_flow", "tex_flow"):
        raise g.ModelLoadError(f"{path.name}: the {stage} weights are not a Pixal3D flow")
    found = stage if combined else _stage_of_file(base, path.name, sibling)
    if stage not in ("auto", found):
        raise g.UserError(f"{path.name} is the Pixal3D {found} stage, not {stage}")
    if dtype == "auto":
        dtype = "bf16" if torch.cuda.is_available() else "fp32"  # the release computes the blocks in bf16
    if dtype not in DTYPES:
        raise g.UserError(f"dtype must be auto or one of {list(DTYPES)}, got {dtype!r}")
    flow = t2.flow_config(_renamed(shapes), base, sibling if base == "ss_flow" else {})
    proj_in = int(getattr(shapes[_PROJ], "shape", shapes[_PROJ])[1])
    identity = file_identity(ref, path) if ref is not None else str(path)
    nbytes = sum(torch.Size(t.shape).numel() for k, t in shapes.items() if k not in _IGNORED) * DTYPES[dtype].itemsize
    views = "multi" if ("multiview" in path.name or "_mv" in path.name) else "single"
    return {"loader": LOADER, "key": f"{LOADER}:{identity}:{found}:{dtype}", "arch": ARCH, "name": (ref.name if ref else None) or path.name,
            "bytes": nbytes, "path": str(path), "sha256": identity, "dtype": dtype, "stage": found, "prefix": prefix, "views": views,
            "config": {"flow": flow.to_json(), "proj_in": proj_in}}


def network(descriptor: dict[str, Any]) -> nn.Module:
    cfg = descriptor["config"]
    return empty_module(lambda: build(FlowConfig.from_json(cfg["flow"]), int(cfg["proj_in"]), DTYPES[descriptor["dtype"]]))


@g.model_loader(LOADER)
def load_pixal3d(descriptor: dict[str, Any]) -> nn.Module:
    module = network(descriptor)
    dtype = DTYPES[descriptor["dtype"]]
    low = t2.low_precision_keys(module)
    prefix = descriptor.get("prefix", "")
    state = {}
    for k, v in open_state_dict(descriptor["path"], prefixes=[prefix] if prefix else None).items():
        k = k[len(prefix):]
        if k in _IGNORED:
            continue
        state[k] = v.to(dtype if k in low else torch.float32) if v.is_floating_point() else v
    try:
        assign_weights(module, state, device="cpu")
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'Pixal3D')} ({descriptor.get('stage')}): {err}") from err
    return module.eval().requires_grad_(False)
