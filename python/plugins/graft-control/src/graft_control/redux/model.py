"""The Redux image projection (black-forest-labs FLUX.1-Redux-dev, Apache-2.0 code; diffusers `ReduxImageEncoder`):
`down(silu(up(x)))` from SigLIP's 1152-wide tokens to FLUX.1's 4096-wide text tokens through a 12288-wide hidden layer."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_control.loaders.controlnet import file_hash, manager_key
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.state_dict import open_state_dict, read_header

LOADER = "graft_control.redux"
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
TEXT_WIDTH = 4096  # FLUX.1's T5 width

g.model_rule("style_model", arch="flux1", subtype="redux", description="FLUX.1 Redux (SigLIP tokens to text tokens)",
             tensors=[{"name": "redux_up.weight"}, {"name": "redux_down.weight"}])


class ReduxImageEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.redux_up = nn.Linear(in_dim, hidden)
        self.redux_down = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.redux_down(nn.functional.silu(self.redux_up(x)))


def _shape(shapes: Mapping[str, Any], key: str) -> tuple[int, ...] | None:
    s = shapes.get(key)
    return None if s is None else tuple(getattr(s, "shape", s))


def detect_redux(shapes: Mapping[str, Any]) -> bool:
    return all(_shape(shapes, k) is not None for k in ("redux_up.weight", "redux_down.weight"))


def redux_descriptor(path: str | Path, *, sha256: str | None = None, dtype: str = "bf16", name: str | None = None) -> dict[str, Any]:
    """The descriptor of a Redux file (header only)."""
    path = Path(path)
    if dtype not in DTYPES:
        raise g.UserError(f"dtype must be one of {list(DTYPES)}, got {dtype!r}")
    header, _ = read_header(path)
    if not detect_redux(header):
        raise g.UserError(f"{path.name} is not a FLUX.1 Redux style model (redux_up / redux_down tensors)")
    hidden, in_dim = _shape(header, "redux_up.weight")
    out_dim = _shape(header, "redux_down.weight")[0]
    if out_dim != TEXT_WIDTH:
        raise g.UserError(f"{path.name} projects to {out_dim} wide tokens; FLUX.1 takes {TEXT_WIDTH}")
    identity = file_hash(path, sha256)
    return {"loader": LOADER, "key": manager_key(identity, dtype, LOADER), "arch": "flux1", "name": name or path.stem, "path": str(path),
            "file": {"sha256": identity, "path": str(path)}, "dtype": dtype, "subtype": "redux", "in_dim": in_dim, "hidden": hidden,
            "out_dim": out_dim, "bytes": (in_dim * hidden + hidden * out_dim) * DTYPES[dtype].itemsize}


@g.model_loader(LOADER)
def load_redux(descriptor: dict[str, Any]) -> nn.Module:
    module = empty_module(lambda: ReduxImageEncoder(descriptor["in_dim"], descriptor["hidden"], descriptor["out_dim"]))
    try:
        assign_weights(module, dict(open_state_dict(descriptor["path"]).items()), device="cpu", dtype=DTYPES[descriptor["dtype"]])
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'Redux')}: {err}") from err
    return module.eval().requires_grad_(False)
