"""Reading the state dict of a published weights file, whatever its container: safetensors, or a torch pickle read weights-only
(`loading.pickled`)."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_core.loading.pickled import load_pickled, unreadable

_WRAPPERS = ("params_ema", "params", "state_dict", "model", "net_g", "g_ema")


def read_state_dict(path: str | Path, *, prefixes: Iterable[str] | None = None) -> dict[str, torch.Tensor]:
    """The state dict of a safetensors or torch (pickle) file, on the CPU. The dict that training code wraps the weights in
    (`params_ema`, `state_dict`, ...) and the `module.` of a parallel run are taken off. `prefixes`: only the tensors whose name
    starts with one of them. A file that is damaged, or holds more than weights, raises `graft.ModelLoadError`."""
    path = Path(path)
    wanted = None if prefixes is None else tuple(prefixes)
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        try:
            raw: Any = load_file(str(path))
        except Exception as exc:  # noqa: BLE001 - safetensors raises its own error types
            raise unreadable(path.name, exc) from exc
    else:
        raw = load_pickled(path)
    for key in _WRAPPERS:
        if isinstance(raw, dict) and isinstance(raw.get(key), dict):
            raw = raw[key]
            break
    if not isinstance(raw, dict) or not raw or not all(isinstance(v, torch.Tensor) for v in raw.values()):
        raise g.ModelLoadError(f"{path.name} does not hold a plain state dict of tensors")
    state = {k.removeprefix("module."): v for k, v in raw.items()}
    return state if wanted is None else {k: v for k, v in state.items() if k.startswith(wanted)}


def file_sha256(path: str | Path) -> str:
    """The SHA-256 of a file's content, as lower-case hex."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
