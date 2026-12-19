"""Model files that are Python pickles (.pt, .pth, .ckpt, .bin), one policy for every pack: weights only.

A pickle can name any Python function and have it called when it is opened. Graft reads the tensors, plain containers and plain
numbers of such a file and refuses one that holds anything else, with a message that says what it holds and what to do."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import graft as g
import numpy as np
import torch

# Training settings and scores that many published checkpoints keep beside the weights: data, no code.
_SCALAR = np.float64(0).__reduce__()[0]
_PLAIN = [argparse.Namespace, np.dtype, *{type(np.dtype(t)) for t in (np.float64, np.float32, np.int64, np.int32, np.bool_)},
          (_SCALAR, "numpy.core.multiarray.scalar"), (_SCALAR, "numpy._core.multiarray.scalar")]
_NAMED = re.compile(r"GLOBAL ([\w.]+)")


def refused(name: str, holds: str) -> g.ModelLoadError:
    """The error for a file that holds more than weights."""
    return g.ModelLoadError(f"{name} holds more than weights ({holds}). Opening it could run code on this computer, so Graft does not load it: "
                            "use a .safetensors version of the model, or a file that holds only its weights (a state dict)")


def unreadable(name: str, exc: Exception) -> g.ModelLoadError:
    """The error for a file that torch cannot read (damaged, or not a torch file), with the reason in short."""
    why = str(exc).rpartition("WeightsUnpickler error: ")[2]
    if why.startswith("Weights only load failed"):  # torch's advice to switch the check off
        why = "it is not a file of weights"
    return g.ModelLoadError(f"{name} cannot be read ({type(exc).__name__}: {why[:160].strip()})")


def load_pickled(path: str | Path, name: str = "", *, mmap: bool = False) -> Any:
    """What a torch file holds, read weights-only: no code of the file runs. `mmap` maps the tensors (the old, non-zip format cannot)."""
    path = Path(path)
    name = name or path.name
    try:
        with torch.serialization.safe_globals(_PLAIN):
            if mmap:
                try:
                    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                except RuntimeError:
                    pass
            return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - torch raises several types for a refused or damaged file
        if found := _NAMED.search(str(exc)):
            raise refused(name, found[1]) from exc
        if "TorchScript" in str(exc):
            raise refused(name, "a TorchScript program") from exc
        raise unreadable(name, exc) from exc
