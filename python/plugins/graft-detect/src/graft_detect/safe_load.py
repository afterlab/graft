"""Reading detector and SAM checkpoints.

A torch checkpoint is a pickle, and Graft reads pickles weights-only (graft_core.toolkit.weights.load_pickled). Ultralytics detector files pickle
whole network objects, which that mode refuses; they load through a restricted unpickler that builds tensors, plain containers and
network layer classes (torch.nn and ultralytics.nn) and nothing else. A file that needs more is refused.
"""

from __future__ import annotations

import importlib
import pickle
import types
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_core.packs import pickle_refused, pickle_unreadable
from graft_core.toolkit.weights import load_pickled

LAYER_MODULES = ("torch.nn.modules.", "ultralytics.nn.modules", "ultralytics.nn.tasks")
NOT_LAYERS = {"TorchVision"}  # builds a torchvision network by name and downloads its weights
# Training settings in a detector that was not stripped after training: a plain record.
ULTRALYTICS_PLAIN = {"ultralytics.utils": {"IterableSimpleNamespace"}}
TORCH_PLAIN = {
    "collections": {"OrderedDict"},
    "torch": {"Size", "device"},
    "torch._utils": {"_rebuild_tensor_v2", "_rebuild_tensor", "_rebuild_parameter", "_rebuild_parameter_with_state"},
    "torch.nn.parameter": {"Parameter"},
    "builtins": {"set", "frozenset", "slice", "range", "complex"},
}


class UnsafeCheckpoint(Exception):
    """The restricted unpickler met something outside its allowlist; `what` names it."""

    def __init__(self, what: str):
        super().__init__(what)
        self.what = what


def _layer(module: str, name: str) -> type | None:
    """A network layer class of torch or ultralytics; None for anything else."""
    if not module.startswith(LAYER_MODULES) or name in NOT_LAYERS:
        return None
    try:
        obj = getattr(importlib.import_module(module), name, None)
    except ImportError:
        return None
    ok = isinstance(obj, type) and issubclass(obj, torch.nn.Module) and obj.__module__.startswith(LAYER_MODULES)
    return obj if ok else None


def _allowed_getattr(obj: Any, name: str) -> Any:
    """Old ultralytics files call getattr(Class, "forward") for a head; nothing else is allowed."""
    if name != "forward" or not isinstance(obj, type) or not obj.__module__.startswith("ultralytics.nn."):
        raise UnsafeCheckpoint(f"getattr({getattr(obj, '__name__', obj)!r}, {name!r})")
    return getattr(obj, name)


class _Restricted(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "__builtin__":
            module = "builtins"
        if module == "builtins" and name == "getattr":
            return _allowed_getattr
        if name in TORCH_PLAIN.get(module, ()) or name in ULTRALYTICS_PLAIN.get(module, ()):
            return super().find_class(module, name)
        if module == "torch" and (name.endswith("Storage") or isinstance(getattr(torch, name, None), torch.dtype)):
            return super().find_class(module, name)
        if (layer := _layer(module, name)) is not None:
            return layer
        raise UnsafeCheckpoint(f"{module}.{name}")


def _restricted_load(f: Any, **kw: Any) -> Any:
    return _Restricted(f, **kw).load()


# torch.load takes a module-like object for custom unpickling.
_PICKLE = types.ModuleType("graft_detect_restricted_pickle")
_PICKLE.__dict__.update(Unpickler=_Restricted, load=_restricted_load, UnpicklingError=pickle.UnpicklingError, Pickler=pickle.Pickler,
                        dump=pickle.dump, dumps=pickle.dumps, loads=pickle.loads)


def load_checkpoint(ref: g.ModelFileRef, path: Path) -> Any:
    """What a detector or SAM file holds: weights only, or the network of an ultralytics detector."""
    name = ref.name or path.name
    try:
        return load_pickled(path, name)
    except g.ModelLoadError as exc:
        if "TorchScript" in str(exc):  # torch.load would hand it to the TorchScript loader, past the unpickler below
            raise
    try:
        return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_PICKLE)
    except UnsafeCheckpoint as exc:
        raise pickle_refused(name, exc.what) from None
    except Exception as exc:  # noqa: BLE001 - torch raises several types for a damaged file
        raise pickle_unreadable(name, exc) from exc
