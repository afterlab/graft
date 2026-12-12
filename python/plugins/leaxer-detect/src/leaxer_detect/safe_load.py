"""Reading detector and SAM checkpoints without running code from the file.

A torch checkpoint is a pickle. Plain state dicts load with `weights_only=True`. Ultralytics detector files pickle
whole network objects, which that mode refuses; here they load through a restricted unpickler that only builds the
network classes a YOLO file needs (an explicit list of ultralytics blocks plus the torch.nn layers) and nothing
that calls arbitrary code. A file that needs more is refused unless the host reports an approval for exactly that
file (`load_unsafe_model`), in which case the ordinary full unpickler is used and the log says so.
"""

from __future__ import annotations

import importlib
import pickle
import types
from pathlib import Path
from typing import Any

import leaxer as lx
import torch

ULTRALYTICS_BLOCKS = {
    "ultralytics.nn.modules.block": {"Bottleneck", "C2f", "C2fAttn", "C3", "C3k", "C3k2", "C2PSA", "PSABlock", "Attention", "DFL", "Proto",
                                     "SPP", "SPPF", "C1", "C2", "C3x", "ADown", "SCDown", "C2fCIB", "CIB", "RepVGGDW", "A2C2f", "Residual"},
    "ultralytics.nn.modules.conv": {"Conv", "DWConv", "Concat", "ConvTranspose", "Focus", "GhostConv", "DWConvTranspose2d", "ChannelAttention",
                                    "SpatialAttention", "CBAM", "Index"},
    "ultralytics.nn.modules.head": {"Detect", "Segment", "Pose", "OBB", "Classify", "Segment26", "Pose26", "OBB26"},
    "ultralytics.nn.tasks": {"DetectionModel", "SegmentationModel", "PoseModel", "OBBModel", "ClassificationModel"},
}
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


def _allowed_getattr(obj: Any, name: str) -> Any:
    """Old ultralytics files call getattr(Class, "forward") for a head; nothing else is allowed."""
    if name != "forward" or not isinstance(obj, type) or obj.__module__ not in ULTRALYTICS_BLOCKS:
        raise UnsafeCheckpoint(f"getattr({getattr(obj, '__name__', obj)!r}, {name!r})")
    return getattr(obj, name)


class _Restricted(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "__builtin__":
            module = "builtins"
        if module == "builtins" and name == "getattr":
            return _allowed_getattr
        if name in ULTRALYTICS_BLOCKS.get(module, ()) or name in TORCH_PLAIN.get(module, ()):
            return super().find_class(module, name)
        if module == "torch" and (name.endswith("Storage") or isinstance(getattr(torch, name, None), torch.dtype)):
            return super().find_class(module, name)
        if module.startswith("torch.nn.modules."):
            obj = getattr(importlib.import_module(module), name, None)
            if isinstance(obj, type) and issubclass(obj, torch.nn.Module) and obj.__module__.startswith("torch.nn.modules."):
                return obj
        raise UnsafeCheckpoint(f"{module}.{name}")


def _restricted_load(f: Any, **kw: Any) -> Any:
    return _Restricted(f, **kw).load()


# torch.load takes a module-like object for custom unpickling.
_PICKLE = types.ModuleType("leaxer_detect_restricted_pickle")
_PICKLE.__dict__.update(Unpickler=_Restricted, load=_restricted_load, UnpicklingError=pickle.UnpicklingError, Pickler=pickle.Pickler,
                        dump=pickle.dump, dumps=pickle.dumps, loads=pickle.loads)


def approved(ctx: lx.Context, ref: lx.ModelFileRef) -> bool:
    """Whether the host reported a `load_unsafe_model` approval for this file (by sha256 or file name)."""
    grants = getattr(ctx, "approved_models", None) or ()
    return bool(ref.sha256 and ref.sha256 in grants) or ref.name in grants


def load_checkpoint(ctx: lx.Context, ref: lx.ModelFileRef, path: Path) -> Any:
    """Weights only when the file allows it, else the restricted unpickler, else (approved files only) the full one."""
    name = ref.name or path.name
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - torch raises several types for a refused pickle
        pass
    try:
        return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_PICKLE)
    except UnsafeCheckpoint as exc:
        refusal = exc.what
    except Exception as exc:  # noqa: BLE001
        raise lx.ModelLoadError(f"{name} cannot be read ({type(exc).__name__}: {str(exc)[:160]})") from exc
    if approved(ctx, ref):
        ctx.log.warning("%s needs more than plain weights (%s); loading it in full because load_unsafe_model was approved for it", name, refusal)
        return torch.load(path, map_location="cpu", weights_only=False)
    raise lx.ModelLoadError(f"{name} needs {refusal} to load, which is more than plain weights. Loading it runs code from the file, "
                            "so it needs the load_unsafe_model approval (approve it in the app and tick remember, or "
                            "run with --approve load_unsafe_model=<sha256>)")

