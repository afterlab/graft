"""Loading Demucs checkpoints without trusting pickle.

A released `.th` file is a torch pickle holding {"klass", "args", "kwargs", "state"}. `klass` is a reference to the upstream class, so
the usual `torch.load` would import the upstream `demucs` package. Here the unpickler resolves only an allow list: the three
upstream class paths map to the vendored classes, everything else a checkpoint legitimately holds (torch tensors, ordered dicts,
fractions) is allowed, and any other global is refused."""

from __future__ import annotations

import functools
import inspect
import pickle
import types
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path

import torch


def capture_init(init):
    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        self._init_args_kwargs = (args, kwargs)
        init(self, *args, **kwargs)

    return __init__


class UnsafeCheckpoint(Exception):
    pass


def _classes() -> dict[tuple[str, str], object]:
    from .htdemucs import HTDemucs

    return {("demucs.htdemucs", "HTDemucs"): HTDemucs}


_PLAIN = {
    ("collections", "OrderedDict"): OrderedDict,
    ("fractions", "Fraction"): Fraction,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("torch._utils", "_rebuild_parameter"): torch._utils._rebuild_parameter,
    ("torch", "Size"): torch.Size,
    ("torch", "FloatStorage"): torch.FloatStorage,
    ("torch", "HalfStorage"): torch.HalfStorage,
    ("torch", "BFloat16Storage"): torch.BFloat16Storage,
    ("torch", "LongStorage"): torch.LongStorage,
}


def _numpy() -> dict[tuple[str, str], object]:
    """NumPy scalars and their dtypes, which the released htdemucs and htdemucs_ft files hold in their arguments (a value
    rebuilt from its bytes; nothing is called but the scalar constructor)."""
    import numpy as np

    scalar = np.core.multiarray.scalar if hasattr(np, "core") else np._core.multiarray.scalar
    return {("numpy.core.multiarray", "scalar"): scalar, ("numpy._core.multiarray", "scalar"): scalar, ("numpy", "dtype"): np.dtype}


def _latin1(text: str, encoding: str = "latin1") -> bytes:
    """Protocol 2 pickles store bytes (a NumPy scalar's value) as `_codecs.encode(text, "latin1")`: only that encoding."""
    if encoding not in ("latin1", "latin-1"):
        raise UnsafeCheckpoint(f"the checkpoint asks for _codecs.encode with {encoding!r}")
    return text.encode("latin1")


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        key = (module, name)
        if key in _PLAIN:
            return _PLAIN[key]
        if key == ("_codecs", "encode"):
            return _latin1
        if module.startswith("numpy") and key in _numpy():
            return _numpy()[key]
        classes = _classes()
        if key in classes:
            return classes[key]
        raise UnsafeCheckpoint(f"the checkpoint refers to {module}.{name}, which is not an allowed global")


_safe_pickle = types.ModuleType("graft_stems_safe_pickle")
_safe_pickle.Unpickler = _Unpickler
_safe_pickle.load = lambda f, **kw: _Unpickler(f, **kw).load()
_safe_pickle.__dict__.update({k: getattr(pickle, k) for k in ("UnpicklingError", "HIGHEST_PROTOCOL", "DEFAULT_PROTOCOL")})


def load_package(path: str | Path) -> dict:
    """The package dict of a released checkpoint, read through the allow list."""
    return torch.load(str(path), map_location="cpu", pickle_module=_safe_pickle, weights_only=False)


def build_model(package: dict):
    """The vendored model for a package, with its weights loaded (parameters ignored by the class are dropped)."""
    klass, args, kwargs = package["klass"], package["args"], dict(package["kwargs"])
    params = inspect.signature(klass).parameters
    kwargs = {k: v for k, v in kwargs.items() if k in params}
    model = klass(*args, **kwargs)
    state = package["state"]
    if state.get("__quantized"):
        raise ValueError("quantised (diffq) checkpoints are not supported")
    model.load_state_dict(state)
    return model.eval()
