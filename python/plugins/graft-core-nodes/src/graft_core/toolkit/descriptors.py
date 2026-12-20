"""The descriptor of a model component: the plain JSON a loader node returns in its handle and the worker rebuilds the module from."""

from __future__ import annotations

from graft_core.family.descriptor import auto_dtype, component, compute_dtype, derive, file_identity, handle, torch_dtype

__all__ = ["component", "derive", "file_identity", "handle", "torch_dtype"]
PROVISIONAL = ("auto_dtype", "compute_dtype")
