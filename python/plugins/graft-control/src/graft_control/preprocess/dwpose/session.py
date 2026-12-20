"""The ONNX annotators' model-manager entries (`graft_core.components.onnx`): pose and face models run on the CPU or, when
onnxruntime has its CUDA provider, on the GPU, where the manager counts them and takes them off for a model that needs the
room."""

from __future__ import annotations

import graft as g

from graft_core.packs import WHOLE, use_device  # noqa: F401  (the annotators take it from here)
from graft_core.toolkit import onnx
from graft_core.toolkit.onnx import OnnxModel

from graft_control.preprocess import common as c


def provider_for(choice: str) -> str:
    """The provider of a `device` choice (`graft_core.toolkit.onnx.provider_for`)."""
    try:
        return onnx.provider_for(choice)
    except ValueError as err:
        raise g.UserError(str(err)) from err


def entry(ctx: g.Context, ref: g.ModelFileRef, tag: str, provider: str, residency: str = "auto"):
    """The entry of an ONNX file on `provider`; use it inside `ctx.models.use(..., device=use_device(provider))`."""
    try:
        size = onnx.nbytes(c.annotator_path(ctx, ref))
    except ValueError as err:
        raise g.UserError(str(err)) from err
    return c.manager_entry(ctx, ref, tag, lambda p: OnnxModel(p, provider), extra=provider, residency=residency, bytes_hint=size, offload=WHOLE)
