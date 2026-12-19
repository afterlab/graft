"""ONNX graphs as models of the model manager."""

from __future__ import annotations

from graft_core.components.onnx import WHOLE, OnnxModel, nbytes, provider_for, use_device

__all__ = ["OnnxModel", "WHOLE", "nbytes", "provider_for", "use_device"]
