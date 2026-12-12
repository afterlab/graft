"""ONNX sessions as model-manager entries. ONNX graphs hold no code; onnxruntime runs them on the CPU or, when its
CUDA provider is installed, on the GPU. The module wrapper has no torch parameters, so the manager only tracks it
(an inference session cannot move between devices: the provider is part of the entry's key)."""

from __future__ import annotations

from pathlib import Path

import leaxer as lx
import numpy as np
import torch

CPU, CUDA = "CPUExecutionProvider", "CUDAExecutionProvider"


class OnnxModel(torch.nn.Module):
    def __init__(self, session, provider: str):
        super().__init__()
        self.session, self.provider = session, provider

    def run(self, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        return self.session.run(None, inputs)


def providers() -> list[str]:
    import onnxruntime as ort

    return ort.get_available_providers()


def provider_for(choice: str) -> str:
    """`auto`: CUDA when onnxruntime offers it, else CPU; `gpu` requires it; `cpu` is always available."""
    have = CUDA in providers()
    if choice == "cpu" or (choice == "auto" and not have):
        return CPU
    if not have:
        raise lx.UserError("device is gpu but onnxruntime has no CUDA provider (the CPU build is installed); use auto or cpu")
    return CUDA


def build(path: Path, provider: str) -> OnnxModel:
    import onnxruntime as ort

    if path.suffix.lower() != ".onnx":
        raise lx.UserError(f"{path.name} is not an .onnx file")
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    session = ort.InferenceSession(str(path), sess_options=opts, providers=[provider] if provider == CPU else [provider, CPU])
    return OnnxModel(session, provider)
