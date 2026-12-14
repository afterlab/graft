"""The face restoration networks as model-manager modules: GFPGAN v1.4 and RestoreFormer++ through spandrel (read from the
file's state dict, weights-only). Both work on a 512 x 512 aligned face in -1..1 and return the restored face the same way."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch
from graft_core.image.upscale import file_sha256, read_state_dict

SUPPORTED = ("GFPGAN", "RestoreFormer")


class FaceNet(torch.nn.Module):
    def __init__(self, descriptor: Any, name: str):
        super().__init__()
        self.net = descriptor.model
        self.arch = descriptor.architecture.id
        self.name = name

    @torch.inference_mode()
    def run(self, face: torch.Tensor) -> torch.Tensor:
        """`[1, 3, 512, 512]` in 0..1 (float32, on the module's device) -> the restored face in 0..1."""
        out = self.net(face * 2.0 - 1.0)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return ((out.float() + 1.0) / 2.0).clamp_(0.0, 1.0)


def build(path: Path, name: str) -> FaceNet:
    from spandrel import ModelLoader

    state = read_state_dict(path)
    try:
        descriptor = ModelLoader().load_from_state_dict(state)
    except Exception as exc:  # noqa: BLE001 - spandrel raises its own error types
        raise g.ModelLoadError(f"{name}: not a face restoration architecture spandrel can read ({str(exc)[:160]})") from exc
    arch = descriptor.architecture.id
    if arch not in SUPPORTED:
        raise g.Unsupported(f"{name} is a {arch} network; face restoration supports GFPGAN v1.4 and RestoreFormer++ (CodeFormer comes as a separate plugin)")
    if descriptor.input_channels != 3 or descriptor.output_channels != 3:
        raise g.Unsupported(f"{name} takes {descriptor.input_channels} and returns {descriptor.output_channels} channels; only 3 -> 3 is supported")
    return FaceNet(descriptor.eval(), name)


def entry(ctx: g.Context, ref: g.ModelFileRef, residency: str):
    """The model-manager entry of a face restoration file (built on first use, kept by the manager)."""
    path = Path(ctx.resolve_model(ref))
    name = ref.name or path.name
    sha = ref.sha256 or file_sha256(path)
    return ctx.models.get(f"graft.face_restore:{sha}", load=lambda: build(path, name), label=name, arch="face_restore", residency=residency)
