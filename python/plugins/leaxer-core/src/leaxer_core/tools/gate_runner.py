"""Shared plumbing of the sampling gate: run the sampling nodes on the in-process host, save images,
grids and preview strips, compare latents."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import leaxer as lx
import torch
from PIL import Image

from leaxer_core.tools.node_harness import NodeHost, NodeRun
from leaxer_core.tools.parity.images import grid, rms, tensor_hash

PLUGIN_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class Sampled:
    latent: torch.Tensor  # model-space latent on the device
    hash: str
    run: NodeRun
    image: Image.Image | None = None


def same(a: str, b: str) -> str:
    return "identical" if a == b else "DIFFERENT"


class GateRun:
    def __init__(self, out: Path):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.host = NodeHost(PLUGIN_ROOT)

    def save(self, image: Image.Image, name: str, side: int | None = None) -> None:
        if side:
            image = image.copy()
            image.thumbnail((side, side))
        image.save(self.out / f"{name}.png")

    def node(self, node_id: str, models: Any, positive: lx.ConditioningValue | None, latent: lx.LatentValue, *,
             negative: lx.ConditioningValue | None = None, previews: bool = False, model: lx.ModelHandle | None = None,
             **params: Any) -> Sampled:
        """Run Sampler or SamplerAdvanced; `model` overrides the models' own handle (e.g. after SetFlowShift)."""
        handle = model or models.handle
        inputs: dict[str, Any] = {
            "model": (handle, f"Model<{handle.arch}>"),
            "positive": (positive, f"Conditioning<{positive.arch}>"),
            "latent": (latent, f"Latent<{latent.arch}>"),
            **params,
        }
        if negative is not None:
            inputs["negative"] = (negative, f"Conditioning<{negative.arch}>")
        run = self.host.run(node_id, inputs, previews=previews, preview_ms=0)
        out = run.outputs["latent"].samples
        return Sampled(out, tensor_hash(out), run)

    def decoded(self, models: Any, s: Sampled) -> Sampled:
        s.image = models.decode(s.latent)
        return s

    def strip(self, s: Sampled, name: str, *, frames: int = 8) -> None:
        """Preview frames (evenly picked) next to the final decode."""
        shots = [Image.frombytes("RGB", (w, h), rgb) for w, h, rgb in s.run.previews]
        picks = sorted({round(i * (len(shots) - 1) / max(frames - 1, 1)) for i in range(frames)}) if shots else []
        cells = [shots[i] for i in picks] + [s.image]
        labels = [f"preview {i + 1}/{len(shots)}" for i in picks] + ["final (VAE)"]
        grid([cells], [name], labels, cell=256, label_width=160).save(self.out / f"previews-{name}.png")
        print(f"  previews {name}: {len(shots)} frames of {shots[0].size if shots else None} for "
              f"{len(s.run.progress)} progress reports; strip previews-{name}.png")

    @staticmethod
    def diff(a: torch.Tensor, b: torch.Tensor) -> str:
        return f"RMS {rms(a.cpu(), b.cpu()):.5f}"
