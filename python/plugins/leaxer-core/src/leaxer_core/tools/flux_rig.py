"""Shared plumbing of the FLUX node gate: the FLUX graph (LoadDiffusionModel, LoadFluxTextEncoders, TextEncodeFlux,
EmptyLatent, Sampler, LoadVAE, VAEDecode) run node by node on the in-process host, with the compiler's
`auto` resolution of the T5 length applied from the manifest and per-stage peak VRAM."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import leaxer as lx
import torch
from PIL import Image

from leaxer_core.loading.memory import release_pinned_memory
from leaxer_core.tools.gate_runner import PLUGIN_ROOT
from leaxer_core.tools.node_harness import NodeHost, NodeRun
from leaxer_core.tools.nodes_gate import model_file, pil

GiB = 2**30
SEED = 42


def gib(n: float) -> float:
    return n / GiB


def free_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    release_pinned_memory()


@dataclass
class Files:
    clip_l: Path
    t5: Path
    t5_fp8: Path
    ae: Path
    dev: Path
    schnell: Path
    gguf: Path


@dataclass
class Stage:
    name: str
    seconds: float
    peak_gib: float


@dataclass
class Result:
    latent: lx.LatentValue | None = None
    image: Image.Image | None = None
    stages: list[Stage] = field(default_factory=list)
    error: str | None = None
    logs: list[str] = field(default_factory=list)

    @property
    def peak_gib(self) -> float:
        return max((s.peak_gib for s in self.stages), default=0.0)


class Rig:
    def __init__(self) -> None:
        self.host = NodeHost(PLUGIN_ROOT)
        self.length_defaults = next(p["arch_defaults"] for p in self.host.nodes["TextEncodeFlux"].spec["inputs"] if p["name"] == "max_length")

    # -- node calls ---------------------------------------------------------------------------
    def run(self, node: str, inputs: dict[str, Any], stages: list[Stage] | None = None, label: str | None = None) -> NodeRun:
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        out = self.host.run(node, inputs)
        if stages is not None:
            peak = max(out.peak_vram_bytes or 0, torch.cuda.max_memory_allocated())
            stages.append(Stage(label or node, time.perf_counter() - start, gib(peak)))
        return out

    def resolved_length(self, model: lx.ModelHandle) -> str:
        """What the compiler writes for `max_length = auto`: the arch's default, else its family's."""
        table = self.length_defaults
        return str(table.get(model.arch, table.get(model.arch.split(".")[0])))

    def load_model(self, path: Path, *, stages=None, **kw: Any) -> lx.ModelHandle:
        inputs = {"file": model_file(str(path), "diffusion_model"), **kw}
        return self.run("LoadDiffusionModel", inputs, stages, "load transformer").outputs["model"]

    def load_encoders(self, files: Files, *, fp8: bool = False, stages=None, **kw: Any) -> lx.ModelHandle:
        inputs = {"clip_l": model_file(str(files.clip_l), "text_encoder"), "t5": model_file(str(files.t5_fp8 if fp8 else files.t5), "text_encoder"), **kw}
        return self.run("LoadFluxTextEncoders", inputs, stages, "load encoders").outputs["clip"]

    def load_ae(self, files: Files) -> lx.ModelHandle:
        return self.run("LoadVAE", {"vae": model_file(str(files.ae), "vae")}).outputs["vae"]

    def encode(self, clip: lx.ModelHandle, model: lx.ModelHandle, prompt: str, *, stages=None, guidance: float = 3.5, **kw: Any) -> NodeRun:
        inputs = {"clip": (clip, "Clip<flux1>"), "clip_text": prompt, "guidance": guidance, "max_length": self.resolved_length(model), **kw}
        return self.run("TextEncodeFlux", inputs, stages, "encode")

    def empty(self, width: int, height: int, **kw: Any) -> lx.LatentValue:
        return self.host.run("EmptyLatent", {"arch": "flux1", "preset": "custom", "width": width, "height": height, **kw}).outputs["latent"]

    def sample(self, model, positive, latent, *, steps: int, stages=None, cfg: float = 1.0, denoise: float = 1.0, seed: int = SEED,
               sampler: str = "euler", scheduler: str = "simple") -> NodeRun:
        inputs = {"model": (model, f"Model<{model.arch}>"), "positive": (positive, "Conditioning<flux1>"), "latent": (latent, "Latent<flux1>"),
                  "seed": seed, "steps": steps, "cfg": cfg, "sampler": sampler, "scheduler": scheduler, "denoise": denoise}
        return self.run("Sampler", inputs, stages, f"sample {steps} steps")

    def decode(self, vae, latent, stages=None) -> Image.Image:
        out = self.run("VAEDecode", {"vae": (vae, "Vae<flux1>"), "latent": (latent, "Latent<flux1>")}, stages, "decode")
        return pil(out.outputs["image"])

    def vae_encode(self, vae, image: Image.Image) -> lx.LatentValue:
        import numpy as np

        tensor = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)[None]
        out = self.host.run("VAEEncode", {"vae": (vae, "Vae<flux1>"), "image": (lx.ImageValue(tensor=tensor), "Image")})
        return out.outputs["latent"]

    # -- housekeeping -------------------------------------------------------------------------
    def forget(self, *handles: lx.ModelHandle) -> None:
        for h in handles:
            self.host.models.unload(h.key)
        self.host.release()
        free_cuda()

    def resident_gib(self, handle: lx.ModelHandle) -> float:
        """VRAM held by one model once it sits on the accelerator (allocated bytes before / after the move)."""
        free_cuda()
        before = torch.cuda.memory_allocated()
        self.host.models.offload(handle.key, "gpu")
        torch.cuda.synchronize()
        held = gib(torch.cuda.memory_allocated() - before)
        self.host.models.offload(handle.key, "cpu")
        free_cuda()
        return held
