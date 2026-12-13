"""Plumbing of the control gates: a task context on the in-process host, the controlled UNet callable and
one sampler run on the core pack's pieces (sigmas, `ctx.noise`, `Guided`, `SAMPLERS`).

The CT1 gate (`gate_sdxl`) deliberately drives its own UNet callable instead of the core sampler's
extension hook (`graft_core.sampling.extensions`, contract section 8; the gates from CT3 on use the hook),
so it can capture single calls' inputs and residuals for the differential against the reference
implementation. It drives the same pieces `graft_core.sampling.run.sample` uses: the core pack's
`UnetAdapter` on a thin wrapper of the UNet that adds the residual kwargs `SdxlControls` computes for
the rows of each call. With no active control the wrapper adds nothing.
"""

from __future__ import annotations

import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import graft as g
import torch
from graft_worker import _protocol as p
from graft_worker.context import TaskContext

from graft_control.controls import models_of
from graft_control.loaders.controlnet import load_controlnet
from graft_control.sdxl_control import SdxlControls
from graft_core.loras.engine import use_model
from graft_core.sampling.guidance import Guided
from graft_core.sampling.model_sampling import SamplingSpec
from graft_core.sampling.models import UnetAdapter
from graft_core.sampling.run import Request, sliced_sigmas
from graft_core.sampling.samplers import SAMPLERS, NoiseSource
from graft_core_dev.tools.node_harness import NodeHost
from graft_core_dev.tools.parity.images import tensor_hash

PLUGIN_ROOT = Path(__file__).resolve().parents[2]


def task_context(host: NodeHost, device: torch.device) -> TaskContext:
    """A worker task context bound to the host's model manager (what the executor hands a node)."""
    scratch = Path(tempfile.mkdtemp(prefix="graft-control-gate-"))
    execute = p.Execute(task=0, job="gate", node_path="gate", node_type="graft.control@1.0/gate", entry="gate", inputs={},
                        want=[], preview=p.PreviewSpec(enabled=False, max_side=256, min_interval_ms=0))
    dirs = p.WorkerDirs(temp=str(scratch / "temp"), cache=str(scratch / "cache"), outputs=str(scratch / "outputs"))
    host.models.begin_task("auto")
    return TaskContext(task=execute, send=lambda _m: None, cancel=threading.Event(), torch=torch, device=device,
                       memory_mode="auto", models=host.models, dirs=dirs, preview_enabled=False)


class _Injecting:
    """Calls the UNet with extra keyword arguments (the residuals of the current call)."""

    def __init__(self, unet: torch.nn.Module):
        self.unet, self.extra = unet, {}

    def parameters(self):
        return self.unet.parameters()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.unet(*args, **kwargs, **self.extra)


class ControlledUnet:
    """`(x_in, t, entries) -> prediction` for `Guided`: the core UNet adapter plus control residuals.
    `capture` = call number whose inputs and residual kwargs are kept (for the residual differential)."""

    def __init__(self, unet: torch.nn.Module, device: torch.device, controls: SdxlControls, capture: int | None = None):
        self._inject = _Injecting(unet)
        self.adapter = UnetAdapter(self._inject, device)
        self.controls, self.capture = controls, capture
        self.sigma: torch.Tensor | None = None
        self.calls, self.with_residuals = 0, 0
        self.captured: dict[str, Any] | None = None

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[g.CondEntry]) -> torch.Tensor:
        extra = self.controls.kwargs(x_in, t, self.sigma, entries)
        self.with_residuals += bool(extra)
        if self.capture is not None and self.calls == self.capture:
            self.captured = {"x_in": x_in.detach().clone(), "t": t.detach().clone(), "sigma": self.sigma.detach().clone(),
                             "entries": entries, "kwargs": extra}
        self.calls += 1
        self._inject.extra = extra
        try:
            return self.adapter(x_in, t, entries)
        finally:
            self._inject.extra = {}


@dataclass
class Rendered:
    latent: torch.Tensor
    hash: str
    step_ms: float  # median over the steps (robust to other GPU users)
    peak_vram: int
    calls: int
    with_residuals: int
    forwards: int
    captured: dict[str, Any] | None = field(default=None, repr=False)


@torch.inference_mode()
def render(ctx: TaskContext, model: g.ModelHandle, positive: g.ConditioningValue, negative: g.ConditioningValue,
           width: int, height: int, req: Request, *, capture: int | None = None) -> Rendered:
    """One text-to-image sampler run with every control on the conditioning entries applied (under
    `torch.inference_mode()`, as the executor runs nodes)."""
    device = torch.device(ctx.device)
    ms = SamplingSpec.of(model.descriptor, model.arch).build(width=width, height=height)
    sigmas = sliced_sigmas(ms, req).to(device)
    shape = (1, 4, height // 8, width // 8)
    noise = ctx.noise(req.seed, shape).to(device, torch.float32)
    x = ms.start(torch.zeros(shape, device=device), noise, sigmas[0], full=True)
    descriptors = models_of([*positive.entries, *negative.entries])
    entries = [ctx.models.get(d["key"], load=lambda d=d: load_controlnet(d), bytes_hint=d["bytes"], label=d["name"], arch="sdxl")
               for d in descriptors]
    stamps: list[float] = []

    def step(_i: int, _x: torch.Tensor, _x0: torch.Tensor) -> None:
        torch.cuda.synchronize(device)
        stamps.append(time.perf_counter())

    with use_model(ctx, model) as unet, ctx.models.use(*entries):
        controls = SdxlControls({d["key"]: e.module for d, e in zip(descriptors, entries)}, ms, device)
        net = ControlledUnet(unet.module, device, controls, capture)
        guided = Guided(net, ms, positive.entries, negative.entries, cfg=req.cfg)

        def denoise(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            net.sigma = sigma
            return guided(x, sigma)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        stamps.append(time.perf_counter())
        out = SAMPLERS[req.sampler](denoise, x, sigmas, noise=NoiseSource(req.seed, x, sigmas), callback=step, space=ms.space)
        peak = torch.cuda.max_memory_allocated(device)
    for d in descriptors:  # each render measures only the ControlNets it uses
        ctx.models.unload(d["key"])
    gaps = sorted(b - a for a, b in zip(stamps, stamps[1:])) or [0.0]
    return Rendered(out.float(), tensor_hash(out), 1000.0 * gaps[len(gaps) // 2], peak, net.calls, net.with_residuals,
                    controls.forwards, net.captured)
