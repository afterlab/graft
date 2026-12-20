"""Sigma tools and Detail daemon (X1): nodes that feed the Sampler's `sigmas` input and a model hook that lowers the sigma the
network is told on a schedule curve (sigma_tools: `tools.py`).

Flow families use t in [0, 1] as their sigma, discrete families sigmas; every list is validated (falling, ends at 0 unless it
is the head of a split).
"""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_core.family import descriptor as d
from graft_core.sampling import extensions
from graft_core.sampling.ext.sigmas import tools
from graft_core.sampling.model_sampling import SamplingSpec
from graft_core.sampling.schedulers import SCHEDULERS, make_sigmas
from graft_core.sampling.state import PartState, main_of

HOOK = "detail_daemon"


def _check(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except ValueError as exc:
        raise g.UserError(str(exc)) from exc


def _list(sigmas: torch.Tensor) -> list[float]:
    return [float(v) for v in sigmas.double()]


def _tensor(values: list[float]) -> torch.Tensor:
    return torch.tensor([float(v) for v in values], dtype=torch.float32)


@g.node(
    id="SchedulerSigmas",
    version="1.0",
    title="Scheduler sigmas",
    category="sampling/sigmas",
    keywords=["sigmas", "schedule", "scheduler", "custom sampling", "timesteps"],
    description="The sigma list a Sampler would build for this model, scheduler, step count and denoise, as a list to edit "
                "(split, multiply) and wire into the Sampler's sigmas input. Flow models give t in [0, 1]. Resolution-dependent flow "
                "shifts use the width and height given here.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("scheduler", "String", default="normal", choices=list(SCHEDULERS)),
        In("steps", "Int", default=28, min=1, max=200, widget=g.w.slider()),
        In("denoise", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("width", "Int", default=1024, min=64, max=16384, step=8, advanced=True),
        In("height", "Int", default=1024, min=64, max=16384, step=8, advanced=True),
    ],
    outputs=[Out("sigmas", "List<Float>")],
    device="cpu",
    models=["model"],
)
def scheduler_sigmas(ctx: g.Context, *, model: g.ModelHandle, scheduler: str, steps: int, denoise: float, width: int,
                     height: int) -> dict:
    if denoise <= 0.0:
        raise g.UserError("denoise must be above 0 to build a schedule")
    spec = SamplingSpec.of(model.descriptor, model.arch)
    ms = _check(spec.build, width=width, height=height, steps=steps)
    return {"sigmas": _list(make_sigmas(ms, scheduler, steps, denoise))}


@g.node(
    id="CustomSigmas",
    version="1.0",
    title="Custom sigmas",
    category="sampling/sigmas",
    keywords=["sigmas", "schedule", "custom", "manual"],
    description="A sigma list from text: numbers separated by commas, spaces or new lines, falling and ending in 0 (for a flow "
                "model, t values from 1 down to 0).",
    inputs=[In("text", "String", default="14.6, 6.5, 2.7, 1.0, 0.3, 0.0", multiline=True)],
    outputs=[Out("sigmas", "List<Float>")],
    device="cpu",
)
def custom_sigmas(ctx: g.Context, *, text: str) -> dict:
    return {"sigmas": _list(_check(tools.parse, text))}


@g.node(
    id="SplitSigmas",
    version="1.0",
    title="Split sigmas",
    category="sampling/sigmas",
    keywords=["sigmas", "split", "two stage", "hand off"],
    description="Cut a sigma list at a step: `high` holds the first steps up to and including the split value, `low` the rest "
                "from that value on (both share it), so two samplers can run the two halves.",
    inputs=[In("sigmas", "List<Float>"), In("step", "Int", default=10, min=1, max=1000)],
    outputs=[Out("high", "List<Float>"), Out("low", "List<Float>")],
    device="cpu",
)
def split_sigmas(ctx: g.Context, *, sigmas: list[float], step: int) -> dict:
    high, low = _check(tools.split, _tensor(sigmas), step)
    return {"high": _list(high), "low": _list(low)}


@g.node(
    id="MultiplySigmas",
    version="1.0",
    title="Multiply sigmas",
    category="sampling/sigmas",
    keywords=["sigmas", "scale", "multiply", "noise level"],
    description="Scale every sigma by a factor (the final 0 stays 0): above 1 starts from more noise, below 1 from less.",
    inputs=[In("sigmas", "List<Float>"), In("factor", "Float", default=1.0, min=0.01, max=10.0, step=0.01)],
    outputs=[Out("sigmas", "List<Float>")],
    device="cpu",
)
def multiply_sigmas(ctx: g.Context, *, sigmas: list[float], factor: float) -> dict:
    return {"sigmas": _list(_check(tools.multiply, _tensor(sigmas), factor))}


# The share of sigma a detail_amount of 1 takes off at the curve's peak, per family (arch), else per kind. Measured on
# the X1 batch pairs (SDXL base at CFG 6, 30 dpmpp_2m karras steps; Z-Image Turbo, 9 euler steps, CFG 0, window 0.2-0.8):
# SDXL keeps its composition up to about 0.01 of sigma and grows new objects (snow bushes) from 0.02, Z-Image stays a
# subtle sharpening up to about 0.05 and draws over signs and bags from 0.1. With these factors an amount of 0.1-0.3
# lands inside the subtle range on both (SDXL 0.0035-0.0105, Z-Image 0.015-0.045).
DETAIL_SCALE = {"sdxl": 0.035, "sd15": 0.035, "zimage": 0.15}
DETAIL_SCALE_KIND = {"discrete": 0.035, "flow": 0.15}


def detail_scale(arch: str | None, kind: str | None) -> float:
    """The sigma share an amount of 1 stands for on this family (`DETAIL_SCALE`)."""
    return DETAIL_SCALE.get(arch or "", DETAIL_SCALE_KIND.get(kind or "", DETAIL_SCALE_KIND["discrete"]))


class DetailDaemonHook:
    """Wraps the per-step network call: at a step with adjustment a (the node's curve times the family's
    `detail_scale`) the network is told sigma * (1 - a), with its input scaled and its time recomputed for that sigma,
    and its prediction is read at that sigma too. A step whose adjustment is 0 runs the plain call."""

    def __init__(self, info, params: dict):
        self.ms, self.params = info.ms, params
        self.sigmas = info.sigmas.detach().float().cpu()
        self.scale = detail_scale(getattr(info, "arch", None), getattr(info, "kind", None))
        self.curve: torch.Tensor | None = None
        self.changed = False

    def idle(self) -> str | None:
        return None if self.changed else "its amount is 0 at every step of this run. Make its window wider, or use more steps."

    def _adjustment(self, sigma: torch.Tensor) -> float:
        if self.curve is None:
            self.curve = tools.detail_curve(len(self.sigmas) - 1, **self.params) * self.scale
        index = int((self.sigmas[:-1] - float(main_of(sigma))).abs().argmin())
        return float(self.curve[index])

    def model_call(self, call, x_in, t, sigma, rows, extra):
        adjustment = self._adjustment(sigma)
        if adjustment == 0.0:
            return call(x_in, t, sigma, rows, extra)
        self.changed = True
        new = tools.detailed_sigma(sigma, adjustment)
        c_in = self.ms.c_in(sigma).to(x_in.device, torch.float32)
        ratio = (self.ms.c_in(new).to(c_in) / c_in).to(x_in.dtype)
        t_new = self.ms.model_time(new).to(t.device, t.dtype)
        if t.ndim:
            t_new = torch.full_like(t, float(t_new)) if bool((t == t.flatten()[0]).all()) else t * (t_new / self.ms.model_time(sigma))
        if isinstance(t, PartState):  # a kept part is given clean, at time 0
            t_new = PartState({k: t_new[k] if float(t[k].max()) else t[k] for k in t.keys()})
        pred = call(x_in * ratio, t_new, sigma, rows, extra)
        # the network was told `new`: its x0 is read at that sigma (the sampler reads the prediction at the real one, so it is
        # re-expressed there); reading it at the real sigma instead subtracts the extra (sigma - new) * eps, which over-sharpens
        x = x_in.float() / c_in
        new_d, sigma_d = new.to(x.device, torch.float32), sigma.to(x.device, torch.float32)
        x0 = self.ms.to_x0(pred.float(), x, new_d)
        return self.ms.from_x0(x0, x, sigma_d).to(pred.dtype)


extensions.register_hook(HOOK, lambda info, params: DetailDaemonHook(info, params), title="Detail daemon")


def _preview(curve: torch.Tensor, amount: float, width: int = 512, height: int = 192) -> torch.Tensor:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), (24, 24, 28))
    draw = ImageDraw.Draw(img)
    top = max(abs(amount), float(curve.abs().max()), 1e-6)
    zero = height // 2
    draw.line([(0, zero), (width, zero)], fill=(70, 70, 78))
    points = [(int(i / (len(curve) - 1) * (width - 1)), int(zero - float(v) / top * (height * 0.42))) for i, v in enumerate(curve)]
    draw.line(points, fill=(120, 200, 255), width=2)
    out = torch.from_numpy(__import__("numpy").asarray(img).copy()).float() / 255.0
    return out.unsqueeze(0)


@g.node(
    id="DetailDaemon",
    version="1.1",
    title="Detail daemon",
    category="sampling/sigmas",
    keywords=["detail", "detail daemon", "sharpness", "more detail", "sigma", "schedule"],
    description="Adds or removes fine detail: for the sampling progress between start_percent and end_percent the network is told a lower sigma "
                "than the step really has (positive amount), so it keeps detail instead of smoothing it. The adjustment rises "
                "to the amount at the bias point and falls again; offsets set its value outside the window ends, exponent "
                "shapes the ramps, smooth eases them, fade scales it down. Works for discrete and flow families. An amount "
                "of 0 leaves the model unchanged. The image shows the curve over the run.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("detail_amount", "Float", default=0.1, min=-1.0, max=1.0, step=0.01),
        In("start_percent", "Float", default=0.2, min=0.0, max=1.0, step=0.01, was=["start"], description="Where it begins, as a fraction of the sampling progress (0 = first step)."),
        In("end_percent", "Float", default=0.8, min=0.0, max=1.0, step=0.01, was=["end"], description="Where it ends, as a fraction of the sampling progress (1 = last step)."),
        In("bias", "Float", default=0.5, min=0.0, max=1.0, step=0.01),
        In("exponent", "Float", default=1.0, min=0.0, max=10.0, step=0.05, advanced=True),
        In("start_offset", "Float", default=0.0, min=-1.0, max=1.0, step=0.01, advanced=True),
        In("end_offset", "Float", default=0.0, min=-1.0, max=1.0, step=0.01, advanced=True),
        In("fade", "Float", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True,
           description="Scales the whole effect down: 0 = full, 1 = none."),
        In("smooth", "Bool", default=True, advanced=True),
    ],
    outputs=[Out("model", "Model<A>"), Out("curve", "Image")],
    device="cpu",
    models=["model"],
)
def detail_daemon(ctx: g.Context, *, model: g.ModelHandle, detail_amount: float, start_percent: float, end_percent: float, bias: float,
                  exponent: float, start_offset: float, end_offset: float, fade: float, smooth: bool) -> dict:
    params = {"detail_amount": float(detail_amount), "start": float(start_percent), "end": float(end_percent), "bias": float(bias),
              "exponent": float(exponent), "start_offset": float(start_offset), "end_offset": float(end_offset),
              "fade": float(fade), "smooth": bool(smooth)}
    curve = _check(tools.detail_curve, 100, **params)
    kept = [h for h in (model.descriptor.get(extensions.HOOKS_KEY) or []) if h.get("id") != HOOK]
    if detail_amount == 0.0 and start_offset == 0.0 and end_offset == 0.0:
        out = d.derive(model, **({extensions.HOOKS_KEY: kept} if kept or extensions.HOOKS_KEY in model.descriptor else {}))
    else:
        out = d.derive(model, **extensions.with_hook(model.descriptor, HOOK, **params))
    return {"model": out, "curve": g.ImageValue(_preview(curve, detail_amount))}
