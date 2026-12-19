"""DyPE: dynamic position extrapolation for rotary DiT families above their native size (Issachar et al. 2025,
"DyPE: Dynamic Position Extrapolation for Ultra High Resolution Diffusion"; written from the paper).

The static extrapolations change the rotary frequency of each pair of channels for a scale s = target / native size:
PI divides positions by s, NTK raises the rotary base by s^(d/(d-2)), YaRN interpolates the slow pairs (wavelength
long against the native length L) and keeps the fast ones, with a ramp between r = L / wavelength of alpha and beta, and
scales the logits by (0.1 ln s + 1)^2 (q and k each by 0.1 ln s + 1). DyPE makes the change depend on the flow time t
(1 = noise, 0 = clean) through kappa(t) = lambda_s * t^lambda_t: PI and NTK use s^kappa, YaRN multiplies alpha and beta by
kappa, so the early steps (low frequencies, layout) see the extrapolated embedding and the last steps the native one,
where the fine detail forms. The attention factor follows as 0.1 kappa ln s + 1.

Each spatial axis (height, width) gets its own scale (its pixel size over `base_size`, 1 or below keeps that axis native);
time, frame and text axes stay native. The hook swaps the family's rotary embedding for the run (install / restore) and
sets t before every network call:

- modules with `theta`, `axes_dim` and `forward(ids) -> (cos, sin)` (diffusers' FLUX.1, FLUX.2 and Krea 2 embeddings);
  networks that cache rotary tables in a `_rope_cache` dict get it cleared per step and on restore;
- diffusers' `QwenEmbedRope` (Qwen-Image; centred positions with `scale_rope`);
- the Z-Image network's module function `rope_freqs(ids, axes, theta)`.

A model whose network has none of these is refused with the list, and a run at or below the base size on both axes
installs nothing (the plain network).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any

import graft as g
import torch

from graft_core.family import find_family
from graft_core.sampling import extensions

HOOK = "dype"
METHODS = ("yarn", "ntk", "pi")
SPATIAL = (1, 2)  # (height, width) columns of every supported family's position ids
ALPHA, BETA = 1.0, 32.0  # YaRN ramp ends (the paper's values)


@dataclass
class Scaling:
    """What the rotary embeddings read at every call: the method, per-axis scales and kappa of the current step."""

    method: str
    scales: tuple[float, float]  # (height, width), 1.0 = native
    lambda_s: float = 1.0
    lambda_t: float = 2.0
    attention_scale: bool = True
    kappa: float = 1.0

    def set_time(self, t: float) -> None:
        self.kappa = self.lambda_s * max(0.0, min(1.0, float(t))) ** self.lambda_t

    def axis_scale(self, axis: int) -> float:
        return self.scales[SPATIAL.index(axis)] if axis in SPATIAL else 1.0

    def mscale(self) -> float:
        """The per-q/k factor (YaRN only): 0.1 kappa ln s + 1 of the larger scale."""
        s = max(self.scales)
        if self.method != "yarn" or not self.attention_scale or s <= 1.0:
            return 1.0
        return 0.1 * self.kappa * math.log(s) + 1.0


def axis_frequencies(dim: int, theta: float, s: float, length: float, sc: Scaling, *, dtype=torch.float64,
                     device: Any = None) -> tuple[torch.Tensor, float]:
    """The rotary frequencies of one axis of `dim` channels (`dim / 2` pairs) and the factor its positions are multiplied
    by. `s` is the axis scale, `length` its native length in tokens (YaRN's L)."""
    base = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=dtype, device=device)[: dim // 2] / dim))
    kappa = sc.kappa
    if s <= 1.0 or kappa <= 0.0:
        return base, 1.0
    if sc.method == "pi":
        return base, s ** -kappa
    if sc.method == "ntk":
        if dim <= 2:
            return base, 1.0
        d = torch.arange(dim // 2, dtype=dtype, device=device)
        return base / s ** (kappa * 2.0 * d / (dim - 2)), 1.0
    r = length * base / (2.0 * math.pi)  # native length over each pair's wavelength
    lo, hi = ALPHA * kappa, BETA * kappa
    gamma = ((r - lo) / (hi - lo)).clamp(0.0, 1.0)
    return (1.0 - gamma) * base / s + gamma * base, 1.0


def _span(column: torch.Tensor) -> float:
    return float(column.max() - column.min()) + 1.0 if column.numel() else 1.0


def _angles(pos: torch.Tensor, axis: int, dim: int, theta: float, sc: Scaling, span: float, dtype) -> torch.Tensor:
    s = sc.axis_scale(axis)
    freqs, pscale = axis_frequencies(dim, theta, s, span / s if s > 1.0 else span, sc, dtype=dtype, device=pos.device)
    return (pos.to(dtype) * pscale).unsqueeze(-1) * freqs


def _float64_ok(device: torch.device) -> bool:
    return device.type != "mps"


def ids_forward(module: torch.nn.Module, sc: Scaling):
    """A replacement `forward(ids) -> (cos, sin)` for FLUX-style embeddings (`theta`, `axes_dim`, interleaved real)."""
    def forward(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = ids.float()
        dtype = torch.float64 if _float64_ok(ids.device) else torch.float32
        m = sc.mscale()
        cos_out, sin_out = [], []
        for i, dim in enumerate(list(module.axes_dim)[: ids.shape[-1]]):
            a = _angles(pos[..., i], i, int(dim), float(module.theta), sc, _span(pos[..., i]), dtype)
            cos_out.append((a.cos() * m).repeat_interleave(2, dim=-1).float())
            sin_out.append((a.sin() * m).repeat_interleave(2, dim=-1).float())
        return torch.cat(cos_out, dim=-1).to(ids.device), torch.cat(sin_out, dim=-1).to(ids.device)

    return forward


def qwen_forward(module: torch.nn.Module, sc: Scaling):
    """A replacement for diffusers' `QwenEmbedRope.forward(video_fhw, device, max_txt_seq_len)` -> (image, text) complex
    frequencies, the same positions (centred height and width with `scale_rope`) on scaled frequencies."""
    def axis(index: torch.Tensor, a: int, span: float) -> torch.Tensor:
        ang = _angles(index, a, int(module.axes_dim[a]), float(module.theta), sc, span, torch.float32)
        return torch.polar(torch.full_like(ang, sc.mscale()), ang)

    def forward(video_fhw, device=None, max_txt_seq_len=None):
        if max_txt_seq_len is None:
            raise ValueError("`max_txt_seq_len` must be provided.")
        if isinstance(video_fhw, list):
            video_fhw = video_fhw[0]
        if not isinstance(video_fhw, list):
            video_fhw = [video_fhw]
        dev = device if device is not None else torch.device("cpu")
        vid, top = [], 0
        for idx, (frame, height, width) in enumerate(video_fhw):
            frame, height, width = int(frame), int(height), int(width)
            if module.scale_rope:
                hpos = torch.cat([torch.arange(-(height - height // 2), 0), torch.arange(0, height // 2)])
                wpos = torch.cat([torch.arange(-(width - width // 2), 0), torch.arange(0, width // 2)])
                top = max(height // 2, width // 2, top)
            else:
                hpos, wpos = torch.arange(height), torch.arange(width)
                top = max(height, width, top)
            f = axis(torch.arange(idx, idx + frame), 0, frame).view(frame, 1, 1, -1).expand(frame, height, width, -1)
            h = axis(hpos, 1, height).view(1, height, 1, -1).expand(frame, height, width, -1)
            w = axis(wpos, 2, width).view(1, 1, width, -1).expand(frame, height, width, -1)
            vid.append(torch.cat([f, h, w], dim=-1).reshape(frame * height * width, -1).to(dev))
        hh, ww = int(video_fhw[0][1]), int(video_fhw[0][2])
        tpos = torch.arange(top, top + int(max_txt_seq_len))
        txt = torch.cat([axis(tpos, 0, 1.0), axis(tpos, 1, hh), axis(tpos, 2, ww)], dim=-1).to(dev)
        return torch.cat(vid, dim=0), txt

    return forward


def zimage_rope(sc: Scaling, theta_default: float):
    """A replacement for the Z-Image network's `rope_freqs(ids, axes, theta)` (complex, float64 angles on the CPU)."""
    def rope_freqs(ids: torch.Tensor, axes, theta: float = theta_default) -> torch.Tensor:
        pos = ids.to("cpu", torch.float64)
        parts = []
        for i, d in enumerate(axes):
            ang = _angles(pos[:, i], i, int(d), float(theta), sc, _span(pos[:, i]), torch.float64).float()
            parts.append(torch.polar(torch.full_like(ang, sc.mscale()), ang).to(torch.complex64))
        return torch.cat(parts, dim=-1).to(ids.device)

    return rope_freqs


IDS_CLASSES = ("FluxPosEmbed", "Flux2PosEmbed", "Krea2RotaryPosEmbed")
KNOWN = "FLUX.1, FLUX.2, Krea 2, Qwen-Image, Z-Image"


def _swaps(network: torch.nn.Module, sc: Scaling) -> list[tuple[Any, str, Any]]:
    """(object, attribute, replacement) for every rotary site of `network` this module knows."""
    out: list[tuple[Any, str, Any]] = []
    for module in network.modules():
        name = type(module).__name__
        if name in IDS_CLASSES:
            out.append((module, "forward", ids_forward(module, sc)))
        elif name == "QwenEmbedRope":
            out.append((module, "forward", qwen_forward(module, sc)))
        elif name == "ZImageDiT":
            owner = sys.modules.get(type(module).__module__)
            if owner is not None and callable(getattr(owner, "rope_freqs", None)):
                out.append((owner, "rope_freqs", zimage_rope(sc, float(getattr(owner, "ROPE_THETA", 256.0)))))
    return out


_MISSING = object()


class DyPEHook:
    """Swaps the rotary embeddings for the run and sets kappa from the flow time before each network call."""

    def __init__(self, info, params: dict):
        method = str(params.get("method", "yarn"))
        if method not in METHODS:
            raise g.UserError(f"DyPE method must be one of {list(METHODS)}, got {method!r}")
        if info.kind != "flow":
            raise g.UserError(f"DyPE needs a flow-matching model (rotary DiT); {info.arch} samples {info.kind}")
        family = find_family(info.arch)
        spatial = family.layout(info.arch).spatial if family is not None else 8
        h, w = (int(info.latent_shape[-2]) * spatial, int(info.latent_shape[-1]) * spatial)
        base = float(params.get("base_size", 1024))
        self.info, self.log = info, info.ctx.log
        self.sc = Scaling(method, (max(1.0, h / base), max(1.0, w / base)), float(params.get("lambda_s", 1.0)),
                          float(params.get("lambda_t", 2.0)), bool(params.get("attention_scale", True)))
        self.size = (w, h)
        self.saved: list[tuple[Any, str, Any]] = []
        self.caches: list[dict] = []

    @property
    def active(self) -> bool:
        return max(self.sc.scales) > 1.0

    def idle(self) -> str | None:
        return None if self.active else "the picture is not larger than the base size. It acts only above that size."

    def install(self) -> None:
        if not self.active:
            self.log.info("DyPE: %dx%d is not above the base size, the native embedding is used", *self.size)
            return
        swaps = _swaps(self.info.network, self.sc)
        if not swaps:
            raise g.UserError(f"DyPE knows the rotary embeddings of {KNOWN}; this {self.info.arch} network has none of them")
        for obj, attr, new in swaps:
            self.saved.append((obj, attr, obj.__dict__.get(attr, _MISSING) if isinstance(obj, torch.nn.Module) else getattr(obj, attr)))
            setattr(obj, attr, new)
        self.caches = [m._rope_cache for m in self.info.network.modules() if isinstance(getattr(m, "_rope_cache", None), dict)]
        self._clear()
        self.log.info("DyPE %s at %dx%d: scale %.3g x %.3g, kappa = %g t^%g, %d rotary site(s)", self.sc.method, *self.size,
                      self.sc.scales[1], self.sc.scales[0], self.sc.lambda_s, self.sc.lambda_t, len(swaps))

    def restore(self) -> None:
        for obj, attr, old in reversed(self.saved):
            if old is _MISSING:
                delattr(obj, attr)
            else:
                setattr(obj, attr, old)
        self.saved.clear()
        self._clear()

    def _clear(self) -> None:
        for cache in self.caches:
            cache.clear()

    def model_call(self, call, x_in, t, sigma, rows, extra):
        if self.saved:
            kappa = self.sc.kappa
            self.sc.set_time(float(torch.as_tensor(sigma).flatten()[0]))
            if self.sc.kappa != kappa:
                self._clear()
        return call(x_in, t, sigma, rows, extra)


extensions.register_hook(HOOK, lambda info, params: DyPEHook(info, params), title="DyPE (beyond-native resolution)")

__all__ = ["HOOK", "METHODS", "DyPEHook", "Scaling", "axis_frequencies", "ids_forward", "qwen_forward", "zimage_rope"]
