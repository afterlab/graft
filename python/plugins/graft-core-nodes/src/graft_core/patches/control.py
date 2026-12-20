"""Control patches on conditioning entries: model-patch files that take a control image (Fun ControlNet Union for Z-Image,
Qwen-Image, Qwen-Image 2.1 and FLUX.2 dev, and with a control video for MiniMax H3; Anima ControlNet-LLLite) applied inside
every sampling path.

`ApplyControlPatch` adds a record to every entry of the positive (and, when wired, the negative) conditioning, the way
`ApplyControlNet` does; `CondEntry.extras` carries JSON plus flat tensors, so the list is

- `patch_control`: JSON list in application order, one object per control:
  `{"file": {"sha256", "path", "name"}, "kind", "strength", "start_percent", "end_percent", "resize", "vae": <descriptor>|null}`;
- `patch_control.<i>.hint`: the control image `[B or 1, H, W, 3]` float32 0..1 on the CPU, frame space.

The sampler builds the `patch_control` extension for a run whose entries carry it (`sampling.extensions`):

- the factory checks every kind against the model's arch and prepares each hint once at the sampling size: a VAE latent
  for Fun Union (encoded before the network is placed), pixels in -1..1 for LLLite;
- `entries()`: the patch modules (model-manager entries keyed by kind and file hash), resident with the network and
  in its memory mode;
- `install()`: each control attaches its functions at the network's patch points (and LLLite its input hooks on the
  target linears); `restore()` detaches everything, so the same model afterwards computes exactly what it did before;
- `kwargs()` before every network call sets the per-row strength of each control for that call (0 for rows whose
  entry lacks the control and outside the start / end window) and returns {}: a call where every strength is 0 runs no
  control branch at all. On a joint audio-video latent (sampling/state.py) the call's input and sigma are per-part
  values: the main part's (the latent the run's `latent_shape` describes) decides the rows and the window.

A kind registers with `register_control(ControlKind(...))` (fun_union.py, lllite.py); its `controller(module, run, i)`
returns an object with `install() -> list[detach]`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn.functional as F

from graft_core.patches import model_patch
from graft_core.sampling import extensions

KEY = "patch_control"
RESIZE_MODES = ("crop", "fit", "stretch")


@dataclass(frozen=True)
class ControlKind:
    name: str
    title: str
    archs: tuple[str, ...]
    detect: Callable[[list[str], dict[str, Any]], bool]
    load: Callable[[Path], Any]
    hint: str  # "latent": VAE-encoded at the sampling size; "pixels": -1..1 at the latent's pixel size
    controller: Callable[[Any, "Run", int], Any]
    check: Callable[[list[str], dict[str, Any]], None] | None = None  # node-time refusals (unsupported variants)
    # The kind's own hint preparation `(info, record, image) -> tensor` (a video control's patchified latent rows);
    # None: the `hint` rule above.
    prepare: Callable[[Any, dict[str, Any], torch.Tensor], torch.Tensor] | None = None


CONTROL_KINDS: dict[str, ControlKind] = {}


def register_control(kind: ControlKind) -> None:
    CONTROL_KINDS[kind.name] = kind
    model_patch.register_kind(kind.name, detect=kind.detect, load=kind.load, control=True)


# --- records on the entries -----------------------------------------------------------------------------------------


def records(entry: Any) -> list[dict[str, Any]]:
    raw = (getattr(entry, "extras", None) or {}).get(KEY)
    if raw is None:
        return []
    return json.loads(raw) if isinstance(raw, (str, bytes)) else list(raw)


def with_control(entry: g.CondEntry, record: dict[str, Any], hint: torch.Tensor) -> g.CondEntry:
    """A copy of `entry` with one more control (the entry itself is never changed)."""
    extras = dict(entry.extras or {})
    items = records(entry)
    i = len(items)
    extras[KEY] = [*items, {**record, "hint_id": fingerprint(hint)}]
    extras[f"{KEY}.{i}.hint"] = hint.detach().to("cpu", torch.float32).contiguous()
    return g.CondEntry(cross_attn=entry.cross_attn, pooled=entry.pooled, extras=extras)


def fingerprint(hint: torch.Tensor) -> str:
    """A content hash of a control image (stored in its record, so the same map on two entries is one control)."""
    import hashlib

    h = hint.detach().to("cpu", torch.float32).contiguous()
    return hashlib.sha1(str(tuple(h.shape)).encode() + h.numpy().tobytes()).hexdigest()[:16]


def ident(record: dict[str, Any]) -> tuple:
    """What makes two controls the same (the same file, kind, settings and map)."""
    return (record["kind"], record["file"]["sha256"], float(record.get("strength", 1.0)), float(record.get("start_percent", 0.0)),
            float(record.get("end_percent", 1.0)), record.get("resize", "crop"), record.get("hint_id"))


# --- hint preparation -----------------------------------------------------------------------------------------------


def _resize(x: torch.Tensor, width: int, height: int) -> torch.Tensor:
    if tuple(x.shape[-2:]) == (height, width):
        return x
    return F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False, antialias=True).clamp_(0.0, 1.0)


def prepare_pixels(image: torch.Tensor, width: int, height: int, mode: str, region: Any = None) -> torch.Tensor:
    """A frame-space map `[B, H, W, 3]` 0..1 as `[B, 3, height, width]`: cut to the sampler's region (a tile or crop of
    the frame), then crop to cover, fit with black bars, or stretch."""
    x = image[..., :3].permute(0, 3, 1, 2).float()
    if region is not None:
        src_h, src_w = x.shape[-2:]
        sx, sy = src_w / region.frame_width, src_h / region.frame_height
        x0, y0 = max(0, round(region.x * sx)), max(0, round(region.y * sy))
        x1 = min(src_w, max(x0 + 1, round((region.x + region.width) * sx)))
        y1 = min(src_h, max(y0 + 1, round((region.y + region.height) * sy)))
        x = x[..., y0:y1, x0:x1]
    src_h, src_w = x.shape[-2:]
    if mode == "stretch" or src_w * height == src_h * width:
        return _resize(x, width, height)
    if mode == "crop":
        s = max(width / src_w, height / src_h)
        cw, ch = max(width, round(src_w * s)), max(height, round(src_h * s))
        out = _resize(x, cw, ch)
        ox, oy = (cw - width) // 2, (ch - height) // 2
        return out[..., oy:oy + height, ox:ox + width]
    s = min(width / src_w, height / src_h)
    fw, fh = max(1, min(width, round(src_w * s))), max(1, min(height, round(src_h * s)))
    out = x.new_zeros((x.shape[0], x.shape[1], height, width))
    ox, oy = (width - fw) // 2, (height - fh) // 2
    out[..., oy:oy + fh, ox:ox + fw] = _resize(x, fw, fh)
    return out


def spatial_of(arch: str) -> int:
    from graft_core.family.registry import find_family

    spec = find_family(arch)
    return int(spec.latent.spatial) if spec is not None else 8


def encode_latent(ctx: Any, vae: dict[str, Any], pixels: torch.Tensor, channels: int) -> torch.Tensor:
    """`[B, 3, H, W]` 0..1 -> the model-space latent `[B, C, h, w]` float32 on the CPU (what VAE encode gives); a video
    `[B, 3, F, H, W]` keeps its latent frames (`[B, C, T, h, w]`)."""
    from graft_core.components.vae.registry import vae_for

    handle = g.ModelHandle(descriptor=vae, key=vae["key"], arch=vae["arch"])
    entry = ctx.models.materialize(handle)
    with ctx.models.use(entry):
        latent = vae_for(vae).encode(entry.module, pixels.contiguous())
    if latent.dim() == 5 and pixels.dim() == 4:
        latent = latent[:, :, 0]
    if latent.shape[1] != channels:
        raise g.UserError(f"the control patch's VAE gives {latent.shape[1]}-channel latents; this model samples {channels} channels")
    return latent.float().cpu()


def batch_rows(x: torch.Tensor, b: int) -> torch.Tensor:
    if x.shape[0] == b:
        return x
    if x.shape[0] == 1:
        return x.expand(b, *x.shape[1:])
    raise g.UserError(f"the control image has a batch of {x.shape[0]} but the latent has {b} (a batch of 1 repeats)")


# --- the run ----------------------------------------------------------------------------------------------------------


class Control:
    """One distinct control of a run: its record, prepared hint, patch entry and this call's per-row strengths."""

    def __init__(self, kind: ControlKind, record: dict[str, Any], hint: torch.Tensor, key: tuple):
        self.kind, self.record, self.key = kind, record, key
        self.hint = hint  # prepared: latent [1 or B, C, h, w] or pixels [1 or B, 3, H, W] in -1..1 (CPU float32)
        self.entry: Any = None
        self.scales: torch.Tensor | None = None  # [nb] for the current call, None when inactive on every row
        self.forwards = 0

    @property
    def strength(self) -> float:
        return float(self.record.get("strength", 1.0))

    def rows_hint(self, nb: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """The hint for a call of `nb` rows (`len(rows)` copies of the latent batch)."""
        h = self.hint
        if h.shape[0] != 1 and nb % h.shape[0] == 0:
            h = h.repeat(nb // h.shape[0], *[1] * (h.dim() - 1))
        return batch_rows(h, nb).to(device, dtype)


class Window:
    def __init__(self, ms: Any, start: float, end: float):
        self.hi, self.lo = ms.percent_to_sigma(start), ms.percent_to_sigma(end)

    def active(self, sigma: float) -> bool:
        return self.lo <= sigma <= self.hi


class Run:
    """The `patch_control` extension for one sampler run (module docstring)."""

    def __init__(self, info: Any, controls: list[Control]):
        self.info, self.controls = info, controls
        self.windows: dict[tuple, Window] = {}
        self.detach: list[Callable[[], None]] = []
        self.calls = 0
        self.rows: list[Any] = []  # the entries of the current network call (a per-entry network finds its rows here)
        self.b = int(info.latent_shape[0])
        dtype = info.dtype
        for c in controls:
            path = Path(c.record["file"]["path"])
            # Plain patch weights are cast to the network's compute dtype when loaded (never in place later: a streamed
            # entry's tensors belong to its streamer), so the entry is per dtype.
            key = f"{model_patch.patch_key(c.record['file'], c.kind.name)}:{str(dtype).removeprefix('torch.')}"
            c.entry = info.ctx.models.get(key, load=lambda path=path, kind=c.kind: _loaded(kind, path, dtype),
                                          label=f"{c.record['file'].get('name') or path.name} (control patch)")

    def entries(self) -> list[Any]:
        return [c.entry for c in self.controls]

    def install(self) -> None:
        for i, c in enumerate(self.controls):
            self.detach += c.kind.controller(c.entry.module, self, i).install()
        names = ", ".join(f"{c.record['file'].get('name')} ({c.kind.title}, strength {c.strength:g})" for c in self.controls)
        self.info.ctx.log.info("control patches on %s: %s", self.info.arch, names)
        for c in self.controls:
            self.info.ctx.log.info("control patch %s: %s", c.record["file"].get("name"), weights_note(c.entry.module))

    def restore(self) -> None:
        while self.detach:
            self.detach.pop()()
        for c in self.controls:
            c.scales = None
        if self.calls:
            self.info.ctx.log.info("control patches: %s over %d network calls",
                                   ", ".join(f"{c.forwards} {c.kind.title} forwards" for c in self.controls), self.calls)

    def _window(self, record: dict[str, Any]) -> Window:
        key = (float(record.get("start_percent", 0.0)), float(record.get("end_percent", 1.0)))
        if key not in self.windows:
            self.windows[key] = Window(self.info.ms, *key)
        return self.windows[key]

    def _main(self, x_in: Any, sigma: Any) -> tuple[torch.Tensor, Any]:
        """The main part of a per-part call (module docstring); a plain tensor call as it is."""
        parts = x_in.dict() if not torch.is_tensor(x_in) and callable(getattr(x_in, "dict", None)) else None
        if not parts:
            return x_in, sigma
        rank = len(self.info.latent_shape)
        key = next((k for k, v in parts.items() if v.ndim == rank and tuple(v.shape[1:]) == tuple(self.info.latent_shape[1:])),
                   next(iter(parts)))
        sig = sigma.dict() if not torch.is_tensor(sigma) and callable(getattr(sigma, "dict", None)) else None
        return parts[key], sigma if sig is None else sig[key]

    def kwargs(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[Any]) -> dict[str, Any]:
        self.calls += 1
        self.rows = list(rows)
        x_in, sigma = self._main(x_in, sigma)
        nb = int(x_in.shape[0])
        b = nb // max(1, len(rows))
        s = torch.as_tensor(sigma).detach().float().reshape(-1).cpu()
        per_row = [float(s[min(r * b, s.numel() - 1)]) if s.numel() > 1 else float(s[0]) for r in range(len(rows))]
        keys = [{ident(rec) for rec in records(row)} for row in rows]
        for c in self.controls:
            vals = [c.strength if c.key in keys[r] and self._window(c.record).active(per_row[r]) else 0.0 for r in range(len(rows))]
            c.scales = None if not any(vals) else torch.tensor(vals, dtype=torch.float32).repeat_interleave(b)
        return {}


def _loaded(kind: ControlKind, path: Path, dtype: torch.dtype) -> Any:
    module = kind.load(path).eval().requires_grad_(False)
    if not _quantised(module) and any(p.is_floating_point() and p.dtype != dtype for p in module.parameters()):
        # Plain patch weights follow the network's compute dtype, except the submodules the kind keeps in float32
        # (`module.fp32_modules`: a release's float32 patch projection and 8-input AdaLN projections).
        held = []
        for name in getattr(module, "fp32_modules", ()):
            parent, _, leaf = name.rpartition(".")
            owner = module.get_submodule(parent) if parent else module
            held.append((owner, leaf, owner._modules.pop(leaf)))
        module.to(dtype)
        for owner, leaf, sub in held:
            owner._modules[leaf] = sub
    return module


def weights_note(module: Any) -> str:
    """What the patch's weights are held as: the quantised formats and their layer counts (kept quantised, never
    dequantised at load), else the float dtype."""
    from collections import Counter

    from graft_core.components.quant import QuantLinear

    formats = Counter(m.spec.fmt for m in module.modules() if isinstance(m, QuantLinear))
    if formats:
        rest = _float_dtype(module)
        return (", ".join(f"{n} {fmt} layers" for fmt, n in formats.most_common()) + " kept quantised"
                + (f", the rest {str(rest).removeprefix('torch.')}" if rest is not None else ""))
    dtype = _float_dtype(module)
    return f"{str(dtype).removeprefix('torch.') if dtype is not None else 'no float'} weights"


def _quantised(module: Any) -> bool:
    from graft_core.components.quant import QuantLinear

    return any(isinstance(m, QuantLinear) for m in module.modules())


def _float_dtype(module: Any) -> torch.dtype | None:
    return next((p.dtype for p in module.parameters() if p.is_floating_point()), None)


def _hint(info: Any, kind: ControlKind, record: dict[str, Any], image: torch.Tensor) -> torch.Tensor:
    if kind.prepare is not None:
        return kind.prepare(info, record, torch.as_tensor(image))
    shape = info.latent_shape
    h, w = int(shape[-2]), int(shape[-1])
    s = spatial_of(info.arch)
    pixels = prepare_pixels(torch.as_tensor(image), w * s, h * s, record.get("resize", "crop"), info.region)
    if kind.hint == "pixels":
        return pixels * 2.0 - 1.0
    if not record.get("vae"):
        raise g.UserError(f"a {kind.title} patch encodes its control image with the VAE; wire the model's VAE to Apply control patch")
    latent = encode_latent(info.ctx, record["vae"], pixels, int(shape[1]))
    info.ctx.log.info("control patch: map of %s encoded by the VAE at %dx%d", record["file"].get("name"), w * s, h * s)
    return latent


def control_factory(info: Any, rows: list[Any]) -> Run | None:
    found: dict[tuple, Control] = {}
    for row in rows:
        for j, rec in enumerate(records(row)):
            if float(rec.get("strength", 1.0)) == 0.0:
                continue
            hint = (row.extras or {}).get(f"{KEY}.{j}.hint")
            if hint is None:
                raise g.UserError(f"conditioning control patch {j} has no control image ({KEY}.{j}.hint)")
            kind = CONTROL_KINDS.get(rec["kind"])
            if kind is None:
                raise g.Unsupported(f"{rec['file'].get('name')}: no loaded plugin handles control patches of kind {rec['kind']!r}")
            if info.arch not in kind.archs:
                raise g.Unsupported(f"a {kind.title} patch cannot drive a {info.arch} model (it is for {', '.join(kind.archs)})")
            key = ident(rec)
            if key not in found:
                found[key] = Control(kind, rec, _hint(info, kind, rec, hint), key)
    if not found:
        return None
    return Run(info, list(found.values()))


extensions.register_extension(KEY, control_factory, title="Apply control patch")


def scaled(hint: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """`hint` [nb, ...] times the per-row strengths."""
    return hint * scales.to(hint.device, hint.dtype).reshape(-1, *[1] * (hint.dim() - 1))


def places(count: int, layers: int) -> list[int]:
    """The base layers that receive the control skips: evenly spaced from 0 (the releases' configs: every second layer
    for the full models, [0, 10, 20] for the Z-Image lite release, [0, 12, 24, 36, 48] for Qwen-Image)."""
    return [int(math.floor(k * layers / count + 1e-9)) for k in range(count)]


__all__ = ["CONTROL_KINDS", "KEY", "RESIZE_MODES", "Control", "ControlKind", "Run", "places", "prepare_pixels", "records",
           "register_control", "scaled", "with_control"]
