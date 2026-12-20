"""The `instantid` sampler extension: the IdentityNet ControlNet with the face tokens as its cross-attention context.

InstantID's ControlNet is an SDXL ControlNet (diffusers layout) whose `encoder_hidden_states` are the 16 image tokens
of the face (uncond tokens on the negative side), not the prompt; the keypoint map is its hint. Records (extras key
`instantid`, the layout of `control`, contract control-media.md section 5.4): a JSON list
`{"model": <ControlNet descriptor>, "family", "strength", "start_percent", "end_percent", "resize"}` plus
`instantid.<i>.hint` (`[1, H, W, 3]`), `instantid.<i>.tokens` (`[1, 16, 2048]`) and an optional `instantid.<i>.mask`.

The computation is the `control` extension's (`SdxlControls`: windows, hints cut to the sampler's region, masks, rows
grouped per shared control, residuals summed in the UNet's dtype) with the context taken from the tokens; the
sampler sums these residuals with any ControlNet's (`extensions.merge`).
"""

from __future__ import annotations

import json
from typing import Any

import graft as g
import torch

from graft_control import hint as hints
from graft_control.control_base import expand_rows
from graft_control.controls import Control
from graft_control.loaders import compute_of
from graft_control.sdxl_control import DOWN, MID, SdxlControls
from graft_core.toolkit.sampling import size_ids

KEY = "instantid"
REGISTERED = False


def _records(entry: g.CondEntry) -> list[dict[str, Any]]:
    raw = (entry.extras or {}).get(KEY)
    if raw is None:
        return []
    return json.loads(raw) if isinstance(raw, (str, bytes)) else list(raw)


def with_identity_control(entry: g.CondEntry, control: Control, tokens: torch.Tensor) -> g.CondEntry:
    """A copy of `entry` with one more IdentityNet record."""
    if tokens.ndim != 3 or tokens.shape[0] != 1:
        raise g.UserError(f"InstantID tokens must be [1, n, dim], got {tuple(tokens.shape)}")
    extras = dict(entry.extras or {})
    records = _records(entry)
    i = len(records)
    extras[KEY] = [*records, {"model": control.model, "family": control.family, "strength": float(control.strength),
                              "start_percent": float(control.start_percent), "end_percent": float(control.end_percent),
                              "resize": control.resize}]
    extras[f"{KEY}.{i}.hint"] = control.hint.detach().to("cpu", torch.float32).contiguous()
    extras[f"{KEY}.{i}.tokens"] = tokens.detach().to("cpu", torch.float32).contiguous()
    if control.mask is not None:
        extras[f"{KEY}.{i}.mask"] = control.mask.detach().to("cpu", torch.float32).contiguous()
    return g.CondEntry(cross_attn=entry.cross_attn, pooled=entry.pooled, extras=extras)


def identity_controls_of(entry: g.CondEntry) -> list[tuple[Control, torch.Tensor]]:
    extras = entry.extras or {}
    out = []
    for i, r in enumerate(_records(entry)):
        hint, tokens = extras.get(f"{KEY}.{i}.hint"), extras.get(f"{KEY}.{i}.tokens")
        if hint is None or tokens is None:
            raise g.UserError(f"conditioning InstantID control {i} has no hint or tokens")
        c = Control(model=r["model"], family=r["family"], hint=torch.as_tensor(hint), strength=float(r.get("strength", 1.0)),
                    start_percent=float(r.get("start_percent", 0.0)), end_percent=float(r.get("end_percent", 1.0)),
                    resize=r.get("resize", "crop"), mask=extras.get(f"{KEY}.{i}.mask"))
        out.append((c, torch.as_tensor(tokens)))
    return out


class IdentityNetControls(SdxlControls):
    """`SdxlControls` with each control's face tokens as the ControlNet's context."""

    network = "SDXL UNet (InstantID)"

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._tokens: dict[int, torch.Tensor] = {}

    def _controls(self, entry: g.CondEntry) -> list[Control]:
        hit = self._parsed.get(id(entry))
        if hit is None or hit[0] is not entry:
            found = []
            for c, tokens in identity_controls_of(entry):
                if c.strength != 0.0 and c.model["key"] not in self.modules:
                    raise g.ModelLoadError(f"IdentityNet {c.model.get('name', c.model['key'])} is not loaded for this run")
                self._tokens[id(c)] = tokens
                found.append(c)
            hit = self._parsed[id(entry)] = (entry, found)
        return hit[1]

    def kwargs(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[g.CondEntry]) -> dict[str, Any]:
        n = len(rows)
        b = x_in.shape[0] // n
        h, w = x_in.shape[-2:]
        groups = self.groups(rows, sigma)
        if not groups:
            return {}
        down_sum: list[torch.Tensor] | None = None
        mid_sum: torch.Tensor | None = None
        dev = self.device
        for members in groups:
            first = members[0][1]
            dt = self.dtype_of(first)
            hint = self.pixel_hint(first, w * 8, h * 8)
            sl = [slice(r * b, (r + 1) * b) for r, _ in members]
            x = torch.cat([x_in[s] for s in sl]).to(dev, dt)
            context = torch.cat([expand_rows(self._tokens[id(c)], b) for _, c in members]).to(dev, dt)
            pooled = torch.cat([expand_rows(rows[r].pooled, b) for r, _ in members]).to(dev, dt)
            ids = torch.cat([expand_rows(torch.as_tensor(rows[r].extras.get("time_ids", size_ids(h * 8, w * 8))).reshape(-1, 6), b)
                             for r, _ in members]).to(dev, dt)
            down, mid = self._forward(first, x, t, context, pooled, ids, torch.cat([hints.batch_rows(hint, b)] * len(members)))
            if down_sum is None:
                acc_dt = self.out_dtype or down[0].dtype
                down_sum = [torch.zeros((x_in.shape[0], *d.shape[1:]), device=dev, dtype=acc_dt) for d in down]
                mid_sum = torch.zeros((x_in.shape[0], *mid.shape[1:]), device=dev, dtype=acc_dt)
            for k, ((_, c), s) in enumerate(zip(members, sl)):
                part = slice(k * b, (k + 1) * b)
                for acc, res in zip([*down_sum, mid_sum], [*down, mid]):
                    piece = res[part].to(acc.dtype) * c.strength
                    mask = self.mask_at(c, tuple(res.shape[-2:]), (h, w))
                    acc[s] += piece if mask is None else piece * hints.batch_rows(mask, b, "InstantID mask").to(acc.dtype)
        return {DOWN: tuple(down_sum), MID: mid_sum}


def active_descriptors(entries: list[g.CondEntry]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for e in entries:
        for c, _ in identity_controls_of(e):
            if c.strength != 0.0:
                seen.setdefault(c.model["key"], c.model)
    return list(seen.values())


class IdentityNetExtension:
    def __init__(self, info: Any, descriptors: list[dict[str, Any]]):
        self.info, self.descriptors = info, descriptors
        models = info.ctx.models
        self._entries = [models.materialize(g.ModelHandle(descriptor=d, key=d["key"], arch=d["arch"])) for d in descriptors]
        self.controls: IdentityNetControls | None = None
        self.calls = 0

    def entries(self) -> list[Any]:
        return list(self._entries)

    def install(self) -> None:
        info = self.info
        modules = {d["key"]: e.module for d, e in zip(self.descriptors, self._entries)}
        self.controls = IdentityNetControls(modules, info.ms, info.device, region=info.region,
                                            dtypes={d["key"]: compute_of(d) for d in self.descriptors}, out_dtype=info.dtype)
        info.ctx.log.info("instantid: %d IdentityNet(s) on %s", len(modules), hints.describe(info.region))

    def kwargs(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[g.CondEntry]) -> dict[str, Any]:
        if self.controls is None:
            raise RuntimeError("the instantid extension was called before install()")
        self.calls += 1
        return self.controls.kwargs(x_in, t, sigma, rows)

    def restore(self) -> None:
        if self.controls is not None:
            self.info.ctx.log.info("instantid: %d IdentityNet forwards over %d UNet calls", self.controls.forwards, self.calls)
        self.controls = None


def identitynet_factory(info: Any, entries: list[g.CondEntry]) -> IdentityNetExtension | None:
    descriptors = active_descriptors(entries)
    if not descriptors:
        return None
    if info.arch != "sdxl":
        raise g.Unsupported(f"InstantID drives SDXL models; this is {info.arch}")
    return IdentityNetExtension(info, descriptors)


def register() -> bool:
    global REGISTERED
    try:
        from graft_core.toolkit import sampling as extensions
    except ImportError:
        return False
    extensions.register_extension(KEY, identitynet_factory, title="Apply InstantID (SDXL)")
    REGISTERED = True
    return True


register()
