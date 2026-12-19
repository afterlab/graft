"""Local spatial attention of RelayVSR through Graft's attention call (no Triton or FlexAttention).

A query frame is an `h x w` token grid; the keys are `planes` grids of the same size, each with its own window. Two window
rules, as the release defines them:

- `clamp` (the reference model): a `wh x ww` rectangle around the query, shifted inward at the borders so it always holds
  `min(wh, h) x min(ww, w)` keys (`top = clamp(y - wh // 2, 0, h - wh)`).
- `centered` (the decoder): keys with `-wh/2 <= dy < wh/2` and `-ww/2 <= dx < ww/2`, cut at the borders.

When every window covers the grid the call is plain attention. Otherwise the queries are taken in bands of rows: each band
attends only the key rows its windows can reach, under a boolean mask, so memory stays bounded at any size.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

BAND_TOKENS = 2048  # queries per band


def _covers(mode: str, window: tuple[int, int], h: int, w: int) -> bool:
    wh, ww = window
    if mode == "clamp":
        return wh >= h and ww >= w
    return wh // 2 >= h and ww // 2 >= w


def _row_span(mode: str, window: tuple[int, int], h: int, r0: int, r1: int) -> tuple[int, int]:
    """Key rows [lo, hi) the queries of rows [r0, r1) can see."""
    wh = window[0]
    if mode == "clamp":
        wh = min(wh, h)
        top = lambda y: min(max(y - wh // 2, 0), h - wh)  # noqa: E731
        return top(r0), top(r1 - 1) + wh
    return max(0, r0 - wh // 2), min(h, r1 - 1 + wh // 2)


def _visible(mode: str, window: tuple[int, int], qy: torch.Tensor, qx: torch.Tensor, ky: torch.Tensor, kx: torch.Tensor,
             h: int, w: int) -> torch.Tensor:
    """[queries, keys] visibility of one plane (q* and k* are 1-D coordinate tensors)."""
    wh, ww = window
    if mode == "clamp":
        wh, ww = min(wh, h), min(ww, w)
        top = (qy - wh // 2).clamp(0, h - wh)[:, None]
        left = (qx - ww // 2).clamp(0, w - ww)[:, None]
        return (ky[None] >= top) & (ky[None] < top + wh) & (kx[None] >= left) & (kx[None] < left + ww)
    dy = ky[None] - qy[:, None]
    dx = kx[None] - qx[:, None]
    return (dy >= -(wh // 2)) & (dy < wh // 2) & (dx >= -(ww // 2)) & (dx < ww // 2)


@dataclass
class Plan:
    """The bands of one grid and window set: (query row range, key row range, mask) each."""

    full: bool
    bands: list[tuple[int, int, int, int, torch.Tensor]] = field(default_factory=list)


_plans: dict[tuple, Plan] = {}


def plan(h: int, w: int, windows: tuple[tuple[int, int], ...], mode: str, device: torch.device) -> Plan:
    key = (h, w, windows, mode, str(device))
    hit = _plans.get(key)
    if hit is not None:
        return hit
    if all(_covers(mode, win, h, w) for win in windows):
        out = Plan(full=True)
    else:
        out = Plan(full=False)
        rows = max(1, min(h, BAND_TOKENS // max(w, 1)))
        for r0 in range(0, h, rows):
            r1 = min(h, r0 + rows)
            spans = [_row_span(mode, win, h, r0, r1) for win in windows]
            lo, hi = min(s[0] for s in spans), max(s[1] for s in spans)
            qy = torch.arange(r0, r1, device=device).repeat_interleave(w)
            qx = torch.arange(w, device=device).repeat(r1 - r0)
            ky = torch.arange(lo, hi, device=device).repeat_interleave(w)
            kx = torch.arange(w, device=device).repeat(hi - lo)
            mask = torch.cat([_visible(mode, win, qy, qx, ky, kx, h, w) for win in windows], dim=1)
            out.bands.append((r0, r1, lo, hi, mask))
    if len(_plans) > 64:
        _plans.pop(next(iter(_plans)))
    _plans[key] = out
    return out


def clear_plans() -> None:
    """Drop the masks kept for the clip that has ended (they sit on the accelerator)."""
    _plans.clear()


def local_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, h: int, w: int, windows: tuple[tuple[int, int], ...],
                    mode: str) -> torch.Tensor:
    """q `[1, Hq, h*w, D]`, k / v `[1, Hk, P*h*w, D]` (P = len(windows) planes, plane order = windows order) -> `[1, Hq, h*w, D]`."""
    from graft_core.components.attention import attention

    kv_heads = k.shape[1]
    p = plan(h, w, tuple(windows), mode, q.device)
    if p.full:
        return attention(q, k, v, kv_heads=kv_heads)
    planes = len(windows)
    b, hk, _, d = k.shape
    kg = k.view(b, hk, planes, h, w, d)
    vg = v.view(b, hk, planes, h, w, d)
    out = torch.empty_like(q)
    for r0, r1, lo, hi, mask in p.bands:
        kb = kg[:, :, :, lo:hi].reshape(b, hk, -1, d)
        vb = vg[:, :, :, lo:hi].reshape(b, hk, -1, d)
        out[:, :, r0 * w:r1 * w] = attention(q[:, :, r0 * w:r1 * w], kb, vb, mask=mask[None, None], kv_heads=kv_heads)
    return out
