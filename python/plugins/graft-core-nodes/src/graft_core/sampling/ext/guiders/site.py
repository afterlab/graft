"""Per-thread state of the attention call site (`components.attention.set_hook`) for the guiders.

The hook is installed while at least one guider of a run uses it (`acquire` / `release`, from the guiders'
`install` / `restore`); with none, `attention()` calls its backend directly. During a network call (`forward()`
around it, from the guiders' `model_call` wrappers) it:

- counts the self-attention calls (query and key sequences of the same length, or what the network says with `attention(own=...)`) of the forward: "layer" i is the i-th
  self-attention call (FLUX.1: one per block, double blocks first; UNets: attn1 of each transformer block in order);
  `last_count` is the previous forward's count; `mid` > 0 while a UNet's mid block runs (`watch_mid`);
- `perturb`: (kind, test) replaces the output of the self-attention calls `test(index, site)` accepts: "identity" (each
  token attends only to itself, the output is the values: PAG) or "skip" (the attention adds nothing: zeros, SLG on
  networks that do not take `skip_layers`);
- `pairs`: NAG pairs of batch row ranges (positive rows, their twin rows with the negative context); see `nag()`;
- `capture`: SAG; the key saliency of the first mid-block self-attention call (attention probabilities averaged over
  heads and summed over queries, `[B, S]`) is stored in it.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from typing import Any

import torch

from graft_core.components import attention as call_site

_local = threading.local()


class Site:
    def __init__(self) -> None:
        self.users = 0
        self.previous: Any = None
        self.count = 0
        self.last_count = 0
        self.mid = 0
        self.perturb: tuple[str, Callable[[int, Site], bool]] | None = None
        self.pairs: list[tuple[slice, slice, float, float, float]] | None = None
        self.capture: dict[str, Any] | None = None
        self.nag_hits = 0
        self.perturbed = 0
        self.depth = 0

    def __call__(self, q, k, v, *, mask, causal, scale, run, own=None):
        own = q.shape[-2] == k.shape[-2] if own is None else own
        index = -1
        if own:
            index = self.count
            self.count += 1
        out = None
        if own and self.perturb is not None and self.perturb[1](index, self):
            self.perturbed += 1
            if self.perturb[0] == "identity":
                out = v[..., -q.shape[-2]:, :].clone()  # its own tokens are the last keys (a prefix read before comes first)
            else:
                out = v.new_zeros((*q.shape[:-1], v.shape[-1]))
        if out is None:
            out = run(q, k, v, mask, causal, scale)
        if own and self.mid and self.capture is not None and "saliency" not in self.capture:
            self.capture["saliency"] = saliency(q, k, scale, mask)
        if self.pairs:
            out = self._nag(out, q)
        return out

    def _nag(self, out: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        for a, b, s, tau, alpha in self.pairs or ():
            same = (q[a] == q[b]).all(dim=-1).all(dim=1)  # [rows, S]: tokens the two rows still share
            if not bool(same.any()):
                continue
            z = nag(out[a], out[b], s, tau, alpha)
            m = same[:, None, :, None]
            out[a] = torch.where(m, z, out[a])
            out[b] = torch.where(m, z, out[b])
            self.nag_hits += 1
        return out


def nag(pos: torch.Tensor, neg: torch.Tensor, scale: float, tau: float, alpha: float) -> torch.Tensor:
    """Normalized attention guidance (Chen et al. 2025) on attention outputs `[B, H, S, D]`: extrapolate away from the
    negative branch, z = s z+ - (s - 1) z-, cap each token's L1 norm (over heads x channels) at tau times the positive's,
    then blend z = alpha z + (1 - alpha) z+."""
    p = pos.float()
    z = p * scale - neg.float() * (scale - 1.0)
    n_pos = p.abs().sum(dim=(1, 3), keepdim=True)
    n_z = z.abs().sum(dim=(1, 3), keepdim=True)
    ratio = n_z / n_pos.clamp_min(1e-12)
    z = torch.where(ratio > tau, z * (tau / ratio.clamp_min(1e-12)), z)
    return (z * alpha + p * (1.0 - alpha)).to(pos.dtype)


def saliency(q: torch.Tensor, k: torch.Tensor, scale: float | None, mask: torch.Tensor | None) -> torch.Tensor:
    """Attention probabilities `[B, H, Sq, Sk]` averaged over heads and summed over queries: `[B, Sk]` (float32)."""
    qf, kf = q.float(), k.float()
    logits = (qf @ kf.transpose(-1, -2)) * (scale if scale is not None else qf.shape[-1] ** -0.5)
    if mask is not None:
        logits = logits.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else logits + mask.float()
    return logits.softmax(dim=-1).mean(dim=1).sum(dim=1)


def site() -> Site:
    s = getattr(_local, "site", None)
    if s is None:
        s = _local.site = Site()
    return s


def acquire() -> Site:
    """One more user of the call-site hook on this thread (the hook is installed by the first)."""
    s = site()
    if s.users == 0:
        s.previous = call_site.set_hook(s)
    s.users += 1
    return s


def release() -> None:
    s = site()
    if s.users <= 0:
        return
    s.users -= 1
    if s.users == 0:
        call_site.set_hook(s.previous)
        s.previous, s.perturb, s.pairs, s.capture, s.mid = None, None, None, None, 0


@contextlib.contextmanager
def forward():
    """One network call (the outermost of nested wrappers counts): the self-attention count starts at 0 and is kept as
    `last_count` after it."""
    s = site()
    if s.depth == 0:
        s.count = 0
    s.depth += 1
    try:
        yield s
    finally:
        s.depth -= 1
        if s.depth == 0:
            s.last_count = s.count


@contextlib.contextmanager
def setting(**values: Any):
    """Set site attributes for the duration of a block, then restore them."""
    s = site()
    old = {k: getattr(s, k) for k in values}
    for k, v in values.items():
        setattr(s, k, v)
    try:
        yield s
    finally:
        for k, v in old.items():
            setattr(s, k, v)


def watch_mid(network: Any) -> list[Any]:
    """Forward hooks marking a UNet's mid block (`site().mid`); [] when the network has none. Remove the handles after."""
    block = getattr(network, "mid_block", None)
    if block is None:
        return []

    def enter(*_a):
        site().mid += 1

    def leave(*_a):
        site().mid -= 1

    return [block.register_forward_pre_hook(enter), block.register_forward_hook(leave)]


def layer_test(spec: str, network: Any) -> Callable[[int, Site], bool]:
    """Which self-attention calls a perturbation hits: "auto" (a UNet's mid block, else the middle call of the
    forward), "mid" (the mid block) or a comma list of call indexes (negative: from the end of the forward)."""
    text = str(spec or "auto").strip().lower()
    if text in ("auto", ""):
        if getattr(network, "mid_block", None) is not None:
            return lambda i, s: s.mid > 0
        return lambda i, s: i == s.last_count // 2
    if text == "mid":
        return lambda i, s: s.mid > 0
    try:
        wanted = [int(p) for p in text.replace(" ", "").split(",") if p]
    except ValueError as exc:
        raise ValueError(f"layers: expected auto, mid or a comma list of integers, got {spec!r}") from exc
    if not wanted:
        raise ValueError("layers: no layer given")
    return lambda i, s: any(i == (w if w >= 0 else s.last_count + w) for w in wanted)
