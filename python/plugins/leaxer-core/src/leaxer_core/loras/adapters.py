"""Adapter math (node-catalog.md 4.5): the weight change of one adapter, in float32.

| Kind | Tensors | Delta |
|---|---|---|
| lora (LoCon) | down `[r, in(, k, k)]`, up `[out, r(, 1, 1)]` | `up @ down * alpha / r` |
| locon_tucker | down `[r, in, 1, 1]`, mid `[r, r, k, k]`, up `[out, r, 1, 1]` | `up x mid x down * alpha / r` |
| loha | w1a `[out, r]`, w1b `[r, in*k*k]`, w2a, w2b (+ Tucker t1, t2 `[r, r, k, k]`) | `(w1a @ w1b) * (w2a @ w2b) * alpha / r` |
| lokr | w1 or w1a @ w1b, w2 or w2a @ w2b or Tucker (t2, w2a, w2b) | `kron(w1, w2) * alpha / r` (`r` of a factorised side, else 1) |
| diff | diff `[out, in(, k, k)]` (+ diff_b) | `diff` |

`dora_scale` (DoRA magnitude) rescales the merged weight: `W' = m * (W + dW) / ||W + dW||`, the norm taken per
output row when `m` has one value per output (`[out, 1]`), else per input column (`[1, in]`), as LyCORIS
and PEFT do; strength then interpolates `W + s * (W' - W)`. Plain LoRA and LoCon also expose their low-rank
factors, so a side path can run them as `up(down(x))` without ever forming the delta.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as F

F32 = torch.float32


@dataclass
class Adapter:
    kind: str  # lora | locon_tucker | loha | lokr | diff
    tensors: Mapping[str, torch.Tensor]  # normalised suffix -> tensor (CPU, file dtype)

    def get(self, suffix: str, device=None) -> torch.Tensor | None:
        t = self.tensors.get(suffix)
        return None if t is None else t.to(device, F32)

    @property
    def dora(self) -> torch.Tensor | None:
        return self.tensors.get("dora_scale")

    @property
    def rank(self) -> int | None:
        if self.kind in ("lora", "locon_tucker"):
            return int(self.tensors["lora_down.weight"].shape[0])
        if self.kind == "loha":
            return int(self.tensors["hada_w1_b"].shape[0])
        if self.kind == "lokr":
            for side in ("lokr_w1_b", "lokr_w2_b"):
                if side in self.tensors:
                    return int(self.tensors[side].shape[0])
        return None

    @property
    def scale(self) -> float:
        """`alpha / rank` when the file has an alpha and the kind is factorised, else 1."""
        alpha, rank = self.tensors.get("alpha"), self.rank
        if alpha is None or rank is None:
            return 1.0
        return float(alpha) / rank

    @property
    def out_rows(self) -> int:
        return int(self.delta_shape[0])

    @property
    def delta_shape(self) -> tuple[int, ...]:
        """Shape of the delta as the adapter itself describes it (a conv delta keeps its kernel dims)."""
        t = self.tensors
        if self.kind == "lora":
            down, up = t["lora_down.weight"].shape, t["lora_up.weight"].shape
            return (up[0], *down[1:])
        if self.kind == "locon_tucker":
            down, mid, up = t["lora_down.weight"].shape, t["lora_mid.weight"].shape, t["lora_up.weight"].shape
            return (up[0], down[1], *mid[2:])
        if self.kind == "loha":
            cols = t["hada_w1_b"].shape[1]
            if "hada_t1" in t:  # Tucker form: w1a is [r, out]
                return (t["hada_w1_a"].shape[1], cols, *t["hada_t1"].shape[2:])
            return (t["hada_w1_a"].shape[0], cols)
        if self.kind == "lokr":
            a, b = _lokr_side(t, 1), _lokr_side(t, 2)
            return (a[0] * b[0], a[1] * b[1], *b[2:])
        return tuple(t["diff"].shape)

    def low_rank(self, device=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        """(down, up, mid) in float32 for lora / locon_tucker without DoRA; None for the other kinds."""
        if self.kind not in ("lora", "locon_tucker") or self.dora is not None:
            return None
        return self.get("lora_down.weight", device), self.get("lora_up.weight", device), self.get("lora_mid.weight", device)

    def delta(self, device=None) -> torch.Tensor:
        """The weight change in float32 with `alpha / rank` applied, in `delta_shape` (no strength, no DoRA)."""
        g = lambda s: self.get(s, device)  # noqa: E731
        if self.kind == "lora":
            down, up = g("lora_down.weight"), g("lora_up.weight")
            if down.dim() == 4:
                if up.shape[2:] != (1, 1):
                    raise ValueError(f"LoCon up weight must be 1x1, got {tuple(up.shape)}")
                d = (up.flatten(1) @ down.flatten(1)).reshape(up.shape[0], *down.shape[1:])
            else:
                d = up @ down
        elif self.kind == "locon_tucker":
            d = _tucker(g("lora_mid.weight"), g("lora_down.weight").flatten(1), g("lora_up.weight").flatten(1).T)
        elif self.kind == "loha":
            if "hada_t1" in self.tensors:
                m1 = _tucker(g("hada_t1"), g("hada_w1_b"), g("hada_w1_a"))
                m2 = _tucker(g("hada_t2"), g("hada_w2_b"), g("hada_w2_a"))
            else:
                m1, m2 = g("hada_w1_a") @ g("hada_w1_b"), g("hada_w2_a") @ g("hada_w2_b")
            d = m1 * m2
        elif self.kind == "lokr":
            w1 = g("lokr_w1") if "lokr_w1" in self.tensors else g("lokr_w1_a") @ g("lokr_w1_b")
            if "lokr_w2" in self.tensors:
                w2 = g("lokr_w2")
            elif "lokr_t2" in self.tensors:
                w2 = _tucker(g("lokr_t2"), g("lokr_w2_b"), g("lokr_w2_a"))
            else:
                w2 = g("lokr_w2_a") @ g("lokr_w2_b")
            if w2.dim() == 4:
                w1 = w1[:, :, None, None]
            d = torch.kron(w1.contiguous(), w2.contiguous())
        else:
            d = g("diff")
        return d * self.scale

    def bias_delta(self, device=None) -> torch.Tensor | None:
        return self.get("diff_b", device)


def _tucker(core: torch.Tensor, down: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Tucker reconstruction: core `[r, r, k, k]`, down `[r, in]`, up `[r, out]` -> `[out, in, k, k]`
    (LyCORIS stores the Tucker up factor of LoHa / LoKr as `[r, out]`; LoCon's `[out, r, 1, 1]` is transposed first)."""
    return torch.einsum("ijkl,jr,ip->prkl", core, down, up)


def _lokr_side(t: Mapping[str, torch.Tensor], n: int) -> tuple[int, ...]:
    if f"lokr_w{n}" in t:
        return tuple(t[f"lokr_w{n}"].shape)
    a, b = t[f"lokr_w{n}_a"].shape, t[f"lokr_w{n}_b"].shape
    if n == 2 and "lokr_t2" in t:
        return (a[1], b[1], *t["lokr_t2"].shape[2:])
    return (a[0], b[1])


def dora_weight(weight: torch.Tensor, delta: torch.Tensor, magnitude: torch.Tensor) -> torch.Tensor:
    """DoRA: `m * (W + dW) / ||W + dW||` in float32; `weight` and `delta` share a shape."""
    merged = weight + delta
    m = magnitude.to(merged.device, F32)
    if m.shape[0] == merged.shape[0] and m.numel() == merged.shape[0]:
        norm = merged.reshape(merged.shape[0], -1).norm(dim=1).reshape(-1, *[1] * (merged.dim() - 1))
        m = m.reshape(norm.shape)
    else:
        norm = merged.transpose(0, 1).reshape(merged.shape[1], -1).norm(dim=1)
        norm = norm.reshape(1, -1, *[1] * (merged.dim() - 2))
        m = m.reshape(norm.shape)
    return merged * (m / (norm + torch.finfo(F32).eps))


def side_lowrank(x: torch.Tensor, down: torch.Tensor, up: torch.Tensor, mid: torch.Tensor | None, conv: dict | None) -> torch.Tensor:
    """`up(mid(down(x)))` for a linear (`conv` None) or a conv module (`conv` = its stride / padding / dilation)."""
    if conv is None:
        return F.linear(F.linear(x, down), up)
    if mid is None:
        return F.conv2d(F.conv2d(x, down, **conv), up)
    return F.conv2d(F.conv2d(F.conv2d(x, down), mid, **conv), up)


def side_dense(x: torch.Tensor, delta: torch.Tensor, bias: torch.Tensor | None, conv: dict | None) -> torch.Tensor:
    if conv is None:
        return F.linear(x, delta, bias)
    return F.conv2d(x, delta, bias, **conv)
