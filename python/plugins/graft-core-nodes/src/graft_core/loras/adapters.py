"""Adapter math (node-catalog.md 4.5): the weight change of one adapter, in float32.

| Kind | Tensors | Delta |
|---|---|---|
| lora (LoCon) | down `[r, in(, k, k)]`, up `[out, r(, 1, 1)]` | `up @ down * alpha / r` |
| locon_tucker | down `[r, in, 1, 1]`, mid `[r, r, k, k]`, up `[out, r, 1, 1]` | `up x mid x down * alpha / r` |
| loha | w1a `[out, r]`, w1b `[r, in*k*k]`, w2a, w2b (+ Tucker t1, t2 `[r, r, k, k]`) | `(w1a @ w1b) * (w2a @ w2b) * alpha / r` |
| lokr | w1 or w1a @ w1b, w2 or w2a @ w2b or Tucker (t2, w2a, w2b) | `kron(w1, w2) * alpha / r` (`r` of a factorised side, else 1) |
| diff | diff `[out, in(, k, k)]` (+ diff_b) | `diff` |
| bias | diff_b `[out]` alone (distillation files that train biases or norms only) | none (bias delta only) |
| oft (LyCORIS diag-OFT, kohya OFT) | oft_blocks `[n, b, b]` (+ rescale `[out, 1..]`) | `R^T W - W` per block of b output rows |
| boft (LyCORIS butterfly OFT) | oft_blocks `[m, n, b, b]` (+ rescale) | `butterfly(W) - W`, m butterfly stages |
| glora (LyCORIS GLoRA) | a1 `[in, r]`, a2 `[r, in]`, b1 `[out, r]`, b2 `[r, in]` | `(W a1 a2 + b1 b2) * alpha / r` |

OFT, BOFT and GLoRA are *weight-dependent*: their change is a function of the base weight (`weight_delta(W, strength)`),
so they merge (or, on a side path, use the dequantised weight) and cannot be stacked into one low-rank side term. OFT's
rotation is the Cayley map `R = (I + Q)(I - Q)^-1` of the skew part `Q = B - B^T` of each block, its norm capped at
`alpha * out` (the constraint LyCORIS and kohya store as `alpha`); strength s interpolates `s R + (1 - s) I` (per
butterfly stage for BOFT), so strength 0 is the base weight exactly. Formulas from the OFT / BOFT / GLoRA papers and
the LyCORIS module definitions (Apache-2.0), written here without copying code.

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
    """One module's patch from a LoRA file, of any kind, and the weight change it makes."""

    kind: str  # lora | locon_tucker | loha | lokr | diff | bias | oft | boft | glora
    tensors: Mapping[str, torch.Tensor]  # normalised suffix -> tensor (CPU, file dtype)

    def get(self, suffix: str, device: str | torch.device | None = None) -> torch.Tensor | None:
        t = self.tensors.get(suffix)
        return None if t is None else t.to(device, F32)

    @property
    def dora(self) -> torch.Tensor | None:
        return self.tensors.get("dora_scale")

    @property
    def weight_dependent(self) -> bool:
        return self.kind in WEIGHT_DEPENDENT

    @property
    def rank(self) -> int | None:
        if self.kind == "glora":
            return int(min(self.tensors["a1.weight"].shape[0], self.tensors["a1.weight"].shape[1]))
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
        if self.kind in ("oft", "boft") or alpha is None or rank is None or (self.kind == "glora" and float(alpha) == 0):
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
        if self.kind == "bias":
            return (int(t["diff_b"].shape[0]), 1)
        if self.kind in ("oft", "boft"):
            blocks = t["oft_blocks"]
            return (int(blocks.shape[-3] * blocks.shape[-1]), -1)  # columns: whatever the weight has
        if self.kind == "glora":
            b1, b2 = _glora_b(t)
            return (int(b1.shape[0]), int(b2.shape[1]), *b2.shape[2:])
        return tuple(t["diff"].shape)

    def low_rank(self, device: str | torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        """(down, up, mid) in float32 for lora / locon_tucker without DoRA; None for the other kinds."""
        if self.kind not in ("lora", "locon_tucker") or self.dora is not None:
            return None
        return self.get("lora_down.weight", device), self.get("lora_up.weight", device), self.get("lora_mid.weight", device)

    def delta(self, device: str | torch.device | None = None) -> torch.Tensor:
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
        elif self.kind == "bias":
            d = torch.zeros(self.delta_shape, dtype=F32, device=device)
        elif self.kind in WEIGHT_DEPENDENT:
            raise ValueError(f"a {self.kind} adapter's change depends on the base weight: use weight_delta")
        else:
            d = g("diff")
        return d * self.scale

    def weight_delta(self, weight: torch.Tensor, strength: float, device: str | torch.device | None = None) -> torch.Tensor:
        """The change `W' - W` in float32 for `weight` (any shape whose first axis is the output) at `strength`
        (weight-dependent kinds; strength is folded in, unlike `delta`)."""
        w = weight.to(device if device is not None else weight.device, F32)
        if strength == 0.0:
            return torch.zeros_like(w)
        if self.kind == "oft":
            return _oft_delta(w, self.get("oft_blocks", w.device), self._rescale(w.device), self._constraint(w), strength)
        if self.kind == "boft":
            return _boft_delta(w, self.get("oft_blocks", w.device), self._rescale(w.device), self._constraint(w), strength)
        if self.kind == "glora":
            a1, a2 = _glora_a(self.tensors, w.shape[1] if w.dim() > 1 else 1)
            b1, b2 = _glora_b(self.tensors)
            a1, a2, b1, b2 = (x.to(w.device, F32).flatten(1) for x in (a1, a2, b1, b2))
            flat = w.reshape(w.shape[0], -1) if w.dim() == 2 else w
            if w.dim() > 2:
                wa = torch.einsum("oi...,ij->oj...", torch.einsum("oi...,ij->oj...", w, a1), a2)
            else:
                wa = (flat @ a1) @ a2
            return (wa + (b1 @ b2).reshape(w.shape)) * (self.scale * strength)
        return self.delta(w.device).reshape(w.shape) * strength

    def _rescale(self, device) -> torch.Tensor | None:
        r = self.tensors.get("rescale")
        return None if r is None else r.to(device, F32)

    def _constraint(self, w: torch.Tensor) -> float:
        alpha = self.tensors.get("alpha")
        return 0.0 if alpha is None else float(alpha) * int(w.shape[0])

    def bias_delta(self, device: str | torch.device | None = None) -> torch.Tensor | None:
        return self.get("diff_b", device)


WEIGHT_DEPENDENT = ("oft", "boft", "glora")


def cayley(blocks: torch.Tensor, constraint: float) -> torch.Tensor:
    """`(I + Q)(I - Q)^-1` per block for the skew part `Q = B - B^T` (norm capped at `constraint` when it is > 0)."""
    q = blocks - blocks.transpose(-1, -2)
    if constraint > 0:
        norm = torch.linalg.vector_norm(q) + 1e-8
        if norm > constraint:
            q = q * (constraint / norm)
    eye = torch.eye(q.shape[-1], dtype=q.dtype, device=q.device).expand_as(q)
    return (eye + q) @ torch.linalg.inv(eye - q)


def _oft_delta(w: torch.Tensor, blocks: torch.Tensor, rescale, constraint: float, s: float) -> torch.Tensor:
    """Diagonal OFT: block k of the output rows becomes `R_k^T W_k` (strength: `s R + (1 - s) I`), times rescale."""
    n, b, _ = blocks.shape
    r = cayley(blocks, constraint)
    eye = torch.eye(b, dtype=F32, device=w.device)
    r = s * r + (1 - s) * eye
    rows = w.reshape(n, b, -1)
    out = torch.einsum("knm,knc->kmc", r, rows).reshape(w.shape)
    if rescale is not None:
        out = out * rescale.reshape(-1, *[1] * (w.dim() - 1))
    return out - w


def _boft_delta(w: torch.Tensor, blocks: torch.Tensor, rescale, constraint: float, s: float) -> torch.Tensor:
    """Butterfly OFT: m stages; stage i pairs rows 2^i * b/2 apart into blocks of b and rotates each by `R_i`."""
    m, _n, b, _ = blocks.shape
    half = b // 2
    r = cayley(blocks, constraint)
    eye = torch.eye(b, dtype=F32, device=w.device)
    x = w.reshape(w.shape[0], -1)
    for i in range(m):
        ri = s * r[i] + (1 - s) * eye
        k = (2 ** i) * half
        x = x.unflatten(0, (-1, 2, k)).transpose(1, 2).flatten(0, 2).unflatten(0, (-1, b))  # butterfly permutation
        x = torch.einsum("bij,bjc->bic", ri, x)
        x = x.flatten(0, 1).unflatten(0, (-1, k, 2)).transpose(1, 2).flatten(0, 2)  # and back
    out = x.reshape(w.shape)
    if rescale is not None:
        out = out * rescale.reshape(-1, *[1] * (w.dim() - 1))
    return out - w


def _glora_a(t: Mapping[str, torch.Tensor], cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """GLoRA's input-side pair as (`[in, r]`, `[r, in]`) whatever order the file stores (LyCORIS 2+ writes a1 `[in, r]`)."""
    a1, a2 = t["a1.weight"].flatten(1), t["a2.weight"].flatten(1)
    if a1.shape[0] == cols and a2.shape[1] == cols and a1.shape[1] == a2.shape[0]:
        return a1, a2
    return a2.T, a1.T  # early layout: a1 [r, in], a2 [in, r]


def _glora_b(t: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """GLoRA's output-side pair as (`[out, r]`, `[r, in]`): LyCORIS 2+ writes b1 `[out, r]`, b2 `[r, in]`."""
    b1, b2 = t["b1.weight"], t["b2.weight"]
    if b1.flatten(1).shape[1] == b2.shape[0]:
        return b1.flatten(1), b2
    return b2.flatten(1), b1  # early layout: b1 [r, in], b2 [out, r]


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
