"""The toy architecture: a pixel-space x0 denoiser small enough to run anywhere in seconds.

It is not trained. `tools/make_weights.py` writes fixed weights: a depthwise smoothing filter followed by a
per-pixel colour MLP fitted to a saturating palette curve, so repeated denoising grows smooth colour fields out of
noise. That is enough to show every piece a real architecture needs: a weights file the registry recognises, a
loader that keeps the storage format (bf16, fp8 or GGUF Q8_0), a sampler loop with progress, previews and cancel,
and a LoRA applied as a side path at call time.

State dict (torch order):
    smooth.weight      [3, 1, k, k]   depthwise smoothing kernel
    mix.in.weight      [hidden, 3]    mix.in.bias  [hidden]
    mix.mid.weight     [hidden, hidden]  mix.mid.bias [hidden]
    mix.out.weight     [3, hidden]    mix.out.bias [3]
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F
from torch import nn

Q8_BLOCK = 32  # GGUF Q8_0: blocks of 32 int8 values with one fp16 scale (34 bytes)


class StoredLinear(nn.Module):
    """A linear layer whose weight keeps its file storage: a float tensor in any dtype (bf16, fp8 e4m3fn, ...)
    cast to the compute dtype per call, or GGUF Q8_0 blocks (uint8 rows) dequantised per call. Quantised weights
    are never expanded in memory. `lora` holds side-path adapters installed for one call (see `loras`)."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, *, q8_shape: tuple[int, int] | None = None):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = None if bias is None else nn.Parameter(bias.float(), requires_grad=False)
        self.q8_shape = q8_shape
        self.lora: list[tuple[torch.Tensor, torch.Tensor, float]] = []

    @property
    def out_features(self) -> int:
        return self.q8_shape[0] if self.q8_shape else self.weight.shape[0]

    @property
    def in_features(self) -> int:
        return self.q8_shape[1] if self.q8_shape else self.weight.shape[1]

    def dense_weight(self) -> torch.Tensor:
        if self.q8_shape is None:
            return self.weight.float()
        rows, cols = self.q8_shape
        raw = self.weight.view(rows, cols // Q8_BLOCK, 2 + Q8_BLOCK)
        scale = raw[..., :2].contiguous().view(torch.float16).float()  # [rows, blocks, 1]
        q = raw[..., 2:].contiguous().view(torch.int8).float()  # [rows, blocks, 32]
        return (q * scale).reshape(rows, cols)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.dense_weight(), self.bias)
        for down, up, scale in self.lora:
            y = y + scale * F.linear(F.linear(x, down), up)
        return y


class ToyDenoiser(nn.Module):
    def __init__(self, smooth: torch.Tensor, mix: dict[str, StoredLinear]):
        super().__init__()
        self.register_buffer("smooth", smooth.float())
        self.mix = nn.ModuleDict(mix)

    @property
    def hidden(self) -> int:
        return self.mix["out"].in_features

    def forward(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        """x0 estimate of a noisy image x ([B, 3, H, W], about 0..1 plus noise of size sigma)."""
        k = self.smooth.shape[-1]
        h = x
        for _ in range(1 + int(round(2 * min(sigma, 2.0)))):  # noisier input, more smoothing
            h = F.conv2d(F.pad(h, (k // 2,) * 4, mode="reflect"), self.smooth, groups=3)
        c = h.movedim(1, -1)
        c = F.silu(self.mix["in"](c))
        c = F.silu(self.mix["mid"](c))
        return self.mix["out"](c).movedim(-1, 1)


@contextmanager
def loras(module: ToyDenoiser, patches: list[tuple[torch.Tensor, torch.Tensor, float]]) -> Iterator[None]:
    """Install LoRA side paths on `mix.out` for one call and always take them off again, so the shared base
    module is unchanged for the next node (which may use the same weights without the LoRA)."""
    target = module.mix["out"]
    target.lora = list(patches)
    try:
        yield
    finally:
        target.lora = []


def device_of(module: nn.Module) -> torch.device:
    return next(iter(module.state_dict().values())).device
