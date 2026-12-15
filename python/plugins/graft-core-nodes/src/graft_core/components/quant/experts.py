"""`QuantExperts`: 3-D mixture-of-experts weights `[num_experts, out, in]` as one QuantWeight per expert."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.quant.spec import QuantBuffers, QuantSpec


class QuantExperts(nn.Module):
    def __init__(self, experts: Sequence[QuantBuffers], compute_dtype: torch.dtype):
        super().__init__()
        self.experts = nn.ModuleList(experts)
        self.compute_dtype = compute_dtype
        n, k = experts[0].shape
        self.shape = (len(experts), n, k)

    def dense(self, expert: int, dtype: torch.dtype | None = None, device: Any = None) -> torch.Tensor:
        return self.experts[expert].dense(dtype or self.compute_dtype, device)

    def dense_all(self, dtype: torch.dtype | None = None, device: Any = None) -> torch.Tensor:
        return torch.stack([self.dense(i, dtype, device) for i in range(len(self.experts))])

    def forward(self, x: torch.Tensor, expert: int) -> torch.Tensor:
        return F.linear(x.to(self.compute_dtype), self.dense(expert, device=x.device))

    @classmethod
    def from_stacked(cls, weight_cls: type[QuantBuffers], spec: QuantSpec, tensors: Mapping[str, torch.Tensor],
                     shape: tuple[int, int, int], compute_dtype: torch.dtype) -> QuantExperts:
        """Split stacked component tensors (leading dimension = experts; per-tensor scalars shared) into experts."""
        e, n, k = shape
        parts = []
        for i in range(e):
            own = {s: (t[i] if t.dim() and t.shape[0] == e else t) for s, t in tensors.items()}
            parts.append(weight_cls(spec, (n, k), own))
        return cls(parts, compute_dtype)
