"""`GGUFLinear`: diffusers' GGUF linear layer with a bounded per-call decode.

The weight stays a `GGUFParameter` (raw GGML blocks); each call decodes it straight into the compute dtype a chunk of blocks
at a time (`ggml.dequantize_tensor`), so a call holds the dense weight plus at most `ggml.working_bytes()` of temporaries,
never a float32 copy or whole-weight integer temporaries. `scratch_bytes` is that sum, which the weight streamer's plan
reserves for the largest layer of a block.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from diffusers.quantizers.gguf.utils import GGUFLinear as _Base

from graft_core.loading.gguf import dequantize


@torch.compiler.disable
def gguf_weight(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The per-call decode (kept out of torch.compile, like the other weight dequant helpers)."""
    return dequantize(weight, dtype)


class GGUFLinear(_Base):
    def forward_native(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = gguf_weight(self.weight, self.compute_dtype)
        bias = self.bias.to(self.compute_dtype) if self.bias is not None else None
        return F.linear(inputs, weight, bias)

    def scratch_bytes(self) -> int:
        """Device bytes one call allocates besides its output: the decoded weight and the decode's temporaries."""
        from graft_core.components.quant import ggml

        size = torch.empty((), dtype=self.compute_dtype).element_size()
        return self.in_features * self.out_features * size + ggml.working_bytes()
