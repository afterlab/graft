"""NF4 (bitsandbytes 4-bit) weights for the FLUX transformer: `quantize: nf4`.

The transformer is built as usual (fp8, bf16 or GGUF storage), then the linears of its double and single blocks
(the bulk of the 12 B parameters) are replaced one by one with `bitsandbytes` `Linear4bit` layers (NF4, double
quantisation, bf16 compute): each weight is dequantised to bf16, quantised on the accelerator and moved back to
the host, so the transient footprint is one layer. Embedders, norms and the output projection stay bf16.
Quantisation needs a CUDA device; the module comes back on the CPU, like every loader's result.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

BLOCK_PREFIXES = ("transformer_blocks.", "single_transformer_blocks.")
BYTES_PER_WEIGHT = 0.52  # 4 bits plus the (doubly quantised) block statistics


class Nf4Unavailable(RuntimeError):
    """NF4 needs bitsandbytes and a CUDA device."""


@dataclass
class Nf4Report:
    layers: int = 0
    weights: int = 0  # parameters now stored as NF4

    def summary(self) -> str:
        return f"{self.layers} linears ({self.weights / 1e9:.2f} B weights) quantised to NF4"


def dense_weight(module: nn.Module, dtype: torch.dtype) -> torch.Tensor:
    """The linear's weight as a plain tensor (fp8 cast up, GGUF blocks and QuantWeights dequantised)."""
    from graft_core.components.quant import QuantLinear
    from graft_core.loading.gguf import dequantize

    if isinstance(module, QuantLinear):
        return module.qweight.dense(dtype)
    return dequantize(module.weight.data, dtype)


def quantize_nf4(model: nn.Module, *, compute_dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cuda",
                 prefixes: tuple[str, ...] = BLOCK_PREFIXES) -> Nf4Report:
    """Replace the linears under `prefixes` (default: the FLUX double and single blocks) with NF4 layers (in place);
    the model stays on the CPU."""
    from graft_core.components.quant import QuantLinear

    try:
        import bitsandbytes as bnb
    except ImportError as err:  # pragma: no cover - the plugin environment pins bitsandbytes
        raise Nf4Unavailable("NF4 needs the bitsandbytes package") from err
    if not torch.cuda.is_available():
        raise Nf4Unavailable("NF4 quantisation needs a CUDA device")
    report = Nf4Report()
    for name, child in list(model.named_modules()):
        if not (name.startswith(prefixes) and isinstance(child, (nn.Linear, QuantLinear))):
            continue
        weight = dense_weight(child, compute_dtype)
        bias = None if child.bias is None else nn.Parameter(child.bias.data.to(compute_dtype), requires_grad=False)
        layer = bnb.nn.Linear4bit(child.in_features, child.out_features, bias=bias is not None, compute_dtype=compute_dtype,
                                  compress_statistics=True, quant_type="nf4", device="meta")
        layer.weight = bnb.nn.Params4bit(weight, requires_grad=False, compress_statistics=True, quant_type="nf4")
        layer.bias = bias
        layer.to(device)  # the weight is quantised on its way to the accelerator
        layer.to("cpu")
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, layer)
        report.layers += 1
        report.weights += child.in_features * child.out_features
    if not report.layers:
        raise Nf4Unavailable("no block linears found to quantise")
    return report
