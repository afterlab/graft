"""FLUX.1 transformers from single files: fp8 (e4m3fn / e5m2), bf16 / fp16 safetensors and GGUF.

The file is read once; reference (BFL) tensor names become diffusers names through diffusers'
`convert_flux_transformer_checkpoint_to_diffusers` (its splits and concatenations act on whole rows, so
fp8 tensors and GGUF block tensors pass through unchanged). The model is built on the meta device from
the vendored dev or schnell config, chosen by the file itself (`guidance_in.*` present = dev), and
`loading.quant.load_quantized` assigns the weights: fp8 linears stay fp8 (`CastLinear`, compute bf16),
GGUF linears stay quantised (diffusers' `GGUFLinear`), and norm scales and biases stored in fp8 are
upcast once to bf16.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

from graft_core.configs import load_config
from graft_core.loading.meta import empty_module
from graft_core.loading.quant import QuantReport, load_quantized
from graft_core.loading.state_dict import open_state_dict, read_header, strip_prefixes

PREFIXES = ("model.diffusion_model.", "diffusion_model.")  # full-checkpoint exports
CONFIGS = {"dev": "flux1-dev", "schnell": "flux1-schnell"}
_QKV = "double_blocks.0.img_attn.qkv.weight"
_HIDDEN = 3072


class UnsupportedTransformer(ValueError):
    """The file is not a FLUX.1 transformer."""


@dataclass(frozen=True)
class FluxFileInfo:
    variant: str  # "dev" | "schnell"
    storage: str  # dominant format of the 2-D weights: "float8_e4m3fn", "bfloat16", "Q8_0", "Q4_K", ...
    formats: dict[str, int]  # format -> tensor count over every tensor in the file
    double_blocks: int
    single_blocks: int
    lineage: str | None = None  # "krea" | "kontext" when the file says so (dev-shaped weights, shapes cannot tell)

    @property
    def arch(self) -> str:
        return f"flux1.{self.lineage or self.variant}"


def detect_lineage(name: str, metadata: dict | None = None) -> str | None:
    """Krea dev and Kontext dev have exactly the shapes of FLUX.1 dev, so only the file name (or the safetensors
    metadata, when a tool wrote one) can tell them apart. Kontext wins when both words appear."""
    texts = [name, *(str(v) for v in (metadata or {}).values() if isinstance(v, str) and len(v) < 256)]
    low = " ".join(texts).lower()
    for word in ("kontext", "krea"):
        if word in low:
            return word
    return None


def inspect_transformer(path: str | Path) -> FluxFileInfo:
    """Header-only facts (variant, storage format, block counts); refuses anything that is not FLUX.1."""
    tensors, metadata = read_header(path)
    table = strip_prefixes(tensors, PREFIXES)
    qkv = table.get(_QKV)
    if qkv is None or tuple(qkv.shape) != (3 * _HIDDEN, _HIDDEN):
        raise UnsupportedTransformer(
            f"{Path(path).name}: no {_QKV} of shape (9216, 3072): not a FLUX.1 transformer"
        )
    doubles = {k.split(".")[1] for k in table if k.startswith("double_blocks.")}
    singles = {k.split(".")[1] for k in table if k.startswith("single_blocks.")}
    if (len(doubles), len(singles)) != (19, 38):
        raise UnsupportedTransformer(f"{len(doubles)} double / {len(singles)} single blocks; FLUX.1 has 19 / 38")
    formats = Counter(_fmt(info.dtype) for info in table.values())
    weights = Counter(_fmt(info.dtype) for k, info in table.items() if len(info.shape) == 2)
    variant = "dev" if any(k.startswith("guidance_in.") for k in table) else "schnell"
    lineage = detect_lineage(Path(path).name, metadata) if variant == "dev" else None
    return FluxFileInfo(variant, weights.most_common(1)[0][0], dict(formats), len(doubles), len(singles), lineage)


def load_transformer(
    path: str | Path,
    *,
    device: str | torch.device,
    compute_dtype: torch.dtype = torch.bfloat16,
    storage: torch.dtype | None = None,
):
    """Load a FLUX.1 transformer keeping the file's storage format (`storage` re-types plain linear weights;
    GGUF blocks stay quantised). Returns `(model, info, report)`."""
    from diffusers import FluxTransformer2DModel
    from diffusers.loaders.single_file_utils import convert_flux_transformer_checkpoint_to_diffusers

    info = inspect_transformer(path)
    state = strip_prefixes(open_state_dict(path), PREFIXES)
    converted = convert_flux_transformer_checkpoint_to_diffusers(state)
    if state:  # the converter pops every key it consumes
        raise UnsupportedTransformer(f"unconverted keys: {sorted(state)[:10]}")
    config = load_config(CONFIGS[info.variant])
    model = empty_module(lambda: FluxTransformer2DModel.from_config(config))
    report: QuantReport = load_quantized(model, converted, device=device, compute_dtype=compute_dtype, storage=storage)
    return model.eval().requires_grad_(False), info, report


# safetensors dtype tags and GGML type names -> the names used in reports.
_FORMATS = {"F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def _fmt(dtype: str) -> str:
    return _FORMATS.get(dtype, dtype)
