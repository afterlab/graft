"""Build a decoder-LLM text encoder from a single file: transformers' text-model class on the meta device from the
family's vendored config with the header's sizes, then the file's tensors assigned through the quant interface
(`components.quant.load_quantized`, so fp8 linears stay fp8 and quantised formats go to the quant lane), never
through transformers' own loaders (its GGUF path dequantises at load). GGUF files are read in Hugging Face names through
`text.gguf` (llama.cpp names translated, blocks kept quantised); a GGUF mmproj file supplies the vision tower.

Truncation: only the decoder layers a recipe's taps need are built (`layers`); deeper layers, `lm_head` and Qwen3.5's
multi-token-prediction head are not read, and a VL file's vision tower only when pictures are encoded
(`TextEncoder.ensure_vision`, `vision.towers.attach`). A file without the final norm (an export that stops
at the unnormalised last layer) gets an identity norm.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch import nn

from graft_core.configs import load_config
from graft_core.loading.storage import storage_dtype
from graft_core.text.registry import FAMILIES, EncoderInfo, inspect


class TextEncoder(nn.Module):
    """A decoder-LLM encoder: the transformers text model (`model`) and what the runtime needs to drive it."""

    def __init__(self, model: nn.Module, info: EncoderInfo, built: int, compute_dtype: torch.dtype, source: str | Path | None = None):
        super().__init__()
        self.model = model
        self.info = info
        self.built = built  # decoder layers present (info.layers is the file's full depth)
        self.compute_dtype = compute_dtype
        self.source = None if source is None else str(source)  # the file (a VL tower is read from it when pictures come)
        self.visual: nn.Module | None = None  # the VL vision tower once attached (vision.towers.attach)
        self.vision_policy = "auto"  # auto: attach the tower on the first picture; off: pictures are refused
        self.vision_file: str | None = None  # a separate vision file (a GGUF mmproj) the tower is read from instead

    def ensure_vision(self) -> "TextEncoder":
        """Attach the file's vision tower if it is not loaded yet (`vision_policy` auto) and return self."""
        if self.visual is None:
            if self.vision_policy == "off":
                raise ValueError("this text encoder was loaded with vision off; set vision to auto to encode pictures")
            if not self.info.vision and not self.vision_file:
                raise ValueError(f"{Path(self.source or '').name or 'this encoder'} has no vision tower: pictures need a VL "
                                 f"encoder file that ships one ({self.info.subtype})")
            from graft_core.text.vision.towers import attach

            attach(self, self.vision_file)
        return self

    @property
    def tokenizer_name(self) -> str:
        return self.info.tokenizer


def build_config(info: EncoderInfo, layers: int | None = None) -> Any:
    """The family's transformers config with the header's sizes; `layers` truncates the decoder."""
    import transformers

    from graft_core.components.attention import hf_impl

    fam = FAMILIES[info.family]
    raw = load_config(fam.config)
    if fam.text_key:
        raw = raw[fam.text_key]
    else:
        raw = {k: v for k, v in raw.items() if k != "vision_config"}
    n = info.layers if layers is None else layers
    raw.update(hidden_size=info.hidden, intermediate_size=info.intermediate, num_hidden_layers=n, num_attention_heads=info.heads,
               num_key_value_heads=info.kv_heads, head_dim=info.head_dim, vocab_size=info.vocab, use_cache=False)
    if info.family == "qwen3_5":
        raw.update(info.linear, layer_types=list(info.layer_types[:n]))
        raw.pop("full_attention_interval", None)
    fit_mrope(raw, info.head_dim)
    for key in ("architectures", "torch_dtype", "dtype", "transformers_version", "model_type", "max_window_layers", "use_sliding_window",
                "sliding_window", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings", "mlp_only_layers"):
        raw.pop(key, None)
    config = getattr(transformers, fam.config_class)(**raw)
    config._attn_implementation = hf_impl()
    return config


def fit_mrope(raw: dict[str, Any], head_dim: int) -> None:
    """Scale the multimodal rotary sections (t, h, w) of a config to its rotary width when the head width is not the
    release's (only tiny test models: every release's sections fill its rotary half exactly). Largest remainder."""
    for key in ("rope_parameters", "rope_scaling"):
        rope = raw.get(key)
        if not isinstance(rope, dict) or "mrope_section" not in rope:
            continue
        factor = float(rope.get("partial_rotary_factor", raw.get("partial_rotary_factor", 1.0)))
        half = int(head_dim * factor) // 2
        sections = list(rope["mrope_section"])
        total = sum(sections)
        if total == half or total == 0:
            return
        exact = [s * half / total for s in sections]
        fit = [int(x) for x in exact]
        for i in sorted(range(len(fit)), key=lambda i: fit[i] - exact[i])[: half - sum(fit)]:
            fit[i] += 1
        raw[key] = {**rope, "mrope_section": fit}
        return


def text_state(state: dict[str, Any], info: EncoderInfo, layers: int) -> dict[str, Any]:
    """The file's tensors under the text model's names, only the layers up to `layers`."""
    out = {}
    for key, tensor in state.items():
        if not key.startswith(info.prefix):
            continue
        name = key[len(info.prefix):]
        if name.startswith("layers."):
            if int(name.split(".", 2)[1]) >= layers:
                continue
        elif not (name.startswith("embed_tokens.") or name.startswith("norm.")):
            continue
        out[name] = tensor
    return out


def build(info: EncoderInfo, path: str | Path, *, layers: int | None = None, device: str | torch.device = "cpu",
          storage: torch.dtype | None = None, compute_dtype: torch.dtype = torch.bfloat16, vision: bool = False, kernels: bool = False,
          check: Callable[[], None] | None = None) -> TextEncoder:
    """Build the encoder of `path` (detected as `info`) with `layers` decoder layers (default: all); `vision` also loads
    the file's VL vision tower (otherwise it is attached on the first picture, `TextEncoder.ensure_vision`). `kernels` and
    `check`: see `loading.quant.load_quantized`."""
    import transformers

    from graft_core.components.quant import detect_scheme
    from graft_core.loading.meta import LoadError, empty_module
    from graft_core.loading.quant import load_quantized
    from graft_core.text.gguf import read_header, read_quant_state

    n = info.layers if layers is None else max(1, min(int(layers), info.layers))
    header, meta = read_header(path)
    wanted = {k: v for k, v in header.items() if k in _wanted_keys(info, header, n)}
    detect_scheme(wanted, meta)  # raises UnsupportedFormat naming a format the quant lane has not landed
    config = build_config(info, n)
    fam = FAMILIES[info.family]
    model = empty_module(lambda: getattr(transformers, fam.model_class)(config))
    if not info.has_norm:
        model.norm = nn.Identity()
    parts = [info.prefix + "embed_tokens.", info.prefix + "norm.", *(f"{info.prefix}layers.{i}." for i in range(n))]
    state = text_state(read_quant_state(path, prefixes=parts, kernels=kernels), info, n)
    expected = set(model.state_dict().keys())
    missing, unexpected = sorted(expected - set(state)), sorted(set(state) - expected)
    if missing or unexpected:
        raise LoadError(f"{Path(path).name}: {info.family} encoder state does not match ({len(missing)} missing {missing[:6]}, "
                        f"{len(unexpected)} unexpected {unexpected[:6]})")
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=storage, kernels=kernels, check=check)
    model = model.eval().requires_grad_(False)
    encoder = TextEncoder(model, replace(info), n, compute_dtype, source=path)
    if vision:
        encoder.ensure_vision()
    return encoder


def _wanted_keys(info: EncoderInfo, header: dict[str, Any], layers: int) -> set[str]:
    keep = set()
    for key in header:
        if not key.startswith(info.prefix):
            continue
        name = key[len(info.prefix):]
        if name.startswith("layers."):
            if int(name.split(".", 2)[1]) < layers:
                keep.add(key)
        elif name.startswith(("embed_tokens.", "norm.")):
            keep.add(key)
    return keep


def load_file(path: str | Path, *, prefer: str | None = None, layers: int | None = None, device: str | torch.device = "cpu",
              storage: str = "auto", vision: bool = False) -> TextEncoder:
    """Detect and build in one call (`storage`: a `loading.storage.storage_dtype` label)."""
    info = inspect(path, prefer=prefer)
    return build(info, path, layers=layers, device=device, storage=storage_dtype(storage), vision=vision)
