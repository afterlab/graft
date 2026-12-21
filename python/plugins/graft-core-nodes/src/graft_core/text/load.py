"""Build a decoder-LLM text encoder from a single file: transformers' text-model class on the meta device from the
family's vendored config with the header's sizes, then the file's tensors assigned through the quant interface
(`components.quant.load_quantized`, so fp8 linears stay fp8 and quantised formats go to the quant lane), never
through transformers' own loaders (its GGUF path dequantises at load). GGUF files are read in Hugging Face names through
`text.gguf` (llama.cpp names translated, blocks kept quantised); a GGUF mmproj file supplies the vision tower.

Qwen4 (`qwen4_moe`): its experts are `components.quant.experts.RoutedExperts` (the file's blocks stay in host memory, the card holds a
cache of them) and its n-gram table stays in host memory as the file's blocks (`HostTable`: the rows a token needs are looked up on the
processor), so neither is a parameter of the model.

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
from graft_core.text.registry import FAMILIES, QWEN4, EncoderInfo, inspect

GLOBALS = ("embed_tokens.", "norm.", "hyper_connection_mixer.")  # the text model's tensors outside its layers (Qwen4 mixes its four streams last)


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
    if info.family == "qwen4_moe":
        sizes = dict(info.meta.get(QWEN4, {}))
        sizes["ple_layer_ids"] = [i for i in sizes.get("ple_layer_ids", ()) if i <= n]
        raw.update(info.linear, **sizes, layer_types=list(info.layer_types[:n]))
        for key in ("intermediate_size", "full_attention_interval", "num_mtp_layers", "mtp_layer_types"):
            raw.pop(key, None)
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
        elif not name.startswith(GLOBALS):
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
    if info.family == "qwen4_moe":  # its n-gram table alone would be 80 GB before it went to the meta device
        with torch.device("meta"):
            model = getattr(transformers, fam.model_class)(config)
        model.rotary_emb = type(model.rotary_emb)(config)  # the frequencies are no weights of the file
    else:
        model = empty_module(lambda: getattr(transformers, fam.model_class)(config))
    if not info.has_norm:
        model.norm = nn.Identity()
    parts = [*(info.prefix + p for p in GLOBALS), *(f"{info.prefix}layers.{i}." for i in range(n))]
    state = text_state(read_quant_state(path, prefixes=parts, kernels=kernels), info, n)
    if info.family == "qwen4_moe":
        _qwen4_parts(model, state, meta, compute_dtype)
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
        elif name.startswith(GLOBALS):
            keep.add(key)
    return keep


class HostTable(nn.Module):
    """An embedding table that never goes to the card (Qwen4's n-gram table, 160 million rows): the file's blocks, or a plain tensor, in host
    memory; the rows asked for are looked up and decoded on the processor, then moved to where the ids are. Not a parameter or buffer, so it
    is not counted as the model's memory either."""

    def __init__(self, table: Any, compute_dtype: torch.dtype):
        super().__init__()
        from graft_core.components.quant.kernels import BlockTable
        from graft_core.loading.gguf import is_quantized

        object.__setattr__(self, "table", BlockTable(table) if is_quantized(table) else table)
        self.compute_dtype = compute_dtype

    @property
    def weight(self) -> torch.Tensor:  # transformers looks up on the device of the weight
        table = self.table
        return table.weight if hasattr(table, "rows") else table

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu()
        table = self.table
        rows = table.rows(flat, self.compute_dtype) if hasattr(table, "rows") else table.index_select(0, flat).to(self.compute_dtype)
        return rows.to(ids.device).reshape(*ids.shape, -1)


QWEN4_NGRAM = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
QWEN4_NGRAM_META = {"layer_multipliers": "qwen4exp.ple.layer_multipliers", "ngram_heads_vocab_sizes": "qwen4exp.ple.head_vocab_sizes",
                    "ngram_heads_offsets": "qwen4exp.ple.head_offsets"}


def _qwen4_parts(model: nn.Module, state: dict[str, Any], meta: dict[str, Any], compute_dtype: torch.dtype) -> None:
    """Take Qwen4's experts and n-gram tables out of `state` into their own modules; the n-gram hashing constants come from the file (a
    GGUF file has them in its metadata) or from transformers (the same numbers when the seed is the release's)."""
    from graft_core.components.quant.experts import RoutedExperts
    from graft_core.loading.meta import LoadError

    act = model.config.hidden_act
    for i, layer in enumerate(model.layers):
        root = f"layers.{i}.mlp.experts."
        if root + "gate_up_proj" in state:
            both = state.pop(root + "gate_up_proj")
            width = both.shape[1] // 2
            if getattr(both, "quant_type", None) is not None:
                from graft_core.text.gguf import _wrap

                raw = both.as_tensor() if hasattr(both, "as_tensor") else both
                gate, up = _wrap(raw[:, :width], both), _wrap(raw[:, width:], both)
            else:
                gate, up = both[:, :width], both[:, width:]
        elif root + "gate_proj" in state:
            gate, up = state.pop(root + "gate_proj"), state.pop(root + "up_proj")
        else:
            raise LoadError(f"Qwen4 layer {i} has no experts in the file")
        layer.mlp.experts = RoutedExperts({"gate": gate, "up": up, "down": state.pop(root + "down_proj")}, act, compute_dtype)
        if layer.ple is None:
            continue
        ngram = layer.ple.ple_embedding
        key = f"layers.{i}.ple.ple_embedding."
        table = state.pop(key + "ngram_embedding.weight", None)
        if table is None:
            raise LoadError(f"Qwen4 layer {i} has no n-gram table in the file")
        if tuple(table.shape[:1]) != (ngram.ngram_embedding.num_embeddings,):
            raise LoadError(f"Qwen4's n-gram table has {table.shape[0]} rows, its hashing {ngram.ngram_embedding.num_embeddings}")
        ngram.ngram_embedding = HostTable(table, compute_dtype)
        computed = {"layer_multipliers": None, "ngram_heads_vocab_sizes": ngram.head_vocab_sizes, "ngram_heads_offsets": ngram.head_offsets}
        for name in QWEN4_NGRAM:
            if key + name in state:
                continue
            value = meta.get(QWEN4_NGRAM_META[name]) or computed[name]
            if value is None:
                from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers

                value = _build_layer_multipliers(ngram.unigram_vocab_size, ngram.ngram_size, ngram.ple_layer_index, ngram.seed)
            state[key + name] = torch.as_tensor(value, dtype=torch.long)


def load_file(path: str | Path, *, prefer: str | None = None, layers: int | None = None, device: str | torch.device = "cpu",
              storage: str = "auto", vision: bool = False) -> TextEncoder:
    """Detect and build in one call (`storage`: a `loading.storage.storage_dtype` label)."""
    info = inspect(path, prefer=prefer)
    return build(info, path, layers=layers, device=device, storage=storage_dtype(storage), vision=vision)
