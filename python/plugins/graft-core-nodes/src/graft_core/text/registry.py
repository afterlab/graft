"""Decoder-LLM text encoders: the encoder families the runtime builds from transformers classes, header detection
(family, layout, sizes, storage) and the recipe registry family lanes register their recipes in.

Families: `qwen3` (Qwen3 LLMs), `qwen3_vl` (Qwen3-VL language model), `qwen2_5_vl` (Qwen2.5-VL language model),
`qwen3_5` (Qwen3.5, hybrid: Gated DeltaNet linear-attention layers with a full-attention layer every fourth), `qwen4_moe` (Qwen4: Qwen3.5's
layers with hyper-connections instead of the pre-norms, a mixture of experts in every layer, sparse attention with an indexer and an n-gram
embedding; a language model of the assistant, never a text encoder of a picture model). Sizes
come from the header (layer count, widths, heads from the q/k norms or the projections); everything else (RoPE
base and sections, norm epsilon) from the vendored release config of the family (`configs/<family>/config.json`).

Layouts (`EncoderInfo.layout`): `hf` (`model.layers.*`, the LLM releases and most single-file text encoders),
`vl` (`model.language_model.*` with `model.visual.*`, transformers 5 VL checkpoints), `vl_legacy` (`model.layers.*` with
`visual.*` or `model.visual.*`), `bare` (no prefix) and `prefixed` (any other prefix before `embed_tokens`). `lm_head`, the vision tower
and Qwen3.5's multi-token-prediction head are never part of the encoder.
"""

from __future__ import annotations

import json
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import graft as g

from graft_core import owners
from graft_core.text.spec import EncoderSpec, Recipe


@dataclass(frozen=True)
class EncoderFamily:
    id: str
    title: str
    model_class: str  # transformers text-model class (built on the meta device)
    config_class: str
    config: str  # vendored release config folder
    text_key: str | None  # sub-config holding the language model ("text_config"), None = top level
    tokenizer: str  # graft_core.text.tokenize name
    short: str  # subtype prefix
    hybrid: bool = False  # linear-attention layers: prompts are encoded one at a time


FAMILIES: dict[str, EncoderFamily] = {f.id: f for f in (
    EncoderFamily("qwen3", "Qwen3", "Qwen3Model", "Qwen3Config", "qwen3", None, "qwen3", "qwen3"),
    EncoderFamily("qwen3_vl", "Qwen3-VL", "Qwen3VLTextModel", "Qwen3VLTextConfig", "qwen3-vl", "text_config", "qwen3_vl", "qwen3vl"),
    EncoderFamily("qwen2_5_vl", "Qwen2.5-VL", "Qwen2_5_VLTextModel", "Qwen2_5_VLTextConfig", "qwen2.5-vl", None, "qwen2_5_vl", "qwen25vl"),
    EncoderFamily("qwen3_5", "Qwen3.5", "Qwen3_5TextModel", "Qwen3_5TextConfig", "qwen3.5", "text_config", "qwen3_5", "qwen35",
                  hybrid=True),
    EncoderFamily("qwen4_moe", "Qwen4", "Qwen4MoeTextModel", "Qwen4MoeTextConfig", "qwen4", "text_config", "qwen3_5", "qwen4moe", hybrid=True),
)}
QWEN4 = "qwen4"  # EncoderInfo.meta key of Qwen4's sizes that Qwen3.5 does not have (experts, hyper-connections, PLE, indexer)

# (family, layers, hidden) -> size label of the subtype; other sizes get "<layers>l<hidden>".
SIZES = {
    ("qwen3", 28, 1024): "06b", ("qwen3", 28, 2048): "1.7b", ("qwen3", 36, 2560): "4b", ("qwen3", 36, 4096): "8b",
    ("qwen3", 40, 5120): "14b", ("qwen3", 64, 5120): "32b",
    ("qwen3_vl", 28, 2048): "2b", ("qwen3_vl", 36, 2560): "4b", ("qwen3_vl", 36, 4096): "8b", ("qwen3_vl", 64, 5120): "32b",
    ("qwen2_5_vl", 36, 2048): "3b", ("qwen2_5_vl", 28, 3584): "7b", ("qwen2_5_vl", 64, 5120): "32b", ("qwen2_5_vl", 80, 8192): "72b",
    ("qwen3_5", 24, 1024): "0.8b", ("qwen3_5", 24, 2048): "2b", ("qwen3_5", 32, 2560): "4b", ("qwen3_5", 32, 4096): "9b",
    ("qwen3_5", 64, 5120): "27b",  # Qwen3.5 and Qwen3.8
    ("qwen4_moe", 40, 2048): "35b-a3b",
}
H3_META = "minimax_h3_te"  # safetensors metadata of the MiniMax H3 encoder export (truncated, unnormalised output)


class NotAnEncoder(g.ModelLoadError, ValueError):
    """The header is not a decoder-LLM text encoder the runtime knows."""


@dataclass
class EncoderInfo:
    """What a header says about a decoder-LLM encoder file (no tensor data read)."""

    family: str
    layout: str
    prefix: str  # text-model prefix in the file ("model.", "model.language_model.", ...)
    layers: int
    hidden: int
    vocab: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    has_norm: bool  # False: the file stops before the final norm (its output is the unnormalised last layer)
    vision: bool
    lm_head: bool
    storage: str  # dominant storage of the projection weights: bf16, fp16, fp8_e4m3fn, int8, ...
    quant: str | None  # comfy_quant, scaled_fp8, ... (formats the quant lane reads), None for plain dtypes
    linear: dict[str, int] = field(default_factory=dict)  # Qwen3.5 Gated DeltaNet widths
    layer_types: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)  # recognised metadata (minimax_h3_te)
    ignored: list[str] = field(default_factory=list)  # tensors that are not part of the encoder (vision, lm_head, mtp)

    @property
    def subtype(self) -> str:
        fam = FAMILIES[self.family]
        if self.family == "qwen3_vl" and self.hidden == 5120 and (not self.has_norm or self.meta.get(H3_META)):
            return "qwen3vl_32b_h3"
        size = SIZES.get((self.family, self.layers, self.hidden), f"{self.layers}l{self.hidden}")
        return f"{fam.short}_{size}"

    @property
    def tokenizer(self) -> str:
        return FAMILIES[self.family].tokenizer

    @property
    def hybrid(self) -> bool:
        return FAMILIES[self.family].hybrid


def _shape(info: Any) -> tuple[int, ...]:
    shape = getattr(info, "shape", None)
    if shape is None and isinstance(info, (tuple, list)):
        shape = info[1]
    return tuple(shape or ())


def _dtype(info: Any) -> str:
    return str(getattr(info, "dtype", None) or (info[0] if isinstance(info, (tuple, list)) else ""))


_STORAGE = {"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8_e4m3fn", "F8_E5M2": "fp8_e5m2", "I8": "int8", "U8": "uint8"}


def detect(header: dict[str, Any], meta: dict[str, Any] | None = None, *, prefer: str | None = None) -> EncoderInfo:
    """Family, layout and sizes from a header (`state_dict.read_header` values or `(dtype, shape)` pairs). `prefer`: an
    encoder family to use when the header cannot tell it from another (a Qwen3-VL language model stored without its
    vision tower has exactly Qwen3's tensors)."""
    meta = dict(meta or {})
    embeds = [k for k in header if k.endswith("embed_tokens.weight") and "visual" not in k and not k.startswith("mtp.")]
    if not embeds:
        raise NotAnEncoder("no embed_tokens.weight: not a decoder-LLM text encoder")
    embed = min(embeds, key=len)
    prefix = embed[: -len("embed_tokens.weight")]
    text = {k[len(prefix):]: v for k, v in header.items() if k.startswith(prefix) and not _foreign(k[len(prefix):])}
    ignored = sorted(k for k in header if k not in {prefix + t for t in text})
    vision = any(".visual." in f".{k}" for k in header)
    lm_head = any(k.endswith("lm_head.weight") for k in header)
    layer_ids = sorted({int(m.group(1)) for k in text for m in [re.match(r"layers\.(\d+)\.", k)] if m})
    if not layer_ids:
        raise NotAnEncoder(f"no decoder layers under {prefix!r}")
    layers = layer_ids[-1] + 1
    if layer_ids != list(range(layers)):
        raise NotAnEncoder(f"decoder layers under {prefix!r} are not numbered 0..{layers - 1}")
    if "layers.0.pre_feedforward_layernorm.weight" in text:
        raise NotAnEncoder("a Gemma model (text.encoders.gemma), whose layers have the names of Qwen3's and more")
    vocab, hidden = _shape(text["embed_tokens.weight"])[:2]
    linear_layers = {i for i in layer_ids if f"layers.{i}.linear_attn.in_proj_qkv.weight" in text}
    if "layers.0.attn_hyper_connection.hc_norm.weight" in text:
        family = "qwen4_moe"
    elif linear_layers:
        family = "qwen3_5"
    elif "layers.0.self_attn.q_proj.bias" in text and "layers.0.self_attn.q_norm.weight" not in text:
        family = "qwen2_5_vl"
    elif "layers.0.self_attn.q_norm.weight" in text:
        family = "qwen3_vl" if vision or prefer == "qwen3_vl" else "qwen3"
    else:
        raise NotAnEncoder("decoder layers without q/k norms or q/k/v biases: not a Qwen text encoder")
    full = next(i for i in layer_ids if i not in linear_layers)
    q_out = _shape(text[f"layers.{full}.self_attn.q_proj.weight"])[0]
    k_out = _shape(text[f"layers.{full}.self_attn.k_proj.weight"])[0]
    if f"layers.{full}.self_attn.q_norm.weight" in text:
        head_dim = _shape(text[f"layers.{full}.self_attn.q_norm.weight"])[0]
    else:
        head_dim = 128  # Qwen2.5 language models: hidden / heads is 128 at every size
    gate = 2 if family in ("qwen3_5", "qwen4_moe") else 1  # Qwen3.5 attention projects queries and an output gate together
    qwen4 = _qwen4_sizes(text, layers) if family == "qwen4_moe" else None
    info = EncoderInfo(
        family=family, layout=_layout(prefix, header), prefix=prefix, layers=layers, hidden=int(hidden), vocab=int(vocab),
        intermediate=qwen4["moe_intermediate_size"] if qwen4 else _shape(text["layers.0.mlp.gate_proj.weight"])[0], heads=q_out // (head_dim * gate),
        kv_heads=k_out // head_dim, head_dim=int(head_dim), has_norm=("hyper_connection_mixer.hc_norm.weight" if qwen4 else "norm.weight") in text,
        vision=vision, lm_head=lm_head, storage=_storage_of(text),
        quant=_quant_of(header), ignored=ignored,
        layer_types=tuple("linear_attention" if i in linear_layers else "full_attention" for i in range(layers)),
    )
    if linear_layers:
        i = min(linear_layers)
        nv = _shape(text[f"layers.{i}.linear_attn.in_proj_a.weight"])[0]
        dv = _shape(text[f"layers.{i}.linear_attn.in_proj_z.weight"])[0] // nv
        conv = _shape(text[f"layers.{i}.linear_attn.conv1d.weight"])
        dk = 128  # Qwen3.5 key head width (every release); the key head count follows from the fused projection
        info.linear = {"linear_num_value_heads": nv, "linear_value_head_dim": dv, "linear_key_head_dim": dk,
                       "linear_num_key_heads": (conv[0] - nv * dv) // (2 * dk), "linear_conv_kernel_dim": conv[-1]}
    if qwen4:
        qwen4.update(_qwen4_meta(meta))
        info.meta[QWEN4] = qwen4
    if H3_META in meta:
        raw = meta[H3_META]
        info.meta[H3_META] = json.loads(raw) if isinstance(raw, str) else raw
    return info


def _qwen4_sizes(text: dict[str, Any], layers: int) -> dict[str, Any]:
    """The config values of a Qwen4 header that Qwen3.5's config has not (the rest of its config is the release's)."""
    if "layers.0.mlp.experts.gate_up_proj" in text:
        experts, double, _ = _shape(text["layers.0.mlp.experts.gate_up_proj"])
    else:  # a GGUF file keeps the two halves apart
        experts, width, _ = _shape(text["layers.0.mlp.experts.gate_proj"])
        double = 2 * width
    hc_hidden = _shape(text["layers.0.attn_hyper_connection.hc_norm.weight"])[0]
    lowrank = _shape(text["layers.0.attn_hyper_connection.input_mix_weight_down.weight"])[0]
    ple = [i + 1 for i in range(layers) if f"layers.{i}.ple.key_proj.weight" in text]  # one-indexed, as transformers counts them
    full = next((i for i in range(layers) if f"layers.{i}.self_attn.indexer.index_qk_proj.weight" in text), None)
    out: dict[str, Any] = {"num_experts": int(experts), "moe_intermediate_size": int(double) // 2,
                           "shared_expert_intermediate_size": int(_shape(text["layers.0.mlp.shared_expert.gate_proj.weight"])[0]),
                           "hc_lowrank": int(lowrank), "ple_layer_ids": ple}
    if ple:
        out["ple_embed_dim"] = int(_shape(text[f"layers.{ple[0] - 1}.ple.key_proj.weight"])[1])
    if full is not None:
        width = _shape(text[f"layers.{full}.self_attn.indexer.q_layernorm.weight"])[0]
        out.update(indexer_head_dim=int(width), indexer_n_heads=int(_shape(text[f"layers.{full}.self_attn.indexer.index_qk_proj.weight"])[0]) // int(width) - 1)
    out["hc_count"] = int(hc_hidden) // int(_shape(text["embed_tokens.weight"])[1])
    return out


def _qwen4_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """What a Qwen4 GGUF file's metadata says that its tensors do not: experts per token, the n-gram heads, the end of a text."""
    out: dict[str, Any] = {}
    if (k := meta.get("qwen4exp.expert_used_count")) is not None:
        out["num_experts_per_tok"] = int(k)
    if (sizes := meta.get("qwen4exp.ple.head_vocab_sizes")) is not None:
        out["ngram_vocab_size_base"] = int(sizes[0])  # its first prime: transformers takes the primes from there on
    if (n := meta.get("qwen4exp.ple.ngram_size")) is not None:
        out["ngram_size"] = int(n)
    if (n := meta.get("qwen4exp.ple.heads_per_ngram")) is not None:
        out["heads_per_ngram"] = int(n)
    if (n := meta.get("qwen4exp.ple.conv_kernel")) is not None:
        out["ple_conv_kernel_size"] = int(n)
    if (eos := meta.get("qwen4exp.ple.eos_token_id")) is not None:
        out["eos_token_id"] = int(eos)
    if (top := meta.get("qwen4exp.attention.indexer.top_k")) is not None:
        out["indexer_budget"] = int(top)
    ratios = [int(r) for r in meta.get("qwen4exp.attention.compress_ratios") or () if r]
    if ratios:
        out["indexer_compress_ratio"] = ratios[0]
    return out


def _foreign(name: str) -> bool:
    """Tensors under the text prefix that are not the language model's (VL legacy files keep lm_head beside it)."""
    return name.startswith(("visual.", "lm_head.", "mtp.", "language_model.")) or ".visual." in f".{name}"


def _layout(prefix: str, header: dict[str, Any]) -> str:
    if prefix.endswith("language_model."):
        return "vl"
    if prefix == "model.":
        return "vl_legacy" if any(k.startswith(("visual.", "model.visual.")) for k in header) else "hf"
    return "bare" if prefix == "" else "prefixed"


def _storage_of(text: dict[str, Any]) -> str:
    counts = Counter(_dtype(v) for k, v in text.items() if k.endswith("_proj.weight") or k.endswith("in_proj_qkv.weight"))
    if not counts:
        return "unknown"
    dtype = counts.most_common(1)[0][0]
    return _STORAGE.get(dtype, dtype.lower())


def _quant_of(header: dict[str, Any]) -> str | None:
    if any(k.endswith(".comfy_quant") for k in header):
        return "comfy_quant"
    if "scaled_fp8" in header or any(k.endswith((".scale_weight", ".weight_scale")) for k in header):
        return "scaled_fp8"
    return None


def inspect(path: str | Path, *, prefer: str | None = None) -> EncoderInfo:
    """`detect` on a file's header (safetensors; GGUF in Hugging Face names through `text.gguf`)."""
    from graft_core.text.gguf import read_header

    header, meta = read_header(path)
    return detect(header, meta, prefer=prefer)


def family_of_subtype(subtype: str) -> str | None:
    """The encoder family a registry subtype names (`qwen3vl_8b` -> `qwen3_vl`)."""
    for fam in sorted(FAMILIES.values(), key=lambda f: -len(f.short)):
        if subtype.startswith(fam.short + "_"):
            return fam.id
    return None


def encoder_spec(info: EncoderInfo, *, max_tap: int | None = None) -> EncoderSpec:
    """The EncoderSpec of a detected file; `max_tap` (0-based layer index) builds only the layers up to it."""
    fam = FAMILIES[info.family]
    return EncoderSpec(id=info.family, hf_class=fam.model_class, config_dir=fam.config, layers=info.layers, hidden=info.hidden,
                       vocab=info.vocab, tokenizer=fam.tokenizer, max_tap=max_tap)


def needed_layers(recipe: Recipe, layers: int) -> int:
    """How many decoder layers a recipe's taps need of a model with `layers` layers (hidden-state indexing: 0 is the
    embedding output, i the output of layer i - 1, `layers` the final norm's unless the tap is pre-norm)."""
    return max(resolve_tap(t, layers) for t in recipe.taps.layers) if recipe.taps.layers else layers


def resolve_tap(index: int, layers: int) -> int:
    k = index + layers + 1 if index < 0 else index
    if not 0 <= k <= layers:
        raise ValueError(f"tap {index} is outside the {layers + 1} hidden states of a {layers}-layer encoder")
    return k


_lock = threading.RLock()
_recipes: dict[str, Recipe] = {}


def register_recipe(recipe: Recipe) -> Recipe:
    """Register a family's recipe by id (at import). The id starts with your plugin's or your package's name; the same id twice is an error
    unless it is the same recipe."""
    with _lock:
        known = _recipes.get(recipe.id)
        owners.claim("text recipe", recipe.id, same=known == recipe)
        if known is not None and known is not recipe and known != recipe:
            raise ValueError(f"text recipe {recipe.id!r} is registered twice")
        _recipes[recipe.id] = recipe
    return recipe


def get_recipe(recipe_id: str) -> Recipe:
    with _lock:
        recipe = _recipes.get(recipe_id)
    if recipe is None:
        raise LookupError(f"no text recipe {recipe_id!r} is registered")
    return recipe


def recipes() -> list[Recipe]:
    with _lock:
        return list(_recipes.values())
