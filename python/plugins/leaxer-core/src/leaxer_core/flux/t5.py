"""T5-XXL encoder (T5 v1.1) for FLUX: fp16 / bf16 / fp8 safetensors or llama.cpp-style GGUF, kept in
the file's storage format.

GGUF files use llama.cpp tensor names; `map_gguf_names` renames them with the table of
node-catalog.md §4.6 (GGUF dimensions are already in torch order once read). Decoder tensors are
ignored, and so are the extra copies of the relative attention bias some exports put in every block
(T5 has it in block 0 only); both are reported. Loading fails loudly listing every GGUF tensor
without a target and every encoder parameter left unfilled.

Quantised linears become GGUF linears and fp8 / fp16 linears cast per call, so the weights are never
expanded in memory. transformers' gated FFN casts its activations to `wo`'s weight dtype before `wo`
(meant for int8 / fp32 tricks); with fp8 or GGUF storage that cast would destroy the activations, so
the FFN forward is replaced by the same computation without that cast. Everything else (norms,
embeddings, the relative bias) computes in the compute dtype (bf16 by default; fp16 compute
overflows in T5 v1.1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import torch

from leaxer_core.configs import load_config
from leaxer_core.loading.meta import LoadError, empty_module
from leaxer_core.loading.quant import QuantReport, load_quantized
from leaxer_core.loading.state_dict import is_gguf, open_state_dict

SAFETENSORS_PREFIXES = ("text_encoders.t5xxl.transformer.", "t5xxl.transformer.", "transformer.")
_TIED = ("shared.weight", "encoder.embed_tokens.weight")

# llama.cpp T5 tensor name -> T5EncoderModel parameter (node-catalog.md §4.6).
GGUF_T5_MAP: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pattern), target)
    for pattern, target in (
        (r"token_embd\.weight", "shared.weight"),
        (r"enc\.blk\.(\d+)\.attn_norm\.weight", "encoder.block.{0}.layer.0.layer_norm.weight"),
        (r"enc\.blk\.(\d+)\.attn_q\.weight", "encoder.block.{0}.layer.0.SelfAttention.q.weight"),
        (r"enc\.blk\.(\d+)\.attn_k\.weight", "encoder.block.{0}.layer.0.SelfAttention.k.weight"),
        (r"enc\.blk\.(\d+)\.attn_v\.weight", "encoder.block.{0}.layer.0.SelfAttention.v.weight"),
        (r"enc\.blk\.(\d+)\.attn_o\.weight", "encoder.block.{0}.layer.0.SelfAttention.o.weight"),
        (r"enc\.blk\.(0)\.attn_rel_b\.weight", "encoder.block.{0}.layer.0.SelfAttention.relative_attention_bias.weight"),
        (r"enc\.blk\.(\d+)\.ffn_norm\.weight", "encoder.block.{0}.layer.1.layer_norm.weight"),
        (r"enc\.blk\.(\d+)\.ffn_gate\.weight", "encoder.block.{0}.layer.1.DenseReluDense.wi_0.weight"),
        (r"enc\.blk\.(\d+)\.ffn_up\.weight", "encoder.block.{0}.layer.1.DenseReluDense.wi_1.weight"),
        (r"enc\.blk\.(\d+)\.ffn_down\.weight", "encoder.block.{0}.layer.1.DenseReluDense.wo.weight"),
        (r"enc\.output_norm\.weight", "encoder.final_layer_norm.weight"),
    )
)
# Present in some exports, never needed by the encoder.
_GGUF_IGNORED = (re.compile(r"dec\."), re.compile(r"enc\.blk\.(?!0\.)\d+\.attn_rel_b\.weight"))


@dataclass
class T5KeyReport:
    """GGUF -> Hugging Face renaming and the fill check of the built encoder."""

    mapped: int = 0
    without_target: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)
    unfilled: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.without_target and not self.unfilled


@dataclass
class T5Info:
    storage: str  # "float16", "float8_e4m3fn", "Q8_0", ...
    keys: T5KeyReport
    quant: QuantReport


def map_gguf_name(name: str) -> str | None:
    for pattern, target in GGUF_T5_MAP:
        m = pattern.fullmatch(name)
        if m:
            return target.format(*m.groups())
    return None


def map_gguf_names(state: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], T5KeyReport]:
    """Rename llama.cpp T5 tensors; the token embedding fills both tied embedding names."""
    report = T5KeyReport()
    out: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        target = map_gguf_name(name)
        if target is not None:
            out[target] = tensor
            report.mapped += 1
        elif any(p.match(name) for p in _GGUF_IGNORED):
            report.ignored.append(name)
        else:
            report.without_target.append(name)
    if _TIED[0] in out:
        out[_TIED[1]] = out[_TIED[0]]
    return out, report


@cache
def _storage_safe_ffn_class():
    """`T5DenseGatedActDense` without the cast to `wo`'s storage dtype (the linears cast for themselves)."""
    from transformers.models.t5.modeling_t5 import T5DenseGatedActDense

    class StorageSafeGatedFFN(T5DenseGatedActDense):
        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            gelu = self.act(self.wi_0(hidden_states))
            return self.wo(self.dropout(gelu * self.wi_1(hidden_states)))

    return StorageSafeGatedFFN


def read_t5_state(path: str | Path) -> tuple[dict[str, torch.Tensor], T5KeyReport]:
    """The encoder tensors under Hugging Face names (GGUF renamed, known prefixes stripped)."""
    state = open_state_dict(path)
    if is_gguf(path):
        return map_gguf_names(state)
    out = {}
    for key, tensor in state.items():
        for prefix in SAFETENSORS_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        out[key] = tensor
    report = T5KeyReport(mapped=len(out))
    report.ignored = sorted(k for k in out if k.startswith("decoder.") or k == "lm_head.weight")
    for key in report.ignored:
        del out[key]
    if _TIED[0] in out and _TIED[1] not in out:
        out[_TIED[1]] = out[_TIED[0]]
    return out, report


def load_t5(path: str | Path, *, device: str | torch.device, compute_dtype: torch.dtype = torch.bfloat16):
    """Build `T5EncoderModel` from the vendored config and the file's tensors. Returns `(model, T5Info)`."""
    from transformers import T5Config, T5EncoderModel

    state, keys = read_t5_state(path)
    config = T5Config.from_dict(load_config("t5-xxl"))
    model = empty_module(lambda: T5EncoderModel(config))
    expected = set(model.state_dict().keys())
    keys.unfilled = sorted(expected - set(state))
    unexpected = sorted(set(state) - expected)
    if not keys.ok or unexpected:
        raise LoadError(
            f"T5 load report: {len(keys.without_target)} tensors without a target {keys.without_target[:10]}, "
            f"{len(keys.unfilled)} encoder parameters unfilled {keys.unfilled[:10]}, unexpected {unexpected[:10]}"
        )
    storage = _storage(state)
    quant = load_quantized(model, state, device=device, compute_dtype=compute_dtype)
    keys.unfilled = quant.unfilled
    # One embedding table serves both names (the file may hold it once or twice).
    model.encoder.embed_tokens.weight = model.shared.weight
    ffn = _storage_safe_ffn_class()
    for module in model.modules():
        if isinstance(module, ffn.__mro__[1]):
            module.__class__ = ffn
    return model.eval().requires_grad_(False), T5Info(storage, keys, quant)


def _storage(state: dict[str, torch.Tensor]) -> str:
    from leaxer_core.loading.gguf import quant_name

    return quant_name(state["encoder.block.0.layer.0.SelfAttention.q.weight"])
