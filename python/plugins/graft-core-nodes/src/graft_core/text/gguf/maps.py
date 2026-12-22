"""Per-architecture maps from llama.cpp GGUF tensor names to the Hugging Face checkpoint names the text runtimes read,
with the inverse of every value transform llama.cpp's converter (`convert_hf_to_gguf.py`, MIT) applies on the way in.

A rule turns one Hugging Face tensor into a list of steps over its GGUF source tensors; a step works on plain tensors
and on GGUF block tensors alike (rows of a block tensor are independent, so row reorders, splits and concatenations
keep the blocks; a column reorder keeps them when the head width is a whole number of blocks, else that one tensor is
dequantised to bf16).

What the converter does and what is undone here (by architecture):

- `qwen2`, `qwen2vl` (Qwen2.5-VL language model), `qwen3`, `qwen3vl` (Qwen3-VL language model): names only.
- `qwen35` (Qwen3.5, Gated DeltaNet): every `*norm.weight` except the DeltaNet's own `linear_attn.norm` is stored as
  w + 1 (zero-centred RMSNorm), `A_log` as -exp(A_log), `conv1d` squeezed to [channels, kernel], `dt_bias` renamed;
  when there are more value heads than key heads the value heads are stored tiled ([K0, K1, ..., K0, K1, ...]) instead
  of grouped by key head (rows of in_proj_qkv's V part, in_proj_z, in_proj_a/b, A_log, dt_bias, conv1d's V channels,
  columns of out_proj); newer converters store [in_proj_qkv | in_proj_z] as one `attn_qkv_gate` and [in_proj_b |
  in_proj_a] as `ssm_beta_alpha`. Multi-token-prediction blocks (index >= block_count) are left out.
- `qwen4exp` (Qwen4): Qwen3.5's Gated DeltaNet transforms; the zero-centred norms (`QWEN4_NORMS`) stored as w + 1; each
  hyper-connection's down projection and its block weights stored as one `hc_*_down_inject` (rows [down | inject]); the indexer's query and
  key projections stored apart (`indexer.q_proj`, `indexer.k_proj`: rows of `index_qk_proj`); the experts' gate and up projections
  stored apart (`ffn_gate_exps`, `ffn_up_exps`), which stay apart as `mlp.experts.gate_proj` and `up_proj` (transformers' `gate_up_proj`
  joins them along its middle dimension; `components.quant.experts.RoutedExperts` takes both forms); the shared expert's gate as a vector; the PLE
  convolution squeezed; the one n-gram table (`per_layer_token_embd`) belongs to the PLE layer the metadata names (`ple.layers`). The
  multi-token-prediction block (`blk.N.nextn.*` and the rest of block N) is left out.
- `gemma2`, `gemma3`: every `*norm.weight` stored as w + 1; Gemma 3's embedding rows past the tokenizer's vocabulary
  are dropped (the model is built with the file's rows). `gemma4`: no shift; `layer_scalar` is `layer_output_scale`.
- `llama`, `mistral3` (Mistral-Small-3 / Ministral 3): q_proj and k_proj rows permuted for llama.cpp's interleaved
  rotary layout (the permutation of `LlamaModel.permute`, undone per head).
- `t5`, `t5encoder` (T5 / umT5 / byT5): names only; decoder tensors are ignored.
- `clip` (mmproj vision files, projector qwen2vl_merger / qwen2.5vl_merger / qwen3vl_merger): Conv3d patch embedding
  stored as two Conv2d kernels (`v.patch_embd.weight`, `.weight.1`), Qwen2.5-VL's fused qkv split into q / k / v,
  deepstack mergers named by their absolute vision layer. Gemma 4's (`gemma4uv`) holds no tower, only the projection of raw patches and
  its position table, stored [axis, position, width]; the pixels of a patch are in the order [color, row, column]. The
  projection of sound in the same file is left out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# Decoder blocks: llama.cpp block tensor -> Hugging Face name under model.layers.<i>.
DECODER = {
    "attn_norm": "input_layernorm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
}
POST_ATTENTION = {"ffn_norm": "post_attention_layernorm"}
GEMMA = {"post_attention_norm": "post_attention_layernorm", "ffn_norm": "pre_feedforward_layernorm",
         "post_ffw_norm": "post_feedforward_layernorm"}
QWEN35 = {"post_attention_norm": "post_attention_layernorm", "attn_qkv": "linear_attn.in_proj_qkv", "attn_gate": "linear_attn.in_proj_z",
          "ssm_beta": "linear_attn.in_proj_b", "ssm_alpha": "linear_attn.in_proj_a", "ssm_conv1d": "linear_attn.conv1d",
          "ssm_norm": "linear_attn.norm", "ssm_out": "linear_attn.out_proj"}
GLOBAL = {"token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head"}
# Qwen4 (`qwen4exp`): hyper-connections instead of the pre-norms, a mixture of experts, sparse attention with an indexer, and the n-gram
# embedding of its PLE layer. Tensors that make two or are made of two are in `gguf._qwen4_rules`.
QWEN4 = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
         "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm", "indexer.q_norm": "self_attn.indexer.q_layernorm",
         "indexer.k_norm": "self_attn.indexer.k_layernorm", "hc_attn_norm": "attn_hyper_connection.hc_norm",
         "hc_attn_up": "attn_hyper_connection.input_mix_weight_up", "hc_ffn_norm": "mlp_hyper_connection.hc_norm",
         "hc_ffn_up": "mlp_hyper_connection.input_mix_weight_up", "ffn_gate_inp": "mlp.gate", "ffn_gate_shexp": "mlp.shared_expert.gate_proj",
         "ffn_up_shexp": "mlp.shared_expert.up_proj", "ffn_down_shexp": "mlp.shared_expert.down_proj",
         "ple_key": "ple.key_proj", "ple_value": "ple.value_proj", "ple_norm_key": "ple.norm_key", "ple_norm_query": "ple.norm_query",
         "ple_norm_conv": "ple.norm_conv"}
QWEN4_GLOBAL = {"output_hc_norm": "model.hyper_connection_mixer.hc_norm", "output_hc_up": "model.hyper_connection_mixer.input_mix_weight_up",
                "output_hc_down": "model.hyper_connection_mixer.input_mix_weight_down"}
QWEN4_NORMS = ("attn_q_norm", "attn_k_norm", "indexer.q_norm", "indexer.k_norm", "hc_attn_norm", "hc_ffn_norm", "ple_norm_key", "ple_norm_query",
               "ple_norm_conv", "output_hc_norm")  # zero-centred, stored as w + 1 (the DeltaNet's ssm_norm is not)

# T5 encoders (node-catalog.md §4.6 names; umT5 keeps the relative bias in every block, T5 v1.1 in block 0).
T5_BLOCK = {
    "attn_norm": "layer.0.layer_norm", "attn_q": "layer.0.SelfAttention.q", "attn_k": "layer.0.SelfAttention.k",
    "attn_v": "layer.0.SelfAttention.v", "attn_o": "layer.0.SelfAttention.o", "attn_rel_b": "layer.0.SelfAttention.relative_attention_bias",
    "ffn_norm": "layer.1.layer_norm", "ffn_gate": "layer.1.DenseReluDense.wi_0", "ffn_up": "layer.1.DenseReluDense.wi_1",
    "ffn_down": "layer.1.DenseReluDense.wo",
}
T5_GLOBAL = {"token_embd": "shared", "enc.output_norm": "encoder.final_layer_norm", "output": "lm_head"}

# mmproj vision towers: llama.cpp name -> Hugging Face name under model.visual.
VISION_BLOCK = {
    "qwen3vl": {"attn_qkv": "attn.qkv", "attn_out": "attn.proj", "ffn_up": "mlp.linear_fc1", "ffn_down": "mlp.linear_fc2",
                "ln1": "norm1", "ln2": "norm2"},
    "qwen2.5vl": {"attn_out": "attn.proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
                  "ln1": "norm1", "ln2": "norm2"},
    "qwen2vl": {"attn_out": "attn.proj", "ffn_up": "mlp.fc1", "ffn_down": "mlp.fc2", "ln1": "norm1", "ln2": "norm2"},
}
VISION_GLOBAL = {
    "qwen3vl": {"v.position_embd": "pos_embed", "v.post_ln": "merger.norm", "mm.0": "merger.linear_fc1", "mm.2": "merger.linear_fc2"},
    "qwen2.5vl": {"v.post_ln": "merger.ln_q", "mm.0": "merger.mlp.0", "mm.2": "merger.mlp.2"},
    "qwen2vl": {"v.post_ln": "merger.ln_q", "mm.0": "merger.mlp.0", "mm.2": "merger.mlp.2"},
}
PROJECTORS = {"qwen3vl_merger": "qwen3vl", "qwen2.5vl_merger": "qwen2.5vl", "qwen2vl_merger": "qwen2vl"}
GEMMA_VISION = {"v.patch_embd": "patch_dense", "v.patch_norm.1": "patch_ln1", "v.patch_norm.2": "patch_ln2", "v.patch_norm.3": "pos_norm",
                "mm.input_projection": "multimodal_embedder.embedding_projection"}
DEEPSTACK = {"norm": "norm", "fc1": "linear_fc1", "fc2": "linear_fc2"}


@dataclass(frozen=True)
class Arch:
    block: dict[str, str]
    shift: bool = False  # norms stored as w + 1
    unpermute: bool = False  # llama rotary permutation of q / k rows
    linear_attention: bool = False  # Qwen3.5 Gated DeltaNet transforms
    t5: bool = False
    qwen4: bool = False  # hyper-connections, experts, indexer, n-gram embedding


ARCHS: dict[str, Arch] = {
    **{a: Arch({**DECODER, **POST_ATTENTION}) for a in ("qwen2", "qwen2vl", "qwen3", "qwen3vl")},
    **{a: Arch({**DECODER, **POST_ATTENTION}, unpermute=True) for a in ("llama", "mistral3")},
    "qwen35": Arch({**DECODER, **QWEN35}, shift=True, linear_attention=True),
    "qwen4exp": Arch({**QWEN35, **QWEN4}, shift=True, linear_attention=True, qwen4=True),
    "gemma2": Arch({**DECODER, **GEMMA}, shift=True),
    "gemma3": Arch({**DECODER, **GEMMA}, shift=True),
    "gemma4": Arch({**DECODER, **GEMMA}),
    "t5": Arch(T5_BLOCK, t5=True),
    "t5encoder": Arch(T5_BLOCK, t5=True),
}
NORMS = ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm", "attn_q_norm", "attn_k_norm", "output_norm")
IGNORED = (re.compile(r"rope_freqs\.weight"), re.compile(r"dec\..*"), re.compile(r"cls(_out)?\..*"))


@dataclass
class Rule:
    """One Hugging Face tensor: its GGUF sources and the steps that turn them into it."""

    sources: tuple[str, ...]
    steps: tuple[tuple[str, dict[str, Any]], ...] = ()
    shape: tuple[int, ...] = ()
    dtype: str = ""


@dataclass
class Plan:
    """A whole file: rules by Hugging Face name, plus what was left out."""

    arch: str  # llama.cpp architecture, "clip" for mmproj files, "hf" for files already in Hugging Face names
    rules: dict[str, Rule] = field(default_factory=dict)
    ignored: list[str] = field(default_factory=list)  # present, never needed (decoder of T5, MTP blocks, rope tables)
    without_target: list[str] = field(default_factory=list)  # present and not understood (the strict report)
    params: dict[str, Any] = field(default_factory=dict)  # head counts the transforms used
