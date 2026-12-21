"""Gemma text encoders of LTX: Gemma 3 12B (LTX-2 / 2.3, every hidden state: the embedding output, 47 block outputs
and the final norm's, 49 in all) and Gemma 4 12B "unified" (LTX-2.5).

Gemma 3: transformers' `Gemma3TextModel`. Sizes from the header; the rest from the release text config of the 4B / 12B
/ 27B models (sliding window 1024 on five of every six layers, RoPE base 1e6 with linear scaling 8 on the global
layers and 1e4 on the local ones, query scale from the head width, 168 for 27B). The ComfyUI single file stores the
language model under `model.` with the SigLIP tower (`vision_model.*`, `multi_modal_projector.*`, never read) and the
SentencePiece model as `spiece_model`; transformers 5 checkpoints use `model.language_model.`.

Gemma 4 unified: transformers' `Gemma4UnifiedTextModel`: per-layer attention shapes (the full-attention layers use
the global head width 512, one shared key/value head and `attention_k_eq_v`, values taken from the key projection, so
those layers have no `v_proj`), KV-shared trailing layers (`num_kv_shared_layers`: layers without k/v projections that
reuse the last producer's), a learnt `layer_scalar` per block, scaled embeddings. The LTX-2.5 file carries the
release config as `gemma_config` metadata, its tokenizer as `tokenizer_json` and the tokenizer config and chat template
as `hf_asset__*` U8 tensors, the vision and audio towers and LTX's own text projection
(`text_embedding_projection.*`, read by the LTX family, not here). Without the metadata the layout is read from the
shapes (head widths per layer, k = v, shared layers) and the rest is the LTX-2.5 release config. transformers 5.27's
class has no per-layer input embeddings (the file's `hidden_size_per_layer_input` is 0).

Gemma 4 also writes text (`text.generate.load_llm`): the output layer is the word table, its scores go through a soft limit
(`final_logit_softcapping`). GGUF files of the release carry the tokenizer and the chat template in their header. Pictures
need no tower: `attach_vision` loads the small projection of raw patches, from the model's file or a GGUF mmproj file.
"""

from __future__ import annotations

import json
from typing import Any

from graft_core.text.encoders import EncoderInfo, embedded_tokenizer, layer_ids, quant_of, shape, storage_of

TITLES = {"gemma3": "Gemma 3", "gemma4_unified": "Gemma 4"}
POSITIONS = True
NORM = "norm"  # final norm (an identity when the file has none)
SIZES = {("gemma3", 34, 2560): "4b", ("gemma3", 48, 3840): "12b", ("gemma3", 62, 5376): "27b", ("gemma3", 26, 1152): "1b",
         ("gemma4_unified", 48, 3840): "12b"}
SHORT = {"gemma3": "gemma3", "gemma4_unified": "gemma4u"}
_FOREIGN = ("vision_model.", "vision_tower.", "multi_modal_projector.", "audio_", "text_embedding_projection.", "lm_head.", "visual.")

# Gemma 3 text config values of the 4B / 12B / 27B releases (google/gemma-3-*-it config.json, text_config).
GEMMA3 = {"attention_bias": False, "attention_dropout": 0.0, "attn_logit_softcapping": None, "final_logit_softcapping": None,
          "hidden_activation": "gelu_pytorch_tanh", "max_position_embeddings": 131072, "rms_norm_eps": 1e-6,
          "rope_local_base_freq": 10000.0, "rope_scaling": {"factor": 8.0, "rope_type": "linear"}, "rope_theta": 1000000.0,
          "sliding_window": 1024, "sliding_window_pattern": 6, "pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 1}
# Gemma 4 12B unified text config values of the LTX-2.5 file (its gemma_config metadata), used when a file has none.
GEMMA4 = {"attention_bias": False, "attention_dropout": 0.0, "final_logit_softcapping": 30.0, "hidden_activation": "gelu_pytorch_tanh",
          "max_position_embeddings": 262144, "rms_norm_eps": 1e-6, "sliding_window": 1024, "tie_word_embeddings": True,
          "use_bidirectional_attention": "vision", "use_double_wide_mlp": False, "pad_token_id": 0, "bos_token_id": 2,
          "eos_token_id": 1, "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0,
                                                                    "rope_type": "proportional"},
                                                  "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}}
_G4_KEYS = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "head_dim", "global_head_dim", "num_global_key_value_heads", "attention_k_eq_v", "num_kv_shared_layers", "layer_types",
            "hidden_activation", "max_position_embeddings", "rms_norm_eps", "pad_token_id", "eos_token_id", "bos_token_id",
            "tie_word_embeddings", "rope_parameters", "attention_bias", "attention_dropout", "sliding_window",
            "final_logit_softcapping", "use_bidirectional_attention", "use_double_wide_mlp")

_GGUF_KEYS = {"sliding_window": "attention.sliding_window", "final_logit_softcapping": "final_logit_softcapping"}  # said by a GGUF header

RULES = [
    {"subtype": "gemma3_12b", "prefixes": ["model.", "model.language_model."], "description": "Gemma 3 12B text encoder (LTX-2)",
     "tensors": [{"name": "embed_tokens.weight", "shape": [262208, 3840]}, {"name": "layers.47.pre_feedforward_layernorm.weight"},
                 {"name": "layers.0.self_attn.q_norm.weight", "shape": [256]}]},
    {"subtype": "gemma4u_12b", "prefixes": ["model.", "model.language_model."], "description": "Gemma 4 12B text encoder (LTX-2.5)",
     "tensors": [{"name": "embed_tokens.weight", "shape": [262144, 3840]}, {"name": "layers.47.layer_scalar"}]},
]

TURN = "<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n"  # one user turn of the Gemma chat format


def _prefix(header: dict[str, Any]) -> str | None:
    embeds = [k for k in header if k.endswith("embed_tokens.weight") and not k.startswith(_FOREIGN) and "vision" not in k
              and "audio" not in k and ".encoder." not in k and ".decoder." not in k]
    if not embeds:
        return None
    return min(embeds, key=len)[: -len("embed_tokens.weight")]


def detect(header: dict[str, Any], meta: dict[str, Any]) -> EncoderInfo | None:
    prefix = _prefix(header)
    if prefix is None or f"{prefix}layers.0.pre_feedforward_layernorm.weight" not in header \
            or f"{prefix}layers.0.self_attn.q_norm.weight" not in header:
        return None
    text = [k[len(prefix):] for k in header if k.startswith(prefix) and not k[len(prefix):].startswith(_FOREIGN)]
    ids = layer_ids(text, r"layers\.(\d+)\.")
    layers = ids[-1] + 1
    if ids != list(range(layers)):
        return None
    vocab, hidden = shape(header[prefix + "embed_tokens.weight"])[:2]
    gemma4 = "layers.0.layer_scalar" in text or "gemma4" in str(meta.get("gemma_config", ""))
    kind = "gemma4_unified" if gemma4 else "gemma3"
    q = lambda i, n: shape(header[f"{prefix}layers.{i}.self_attn.{n}"])  # noqa: E731
    head = q(0, "q_norm.weight")[0]
    cfg: dict[str, Any] = {"vocab_size": vocab, "hidden_size": hidden, "num_hidden_layers": layers,
                           "intermediate_size": shape(header[f"{prefix}layers.0.mlp.gate_proj.weight"])[0]}
    if kind == "gemma3":
        heads, kv = q(0, "q_proj.weight")[0] // head, q(0, "k_proj.weight")[0] // head
        cfg.update(GEMMA3, num_attention_heads=heads, num_key_value_heads=kv, head_dim=head,
                   query_pre_attn_scalar=hidden // heads if (layers, hidden) == (62, 5376) else head)
        if hidden == 1152:  # 1B: no global scaling, 32k context
            cfg.update(rope_scaling=None, max_position_embeddings=32768)
    else:
        cfg.update(_gemma4_config(header, prefix, layers, meta))
        cfg.update(vocab_size=vocab, hidden_size=hidden, num_hidden_layers=layers)
    linears = [k for k in header if k.startswith(prefix) and k.endswith("_proj.weight") and ".layers." in f".{k}"]
    size = SIZES.get((kind, layers, hidden), f"{layers}l{hidden}")
    return EncoderInfo(kind=kind, prefix=prefix, layers=layers, hidden=hidden, vocab=vocab, subtype=f"{SHORT[kind]}_{size}",
                       has_norm=f"{prefix}norm.weight" in header, storage=storage_of(header, linears),
                       quant=quant_of(header, False), tokenizer=embedded_tokenizer(header), config=cfg,
                       ignored=sorted(k for k in header if not (k.startswith(prefix) and rename_ok(k[len(prefix):]))),
                       pictures=kind == "gemma4_unified" and _vision_prefix(header) is not None)


def rename_ok(name: str) -> bool:
    return name.startswith(("embed_tokens.", "norm.", "layers.")) and not name.endswith((".comfy_quant", "_scale", "_scale_2", ".scale_weight"))


def _gemma4_config(header: dict[str, Any], prefix: str, layers: int, meta: dict[str, Any]) -> dict[str, Any]:
    raw = meta.get("gemma_config")
    if raw:
        full = json.loads(raw) if isinstance(raw, str) else dict(raw)
        text = full.get("text_config", full)
        return {k: text[k] for k in _G4_KEYS if k in text}
    # No release config: the layout from the shapes, the rest from the LTX-2.5 release.
    q = lambda i, n: shape(header.get(f"{prefix}layers.{i}.self_attn.{n}", ("", ())))  # noqa: E731
    widths = [q(i, "q_norm.weight")[0] for i in range(layers)]
    local, glob = min(widths), max(widths)
    types = ["full_attention" if w == glob and glob != local else "sliding_attention" for w in widths]
    if glob == local:
        types = ["sliding_attention" if (i + 1) % 6 else "full_attention" for i in range(layers)]
    producers = [i for i in range(layers) if f"{prefix}layers.{i}.self_attn.k_proj.weight" in header]
    first_full = types.index("full_attention")
    sliding = next(i for i in producers if types[i] == "sliding_attention")
    k_eq_v = f"{prefix}layers.{first_full}.self_attn.v_proj.weight" not in header
    heads = q(0, "q_proj.weight")[0] // widths[0]
    given = {ours: meta[f"gemma4.{theirs}"] for ours, theirs in _GGUF_KEYS.items() if f"gemma4.{theirs}" in meta}
    return {**GEMMA4, **given, "num_attention_heads": heads, "head_dim": local, "global_head_dim": glob, "layer_types": types,
            "num_key_value_heads": q(sliding, "k_proj.weight")[0] // local,
            "num_global_key_value_heads": q(first_full, "k_proj.weight")[0] // glob, "attention_k_eq_v": k_eq_v,
            "num_kv_shared_layers": layers - (producers[-1] + 1),
            "intermediate_size": shape(header[f"{prefix}layers.0.mlp.gate_proj.weight"])[0]}


def make(info: EncoderInfo, layers: int, attn: str) -> Any:
    import transformers

    cfg = dict(info.config, num_hidden_layers=layers, use_cache=False)
    if info.kind == "gemma3":
        config = transformers.Gemma3TextConfig(**cfg)
        config._attn_implementation = attn
        return transformers.Gemma3TextModel(config)
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedTextModel

    full = info.layers
    if "layer_types" in cfg:
        cfg["layer_types"] = list(cfg["layer_types"])[:layers]
        if cfg["layer_types"][-1] != "full_attention":  # the class forces its last layer to full attention
            raise ValueError(f"Gemma 4: a build that stops after a sliding-attention layer ({layers} of {full}) is not supported; "
                             "tap a full-attention layer or the final norm")
    shared = int(cfg.get("num_kv_shared_layers", 0))
    cfg["num_kv_shared_layers"] = max(0, shared - (full - layers))
    config = Gemma4UnifiedTextConfig(**cfg)
    config._attn_implementation = attn
    return Gemma4UnifiedTextModel(config)


def rename(info: EncoderInfo, key: str) -> str | None:
    if not key.startswith(info.prefix):
        return None
    name = key[len(info.prefix):]
    return name if rename_ok(name) else None


def finish(model: Any, info: EncoderInfo) -> None:
    pass


def parts(model: Any) -> tuple[Any, Any, Any]:
    return model.embed_tokens, model.layers, model.norm


def call(model: Any, ids: Any, mask: Any, positions: Any) -> Any:
    kwargs = {"input_ids": ids, "use_cache": False}
    if mask is not None:
        kwargs["attention_mask"] = mask
    if positions is not None:
        kwargs["position_ids"] = positions
    return model(**kwargs)


def tokenizer(path: Any, info: EncoderInfo) -> Any:
    from graft_core.text.encoders import embedded_bytes, files_tokenizer, gemma_spm_tokenizer

    if info.tokenizer == "spiece_model":
        return gemma_spm_tokenizer(embedded_bytes(path, "spiece_model"))
    if info.tokenizer == "tokenizer_json":
        return _json_tokenizer(path)
    return files_tokenizer(path, own=_gguf_tokenizer if info.gguf and info.kind == "gemma4_unified" else None)


def _gguf_tokenizer(path: Any) -> Any:
    """The tokenizer a GGUF file of Gemma 4 has in its header, when no tokenizer files are beside it (transformers does not read it): the vocabulary and merges as they are, the marks
    (token types 3, control, and 4, defined by the user) matched before anything else, the bytes of what no token covers one by one (type 6)."""
    from tokenizers import AddedToken
    from transformers.models.gemma.tokenization_gemma import GemmaTokenizer

    from graft_core.loading.gguf import read_gguf_arrays, read_gguf_header
    from graft_core.text.tokenize import TokenizerError

    found = read_gguf_arrays(path, ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"))
    if len(found) != 3:
        raise TokenizerError(f"{path.name} has no tokenizer in its header")
    tokens, types, merges = found.values()
    tok = GemmaTokenizer(vocab={t: i for i, t in enumerate(tokens)}, merges=[tuple(m.split(" ")) for m in merges])
    tok.add_tokens([AddedToken(t, special=True, normalized=False) for t, kind in zip(tokens, types, strict=True) if kind in (3, 4)], special_tokens=True)
    tok.chat_template = read_gguf_header(path)[1].get("tokenizer.chat_template")
    return tok


# ---- pictures (Gemma 4) ----


def _vision_prefix(header: dict[str, Any]) -> str | None:
    """What the names of the picture part begin with, None when there is none."""
    end = "embed_vision.patch_dense.weight"
    return next((k[:-len("patch_dense.weight")] for k in header if k.endswith(end)), None)


def attach_vision(encoder: Any, path: Any) -> None:
    """Load the part that turns the patches of a picture into tokens of the model, from `path` (the model's file or its mmproj), next to the model, and
    wrap both in transformers' `Gemma4UnifiedModel`, which puts the pictures in their place and lets their tokens look at each other."""
    from pathlib import Path

    import torch
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedModel

    from graft import module_device

    from graft_core.loading.meta import LoadError, empty_module
    from graft_core.loading.quant import load_quantized
    from graft_core.text.gguf import read_header, read_quant_state

    header, _meta = read_header(path)
    prefix, name = _vision_prefix(header), Path(path).name
    if prefix is None:
        raise LoadError(f"{name} has no picture part for Gemma 4")
    positions, _axes, width = shape(header[prefix + "pos_embedding"])
    text = encoder.model.config
    ids = {f"{kind}_token_id": encoder.tokenizer.convert_tokens_to_ids(f"<|{kind}|>") for kind in ("image", "video", "audio")}
    config = Gemma4UnifiedConfig(text_config=text.to_dict(), audio_config=None, **ids,
                                 vision_config={"mm_embed_dim": width, "output_proj_dims": width, "mm_posemb_size": positions})
    for c in (config, config.text_config):
        c._attn_implementation = text._attn_implementation
    vl = empty_module(lambda: Gemma4UnifiedModel(config))
    vl.language_model = encoder.model
    state = {k[len(prefix):]: v for k, v in read_quant_state(path, prefixes=[prefix]).items()}
    expected = vl.embed_vision.state_dict()
    wrong = sorted(expected.keys() ^ state.keys()) or [k for k, v in expected.items() if tuple(state[k].shape) != tuple(v.shape)]
    if wrong:
        raise LoadError(f"{name} is not the picture part of this model: {', '.join(wrong[:4])} do not match")
    load_quantized(vl.embed_vision, state, device=module_device(encoder.model), compute_dtype=torch.float32)  # small, and the pixels are float32
    encoder.visual = vl.embed_vision.eval().requires_grad_(False)
    object.__setattr__(encoder, "vl", vl)  # not a submodule: its parts are registered on the encoder already


def _json_tokenizer(path: Any) -> Any:
    """`tokenizer_json` with the file's `hf_asset__tokenizer_config.json` and `hf_asset__chat_template.jinja`."""
    from safetensors import safe_open
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    with safe_open(str(path), framework="pt", device="cpu") as f:
        names = set(f.keys())
        read = lambda n: f.get_tensor(n).numpy().tobytes().decode("utf-8") if n in names else None  # noqa: E731
        body, cfg_text, template = read("tokenizer_json"), read("hf_asset__tokenizer_config.json"), read("hf_asset__chat_template.jinja")
    cfg = json.loads(cfg_text) if cfg_text else {}
    specials = {k: v for k, v in cfg.items() if k in ("bos_token", "eos_token", "pad_token", "unk_token", "mask_token")
                and isinstance(v, str)}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(body), **specials)
    if template:
        tok.chat_template = template
    return tok
