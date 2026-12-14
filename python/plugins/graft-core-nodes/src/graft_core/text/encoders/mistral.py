"""Mistral-Small-3 24B text encoder (FLUX.2 dev: hidden states 10, 20 and 30, concatenated per token).

transformers' `MistralModel` (the language model of Mistral-Small-3.1 / 3.2, Apache-2.0). Sizes from the header; the
head width is 128 (every Mistral-Small-3 release: 32 query heads of 128 on a 5120-wide model, 8 key/value heads) and the
rest is the release text config (RoPE base 1e9, RMS epsilon 1e-5, no sliding window). The ComfyUI FLUX.2 file stops after
block 30 (no final norm, so an identity norm stands in: tap 30 is block 29's output, as in the full model), stores the
linears in mixed nvfp4 / fp8 / bf16 (`comfy_quant`, read by components.quant) and embeds the Tekken tokenizer
(`tekken_model`, the tekken.json bytes), converted with transformers' Tekken converter (no mistral-common needed).

`FLUX2_SYSTEM` and `flux2_template` give the prompt format of FLUX.2 dev's reference text encoder (one system turn and
one user turn of the Mistral-Small-3 chat format, no generation prompt); the FLUX.2 family owns its recipe.
"""

from __future__ import annotations

from typing import Any

from graft_core.text.encoders import EncoderInfo, embedded_tokenizer, layer_ids, quant_of, shape, storage_of

TITLES = {"mistral": "Mistral-Small-3"}
POSITIONS = True
NORM = "norm"  # final norm (an identity when the file has none)
HEAD_DIM = 128
SIZES = {(40, 5120): "24b", (30, 5120): "24b"}
_FOREIGN = ("vision_tower.", "multi_modal_projector.", "lm_head.", "visual.")
# Mistral-Small-3.1-24B-Instruct-2503 config.json text_config values (also 3.2).
RELEASE = {"hidden_act": "silu", "max_position_embeddings": 131072, "rms_norm_eps": 1e-5, "rope_theta": 1000000000.0,
           "sliding_window": None, "attention_dropout": 0.0, "tie_word_embeddings": False, "pad_token_id": 11, "bos_token_id": 1,
           "eos_token_id": 2}

RULES = [
    {"subtype": "mistral3_24b", "prefixes": ["model.", "model.language_model.", "language_model.model."],
     "description": "Mistral-Small-3 24B text encoder (FLUX.2 dev)",
     "tensors": [{"name": "embed_tokens.weight", "shape": [131072, 5120]}, {"name": "layers.0.self_attn.k_proj.weight"},
                 {"name": "layers.0.post_attention_layernorm.weight", "shape": [5120]}]},
]

FLUX2_SYSTEM = ("You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, "
                "object\nattribution and actions without speculation.")


def flux2_template(system: str = FLUX2_SYSTEM) -> str:
    """The rendered prompt of FLUX.2 dev's text encoder with one `{}` for the prompt (`recipe.template`)."""
    if "{}" in system:
        raise ValueError("the system message may not hold {}")
    return f"<s>[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][INST]" + "{}[/INST]"


def flux2_recipe(id: str = "flux2_mistral", system: str = FLUX2_SYSTEM) -> Any:
    """FLUX.2 dev's reference conditioning: taps 10, 20, 30 concatenated ([B, 512, 15360]), padded to 512 tokens.
    Padding side right with the pads kept (the reference passes the full padded sequence on)."""
    from graft_core.text.recipe import template
    from graft_core.text.spec import Recipe, TapSpec

    return Recipe(id=id, version=1, render=template(flux2_template(system)),
                  taps=TapSpec(layers=(10, 20, 30), combine="concat"), padding="right", max_length=512, post="keep_pads")


def _prefix(header: dict[str, Any]) -> str | None:
    embeds = [k for k in header if k.endswith("embed_tokens.weight") and not any(f in k for f in _FOREIGN)]
    return min(embeds, key=len)[: -len("embed_tokens.weight")] if embeds else None


def detect(header: dict[str, Any], meta: dict[str, Any]) -> EncoderInfo | None:
    prefix = _prefix(header)
    if prefix is None:
        return None
    first = f"{prefix}layers.0."
    if f"{first}self_attn.k_proj.weight" not in header or f"{first}self_attn.q_norm.weight" in header \
            or f"{first}self_attn.q_proj.bias" in header or f"{first}pre_feedforward_layernorm.weight" in header:
        return None
    vocab, hidden = shape(header[prefix + "embed_tokens.weight"])[:2]
    if "tekken_model" not in header and vocab != 131072:
        return None
    text = [k[len(prefix):] for k in header if k.startswith(prefix)]
    ids = layer_ids(text, r"layers\.(\d+)\.")
    layers = ids[-1] + 1
    if ids != list(range(layers)):
        return None
    heads = shape(header[f"{first}self_attn.q_proj.weight"])[0] // HEAD_DIM
    kv = shape(header[f"{first}self_attn.k_proj.weight"])[0] // HEAD_DIM
    cfg = dict(RELEASE, vocab_size=vocab, hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
               num_key_value_heads=kv, head_dim=HEAD_DIM, intermediate_size=shape(header[f"{first}mlp.gate_proj.weight"])[0])
    linears = [k for k in header if k.startswith(prefix) and k.endswith("_proj.weight")]
    return EncoderInfo(kind="mistral", prefix=prefix, layers=layers, hidden=hidden, vocab=vocab,
                       subtype=f"mistral3_{SIZES.get((layers, hidden), f'{layers}l{hidden}')}", has_norm=f"{prefix}norm.weight" in header,
                       storage=storage_of(header, linears), quant=quant_of(header, False), tokenizer=embedded_tokenizer(header),
                       config=cfg, ignored=sorted(k for k in header if not (k.startswith(prefix) and _ok(k[len(prefix):]))))


def _ok(name: str) -> bool:
    return name.startswith(("embed_tokens.", "norm.", "layers.")) and not name.endswith((".comfy_quant", "_scale", "_scale_2", ".scale_weight"))


def make(info: EncoderInfo, layers: int, attn: str) -> Any:
    import transformers

    config = transformers.MistralConfig(**dict(info.config, num_hidden_layers=layers, use_cache=False))
    config._attn_implementation = attn
    return transformers.MistralModel(config)


def rename(info: EncoderInfo, key: str) -> str | None:
    if not key.startswith(info.prefix):
        return None
    name = key[len(info.prefix):]
    return name if _ok(name) else None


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
    from graft_core.text.encoders import embedded_bytes, files_tokenizer

    if info.tokenizer == "tekken_model":
        return tekken(embedded_bytes(path, "tekken_model"))
    return files_tokenizer(path)


def tekken(buf: bytes) -> Any:
    """A Tekken vocabulary (tekken.json bytes) as a transformers tokenizer (transformers' own converter)."""
    import tempfile
    from pathlib import Path

    from transformers.integrations.mistral.tokenizer import convert_tekken_tokenizer

    with tempfile.TemporaryDirectory(prefix="graft-tekken-") as tmp:
        file = Path(tmp) / "tekken.json"
        file.write_bytes(buf)
        return convert_tekken_tokenizer(str(file), chat_template="")
