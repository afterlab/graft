"""T5Gemma encoder (Stable Audio 3: T5Gemma b-b-ul2, the encoder's last hidden state, no projection).

transformers' `T5GemmaEncoderModel` (the encoder half: Gemma 2 layers with bidirectional attention, alternating sliding
(4096) and full attention, attention logit soft-capping 50). Sizes from the header; the head width is 64 for the
T5-sized releases (S, B, L, ML, XL) and 256 for the Gemma-2-sized ones (2B, 9B), the query scale equals it, and the rest
is the release config (google/t5gemma-b-b-ul2 config.json, encoder: RoPE base 1e4, epsilon 1e-6, `gelu_pytorch_tanh`).
The ComfyUI single file holds the whole encoder-decoder under `model.` (the decoder is never read) and the Gemma
SentencePiece model as `spiece_model`, read into transformers' Gemma tokenizer without the sentencepiece package.
`sa3_recipe` is the reference conditioning (diffusers `StableAudio3Pipeline.encode_prompt`: no special tokens, 256
tokens padded right, the padded output and its mask).
"""

from __future__ import annotations

from typing import Any

from graft_core.text.encoders import EncoderInfo, embedded_tokenizer, layer_ids, quant_of, shape, storage_of

TITLES = {"t5gemma": "T5Gemma"}
POSITIONS = True
NORM = "encoder.norm"  # final norm (an identity when the file has none)
SIZES = {(8, 512): "s", (12, 768): "b", (24, 1024): "l", (24, 1152): "ml", (24, 2048): "xl", (26, 2304): "2b", (42, 3584): "9b"}
RELEASE = {"attention_bias": False, "attention_dropout": 0.0, "attn_logit_softcapping": 50.0, "final_logit_softcapping": 30.0,
           "hidden_activation": "gelu_pytorch_tanh", "max_position_embeddings": 8192, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
           "sliding_window": 4096, "dropout_rate": 0.0, "pad_token_id": 0, "eos_token_id": 1, "bos_token_id": 2}
FIRST = "encoder.layers.0.pre_self_attn_layernorm.weight"

RULES = [
    {"subtype": "t5gemma_b", "prefixes": ["model.", ""], "description": "T5Gemma b-b encoder (Stable Audio 3)",
     "tensors": [{"name": "encoder.embed_tokens.weight", "shape": [256000, 768]}, {"name": FIRST, "shape": [768]}]},
]


def sa3_recipe(id: str = "sa3_t5gemma") -> Any:
    from graft_core.text.recipe import template
    from graft_core.text.spec import Recipe, TapSpec

    return Recipe(id=id, version=1, render=template("{}"), taps=TapSpec(layers=(-1,)), padding="right", max_length=256, post="keep_pads")


def detect(header: dict[str, Any], meta: dict[str, Any]) -> EncoderInfo | None:
    hits = [k[: -len(FIRST)] for k in header if k.endswith(FIRST)]
    if not hits:
        return None
    prefix = min(hits, key=len)
    emb = prefix + "encoder.embed_tokens.weight"
    if emb not in header:
        return None
    vocab, hidden = shape(header[emb])[:2]
    ids = layer_ids([k[len(prefix):] for k in header if k.startswith(prefix)], r"encoder\.layers\.(\d+)\.")
    layers = len(ids)
    head = 256 if hidden in (2304, 3584) else 64
    first = f"{prefix}encoder.layers.0."
    cfg = dict(RELEASE, vocab_size=vocab, hidden_size=hidden, num_hidden_layers=layers, head_dim=head, query_pre_attn_scalar=head,
               num_attention_heads=shape(header[first + "self_attn.q_proj.weight"])[0] // head,
               num_key_value_heads=shape(header[first + "self_attn.k_proj.weight"])[0] // head,
               intermediate_size=shape(header[first + "mlp.gate_proj.weight"])[0],
               layer_types=["sliding_attention" if i % 2 == 0 else "full_attention" for i in range(layers)])
    linears = [k for k in header if k.startswith(prefix + "encoder.layers.") and k.endswith("_proj.weight")]
    info = EncoderInfo(kind="t5gemma", prefix=prefix, layers=layers, hidden=hidden, vocab=vocab,
                       subtype=f"t5gemma_{SIZES.get((layers, hidden), f'{layers}l{hidden}')}",
                       has_norm=f"{prefix}encoder.norm.weight" in header, storage=storage_of(header, linears),
                       quant=quant_of(header, False), tokenizer=embedded_tokenizer(header), config=cfg)
    info.ignored = sorted(k for k in header if rename(info, k) is None)
    return info


def make(info: EncoderInfo, layers: int, attn: str) -> Any:
    from transformers import T5GemmaConfig, T5GemmaEncoderModel

    enc = dict(info.config, num_hidden_layers=layers, layer_types=list(info.config["layer_types"])[:layers], use_cache=False)
    config = T5GemmaConfig(encoder=enc, decoder=dict(enc), is_encoder_decoder=False)
    # transformers has only the eager path for T5Gemma (soft-capped attention logits); `attn` is not used.
    config._attn_implementation = "eager"
    config.encoder._attn_implementation = "eager"
    return T5GemmaEncoderModel(config)


def rename(info: EncoderInfo, key: str) -> str | None:
    if not key.startswith(info.prefix + "encoder."):
        return None
    name = key[len(info.prefix):]
    if name.endswith((".comfy_quant", "_scale", "_scale_2", ".scale_weight")):
        return None
    return name


def finish(model: Any, info: EncoderInfo) -> None:
    pass


def embed_output(model: Any, hidden: Any) -> Any:
    """Hidden state 0: T5Gemma scales the embedding by sqrt(width) in the encoder's forward, not in the embedding."""
    import torch

    return hidden * torch.tensor(model.encoder.config.hidden_size**0.5, dtype=hidden.dtype)


def parts(model: Any) -> tuple[Any, Any, Any]:
    return model.encoder.embed_tokens, model.encoder.layers, model.encoder.norm


def call(model: Any, ids: Any, mask: Any, positions: Any) -> Any:
    kwargs = {"input_ids": ids}
    if mask is not None:
        kwargs["attention_mask"] = mask
    if positions is not None:
        kwargs["position_ids"] = positions
    return model(**kwargs)


def tokenizer(path: Any, info: EncoderInfo) -> Any:
    from graft_core.text.encoders import embedded_bytes, files_tokenizer, gemma_spm_tokenizer

    if info.tokenizer == "spiece_model":
        return gemma_spm_tokenizer(embedded_bytes(path, "spiece_model"))
    return files_tokenizer(path)
