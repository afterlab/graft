"""umT5-XXL encoder (Wan 2.1 / 2.2 text conditioning).

transformers' `UMT5EncoderModel`. Sizes from the header (width, feed-forward width, heads from the relative attention
bias, which umT5 keeps in every block); the rest is the google/umt5-xxl release config (gated-GELU feed-forward with
`gelu_new`, 32 buckets up to distance 128, epsilon 1e-6, scalable attention). Files: the ComfyUI / Wan release layout
(`shared.weight`, `encoder.*`; fp16, bf16, legacy scaled fp8 `scale_weight` + `scaled_fp8` marker, read by
components.quant) and llama.cpp GGUF (`enc.blk.N.*`, `token_embd`: `flux.t5`'s name table, with the relative bias of
every block). Linears cast per call, so the feed-forward's cast to `wo`'s storage dtype is removed (it would destroy the
activations with fp8 or GGUF storage); compute is bf16.

Tokenizer: the file's `spiece_model` tensor (the umT5 SentencePiece unigram model, read without the sentencepiece
package into transformers' T5 tokenizer with its precompiled normaliser, 300 sentinels), else the vendored `umt5`
tokenizer of `text.tokenize`. Both are checked against the release tokenizer's golden ids. `wan_recipe` is the
reference Wan conditioning (diffusers `WanPipeline._get_t5_prompt_embeds`: `</s>` appended, 512 tokens, pads zeroed).
"""

from __future__ import annotations

import re
from typing import Any

from graft_core.text.encoders import EncoderInfo, embedded_tokenizer, layer_ids, quant_of, shape, storage_of

TITLES = {"umt5": "umT5"}
POSITIONS = False
NORM = "encoder.final_layer_norm"
SIZES = {(24, 4096): "xxl", (24, 2048): "xl", (24, 1024): "large", (12, 768): "base", (8, 512): "small"}
RELEASE = {"feed_forward_proj": "gated-gelu", "dense_act_fn": "gelu_new", "is_gated_act": True, "layer_norm_epsilon": 1e-6,
           "relative_attention_max_distance": 128, "scalable_attention": True, "tie_word_embeddings": False, "dropout_rate": 0.0,
           "pad_token_id": 0, "eos_token_id": 1, "decoder_start_token_id": 0, "is_encoder_decoder": False}
EXTRA_IDS = 300
REL = "encoder.block.{}.layer.0.SelfAttention.relative_attention_bias.weight"

RULES = [
    {"subtype": "umt5_xxl", "prefixes": [""], "description": "umT5-XXL text encoder (Wan)",
     "tensors": [{"name": "shared.weight", "shape": [256384, 4096]}, {"name": REL.format(1), "shape": [32, 64]}]},
]


def wan_recipe(id: str = "wan_umt5") -> Any:
    from graft_core.text.recipe import template
    from graft_core.text.spec import Recipe, TapSpec

    return Recipe(id=id, version=1, render=template("{}</s>"), taps=TapSpec(layers=(-1,)), padding="right", max_length=512,
                  post="times_mask")


def _prefix(header: dict[str, Any]) -> str | None:
    hits = [k[: -len(REL.format(1))] for k in header if k.endswith(REL.format(1))]
    return min(hits, key=len) if hits else None


def detect(header: dict[str, Any], meta: dict[str, Any]) -> EncoderInfo | None:
    if "enc.blk.1.attn_rel_b.weight" in header:
        return _detect_gguf(header)
    prefix = _prefix(header)
    if prefix is None:
        return None
    emb = next((prefix + k for k in ("shared.weight", "encoder.embed_tokens.weight") if prefix + k in header), None)
    if emb is None:
        return None
    vocab, hidden = shape(header[emb])[:2]
    ids = layer_ids([k[len(prefix):] for k in header if k.startswith(prefix)], r"encoder\.block\.(\d+)\.")
    buckets, heads = shape(header[prefix + REL.format(0)])[:2]
    q = shape(header[f"{prefix}encoder.block.0.layer.0.SelfAttention.q.weight"])[0]
    ff = shape(header[f"{prefix}encoder.block.0.layer.1.DenseReluDense.wi_0.weight"])[0]
    return _info(prefix, len(ids), hidden, vocab, heads, q // heads, ff, buckets, header, False,
                 [k for k in header if k.startswith(prefix) and re.search(r"\.(q|k|v|o|wi_0|wi_1|wo)\.weight$", k)])


def _detect_gguf(header: dict[str, Any]) -> EncoderInfo:
    vocab, hidden = shape(header["token_embd.weight"])[:2]
    ids = layer_ids(list(header), r"enc\.blk\.(\d+)\.")
    buckets, heads = shape(header["enc.blk.0.attn_rel_b.weight"])[:2]
    q = shape(header["enc.blk.0.attn_q.weight"])[0]
    ff = shape(header["enc.blk.0.ffn_gate.weight"])[0]
    return _info("", len(ids), hidden, vocab, heads, q // heads, ff, buckets, header, True,
                 [k for k in header if k.startswith("enc.blk.") and k.endswith(("attn_q.weight", "ffn_up.weight"))])


def _info(prefix: str, layers: int, hidden: int, vocab: int, heads: int, d_kv: int, ff: int, buckets: int, header: dict[str, Any],
          gguf: bool, linears: list[str]) -> EncoderInfo:
    cfg = dict(RELEASE, d_model=hidden, d_ff=ff, d_kv=d_kv, num_heads=heads, num_layers=layers, num_decoder_layers=layers,
               vocab_size=vocab, relative_attention_num_buckets=buckets)
    info = EncoderInfo(kind="umt5", prefix=prefix, layers=layers, hidden=hidden, vocab=vocab,
                       subtype=f"umt5_{SIZES.get((layers, hidden), f'{layers}l{hidden}')}", storage=storage_of(header, linears),
                       quant=quant_of(header, gguf), tokenizer=embedded_tokenizer(header), config=cfg, gguf=gguf)
    info.ignored = sorted(k for k in header if rename(info, k) is None)
    return info


def make(info: EncoderInfo, layers: int, attn: str) -> Any:
    from transformers import UMT5Config, UMT5EncoderModel

    config = UMT5Config(**dict(info.config, num_layers=layers, use_cache=False))
    config._attn_implementation = attn
    return UMT5EncoderModel(config)


_TIED = ("shared.weight", "encoder.embed_tokens.weight")


def rename(info: EncoderInfo, key: str) -> str | tuple[str, ...] | None:
    if info.gguf:
        return gguf_name(key)
    if not key.startswith(info.prefix):
        return None
    name = key[len(info.prefix):]
    if name in _TIED:
        return _TIED if name == "shared.weight" else None
    if name.startswith("encoder.") and name.endswith(".weight") and not name.endswith(".scale_weight"):
        return name
    return None


def gguf_name(name: str) -> str | tuple[str, ...] | None:
    from graft_core.flux.t5 import map_gguf_name

    m = re.fullmatch(r"enc\.blk\.(\d+)\.attn_rel_b\.weight", name)
    if m:
        return REL.format(m.group(1))
    target = map_gguf_name(name)
    if target == "shared.weight":
        return _TIED
    return target


def finish(model: Any, info: EncoderInfo) -> None:
    model.encoder.embed_tokens.weight = model.shared.weight
    storage_safe_ffn(model)


def storage_safe_ffn(model: Any) -> None:
    """Drop the gated feed-forward's cast to `wo`'s weight dtype (the linears cast for themselves)."""
    for module in model.modules():
        if type(module).__name__ in ("UMT5DenseGatedActDense", "T5DenseGatedActDense"):
            module.forward = _ffn_forward.__get__(module)


def _ffn_forward(self: Any, hidden_states: Any) -> Any:
    gelu = self.act(self.wi_0(hidden_states))
    return self.wo(self.dropout(gelu * self.wi_1(hidden_states)))


def parts(model: Any) -> tuple[Any, Any, Any]:
    return model.encoder.embed_tokens, model.encoder.block, model.encoder.final_layer_norm


def call(model: Any, ids: Any, mask: Any, positions: Any) -> Any:
    return model(input_ids=ids, attention_mask=mask)


def tokenizer(path: Any, info: EncoderInfo) -> Any:
    from graft_core.text.encoders import embedded_bytes

    if info.tokenizer == "spiece_model":
        return spm_tokenizer(embedded_bytes(path, "spiece_model"), check=True)
    from graft_core.text.tokenize import tokenizer as vendored

    return vendored("umt5")


def spm_tokenizer(buf: bytes, *, extra_ids: int = EXTRA_IDS, check: bool = False) -> Any:
    """The umT5 SentencePiece unigram model as the release tokenizer.json builds it (google/umt5-xxl): Unigram over the
    pieces then the sentinels (in reverse), runs of spaces collapsed, Metaspace with a prefix space, controls and
    sentinels as special added tokens; wrapped as a transformers fast tokenizer."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers, pre_tokenizers
    from tokenizers.models import Unigram
    from transformers import PreTrainedTokenizerFast

    from graft_core.text.encoders import spm_proto

    pieces, _charsmap = spm_proto(buf)  # umT5's normaliser is the identity (no charsmap)
    extra = [f"<extra_id_{i}>" for i in reversed(range(extra_ids))]
    vocab = [(p, s) for p, s, _k in pieces] + [(t, 0.0) for t in extra]
    unk = next(i for i, (_p, _s, k) in enumerate(pieces) if k == 2)
    model = Tokenizer(Unigram(vocab, unk_id=unk, byte_fallback=False))
    model.normalizer = normalizers.Sequence([normalizers.Replace(Regex(" {2,}"), " ")])
    model.pre_tokenizer = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always", split=True)
    model.decoder = decoders.Metaspace(replacement="\u2581", prepend_scheme="always", split=True)
    controls = [p for p, _s, kind in pieces if kind in (2, 3)]
    model.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in controls + extra])
    tok = PreTrainedTokenizerFast(tokenizer_object=model, eos_token="</s>", unk_token=pieces[unk][0], pad_token="<pad>",
                                  model_max_length=512)
    if check and len(pieces) == 256000:
        from graft_core.text.tokenize import GOLDEN_IDS, GOLDEN_TEXT, TokenizerError

        got = tok(GOLDEN_TEXT, add_special_tokens=False)["input_ids"]
        if got != GOLDEN_IDS["umt5"]:
            raise TokenizerError(f"embedded umT5 tokenizer does not reproduce the reference ids ({got[:12]} ...)")
    return tok
