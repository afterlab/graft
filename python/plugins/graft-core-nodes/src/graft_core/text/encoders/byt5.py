"""byT5 encoder (HunyuanVideo 1.5 glyph encoder: byT5-small fine-tuned with colour and font tokens, Glyph-SDXL-v2).

transformers' `T5EncoderModel`. Sizes from the header (heads from the relative attention bias, which T5 keeps in block
0 only); the rest is the google/byt5-small release config (gated-GELU feed-forward, 32 buckets up to distance 128,
epsilon 1e-6). The glyph file has 1510 embedding rows: the 384 of byT5 (3 specials, 256 bytes, 125 sentinels) and the
glyph model's added colour / font tokens, which the HunyuanVideo family installs with `add_tokens` (ids from 384 in
order, as `tokenizer.add_tokens` gives them on the reference tokenizer). Compute is bf16; the feed-forward cast to
`wo`'s storage dtype is removed as for umT5.

Tokenizer (`ByteTokenizer`): UTF-8 bytes + 3, `<pad>` 0, `</s>` 1, `<unk>` 2, `<extra_id_i>` 383 - i, then the added
tokens; added tokens and specials are matched before the bytes.
"""

from __future__ import annotations

import re
from typing import Any

from graft_core.text.encoders import EncoderInfo, layer_ids, quant_of, shape, storage_of

TITLES = {"byt5": "byT5"}
POSITIONS = False
NORM = "encoder.final_layer_norm"
BASE_VOCAB = 384
SIZES = {(12, 1472): "small", (18, 1536): "base", (36, 1536): "large"}
RELEASE = {"feed_forward_proj": "gated-gelu", "layer_norm_epsilon": 1e-6, "relative_attention_max_distance": 128,
           "tie_word_embeddings": False, "dropout_rate": 0.0, "pad_token_id": 0, "eos_token_id": 1, "decoder_start_token_id": 0,
           "is_encoder_decoder": False}
REL = "encoder.block.{}.layer.0.SelfAttention.relative_attention_bias.weight"

RULES = [
    {"subtype": "byt5_small", "prefixes": [""], "description": "byT5-small text encoder (HunyuanVideo 1.5 glyphs)",
     "tensors": [{"name": "shared.weight", "shape": [None, 1472]}, {"name": REL.format(0), "shape": [32, 6]},
                 {"name": "encoder.block.11.layer.1.DenseReluDense.wo.weight", "shape": [1472, 3584]}]},
]


def detect(header: dict[str, Any], meta: dict[str, Any]) -> EncoderInfo | None:
    hits = [k[: -len(REL.format(0))] for k in header if k.endswith(REL.format(0))]
    if not hits:
        return None
    prefix = min(hits, key=len)
    if prefix + REL.format(1) in header:
        return None  # umT5
    emb = next((prefix + k for k in ("shared.weight", "encoder.embed_tokens.weight") if prefix + k in header), None)
    if emb is None:
        return None
    vocab, hidden = shape(header[emb])[:2]
    if vocab >= 4096:
        return None  # a word-piece T5 (FLUX's T5-XXL is graft_core.flux.t5)
    ids = layer_ids([k[len(prefix):] for k in header if k.startswith(prefix)], r"encoder\.block\.(\d+)\.")
    buckets, heads = shape(header[prefix + REL.format(0)])[:2]
    q = shape(header[f"{prefix}encoder.block.0.layer.0.SelfAttention.q.weight"])[0]
    ff = shape(header[f"{prefix}encoder.block.0.layer.1.DenseReluDense.wi_0.weight"])[0]
    cfg = dict(RELEASE, d_model=hidden, d_ff=ff, d_kv=q // heads, num_heads=heads, num_layers=len(ids), num_decoder_layers=len(ids),
               vocab_size=vocab, relative_attention_num_buckets=buckets)
    linears = [k for k in header if k.startswith(prefix) and re.search(r"\.(q|k|v|o|wi_0|wi_1|wo)\.weight$", k)]
    info = EncoderInfo(kind="byt5", prefix=prefix, layers=len(ids), hidden=hidden, vocab=vocab,
                       subtype=f"byt5_{SIZES.get((len(ids), hidden), f'{len(ids)}l{hidden}')}", storage=storage_of(header, linears),
                       quant=quant_of(header, False), config=cfg)
    info.ignored = sorted(k for k in header if rename(info, k) is None)
    return info


def make(info: EncoderInfo, layers: int, attn: str) -> Any:
    from transformers import T5Config, T5EncoderModel

    config = T5Config(**dict(info.config, num_layers=layers, use_cache=False))
    config._attn_implementation = attn
    return T5EncoderModel(config)


def rename(info: EncoderInfo, key: str) -> str | tuple[str, ...] | None:
    from graft_core.text.encoders.umt5 import rename as umt5_rename

    return umt5_rename(info, key)


def finish(model: Any, info: EncoderInfo) -> None:
    from graft_core.text.encoders.umt5 import storage_safe_ffn

    model.encoder.embed_tokens.weight = model.shared.weight
    storage_safe_ffn(model)


def parts(model: Any) -> tuple[Any, Any, Any]:
    return model.encoder.embed_tokens, model.encoder.block, model.encoder.final_layer_norm


def call(model: Any, ids: Any, mask: Any, positions: Any) -> Any:
    return model(input_ids=ids, attention_mask=mask)


class ByteTokenizer:
    """byT5's tokenizer (`__call__(text, add_special_tokens=)` -> {"input_ids"}, `pad_token_id`)."""

    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = 2

    def __init__(self, added: list[str] | tuple[str, ...] = ()):
        self.special = {"<pad>": 0, "</s>": 1, "<unk>": 2, **{f"<extra_id_{i}>": BASE_VOCAB - 1 - i for i in range(125)}}
        self.added = {t: BASE_VOCAB + i for i, t in enumerate(added)}
        table = {**self.special, **self.added}
        self._split = re.compile("(" + "|".join(re.escape(t) for t in sorted(table, key=len, reverse=True)) + ")")
        self._table = table

    def __len__(self) -> int:
        return BASE_VOCAB + len(self.added)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        for part in self._split.split(text):
            if not part:
                continue
            if part in self._table:
                ids.append(self._table[part])
            else:
                ids.extend(b + 3 for b in part.encode("utf-8"))
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def __call__(self, text: str, add_special_tokens: bool = True, **_: Any) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text, add_special_tokens)}


def tokenizer(path: Any, info: EncoderInfo) -> ByteTokenizer:
    return ByteTokenizer()


def add_tokens(module: Any, tokens: list[str]) -> ByteTokenizer:
    """Install a tokenizer with the glyph model's added tokens (ids 384, 385, ... in order) on a loaded encoder."""
    tok = ByteTokenizer(tokens)
    if len(tok) > module.info.vocab:
        raise ValueError(f"{len(tokens)} added tokens need {len(tok)} embedding rows; the file has {module.info.vocab}")
    module.tokenizer = tok
    return tok
