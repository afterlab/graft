"""Tokenizers of the decoder-LLM and umT5 text encoders, from the vendored files in `graft_core.configs` (nothing is
fetched from a hub; configs/README.md lists the folders).

- `qwen3`, `qwen3_vl`, `qwen2_5_vl`: one byte-level BPE vocabulary and merge list (`configs/qwen-tokenizer`) with each
  family's own added-token table and chat template (`configs/<family>/tokenizer_config.json`). Qwen2.5-VL has 22 added
  tokens, Qwen3 and Qwen3-VL the same 26 (<think>, </think>, <tool_response>, </tool_response> on top).
- `qwen3_5`: Qwen3.5's own vocabulary (248,044 pieces + 33 added, 248,320 embedding rows) and its pre-tokenizer
  regex (letters with combining marks stay one word).
- `umt5`: the umT5 SentencePiece unigram model (256,000 pieces + 300 sentinels), read without the sentencepiece
  package (`spm_pieces`) into transformers' T5 tokenizer, the class the reference loads; appends </s>.

Every tokenizer checks itself once against golden ids of the reference tokenizer (the upstream tokenizer.json) and
raises when they differ. Tokenizers that ship with the user's weights (Gemma, T5Gemma, H3 special tokens) are read
from the user's files with `from_files`, never vendored.
"""

from __future__ import annotations

import json
import struct
from functools import cache
from pathlib import Path
from typing import Any

import graft_core.loading  # noqa: F401  (hub libraries offline: tokenizers are read from the vendored folders only)
from graft_core.configs import config_dir

QWEN_BPE = "qwen-tokenizer"
# name -> (folder of tokenizer_config.json and the chat template, folder of vocab.json + merges.txt)
QWEN_FOLDERS = {
    "qwen3": ("qwen3", QWEN_BPE),
    "qwen3_vl": ("qwen3-vl", QWEN_BPE),
    "qwen2_5_vl": ("qwen2.5-vl", QWEN_BPE),
    "qwen3_5": ("qwen3.5/tokenizer", "qwen3.5/tokenizer"),
}
NAMES = (*QWEN_FOLDERS, "umt5")

GOLDEN_TEXT = ("A photo of a cat, <think> caf\N{LATIN SMALL LETTER E WITH ACUTE} \N{CJK UNIFIED IDEOGRAPH-65E5}\N{CJK UNIFIED IDEOGRAPH-672C} "
               "\N{DEVANAGARI LETTER HA}\N{DEVANAGARI VOWEL SIGN I}\N{DEVANAGARI LETTER NA}\N{DEVANAGARI SIGN VIRAMA}"
               "\N{DEVANAGARI LETTER DA}\N{DEVANAGARI VOWEL SIGN II}  x")  # accents, CJK, Devanagari combining marks, double space
# Ids of GOLDEN_TEXT (no special tokens added) from the upstream tokenizer.json of each release.
GOLDEN_IDS: dict[str, list[int]] = {
    "qwen3": [32, 6548, 315, 264, 8251, 11, 220, 151667, 51950, 75402, 21894, 84310, 42311, 101, 30484, 99, 43647, 220, 856],
    "qwen3_vl": [32, 6548, 315, 264, 8251, 11, 220, 151667, 51950, 75402, 21894, 84310, 42311, 101, 30484, 99, 43647, 220, 856],
    # Qwen2.5-VL has no <think> token: the text splits into three pieces.
    "qwen2_5_vl": [32, 6548, 315, 264, 8251, 11, 366, 26865, 29, 51950, 75402, 21894, 84310, 42311, 101, 30484, 99, 43647, 220, 856],
    "qwen3_5": [32, 6345, 314, 264, 7993, 11, 220, 248068, 50203, 220, 98823, 190488, 150127, 177453, 220, 830],
    "umt5": [320, 7821, 329, 289, 6283, 275, 1335, 118232, 926, 12831, 12338, 118638, 1193, 675],
}


class TokenizerError(RuntimeError):
    """A vendored tokenizer file is missing or does not reproduce the reference ids."""


def tokenizer(name: str) -> Any:
    """The tokenizer `name` (one of `NAMES`), built once and self-checked."""
    if name not in NAMES:
        raise KeyError(f"no vendored tokenizer {name!r} (known: {', '.join(NAMES)})")
    return _build(name)


@cache
def _build(name: str) -> Any:
    tok = _umt5() if name == "umt5" else _qwen(name)
    golden = GOLDEN_IDS.get(name)
    if golden is not None:
        got = tok(GOLDEN_TEXT, add_special_tokens=False)["input_ids"]
        if got != golden:
            raise TokenizerError(f"vendored {name} tokenizer does not reproduce the reference ids ({got[:12]} ... vs {golden[:12]} ...)")
    return tok


def _qwen(name: str) -> Any:
    from tokenizers import Regex, pre_tokenizers
    from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer

    cfg_folder, bpe_folder = (config_dir(*p.split("/")) for p in QWEN_FOLDERS[name])
    vocab, merges = bpe_folder / "vocab.json", bpe_folder / "merges.txt"
    missing = [p.name for p in (vocab, merges, cfg_folder / "tokenizer_config.json") if not p.is_file()]
    if missing:
        raise TokenizerError(f"{name} tokenizer files {missing} are missing (see configs/SOURCE.md)")
    tok = Qwen2Tokenizer.from_pretrained(str(cfg_folder), vocab_file=str(vocab), merges_file=str(merges), local_files_only=True)
    regex = json.loads((cfg_folder / "tokenizer_config.json").read_text(encoding="utf-8")).get("pretokenize_regex")
    if regex:
        # Qwen3.5 keeps combining marks inside words; the generic Qwen2 constructor ignores the key.
        tok.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
            [pre_tokenizers.Split(Regex(regex), behavior="isolated", invert=False),
             pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    return tok


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = value = 0
    while True:
        b = buf[i]
        i += 1
        value |= (b & 0x7F) << shift
        if b < 0x80:
            return value, i
        shift += 7


def _fields(buf: bytes):
    """(field number, wire type, value) of one protobuf message."""
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        num, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 1:
            value, i = buf[i:i + 8], i + 8
        elif wire == 2:
            n, i = _varint(buf, i)
            value, i = buf[i:i + n], i + n
        elif wire == 5:
            value, i = buf[i:i + 4], i + 4
        else:
            raise TokenizerError(f"unsupported protobuf wire type {wire} in a SentencePiece model")
        yield num, wire, value


def spm_pieces(path: Path) -> list[tuple[str, float, int]]:
    """(piece, score, type) of a SentencePiece model file: ModelProto field 1 is the repeated SentencePiece
    {1 piece, 2 score, 3 type (1 normal, 2 unknown, 3 control, 4 user defined, 6 byte)}."""
    pieces = []
    for num, wire, value in _fields(Path(path).read_bytes()):
        if num == 1 and wire == 2:
            piece, score, kind = "", 0.0, 1
            for f, w, v in _fields(value):
                if f == 1:
                    piece = v.decode("utf-8")
                elif f == 2 and w == 5:
                    score = struct.unpack("<f", v)[0]
                elif f == 3:
                    kind = v
            pieces.append((piece, score, kind))
    return pieces


def _umt5() -> Any:
    from tokenizers import AddedToken
    from transformers.models.t5.tokenization_t5 import T5Tokenizer

    folder = config_dir("umt5", "tokenizer")
    model = folder / "spiece.model"
    if not model.is_file():
        raise TokenizerError("umT5 tokenizer file spiece.model is missing from configs/umt5/tokenizer/ (see configs/SOURCE.md)")
    cfg = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
    pieces = spm_pieces(model)
    # The sentinels follow the pieces in reverse (<extra_id_0> is the last id), as in the release's tokenizer.json.
    extra = [f"<extra_id_{i}>" for i in reversed(range(int(cfg.get("extra_ids", 0))))]
    tok = T5Tokenizer(vocab=[(p, s) for p, s, _k in pieces] + [(t, 0.0) for t in extra], extra_ids=0, eos_token="</s>",
                      unk_token="<unk>", pad_token="<pad>", model_max_length=int(cfg.get("model_max_length", 512)))
    controls = [p for p, _s, kind in pieces if kind in (2, 3)]
    tok.add_tokens([AddedToken(t, special=True, normalized=False) for t in controls + extra], special_tokens=True)
    return tok


def from_files(folder: str | Path) -> Any:
    """A tokenizer that ships with the user's weights (tokenizer.json, or tokenizer.model / vocab.json with
    tokenizer_config.json, in `folder`), loaded offline. Never vendored (Gemma terms; H3 special tokens)."""
    from transformers import AutoTokenizer

    folder = Path(folder)
    if not any((folder / n).is_file() for n in ("tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json")):
        raise TokenizerError(f"{folder}: no tokenizer files (tokenizer.json, tokenizer.model, spiece.model or vocab.json) next to the weights")
    return AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
