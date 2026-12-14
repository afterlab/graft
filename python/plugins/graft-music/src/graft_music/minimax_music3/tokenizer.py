"""The MiniMax Music 3 prompt tokenizer: byte-level BPE from a Hugging Face `tokenizer.json`, with no tokenizer package.

The text encoder file carries its tokenizer (`tokenizer_json`, the Qwen3 tokenizer plus the music special tokens).
Added tokens are matched in the text first (the prompt template is written with them), the rest is NFC normalised,
split by the file's pre-tokenizer pattern, mapped to byte-level symbols and merged by the file's merge ranks, as the
`tokenizers` BPE model does.
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache

DEFAULT_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


@lru_cache(maxsize=1)
def _byte_symbols() -> dict[int, str]:
    """GPT-2's printable stand-ins for the 256 byte values."""
    keep = set(range(0x21, 0x7F)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
    out, extra = {}, 0
    for b in range(256):
        if b in keep:
            out[b] = chr(b)
        else:
            out[b] = chr(256 + extra)
            extra += 1
    return out


def _pattern(spec: dict) -> str:
    pre = spec.get("pre_tokenizer") or {}
    for item in pre.get("pretokenizers", [pre]):
        if item.get("type") == "Split" and "Regex" in (item.get("pattern") or {}):
            return item["pattern"]["Regex"]
    return DEFAULT_PATTERN


class Tokenizer:
    def __init__(self, data: bytes | str):
        import regex

        spec = json.loads(data)
        model = spec.get("model") or {}
        if model.get("type") != "BPE":
            raise ValueError("the tokenizer is not a byte-level BPE tokenizer")
        self.vocab: dict[str, int] = model["vocab"]
        pairs = [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in model["merges"]]
        self.ranks = {p: i for i, p in enumerate(pairs)}
        self.added = {t["content"]: int(t["id"]) for t in spec.get("added_tokens", [])}
        self.decoder = {i: s for s, i in self.vocab.items()}
        self.added_decoder = {i: s for s, i in self.added.items()}
        self._symbols = _byte_symbols()
        self._unbyte = {s: b for b, s in self._symbols.items()}
        self._split = regex.compile(_pattern(spec))
        self._special = re.compile("|".join(re.escape(t) for t in sorted(self.added, key=len, reverse=True))) if self.added else None
        self._piece = lru_cache(maxsize=65536)(self._bpe)

    def _bpe(self, word: str) -> tuple[int, ...]:
        if word in self.vocab:
            return (self.vocab[word],)
        parts = list(word)
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        return tuple(self.vocab[p] for p in parts)

    def _encode_text(self, text: str, out: list[int]) -> None:
        for piece in self._split.findall(unicodedata.normalize("NFC", text)):
            out.extend(self._piece("".join(self._symbols[b] for b in piece.encode("utf-8"))))

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        pos = 0
        if self._special is not None:
            for m in self._special.finditer(text):
                if m.start() > pos:
                    self._encode_text(text[pos:m.start()], out)
                out.append(self.added[m.group(0)])
                pos = m.end()
        if pos < len(text):
            self._encode_text(text[pos:], out)
        return out

    def decode(self, ids) -> str:
        text, buf = [], bytearray()
        for i in ids:
            i = int(i)
            if i in self.added_decoder:
                text.append(buf.decode("utf-8", errors="replace"))
                buf.clear()
                text.append(self.added_decoder[i])
            elif i in self.decoder:
                buf.extend(self._unbyte[c] for c in self.decoder[i])
        text.append(buf.decode("utf-8", errors="replace"))
        return "".join(text)
