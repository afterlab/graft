"""The YuE2 text / ABC tokenizer: byte-level BPE over the checkpoint's `qwen.tiktoken` ranks.

The ranks file (one `<base64 bytes> <rank>` line per token) and the split pattern are the checkpoint's; the merge loop is
tiktoken's byte-pair merge (lowest-rank adjacent pair first), written here so no tokenizer package is needed. Text is NFC
normalised first, as upstream (multimodal-art-projection/YuE `tokenization_yue2.py`, Apache-2.0). Special tokens are
never produced by `encode`; the prompt protocol adds them as ids.
"""

from __future__ import annotations

import base64
import unicodedata
from functools import lru_cache
from pathlib import Path

PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
ORDINARY = 151643  # ordinary tokens of the released file


class YuE2Tokenizer:
    def __init__(self, ranks_file: str | Path):
        import regex

        lines = Path(ranks_file).read_bytes().splitlines()
        ranks: dict[bytes, int] = {}
        for line in lines:
            if line.strip():
                token, rank = line.split()
                ranks[base64.b64decode(token)] = int(rank)
        if not ranks or set(ranks.values()) != set(range(len(ranks))):
            raise ValueError(f"{Path(ranks_file).name}: expected unique contiguous ranks from 0")
        if any(bytes([b]) not in ranks for b in range(256)):
            raise ValueError(f"{Path(ranks_file).name}: every single byte needs a rank")
        self.ranks = ranks
        self.decoder = {r: t for t, r in ranks.items()}
        self.size = len(ranks)
        self._split = regex.compile(PATTERN)
        self._piece = lru_cache(maxsize=65536)(self._encode_piece)

    def _encode_piece(self, piece: bytes) -> tuple[int, ...]:
        rank = self.ranks.get(piece)
        if rank is not None:
            return (rank,)
        parts = [piece[i:i + 1] for i in range(len(piece))]
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get(parts[i] + parts[i + 1])
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        return tuple(self.ranks[p] for p in parts)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in self._split.findall(unicodedata.normalize("NFC", text)):
            out.extend(self._piece(piece.encode("utf-8")))
        return out

    def decode(self, ids) -> str:
        return b"".join(self.decoder[int(i)] for i in ids if int(i) in self.decoder).decode("utf-8", errors="replace")
