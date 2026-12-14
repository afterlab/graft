"""Prompt weighting syntax and CLIP chunk packing.

Syntax: `(text)` multiplies the weight by 1.1, `(text:w)` by w, `[text]` divides by 1.1, nesting
multiplies, `\\(` `\\)` `\\[` `\\]` `\\:` are literal characters. An unmatched closer is literal; an
unclosed opener still applies its default factor to the rest of the prompt. `BREAK` (upper case,
whitespace-separated) ends the current 75-token chunk.

Packing: words are tokenized one by one (CLIP's BPE never merges across spaces, so this equals
tokenizing the whole text) and packed into chunks of 75 tokens; a word that does not fit moves to the
next chunk unless it is longer than half a chunk, in which case it is split.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from graft_core.loras.stack.tags import strip_for_encoder

CHUNK_TOKENS = 75
BREAK = "BREAK"
_EMBEDDING = re.compile(r"^embedding:([^\s,;!?()]+?)([,;!?]*)$", re.IGNORECASE)
_WEIGHT = re.compile(r":\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*\)")
_BREAK_SPLIT = re.compile(r"(?<!\S)BREAK(?!\S)")
_UP, _DOWN = 1.1, 1 / 1.1


def embedding_ref(word: str) -> tuple[str, str] | None:
    """`(name, trailing punctuation)` when a prompt word is an `embedding:name` reference (case-insensitive prefix), else None."""
    m = _EMBEDDING.match(word)
    return (m.group(1), m.group(2)) if m else None


def strip_embeddings(text: str) -> str:
    """The text without `embedding:name` words (for T5 and LLM encoders, which have no embeddings)."""
    return " ".join(w for w in text.split(" ") if embedding_ref(w) is None)


@dataclass(frozen=True)
class Segment:
    text: str
    weight: float = 1.0
    is_break: bool = False


def parse_prompt(text: str) -> list[Segment]:
    """Weighted segments in order; `BREAK` becomes a segment with `is_break=True`. `<lora:name:w>` tags are removed
    with a warning (a Prompt LoRAs node applies them; an encoder would read them as words)."""
    text = strip_for_encoder(text)
    pieces: list[list] = []  # [text, weight]
    stack: list[tuple[str, int]] = []  # (opener, index into pieces)
    buf: list[str] = []

    def flush() -> None:
        if buf:
            pieces.append(["".join(buf), 1.0])
            buf.clear()

    def scale(start: int, factor: float) -> None:
        for piece in pieces[start:]:
            piece[1] *= factor

    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            buf.append(text[i + 1])
            i += 2
            continue
        if ch in "([":
            flush()
            stack.append((ch, len(pieces)))
        elif ch == ":" and stack and stack[-1][0] == "(" and (m := _WEIGHT.match(text, i)):
            flush()
            _, start = stack.pop()
            scale(start, float(m.group(1)))
            i = m.end()
            continue
        elif ch == ")" and stack and stack[-1][0] == "(":
            flush()
            scale(stack.pop()[1], _UP)
        elif ch == "]" and stack and stack[-1][0] == "[":
            flush()
            scale(stack.pop()[1], _DOWN)
        else:
            buf.append(ch)
        i += 1
    flush()
    for opener, start in reversed(stack):
        scale(start, _UP if opener == "(" else _DOWN)
    return _split_breaks(_merge(pieces))


def _merge(pieces: list[list]) -> list[Segment]:
    out: list[Segment] = []
    for text, weight in pieces:
        if not text:
            continue
        if out and abs(out[-1].weight - weight) < 1e-9:
            out[-1] = Segment(out[-1].text + text, weight)
        else:
            out.append(Segment(text, weight))
    return out


def _split_breaks(segments: list[Segment]) -> list[Segment]:
    out: list[Segment] = []
    for seg in segments:
        parts = _BREAK_SPLIT.split(seg.text)
        for k, part in enumerate(parts):
            if k:
                out.append(Segment(BREAK, 1.0, is_break=True))
            if part.strip():
                out.append(Segment(part, seg.weight))
    return out


def pack_chunks(segments: list[Segment], tokenize) -> list[list[tuple[int, float]]]:
    """Token/weight pairs per chunk (at most 75 each, no BOS/EOS); always at least one chunk.

    `tokenize(word) -> list[int]` returns the BPE ids of one word without special tokens.
    """
    chunks: list[list[tuple[int, float]]] = [[]]
    for seg in segments:
        if seg.is_break:
            chunks.append([])
            continue
        for word in seg.text.replace("\n", " ").split(" "):
            if not word:
                continue
            ids = tokenize(word)
            room = CHUNK_TOKENS - len(chunks[-1])
            if len(ids) > room and len(ids) <= CHUNK_TOKENS // 2 and chunks[-1]:
                chunks.append([])
            for tok in ids:
                if len(chunks[-1]) == CHUNK_TOKENS:
                    chunks.append([])
                chunks[-1].append((tok, seg.weight))
    if len(chunks) > 1 and not chunks[-1]:
        chunks.pop()
    return chunks
