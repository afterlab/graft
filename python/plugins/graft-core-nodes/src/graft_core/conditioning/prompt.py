"""Prompt weighting syntax and CLIP chunk packing.

Syntax: `(text)` multiplies the weight by 1.1, `(text:w)` by w, `[text]` divides by 1.1, nesting
multiplies, `\\(` `\\)` `\\[` `\\]` `\\:` are literal characters. An unmatched closer is literal; an
unclosed opener still applies its default factor to the rest of the prompt. `BREAK` (upper case,
whitespace-separated) ends the current 75-token chunk.

Packing: words are tokenized one by one (CLIP's BPE never merges across spaces, so this equals
tokenizing the whole text) and packed into chunks of 75 tokens; a word that does not fit moves to the
next chunk unless it is longer than half a chunk, in which case it is split.

Schedules (`[from:to:when]`, `[a|b]`) are resolved to a plain prompt per sampling step before this parse
(`parse_schedule`, `prompt_at` at the end of this module; the encode nodes through `graft_core.text.schedule`).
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


# Prompt scheduling and alternation (A1111 syntax), resolved per sampling step before the weighting syntax above:
# `[from:to:when]` uses `from` up to step `when` and `to` after it, `[to:when]` adds `to` after step `when`, `[from::when]`
# removes `from` after it; `when` is a step number (an integer) or a fraction of the run's steps (a number with a point,
# `int(when * steps)`), clamped to the steps. `[a|b|c]` alternates: step k (from 1) uses option (k - 1) % n. Options nest. A
# bracket with neither a top-level `|` nor a trailing `:number` is the de-emphasis `[text]` and stays as it is, and so do a time
# code (`[00:05]`, `[00:05-00:08]`, which video prompts use) and a JSON list of objects; escapes stay for parse_prompt.

MAX_VARIANTS = 64
_NUMBER = re.compile(r"^\s*(?:\d+(?:\.\d*)?|\.\d+)\s*$")
_TIME = r"\d{1,2}(?::\d{2}){1,2}(?:\.\d+)?"
_PLAIN = re.compile(rf"^\s*(?:{_TIME}(?:\s*(?:-|–|—|to)\s*{_TIME})?|\{{.*\".*\}})\s*$", re.DOTALL)


@dataclass(frozen=True)
class Scheduled:
    before: tuple
    after: tuple
    when: float
    fraction: bool

    def switch(self, steps: int) -> int:
        """The last step (from 1) that uses `before`."""
        n = int(self.when * steps) if self.fraction else int(self.when)
        return max(0, min(int(steps), n))


@dataclass(frozen=True)
class Alternate:
    options: tuple


def _close(text: str, i: int) -> int | None:
    """Index of the `]` closing the `[` at `i` (nested brackets and parentheses, escapes skipped), or None."""
    depth, k = 0, i
    while k < len(text):
        ch = text[k]
        if ch == "\\":
            k += 2
            continue
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
            if depth == 0:
                return k if ch == "]" else None
        k += 1
    return None


def _split_top(text: str, sep: str) -> list[str]:
    parts, depth, start, k = [], 0, 0, 0
    while k < len(text):
        ch = text[k]
        if ch == "\\":
            k += 2
            continue
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif ch == sep and depth == 0:
            parts.append(text[start:k])
            start = k + 1
        k += 1
    parts.append(text[start:])
    return parts


def parse_schedule(text: str) -> tuple:
    """The prompt as a tuple of plain strings, `Scheduled` and `Alternate` nodes."""
    out: list = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            out.append("".join(buf))
            buf.clear()

    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            buf.append(text[i : i + 2])
            i += 2
            continue
        end = _close(text, i) if ch == "[" else None
        if end is None:
            buf.append(ch)
            i += 1
            continue
        body = text[i + 1 : end]
        if _PLAIN.match(body):
            buf.append(text[i : end + 1])
            i = end + 1
            continue
        options = _split_top(body, "|")
        parts = _split_top(body, ":")
        if len(options) > 1:
            flush()
            out.append(Alternate(tuple(parse_schedule(o) for o in options)))
        elif len(parts) in (2, 3) and _NUMBER.match(parts[-1]):
            flush()
            before, after = ("", parts[0]) if len(parts) == 2 else (parts[0], parts[1])
            out.append(Scheduled(parse_schedule(before), parse_schedule(after), float(parts[-1]), "." in parts[-1]))
        else:
            flush()
            out.append("[")
            out.extend(parse_schedule(body))
            out.append("]")
        i = end + 1
    flush()
    return tuple(out)


def is_scheduled(nodes: tuple) -> bool:
    return any(not isinstance(n, str) for n in nodes)


def prompt_at(nodes: tuple, step: int, steps: int) -> str:
    """The plain prompt of step `step` (from 1) of a run of `steps` steps."""
    out = []
    for n in nodes:
        if isinstance(n, str):
            out.append(n)
        elif isinstance(n, Scheduled):
            out.append(prompt_at(n.before if step <= n.switch(steps) else n.after, step, steps))
        else:
            out.append(prompt_at(n.options[(step - 1) % len(n.options)], step, steps))
    return "".join(out)


def first_prompt(nodes: tuple) -> str:
    """The prompt of the first step whatever the step count (a switch at 0 or 0.0 uses `to` from the start)."""
    out = []
    for n in nodes:
        if isinstance(n, str):
            out.append(n)
        elif isinstance(n, Scheduled):
            out.append(first_prompt(n.after if n.when == 0 else n.before))
        else:
            out.append(first_prompt(n.options[0]))
    return "".join(out)


def prompt_choices(nodes: tuple) -> list[str]:
    """Every plain prompt any step of any step count can use (first_prompt first); ValueError past MAX_VARIANTS."""
    texts = [""]
    for n in nodes:
        if isinstance(n, str):
            options = [n]
        elif isinstance(n, Scheduled):
            options = list(dict.fromkeys(prompt_choices(n.before) + prompt_choices(n.after)))
        else:
            options = list(dict.fromkeys(t for o in n.options for t in prompt_choices(o)))
        texts = list(dict.fromkeys(t + o for t in texts for o in options))
        if len(texts) > MAX_VARIANTS:
            raise ValueError(f"the prompt schedule has more than {MAX_VARIANTS} different prompts")
    first = first_prompt(nodes)
    return [first, *(t for t in texts if t != first)]
