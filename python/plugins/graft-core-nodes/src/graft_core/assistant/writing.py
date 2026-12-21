"""Writing: which token comes next, and what the tokens written so far mean.

`Writing` follows one answer through its stages: `thinking`, `answer`, `call`, `after` (a call). Outside a call the model is free, inside one
only tokens count that the state machine lets through (`calls`), and text that can only be one thing is put in without asking the model."""

from __future__ import annotations

import codecs
import math
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from graft_core.assistant.calls import Machine, Tool
from graft_core.assistant.template import Chat

BEST = 64  # the likeliest tokens, the only ones looked at unless a call takes none of them
MAX_CALLS = 8  # in one step
PORTS = ("thinking", "answer", "tool")


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 20
    seed: int = 0


_BYTE, _UNUSED = re.compile(r"<0x([0-9A-F]{2})>"), re.compile(r"<unused\d+>")
SPACE = "\N{LOWER ONE EIGHTH BLOCK}"


def _spelled(token: str) -> bytes | None:
    """The bytes of a token of a vocabulary that holds text with `SPACE` for a space, and single bytes by their number (Gemma)."""
    if byte := _BYTE.fullmatch(token):
        return bytes((int(byte[1], 16),))
    return None if _UNUSED.fullmatch(token) else token.replace(SPACE, " ").encode()


class Vocabulary:
    """The bytes every token stands for (`pieces`; None for the marks of the model and for rows without a token)."""

    def __init__(self, tokenizer: Any):
        vocab, added = tokenizer.get_vocab(), tokenizer.get_added_vocab()
        table = {c: b for b, c in _byte_characters().items()}
        spelled = _spelled if "<0x00>" in vocab else lambda token: bytes(table[c] for c in token)
        self.pieces: list[bytes | None] = [None] * (max(vocab.values()) + 1)
        self.marks = {i: t.encode() for t, i in added.items()}
        for token, i in vocab.items():
            if token not in added:
                self.pieces[i] = spelled(token)
        firsts = np.array([p[0] if p else 256 for p in self.pieces])
        self.by_first = [np.flatnonzero(firsts == b) for b in range(256)]

    def bytes(self, token: int) -> bytes:
        return self.marks.get(token) or self.pieces[token] or b""


def _byte_characters() -> dict[int, str]:
    """The character byte-level vocabularies write each byte as."""
    shown = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    hidden = [b for b in range(256) if b not in shown]
    return {**{b: chr(b) for b in shown}, **{b: chr(256 + n) for n, b in enumerate(hidden)}}


@lru_cache(maxsize=2)
def vocabulary(tokenizer: Any) -> Vocabulary:
    return Vocabulary(tokenizer)


def ranked(logits: torch.Tensor, s: Sampling, n: int) -> list[int]:
    """The likeliest tokens in the order sampling takes them: the first is the one that is drawn, the next the one that would be drawn without it.
    `n`: the number of the token in the answer, so that going on after a stop draws the same."""
    best = logits.topk(min(BEST, logits.numel()))
    ids, values = best.indices.tolist(), best.values.tolist()
    if s.temperature <= 0:
        return ids
    weights = [math.exp((v - values[0]) / s.temperature) for v in values[:s.top_k or None]]
    total, kept, seen = sum(weights), 0, 0.0
    while kept < len(weights) and (kept == 0 or seen < s.top_p * total):
        seen += weights[kept]
        kept += 1
    dice = random.Random(f"{s.seed}:{n}")
    score = [math.log(max(w, 1e-300)) - math.log(-math.log(dice.random() or 1e-300)) for w in weights[:kept]]
    return [ids[i] for i in sorted(range(kept), key=lambda i: -score[i])] + ids[kept:]


class Writing:
    """`tell(port, text)` gets the text as it grows. `names`: the tools of calls that were begun before and are written again."""

    def __init__(self, chat: Chat, tools: list[Tool], eos: tuple[int, ...], *, thinks: bool, thoughts: int, names: tuple[str, ...] = (),
                 tell: Callable[[str, str], None] = lambda _port, _text: None):
        self.chat, self.tools, self.eos, self.tell = chat, tools, frozenset(eos), tell
        self.vocab = vocabulary(chat.tokenizer)
        self.stage = "thinking" if thinks else "answer"
        self.thoughts, self.thought = thoughts, 0  # tokens allowed, tokens written
        self.names = names
        self.ids: list[int] = []
        self.sent = dict.fromkeys(PORTS, "")
        self.calls: list[dict[str, Any]] = []
        self.searches = 0
        self._open = chat.token(chat.format.open) if chat.can_call else -1
        self._inside = {chat.token(mark): byte for mark, byte in chat.format.marks.items()} if chat.can_call else {}  # marks that occur in a call
        self._thought = chat.token(chat.thought) if chat.can_think else -1
        self._held, self._decoder = "", codecs.getincrementaldecoder("utf-8")("replace")
        self._call, self._name = b"", None
        self._machine: Machine = Machine(())
        self._next: tuple[int, Machine | None] = (-1, None)  # the token looked at last, and the machine after it
        self._left = -1  # the token forced() left to the model: it is taken when none of the likely ones fits

    # -- what may come --

    @property
    def over(self) -> bool:
        return self.stage == "after" and len(self.calls) >= max(MAX_CALLS, len(self.names))

    def forced(self, *, whole: bool = False) -> list[int]:
        """The tokens that have to come next, whatever the model thinks. In a call that goes on with a choice the last of them is left to the
        model (`whole`: not): the model writes it joined with what follows, "=open" and not "=" and "open". After a lone "=" it no longer knows
        which tool it meant: Qwen3.5 9B said it would open a template and, sampled, called describe_node."""
        if self.stage == "thinking":
            return self.chat.tokens(self.chat.enough) if self.thought >= self.thoughts else []
        if self.stage == "call":
            text, after = self._machine.forced()
            tokens = self.chat.tokens(self.chat.format.spelled(text))
            self._left = -1 if whole or after.complete or not tokens else tokens[-1]
            return tokens if whole or after.complete else tokens[:-1]
        return [self._open] if len(self.calls) < len(self.names) else []

    def allows(self, token: int) -> bool:
        piece = self.vocab.pieces[token] if token < len(self.vocab.pieces) else None
        if self.stage == "call":
            piece = self._inside.get(token, piece)
            self._next = (token, None if piece is None else self._machine.after(piece))
            return self._next[1] is not None
        if self.stage == "thinking":
            return piece is not None or token == self._thought
        if token == self._open:
            return bool(self.tools)
        if self.stage == "after":
            return token in self.eos or (piece is not None and not piece.strip() and self.ids[-1] != token)
        return bool(self.sent["answer"]) if token in self.eos else piece is not None

    def pick(self, logits: torch.Tensor, sampling: Sampling) -> int:
        for token in ranked(logits, sampling, len(self.ids)):
            if self.allows(token):
                return token
        if self._left >= 0 and self.allows(self._left):
            return self._left
        self.searches += 1
        row = logits.float().cpu().numpy()[:len(self.vocab.pieces)]
        some = np.arange(len(row))
        if self.stage == "call":
            marks = [token for token, byte in self._inside.items() if byte[0] in self._machine.first]
            some = np.concatenate([np.array(marks, dtype=np.int64), *(self.vocab.by_first[b] for b in self._machine.first)])
        return next(int(t) for t in some[np.argsort(-row[some], kind="stable")] if self.allows(int(t)))

    # -- what came --

    def take(self, token: int) -> None:
        self.ids.append(token)
        self._left = -1
        data = (self._inside.get(token) if self.stage == "call" else None) or self.vocab.bytes(token)
        if self.stage == "call":
            machine = self._next[1] if self._next[0] == token else self._machine.after(data)
            if machine is None:
                raise ValueError(f"token {token} does not fit the call")
            self._machine, self._next = machine, (-1, None)
            self._call += data
            self._called()
        elif token == self._open and self.stage != "thinking":
            tools = self.tools if len(self.calls) >= len(self.names) else [t for t in self.tools if t.name == self.names[len(self.calls)]]
            self._turn("call")
            self._call, self._machine = b"", Machine.of(self.chat.format.items(tools))
            self._name = self.names[len(self.calls)] if len(self.calls) < len(self.names) else None  # written before: known before it is spelled out
        elif self.stage == "thinking":
            self.thought += 1
            if token == self._thought:
                self._turn("answer")
            else:
                self._say("thinking", data)
        elif self.stage == "answer":
            self._say("answer", data)

    def _turn(self, stage: str) -> None:
        self.stage, self._held = stage, ""
        self._decoder.reset()

    def _say(self, port: str, data: bytes) -> None:
        """White space waits until something follows it: none is sent around a text."""
        text = self._held + self._decoder.decode(data)
        if not self.sent[port]:
            text = text.lstrip()
        shown = text.rstrip()
        self._held = text[len(shown):]
        if shown:
            self.sent[port] += shown
            self.tell(port, shown)

    def _called(self) -> None:
        if self._name is None and (name := self.chat.format.name(self.chat.format.text(self._call))) is not None:
            self._name = name
            if len(self.calls) >= len(self.names):
                self.sent["tool"] += name + "\n"
                self.tell("tool", name + "\n")
        if self._machine.complete:
            name, arguments = self.chat.format.read(self.chat.format.text(self._call), self.tools)
            self.calls.append({"name": name, "arguments": arguments})
            self._turn("after")

    @property
    def cut_call(self) -> str | None:
        return self._name if self.stage == "call" else None

    @property
    def message(self) -> dict[str, Any]:
        return {"role": "assistant", "text": self.sent["answer"], "thinking": self.sent["thinking"], "calls": self.calls}


def again(chat: Chat, so_far: dict[str, str], *, thinks: bool) -> tuple[list[int], tuple[str, ...]]:
    """The tokens of text that was written before, and the tools of the calls that came after it."""
    thinking, answer, names = (so_far.get(p, "") for p in PORTS)
    ids = chat.tokens(chat.plain(thinking)) if thinks else []
    if thinks and (answer or names):
        ids += chat.tokens(chat.enough)
    ids += chat.tokens(chat.plain(answer) + ("\n\n" if answer and names else ""))
    return ids, tuple(names.split())
