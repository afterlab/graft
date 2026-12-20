"""The conversation the worker keeps: which tokens the model has read or written, and what it remembers of them.

Between steps all of it is in RAM, so the model is the only thing of the assistant on the card. Attention layers remember every token by itself and can be
cut back to any length (`pieces`). Linear-attention layers (Qwen3.5) hold a running state that cannot: the session keeps copies of it at a few
places (`saves`), goes back to the newest one before a change, and the rest is read again. There is one session; another conversation or model replaces it."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import graft as g
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer

from graft_core.assistant.template import Written

Tensors = list[tuple[torch.Tensor, torch.Tensor]]


class Room(DynamicLayer):
    """An attention layer's memory with a fixed place for `room` tokens: nothing is copied when a token is added, and only those that are there are looked at."""

    def __init__(self, room: int):
        super().__init__()
        self.room, self.used = room, 0

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.keys, self.values = (t.new_empty((*t.shape[:2], self.room, t.shape[-1])) for t in (key_states, value_states))
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        start, self.used = self.used, self.used + key_states.shape[-2]
        self.keys[:, :, start:self.used] = key_states
        self.values[:, :, start:self.used] = value_states
        return self.keys[:, :, :self.used], self.values[:, :, :self.used]

    def get_seq_length(self) -> int:
        return self.used


@dataclass
class Piece:
    """What the attention layers remember of the tokens `start` to `end`."""

    start: int
    end: int
    layers: Tensors


@dataclass
class Save:
    """The state of the linear-attention layers after `at` tokens."""

    at: int
    layers: Tensors


@dataclass
class Open:
    """The step that ended last, to go on from: the conversation before it, its tokens and the text it sent."""

    keys: list[int]
    ids: list[int]
    sent: dict[str, str]
    names: tuple[str, ...]  # of calls that were being written again


def _bytes(layers: Iterable[Tensors]) -> int:
    return sum(t.numel() * t.element_size() for tensors in layers for pair in tensors for t in pair)


class Session:
    def __init__(self) -> None:
        self.model = ""  # the model's key
        self.release()

    def release(self) -> None:
        """Forget everything; the next step reads the conversation again. May come while a step runs: that one keeps what is on the card."""
        self.keys: list[int] = []
        self.pieces: list[Piece] = []
        self.saves: dict[int, Save] = {}
        self.places: frozenset[int] = frozenset()  # where the step that runs wants a save
        self.turn: Any = None  # the newest message of the user, and where it is
        self.written: list[Written] = []  # what the steps since then wrote
        self.open: Open | None = None

    def size(self) -> int:
        return _bytes(p.layers for p in self.pieces) + _bytes(s.layers for s in self.saves.values())

    def belongs_to(self, model: str) -> None:
        if model != self.model:
            self.release()
            self.model = model

    def place(self, keys: list[int], linear: bool) -> int:
        """Where reading `keys` has to begin. At least the last token is always read: its answer is wanted."""
        most = min(len(self.keys), len(keys) - 1)
        same = next((n for n in range(most) if self.keys[n] != keys[n]), most)
        return max((s for s in self.saves if s <= same), default=0) if linear else same

    def cut(self, at: int, places: Iterable[int]) -> None:
        """Forget what comes after `at`, and the saves that are at none of `places` any more."""
        self.keys, self.places = self.keys[:at], frozenset(places)
        kept = [p for p in self.pieces if p.start < at]
        if kept and kept[-1].end > at:
            last = kept.pop()
            kept.append(Piece(last.start, at, [(k[:, :, :at - last.start], v[:, :, :at - last.start]) for k, v in last.layers]))
        self.pieces = kept
        self.saves = {s: save for s, save in self.saves.items() if s == at or (s < at and s in self.places)}

    def to_card(self, config: Any, device: Any, room: int) -> DynamicCache:
        """The model's memory of `keys` with place for `room` tokens."""
        cache = DynamicCache(config=config)
        at = len(self.keys)
        for n, layer in enumerate(cache.layers):
            if type(layer) is DynamicLayer:
                cache.layers[n] = Room(room)
            elif type(layer) is not LinearAttentionLayer:
                raise g.Unsupported(f"the assistant cannot keep the memory of a {type(layer).__name__}")
        if not at:
            return cache
        rooms, states = _layers(cache)
        for piece in self.pieces:
            for layer, (k, v) in zip(rooms, piece.layers, strict=True):
                layer.update(k.to(device), v.to(device))
        if states:
            for layer, (conv, state) in zip(states, self.saves[at].layers, strict=True):
                conv, state = conv.to(device), state.to(device)
                layer.lazy_initialization(conv_states=conv, recurrent_states=state)
                layer.conv_states[0].copy_(conv)
                layer.recurrent_states[0].copy_(state)
                layer.has_previous_state[0] = True
                layer.cumulative_length_linear.fill_(at)
        return cache

    def save(self, cache: DynamicCache, at: int, state: Tensors | None = None) -> None:
        """Keep a copy of the state that cannot be cut back."""
        if at and (layers := state or running(cache)):
            self.saves[at] = Save(at, layers)

    def to_ram(self, cache: DynamicCache, keys: list[int], state: Tensors | None = None) -> None:
        """Take what the model read and wrote since `to_card` off the card. `keys`: all the tokens it remembers now. `state`: `running` after them,
        when the layers have gone on since."""
        rooms, start = _layers(cache)[0], self.pieces[-1].end if self.pieces else 0
        if rooms and start < len(keys):
            self.pieces.append(Piece(start, len(keys), [tuple(t[:, :, start:len(keys)].to("cpu", copy=True) for t in (r.keys, r.values)) for r in rooms]))
        self.saves = {s: save for s, save in self.saves.items() if s in self.places}
        self.save(cache, len(keys), state)
        self.keys = keys


def running(cache: DynamicCache) -> Tensors:
    """A copy in RAM of the state of the linear-attention layers, empty before the first token."""
    return [(s.conv_states[0].to("cpu", copy=True), s.recurrent_states[0].to("cpu", copy=True)) for s in _layers(cache)[1] if s.has_previous_state[0]]


def _layers(cache: DynamicCache) -> tuple[list[Room], list[LinearAttentionLayer]]:
    return [x for x in cache.layers if isinstance(x, Room)], [x for x in cache.layers if isinstance(x, LinearAttentionLayer)]


SESSION = Session()
g.hold_cache("graft_core.assistant", "Assistant conversation", SESSION.size, SESSION.release)
