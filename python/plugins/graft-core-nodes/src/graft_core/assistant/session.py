"""The conversation the worker keeps: which tokens the model has read or written, and what it remembers of them.

Between steps all of it is in RAM, so the model is the only thing of the assistant on the card. Attention layers remember every token by itself and can be
cut back to any length (`pieces`). Two kinds of layers cannot: linear-attention layers (Qwen3.5, Qwen4) hold a running state, and layers with a window (Gemma 4)
only remember the newest thousand tokens. The session keeps the state, or the tokens in the window (`tails`), at a few places (`saves`), goes back to the newest
one before a change, and the rest is read again. Qwen4's linear-attention layers hold more than one state: the n-gram layer's last two tokens and the last nine
places of its convolution are kept with the others. Its sparse-attention layers also remember every token, and its indexer one key for every whole block of four
(`groups`, cut back like the pieces); the block that is not whole yet is part of the state at a save. There is one session; another conversation or model
replaces it."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import graft as g
import torch
from transformers.cache_utils import DynamicCache, DynamicCompressedLayer, DynamicLayer, DynamicSlidingWindowLayer, LinearAttentionLayer

from graft_core.assistant.template import Written

Tensors = list[tuple[torch.Tensor, torch.Tensor]]


class Room(DynamicLayer):
    """An attention layer's memory with a fixed place for `room` tokens: nothing is copied when a token is added, and only those that are there are looked at.

    `window`: how many tokens before a new one the layer looks at, when not all. Then the tokens before `base` are forgotten, and the place is for the window and the
    tokens of one part: what was there before a part is still there after it, so a part that was left in the middle can be taken back."""

    def __init__(self, room: int, window: int | None = None, base: int = 0):
        super().__init__()
        self.room, self.window, self.is_sliding = room, window, window is not None
        self.base = self.used = base

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.keys, self.values = (t.new_empty((*t.shape[:2], self.room, t.shape[-1])) for t in (key_states, value_states))
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        start, self.used = self.used, self.used + key_states.shape[-2]
        first = self._first(start)
        if self.used - self.base > self.room:
            for t in (self.keys, self.values):
                t[:, :, :start - first] = t[:, :, first - self.base:start - self.base].clone()
            self.base = first
        self.keys[:, :, start - self.base:self.used - self.base] = key_states
        self.values[:, :, start - self.base:self.used - self.base] = value_states
        return self.part(first, self.used)

    def _first(self, at: int) -> int:
        """The first token that the one after `at` tokens looks at."""
        return 0 if self.window is None else max(0, at - self.window)

    def part(self, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        """What it remembers of the tokens `start` to `end`."""
        return self.keys[:, :, start - self.base:end - self.base], self.values[:, :, start - self.base:end - self.base]

    def get_seq_length(self) -> int:
        return self.used

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        first = self._first(self.used)
        return self.used - first + query_length, first


class Indexed(Room, DynamicCompressedLayer):
    """A sparse-attention layer (Qwen4): a `Room` for its keys and values, and the keys its indexer made of every block of `group` tokens
    (`compressed_states`, `compression_tails` as transformers keeps them)."""

    stream = "indexer"

    def __init__(self, room: int, group: int):
        super().__init__(room)
        self.group = group

    def blocks(self) -> torch.Tensor | None:
        return self.compressed_states.get(self.stream)

    def tail(self) -> torch.Tensor | None:
        return self.compression_tails.get(self.stream)


@dataclass
class Piece:
    """What the attention layers remember of the tokens `start` to `end`."""

    start: int
    end: int
    layers: Tensors


@dataclass
class Save:
    """A place to go back to, and what the layers that cannot be cut back hold there, after `at` tokens: the states of the linear-attention layers,
    and the block of an indexer that is not whole yet (see `running`)."""

    at: int
    layers: list[tuple[torch.Tensor, ...]]


@dataclass
class Blocks:
    """The keys the indexers made of the whole blocks of `group` tokens from the token `start` to `end`, `[batch, blocks, width]` by layer."""

    start: int
    end: int
    group: int
    layers: list[torch.Tensor]


@dataclass
class Open:
    """The step that ended last, to go on from: the conversation before it, its tokens and the text it sent."""

    keys: list[int]
    ids: list[int]
    sent: dict[str, str]
    names: tuple[str, ...]  # of calls that were being written again


def _bytes(layers: Iterable[Iterable[tuple[torch.Tensor, ...]]]) -> int:
    return sum(t.numel() * t.element_size() for tensors in layers for pair in tensors for t in pair)


class Session:
    def __init__(self) -> None:
        self.model = ""  # the model's key
        self.release()

    def release(self) -> None:
        """Forget everything; the next step reads the conversation again. May come while a step runs: that one keeps what is on the card."""
        self.keys: list[int] = []
        self.pieces: list[Piece] = []
        self.tails: list[Piece] = []  # of the layers with a window: every token that is in the window at one of the `saves`
        self.groups: list[Blocks] = []  # of the indexers
        self.saves: dict[int, Save] = {}
        self.places: frozenset[int] = frozenset()  # where the step that runs wants a save
        self.turn: Any = None  # the newest message of the user, and where it is
        self.written: list[Written] = []  # what the steps since then wrote
        self.open: Open | None = None

    def size(self) -> int:
        return (_bytes(p.layers for p in (*self.pieces, *self.tails)) + _bytes(s.layers for s in self.saves.values())
                + sum(t.numel() * t.element_size() for b in self.groups for t in b.layers))

    def belongs_to(self, model: str) -> None:
        if model != self.model:
            self.release()
            self.model = model

    def place(self, keys: list[int], saved: bool) -> int:
        """Where reading `keys` has to begin. `saved`: only the `saves` can be gone back to. At least the last token is always read: its answer is wanted."""
        most = min(len(self.keys), len(keys) - 1)
        same = next((n for n in range(most) if self.keys[n] != keys[n]), most)
        return max((s for s in self.saves if s <= same), default=0) if saved else same

    def cut(self, at: int, places: Iterable[int]) -> None:
        """Forget what comes after `at`, and the saves that are at none of `places` any more."""
        self.keys, self.places = self.keys[:at], frozenset(places)
        self.pieces, self.tails = _until(self.pieces, at), _until(self.tails, at)
        self.groups = _whole_until(self.groups, at)
        self.saves = {s: save for s, save in self.saves.items() if s == at or (s < at and s in self.places)}

    def to_card(self, config: Any, device: Any, room: int, part: int) -> DynamicCache:
        """The model's memory of `keys` with place for `room` tokens, read at most `part` at once."""
        cache = DynamicCache(config=config)
        at = len(self.keys)
        for n, layer in enumerate(cache.layers):
            if type(layer) is DynamicLayer:
                cache.layers[n] = Room(room)
            elif type(layer) is DynamicSlidingWindowLayer:
                window = layer.sliding_window - 1
                cache.layers[n] = Room(min(room, window + part), window, max(0, at - window))
            elif type(layer) is DynamicCompressedLayer:
                cache.layers[n] = Indexed(room, config.indexer_compress_ratio)
            elif type(layer) is not LinearAttentionLayer:
                raise g.Unsupported(f"the assistant cannot keep the memory of a {type(layer).__name__}")
        if not at:
            return cache
        states = _kept(cache)
        for rooms, pieces in ((_rooms(cache), self.pieces), (_rooms(cache, windows=True), self.tails)):
            for piece in pieces:
                for layer, (k, v) in zip(rooms, piece.layers, strict=True):
                    if (start := max(piece.start, layer.used)) < piece.end:
                        layer.update(k[:, :, start - piece.start:].to(device), v[:, :, start - piece.start:].to(device))
            if any(layer.used != at for layer in rooms):
                raise RuntimeError(f"the conversation is kept with a gap before token {at}")
        for n, layer in enumerate(_indexed(cache)):
            blocks = [b.layers[n] for b in self.groups]
            if sum(t.shape[1] for t in blocks) != at // layer.group:
                raise RuntimeError(f"the indexer's blocks are kept with a gap before token {at}")
            if blocks:
                layer.compressed_states[layer.stream] = torch.cat(blocks, 1).to(device)
        if states:
            for layer, saved in zip(states, self.saves[at].layers, strict=True):
                _restore(layer, [t.to(device) for t in saved], at)
        return cache

    def save(self, cache: DynamicCache, at: int, state: list[tuple[torch.Tensor, ...]] | None = None) -> None:
        """Make this a place to go back to: keep what the layers that cannot be cut back remember here."""
        windows = _rooms(cache, windows=True)
        if not at or not (windows or _linear(cache)):
            return
        self.saves[at] = Save(at, state or running(cache))
        if windows:
            start = max(0, at - windows[0].window, self.tails[-1].end if self.tails else 0)
            self.tails += _taken(windows, start, at)

    def to_ram(self, cache: DynamicCache, keys: list[int], state: list[tuple[torch.Tensor, ...]] | None = None) -> None:
        """Take what the model read and wrote since `to_card` off the card. `keys`: all the tokens it remembers now. `state`: `running` after them,
        when the layers have gone on since."""
        self.pieces += _taken(_rooms(cache), self.pieces[-1].end if self.pieces else 0, len(keys))
        self.groups += _whole(_indexed(cache), self.groups[-1].end if self.groups else 0, len(keys))
        self.saves = {s: save for s, save in self.saves.items() if s in self.places}
        self.save(cache, len(keys), state)
        for window in {r.window for r in _rooms(cache, windows=True)}:
            self.tails = [t for t in self.tails if any(t.start < s and t.end > s - window for s in self.saves)]
        self.keys = keys


def running(cache: DynamicCache) -> list[tuple[torch.Tensor, ...]]:
    """A copy in RAM of what the layers that cannot be cut back hold, empty before the first token: of a linear-attention layer its convolution's
    state, its running state and its other states (Qwen4's n-gram layer: the convolution's last places, the last tokens); of an indexer the
    block that is not whole yet."""
    out = []
    for layer in _kept(cache):
        if isinstance(layer, Indexed):
            if (tail := layer.tail()) is None:
                return []
            out.append((tail.to("cpu", copy=True),))
            continue
        if not layer.has_previous_state[0]:
            return []
        more = [layer.conv_states[i] for i in range(1, layer.number_of_states) if layer.is_conv_states_initialized[i]]
        out.append(tuple(t.to("cpu", copy=True) for t in (layer.conv_states[0], layer.recurrent_states[0], *more)))
    return out


def _restore(layer: Any, saved: list[torch.Tensor], at: int) -> None:
    """Put back what `running` took of one layer, after `at` tokens."""
    if isinstance(layer, Indexed):
        layer.compression_tails[layer.stream] = saved[0]
        return
    conv, state, *more = saved
    layer.lazy_initialization(conv_states=conv, recurrent_states=state)
    for n, kept in enumerate((conv, *more)):
        if n:
            layer.lazy_initialization(conv_states=kept, state_idx=n, conv_kernel_size=kept.shape[-1])
        layer.conv_states[n].copy_(kept)
        layer.has_previous_state[n] = True
    layer.recurrent_states[0].copy_(state)
    layer.cumulative_length_linear.fill_(at)


def _linear(cache: DynamicCache) -> list[LinearAttentionLayer]:
    return [x for x in cache.layers if isinstance(x, LinearAttentionLayer)]


def _indexed(cache: DynamicCache) -> list[Indexed]:
    return [x for x in cache.layers if isinstance(x, Indexed)]


def _kept(cache: DynamicCache) -> list[Any]:
    """The layers with something to keep at a save, in their order."""
    return [x for x in cache.layers if isinstance(x, (LinearAttentionLayer, Indexed))]


def _rooms(cache: DynamicCache, *, windows: bool = False) -> list[Room]:
    """The attention layers that remember everything, or those with a window."""
    return [x for x in cache.layers if isinstance(x, Room) and x.is_sliding == windows]


def _taken(rooms: list[Room], start: int, end: int) -> list[Piece]:
    """A copy in RAM of what the layers remember of the tokens `start` to `end`."""
    if not rooms or start >= end:
        return []
    return [Piece(start, end, [tuple(t.to("cpu", copy=True) for t in r.part(start, end)) for r in rooms])]


def _whole(layers: list[Indexed], start: int, end: int) -> list[Blocks]:
    """A copy in RAM of the keys of the whole blocks the indexers made from the token `start` (where a block begins) to `end`."""
    if not layers:
        return []
    group = layers[0].group
    end = end // group * group
    if start >= end:
        return []
    return [Blocks(start, end, group, [x.blocks()[:, start // group:end // group].to("cpu", copy=True) for x in layers])]


def _whole_until(blocks: list[Blocks], at: int) -> list[Blocks]:
    """The whole blocks up to the token `at`."""
    out = []
    for b in blocks:
        end = min(b.end, at // b.group * b.group)
        if end > b.start:
            out.append(b if end == b.end else Blocks(b.start, end, b.group, [t[:, :(end - b.start) // b.group] for t in b.layers]))
    return out


def _until(pieces: list[Piece], at: int) -> list[Piece]:
    """The pieces up to the token `at`."""
    return [p if p.end <= at else Piece(p.start, at, [(k[:, :, :at - p.start], v[:, :, :at - p.start]) for k, v in p.layers]) for p in pieces if p.start < at]


SESSION = Session()
g.hold_cache("graft_core.assistant", "Assistant conversation", SESSION.size, SESSION.release)
