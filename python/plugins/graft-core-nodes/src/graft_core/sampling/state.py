"""The values of a joint audio-video sampler run: one tensor, sigma schedule, `ModelSampling` and noise per part of the latent, behind the
interfaces the samplers, `Guided` and the extensions use for one tensor (`joint.Joint` makes them).

`PartState` is a dict of tensors (one per part, in the latent's part order) with element-wise arithmetic, the torch functions
(`__torch_function__`) and the tensor methods mapped over the parts. `repeat`, `chunk` and `std` act on each part's batch axis and on each
part's own dims. The parts share the step index; their schedules can differ, so a number that stands for the step is the main part's (`main_of`).
"""

from __future__ import annotations

from collections.abc import Callable, ItemsView, Mapping, ValuesView
from typing import Any

import graft as g
import torch

from graft_core.sampling.samplers import NoiseSource

_SEED_STEP = 0x9E3779B97F4A7C15
ANY_SCHEDULE = "use euler, euler_ancestral, the dpmpp samplers or ddim"  # what samples parts with schedules of their own


def part_seed(seed: int, k: int) -> int:
    """The noise seed of part `k` (0 is the main part: the seed itself)."""
    return int(seed) if k == 0 else (int(seed) + k * _SEED_STEP) % (1 << 63)


def main_of(value: Any) -> Any:
    """The main part (the picture) of a joint value; any other value as it is."""
    return next(iter(value.values())) if isinstance(value, PartState) else value


def part_of(value: Any, key: str) -> Any:
    """Part `key` of a joint value; any other value (None, a number) as it is."""
    return value[key] if isinstance(value, PartState) else value


def rows_of(value: Any, start: int, stop: int) -> Any:
    """Batch rows `start` to `stop` of a tensor, or of every part."""
    return value.map(lambda v: v[start:stop]) if isinstance(value, PartState) else value[start:stop]


def _keys_of(args: Any) -> tuple[str, ...] | None:
    if isinstance(args, PartState):
        return args.keys()
    if isinstance(args, (list, tuple)):
        for a in args:
            k = _keys_of(a)
            if k is not None:
                return k
    if isinstance(args, dict):
        return _keys_of(list(args.values()))
    return None


def _pick(value: Any, key: str) -> Any:
    if isinstance(value, PartState):
        return value[key]
    if isinstance(value, list):
        return [_pick(v, key) for v in value]
    if isinstance(value, tuple):
        return tuple(_pick(v, key) for v in value)
    if isinstance(value, dict):
        return {k: _pick(v, key) for k, v in value.items()}
    return value


class PartState:
    """Tensors by part name with element-wise arithmetic (module docstring)."""

    __slots__ = ("_d",)

    def __init__(self, parts: dict[str, Any]):
        if not parts:
            raise ValueError("a PartState needs at least one part")
        object.__setattr__(self, "_d", dict(parts))

    @classmethod
    def of(cls, value: PartState | Mapping[str, Any]) -> PartState:
        return value if isinstance(value, PartState) else cls(dict(value))

    # -- mapping --
    def keys(self) -> tuple[str, ...]:
        return tuple(self._d)

    def items(self) -> ItemsView[str, Any]:
        return self._d.items()

    def values(self) -> ValuesView[Any]:
        return self._d.values()

    def __getitem__(self, key: str) -> Any:
        return self._d[key]

    def __contains__(self, key: object) -> bool:
        return key in self._d

    def __iter__(self):
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)

    def dict(self) -> dict[str, Any]:
        return dict(self._d)

    def map(self, fn: Callable[[Any], Any]) -> PartState:
        return PartState({k: fn(v) for k, v in self._d.items()})

    def __repr__(self) -> str:
        return "PartState(" + ", ".join(f"{k}={tuple(getattr(v, 'shape', ()))}" for k, v in self._d.items()) + ")"

    # -- element-wise --
    def _zip(self, other: Any, fn) -> PartState:
        if isinstance(other, PartState):
            if other.keys() != self.keys():
                raise ValueError(f"parts differ: {self.keys()} vs {other.keys()}")
            return PartState({k: fn(v, other[k]) for k, v in self._d.items()})
        return PartState({k: fn(v, other) for k, v in self._d.items()})

    def __add__(self, o): return self._zip(o, lambda a, b: a + b)
    def __radd__(self, o): return self._zip(o, lambda a, b: b + a)
    def __sub__(self, o): return self._zip(o, lambda a, b: a - b)
    def __rsub__(self, o): return self._zip(o, lambda a, b: b - a)
    def __mul__(self, o): return self._zip(o, lambda a, b: a * b)
    def __rmul__(self, o): return self._zip(o, lambda a, b: b * a)
    def __truediv__(self, o): return self._zip(o, lambda a, b: a / b)
    def __rtruediv__(self, o): return self._zip(o, lambda a, b: b / a)
    def __pow__(self, o): return self._zip(o, lambda a, b: a ** b)
    def __rpow__(self, o): return self._zip(o, lambda a, b: b ** a)
    def __neg__(self): return self.map(lambda a: -a)
    def __abs__(self): return self.map(abs)
    def __lt__(self, o): return self._zip(o, lambda a, b: a < b)
    def __le__(self, o): return self._zip(o, lambda a, b: a <= b)
    def __gt__(self, o): return self._zip(o, lambda a, b: a > b)
    def __ge__(self, o): return self._zip(o, lambda a, b: a >= b)
    def __eq__(self, o): return self._zip(o, lambda a, b: a == b)  # type: ignore[override]
    def __ne__(self, o): return self._zip(o, lambda a, b: a != b)  # type: ignore[override]
    __hash__ = None  # type: ignore[assignment]

    def __bool__(self) -> bool:
        return all(bool(v) for v in self._d.values())

    def __float__(self) -> float:
        """Only when every part holds the same scalar (one shared schedule)."""
        got = {float(v) for v in self._d.values()}
        if len(got) != 1:
            raise g.UserError(f"something in this run reads one number for the picture and the sound, whose schedules differ ({', '.join(self._d)}). "
                              f"Samplers: {ANY_SCHEDULE}; an extension reads the main part (graft_core.toolkit.sampling.main_of)")
        return got.pop()

    # -- shape-aware --
    @property
    def ndim(self) -> int:
        return max(int(v.ndim) for v in self._d.values())

    def repeat(self, n: int, *_rest: int) -> PartState:
        """`n` copies along each part's batch axis (the other sizes are ignored: each part keeps its own rank)."""
        return self.map(lambda v: v if v.ndim == 0 else v.repeat(n, *[1] * (v.ndim - 1)))

    def chunk(self, n: int, dim: int = 0) -> list[PartState]:
        pieces = {k: v.chunk(n, dim) for k, v in self._d.items()}
        count = min(len(p) for p in pieces.values())
        return [PartState({k: p[i] for k, p in pieces.items()}) for i in range(count)]

    def std(self, dim: Any = None, keepdim: bool = False, **kw: Any) -> PartState:
        """Per item over each part's own non-batch dims (the `dim` given for the joint value is ignored)."""
        return self.map(lambda v: v.std(dim=tuple(range(1, v.ndim)), keepdim=keepdim, **kw))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "_d":
            raise AttributeError(name)
        attrs = {k: getattr(v, name) for k, v in self._d.items()}
        if all(callable(a) for a in attrs.values()):
            def call(*args: Any, **kwargs: Any) -> PartState:
                return PartState({k: a(*_pick(args, k), **_pick(kwargs, k)) for k, a in attrs.items()})
            return call
        first = next(iter(attrs.values()))
        if all(a == first for a in attrs.values()) and not torch.is_tensor(first):
            return first  # dtype, device: shared by every part
        return PartState(attrs)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        keys = _keys_of(args) or _keys_of(kwargs)
        return PartState({k: func(*_pick(args, k), **_pick(kwargs, k)) for k in keys})


class PartSigmas:
    """Per-part sigma schedules of one length: `[i]` is the step's PartState of scalars; `tolist()` gives the
    samplers' zero tests (0 only where every part is 0)."""

    def __init__(self, parts: dict[str, torch.Tensor]):
        lengths = {len(v) for v in parts.values()}
        if len(lengths) != 1:
            raise g.UserError(f"the parts' sigma schedules differ in length: { {k: len(v) for k, v in parts.items()} }")
        self.parts = dict(parts)

    def __len__(self) -> int:
        return len(next(iter(self.parts.values())))

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return PartSigmas({k: v[i] for k, v in self.parts.items()})
        return PartState({k: v[i] for k, v in self.parts.items()})

    def __setitem__(self, i: Any, value: Any) -> None:
        for k, v in self.parts.items():
            v[i] = value[k] if isinstance(value, PartState) else value

    def clone(self) -> PartSigmas:
        return PartSigmas({k: v.clone() for k, v in self.parts.items()})

    def tolist(self) -> list[float]:
        rows = [v.tolist() for v in self.parts.values()]
        return [0.0 if all(r[i] == 0 for r in rows) else max(r[i] for r in rows) for i in range(len(self))]

    def to(self, *a: Any, **kw: Any) -> PartSigmas:
        return PartSigmas({k: v.to(*a, **kw) for k, v in self.parts.items()})


class PartSampling:
    """One `ModelSampling` per part behind the ModelSampling surface `Guided` and the samplers use; `kept` parts see
    model time 0 and c_in 1 (they are given clean)."""

    def __init__(self, parts: dict[str, Any], kept: set[str] | frozenset[str] = frozenset()):
        self.parts, self.kept = dict(parts), frozenset(kept)
        spaces = {type(ms.space) for ms in self.parts.values()}
        if len(spaces) != 1:
            raise g.Unsupported("the parts of this latent sample in different noise spaces (flow and discrete)")
        self.space = next(iter(self.parts.values())).space
        self.main = next(iter(self.parts))

    @property
    def sigma_max(self) -> torch.Tensor:
        return self.parts[self.main].sigma_max

    def _each(self, name: str, *args: Any) -> PartState:
        keys = _keys_of(args)
        return PartState({k: getattr(self.parts[k], name)(*_pick(args, k)) for k in keys})

    def c_in(self, sigma):
        out = self._each("c_in", sigma)
        return PartState({k: torch.ones_like(sigma[k]) if k in self.kept else v for k, v in out.items()})

    def model_time(self, sigma):
        return PartState({k: torch.zeros_like(sigma[k]) if k in self.kept else self.parts[k].model_time(sigma[k]) for k in sigma.keys()})

    def to_x0(self, pred, x, sigma):
        return self._each("to_x0", pred, x, sigma)

    def from_x0(self, x0, x, sigma):
        return self._each("from_x0", x0, x, sigma)

    def noised(self, x0, noise, sigma):
        return self._each("noised", x0, noise, sigma)


class PartNoise:
    """`NoiseSource` per part (seeds by `part_seed`)."""

    def __init__(self, seed: int, x: PartState, sigmas: PartSigmas):
        self.sources = {k: NoiseSource(part_seed(seed, i), x[k], sigmas.parts[k]) for i, k in enumerate(x.keys())}

    def ancestral(self) -> PartState:
        return PartState({k: s.ancestral() for k, s in self.sources.items()})

    def brownian(self, sigma: PartState, sigma_next: PartState) -> PartState:
        return PartState({k: s.brownian(sigma[k], sigma_next[k]) for k, s in self.sources.items()})


class PartAdapter:
    """The family adapter, its per-part output as a PartState."""

    def __init__(self, network: Any):
        self.network = network
        self.batch_tokens, self.reads = getattr(network, "batch_tokens", None), getattr(network, "reads", None)

    def __call__(self, x_in: PartState, t: PartState, entries: list[Any], extra: dict | None = None) -> PartState:
        out = self.network(x_in, t, entries) if extra is None else self.network(x_in, t, entries, extra)
        if not isinstance(out, (dict, PartState)):
            raise g.Unsupported("the network of a joint audio-video model must return one prediction per part")
        out = PartState.of(out)
        if out.keys() != x_in.keys():
            raise g.Unsupported(f"the network returned parts {out.keys()}, the latent has {x_in.keys()}")
        return out
