"""A stand-in CUDA card for checks that run on the CPU: `with FakeCuda() as card:`.

Tensors sent to `cuda` stay in normal memory, are marked as the card's and say `device=cuda:0`. An operation that mixes
the card's tensors with the CPU's fails with PyTorch's own error, as it does on a real card (a `copy_`, a 0-dim CPU number
and indexing with CPU indices are allowed there and here). The numbers are the CPU kernels', so a result is comparable bit
for bit with a plain CPU run. Streams, events and page-locking do nothing; the weight streamer runs its CUDA path, copy thread
included. `card.free` is what `manager(card)` reports as free memory, so a plan for 0 bytes needs no full card.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any
from unittest import mock

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.overrides import TorchFunctionMode

CARD = torch.device("cuda", 0)
_GENERATOR = torch.Generator
_DEVICE = torch.Tensor.device.__get__  # a new wrapper at every look: compared with ==
_IS_CUDA = torch.Tensor.is_cuda.__get__
_PACKERS = {torch._VF._pack_padded_sequence, torch._VF._pad_packed_sequence}
_PACKED = {*_PACKERS, torch._VF.lstm, torch._VF.gru}  # they take and give lengths on the CPU
_MIXES = {torch.Tensor.copy_, torch.Tensor.data.__set__, torch.Tensor.__getitem__, torch.Tensor.__setitem__, torch._has_compatible_shallow_copy_type}
_HOST_ONLY = {torch.Tensor.numpy, torch.Tensor.__array__}


class _Nothing:
    """A stream or an event: the copies here are done when the call returns."""

    def __init__(self, *_a: Any, **_k: Any) -> None: ...

    def _done(self, *_a: Any, **_k: Any) -> None: ...

    synchronize = wait_event = wait_stream = record = wait = _done


def tensors_in(value: Any, found: list[torch.Tensor] | None = None) -> list[torch.Tensor]:
    """The tensors in a call's arguments or result (`tree_leaves` takes longer than the calls of a tiny network do)."""
    found = [] if found is None else found
    if isinstance(value, torch.Tensor):
        found.append(value)
    elif isinstance(value, (list, tuple)):
        for v in value:
            tensors_in(v, found)
    elif isinstance(value, dict):
        for v in value.values():
            tensors_in(v, found)
    return found


class _GeneratorType(type):
    def __call__(cls, device: Any = "cpu") -> torch.Generator:
        return _GENERATOR()

    def __instancecheck__(cls, other: Any) -> bool:
        return isinstance(other, _GENERATOR)


class _Generator(metaclass=_GeneratorType):
    """`torch.Generator`, which draws the CPU's numbers whatever the device."""


class FakeCuda(TorchFunctionMode):
    # Storage address -> a weak reference: the bytes go, the address is not used again. One for all instances: there is one card, and
    # the code under test keeps tensors on it from one use to the next (a table made once per device).
    _mine: dict[int, StorageWeakRef] = {}

    def __init__(self, free: int = 0) -> None:
        super().__init__()
        self.free = free
        self._patches: list[Any] = []

    def __enter__(self) -> "FakeCuda":
        from graft_core.components import attention
        from graft_core.components.quant import policy
        from graft_worker.models import offload

        runtime = SimpleNamespace(cudaHostRegister=lambda *_a: 0, cudaHostUnregister=lambda *_a: 0)
        fork = torch.random.fork_rng
        self._patches = [mock.patch.object(torch, "Generator", _Generator), mock.patch.object(torch.backends.cudnn, "is_acceptable", lambda _t: False),
                         mock.patch.object(torch.random, "fork_rng", lambda *_a, **_k: fork(devices=[])),
                         mock.patch.multiple(torch.cuda, Stream=_Nothing, Event=_Nothing, current_stream=_Nothing, cudart=lambda: runtime,
                                             stream=lambda _s: contextlib.nullcontext(), synchronize=lambda *_a: None,
                                             get_device_capability=lambda *_a: (0, 0)),  # no native kernels: the CPU's routes
                         *(mock.patch.dict(d, clear=True) for d in (offload._STAGER, attention._caps, policy._caps))]
        for p in self._patches:
            p.start()
        return super().__enter__()

    def __exit__(self, *exc: Any) -> None:
        super().__exit__(*exc)
        for p in reversed(self._patches):
            p.stop()

    def holds(self, t: torch.Tensor) -> bool:
        return not t.is_meta and t.untyped_storage()._cdata in self._mine

    def _take(self, out: Any) -> Any:
        for t in tensors_in(out):
            if not t.is_meta:
                s = t.untyped_storage()
                if s._cdata not in self._mine:
                    self._mine[s._cdata] = StorageWeakRef(s)
        if len(self._mine) > 100_000:
            for k in [k for k, r in self._mine.items() if r.expired()]:
                del self._mine[k]
        return out

    def __torch_function__(self, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        kwargs = dict(kwargs or {})
        if func == _DEVICE:
            return CARD if self.holds(args[0]) else func(*args)
        if func == _IS_CUDA:
            return self.holds(args[0])
        if func is torch.Tensor.cpu:
            return self._to(args[0], torch.device("cpu"), {})
        if func is torch.Tensor.cuda:
            return self._to(args[0], CARD, {})
        if func is torch.Tensor.type_as:
            return self._to(args[0], CARD if self.holds(args[1]) else torch.device("cpu"), {"dtype": args[1].dtype})
        if func is torch.Tensor.to:
            where, flags = kwargs.pop("device", None), ["copy", "non_blocking"]
            for a in args[1:]:
                if isinstance(a, bool):
                    kwargs[flags.pop()] = a
                elif isinstance(a, torch.dtype):
                    kwargs["dtype"] = a
                elif isinstance(a, (str, torch.device)):
                    where = a
                elif isinstance(a, torch.Tensor):
                    where, kwargs["dtype"] = (CARD if self.holds(a) else a.device), a.dtype
            return self._to(args[0], None if where is None else torch.device(where), kwargs)
        tensors = [t for t in tensors_in((args, kwargs)) if not t.is_meta]
        if func in _PACKED:
            tensors = [t for t in tensors if t.dtype != torch.int64]
        mine = [self.holds(t) for t in tensors]
        if func in _HOST_ONLY and any(mine):
            raise TypeError("can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.")
        if func not in _MIXES and any(mine) and any(not m and t.ndim for m, t in zip(mine, tensors)):
            raise RuntimeError("Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu! "
                               f"({getattr(func, '__name__', func)})")
        kwargs.pop("pin_memory", None)
        where = kwargs.get("device")
        if where is not None and torch.device(where).type != "meta":
            kwargs["device"] = "cpu"
            out = func(*args, **kwargs)
            return self._take(out) if torch.device(where).type == "cuda" else out
        out = func(*args, **kwargs)
        if func in _PACKERS:
            return (self._take(out[0]) if any(mine) else out[0], out[1])
        to_card = mine[0] if func in _MIXES and mine else any(mine)
        return self._take(out) if to_card and func != torch.Tensor.data.__set__ else out

    def _to(self, t: torch.Tensor, where: torch.device | None, kwargs: dict) -> torch.Tensor:
        here = self.holds(t)
        there = here if where is None else where.type == "cuda"
        if t.is_meta or (where is not None and where.type == "meta"):
            return t.to(device=t.device if where is None else where, **kwargs)
        if here != there:
            kwargs["copy"] = True
        out = t.to("cpu", **kwargs)
        return self._take(out) if there else out


def manager(card: FakeCuda) -> Any:
    """A model manager on the stand-in card (24 GB, `card.free` of them free)."""
    from graft_worker.models import ModelManager, SimulatedBackend, offload

    class Backend(SimulatedBackend):
        def free(self, _used: int) -> int:
            return card.free

        def to_device(self, module: Any) -> None:
            offload.to_device(torch, module, CARD)

        def to_host(self, module: Any) -> None:
            offload.to_host(torch, module)

    return ModelManager(torch, backend=Backend(24 << 30, CARD))
