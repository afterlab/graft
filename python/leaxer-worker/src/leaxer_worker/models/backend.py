"""Where models run. `TorchBackend` is the real device (CUDA when visible, else the CPU, in which case
there is no accelerator tier). `SimulatedBackend` is an accelerator that exists only as accounting: the
tier logic, LRU and memory modes run unchanged on a CPU-only machine (demos, evidence); it is never
selected by the worker itself."""

from __future__ import annotations

from typing import Any

from leaxer_worker import _protocol as p


class Backend:
    accelerated = False
    device: Any = "cpu"
    name = "cpu"

    def capacity(self) -> int | None:
        """Bytes models may use on the accelerator (after any budget), None without one."""
        return None

    def free(self, used_by_models: int) -> int | None:
        return None

    def to_device(self, module: Any) -> None: ...
    def to_host(self, module: Any) -> None: ...
    def release_cache(self) -> None: ...

    def mem_info(self, used_by_models: int) -> p.MemInfo | None:
        cap = self.capacity()
        return None if cap is None else p.MemInfo(total=cap, free=self.free(used_by_models) or 0, reserved=None)


def _move(module: Any, device: Any) -> None:
    if hasattr(module, "to"):
        module.to(device)


class TorchBackend(Backend):
    """`budget` emulates a smaller card: free memory is the budget minus what torch has allocated."""

    def __init__(self, torch: Any, device_index: int, budget: int | None) -> None:
        self._t = torch
        self._index = device_index
        self._budget = budget
        self.accelerated = bool(torch is not None and torch.cuda.is_available())
        if self.accelerated:
            self.device = torch.device("cuda", device_index)
            self.name = f"cuda:{device_index}"
        else:
            self.device = torch.device("cpu") if torch is not None else "cpu"

    def capacity(self) -> int | None:
        if not self.accelerated:
            return None
        total = self._t.cuda.get_device_properties(self._index).total_memory
        return min(total, self._budget) if self._budget else total

    def free(self, used_by_models: int) -> int | None:
        if not self.accelerated:
            return None
        real_free, _ = self._t.cuda.mem_get_info(self._index)
        if self._budget:
            return min(real_free, self._budget - self._t.cuda.memory_allocated(self._index))
        return real_free

    def to_device(self, module: Any) -> None:
        _move(module, self.device)

    def to_host(self, module: Any) -> None:
        _move(module, "cpu")

    def release_cache(self) -> None:
        if self.accelerated:
            self._t.cuda.empty_cache()

    def mem_info(self, used_by_models: int) -> p.MemInfo | None:
        if not self.accelerated:
            return None
        _, total = self._t.cuda.mem_get_info(self._index)
        return p.MemInfo(total=self.capacity() or total, free=self.free(used_by_models) or 0, reserved=self._t.cuda.memory_reserved(self._index))


class SimulatedBackend(Backend):
    """An accelerator of `capacity_bytes` that only counts: moves change tiers, not memory."""

    accelerated = True
    name = "simulated"

    def __init__(self, capacity_bytes: int, device: Any = "cpu") -> None:
        self._capacity = capacity_bytes
        self.device = device

    def capacity(self) -> int | None:
        return self._capacity

    def free(self, used_by_models: int) -> int | None:
        return self._capacity - used_by_models
