"""Where models run. `TorchBackend` is the real device (CUDA when visible, else the CPU, in which case
there is no accelerator tier). `SimulatedBackend` is an accelerator that exists only as accounting: the
tier logic, LRU and memory modes run unchanged on a CPU-only machine (demos, evidence); it is never
selected by the worker itself."""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable
from typing import Any

import graft as g

from graft_worker import _protocol as p
from graft_worker.models import offload

log = logging.getLogger("graft.models")


def _fp16_accumulation(torch: Any) -> None:
    """Opt-in worker setting `GRAFT_FP16_ACCUMULATION=1`: fp16 matmuls accumulate in fp16 (faster on fp16-compute
    families; off by default; never used for training)."""
    if os.environ.get("GRAFT_FP16_ACCUMULATION", "0").strip().lower() not in ("1", "true", "on"):
        return
    if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        torch.backends.cuda.matmul.allow_fp16_accumulation = True
        log.info("fp16 accumulation on (GRAFT_FP16_ACCUMULATION)")
    else:
        log.warning("GRAFT_FP16_ACCUMULATION is set but this torch has no allow_fp16_accumulation: ignored")


class Backend:
    accelerated = False
    device: Any = "cpu"
    name = "cpu"
    check: Callable[[], None] = staticmethod(lambda: None)
    """Comes between the pieces of a move to the accelerator and may raise: the module is then as it was. Set while a `call` runs."""

    def capacity(self) -> int | None:
        """Bytes models may use on the accelerator (after any budget), None without one."""
        return None

    def free(self, used_by_models: int) -> int | None:
        return None

    def allocated(self) -> int:
        """Accelerator bytes this process has given out: its models and what the running call made beside them."""
        return 0

    def to_device(self, module: Any) -> None: ...
    def to_host(self, module: Any) -> None: ...
    def release_cache(self) -> None: ...

    def release_host_cache(self) -> None:
        """Hand cached pinned (page-locked) host blocks back to the system."""

    def pinned_host_bytes(self) -> int:
        """Host memory held pinned for accelerator transfers (group offloading's copies), cached blocks included."""
        return 0

    def mem_info(self, used_by_models: int) -> p.MemInfo | None:
        cap = self.capacity()
        return None if cap is None else p.MemInfo(total=cap, free=self.free(used_by_models) or 0, reserved=None)


def _move(module: Any, device: Any) -> None:
    """In inference mode when the module was loaded in it: its parameters cannot hold tensors made outside (`offload.Ref`)."""
    if not hasattr(module, "to"):
        return
    inference = contextlib.nullcontext()
    if hasattr(module, "parameters") and any(q.is_inference() for q in module.parameters()):
        import torch

        inference = torch.inference_mode()
    with inference:
        module.to(device)


def _per_tensor(module: Any) -> bool:
    """Whether a module can be moved tensor by tensor (`offload.to_device` / `to_host`): a torch module without
    parameters that move themselves (bitsandbytes' 4-bit weights carry a quantisation state `.to()` must move)."""
    return hasattr(module, "_parameters") and hasattr(module, "modules") and not any(hasattr(q, "quant_state") for q in module.parameters())


class TorchBackend(Backend):
    """`budget` emulates a smaller card: free memory is the budget minus what torch has allocated, and torch's
    allocator is capped at the budget (`set_per_process_memory_fraction`), so an allocation past it fails
    as it would on the smaller card. Whole-module moves read weight files directly and bind the file tensors again
    when a model leaves the accelerator unchanged (`offload.to_device` / `to_host`)."""

    def __init__(self, torch: Any, device_index: int, budget: int | None) -> None:
        self._t = torch
        self._index = device_index
        self._budget = budget
        self.accelerated = bool(torch is not None and torch.cuda.is_available())
        if self.accelerated:
            self.device = torch.device("cuda", device_index)
            self.name = f"cuda:{device_index}"
            if budget:
                total = torch.cuda.get_device_properties(device_index).total_memory
                torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total), device_index)
            _fp16_accumulation(torch)
        else:
            self.device = torch.device("cpu") if torch is not None else "cpu"

    def capacity(self) -> int | None:
        if not self.accelerated:
            return None
        total = self._t.cuda.get_device_properties(self._index).total_memory
        return min(total, self._budget) if self._budget else total

    def free(self, used_by_models: int) -> int | None:
        """The device's free memory (other processes' use counted) plus what torch's allocator caches unused
        (it hands that back before failing an allocation)."""
        if not self.accelerated:
            return None
        real_free, _ = self._t.cuda.mem_get_info(self._index)
        allocated = self._t.cuda.memory_allocated(self._index)
        free = real_free + self._t.cuda.memory_reserved(self._index) - allocated
        return min(free, self._budget - allocated) if self._budget else free

    def allocated(self) -> int:
        return int(self._t.cuda.memory_allocated(self._index)) if self.accelerated else 0

    def to_device(self, module: Any) -> None:
        if self.accelerated and _per_tensor(module):
            try:
                stats = offload.to_device(self._t, module, self.device, check=self.check)
            except g.Cancelled:
                self.release_cache()
                raise
            log.debug("to %s: %d MB read from files, %d MB copied", self.name, stats["file"] >> 20, stats["copied"] >> 20)
        else:
            _move(module, self.device)

    def to_host(self, module: Any) -> None:
        if self.accelerated and _per_tensor(module):
            stats = offload.to_host(self._t, module)
            log.debug("to the cpu: %d MB file tensors bound again, %d MB copied", stats["rebound"] >> 20, stats["copied"] >> 20)
        else:
            _move(module, "cpu")

    def release_cache(self) -> None:
        if self.accelerated:
            self._t.cuda.empty_cache()

    def release_host_cache(self) -> None:
        host_empty = getattr(getattr(self._t, "_C", None), "_host_emptyCache", None) if self.accelerated else None
        if host_empty is not None:
            host_empty()

    def pinned_host_bytes(self) -> int:
        if not self.accelerated or not hasattr(self._t.cuda, "host_memory_stats"):
            return 0
        try:
            stats = self._t.cuda.host_memory_stats()
        except RuntimeError:  # no host allocations yet on some builds
            stats = {}
        return int(stats.get("reserved_bytes.current") or stats.get("allocated_bytes.current") or 0) + offload.PINNED.used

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
