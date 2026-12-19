"""The interface a node sees. Implemented by the worker runtime (`graft_worker`); node code only
depends on this module."""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Protocol

if TYPE_CHECKING:
    import torch

    from graft.values import FileValue, ImageValue, LatentValue, ModelFileRef, ModelHandle


@dataclass(frozen=True)
class EffectInfo:
    """What the host tells a side-effect node (`Execute.effect`): whether the user approved running it, and the
    idempotency key it must use for anything it writes or sends, so a repeated run does the effect once."""

    approved: bool
    idempotency_key: str


class ModelEntry(Protocol):
    key: str
    label: str
    tier: str  # gpu | cpu | mmap
    bytes: int
    module: Any
    residency: str  # auto | keep_loaded | unload_after_use (graft.memory)


class ModelManager(Protocol):
    """LRU with pinning and offload tiers GPU → CPU → mmap."""

    def get(self, key: str, *, load: Callable[[], Any], bytes_hint: int | None = None, label: str = "",
            arch: str | None = None, offload: str | None = None, residency: str | None = None) -> ModelEntry:
        """`residency` (auto | keep_loaded | unload_after_use) is the loader's `residency` input; None keeps
        what the entry has."""
        ...

    def materialize(self, handle: "ModelHandle") -> ModelEntry:
        """The entry for a handle; the descriptor's `residency` (graft.with_residency) applies."""
        ...

    def use(self, *entries: ModelEntry, device: "torch.device | None" = None, workspace: int = 0) -> AbstractContextManager[None]:
        """Pin for the duration of a call: make room (offloading LRU unpinned entries), move to the
        device per the entry's memory mode, unpin on exit. `workspace` is the call's estimate of its
        activation memory in bytes (a VAE decode can compute one from the latent size): models not in
        the call leave the accelerator until it is free, and auto mode runs the call's models in
        sequential offload when models plus workspace do not fit."""
        ...

    def fits(self, workspace: int, *entries: ModelEntry) -> bool:
        """Whether `entries` plus `workspace` bytes fit the accelerator once every model not in use is
        moved off it (True without an accelerator). A node switches to a tiled path when it does not."""
        ...

    def offload(self, key: str, tier: str) -> None: ...
    def unload(self, key: str) -> None: ...
    def trim(self, target_free: int) -> None:
        """Offload least recently used unpinned accelerator entries until `target_free` bytes are free."""
        ...


class Context(Protocol):
    task_id: int
    node_path: str
    device: "torch.device"
    memory_mode: str  # auto | gpu | model_offload | sequential_offload
    oom_retry: bool  # the host's one retry after an out-of-memory failure (the model manager runs it in sequential offload)
    effect: EffectInfo | None  # set only for side-effect nodes
    log: logging.Logger
    models: ModelManager

    def progress(self, step: int, total: int, activity: str = "sample", message: str | None = None) -> None: ...
    def preview(self, value: "LatentValue | ImageValue | torch.Tensor", *, arch: str | None = None) -> None: ...
    def audio_chunk(self, port: str, pcm: "torch.Tensor", rate: int) -> None:
        """Stream a piece of audio ([S], [C, S] or [B, C, S] floats in -1..1, first batch item) of output 'port' to the host while the task runs."""
        ...

    def check_cancelled(self) -> None:
        """Raises `graft.Cancelled`. Call between sampler steps, tiles and model shards."""
        ...

    @property
    def cancelled(self) -> bool: ...

    def step_callback(self, total: int, *, arch: str | None) -> Callable[[int, "torch.Tensor"], None]:
        """Progress + throttled preview + cancel check, for samplers (step, x0 estimate)."""
        ...

    def generator(self, seed: int) -> "torch.Generator":
        """Always a CPU generator, so a seed gives the same composition on any GPU."""
        ...

    def noise(self, seed: int, shape: tuple[int, ...], *, start_index: int = 0, dtype: "torch.dtype | None" = None) -> "torch.Tensor":
        """CPU randn from one generator (float32, batch items drawn in order) moved to `device`.
        `start_index = i` first draws and discards i items' worth, so item i alone equals the i-th
        slice of the full batch."""
        ...

    def temp_path(self, suffix: str) -> Path: ...
    @property
    def cache_dir(self) -> Path:
        """A folder for small files a plugin keeps between runs."""
        ...

    def sink(self) -> dict[str, Any] | None:
        """Output nodes: manifest_json, graph_json, output_dir, filename_prefix, model_roots (the folders searched for models)."""
        ...

    def emit_file(self, path: Path, mime: str, *, meta: dict[str, Any] | None = None) -> "FileValue": ...
    def resolve_model(self, ref: "ModelFileRef") -> Path: ...
