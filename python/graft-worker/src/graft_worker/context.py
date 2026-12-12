"""The `Context` a node receives (interface: `graft.context.Context`). One per task."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable

import graft as lx

from graft_worker import _protocol as p
from graft_worker import noise, preview
from graft_worker.models import ModelManager

PROGRESS_MIN_INTERVAL = 0.030  # seconds (worker-protocol.md section 5)


class TaskContext:
    def __init__(self, *, task: p.Execute, send: Callable[[p.WorkerMsg], None], cancel: threading.Event, torch: Any,
                 device: Any, memory_mode: str, models: ModelManager, dirs: p.WorkerDirs, preview_enabled: bool) -> None:
        self.task_id = task.task
        self.node_path = task.node_path
        self.device = device
        self.memory_mode = memory_mode
        self.oom_retry = task.hints.oom_retry  # the host's one retry after an out-of-memory failure
        self.effect = lx.EffectInfo(approved=task.effect.approved, idempotency_key=task.effect.idempotency_key) if task.effect else None
        # The pickle files the user approved for this run (ExecHints.approved_models): sha256 digests and file names.
        self.approved_models = frozenset(task.hints.approved_models or ())
        self.models = models
        self.log = logging.getLogger("graft.node")
        self._task = task
        self._send = send
        self._cancel = cancel
        self._torch = torch
        self._dirs = dirs
        self._preview_on = preview_enabled and task.preview.enabled
        self._last_progress = float("-inf")
        self._last_preview = float("-inf")
        self._temp_seq = 0

    # -- progress, previews, cancel --

    def progress(self, step: int, total: int, activity: str = "sample", message: str | None = None) -> None:
        now = time.monotonic()
        if step < total and now - self._last_progress < PROGRESS_MIN_INTERVAL:
            return
        self._last_progress = now
        self._send(p.Progress(task=self.task_id, step=int(step), total=int(total), activity=activity, message=message))

    def preview(self, value: Any, *, arch: str | None = None) -> None:
        """Throttled to the host's `min_interval_ms`; a latent goes through the arch's linear map."""
        if not self._preview_on:
            return
        now = time.monotonic()
        if now - self._last_preview < self._task.preview.min_interval_ms / 1000.0:
            return
        self._last_preview = now
        side = self._task.preview.max_side
        if isinstance(value, lx.LatentValue):
            w, h, rgb = preview.latent_rgb(value.samples, arch or value.arch, side)
        elif isinstance(value, lx.ImageValue):
            w, h, rgb = preview.image_rgb(value.tensor, side)
        elif getattr(value, "ndim", 0) == 4 and value.shape[-1] in (1, 3, 4) and value.shape[1] > 4:
            w, h, rgb = preview.image_rgb(value, side)  # [B, H, W, C]
        else:
            w, h, rgb = preview.latent_rgb(value, arch, side)  # [B, C, h, w]
        self._send(p.Preview(task=self.task_id, step=0, width=w, height=h, rgb=rgb))

    def check_cancelled(self) -> None:
        if self._cancel.is_set():
            raise lx.Cancelled()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def step_callback(self, total: int, *, arch: str | None = None) -> Callable[..., None]:
        """For samplers: call `cb(step, x0)` after finishing step `step` (0-based). Reports progress
        (step + 1 of total), a throttled preview of `x0` when given, then checks for cancel."""

        def cb(step: int, x0: Any = None) -> None:
            self.progress(step + 1, total, "sample")
            if x0 is not None:
                self.preview(x0, arch=arch)
            self.check_cancelled()

        return cb

    # -- noise --

    def generator(self, seed: int) -> Any:
        return noise.generator(self._require_torch(), seed)

    def noise(self, seed: int, shape: tuple[int, ...], *, start_index: int = 0, dtype: Any = None) -> Any:
        return noise.noise(self._torch, seed, tuple(shape), start_index=start_index, dtype=dtype, device=self.device)

    def _require_torch(self) -> Any:
        if self._torch is None:
            raise lx.Dependency("this environment has no torch")
        return self._torch

    # -- files --

    def temp_path(self, suffix: str) -> Path:
        self._temp_seq += 1
        folder = Path(self._dirs.temp)
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"t{self.task_id}-{self._temp_seq}{suffix}"

    def sink(self) -> dict[str, Any] | None:
        s = self._task.sink
        if s is None:
            return None
        return {"manifest_json": s.manifest_json, "graph_json": s.graph_json, "output_dir": s.output_dir,
                "filename_prefix": s.filename_prefix}

    def emit_file(self, path: Path, mime: str, *, meta: dict[str, Any] | None = None) -> lx.FileValue:
        return lx.FileValue(path=Path(path), mime=mime, meta=meta or {})

    def resolve_model(self, ref: lx.ModelFileRef) -> Path:
        return ref.path
