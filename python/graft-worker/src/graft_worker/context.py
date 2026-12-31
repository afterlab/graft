"""The `Context` a node receives (interface: `graft.context.Context`). One per task."""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import graft as g

from graft_worker import _protocol as p
from graft_worker import noise, preview
from graft_worker.models import ModelManager

PROGRESS_MIN_INTERVAL = 0.030  # seconds (worker-protocol.md section 5)
TEXT_MIN_INTERVAL = 1 / 30
STREAM_SIDE = 512  # the longer side of a streamed picture, as the host is told it


def plugin_cache(cache: Path, plugin: str) -> Path:
    """`<cache>/plugins/<plugin>`. The alphas gave every plugin `<cache>` itself. Whose a file there is cannot be told, so a plugin
    starts with a copy of them all; Graft's packs kept only the list of written files there (`graft_core.image.save`)."""
    folder = cache / "plugins" / plugin
    if folder.is_dir():
        return folder
    folder.parent.mkdir(parents=True, exist_ok=True)
    old = [] if plugin.startswith("graft.") else [p for p in cache.iterdir() if p.name not in ("plugins", "written-files.txt")]
    if not old:
        folder.mkdir(exist_ok=True)
        return folder
    fresh = Path(tempfile.mkdtemp(prefix=f".{plugin}-", dir=folder.parent))
    try:
        for p in old:
            shutil.copytree(p, fresh / p.name) if p.is_dir() else shutil.copy2(p, fresh / p.name)
        fresh.rename(folder)
    except OSError as e:
        shutil.rmtree(fresh, ignore_errors=True)
        if not folder.is_dir():  # else another task was faster
            logging.getLogger("graft.node").warning("the cache files of %s from before 0.1.0 were not copied: %s", plugin, e)
            folder.mkdir(exist_ok=True)
    return folder


class TaskContext:
    def __init__(self, *, task: p.Execute, send: Callable[[p.WorkerMsg], None], cancel: threading.Event, torch: Any,
                 device: Any, memory_mode: str, models: ModelManager, dirs: p.WorkerDirs, preview_enabled: bool) -> None:
        self.task_id = task.task
        self.node_path = task.node_path
        self.device = device
        self.memory_mode = memory_mode
        self.oom_retry = task.hints.oom_retry  # the host's one retry after an out-of-memory failure
        self.effect = g.EffectInfo(approved=task.effect.approved, idempotency_key=task.effect.idempotency_key) if task.effect else None
        self.models = models
        self.log = logging.getLogger("graft.node")
        self._task = task
        self._send = send
        self._cancel = cancel
        self._torch = torch
        self._dirs = dirs
        self._preview_on = preview_enabled and task.preview.enabled
        self._last_progress = float("-inf")
        self._share_done = 1.0  # how far the sampler is (0..1), for previews of unfinished steps; unknown counts as finished
        self._last_preview = float("-inf")
        self._last_text = float("-inf")
        self._text: list[tuple[str, str]] = []  # (port, text) that has not been sent yet
        self._picture: dict[str, p.ImageChunk] = {}  # the newest picture of a port that has not been sent yet
        self._pictures: dict[str, int] = {}  # how many each port has streamed
        self._temp_seq = 0

    # -- progress, previews, cancel --

    def progress(self, step: int, total: int, activity: str = "sample", message: str | None = None) -> None:
        if activity == "sample" and total > 0:
            self._share_done = min(1.0, max(0.0, step / total))
        now = time.monotonic()
        if step < total and now - self._last_progress < PROGRESS_MIN_INTERVAL:
            return
        self._last_progress = now
        self._send(p.Progress(task=self.task_id, step=int(step), total=int(total), activity=activity, message=message))

    def loading(self, on: bool) -> None:
        """What the model manager says while it reads a model or moves it to the card (`ModelManager.reporting`). Afterwards the
        activity is empty again."""
        self._send(p.Progress(task=self.task_id, step=0, total=0, activity="load" if on else "", message=None))

    def preview(self, value: Any, *, arch: str | None = None) -> None:
        """Throttled to the host's `min_interval_ms`; a latent goes through the arch's linear map."""
        if not self._preview_on:
            return
        now = time.monotonic()
        if now - self._last_preview < self._task.preview.min_interval_ms / 1000.0:
            return
        self._last_preview = now
        side = self._task.preview.max_side
        if isinstance(value, g.LatentValue):
            w, h, rgb = preview.latent_rgb(value.samples, arch or value.arch, side, self._share_done)
        elif isinstance(value, g.ImageValue):
            w, h, rgb = preview.image_rgb(value.tensor, side)
        elif getattr(value, "ndim", 0) == 4 and value.shape[-1] in (1, 3, 4) and value.shape[1] > 4:
            w, h, rgb = preview.image_rgb(value, side)  # [B, H, W, C]
        else:
            w, h, rgb = preview.latent_rgb(value, arch, side, self._share_done)  # [B, C, h, w]
        self._send(p.Preview(task=self.task_id, step=0, width=w, height=h, rgb=rgb))

    def audio_chunk(self, port: str, pcm: Any, rate: int) -> None:
        """Send a piece of audio ([S], [C, S] or [B, C, S], floats; the first batch item) as interleaved f32 little-endian."""
        t = self._require_torch()
        x = pcm.detach().to("cpu", t.float32)
        x = x.reshape(1, 1, -1) if x.ndim == 1 else x.unsqueeze(0) if x.ndim == 2 else x
        if x.ndim != 3:
            raise g.UserError(f"audio_chunk takes [S], [C, S] or [B, C, S], got {tuple(pcm.shape)}")
        x = x[0].clamp(-1.0, 1.0)  # [C, S]
        data = x.t().contiguous().numpy().astype("<f4", copy=False).tobytes()
        self._send(p.AudioChunk(task=self.task_id, port=port, sample_rate=int(rate), channels=int(x.shape[0]), pcm=data))

    def stream(self, port: str, part: str | g.AudioValue | g.ImageValue) -> None:
        """Text and pictures wait for at most `TEXT_MIN_INTERVAL`, so that text is sent with what came meanwhile and only the newest picture is
        sent; the end of the task sends the rest. Sound is sent at once."""
        if isinstance(part, g.AudioValue):
            self.audio_chunk(port, part.waveform, part.sample_rate)
            return
        if isinstance(part, g.ImageValue):
            before = self._pictures.get(port, 0)
            self._pictures[port] = count = before + int(part.tensor.shape[0])
            if count > before:
                width, height, rgb = preview.image_rgb(part.tensor[-1:], STREAM_SIDE)
                self._picture[port] = p.ImageChunk(task=self.task_id, port=port, index=count - 1, width=width, height=height, rgb=rgb)
        elif isinstance(part, str):
            if self._text and self._text[-1][0] == port:
                part = self._text.pop()[1] + part
            if part:
                self._text.append((port, part))
        else:
            raise g.Unsupported(f"stream takes text, an AudioValue or an ImageValue, got {type(part).__name__}")
        self._flush_due()

    def _flush_due(self) -> None:
        if (self._text or self._picture) and time.monotonic() - self._last_text >= TEXT_MIN_INTERVAL:
            self.flush()

    def flush(self) -> None:
        """Send the text and the pictures that wait."""
        self._last_text = time.monotonic()
        waiting, self._text = self._text, []
        for port, text in waiting:
            self._send(p.TextChunk(task=self.task_id, port=port, text=text))
        pictures, self._picture = self._picture, {}
        for chunk in pictures.values():
            self._send(chunk)

    def check_cancelled(self) -> None:
        self._flush_due()
        if self._cancel.is_set():
            raise g.Cancelled()

    @property
    def cancelled(self) -> bool:
        self._flush_due()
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
            raise g.Dependency("this environment has no torch")
        return self._torch

    # -- files --

    def temp_path(self, suffix: str) -> Path:
        self._temp_seq += 1
        folder = Path(self._dirs.temp) / self._task.job  # the job's preview folder, removed with the session
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"t{self.task_id}-{self._temp_seq}{suffix}"

    @property
    def outputs_dir(self) -> Path:
        """The output folder of the run (any node; output nodes also get it through `sink()`), e.g. for a chunk job folder."""
        return Path(self._task.outputs_dir or self._dirs.outputs)

    @property
    def cache_dir(self) -> Path:
        """A folder of the plugin's own for small files it keeps between runs."""
        plugin = self._task.node_type.split("@", 1)[0]
        return plugin_cache(Path(self._dirs.cache), plugin)

    def sink(self) -> g.Sink | None:
        s = self._task.sink
        if s is None:
            return None
        return g.Sink(output_dir=s.output_dir, filename_prefix=s.filename_prefix, manifest_json=s.manifest_json,
                      graph_json=s.graph_json, model_roots=tuple(s.model_roots))

    def emit_file(self, path: Path, mime: str, *, meta: dict[str, Any] | None = None) -> g.FileValue:
        return g.FileValue(path=Path(path), mime=mime, meta=meta or {})

    def resolve_model(self, ref: g.ModelFileRef) -> Path:
        return ref.path
