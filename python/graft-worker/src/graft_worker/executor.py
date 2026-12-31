"""Runs one node call: decode inputs, build the `Context`, call the entry on the executor thread under
`torch.inference_mode()`, encode outputs, report. Everything that can fail ends in exactly one of
`result`, `failed` or `cancelled`. A `call` runs a function without a node the same way and ends in `done`."""

from __future__ import annotations

import contextlib
import json
import logging
import re
import wave
import threading
import time
from functools import partial
from typing import Any, Callable, Iterator

import graft as g
import graft.folders
from graft.memory import is_out_of_memory

from graft_worker import _protocol as p
from graft_worker import errors, preview, values
from graft_worker.context import TaskContext
from graft_worker.live import LiveInputs
from graft_worker.models import ModelManager
from graft_worker.models.learned import call_size
from graft_worker.plugins import NodeEntry, PluginSet
from graft_worker.values import ValueStore

_VAR = re.compile(r"<(\w+)>")
_log = logging.getLogger(__name__)


def view_audio_ports(spec: dict[str, Any]) -> set[str]:
    """The output ports a node's view plays as sound (`stems` sources, an `audio_range` source)."""
    view = spec.get("view") or {}
    ports = set((view.get("stems") or {}).get("sources") or [])
    if (rng := view.get("audio_range")) and rng.get("source"):
        ports.add(rng["source"])
    return ports


def write_wav(path: Any, audio: g.AudioValue) -> Any:
    """16-bit PCM WAV of the first item of `audio` (a preview: the value itself stays as it is)."""
    x = audio.waveform.detach()
    x = x[0] if x.dim() == 3 else x[None] if x.dim() == 1 else x
    pcm = (x.float().clamp(-1.0, 1.0) * 32767.0).round().short().t().contiguous().cpu().numpy().tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(int(x.shape[0]))
        w.setsampwidth(2)
        w.setframerate(int(audio.sample_rate))
        w.writeframes(pcm)
    return path


def bind_type_vars(spec: dict[str, Any], inputs: dict[str, p.ValueDesc]) -> dict[str, str]:
    """Type variables fixed by the actual input types (`Model<A>` declared, `Model<sdxl>` received)."""
    names = {tp["name"] for tp in spec["type_params"]}
    binds: dict[str, str] = {}
    for port in spec["inputs"]:
        desc = inputs.get(port["name"])
        if desc is None:
            continue
        if port["ty"] in names:  # a whole-type variable: the port is exactly T
            binds[port["ty"]] = desc.ty
            continue
        declared, received = values.split_type(port["ty"])[1], values.split_type(desc.ty)[1]
        if declared in names and received:
            binds[declared] = received
    return binds


_SCALARS: dict[str, tuple[type, ...]] = {"Int": (int,), "Float": (int, float), "String": (str,), "Bool": (bool,)}


def check_scalar(name: str, ty: str, value: Any) -> Any:
    """A scalar port gets a value of its type (an Int is accepted for a Float and widened)."""
    allowed = _SCALARS.get(ty)
    if allowed is None or value is None:
        return value
    ok = isinstance(value, allowed) and (ty == "Bool" or not isinstance(value, bool) or ty == "Bool")
    if not ok:
        raise g.UserError(f"input {name} expects {ty}, got {type(value).__name__} {value!r}"[:200])
    return float(value) if ty == "Float" else value


def current_choice(port: dict[str, Any], value: Any) -> Any:
    """A choice by the name it had before (a link can still bring one) is the one it is called now."""
    constraints = port.get("constraints") or {}
    old = constraints.get("choice_aliases")
    if not old:
        return value
    if isinstance(value, list):
        return [current_choice(port, v) for v in value]
    known = isinstance(value, str) and value not in constraints.get("choices", ())
    return old.get(value, value) if known else value


def is_given(output: dict[str, Any], inputs: list[dict[str, Any]], kwargs: dict[str, Any]) -> bool:
    """Whether the node gives this output with these settings (`g.Out(when=...)`). A value the input does not offer hides nothing."""
    for name, values in (output.get("when") or {}).items():
        port = next((i for i in inputs if i["name"] == name), {})
        if kwargs.get(name) in (port.get("constraints") or {}).get("choices", ()) and kwargs[name] not in values:
            return False
    return True


def _variadic(name: str, inputs: dict[str, Any]) -> list[str]:
    """The keys of a variadic port's instances (`name.0`, `name.1`, ...) in index order."""
    found = [(int(k[len(name) + 1:]), k) for k in inputs if k.startswith(name + ".") and k[len(name) + 1:].isdigit()]
    return [k for _, k in sorted(found)]


def resolve_type(ty: str, binds: dict[str, str], value: Any) -> str:
    if ty in binds:
        return binds[ty]
    arch = getattr(value, "arch", None)
    return _VAR.sub(lambda m: f"<{binds.get(m.group(1)) or arch or m.group(1)}>", ty)


class Executor:
    def __init__(self, *, worker_id: str, send: Callable[[p.WorkerMsg], None], plugins: PluginSet, store: ValueStore,
                 models: ModelManager, settings: p.WorkerSettings, dirs: p.WorkerDirs, torch: Any) -> None:
        self.worker_id = worker_id
        self._send = send
        self._plugins = plugins
        self._store = store
        self._models = models
        self._settings = settings
        self._dirs = dirs
        self._torch = torch

    def device(self, index: int | None) -> Any:
        t = self._torch
        if t is not None and t.cuda.is_available():
            return t.device("cuda", self._settings.device_index if index is None else index)
        return t.device("cpu") if t is not None else "cpu"

    @contextlib.contextmanager
    def _reported(self, task: int, device_index: int | None) -> Iterator[None]:
        """What goes wrong inside ends the task with `cancelled` or `failed`. Never raises."""
        try:
            yield
        except g.Cancelled:
            self._send(p.WorkerCancelled(task=task))
        except BaseException as e:  # noqa: BLE001 - the loop must survive any node failure
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            self._send(p.WorkerFailed(task=task, error=errors.error_info(e, device=self.device(device_index))))

    def run(self, msg: p.Execute, cancel: threading.Event, live: LiveInputs | None = None) -> None:
        """Report one task to the end. Never raises. `live`: where the reader thread puts what changes meanwhile."""
        started = time.monotonic()
        live = live or LiveInputs()
        with self._reported(msg.task, msg.hints.device_index):
            node = self._plugins.by_entry.get(msg.entry)
            if node is None:
                if (why := self._plugins.failed.get(msg.node_type.partition("@")[0])) is not None:
                    self._send(p.WorkerFailed(task=msg.task, error=why))
                    return
                raise g.Unsupported(f"this worker does not serve {msg.node_type} (entry {msg.entry})")
            if cancel.is_set():
                self._send(p.WorkerCancelled(task=msg.task))
                return
            self._send(p.WorkerStarted(task=msg.task))
            graft.folders.provide(msg.model_roots)
            kwargs = self._inputs(node, msg)
            steered = {port["name"]: port for port in node.spec["inputs"] if port.get("live")}
            live.begin({name: kwargs[name] for name in steered}, {name: partial(self._read, port) for name, port in steered.items()})
            preview.configure(self._preview_method(msg))
            ctx = self._context(msg, cancel, live)
            outputs = self._guarded(ctx, node.node_type, call_size(node.node_type, node.spec["inputs"], kwargs), lambda: node.fn(ctx, **kwargs))
            first = self._store.next_id()
            try:
                described = self._encode(node, msg, kwargs, outputs, ctx.log)
                self._view_previews(node, ctx, outputs, described)
                self._send(p.WorkerResult(task=msg.task, outputs=described, stats=self._stats(msg, started, described)))
            except BaseException:
                self._store.release(range(first, self._store.next_id()))  # the host never hears of these
                raise

    def call(self, msg: p.Call, cancel: threading.Event) -> None:
        """Run a function no node is behind and report it to the end. Never raises. The models it uses count as the assistant's."""
        started = time.monotonic()
        with self._reported(msg.task, None):
            if (why := self._plugins.failed.get(msg.plugin)) is not None:
                self._send(p.WorkerFailed(task=msg.task, error=why))
                return
            if cancel.is_set():
                self._send(p.WorkerCancelled(task=msg.task))
                return
            self._send(p.WorkerStarted(task=msg.task))
            graft.folders.provide(msg.model_roots)
            task = p.Execute(task=msg.task, job=f"call-{msg.task}", node_path="", node_type=f"{msg.plugin}@0/{msg.entry}", entry=msg.entry, inputs={},
                             want=[], preview=p.PreviewSpec(enabled=False, max_side=0, min_interval_ms=0), model_roots=msg.model_roots)
            ctx = self._context(task, cancel)
            self._models.assistant, self._models.backend.check = True, ctx.check_cancelled
            try:
                result = self._guarded(ctx, msg.entry, (msg.entry,), lambda: self._plugins.function(msg.plugin, msg.entry)(ctx, **msg.params))
            finally:
                self._models.assistant = False
                del self._models.backend.check
            self._send(p.WorkerDone(task=msg.task, result=json.loads(json.dumps(result)), stats=self._stats(task, started, {})))

    def _read(self, port: dict[str, Any], desc: p.ValueDesc) -> Any:
        return current_choice(port, check_scalar(port["name"], port["ty"], values.decode(desc, self._store)))

    def _inputs(self, node: NodeEntry, msg: p.Execute) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}

        def read(port: dict[str, Any], key: str) -> Any:
            return self._read(port, msg.inputs[key])

        for port in node.spec["inputs"]:
            name = port["name"]
            if port.get("variadic") and (items := _variadic(name, msg.inputs)):
                # The engine sends variadic instances as `name.0`, `name.1`, ...: the node gets one list in index order.
                kwargs[name] = [read(port, k) for k in items]
            elif name in msg.inputs:
                kwargs[name] = read(port, name)
            elif "default" in port:
                default = port["default"]
                kwargs[name] = default["value"] if port["ty"] == "Seed" and isinstance(default, dict) else default
            elif port.get("optional"):
                kwargs[name] = None
            else:
                raise g.UserError(f"input {name} of {msg.node_path} is not connected and has no default")
        return kwargs

    def _preview_method(self, msg: p.Execute) -> str:
        return msg.preview.method or self._settings.preview_method

    def _context(self, msg: p.Execute, cancel: threading.Event, live: LiveInputs | None = None) -> TaskContext:
        mode = msg.hints.memory_mode or self._settings.memory_mode
        return TaskContext(task=msg, send=self._send, cancel=cancel, torch=self._torch,
                           device=self.device(msg.hints.device_index), memory_mode=mode, models=self._models, dirs=self._dirs,
                           preview_enabled=self._preview_method(msg) != "none", live=live)

    def _guarded(self, ctx: TaskContext, name: str, size: tuple[Any, ...], run: Callable[[], Any]) -> Any:
        t = self._torch
        guard = t.inference_mode() if t is not None else contextlib.nullcontext()
        if t is not None and ctx.device.type == "cuda":
            # A CPU node can be the first task of a GPU worker: the peak reset needs a CUDA context first.
            t.cuda.init()
            t.cuda.reset_peak_memory_stats(ctx.device)
        self._models.begin_call(size)
        self._models.begin_task(ctx.memory_mode, escalate=ctx.oom_retry)
        try:
            with guard:
                try:
                    return run()
                except Exception as e:
                    if not (ctx.oom_retry and self._models.gives_more and is_out_of_memory(e)):
                        raise
                    ctx.check_cancelled()
                # The host's retry ran out too and its models can still give up room: one last try. Out here the failed one's tensors are gone.
                _log.warning("%s: out of memory again, one last try with every block of the model streamed", name)
                self._models.begin_task(ctx.memory_mode, escalate=True)
                return run()
        finally:
            ctx.flush()
            self._models.end_task()

    def _encode(self, node: NodeEntry, msg: p.Execute, kwargs: dict[str, Any], outputs: Any, log: logging.Logger) -> dict[str, p.ValueDesc]:
        """The outputs the host asked for. It asks for all of them when a link brings the setting they depend on: those that the value
        keeps away are left out, and the host tells whoever reads one."""
        if not isinstance(outputs, dict):
            raise TypeError(f"{node.node_type} returned {type(outputs).__name__}, expected a dict keyed by output port")
        binds = bind_type_vars(node.spec, msg.inputs)
        declared = {o["name"]: o["ty"] for o in node.spec["outputs"]}
        absent = {o["name"] for o in node.spec["outputs"] if not is_given(o, node.spec["inputs"], kwargs)}
        described: dict[str, p.ValueDesc] = {}
        for name in msg.want:
            if name not in declared:
                raise g.UserError(f"{node.node_type} has no output {name}")
            if name in absent:
                continue
            if name not in outputs:
                raise TypeError(f"{node.node_type} did not return its output {name}")
            value = outputs[name]
            ty = resolve_type(declared[name], binds, value)
            try:
                why = values.image_problem(value, ty)
            except TypeError as e:
                raise TypeError(f"{node.node_type} returned an output {name!r} that is no Image: {e}") from None
            if why:
                log.warning("%s: its output %r is not quite an Image: %s. Other nodes may drop or refuse it", node.node_type, name, why)
            described[name] = values.encode(value, ty, self.worker_id, self._store)
        return described

    def _view_previews(self, node: NodeEntry, ctx: TaskContext, outputs: dict[str, Any], described: dict[str, p.ValueDesc]) -> None:
        """A view that plays Audio outputs (stems lanes, an audio range) gets a temp WAV of each sound,
        named in its meta; the engine records it as the port's preview output. The ports stay Audio."""
        for name in sorted(view_audio_ports(node.spec) & described.keys()):
            value, meta = outputs.get(name), described[name].meta
            if not isinstance(value, g.AudioValue) or not isinstance(meta, p.ValueMetaAudio):
                continue
            try:
                meta.preview = str(write_wav(ctx.temp_path(f"-{name}.wav"), value))
            except Exception as e:  # noqa: BLE001 - a preview never fails the node
                _log.warning("no preview of %s.%s: %s", node.node_type, name, e)

    def _stats(self, msg: p.Execute, started: float, outputs: dict[str, p.ValueDesc]) -> p.TaskStats:
        peak = None
        t = self._torch
        if t is not None and t.cuda.is_available() and t.cuda.is_initialized():
            peak = int(t.cuda.max_memory_allocated(self.device(msg.hints.device_index)))
        return p.TaskStats(ms=int((time.monotonic() - started) * 1000), peak_vram_bytes=peak,
                           memory_mode=msg.hints.memory_mode or self._settings.memory_mode,
                           sizes=self._store.sizes(i for d in [*outputs.values(), *msg.inputs.values()] for i in values.resident_ids(d, self.worker_id)))
