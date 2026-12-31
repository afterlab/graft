"""The worker main loop. Two threads: a reader thread decodes host frames and answers what must not wait
for a running node (ping, cancel, live values, shutdown, EOF); the main thread is the executor and handles the rest
in order. Sequence: hello (unprompted) → init → ready | init_failed → execute* ...; the worker exits when
stdin reaches EOF (orphan safety)."""

from __future__ import annotations

import dataclasses
import gc
import os
import queue
import sys
import threading
import time
from typing import Any, BinaryIO

from graft_worker import _protocol as p
from graft_worker import errors, logs, ram, system
from graft_worker.executor import Executor
from graft_worker.io import MAX_FRAME, FrameReader, FrameTooLarge, FrameWriter
from graft_worker.live import FEATURE, LiveInputs
from graft_worker.models import ModelManager
from graft_worker.plugins import PluginSet
from graft_worker.transfer import Transfers, available_modes
from graft_worker.values import ValueStore

_EOF = object()
EOF_GRACE_SECONDS = 2.0
COLLECT_SECONDS = 10.0  # least time between two garbage collections after releases (one takes tens of milliseconds)
_COLLECT = object()


def _note(text: str) -> None:
    print(f"graft_worker: {text}", file=sys.stderr, flush=True)


class Worker:
    def __init__(self, reader: FrameReader, writer: FrameWriter) -> None:
        self._reader = reader
        self._writer = writer
        self._queue: queue.Queue[Any] = queue.Queue()
        self._events: dict[int, threading.Event] = {}  # task -> cancel flag (created when the execute arrives)
        self._live: dict[int, LiveInputs] = {}  # task -> what changes while it runs (beside its cancel flag)
        self._events_lock = threading.Lock()
        self._current: int | None = None
        self._shutdown = threading.Event()
        self._exited = threading.Event()
        self._torch: Any = None
        self._store = ValueStore()
        self._executor: Executor | None = None
        self._models: ModelManager | None = None
        self._transfers: Transfers | None = None
        self._collected = 0.0

    # -- writing --

    def send(self, msg: p.WorkerMsg) -> None:
        try:
            self._writer.send(msg)
        except BrokenPipeError:
            os._exit(0)  # the host is gone
        except p.ProtocolError as e:  # an oversized frame must fail the task, not the worker
            _note(f"dropped a frame: {e}")
            raise

    # -- entry --

    def serve(self) -> int:
        _note("starting")
        self._torch = system.torch_module()
        self.send(p.Hello(protocol=p.PROTOCOL, version=p.PROTOCOL_VERSION, worker_kind="python", sdk_version=system.sdk_version(),
                          pid=os.getpid(), runtime=system.runtime(self._torch), devices=system.devices(self._torch),
                          transfer=available_modes(), max_frame=MAX_FRAME, features=[FEATURE]))
        threading.Thread(target=self._read_loop, name="graft-reader", daemon=True).start()
        try:
            while True:
                msg = self._queue.get()
                if msg is _EOF:
                    break
                if msg is _COLLECT:
                    self._collect()
                    continue
                self._handle(msg)
                if self._shutdown.is_set():
                    break
        finally:
            self._exited.set()
            if self._transfers is not None:
                self._transfers.close()
        if self._shutdown.is_set():
            self.send(p.WorkerBye())
        return 0

    # -- reader thread --

    def _read_loop(self) -> None:
        while True:
            try:
                msg = self._reader.read()
            except FrameTooLarge as e:  # the oversized payload was not consumed: the stream is lost
                _note(f"{e}; closing")
                msg = None
            except p.ProtocolError as e:
                self._reject(e)
                continue
            except Exception as e:  # noqa: BLE001 - a broken stream is the end of the conversation
                _note(f"stdin failed: {e}")
                msg = None
            if msg is None:
                self._on_eof()
                return
            if isinstance(msg, p.HostPing):
                self.send(p.WorkerPong(nonce=msg.nonce, busy=self._current))
            elif isinstance(msg, p.HostCancel):
                self._cancel(msg.task)
            elif isinstance(msg, p.Live):
                with self._events_lock:
                    live = self._live.get(msg.task)
                if live is not None:  # else the task has just ended
                    live.put(msg)
            elif isinstance(msg, p.HostRelease):
                # The host lets a value go only when no task it sent still reads it, so the memory need not wait for the
                # node that is running: the next one may need it.
                if self._store.release(msg.values):
                    ram.give_back()
                    self._queue.put(_COLLECT)
            elif isinstance(msg, p.HostShutdown):
                self._shutdown.set()
                self._cancel_all()
                self._queue.put(_EOF)
            else:
                if isinstance(msg, (p.Execute, p.Call)):
                    with self._events_lock:
                        self._events[msg.task] = threading.Event()
                        self._live[msg.task] = LiveInputs()
                self._queue.put(msg)

    def _reject(self, exc: p.ProtocolError) -> None:
        """A frame that does not decode is consumed whole. If it was a request the host waits on, answer
        it with an error; otherwise leave a line in the log. Never fatal."""
        _note(f"ignoring a frame that does not decode: {exc}")
        raw = getattr(exc, "raw", None)
        if not isinstance(raw, dict):
            return
        info = p.ErrorInfo(kind="protocol", message=str(exc)[:300], detail=None, hint="Host and worker disagree on the protocol.")
        if raw.get("type") in ("execute", "call") and isinstance(raw.get("task"), int):
            self.send(p.WorkerFailed(task=raw["task"], error=info))
        elif isinstance(raw.get("req"), int):
            self.send(p.WorkerReqError(req=raw["req"], error=info))

    def _on_eof(self) -> None:
        self._cancel_all()
        self._queue.put(_EOF)
        if not self._exited.wait(EOF_GRACE_SECONDS):
            _note("stdin closed while a node would not stop; exiting")
            os._exit(0)

    def _cancel(self, task: int) -> None:
        with self._events_lock:
            event = self._events.get(task)
        if event is not None:
            event.set()

    def _cancel_all(self) -> None:
        with self._events_lock:
            for e in self._events.values():
                e.set()

    # -- executor thread --

    def _collect(self) -> None:
        """Released values that referred to themselves go with a garbage collection, between two tasks."""
        if time.monotonic() - self._collected >= COLLECT_SECONDS:
            gc.collect()
            ram.give_back()
            self._collected = time.monotonic()

    def _handle(self, msg: p.HostMsg) -> None:
        if isinstance(msg, p.Init):
            self._init(msg)
        elif isinstance(msg, (p.Execute, p.Call)):
            self._execute(msg)
        elif isinstance(msg, p.HostModelCmd):
            self._model_cmd(msg)
        elif isinstance(msg, p.HostQuery):
            self._query(msg)
        elif isinstance(msg, (p.HostExport, p.HostImport)):
            self._transfer(msg)
        elif isinstance(msg, p.Chunk):
            self._chunk(msg)
        elif isinstance(msg, p.HostTransferDone) and self._transfers is not None:
            self._transfers.transfer_done(msg)

    def _transfer(self, msg: p.HostExport | p.HostImport) -> None:
        if self._transfers is None:
            return self._req_error(msg.req, "protocol", f"{p.message_type(msg)} before init")
        try:
            if isinstance(msg, p.HostExport):
                self._transfers.export(msg)
            else:
                self._transfers.import_(msg)
        except Exception as e:  # noqa: BLE001 - a failed transfer answers its request; the worker carries on
            self.send(p.WorkerReqError(req=msg.req, error=errors.error_info(e)))

    def _chunk(self, msg: p.Chunk) -> None:
        try:
            if self._transfers is None:
                raise RuntimeError("chunk before init")
            self._transfers.chunk(msg)
        except Exception as e:  # noqa: BLE001 - the import that follows reports the missing stream
            _note(f"dropped chunk stream {msg.stream}: {e}")

    def _init(self, msg: p.Init) -> None:
        if self._executor is not None:
            self.send(p.WorkerInitFailed(error=p.ErrorInfo(kind="protocol", message="init sent twice", detail=None, hint=None)))
            return
        logs.install(self.send, lambda: self._current, msg.log_level)
        plugins = PluginSet()
        plugins.load_all(msg.plugins, _note)
        if (error := plugins.init_error()) is not None:
            self.send(p.WorkerInitFailed(error=error))
            return
        if self._torch is not None and msg.settings.deterministic:
            self._torch.use_deterministic_algorithms(True, warn_only=True)
        self._transfers = Transfers(send=self.send, store=self._store, torch=self._torch, shm_prefix=msg.shm_prefix,
                                    worker_id=msg.worker_id, temp_dir=msg.dirs.temp)
        self._store.worker_id = msg.worker_id
        self._models = ModelManager(self._torch, msg.settings.device_index, vram_budget_bytes=msg.settings.vram_budget_bytes,
                                    ram_budget_bytes=msg.settings.ram_budget_bytes, ram_keep_free_bytes=msg.settings.ram_keep_free_bytes)
        self._models.on_change = self._report_models
        self._executor = Executor(worker_id=msg.worker_id, send=self.send, plugins=plugins, store=self._store,
                                  models=self._models, settings=msg.settings, dirs=msg.dirs, torch=self._torch)
        failed = [p.PluginFailure(plugin=name, error=error) for name, error in plugins.failed.items()]
        self.send(p.Ready(nodes=plugins.node_types(), warnings=plugins.warnings, failed=failed))

    def _execute(self, msg: p.Execute | p.Call) -> None:
        with self._events_lock:
            event = self._events.get(msg.task) or threading.Event()
            live = self._live.get(msg.task) or LiveInputs()
        try:
            if self._executor is None:
                self.send(p.WorkerFailed(task=msg.task, error=p.ErrorInfo(kind="protocol", message=f"{p.message_type(msg)} before init", detail=None, hint=None)))
            elif self._shutdown.is_set():
                self.send(p.WorkerCancelled(task=msg.task))
            else:
                self._current = msg.task
                if isinstance(msg, p.Call):
                    self._executor.call(msg, event)
                else:
                    self._executor.run(msg, event, live)
        finally:
            self._current = None
            with self._events_lock:
                self._events.pop(msg.task, None)
                self._live.pop(msg.task, None)
        ram.after_task()
        self._report_models()

    def _report_models(self, reply_to: int | None = None) -> None:
        if self._models is not None:
            self.send(dataclasses.replace(self._models.state(), reply_to=reply_to))

    def _model_cmd(self, msg: p.HostModelCmd) -> None:
        m, cmd = self._models, msg.cmd
        if m is None:
            return self._req_error(msg.req, "protocol", "model command before init")
        if isinstance(cmd, p.ModelCmdUnload):
            m.unload(cmd.key)
        elif isinstance(cmd, p.ModelCmdUnloadAll):
            m.unload_all()
        elif isinstance(cmd, p.ModelCmdOffload):
            m.offload(cmd.key, cmd.tier)
        elif isinstance(cmd, p.ModelCmdTrimVram):
            m.trim(cmd.target_free)
        elif isinstance(cmd, p.ModelCmdFreeVram):
            m.free_vram(cmd.mode, cmd.target_free)
        elif isinstance(cmd, p.ModelCmdYieldCard):
            m.yield_card(cmd.keep_ram)
        else:  # prefetch loads weights: do it beside the running task, not in the executor's queue
            threading.Thread(target=self._prefetch, args=(msg,), name="graft-prefetch", daemon=True).start()
            return
        gc.collect()
        self._report_models(reply_to=msg.req)

    def _prefetch(self, msg: p.HostModelCmd) -> None:
        try:
            self._models.prefetch(dict(msg.cmd.descriptor), msg.cmd.tier)  # type: ignore[union-attr]
            self._report_models(reply_to=msg.req)
        except Exception as e:  # noqa: BLE001 - the host gets the failure, the worker carries on
            self.send(p.WorkerReqError(req=msg.req, error=errors.error_info(e)))

    def _query(self, msg: p.HostQuery) -> None:
        if msg.what in ("model_state", "memory") and self._models is not None:
            self._report_models(reply_to=msg.req)
        else:
            self._req_error(msg.req, "unsupported", f"query {msg.what} has no reply in protocol 1.0")

    def _req_error(self, req: int, kind: str, message: str) -> None:
        self.send(p.WorkerReqError(req=req, error=p.ErrorInfo(kind=kind, message=message, detail=None, hint=None)))


def run(stdin: BinaryIO, out: BinaryIO) -> int:
    return Worker(FrameReader(stdin), FrameWriter(out)).serve()
