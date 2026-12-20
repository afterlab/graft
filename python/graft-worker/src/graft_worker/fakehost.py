"""A fake host for development: starts the real worker as a child process, speaks the protocol with
it and records what happens. It is what the nodes lane uses before the engine exists, and how the
worker runtime is exercised without the app (the Rust supervisor does the same job in production)."""

from __future__ import annotations

import collections
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from graft_worker import _protocol as p
from graft_worker import png
from graft_worker.io import FrameReader, FrameWriter

STDERR_RING = 200
STDERR_SHOWN = 6
_EXIT = object()
ENDS = (p.WorkerResult, p.WorkerDone, p.WorkerFailed, p.WorkerCancelled)


def describe(msg: Any) -> str:
    """One transcript line per message."""
    kind = p.message_type(msg)
    if isinstance(msg, p.Hello):
        d = ",".join(f"{x.kind}:{x.name}" for x in msg.devices)
        return f"hello pid={msg.pid} protocol={msg.protocol} v{msg.version[0]}.{msg.version[1]} sdk={msg.sdk_version} torch={msg.runtime.torch} devices=[{d}] transfer={msg.transfer}"
    if isinstance(msg, p.Ready):
        return f"ready nodes={msg.nodes} warnings={msg.warnings}" + (f" failed={[f.plugin for f in msg.failed]}" if msg.failed else "")
    if isinstance(msg, p.Progress):
        return f"progress task={msg.task} {msg.activity} {msg.step}/{msg.total}" + (f" ({msg.message})" if msg.message else "")
    if isinstance(msg, p.Preview):
        return f"preview task={msg.task} {msg.width}x{msg.height} rgb={len(msg.rgb)} bytes"
    if isinstance(msg, p.AudioChunk):
        return f"audio_chunk task={msg.task} port={msg.port} {msg.sample_rate} Hz x{msg.channels} pcm={len(msg.pcm)} bytes"
    if isinstance(msg, p.TextChunk):
        return f"text_chunk task={msg.task} port={msg.port} {msg.text!r}"
    if isinstance(msg, p.ImageChunk):
        return f"image_chunk task={msg.task} port={msg.port} picture {msg.index} {msg.width}x{msg.height} rgb={len(msg.rgb)} bytes"
    if isinstance(msg, p.LogLine):
        return f"log {msg.level} task={msg.task} {msg.message!r}"
    if isinstance(msg, p.WorkerResult):
        outs = ", ".join(f"{k}: {_desc_text(v)}" for k, v in msg.outputs.items())
        return f"result task={msg.task} ms={msg.stats.ms} peak_vram={msg.stats.peak_vram_bytes} outputs={{ {outs} }}"
    if isinstance(msg, p.WorkerDone):
        return f"done task={msg.task} ms={msg.stats.ms} result={msg.result!r}"
    if isinstance(msg, p.WorkerFailed):
        e = msg.error
        return f"failed task={msg.task} kind={e.kind} message={e.message!r}" + (f" hint={e.hint!r}" if e.hint else "") + (f" detail={len(e.detail)} chars" if e.detail else "")
    if isinstance(msg, p.WorkerInitFailed):
        return f"init_failed kind={msg.error.kind} message={msg.error.message!r} hint={msg.error.hint!r}"
    if isinstance(msg, p.ModelState):
        es = ", ".join(f"{e.label}({e.tier},{e.bytes >> 20}MiB,pinned={e.pinned})" for e in msg.entries)
        return f"model_state entries=[{es}] ram_free={msg.ram.free >> 20}MiB"
    if isinstance(msg, p.WorkerPong):
        return f"pong nonce={msg.nonce} busy={msg.busy}"
    return f"{kind} " + " ".join(f"{k}={v!r}" for k, v in msg.to_wire().items() if k != "type")


def _desc_text(d: p.ValueDesc) -> str:
    r = d.repr
    if isinstance(r, p.ValueReprInline):
        return f"{d.ty} inline {r.value!r}"
    if isinstance(r, p.ValueReprResident):
        return f"{d.ty} resident#{r.id} meta={d.meta.to_wire()}"
    if isinstance(r, p.ValueReprFile):
        return f"{d.ty} file {r.path}"
    return f"{d.ty} {type(r).__name__}"


class FakeHost:
    def __init__(self, out_dir: Path, say: Callable[[str], None], *, preview_dir: Path | None = None, extra_env: dict[str, str] | None = None,
                 isolated: bool = True) -> None:
        """`isolated` is how the app starts a worker; without it the worker reads PYTHONPATH (tests of a checkout)."""
        self.out_dir = out_dir
        self.say = say
        self.preview_dir = preview_dir or out_dir
        self.stderr_ring: collections.deque[str] = collections.deque(maxlen=STDERR_RING)
        self._inbox: queue.Queue[Any] = queue.Queue()
        self.stderr_total = 0
        self._burst = 0
        self._burst_last = ""
        self._burst_lock = threading.Lock()
        self._previews = 0
        self._audio: dict[tuple[int, str], list[Any]] = {}  # (task, port) -> [rate, channels, f32le bytes]
        self._t0 = time.monotonic()
        env = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "GRAFT_WORKER": "1", **(extra_env or {})}
        self.ready: p.Ready | None = None
        self.proc = subprocess.Popen([sys.executable, *(["-I"] if isolated else []), "-X", "utf8", "-m", "graft_worker"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        self._writer = FrameWriter(self.proc.stdin, encode=p.encode_host_msg)
        threading.Thread(target=self._pump_stdout, daemon=True).start()
        threading.Thread(target=self._pump_stderr, daemon=True).start()

    # -- plumbing --

    def _stamp(self, text: str) -> str:
        return f"[{time.monotonic() - self._t0:7.3f}s] {text}"

    def _pump_stdout(self) -> None:
        reader = FrameReader(self.proc.stdout, decode=p.decode_worker_msg)
        while True:
            try:
                msg = reader.read()
            except Exception as e:  # noqa: BLE001 - a corrupt frame is a finding, not a crash of the host
                self.say(self._stamp(f"!! CORRUPT FRAME from worker: {e}"))
                msg = None
            if msg is None:
                self._inbox.put(_EXIT)
                return
            self._inbox.put(msg)

    def _pump_stderr(self) -> None:
        """Record every stderr line; print only the first few of a burst so a print storm stays readable."""
        for raw in iter(self.proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip("\n")
            self.stderr_ring.append(line)
            self.stderr_total += 1
            with self._burst_lock:
                self._burst += 1
                self._burst_last = line
                if self._burst <= STDERR_SHOWN:
                    self.say(self._stamp(f"stderr| {line[:120]}"))

    def _flush_burst(self) -> None:
        with self._burst_lock:
            if self._burst > STDERR_SHOWN:
                self.say(self._stamp(f"stderr| ... {self._burst - STDERR_SHOWN} more lines, last: {self._burst_last[:60]!r}"))
            self._burst = 0

    def send(self, msg: Any) -> None:
        self._flush_burst()
        self.say(self._stamp(f"host -> {p.message_type(msg)}"))
        self._writer.send(msg)

    def next(self, timeout: float | None = None) -> Any:
        """The next worker message (recorded and, for previews, saved as PNG), or _EXIT at EOF, or None on timeout."""
        try:
            msg = self._inbox.get(timeout=timeout)
        except queue.Empty:
            return None
        if msg is _EXIT:
            self._flush_burst()
            return msg
        self._flush_burst()
        self.say(self._stamp(f"worker <- {describe(msg)}"))
        if isinstance(msg, p.Preview):
            self._previews += 1
            path = self.preview_dir / f"preview-{msg.task}-{self._previews:03d}.png"
            png.write_png(path, msg.width, msg.height, msg.rgb)
        elif isinstance(msg, p.AudioChunk):
            slot = self._audio.setdefault((msg.task, msg.port), [msg.sample_rate, msg.channels, bytearray()])
            slot[2] += msg.pcm
        elif isinstance(msg, ENDS):
            self.flush_audio(msg.task)
        return msg

    def flush_audio(self, task: int | None = None) -> None:
        """Write the audio chunks received so far (of one task, or all) as FLAC files next to the previews."""
        for key in [k for k in self._audio if task is None or k[0] == task]:
            rate, channels, data = self._audio.pop(key)
            path = self.preview_dir / f"audio-{key[0]}-{key[1]}.flac"
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(rate), "-ac", str(channels), "-i", "-", "-c:a", "flac", str(path)]
            try:
                subprocess.run(cmd, input=bytes(data), check=True, capture_output=True, timeout=60)
                self.say(self._stamp(f"audio {path.name}: {len(data) // (4 * channels)} samples, {rate} Hz x{channels}"))
            except (OSError, subprocess.SubprocessError) as e:
                self.say(self._stamp(f"audio {key[1]} of task {key[0]} not written: {e}"))

    def exited(self, msg: Any) -> bool:
        return msg is _EXIT

    # -- conversation --

    def handshake(self, init: p.Init) -> p.Hello:
        hello = self.next(timeout=120)
        if not isinstance(hello, p.Hello):
            raise RuntimeError(f"expected hello, got {hello!r}")
        self.send(init)
        reply = self.next(timeout=120)
        if isinstance(reply, p.WorkerInitFailed):
            raise InitRefused(reply.error)
        if not isinstance(reply, p.Ready):
            raise RuntimeError(f"expected ready, got {reply!r}")
        self.ready = reply
        return hello

    def run_task(self, execute: p.Execute | p.Call, *, cancel_after: float | None = None, grace: float = 5.0, ping_every: float = 0.0,
                 timeout: float = 600.0) -> Any:
        """Send one execute or call and follow it to its end. Returns the terminal message (`result`, `done`, `failed`,
        `cancelled`) or the string `"worker_crashed"` / `"killed_after_grace"`."""
        self.send(execute)
        began = time.monotonic()
        cancelled_at: float | None = None
        last_ping = began
        nonce = 0
        while True:
            now = time.monotonic()
            if cancel_after is not None and cancelled_at is None and now - began >= cancel_after:
                self.send(p.HostCancel(task=execute.task, reason="user"))
                cancelled_at = now
            if cancelled_at is not None and now - cancelled_at > grace:
                self.say(self._stamp(f"host: no reply within the {grace}s cancel grace; killing the worker"))
                self.proc.kill()
                self.proc.wait()
                return "killed_after_grace"
            if ping_every and now - last_ping >= ping_every:
                nonce += 1
                last_ping = now
                self.send(p.HostPing(nonce=nonce))
            if now - began > timeout:
                self.proc.kill()
                raise TimeoutError(f"task {execute.task} did not finish in {timeout}s")
            msg = self.next(timeout=0.05)
            if msg is _EXIT:
                code = self.proc.wait()
                tail = list(self.stderr_ring)[-5:]
                self.say(self._stamp(f"host: worker exited (code {code}); task {execute.task} fails with worker_crashed. last stderr: {tail}"))
                return "worker_crashed"
            if isinstance(msg, ENDS):
                return msg

    def shutdown(self) -> None:
        self.flush_audio()
        if self.proc.poll() is not None:
            return
        self.send(p.HostShutdown(grace_ms=2000))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            msg = self.next(timeout=0.2)
            if isinstance(msg, p.WorkerBye) or msg is _EXIT:
                break
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self._flush_burst()
        self.say(self._stamp(f"host: worker exited with code {self.proc.returncode}; {self.stderr_total} stderr lines in total"))


class InitRefused(Exception):
    def __init__(self, error: p.ErrorInfo) -> None:
        super().__init__(f"{error.kind}: {error.message}")
        self.error = error
