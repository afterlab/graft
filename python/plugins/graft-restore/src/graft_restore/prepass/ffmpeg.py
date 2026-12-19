"""Run frames through an ffmpeg filter graph: raw 16-bit RGB over a pipe in, raw 16-bit RGB over a pipe out."""

from __future__ import annotations

import contextlib
import functools
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import graft as g
import numpy as np
import torch

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@functools.lru_cache(maxsize=None)
def find() -> str:
    """ffmpeg from GRAFT_FFMPEG (file or folder), PATH, or the imageio-ffmpeg package."""
    env = (os.environ.get("GRAFT_FFMPEG") or "").strip().strip('"')
    if env:
        p = Path(env)
        if p.is_dir():
            p = p / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not p.is_file():
            raise g.UserError(f"GRAFT_FFMPEG points to {env!r}, which is not a file")
        return str(p)
    if found := shutil.which("ffmpeg"):
        return found
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:  # noqa: BLE001 - optional package
        raise g.UserError("ffmpeg was not found: put it on PATH or set GRAFT_FFMPEG to the executable") from None


@functools.lru_cache(maxsize=None)
def has_filter(name: str) -> bool:
    out = subprocess.run([find(), "-hide_banner", "-filters"], stdin=subprocess.DEVNULL, capture_output=True, text=True, creationflags=NO_WINDOW).stdout
    return re.search(rf"\s{re.escape(name)}\s", out) is not None


def _to_raw(frame: torch.Tensor) -> bytes:
    a = (frame.detach().float().clamp(0.0, 1.0) * 65535.0 + 0.5).to(torch.int32).cpu().numpy().astype("<u2")
    return a.tobytes()


def _pump(proc: subprocess.Popen, frames: torch.Tensor) -> None:
    try:
        for f in frames:
            proc.stdin.write(_to_raw(f))  # type: ignore[union-attr]
    except (BrokenPipeError, OSError, ValueError):
        pass  # ffmpeg exited early; the reader reports its error
    finally:
        try:
            proc.stdin.close()  # type: ignore[union-attr]
        except OSError:
            pass


@contextlib.contextmanager
def _running(ctx: g.Context, frames: torch.Tensor, vf: str, out: list[str], cwd: str | None, stdout):
    """ffmpeg fed with `frames`. A cancel kills it from a thread of its own, so a read that waits for output returns at once; it is
    also killed when the block is left early, because an ffmpeg whose output nobody reads never ends by itself."""
    n, h, w, _ = frames.shape
    argv = [find(), "-hide_banner", "-nostdin", "-v", "info", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}", "-r", "25", "-i", "pipe:0",
            "-vf", vf, *out]
    done = threading.Event()
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=stdout, stderr=err, cwd=cwd, creationflags=NO_WINDOW)

        def watch() -> None:
            while not done.wait(0.1):
                if ctx.cancelled:
                    proc.kill()
                    return

        pump = threading.Thread(target=_pump, args=(proc, frames), daemon=True)
        pump.start()
        threading.Thread(target=watch, daemon=True).start()
        try:
            yield proc, err
        finally:
            done.set()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            pump.join()
            if proc.stdout:
                proc.stdout.close()


def _stderr(err) -> str:
    err.seek(0)
    text = err.read().decode("utf-8", "replace").strip()
    return text[-6000:] if text else "no error output"


def filter_frames(ctx: g.Context, frames: torch.Tensor, vf: str, *, size: tuple[int, int] | None = None, what: str = "ffmpeg", cwd: str | None = None) -> torch.Tensor:
    """`frames` [N,H,W,3] float through the filter graph `vf`; returns [M,h,w,3] float32 (M may differ from N, size defaults to the input's)."""
    _, h, w, _ = frames.shape
    ow, oh = size or (w, h)
    step = ow * oh * 6
    out: list[torch.Tensor] = []
    with _running(ctx, frames, vf, ["-f", "rawvideo", "-pix_fmt", "rgb48le", "pipe:1"], cwd, subprocess.PIPE) as (proc, err):
        while True:
            ctx.check_cancelled()
            buf = proc.stdout.read(step)
            if len(buf) < step:
                break
            a = np.frombuffer(buf, dtype="<u2").reshape(oh, ow, 3)
            out.append(torch.from_numpy(a.astype(np.float32) / 65535.0))
        code = proc.wait()
        ctx.check_cancelled()
        if code != 0 or not out:
            raise g.UserError(f"{what} failed (exit {code}): {_stderr(err)}")
    return torch.stack(out)


def run_discard(ctx: g.Context, frames: torch.Tensor, vf: str, *, what: str, cwd: str | None = None) -> str:
    """Run a filter graph for its side effects (analysis passes); returns ffmpeg's log."""
    with _running(ctx, frames, vf, ["-f", "null", "-"], cwd, subprocess.DEVNULL) as (proc, err):
        code = proc.wait()
        ctx.check_cancelled()
        log = _stderr(err)
    if code != 0:
        raise g.UserError(f"{what} failed (exit {code}): {log}")
    return log
