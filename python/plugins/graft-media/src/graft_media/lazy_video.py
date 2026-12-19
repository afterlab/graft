"""Lazy video: a Video value whose frames stay in the file until a node reads them.

`LazyVideo` is a `graft.VideoValue` with `source` set (the file and a frame range, contract types: lazy source) and
`frames` read on demand: a node that reads `video.frames` gets the decoded range as usual (the memory budget of
video_io applies, so a whole long clip is refused with a pointer to Split video into chunks), and the tensor is
held only while some value still references it (a weak reference), so a chunk's frames are freed with the chunk.
`stream(ctx)` gives the frames block by block for the save and preview nodes, so a long clip is transcoded with
bounded memory. Frame k of the value is stream frame `source.start + k * nth`, the stream being the file's frames
after the forced frame rate.
"""

from __future__ import annotations

import math
import weakref
from pathlib import Path
from typing import Any

import graft as g
import numpy as np
import torch

from graft_media import ffmpeg as ff
from graft_media import typed_io
from graft_media import video_io as vio


class LazyVideo(g.VideoValue):
    """Frames `[F, H, W, 3]` float32 decoded from `source` when read. `chunk` is set on the pieces of Split video into chunks."""

    lazy = True

    def __init__(self, source: g.VideoSource, *, stream_fps: float, nth: int = 1, width: int, height: int, force_fps: float = 0.0,
                 seekable: bool = False, has_audio: bool = False, src_width: int = 0, src_height: int = 0,
                 chunk: dict[str, Any] | None = None) -> None:
        if source.end is None or source.end <= source.start:
            raise g.UserError("a lazy video needs a known, non-empty frame range")
        self.source = source
        self.stream_fps = float(stream_fps)
        self.nth = max(int(nth), 1)
        self.width, self.height = int(width), int(height)
        self.src_width, self.src_height = int(src_width or width), int(src_height or height)
        self.force_fps = float(force_fps)
        self.seekable = bool(seekable)
        self.has_audio = bool(has_audio)
        self.fps = self.stream_fps / self.nth
        self.fps_num = None
        self.fps_den = None
        self.chunk = chunk
        self._frames: Any = None  # strong reference: frames assigned by a node
        self._weak: weakref.ref | None = None
        self._audio: Any = None
        self._audio_weak: weakref.ref | None = None
        self._audio_set = False

    # -- shape --

    @property
    def frame_count(self) -> int:
        return math.ceil((int(self.source.end) - int(self.source.start)) / self.nth)

    @property
    def start_seconds(self) -> float:
        return self.source.start / self.stream_fps

    @property
    def duration(self) -> float:
        return self.frame_count * self.nth / self.stream_fps

    @property
    def nbytes(self) -> int:
        return vio.batch_bytes(self.frame_count, self.width, self.height)

    def sub(self, first: int, end: int, chunk: dict[str, Any] | None = None) -> "LazyVideo":
        """Frames `first .. end` (exclusive) of this value as a new lazy value."""
        first, end = max(int(first), 0), min(int(end), self.frame_count)
        if end <= first:
            raise g.UserError(f"empty frame range {first}..{end}")
        src = g.VideoSource(path=self.source.path, start=self.source.start + first * self.nth,
                            end=min(self.source.start + end * self.nth, int(self.source.end)))
        out = LazyVideo(src, stream_fps=self.stream_fps, nth=self.nth, width=self.width, height=self.height, force_fps=self.force_fps,
                        seekable=self.seekable, has_audio=self.has_audio, src_width=self.src_width, src_height=self.src_height, chunk=chunk)
        if self._audio_set:  # sound given by a node: cut the same range from it
            a = self._audio
            if a is not None:
                rate = int(a.sample_rate)
                lo, hi = round(first * rate / self.fps), round(end * rate / self.fps)
                a = g.AudioValue(waveform=a.waveform[..., lo:hi], sample_rate=rate, labels=a.labels)
            out.audio = a
        return out

    # -- frames --

    @property
    def loaded(self) -> bool:
        return self._frames is not None or (self._weak is not None and self._weak() is not None)

    @property
    def frames(self) -> torch.Tensor:  # type: ignore[override]
        if self._frames is not None:
            return self._frames
        held = self._weak() if self._weak is not None else None
        if held is not None:
            return held
        limit = vio.memory_budget()
        if self.nbytes > limit:
            raise g.UserError(
                f"this video is {self.frame_count} frames of {self.width}x{self.height} ({vio._mb(self.nbytes)} as frames) and stays in its "
                f"file; the memory budget is {vio._mb(limit)}. Cut it with Split video into chunks and process the chunks, or load fewer "
                f"frames (frame_count, every_nth, resize), or raise GRAFT_MEDIA_MEMORY_MB.")
        reader = Reader(self)
        try:
            t = reader.read(0, self.frame_count)
        finally:
            reader.close()
        self._weak = weakref.ref(t)
        return t

    @frames.setter
    def frames(self, value: Any) -> None:
        self._frames = value

    def stream(self, ctx: g.Context | None = None) -> "Frames":
        """The frames as a sliceable `[F, H, W, 3]` reader (sequential slices decode once); close it when done."""
        return Frames(self, ctx)

    # -- audio --

    @property
    def audio(self) -> g.AudioValue | None:  # type: ignore[override]
        if self._audio_set:
            return self._audio
        if not self.has_audio:
            return None
        held = self._audio_weak() if self._audio_weak is not None else None
        if held is None:
            held = typed_io.read_audio(None, Path(self.source.path), start=self.start_seconds, duration=self.duration)  # type: ignore[arg-type]
            self._audio_weak = weakref.ref(held)
        return held

    @audio.setter
    def audio(self, value: Any) -> None:
        self._audio, self._audio_set = value, True

    @property
    def audio_present(self) -> bool:
        """Whether `audio` is not None, without decoding it."""
        return self._audio is not None if self._audio_set else self.has_audio

    def audio_range(self) -> tuple[Path, float, float] | None:
        """(file, start s, duration s) of the source sound this value stands for, when it is still in the file."""
        if self._audio_set or not self.has_audio:
            return None
        return Path(self.source.path), self.start_seconds, self.duration

    # -- identity: never decode for a repr or a comparison --

    def __repr__(self) -> str:
        return (f"LazyVideo({Path(self.source.path).name!r}, frames {self.source.start}..{self.source.end} every {self.nth}, "
                f"{self.width}x{self.height} at {self.fps:.3f} fps)")

    __eq__ = object.__eq__
    __hash__ = object.__hash__

    # -- plan identity (Split video into chunks) --

    def identity(self) -> dict[str, Any]:
        p = Path(self.source.path)
        st = p.stat()
        return {"path": str(p.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "start": int(self.source.start),
                "end": int(self.source.end), "nth": self.nth, "width": self.width, "height": self.height, "force_fps": self.force_fps}


class Reader:
    """Sequential ffmpeg decode of a lazy value's frames; a read that does not continue the last one restarts the decoder there."""

    def __init__(self, video: LazyVideo, ctx: g.Context | None = None) -> None:
        self.v = video
        self.ctx = ctx
        self.proc: ff.Proc | None = None
        self.pos = 0
        self.frame_bytes = video.width * video.height * 3

    def _argv(self, first: int) -> list[str]:
        v = self.v
        s0 = int(v.source.start) + first * v.nth  # stream frame of value frame `first`
        left = int(v.source.end) - s0
        count = math.ceil(left / v.nth)
        pre: list[str] = []
        filters: list[str] = []
        if v.force_fps:
            filters.append(f"fps={v.force_fps:.6f}")
        rel = s0
        if v.seekable and s0 > 0:  # constant frame rate: seek by time to half a frame before the wanted one, then count from there
            pre = ["-ss", f"{(s0 - 0.5) / v.stream_fps:.6f}"]
            rel = 0
        if rel > 0 or v.nth > 1:
            filters.append(f"select='gte(n,{rel})*not(mod(n-{rel},{v.nth}))'")
        if (v.width, v.height) != (v.src_width, v.src_height):
            filters.append(f"scale={v.width}:{v.height}:flags=lanczos")
        argv = [ff.find("ffmpeg"), *ff.BASE, *pre, *ff.INPUT_OPTS, "-i", ff.url(Path(v.source.path)), "-map", "0:v:0", "-an", "-sn", "-dn"]
        if filters:
            argv += ["-vf", ",".join(filters)]
        return argv + ["-fps_mode", "passthrough", "-frames:v", str(count), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]

    def read_u8(self, first: int, end: int) -> np.ndarray:
        """Frames `first .. end` as uint8 `[n, H, W, 3]`; fewer at the end of the file."""
        end = min(end, self.v.frame_count)
        if self.proc is None or first != self.pos:
            self.close()
            self.proc = ff.Proc(self._argv(first), capture=True, ctx=self.ctx)
            self.pos = first
        want = (end - first) * self.frame_bytes
        buf = bytearray()
        while len(buf) < want:
            data = self.proc.read(min(want - len(buf), vio.CHUNK_BYTES))
            if not data:
                break
            buf += data
            if self.ctx is not None:
                self.ctx.check_cancelled()
        n = len(buf) // self.frame_bytes
        if n == 0 and want:
            code = self.proc.wait()
            if self.ctx is not None:
                self.ctx.check_cancelled()
            err = self.proc.error() if code else "no frames left"
            self.close()
            raise g.UserError(f"no frames were decoded from {Path(self.v.source.path).name!r} at frame {first}: {err}")
        self.pos = first + n
        return np.frombuffer(bytes(buf[: n * self.frame_bytes]), dtype=np.uint8).reshape(n, self.v.height, self.v.width, 3)

    def read(self, first: int, end: int) -> torch.Tensor:
        return torch.from_numpy(self.read_u8(first, end).copy()).float().div_(255.0)

    def close(self) -> None:
        if self.proc is not None:
            self.proc.__exit__(None, None, None)
            self.proc = None


class Frames:
    """A lazy value's frames as something the encoders can slice like `[F, H, W, 3]`: `frames[a:b]` decodes that block
    (in order, without restarting), `frames[i]` one frame."""

    def __init__(self, video: LazyVideo, ctx: g.Context | None = None) -> None:
        self.video = video
        self.shape = (video.frame_count, video.height, video.width, 3)
        self.ndim = 4
        self._reader = Reader(video, ctx)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, key: Any) -> torch.Tensor:
        if isinstance(key, int):
            i = key + self.shape[0] if key < 0 else key
            return self._reader.read(i, i + 1)[0]
        if isinstance(key, slice) and key.step in (None, 1):
            first, end, _ = key.indices(self.shape[0])
            return self._reader.read(first, end)
        raise TypeError("a streamed video takes frames[i] or frames[a:b]")

    def close(self) -> None:
        self._reader.close()


def is_lazy(video: Any) -> bool:
    """A video whose frames are still in its file (reading `frames` would decode them)."""
    return isinstance(video, LazyVideo) and not video.loaded


def open_clip(path: Path, info: ff.MediaInfo, req: vio.DecodeRequest, ctx: g.Context | None = None) -> LazyVideo | None:
    """The lazy value Load video clip gives for a decode request (range, every nth, resize, forced fps); None when the
    clip's length cannot be known without decoding it."""
    if not info.has_video:
        raise g.UserError(f"{path.name!r} has no video stream")
    if req.start < 0 or req.count < 0 or req.nth < 1:
        raise g.UserError("start_frame and frame_count must be >= 0 and every_nth >= 1")
    width, height = vio.target_size(info, req)
    stream_fps = req.force_fps or info.fps or 24.0
    if req.force_fps:
        total = max(round(info.duration * req.force_fps), 1) if info.duration else 0
    else:
        total = info.frames if info.frames_exact else (ff.count_frames(path, ctx) or info.frames)
    if total <= 0:
        return None  # the length is unknown: the caller decodes into memory instead
    if req.start >= total:
        raise g.UserError(f"start_frame {req.start} is beyond the end of the clip ({total} frames)")
    end = total if req.count <= 0 else min(total, req.start + req.count * req.nth)
    return LazyVideo(g.VideoSource(path=path, start=req.start, end=end), stream_fps=stream_fps, nth=req.nth, width=width, height=height,
                     force_fps=req.force_fps, seekable=bool(info.cfr and not req.force_fps and info.fps), has_audio=info.has_audio,
                     src_width=info.width, src_height=info.height)
