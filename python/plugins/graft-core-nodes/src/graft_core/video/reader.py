"""Reading a video a few frames at a time, from its file or from memory.

`open_video` gives a `VideoReader` for a file, a `File<video/*>` value or a `Video` value. ffmpeg decodes the frames that are asked for and
holds one frame itself, so a clip of any length takes the memory of the frames the caller keeps."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

import graft as g

from graft_core.video import process as ff

READ_BYTES = 24 << 20  # one read of the pipe: a cancel is seen between two of them
MAX_SOUND_BYTES = 1 << 30  # 1 GiB of float32 samples (about 1.5 hours of stereo at 48 kHz) per decoded piece
MAX_CHANNELS = 8


class VideoReader:
    """A video to read piece by piece: `with open_video(video, ctx) as clip: ...`.

    `frame_count`, `fps`, `width` and `height` describe it, `has_audio` says whether it has sound. `frames(start, end)` and
    `audio(start, end)` decode the piece that is asked for. Pieces in order are read in one go; a piece that does not follow the last one
    starts the decoder again at its first frame."""

    def __init__(self, frame_count: int, fps: float, width: int, height: int, sound: g.AudioValue | None = None) -> None:
        self.frame_count, self.fps, self.width, self.height = int(frame_count), float(fps), int(width), int(height)
        self.has_audio = sound is not None
        self._sound = sound

    def _piece(self, start: int, end: int | None) -> tuple[int, int]:
        start, end, _ = slice(start, end).indices(self.frame_count)
        return start, max(start, end)

    def frames(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        """Frames `start` to `end` (not included; None: to the end) as `[frames, height, width, 3]`, float32 from 0 to 1 on the CPU. The
        numbers work as in a slice: past the end there are fewer frames, or none."""
        start, end = self._piece(start, end)
        return self._read(start, end) if end > start else torch.zeros(0, self.height, self.width, 3)

    def audio(self, start: int = 0, end: int | None = None) -> g.AudioValue | None:
        """The sound that belongs to frames `start` to `end`, silence where the sound ends before the picture; None for a video without sound."""
        start, end = self._piece(start, end)
        if not self.has_audio or end == start:
            return None
        return self._hear(start, end) if self._sound is None else cut_sound(self._sound, start, end, self.fps)

    def _read(self, start: int, end: int) -> torch.Tensor:
        raise NotImplementedError

    def _hear(self, start: int, end: int) -> g.AudioValue:
        raise NotImplementedError

    def close(self) -> None:
        """Ends the decoder. `with` does it too."""

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class _Memory(VideoReader):
    def __init__(self, video: g.VideoValue) -> None:
        n, height, width = video.frames.shape[:3]
        super().__init__(n, video.fps, width, height, video.audio)
        self._frames = video.frames

    def _read(self, start: int, end: int) -> torch.Tensor:
        part = self._frames[start:end, ..., :3].detach().cpu()
        return part.float() if part.is_floating_point() else part.float().div_(255.0)


class FileReader(VideoReader):
    """Frames `start` to `end` of a file, every `nth` of them, scaled to `size`. They are counted in the stream, which is the file's frames
    after `force_fps`. `seekable`: the stream has a constant rate, so its decoder can start at any frame."""

    def __init__(self, path: Path, *, start: int, end: int, stream_fps: float, size: tuple[int, int], source_size: tuple[int, int], nth: int = 1,
                 force_fps: float = 0.0, seekable: bool = False, has_audio: bool = False, sound: g.AudioValue | None = None,
                 ctx: g.Context | None = None) -> None:
        super().__init__(math.ceil((end - start) / nth), stream_fps / nth, *size, sound)
        self.has_audio = has_audio or sound is not None
        self._path, self._start, self._end, self._nth, self._stream_fps = Path(path), start, end, nth, stream_fps
        self._source_size, self._force_fps, self._seekable, self._ctx = source_size, force_fps, seekable, ctx
        self._proc: ff.Proc | None = None
        self._pos = 0

    def _argv(self, first: int) -> list[str]:
        s0 = self._start + first * self._nth  # the stream's frame of our frame `first`
        count = math.ceil((self._end - s0) / self._nth)
        pre: list[str] = []
        filters: list[str] = []
        if self._force_fps:
            filters.append(f"fps={self._force_fps:.6f}")
        rel = s0
        if self._seekable and s0 > 0:  # constant frame rate: seek by time to half a frame before the wanted one, then count from there
            pre = ["-ss", f"{(s0 - 0.5) / self._stream_fps:.6f}"]
            rel = 0
        if rel > 0 or self._nth > 1:
            filters.append(f"select='gte(n,{rel})*not(mod(n-{rel},{self._nth}))'")
        if (self.width, self.height) != self._source_size:
            filters.append(f"scale={self.width}:{self.height}:flags=lanczos")
        argv = [ff.find("ffmpeg"), *ff.BASE, *pre, *ff.INPUT_OPTS, "-i", ff.url(self._path), "-map", "0:v:0", "-an", "-sn", "-dn"]
        if filters:
            argv += ["-vf", ",".join(filters)]
        return argv + ["-fps_mode", "passthrough", "-frames:v", str(count), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]

    def _read(self, start: int, end: int) -> torch.Tensor:
        if self._proc is None or start != self._pos:
            self.close()
            self._proc = ff.Proc(self._argv(start), capture=True, ctx=self._ctx)
        frame_bytes = self.width * self.height * 3
        want = (end - start) * frame_bytes
        buf = bytearray()
        while len(buf) < want and (data := self._proc.read(min(want - len(buf), READ_BYTES))):
            buf += data
            if self._ctx is not None:
                self._ctx.check_cancelled()
        n = len(buf) // frame_bytes  # fewer when the file holds less than it says
        if n == 0:
            code = self._proc.wait()
            if self._ctx is not None:
                self._ctx.check_cancelled()
            err = self._proc.error() if code else "no frames left"
            self.close()
            raise g.UserError(f"no frames were decoded from {self._path.name!r} at frame {start}: {err}")
        self._pos = start + n
        pixels = np.frombuffer(buf, dtype=np.uint8, count=n * frame_bytes).reshape(n, self.height, self.width, 3)
        return torch.from_numpy(pixels).float().div_(255.0)

    def _hear(self, start: int, end: int) -> g.AudioValue:
        at = (self._start + start * self._nth) / self._stream_fps
        pcm, rate = _decode_sound(self._ctx, self._path, at, (end - start) / self.fps)
        samples = round(end * rate / self.fps) - round(start * rate / self.fps)  # so that pieces in a row join without a gap
        return g.AudioValue(waveform=torch.nn.functional.pad(pcm, (0, samples - pcm.shape[-1])), sample_rate=rate)

    def close(self) -> None:
        if self._proc is not None:
            self._proc.__exit__(None, None, None)
            self._proc = None


def open_video(video: str | Path | g.FileValue | g.VideoValue, ctx: g.Context | None = None) -> VideoReader:
    """A `VideoReader` for a video file, a `File<video/*>` value or a `Video` value, whether its frames are in memory or still in their file.
    With `ctx`, cancelling the run ends a read at once."""
    if isinstance(video, g.VideoValue):
        waits = getattr(video, "lazy", False) and not video.loaded  # the value Load video gives; reading its `frames` would decode them all
        if waits:
            return video.reader(ctx)
        if video.frames is not None:
            return _Memory(video)
        if video.source is None:
            raise g.UserError("this video has no frames")
        return _open_file(Path(video.source.path), ctx, start=video.source.start, end=video.source.end, sound=video.audio)
    return _open_file(Path(video.path if isinstance(video, g.FileValue) else video), ctx)


def _open_file(path: Path, ctx: g.Context | None, *, start: int = 0, end: int | None = None, sound: g.AudioValue | None = None) -> FileReader:
    info = ff.probe(path, ctx)
    if not info.has_video:
        raise g.UserError(f"{path.name!r} has no video stream")
    total = stream_length(info, ctx=ctx)
    if total <= 0:
        raise g.UserError(f"{path.name!r} does not say how many frames it has; convert it to mp4 or mkv first")
    start, end, _ = slice(start, end).indices(total)
    if end <= start:
        raise g.UserError(f"frames {start} to {end} of {path.name!r} are none: it has {total}")
    size = (info.width, info.height)
    return FileReader(path, start=start, end=end, stream_fps=info.fps or 24.0, size=size, source_size=size, seekable=bool(info.cfr and info.fps),
                      has_audio=info.has_audio, sound=sound, ctx=ctx)


def stream_length(info: ff.MediaInfo, force_fps: float = 0.0, ctx: g.Context | None = None) -> int:
    """How many frames a file gives (at `force_fps` when set), without decoding them; 0 when nothing tells."""
    if force_fps:
        return max(round(info.duration * force_fps), 1) if info.duration else 0
    return info.frames if info.frames_exact else ff.count_frames(info.path, ctx) or info.frames


def cut_sound(audio: g.AudioValue, start: int, end: int, fps: float) -> g.AudioValue:
    """The samples that belong to frames `start` to `end`."""
    rate = int(audio.sample_rate)
    return g.AudioValue(waveform=audio.waveform[..., round(start * rate / fps) : round(end * rate / fps)], sample_rate=rate, labels=audio.labels)


def read_sound(ctx: g.Context | None, path: Path, *, start: float = 0.0, duration: float = 0.0, rate: int = 0) -> g.AudioValue:
    """Decode the first audio stream of `path` (a video's sound too) in the range of seconds to float32 [1, C, S]; `rate` > 0 resamples."""
    pcm, rate = _decode_sound(ctx, path, start, duration, rate)
    if not pcm.shape[-1]:
        raise g.UserError(f"no audio was decoded from {path.name!r} (start past the end?)")
    return g.AudioValue(waveform=pcm, sample_rate=rate)


def _decode_sound(ctx: g.Context | None, path: Path, start: float, duration: float, rate: int = 0) -> tuple[torch.Tensor, int]:
    info = ff.probe(path, ctx)
    if not info.has_audio:
        raise g.UserError(f"{path.name!r} has no audio stream")
    channels = min(max(info.channels, 1), MAX_CHANNELS)
    rate = int(rate) if rate and rate > 0 else int(info.sample_rate)
    seek = ["-ss", ff.seconds(start)] if start > 0 else []
    length = ["-t", ff.seconds(duration)] if duration > 0 else []
    argv = [ff.find("ffmpeg"), *ff.BASE, *seek, *length, *ff.INPUT_OPTS, "-i", ff.url(path), "-map", "0:a:0", "-vn", "-sn",
            "-ac", str(channels), "-ar", str(rate), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
    with ff.Proc(argv, capture=True, ctx=ctx) as proc:
        data = proc.read_all(MAX_SOUND_BYTES)
        proc.finish("decoding the audio", ctx)
    usable = len(data) // (4 * channels) * (4 * channels)
    pcm = np.frombuffer(data[:usable], dtype="<f4").reshape(-1, channels).T.copy()
    return torch.from_numpy(pcm).unsqueeze(0), rate
