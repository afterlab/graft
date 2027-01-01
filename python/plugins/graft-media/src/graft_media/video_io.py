"""Video through ffmpeg pipes: decode (range, every nth frame, resize, forced fps) and encode (mp4 / webm).

Frames move as rgb24 bytes through pipes, never as temp images. A frame batch is `[F, H, W, 3]` float32 in 0..1.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import graft as g
from os import getenv
import numpy as np
import torch

from graft_media import ffmpeg as ff

CHUNK_BYTES = 24 << 20
DEFAULT_MEMORY_MB = 6144


def memory_budget() -> int:
    """Bytes a loaded frame batch (float32) may take; `GRAFT_MEDIA_MEMORY_MB` overrides the default."""
    try:
        return int(float(getenv("GRAFT_MEDIA_MEMORY_MB", str(DEFAULT_MEMORY_MB))) * (1 << 20))
    except ValueError:
        return DEFAULT_MEMORY_MB << 20


def batch_bytes(frames: int, width: int, height: int) -> int:
    return frames * width * height * 3 * 4


def _mb(n: int) -> str:
    return f"{n / (1 << 20):.0f} MB"


# ---- decode ----


@dataclass
class DecodeRequest:
    start: int = 0
    count: int = 0  # 0 = to the end
    nth: int = 1
    resize: str = "none"  # none | to_width | to_height | to_size
    width: int = 0
    height: int = 0
    force_fps: float = 0.0


def target_size(info: ff.MediaInfo, req: DecodeRequest) -> tuple[int, int]:
    """Output size of the decode, resolved here so the raw stream can be cut into frames."""
    w, h = info.width, info.height
    if req.resize == "none":
        return w, h
    if req.resize == "to_width" and req.width > 0:
        nw, nh = req.width, max(round(h * req.width / w), 1)
    elif req.resize == "to_height" and req.height > 0:
        nw, nh = max(round(w * req.height / h), 1), req.height
    elif req.resize == "to_size" and (req.width > 0 or req.height > 0):
        nw = req.width if req.width > 0 else max(round(w * req.height / h), 1)
        nh = req.height if req.height > 0 else max(round(h * req.width / w), 1)
    else:
        raise g.UserError(f"resize {req.resize!r} needs a positive {'height' if req.resize == 'to_height' else 'width'}"
                           f"{' or height' if req.resize == 'to_size' else ''}")
    if nw > ff.MAX_SIDE or nh > ff.MAX_SIDE:
        raise g.UserError(f"the resized video would be {nw}x{nh}; a side may not exceed {ff.MAX_SIDE} pixels")
    return nw, nh


def plan_frames(info: ff.MediaInfo, req: DecodeRequest) -> int:
    """Estimated number of frames the request yields (0 when the clip's length is unknown)."""
    total = info.frames
    if req.force_fps and info.fps and info.duration:
        total = max(round(info.duration * req.force_fps), 1)
    if not total:
        return req.count
    n = math.ceil(max(total - req.start, 0) / req.nth)
    return min(n, req.count) if req.count > 0 else n


def decode(ctx: g.Context, info: ff.MediaInfo, req: DecodeRequest) -> tuple[torch.Tensor, float]:
    """Decode the requested frames. Returns `(frames, fps)` where fps = effective source fps / every_nth."""
    if not info.has_video:
        raise g.UserError(f"{info.path.name!r} has no video stream")
    if req.start < 0 or req.count < 0 or req.nth < 1:
        raise g.UserError("start_frame and frame_count must be >= 0 and every_nth >= 1")
    width, height = target_size(info, req)
    fps_src = req.force_fps or info.fps or 24.0
    expect = plan_frames(info, req)
    if info.frames_exact and expect <= 0:
        raise g.UserError(f"start_frame {req.start} is beyond the end of the clip ({info.frames} frames)")
    limit = memory_budget()
    if expect and batch_bytes(expect, width, height) > limit:
        raise g.UserError(
            f"decoding {expect} frames of {width}x{height} needs {_mb(batch_bytes(expect, width, height))} of memory "
            f"(limit {_mb(limit)}). Lower frame_count, raise every_nth, or use resize; or raise GRAFT_MEDIA_MEMORY_MB; "
            f"or keep the clip in its file (Load video in mode lazy) "
            f"and process it with Split video into chunks.")
    filters = []
    if req.force_fps:
        filters.append(f"fps={req.force_fps:.6f}")
    if req.start > 0 or req.nth > 1:
        filters.append(f"select='gte(n,{req.start})*not(mod(n-{req.start},{req.nth}))'")
    if (width, height) != (info.width, info.height):
        filters.append(f"scale={width}:{height}:flags=lanczos")
    argv = [ff.find("ffmpeg"), *ff.BASE, *ff.INPUT_OPTS, "-i", ff.url(info.path), "-map", "0:v:0", "-an", "-sn", "-dn"]
    if filters:
        argv += ["-vf", ",".join(filters)]
    argv += ["-fps_mode", "passthrough"]
    if req.count > 0:
        argv += ["-frames:v", str(req.count)]
    argv += ["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    frame_bytes = width * height * 3
    per_chunk = max(CHUNK_BYTES // frame_bytes, 1)
    chunks: list[np.ndarray] = []
    got = 0
    with ff.Proc(argv, capture=True, ctx=ctx) as proc:
        while True:
            data = proc.read(per_chunk * frame_bytes)
            if not data:
                break
            if len(data) % frame_bytes:  # the pipe may return short reads: top up to whole frames
                data += proc.read(frame_bytes - len(data) % frame_bytes)
            if len(data) % frame_bytes:
                proc.kill()
                raise g.UserError(f"the decoder stopped in the middle of a frame of {info.path.name!r}")
            n = len(data) // frame_bytes
            chunks.append(np.frombuffer(data, dtype=np.uint8).reshape(n, height, width, 3))
            got += n
            if batch_bytes(got, width, height) > limit:
                proc.kill()
                raise g.UserError(f"the clip is longer than expected: more than {got} frames of {width}x{height} "
                                   f"exceed the {_mb(limit)} limit. Lower frame_count or raise every_nth.")
            ctx.progress(got, max(expect, got), "decode")
            ctx.check_cancelled()
        proc.finish("decoding the video", ctx)
    if not got:
        raise g.UserError(f"no frames were decoded from {info.path.name!r} (start_frame {req.start} past the end?)")
    out = torch.empty(got, height, width, 3, dtype=torch.float32)
    at = 0
    for c in chunks:
        out[at : at + len(c)] = torch.from_numpy(c.copy()).float().div_(255.0)
        at += len(c)
    return out, fps_src / req.nth


# ---- encode ----

FAMILIES = {"h264": ["libx264"], "h265": ["libx265"], "vp9": ["libvpx-vp9"], "av1": ["libsvtav1", "libaom-av1", "librav1e"]}
CONTAINERS = {"mp4": {"h264", "h265", "av1"}, "webm": {"vp9", "av1"}}
AUTO_ORDER = {"mp4": ["h264", "h265", "av1"], "webm": ["vp9", "av1"]}


def crf_for(family: str, quality: int) -> int:
    """Quality 0..100 to CRF (contract 5.2): h264/h265 51 - q*0.33 (100 = 17), vp9/av1 63 - q*0.45 (100 = 15)."""
    q = min(max(int(quality), 0), 100)
    if family in ("h264", "h265"):
        return 17 if q >= 100 else round(51 - q * 0.33)
    return 15 if q >= 100 else round(63 - q * 0.45)


@dataclass
class Chosen:
    container: str
    family: str
    encoder: str


def choose(fmt: str, codec: str) -> Chosen:
    """Pick container and encoder. `auto` falls back across codecs and, as a last resort, to the other container
    (mp4 -> webm with VP9) with a log line; an explicit codec that this ffmpeg lacks is a user error."""
    have = ff.encoders()

    def pick(family: str) -> str | None:
        return next((e for e in FAMILIES[family] if e in have), None)

    if fmt not in CONTAINERS:
        raise g.UserError(f"format must be mp4 or webm, got {fmt!r}")
    if codec != "auto":
        if codec not in FAMILIES:
            raise g.UserError(f"codec must be auto, h264, h265, vp9 or av1, got {codec!r}")
        if codec not in CONTAINERS[fmt]:
            ok = ", ".join(sorted(CONTAINERS[fmt]))
            raise g.UserError(f"{codec} cannot go into {fmt}; use {ok} for {fmt}")
        enc = pick(codec)
        if enc is None:
            raise g.UserError(f"this ffmpeg build has no {codec} encoder ({', '.join(FAMILIES[codec])}); choose another codec or install a fuller ffmpeg build")
        return Chosen(fmt, codec, enc)
    for family in AUTO_ORDER[fmt]:
        if enc := pick(family):
            return Chosen(fmt, family, enc)
    other = "webm" if fmt == "mp4" else "mp4"
    for family in AUTO_ORDER[other]:
        if enc := pick(family):
            ff.log.warning("no encoder for %s in this ffmpeg build; writing %s (%s) instead", fmt, other, enc)
            return Chosen(other, family, enc)
    raise g.UserError("this ffmpeg build has no usable video encoder (libx264, libx265, libvpx-vp9 or an AV1 encoder)")


def _codec_args(c: Chosen, crf: int, preset: str) -> list[str]:
    if c.encoder == "libx264":
        return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf)]
    if c.encoder == "libx265":
        return ["-c:v", "libx265", "-preset", preset, "-crf", str(crf), "-tag:v", "hvc1", "-x265-params", "log-level=error"]
    if c.encoder == "libvpx-vp9":
        return ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(crf), "-deadline", "good", "-cpu-used", "4", "-row-mt", "1"]
    if c.encoder == "libsvtav1":
        return ["-c:v", "libsvtav1", "-crf", str(crf), "-preset", "8"]
    if c.encoder == "libaom-av1":
        return ["-c:v", "libaom-av1", "-b:v", "0", "-crf", str(crf), "-cpu-used", "6", "-row-mt", "1"]
    return ["-c:v", c.encoder, "-crf", str(crf)]


def to_uint8(frames: torch.Tensor) -> np.ndarray:
    if frames.dtype == torch.uint8:  # a clip some nodes keep as bytes: 0..255 already
        return frames.detach().cpu().numpy()
    return (frames.detach().float().clamp_(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


def even(right: int, bottom: int) -> str:
    """The filter that adds a column or a row where a codec needs even sides: a copy of the last one, not a black line."""
    return f"pad=iw+{right}:ih+{bottom},format=gbrp,fillborders=right={right}:bottom={bottom}:mode=smear"


def encode(ctx: g.Context, frames: torch.Tensor, fps: float, out: Path, *, chosen: Chosen, crf: int, preset: str = "medium",
           pix_fmt: str = "yuv420p", audio: Path | None = None, audio_kbps: int = 192) -> float:
    """Pipe `[F, H, W, 3]` frames into ffmpeg and write `out`. Returns the video length in seconds. Odd sizes get
    one more column or row like the last (4:2:0 needs even ones); audio is muxed and cut to the video length (silence pads a short track)."""
    if not (fps > 0 and math.isfinite(fps)):
        raise g.UserError(f"fps must be positive, got {fps}")
    n, h, w, _ = frames.shape
    if n < 1:
        raise g.UserError("there are no frames to encode")
    if pix_fmt not in ("yuv420p", "yuv444p"):
        raise g.UserError(f"pixel_format must be yuv420p or yuv444p, got {pix_fmt!r}")
    length = n / fps
    argv = [ff.find("ffmpeg"), *ff.BASE, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", f"{fps:.6f}", "-i", "pipe:0"]
    if audio is not None:
        argv += [*ff.INPUT_OPTS, "-i", ff.url(audio)]
    argv += ["-map", "0:v:0"] + (["-map", "1:a:0"] if audio is not None else [])
    if pix_fmt == "yuv420p" and (w % 2 or h % 2):
        argv += ["-vf", even(w % 2, h % 2)]
    argv += [*_codec_args(chosen, crf, preset), "-pix_fmt", pix_fmt]
    if audio is not None:
        argv += ["-af", "apad", "-t", f"{length:.6f}"] + (["-c:a", "aac", "-b:a", f"{audio_kbps}k"] if chosen.container == "mp4" else ["-c:a", "libopus", "-b:a", "160k"])
    argv += (["-movflags", "+faststart"] if chosen.container == "mp4" else []) + ["-f", chosen.container, ff.url(out)]
    per_chunk = max(CHUNK_BYTES // (w * h * 3), 1)
    with ff.Proc(argv, stdin=True, ctx=ctx) as proc:
        for at in range(0, n, per_chunk):
            ctx.check_cancelled()
            if not proc.write(memoryview(np.ascontiguousarray(to_uint8(frames[at : at + per_chunk])))):
                break
            ctx.progress(min(at + per_chunk, n), n, "encode")
        proc.close_stdin()
        proc.finish("encoding the video", ctx)
    return length
