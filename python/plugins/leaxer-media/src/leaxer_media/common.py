"""Pieces shared by the node modules: widgets, mime names, image-value helpers, the temp preview encode."""

from __future__ import annotations

from pathlib import Path

import leaxer as lx
import torch
from PIL import Image

from leaxer_media import ffmpeg as ff
from leaxer_media import video_io as vio

VIDEO_EXTENSIONS = ["mp4", "m4v", "mov", "webm", "mkv", "avi", "gif", "mpg", "mpeg", "ts"]
AUDIO_EXTENSIONS = ["wav", "flac", "mp3", "ogg", "opus", "m4a", "aac", "wma", "mka"]


def widget(kind: str, extensions: list[str]) -> dict:
    """The app's `video` / `audio` / `text_file` widget (contract section 6). The SDK helper is used when it has one; the closed
    widget set of the manifest has the kinds since the core spec change, so the plain declaration dict is emitted otherwise."""
    make = getattr(lx.w, kind, None)
    if make:
        return make(*extensions) if kind == "text_file" else make()
    return {kind: {"extensions": list(extensions)}} if kind == "text_file" else {kind: {}}


def frames_of(value: lx.ImageValue | torch.Tensor, name: str = "frames") -> torch.Tensor:
    t = value.tensor if isinstance(value, lx.ImageValue) else value
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.ndim != 4 or t.shape[-1] < 3:
        raise lx.UserError(f"{name} must be a batch of images [frames, height, width, 3], got {tuple(t.shape)}")
    if t.shape[1] > ff.MAX_SIDE or t.shape[2] > ff.MAX_SIDE:
        raise lx.UserError(f"{name} are {t.shape[2]}x{t.shape[1]}; a side may not exceed {ff.MAX_SIDE} pixels")
    return t[..., :3]


def video_mime(info: ff.MediaInfo) -> str:
    ext = info.path.suffix.lower().lstrip(".")
    names = set(info.format_name.split(","))
    if ext == "webm" or (names == {"matroska", "webm"} and ext == ""):
        return "video/webm"
    if "matroska" in names:
        return "video/x-matroska"
    if "mov" in names:
        return "video/quicktime" if ext == "mov" else "video/mp4"
    if "avi" in names:
        return "video/x-msvideo"
    if "gif" in names:
        return "image/gif"
    return f"video/{ext or 'mp4'}"


def audio_mime(path: Path) -> str:
    return {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg", "ogg": "audio/ogg", "opus": "audio/ogg", "m4a": "audio/mp4",
            "aac": "audio/aac"}.get(path.suffix.lower().lstrip("."), "audio/*")


def poster(ctx: lx.Context, frame: torch.Tensor) -> Path:
    """First-frame PNG, at most 512 px on the long side."""
    img = Image.fromarray(vio.to_uint8(frame), "RGB")
    img.thumbnail((512, 512), Image.Resampling.LANCZOS)
    path = ctx.temp_path(".png")
    img.save(path, "PNG", compress_level=1)
    return path


def encode_preview(ctx: lx.Context, frames: torch.Tensor, fps: float, audio: Path | None, role: str = "preview") -> lx.FileValue:
    """Temp encode of contract section 5.2: mp4 H.264 CRF 20 (veryfast) with AAC 192k, or webm VP9 CRF 32 with Opus
    when the ffmpeg build has no libx264; a poster PNG goes into `meta.poster`."""
    have = ff.encoders()
    if "libx264" in have:
        chosen, crf, preset = vio.Chosen("mp4", "h264", "libx264"), 20, "veryfast"
    elif "libvpx-vp9" in have:
        chosen, crf, preset = vio.Chosen("webm", "vp9", "libvpx-vp9"), 32, "good"
    else:
        chosen, crf, preset = vio.choose("mp4", "auto"), 30, "veryfast"
    out = ctx.temp_path("." + chosen.container)
    try:
        vio.encode(ctx, frames, fps, out, chosen=chosen, crf=crf, preset=preset, audio=audio)
    except BaseException:
        out.unlink(missing_ok=True)
        raise
    info = ff.probe(out)
    meta = ff.file_meta(info, video_mime(info), role=role, poster=str(poster(ctx, frames[0])))
    return ctx.emit_file(out, meta["mime"], meta=meta)
