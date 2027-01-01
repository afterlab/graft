"""LoadAudio, SaveAudio and PreviewAudio."""

from __future__ import annotations

import shutil
from pathlib import Path

import graft as g
from graft import In, Out

from graft_media import audio_io, common, sinks
from graft_media import ffmpeg as ff


def _audio_info(path: Path, ctx: g.Context) -> ff.MediaInfo:
    info = ff.probe(path, ctx)
    if not info.has_audio:
        raise g.UserError(f"{path.name!r} has no audio stream")
    return info


@g.node(
    id="LoadAudio",
    version="1.0",
    title="Load audio (file)",
    deprecated="use Load audio, whose sound every audio node takes (Audio info tells its rate, channels and length)",
    category="audio",
    keywords=["audio file", "import audio", "sound"],
    description="Read an audio file, optionally trimmed to a time range. An untrimmed audio file is passed on as it is; a trimmed one "
                "(or the sound of a video file) becomes a FLAC in the session temp folder.",
    inputs=[
        In("file", "File<audio/*>", widget=g.w.audio()),
        In("start", "Float", default=0.0, min=0.0, step=0.01, description="Start in seconds."),
        In("duration", "Float", default=0.0, min=0.0, step=0.01, description="Length in seconds; 0 = to the end."),
    ],
    outputs=[Out("audio", "File<audio/*>"), Out("sample_rate", "Int"), Out("channels", "Int"), Out("duration", "Float")],
    device="cpu",
)
def load_audio(ctx: g.Context, *, file, start, duration) -> dict:
    src = Path(file.path)
    info = _audio_info(src, ctx)
    start, duration = float(start), float(duration)
    total = info.audio_duration or info.duration
    if start >= total > 0:
        raise g.UserError(f"start ({start:g} s) is beyond the end of the audio ({total:.2f} s)")
    length = max(min(total - start, duration) if duration > 0 else total - start, 0.0)
    if start <= 0 and duration <= 0 and not info.has_video:
        path, mime = src, common.audio_mime(src)
        meta = ff.file_meta(info, mime)
    else:
        path, mime = ctx.temp_path(".flac"), "audio/flac"
        audio_io.extract_flac(ctx, src, path, start=start, duration=duration)
        meta = {"mime": mime, "duration_ms": int(round(length * 1000)), "sample_rate": info.sample_rate, "channels": info.channels, "codec": "flac"}
    return {"audio": ctx.emit_file(path, mime, meta=meta), "sample_rate": info.sample_rate, "channels": info.channels, "duration": float(length)}


@g.node(
    id="SaveAudio",
    version="1.1",
    title="Save audio (file)",
    deprecated="use Save audio, which takes the sound itself",
    category="audio",
    keywords=["export audio", "write audio", "wav"],
    description="Write audio to `<prefix>_NNNNN.<format>` in the output folder: flac and wav are lossless, mp3 and opus follow the quality (0-100).",
    inputs=[
        In("audio", "File<audio/*>"),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        sinks.SAVE_FOLDER,
        In("format", "String", default="flac", choices=list(audio_io.FORMATS)),
        In("quality", "Int", default=80, min=0, max=100, step=1, description="mp3, opus and vorbis only."),
        *audio_io.TAG_INPUTS,
    ],
    outputs=[Out("file", "File<audio/*>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_audio(ctx: g.Context, *, audio, filename_prefix, folder="", format, quality, title="", prompt="", lyrics="", workflow="") -> dict:
    src = Path(audio.path)
    if format not in audio_io.FORMATS:
        raise g.UserError(f"format must be one of {list(audio_io.FORMATS)}, got {format!r}")
    _audio_info(src, ctx)
    ext, mime = audio_io.FORMATS[format]
    audio_io.encode_args(format, quality)  # refuse a missing encoder before a file is created
    path = sinks.output_path(ctx, "SaveAudio", filename_prefix, ext)
    try:
        audio_io.transcode(ctx, src, path, format, int(quality), tags={"title": title, "prompt": prompt, "lyrics": lyrics, "workflow": workflow})
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return {"file": ctx.emit_file(path, mime, meta=ff.file_meta(ff.probe(path, ctx), mime))}


@g.node(
    id="PreviewAudio",
    version="1.0",
    title="Preview audio (file)",
    deprecated="use Preview audio, which takes the sound itself",
    category="preview",
    keywords=["play audio", "listen"],
    description="Show audio in the viewer: wav, flac, mp3 and ogg vorbis are copied to the temp folder as they are, anything else is "
                "transcoded to FLAC so the app can decode it.",
    inputs=[In("audio", "File<audio/*>")],
    outputs=[Out("file", "File<audio/*>")],
    device="cpu",
    cache="none",
    output_node=True,
    writes="session",
)
def preview_audio(ctx: g.Context, *, audio) -> dict:
    src = Path(audio.path)
    info = _audio_info(src, ctx)
    suffix = audio_io.viewer_suffix(info) if not info.has_video else None
    path = ctx.temp_path(suffix or ".flac")
    if suffix:
        shutil.copyfile(src, path)
    else:
        audio_io.extract_flac(ctx, src, path)
    mime = common.audio_mime(path)
    return {"file": ctx.emit_file(path, mime, meta=ff.file_meta(ff.probe(path, ctx), mime, role="preview"))}
