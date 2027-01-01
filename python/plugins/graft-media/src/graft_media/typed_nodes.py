"""Typed twins of the file nodes: Load, Save and Preview for Audio and Video values (graft.AudioValue, graft.VideoValue).
Thin wrappers over the ffmpeg layer, so a model package can save or preview what it makes without file plumbing."""

from __future__ import annotations

import shutil
from pathlib import Path

import graft as g
from graft import In, Out

from graft_media import audio_io, common, sinks, typed_io
from graft_media import ffmpeg as ff
from graft_media import lazy_video as lv
from graft_media import video_formats as vf
from graft_media import video_io as vio

AUDIO_FILE = "File<audio/*>"
VIDEO_FILE = "File<video/*>"


def _audio_file(ctx: g.Context, audio: g.AudioValue, suffix: str = ".flac") -> Path:
    path = ctx.temp_path(suffix)
    typed_io.write_flac(ctx, audio, path)
    return path


@g.node(
    id="LoadAudioClip",
    version="1.0",
    title="Load audio",
    category="audio",
    keywords=["audio value", "audio file", "decode audio"],
    description="Decode an audio file (or the sound of a video file) into an Audio value: float32 samples [1, channels, samples] in -1..1 at the "
                "file's sample rate, or at the rate given. The time range is applied while decoding.",
    inputs=[
        In("file", AUDIO_FILE, widget=g.w.audio()),
        In("start", "Float", default=0.0, min=0.0, step=0.01, description="Start in seconds."),
        In("duration", "Float", default=0.0, min=0.0, step=0.01, description="Length in seconds; 0 = to the end."),
        In("sample_rate", "Int", default=0, min=0, max=384000, step=1, advanced=True, description="Resample to this rate; 0 = the file's rate."),
    ],
    outputs=[Out("audio", "Audio")],
    device="cpu",
)
def load_audio_clip(ctx: g.Context, *, file, start, duration, sample_rate) -> dict:
    return {"audio": typed_io.read_audio(ctx, Path(file.path), start=float(start), duration=float(duration), rate=int(sample_rate))}


@g.node(
    id="SaveAudioClip",
    version="1.1",
    title="Save audio",
    category="audio",
    keywords=["write audio value", "export audio", "flac", "wav"],
    description="Encode an Audio value to `<prefix>_NNNNN.<ext>` in the output folder (FLAC and WAV lossless, MP3 and Opus by quality).",
    inputs=[
        In("audio", "Audio"),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        sinks.SAVE_FOLDER,
        In("format", "String", default="flac", choices=list(audio_io.FORMATS)),
        In("quality", "Int", default=80, min=0, max=100, step=1, description="mp3, opus and vorbis only."),
        *audio_io.TAG_INPUTS,
    ],
    outputs=[Out("file", AUDIO_FILE)],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_audio_clip(ctx: g.Context, *, audio, filename_prefix, folder="", format, quality, title="", prompt="", lyrics="", workflow="") -> dict:
    if format not in audio_io.FORMATS:
        raise g.UserError(f"format must be one of {list(audio_io.FORMATS)}, got {format!r}")
    audio_io.encode_args(format, int(quality))  # refuse a missing encoder before a file is created
    tmp = _audio_file(ctx, audio)
    path = sinks.output_path(ctx, "SaveAudioClip", filename_prefix, audio_io.FORMATS[format][0])
    try:
        audio_io.transcode(ctx, tmp, path, format, int(quality), tags={"title": title, "prompt": prompt, "lyrics": lyrics, "workflow": workflow})
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    finally:
        tmp.unlink(missing_ok=True)
    mime = audio_io.FORMATS[format][1]
    return {"file": ctx.emit_file(path, mime, meta=ff.file_meta(ff.probe(path, ctx), mime))}


@g.node(
    id="PreviewAudioClip",
    version="1.0",
    title="Preview audio",
    category="preview",
    keywords=["play audio value", "listen"],
    description="Show an Audio value in the viewer: it is written as a FLAC in the temp folder, not in the output folder.",
    inputs=[In("audio", "Audio")],
    outputs=[Out("file", AUDIO_FILE)],
    device="cpu",
    cache="none",
    output_node=True,
    writes="session",
)
def preview_audio_clip(ctx: g.Context, *, audio) -> dict:
    path = _audio_file(ctx, audio)
    return {"file": ctx.emit_file(path, "audio/flac", meta=ff.file_meta(ff.probe(path, ctx), "audio/flac", role="preview"))}


@g.node(
    id="LoadVideoClip",
    version="1.1",
    title="Load video",
    category="video",
    keywords=["video value", "decode video", "movie"],
    description="Open a video file as a Video value: frames [frames, height, width, 3] in 0..1, the frame rate, and the matching audio "
                "when the file has any. Range, every nth frame and resize are applied while decoding. Mode lazy (the "
                "default) keeps the frames in the file until a node reads them, so a clip of any length loads at once: Save video "
                "and Preview video stream it with bounded memory, and Split video into chunks cuts it for a Map. Mode memory decodes the "
                "range here (it must fit the memory budget).",
    inputs=[
        In("file", VIDEO_FILE, widget=g.w.video()),
        In("start_frame", "Int", default=0, min=0, step=1, description="First source frame to keep."),
        In("frame_count", "Int", default=0, min=0, step=1, description="Frames to keep after every_nth; 0 = to the end."),
        In("every_nth", "Int", default=1, min=1, step=1, description="Keep one frame out of this many (the fps is divided by it)."),
        In("resize", "String", default="none", choices=["none", "to_width", "to_height", "to_size"]),
        In("width", "Int", default=0, min=0, max=ff.MAX_SIDE, step=1),
        In("height", "Int", default=0, min=0, max=ff.MAX_SIDE, step=1),
        In("force_fps", "Float", label="Force FPS", default=0.0, min=0.0, max=1000.0, advanced=True, description="Resample to this frame rate first; 0 = the source rate."),
        In("mode", "String", default="lazy", choices=["lazy", "memory"],
           description="lazy: frames are read from the file when a node needs them; memory: decode them now."),
    ],
    outputs=[Out("video", "Video")],
    device="cpu",
)
def load_video_clip(ctx: g.Context, *, file, start_frame, frame_count, every_nth, resize, width, height, force_fps, mode="lazy") -> dict:
    src = Path(file.path)
    info = ff.probe(src, ctx)
    req = vio.DecodeRequest(int(start_frame), int(frame_count), int(every_nth), resize, int(width), int(height), float(force_fps))
    if mode not in ("lazy", "memory"):
        raise g.UserError(f"mode must be lazy or memory, got {mode!r}")
    if mode == "lazy":
        lazy = lv.open_clip(src, info, req, ctx)
        if lazy is not None:
            return {"video": lazy}
        ctx.log.info("the length of %s is unknown without decoding it; loading it into memory", src.name)
    frames, fps = vio.decode(ctx, info, req)
    audio = None
    if info.has_audio:
        fps_src = req.force_fps or info.fps or 24.0
        span = frames.shape[0] * req.nth / fps_src
        audio = typed_io.read_audio(ctx, src, start=req.start / fps_src, duration=span if req.count > 0 else 0.0)
    return {"video": g.VideoValue(frames=frames, fps=float(fps), audio=audio)}


def _frames(video: g.VideoValue):
    if video.frames is None:
        raise g.UserError("this video is not loaded into memory; load its frames before saving or previewing it")
    return common.frames_of(video.frames, "video frames")


def _streamed(ctx: g.Context, video: g.VideoValue, whole: bool = False):
    """(frames, reader to close): a video still in its file is streamed block by block (bounded memory), unless the whole
    batch is needed at once (ping-pong)."""
    if lv.is_lazy(video) and not whole:
        reader = video.stream(ctx)  # type: ignore[union-attr]
        return reader, reader
    return _frames(video), None


def _track(ctx: g.Context, video: g.VideoValue) -> Path | None:
    """The sound as a temp FLAC: cut straight from the source file for a lazy video, else encoded from the Audio value."""
    rng = video.audio_range() if isinstance(video, lv.LazyVideo) else None
    if rng is not None:
        path = ctx.temp_path(".flac")
        audio_io.extract_flac(ctx, rng[0], path, start=rng[1], duration=rng[2])
        return path
    return _audio_file(ctx, video.audio) if video.audio is not None else None


@g.node(
    id="SaveVideoClip",
    version="1.0",
    title="Save video",
    category="video",
    keywords=["write video value", "export video", "mp4"],
    description="Encode a Video value to `<prefix>_NNNNN` as mp4, webm, gif, webp, apng or ProRes in the output folder, with its audio track when "
                "the format carries one. fps 0 writes the clip's own rate. A video still in its file (Load video "
                "in mode lazy) is streamed: decoded and encoded block by block, so its length is not limited by memory "
                "(ping_pong needs every frame in memory).",
    inputs=[
        In("video", "Video"),
        In("fps", "Float", label="FPS", default=0.0, min=0.0, max=1000.0, description="Rate written; 0 = the clip's fps (no resampling)."),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        sinks.SAVE_FOLDER,
        In("format", "String", default="mp4", choices=vf.FORMATS),
        In("quality", "Int", default=80, min=0, max=100, step=1, description="100 is visually lossless, 0 the smallest file."),
        In("codec", "String", default="auto", choices=["auto", "h264", "h265", "vp9", "av1"], advanced=True),
        In("pixel_format", "String", default="yuv420p", choices=["yuv420p", "yuv444p"], advanced=True),
        *vf.extra_inputs(),
    ],
    outputs=[Out("file", VIDEO_FILE)],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_video_clip(ctx: g.Context, *, video, fps, filename_prefix, folder="", format, quality, codec, pixel_format, preset, prores_profile, alpha,
                    loop, ping_pong, dither, lossless) -> dict:
    batch, reader = _streamed(ctx, video, whole=bool(ping_pong))
    track = _track(ctx, video)
    opts = vf.Options(format, codec, int(quality), pixel_format, preset, prores_profile, int(loop), bool(ping_pong), dither, bool(lossless))
    try:
        return vf.save(ctx, "SaveVideoClip", batch, float(fps) or float(video.fps), track, alpha, filename_prefix, opts)
    finally:
        if reader is not None:
            reader.close()
        if track is not None:
            track.unlink(missing_ok=True)


@g.node(
    id="PreviewVideoClip",
    version="1.0",
    title="Preview video",
    category="preview",
    keywords=["play video value", "video preview"],
    description="Encode a Video value to a temporary mp4 (or webm) with its audio and a poster frame so the viewer can play it, without saving it.",
    inputs=[In("video", "Video")],
    outputs=[Out("file", VIDEO_FILE)],
    device="cpu",
    cache="none",
    output_node=True,
    writes="session",
)
def preview_video_clip(ctx: g.Context, *, video) -> dict:
    batch, reader = _streamed(ctx, video)
    track = _track(ctx, video)
    try:
        return {"file": common.encode_preview(ctx, batch, float(video.fps), track)}
    finally:
        if reader is not None:
            reader.close()
        if track is not None:
            track.unlink(missing_ok=True)
