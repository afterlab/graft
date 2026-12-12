"""LoadVideo, SaveVideo and PreviewVideo."""

from __future__ import annotations

from pathlib import Path

import graft as lx
from graft import In, Out

from graft_media import audio_io, common, sinks
from graft_media import ffmpeg as ff
from graft_media import video_io as vio

SILENT_RATE = 44100


@lx.node(
    id="LoadVideo",
    version="1.0",
    title="Load video",
    category="video",
    keywords=["VHS_LoadVideo", "load video", "video file", "movie", "mp4"],
    description="Decode a video file (ffmpeg) into a batch of frames. The frame range (start, count, every nth frame) and a resize are applied "
                "while decoding; fps is the source fps divided by every_nth (or the forced fps). The audio output is the matching time range "
                "as FLAC, or a silent track of the same length when the file has no audio (has_audio is false). A batch above the memory "
                "budget is refused with a message naming every_nth, frame_count and resize.",
    inputs=[
        In("file", "File<video/*>", widget=lx.w.video()),
        In("start_frame", "Int", default=0, min=0, step=1, description="First source frame to keep."),
        In("frame_count", "Int", default=0, min=0, step=1, description="Frames to keep after every_nth; 0 = to the end."),
        In("every_nth", "Int", default=1, min=1, step=1, description="Keep one frame out of this many (the output fps is divided by it)."),
        In("resize", "String", default="none", choices=["none", "to_width", "to_height", "to_size"]),
        In("width", "Int", default=0, min=0, max=ff.MAX_SIDE, step=1, description="Target width for to_width / to_size (0 on to_size keeps the aspect)."),
        In("height", "Int", default=0, min=0, max=ff.MAX_SIDE, step=1, description="Target height for to_height / to_size."),
        In("force_fps", "Float", label="Force FPS", default=0.0, min=0.0, max=1000.0, advanced=True, description="Resample to this frame rate before the range is cut; 0 = the source rate."),
    ],
    outputs=[Out("frames", "Image"), Out("fps", "Float", label="FPS"), Out("frame_count", "Int"), Out("width", "Int"), Out("height", "Int"),
             Out("duration", "Float"), Out("audio", "File<audio/*>"), Out("has_audio", "Bool"), Out("source", "File<video/*>")],
    device="cpu",
)
def load_video(ctx: lx.Context, *, file, start_frame, frame_count, every_nth, resize, width, height, force_fps) -> dict:
    src = Path(file.path)
    info = ff.probe(src)
    req = vio.DecodeRequest(int(start_frame), int(frame_count), int(every_nth), resize, int(width), int(height), float(force_fps))
    frames, fps = vio.decode(ctx, info, req)
    n, h, w, _ = frames.shape
    fps_src = req.force_fps or info.fps or 24.0
    span = n * req.nth / fps_src  # seconds of source the kept frames stand for
    start_s = req.start / fps_src
    audio_path = ctx.temp_path(".flac")
    if info.has_audio:
        audio_io.extract_flac(ctx, src, audio_path, start=start_s, duration=span if req.count > 0 else 0.0)
        rate, channels = info.sample_rate, info.channels
    else:
        audio_io.silent_flac(ctx, audio_path, span, sample_rate=SILENT_RATE)
        rate, channels = SILENT_RATE, 2
    audio_meta = {"mime": "audio/flac", "duration_ms": int(round(span * 1000)), "sample_rate": rate, "channels": channels, "codec": "flac", "has_audio": info.has_audio}
    return {
        "frames": lx.ImageValue(frames), "fps": float(fps), "frame_count": int(n), "width": int(w), "height": int(h), "duration": float(span),
        "audio": ctx.emit_file(audio_path, "audio/flac", meta=audio_meta), "has_audio": bool(info.has_audio),
        "source": ctx.emit_file(src, common.video_mime(info), meta=ff.file_meta(info, common.video_mime(info))),
    }


@lx.node(
    id="SaveVideo",
    version="1.0",
    title="Save video",
    category="video",
    keywords=["VHS_VideoCombine", "video combine", "export video", "write video", "mp4"],
    description="Encode the frames to `<prefix>_NNNNN.mp4` or `.webm` in the output folder (ffmpeg: H.264 yuv420p with fast start, "
                "or VP9; H.265 and AV1 when the build has them). Quality 0-100 maps to CRF per codec (80 = CRF 25 for H.264, 27 for VP9). "
                "Odd sizes are padded to even. An audio track is muxed (AAC in mp4, Opus in webm) and cut to the video length.",
    inputs=[
        In("frames", "Image"),
        In("fps", "Float", label="FPS", default=24.0, min=0.01, max=1000.0),
        In("audio", "File<audio/*>", optional=True),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        In("format", "String", default="mp4", choices=["mp4", "webm"]),
        In("quality", "Int", default=80, min=0, max=100, step=1, description="100 is visually lossless, 0 the smallest file."),
        In("codec", "String", default="auto", choices=["auto", "h264", "h265", "vp9", "av1"], advanced=True),
        In("pixel_format", "String", default="yuv420p", choices=["yuv420p", "yuv444p"], advanced=True),
    ],
    outputs=[Out("file", "File<video/*>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_video(ctx: lx.Context, *, frames, fps, audio, filename_prefix, format, quality, codec, pixel_format) -> dict:
    batch = common.frames_of(frames)
    chosen = vio.choose(format, codec)
    path = sinks.output_path(ctx, "SaveVideo", filename_prefix, chosen.container)
    try:
        vio.encode(ctx, batch, float(fps), path, chosen=chosen, crf=vio.crf_for(chosen.family, quality), pix_fmt=pixel_format,
                   audio=Path(audio.path) if audio is not None else None)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    info = ff.probe(path)
    mime = common.video_mime(info)
    return {"file": ctx.emit_file(path, mime, meta=ff.file_meta(info, mime, codec=chosen.encoder))}


@lx.node(
    id="PreviewVideo",
    version="1.0",
    title="Preview video",
    category="preview",
    keywords=["play video", "video preview"],
    description="Encode the frames to a temporary mp4 (H.264, or webm VP9 when the build has no libx264) with an optional audio track and a "
                "poster frame, so the viewer can play them without saving to the output folder.",
    inputs=[In("frames", "Image"), In("fps", "Float", label="FPS", default=24.0, min=0.01, max=1000.0), In("audio", "File<audio/*>", optional=True)],
    outputs=[Out("file", "File<video/*>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def preview_video(ctx: lx.Context, *, frames, fps, audio) -> dict:
    batch = common.frames_of(frames)
    return {"file": common.encode_preview(ctx, batch, float(fps), Path(audio.path) if audio is not None else None)}
