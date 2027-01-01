"""LoadVideo, SaveVideo and PreviewVideo."""

from __future__ import annotations

from pathlib import Path

import graft as g
from graft import In, Out

from graft_media import audio_io, common, sinks
from graft_media import ffmpeg as ff
from graft_media import lazy_video as lv
from graft_media import video_formats as vf
from graft_media import video_io as vio

SILENT_RATE = 44100


@g.node(
    id="LoadVideo",
    version="1.1",
    title="Load video (file)",
    deprecated="use Load video, then Video frames for its pictures, frame rate and sound",
    category="video",
    keywords=["VHS_LoadVideo", "load video", "video file", "movie", "mp4"],
    description="Decode a video file (ffmpeg) into a batch of frames. The frame range (start, count, every nth frame) and a resize are applied "
                "while decoding; fps is the source fps divided by every_nth (or the forced fps). The audio output is the matching time range "
                "as FLAC, or a silent track of the same length when the file has no audio (has_audio is false). A batch above the memory "
                "budget is refused with a message naming every_nth, frame_count and resize. The video output is the same range as a "
                "Video value that stays in the file (Split video into chunks processes a long clip with it); with load_frames off "
                "only the first frame is decoded into frames, so a clip of any length loads.",
    inputs=[
        In("file", "File<video/*>", widget=g.w.video()),
        In("start_frame", "Int", default=0, min=0, step=1, description="First source frame to keep."),
        In("frame_count", "Int", default=0, min=0, step=1, description="Frames to keep after every_nth; 0 = to the end."),
        In("every_nth", "Int", default=1, min=1, step=1, description="Keep one frame out of this many (the output fps is divided by it)."),
        In("resize", "String", default="none", choices=["none", "to_width", "to_height", "to_size"]),
        In("width", "Int", default=0, min=0, max=ff.MAX_SIDE, step=1, description="Target width for to_width / to_size (0 on to_size keeps the aspect)."),
        In("height", "Int", default=0, min=0, max=ff.MAX_SIDE, step=1, description="Target height for to_height / to_size."),
        In("force_fps", "Float", label="Force FPS", default=0.0, min=0.0, max=1000.0, advanced=True, description="Resample to this frame rate before the range is cut; 0 = the source rate."),
        In("load_frames", "Bool", default=True, description="Decode the frames output; off = only the first frame (use the video output for a long clip)."),
    ],
    outputs=[Out("frames", "Image"), Out("fps", "Float", label="FPS"), Out("frame_count", "Int"), Out("width", "Int"), Out("height", "Int"),
             Out("duration", "Float"), Out("audio", "File<audio/*>"), Out("has_audio", "Bool"), Out("source", "File<video/*>"),
             Out("video", "Video")],
    device="cpu",
)
def load_video(ctx: g.Context, *, file, start_frame, frame_count, every_nth, resize, width, height, force_fps, load_frames=True) -> dict:
    src = Path(file.path)
    info = ff.probe(src, ctx)
    req = vio.DecodeRequest(int(start_frame), int(frame_count), int(every_nth), resize, int(width), int(height), float(force_fps))
    lazy = lv.open_clip(src, info, req, ctx)
    if load_frames or lazy is None:
        frames, fps = vio.decode(ctx, info, req)
        if lazy is not None:
            lazy.frames = frames  # the video output shares the decoded frames
        video = lazy if lazy is not None else g.VideoValue(frames=frames, fps=float(fps))
        n, h, w, _ = frames.shape
    else:
        reader = lazy.stream(ctx)
        try:
            frames = reader[0:1]
        finally:
            reader.close()
        video, fps, n, h, w = lazy, lazy.fps, lazy.frame_count, lazy.height, lazy.width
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
        "frames": g.ImageValue(frames), "fps": float(fps), "frame_count": int(n), "width": int(w), "height": int(h), "duration": float(span),
        "audio": ctx.emit_file(audio_path, "audio/flac", meta=audio_meta), "has_audio": bool(info.has_audio),
        "source": ctx.emit_file(src, common.video_mime(info), meta=ff.file_meta(info, common.video_mime(info))),
        "video": video,
    }


@g.node(
    id="SaveVideo",
    version="1.0",
    title="Save video (file)",
    deprecated="use Video from frames, then Save video",
    category="video",
    keywords=["VHS_VideoCombine", "video combine", "export video", "write video", "mp4"],
    description="Encode the frames to `<prefix>_NNNNN.<ext>` in the output folder (ffmpeg): mp4 (H.264 yuv420p with fast start, H.265 or AV1 when "
                "the build has them), webm (VP9), animated gif, animated webp, apng, or ProRes in a mov (alpha plane with 4444 and an alpha mask). "
                "Quality 0-100 maps to CRF per codec (80 = CRF 25 for H.264, 27 for VP9). Odd sizes are padded to even. fps only sets the rate "
                "written (no resampling). Audio is muxed for mp4, webm and prores and left out, with a note, for gif, webp and apng. "
                "ping_pong appends the frames reversed (2n-2 frames); loop sets the play count of gif, webp and apng. A preset picks "
                "a ready-made delivery format.",
    inputs=[
        In("frames", "Image"),
        In("fps", "Float", label="FPS", default=24.0, min=0.01, max=1000.0),
        In("audio", "File<audio/*>", optional=True),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        sinks.SAVE_FOLDER,
        In("format", "String", default="mp4", choices=vf.FORMATS),
        In("quality", "Int", default=80, min=0, max=100, step=1, description="100 is visually lossless, 0 the smallest file."),
        In("codec", "String", default="auto", choices=["auto", "h264", "h265", "vp9", "av1"], advanced=True),
        In("pixel_format", "String", default="yuv420p", choices=["yuv420p", "yuv444p"], advanced=True),
        *vf.extra_inputs(),
    ],
    outputs=[Out("file", "File<video/*>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_video(ctx: g.Context, *, frames, fps, audio, filename_prefix, folder="", format, quality, codec, pixel_format, preset, prores_profile, alpha,
               loop, ping_pong, dither, lossless) -> dict:
    opts = vf.Options(format, codec, int(quality), pixel_format, preset, prores_profile, int(loop), bool(ping_pong), dither, bool(lossless))
    return vf.save(ctx, "SaveVideo", common.frames_of(frames), float(fps), Path(audio.path) if audio is not None else None, alpha, filename_prefix, opts)


@g.node(
    id="RemuxVideo",
    version="1.0",
    title="Remux video",
    category="video",
    keywords=["change container", "mkv to mp4", "stream copy", "no re-encode", "trim without re-encoding", "replace audio"],
    description="Copy a video file into another container (mp4, mov, mkv, webm) without re-encoding the picture: no quality loss and fast. "
                "The source sound is copied, dropped, or replaced by an audio file (encoded to AAC, Opus for webm). A start or duration "
                "cuts at the keyframe before it. A codec the container cannot hold is refused; use Save video to re-encode.",
    inputs=[
        In("file", "File<video/*>", widget=g.w.video()),
        In("filename_prefix", "String", default="graft_remux", description="May name sub-folders (a/b/name); only plain names are used."),
        sinks.SAVE_FOLDER,
        In("format", "String", default="mp4", choices=vf.REMUX_FORMATS),
        In("start", "Float", default=0.0, min=0.0, step=0.01, description="Seconds to skip at the start (cuts at the keyframe before it)."),
        In("duration", "Float", default=0.0, min=0.0, step=0.01, description="Seconds to keep; 0 = to the end."),
        In("drop_audio", "Bool", default=False, description="Leave the sound out."),
        In("audio", "File<audio/*>", optional=True, description="Replace the sound with this file."),
    ],
    outputs=[Out("file", "File<video/*>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def remux_video(ctx: g.Context, *, file, filename_prefix, folder="", format, start, duration, drop_audio, audio) -> dict:
    src = ff.check_input(Path(file.path), "video")
    path = sinks.output_path(ctx, "RemuxVideo", filename_prefix, format)
    try:
        vf.remux(ctx, src, path, format, start=float(start), duration=float(duration), drop_audio=bool(drop_audio),
                 audio=Path(audio.path) if audio is not None else None)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    info = ff.probe(path, ctx)
    mime = common.video_mime(info)
    return {"file": ctx.emit_file(path, mime, meta=ff.file_meta(info, mime))}


@g.node(
    id="PreviewVideo",
    version="1.0",
    title="Preview video (file)",
    deprecated="use Video from frames, then Preview video",
    category="preview",
    keywords=["play video", "video preview"],
    description="Encode the frames to a temporary mp4 (H.264, or webm VP9 when the build has no libx264) with an optional audio track and a "
                "poster frame, so the viewer can play them without saving to the output folder.",
    inputs=[In("frames", "Image"), In("fps", "Float", label="FPS", default=24.0, min=0.01, max=1000.0), In("audio", "File<audio/*>", optional=True)],
    outputs=[Out("file", "File<video/*>")],
    device="cpu",
    cache="none",
    output_node=True,
    writes="session",
)
def preview_video(ctx: g.Context, *, frames, fps, audio) -> dict:
    batch = common.frames_of(frames)
    return {"file": common.encode_preview(ctx, batch, float(fps), Path(audio.path) if audio is not None else None)}
