"""Video edit nodes: Trim, Concat (cross-fade), Speed, Reverse, Crop and Pad, Overlay, Split scenes, Export timeline."""

from __future__ import annotations

from pathlib import Path

import graft as g
from graft import In, Out

from graft_media import sinks
from graft_media.edit import ops, timeline

@g.node(
    id="TrimVideo",
    version="1.0",
    title="Trim video",
    category="video",
    keywords=["trim", "cut", "cut clip", "in point", "out point", "subclip", "shorten"],
    description="Keep a part of a video: from start to end, in frames or in seconds (end 0 = to the end of the clip). Audio is cut to the same span.",
    inputs=[
        In("video", "Video"),
        In("unit", "String", default="frames", choices=["frames", "seconds"]),
        In("start", "Float", default=0.0, min=0.0, step=1.0, description="First kept frame (or second)."),
        In("end", "Float", default=0.0, min=0.0, step=1.0, description="End of the kept part, exclusive; 0 = to the end."),
    ],
    outputs=[Out("video", "Video"), Out("frame_count", "Int")],
    device="cpu",
)
def trim_video(ctx: g.Context, *, video, unit, start, end) -> dict:
    out = ops.trim(video, float(start), float(end), unit)
    return {"video": out, "frame_count": int(out.frames.shape[0])}


def _gather(video_a, video_b, video_c, video_d, more) -> list:
    clips = [v for v in (video_a, video_b, video_c, video_d) if v is not None]
    clips += list(more or [])
    if not clips:
        raise g.UserError("connect at least one video")
    return clips


CLIP_INPUTS = [
    In("video_a", "Video"),
    In("video_b", "Video", optional=True),
    In("video_c", "Video", optional=True),
    In("video_d", "Video", optional=True),
    In("more", "List<Video>", optional=True, description="More clips after video_d, for example the scenes of Split scenes."),
]


@g.node(
    id="ConcatVideos",
    version="1.0",
    title="Concat videos",
    category="video",
    keywords=["concat", "join", "append", "crossfade", "dissolve", "merge clips", "stitch"],
    description="Join clips one after another at the first clip's size and frame rate (other clips are resampled to that rate and fitted to the size: "
                "contain letterboxes, cover crops, stretch distorts). crossfade_frames dissolves each join over that many frames (the clips overlap, "
                "so the result is shorter by that much per join); the audio cross-fades with it and a clip without audio counts as silence.",
    inputs=[
        *CLIP_INPUTS,
        In("crossfade_frames", "Int", default=0, min=0, max=1000, step=1, description="Frames of dissolve at each join; 0 = hard cut."),
        In("fit", "String", default="contain", choices=["contain", "cover", "stretch"], advanced=True, description="How a clip of another size is fitted."),
    ],
    outputs=[Out("video", "Video"), Out("frame_count", "Int")],
    device="cpu",
)
def concat_videos(ctx: g.Context, *, video_a, video_b=None, video_c=None, video_d=None, more=None, crossfade_frames, fit) -> dict:
    out = ops.concat(_gather(video_a, video_b, video_c, video_d, more), int(crossfade_frames), fit)
    return {"video": out, "frame_count": int(out.frames.shape[0])}


@g.node(
    id="ChangeVideoSpeed",
    version="1.0",
    title="Change video speed",
    category="video",
    keywords=["speed", "slow motion", "fast forward", "time lapse", "retime", "slow down", "speed up"],
    description="Play a video faster (above 1) or slower (below 1) at the same frame rate: frames are dropped or repeated, or blended with smooth_slow "
                "for slow motion. Audio is resampled with the picture (its pitch follows) or dropped.",
    inputs=[
        In("video", "Video"),
        In("speed", "Float", default=2.0, min=0.05, max=32.0, step=0.05, description="2 = twice as fast, 0.5 = half speed."),
        In("smooth_slow", "Bool", default=False, description="Blend neighbouring frames when slowing down instead of repeating them."),
        In("audio", "String", default="follow", choices=["follow", "drop"]),
    ],
    outputs=[Out("video", "Video"), Out("frame_count", "Int")],
    device="cpu",
)
def change_video_speed(ctx: g.Context, *, video, speed, smooth_slow, audio) -> dict:
    out = ops.change_speed(video, float(speed), bool(smooth_slow), audio)
    return {"video": out, "frame_count": int(out.frames.shape[0])}


@g.node(
    id="ReverseVideo",
    version="1.0",
    title="Reverse video",
    category="video",
    keywords=["reverse", "backwards", "rewind"],
    description="Play a video backwards; the audio is reversed with it.",
    inputs=[In("video", "Video")],
    outputs=[Out("video", "Video")],
    device="cpu",
)
def reverse_video(ctx: g.Context, *, video) -> dict:
    return {"video": ops.reverse(video)}


@g.node(
    id="CropPadVideo",
    version="1.0",
    title="Crop and pad video",
    category="video",
    keywords=["crop", "pad", "letterbox", "border", "canvas", "margins"],
    description="Cut pixels off the sides of every frame (crop), then add a border of a colour (pad). Both are in pixels per side.",
    inputs=[
        In("video", "Video"),
        In("crop_left", "Int", default=0, min=0, max=16384, step=1),
        In("crop_top", "Int", default=0, min=0, max=16384, step=1),
        In("crop_right", "Int", default=0, min=0, max=16384, step=1),
        In("crop_bottom", "Int", default=0, min=0, max=16384, step=1),
        In("pad_left", "Int", default=0, min=0, max=16384, step=1),
        In("pad_top", "Int", default=0, min=0, max=16384, step=1),
        In("pad_right", "Int", default=0, min=0, max=16384, step=1),
        In("pad_bottom", "Int", default=0, min=0, max=16384, step=1),
        In("pad_color", "String", default="#000000", description="Hex colour of the padding, like #202020."),
    ],
    outputs=[Out("video", "Video"), Out("width", "Int"), Out("height", "Int")],
    device="cpu",
)
def crop_pad_video(ctx: g.Context, *, video, crop_left, crop_top, crop_right, crop_bottom, pad_left, pad_top, pad_right, pad_bottom, pad_color) -> dict:
    out = ops.crop_pad(video, (int(crop_left), int(crop_top), int(crop_right), int(crop_bottom)),
                       (int(pad_left), int(pad_top), int(pad_right), int(pad_bottom)), pad_color)
    return {"video": out, "width": int(out.frames.shape[2]), "height": int(out.frames.shape[1])}


@g.node(
    id="OverlayVideo",
    version="1.0",
    title="Overlay video",
    category="video",
    keywords=["overlay", "composite", "picture in picture", "pip", "watermark", "logo", "blend", "layer"],
    description="Lay a video or an image over a base video at a pixel position (from the top-left), optionally scaled, with an opacity, a blend mode "
                "and an optional mask (1 = opaque). start_frame sets the base frame it appears on; a still overlay stays on to the end, a video "
                "overlay plays once (or loops). The base audio is kept. Give the overlay as a video or as an image. For single pictures, use Paste image.",
    inputs=[
        In("base", "Video"),
        In("overlay", "Video", optional=True),
        In("overlay_image", "Image", optional=True, description="Used when no overlay video is connected."),
        In("mask", "Mask", optional=True, description="Alpha of the overlay, 1 = opaque (one mask frame per overlay frame, or one for all)."),
        In("x", "Int", default=0, min=-16384, max=16384, step=1, description="Pixels from the left edge (below 0: partly outside)."),
        In("y", "Int", default=0, min=-16384, max=16384, step=1, description="Pixels from the top edge (below 0: partly outside)."),
        In("scale", "Float", default=1.0, min=0.01, max=16.0, step=0.01),
        In("opacity", "Float", default=1.0, min=0.0, max=1.0, step=0.01, description="0 (invisible) to 1 (opaque)."),
        In("blend", "String", default="normal", choices=["normal", "add", "multiply", "screen"]),
        In("start_frame", "Int", default=0, min=0, step=1, description="Frame of the base video at which the overlay begins."),
        In("loop", "Bool", default=False, description="Repeat a video overlay until the end of the base."),
    ],
    outputs=[Out("video", "Video")],
    device="cpu",
)
def overlay_video(ctx: g.Context, *, base, overlay=None, overlay_image=None, mask=None, x, y, scale, opacity, blend, start_frame, loop) -> dict:
    if overlay is not None:
        top = ops.require_frames(overlay, "overlay")
    elif overlay_image is not None:
        top = overlay_image.tensor if overlay_image.tensor.ndim == 4 else overlay_image.tensor.unsqueeze(0)
    else:
        raise g.UserError("connect an overlay video or an overlay image")
    m = None if mask is None else (mask.tensor if mask.tensor.ndim == 3 else mask.tensor.unsqueeze(0))
    if m is not None and m.shape[1:] != top.shape[1:3]:
        raise g.UserError(f"the mask is {m.shape[2]}x{m.shape[1]} but the overlay is {top.shape[2]}x{top.shape[1]}")
    out = ops.overlay(base, top, m, x=int(x), y=int(y), scale=float(scale), opacity=float(opacity), start=int(start_frame), loop=bool(loop), mode=blend)
    return {"video": out}


@g.node(
    id="SplitScenes",
    version="1.0",
    title="Split scenes",
    category="video",
    keywords=["scene detection", "split", "shots", "cuts", "scenes", "detect cuts"],
    description="Cut a video into its shots. A cut is a jump between neighbouring frames (mean difference of 64x64 thumbnails, 0..1) above the "
                "threshold; scenes shorter than min_scene_frames are not split off. Gives the scenes as a list (feed it to Concat videos or Export timeline), "
                "the first frame of each scene and the count. Audio is cut with the picture.",
    inputs=[
        In("video", "Video"),
        In("threshold", "Float", default=0.15, min=0.01, max=1.0, step=0.01, description="Lower finds more cuts."),
        In("min_scene_frames", "Int", default=8, min=1, max=100000, step=1),
    ],
    outputs=[Out("scenes", "List<Video>"), Out("first_frames", "List<Int>"), Out("count", "Int")],
    device="cpu",
)
def split_scenes(ctx: g.Context, *, video, threshold, min_scene_frames) -> dict:
    f = ops.require_frames(video)
    cuts = ops.scene_boundaries(f, float(threshold), int(min_scene_frames))
    scenes = ops.split_at(video, cuts)
    return {"scenes": scenes, "first_frames": [0, *cuts], "count": len(scenes)}


def _clip_info(video: g.VideoValue, index: int) -> timeline.Clip:
    n = int(ops.require_frames(video, f"clip {index + 1}").shape[0])
    src = video.source
    if src is not None:
        start = int(src.start)
        total = None if src.end is None else int(src.end)
        return timeline.Clip(name=Path(src.path).stem or f"Clip {index + 1}", frames=n, start=start, url=Path(src.path).name, source_frames=total)
    return timeline.Clip(name=f"Clip {index + 1}", frames=n)


@g.node(
    id="ExportTimeline",
    version="1.0",
    title="Export timeline",
    category="video",
    keywords=["otio", "opentimelineio", "edl", "cmx 3600", "timeline", "premiere", "resolve", "export edit list"],
    description="Write the clips, in order, as an editing timeline for an editor: OpenTimelineIO (.otio, JSON) and/or a CMX 3600 EDL (.edl). One video track; "
                "a clip loaded from a file points at that file by name (put the files next to the timeline), other clips are listed without media. "
                "transition_frames adds a dissolve at each cut (centred on the cut in OTIO, starting at it in the EDL). Timecode is non-drop, "
                "at the first clip's frame rate (29.97 counts as 30); the EDL starts at 01:00:00:00.",
    inputs=[
        *CLIP_INPUTS,
        In("format", "String", default="both", choices=["both", "otio", "edl"]),
        In("title", "String", default="Graft timeline"),
        In("transition_frames", "Int", default=0, min=0, max=1000, step=1),
        In("filename_prefix", "String", default="timeline", description="May name sub-folders (a/b/name); only plain names are used."),
        sinks.SAVE_FOLDER,
    ],
    outputs=[Out("files", "List<File<text/plain>>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def export_timeline(ctx: g.Context, *, video_a, video_b=None, video_c=None, video_d=None, more=None, format, title, transition_frames, filename_prefix, folder="") -> dict:
    videos = _gather(video_a, video_b, video_c, video_d, more)
    fps = float(videos[0].fps)
    clips = [_clip_info(v, i) for i, v in enumerate(videos)]
    tr = max(0, int(transition_frames))
    files = []
    for ext, text in ((".otio", lambda: timeline.to_otio(clips, fps, title, tr)), (".edl", lambda: timeline.to_edl(clips, fps, title, tr))):
        if format not in ("both", ext[1:]):
            continue
        path = sinks.output_path(ctx, "ExportTimeline", filename_prefix, ext[1:])
        path.write_text(text(), encoding="utf-8")
        mime = "text/plain"
        files.append(ctx.emit_file(path, mime, meta={"mime": mime, "role": "timeline"}))
    return {"files": files}
