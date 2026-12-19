"""Image sequence nodes (Load image sequence, Save image sequence) and timecode nodes (Timecode, Read / Set video timecode)."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.image import encode
from graft_core.image.load import load_frames
from graft_core.image.save import Written, safe_prefix
from graft_core.image.tensors import check_side, rgb_of, to_pil, to_pil_rgba
from graft_media import common, sinks
from graft_media import ffmpeg as ff
from graft_media import video_io as vio
from graft_media.sequences import files as sq
from graft_media.sequences import timecode as tc

FORMATS = {"png": (".png", "image/png"), "tiff": (".tif", "image/tiff"), "jpeg": (".jpg", "image/jpeg"), "webp": (".webp", "image/webp")}
DEEP = ("png", "tiff")


@g.node(
    id="LoadImageSequence",
    version="1.0",
    title="Load image sequence",
    category="image/io",
    keywords=["image sequence", "frame sequence", "frames folder", "png sequence", "tiff sequence", "numbered frames", "shot.0101.png"],
    description="Read frame-numbered image files (shot.0101.png, shot_0101.tif, ...) as a batch of frames and a Video value at the given fps. "
                "Give one frame of the sequence in file (the rest of the set is found next to it), or a pattern path with #### or %04d "
                "where the number goes. first_frame and last_frame are frame numbers, not positions (0 = from the first / to the last "
                "file); step keeps every n-th number. A missing frame number stops the load with the numbers named, unless gaps is "
                "skip (the frame is left out) or hold (the previous frame repeats). All frames must have the same size. The mask is "
                "the files' alpha (1 = opaque, 1 where a file has none). first_number and timecode say where the loaded range "
                "starts, so a Save image sequence after the edit can keep the numbering.",
    inputs=[
        In("file", "File<image/*>", optional=True, description="Any frame of the sequence."),
        In("pattern", "String", default="", description="Alternative to file: a path like /frames/shot.####.png or shot_%04d.tif."),
        In("fps", "Float", label="FPS", default=24.0, min=0.01, max=1000.0, description="Frame rate of the Video output and of the timecode."),
        In("first_frame", "Int", default=0, min=0, step=1, description="First frame number to load; 0 = the first file."),
        In("last_frame", "Int", default=0, min=0, step=1, description="Last frame number to load; 0 = the last file."),
        In("step", "Int", default=1, min=1, step=1, description="Keep one frame number out of this many."),
        In("gaps", "String", default="error", choices=["error", "skip", "hold"], advanced=True, description="What to do with missing frame numbers."),
    ],
    outputs=[Out("images", "Image"), Out("mask", "Mask"), Out("video", "Video"), Out("frame_count", "Int"), Out("first_number", "Int"),
             Out("last_number", "Int"), Out("timecode", "String"), Out("width", "Int"), Out("height", "Int"), Out("missing", "String")],
    device="cpu",
)
def load_image_sequence(ctx: g.Context, *, file=None, pattern="", fps=24.0, first_frame=0, last_frame=0, step=1, gaps="error") -> dict:
    if pattern.strip():
        parts = sq.from_pattern(pattern)
    elif file is not None:
        parts = sq.from_file(Path(file.path))
    else:
        raise g.UserError("give one frame of the sequence in file, or a pattern such as shot.####.png")
    seq = sq.scan(*parts)
    picked, absent = sq.select(seq, int(first_frame), int(last_frame), int(step), gaps)
    fps = float(fps)
    cache: dict[Path, tuple[torch.Tensor, torch.Tensor | None]] = {}
    frames, alphas, size = [], [], None
    for i, (number, path) in enumerate(picked):
        ctx.check_cancelled()
        if path not in cache:
            img, alpha = load_frames(path)
            cache = {path: (img[:1], None if alpha is None else alpha[:1])}
        img, alpha = cache[path]
        shape = tuple(img.shape[1:3])
        if size is None:
            size = shape
            check_side(size[1], size[0], what=path.name)
            if vio.batch_bytes(len(picked), size[1], size[0]) > vio.memory_budget():
                raise g.UserError(f"{len(picked)} frames of {size[1]}x{size[0]} need more memory than the limit "
                                  f"({vio.memory_budget() >> 20} MB). Raise step, narrow first_frame / last_frame, or raise GRAFT_MEDIA_MEMORY_MB.")
        elif shape != size:
            raise g.UserError(f"frame {number} ({path.name}) is {shape[1]}x{shape[0]}; the first frame is {size[1]}x{size[0]}. "
                              f"A sequence needs one size (narrow the range or scale the frames first).")
        frames.append(img[0])
        alphas.append(alpha[0] if alpha is not None else None)
        ctx.progress(i + 1, len(picked), "load")
    images = torch.stack(frames)
    if any(a is not None for a in alphas):
        ones = torch.ones(size)
        mask = torch.stack([a if a is not None else ones for a in alphas])
    else:
        mask = torch.ones(len(frames), *size)
    first, last = picked[0][0], picked[-1][0]
    drop = tc.is_drop_rate(fps)
    return {
        "images": g.ImageValue(images), "mask": g.MaskValue(mask), "video": g.VideoValue(frames=images, fps=fps),
        "frame_count": len(frames), "first_number": int(first), "last_number": int(last), "timecode": tc.to_timecode(first, fps, drop),
        "width": int(size[1]), "height": int(size[0]), "missing": sq.describe(absent) if absent else "",
    }


@g.node(
    id="SaveImageSequence",
    version="1.0",
    title="Save image sequence",
    category="image/io",
    keywords=["image sequence", "frame sequence", "export frames", "png sequence", "tiff sequence", "numbered frames", "render frames"],
    description="Write the frames as frame-numbered files <prefix>.<number>.<ext> in the output folder (the prefix may name sub-folders), "
                "numbered from start_number with padding digits. Unlike Save image the numbers are exactly the ones asked for, so "
                "a sequence loaded with Load image sequence can be written back with the same numbers (give first_number as "
                "start_number). Existing files are never replaced unless overwrite is on (in a folder set here, only files Graft wrote). png and tiff can hold 16 bits per "
                "channel; an alpha mask (1 = opaque) makes png, tiff and webp files transparent (jpeg ignores it). Give a Video "
                "instead of images to write its frames.",
    inputs=[
        In("images", "Image", optional=True),
        In("video", "Video", optional=True, description="Used when images is not connected."),
        In("alpha", "Mask", optional=True, description="Transparency, 1 = opaque."),
        In("filename_prefix", "String", default="graft_seq", description="May name sub-folders (a/b/name); only plain names are used."),
        sinks.SAVE_FOLDER,
        In("format", "String", default="png", choices=list(FORMATS)),
        In("start_number", "Int", default=1001, min=0, max=99999999, step=1, description="Number of the first frame."),
        In("padding", "Int", default=4, min=1, max=8, step=1, description="Digits of the number (zero padded)."),
        In("separator", "String", default=".", choices=[".", "_", ""], advanced=True, description="Between the prefix and the number."),
        In("bit_depth", "String", default="8", choices=["8", "16"], advanced=True, description="16 for png and tiff."),
        In("quality", "Int", default=90, min=1, max=100, step=1, advanced=True, description="jpeg and webp."),
        In("overwrite", "Bool", default=False, advanced=True, description="Replace files that already exist. In a folder set here, only files Graft wrote."),
    ],
    outputs=[Out("first_file", "File<image/*>"), Out("pattern", "String"), Out("frame_count", "Int"), Out("first_number", "Int"), Out("last_number", "Int")],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_image_sequence(ctx: g.Context, *, images=None, video=None, alpha=None, filename_prefix="graft_seq", folder="", format="png", start_number=1001, padding=4,
                        separator=".", bit_depth="8", quality=90, overwrite=False) -> dict:
    if format not in FORMATS:
        raise g.UserError(f"format must be one of {list(FORMATS)}, got {format!r}")
    if images is None:
        if video is None or video.frames is None:
            raise g.UserError("connect images or a video")
        batch = common.frames_of(video.frames)
    else:
        batch = rgb_of(images)
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("Save image sequence is an output node; the host gave it no output folder")
    bits = 16 if str(bit_depth) == "16" else 8
    if bits == 16 and format not in DEEP:
        ctx.log.warning(f"{format} holds 8 bits per channel: bit_depth 16 is ignored (use png or tiff)")
        bits = 8
    n, h, w = int(batch.shape[0]), int(batch.shape[1]), int(batch.shape[2])
    if alpha is not None and format == "jpeg":
        ctx.log.warning("jpeg cannot hold transparency: the alpha mask is ignored")
        alpha = None
    alphas = None
    if alpha is not None:
        a = alpha.tensor if hasattr(alpha, "tensor") else alpha
        if a.ndim == 2:
            a = a.unsqueeze(0)
        if a.shape[0] not in (1, n) or tuple(a.shape[1:]) != (h, w):
            raise g.UserError(f"alpha is {tuple(a.shape)}; it must be one mask or one per frame at {w}x{h}")
        alphas = a.expand(n, h, w)
    sub, stem = safe_prefix(filename_prefix, sink.get("filename_prefix") or "graft")
    folder = Path(sink["output_dir"]) / sub if sub else Path(sink["output_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    ext, mime = FORMATS[format]
    first = int(start_number)
    pad = int(padding)
    if len(str(first + n - 1)) > pad:
        raise g.UserError(f"frame number {first + n - 1} does not fit in {pad} digits; raise padding")
    paths = [folder / f"{stem}{separator}{first + i:0{pad}d}{ext}" for i in range(n)]
    clash = [p.name for p in paths if p.exists()]
    if clash and not overwrite:
        more = f" and {len(clash) - 1} more" if len(clash) > 1 else ""
        raise g.UserError(f"{clash[0]}{more} already exist; change start_number or the prefix, or turn overwrite on")
    ours = Written(ctx, folder)
    ours.check(paths)
    written: list[Path] = []
    try:
        for i, path in enumerate(paths):
            ctx.check_cancelled()
            frame = batch[i]
            al = None if alphas is None else alphas[i]
            if format == "tiff":
                encode.tiff(path, encode.quantize(frame, al, bits))
            elif format == "png" and bits == 16:
                encode.png16(path, encode.quantize(frame, al, 16))
            else:
                img = to_pil(frame) if al is None else to_pil_rgba(frame, al)
                if format == "png":
                    img.save(path, "PNG", compress_level=4)
                elif format == "webp":
                    img.save(path, "WEBP", quality=int(quality), lossless=int(quality) >= 100, method=4)
                else:
                    img.save(path, "JPEG", quality=int(quality), subsampling=0 if int(quality) >= 90 else 2)
            written.append(path)
            ours.add(path)
            ctx.progress(i + 1, n, "write")
    except BaseException:
        for p in written:
            p.unlink(missing_ok=True)
        raise
    token = "#" * pad
    shown = f"{(sub + '/') if sub else ''}{stem}{separator}{token}{ext}"
    return {"first_file": ctx.emit_file(paths[0], mime, meta={"width": w, "height": h, "index": 0}), "pattern": shown, "frame_count": n,
            "first_number": first, "last_number": first + n - 1}


@g.node(
    id="Timecode",
    version="1.0",
    title="Timecode",
    category="video",
    keywords=["timecode", "smpte", "frame number", "drop frame", "hh:mm:ss:ff"],
    description="Convert between a frame count and an SMPTE timecode at a frame rate. mode frame_to_timecode writes the timecode of `frame` "
                "(offset adds a start timecode, for example 01:00:00:00); timecode_to_frame reads `timecode` back into a frame count. "
                "Drop-frame (hh:mm:ss;ff) is for 29.97 and 59.94 fps and is chosen with drop_frame, or by a ';' in the text when reading.",
    inputs=[
        In("mode", "String", default="frame_to_timecode", choices=["frame_to_timecode", "timecode_to_frame"]),
        In("frame", "Int", default=0, min=0, step=1),
        In("timecode", "String", default="00:00:00:00"),
        In("fps", "Float", label="FPS", default=24.0, min=0.01, max=1000.0),
        In("drop_frame", "Bool", default=False, description="Write drop-frame timecode (29.97 and 59.94 fps only)."),
        In("offset", "String", default="00:00:00:00", advanced=True, description="Start timecode added when writing, subtracted when reading."),
    ],
    outputs=[Out("timecode", "String"), Out("frame", "Int")],
    device="cpu",
)
def timecode_node(ctx: g.Context, *, mode, frame, timecode, fps, drop_frame, offset) -> dict:
    fps = float(fps)
    start = tc.parse(offset, fps)[0] if offset.strip() else 0
    if mode == "timecode_to_frame":
        count, _drop = tc.parse(timecode, fps)
        if count < start:
            raise g.UserError(f"{timecode} is before the start timecode {offset}")
        return {"timecode": timecode.strip(), "frame": count - start}
    return {"timecode": tc.to_timecode(int(frame) + start, fps, bool(drop_frame)), "frame": int(frame)}


@g.node(
    id="ReadVideoTimecode",
    version="1.0",
    title="Read video timecode",
    category="video",
    keywords=["timecode", "reel name", "tape name", "start timecode", "video metadata", "tmcd"],
    description="Read the start timecode and the reel name stored in a video file (QuickTime timecode track or timecode / reel_name tags). "
                "Both are empty when the file has none; start_frame is the timecode as a frame count at the file's frame rate.",
    inputs=[In("file", "File<video/*>", widget=g.w.video())],
    outputs=[Out("timecode", "String"), Out("reel_name", "String"), Out("start_frame", "Int"), Out("has_timecode", "Bool")],
    device="cpu",
)
def read_video_timecode(ctx: g.Context, *, file) -> dict:
    tags = tc.read_tags(Path(file.path), ctx)
    start = 0
    if tags.timecode:
        try:
            start = tc.parse(tags.timecode, tags.fps or 24.0)[0]
        except g.UserError:
            start = 0
    return {"timecode": tags.timecode, "reel_name": tags.reel, "start_frame": int(start), "has_timecode": bool(tags.timecode)}


@g.node(
    id="SetVideoTimecode",
    version="1.0",
    title="Set video timecode",
    category="video",
    keywords=["timecode", "reel name", "tape name", "start timecode", "video metadata", "tmcd", "conform"],
    description="Write a start timecode and a reel name into a copy of a video file without re-encoding (the streams are copied). mp4 and mov "
                "get a QuickTime timecode track that editors and EDL tools read (a reel name needs QuickTime, so an mp4 with a reel name is written as .mov); other containers get the tags. An empty field keeps what "
                "the file already has. Output: <prefix>_NNNNN.<same extension>.",
    inputs=[
        In("file", "File<video/*>", widget=g.w.video()),
        In("timecode", "String", default="01:00:00:00", description="hh:mm:ss:ff, or hh:mm:ss;ff for drop-frame; empty keeps the file's."),
        In("reel_name", "String", default="", description="Tape / reel name (up to 64 characters); empty keeps the file's."),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        sinks.SAVE_FOLDER,
    ],
    outputs=[Out("file", "File<video/*>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def set_video_timecode(ctx: g.Context, *, file, timecode, reel_name, filename_prefix, folder="") -> dict:
    src = Path(file.path)
    info = ff.probe(src, ctx)
    if not info.has_video:
        raise g.UserError(f"{src.name!r} has no video stream")
    if timecode.strip():
        tc.parse(timecode, info.fps or 24.0)
    reel = tc.clean_reel(reel_name)
    if not timecode.strip() and not reel:
        raise g.UserError("give a timecode or a reel name to write")
    ext = src.suffix.lower().lstrip(".") or "mp4"
    if reel and ext in ("mp4", "m4v"):
        ext = "mov"  # the mp4 muxer drops the reel name; QuickTime keeps it and takes the same streams
    path = sinks.output_path(ctx, "SetVideoTimecode", filename_prefix, ext)
    argv = [ff.find("ffmpeg"), *ff.BASE, "-y", *ff.INPUT_OPTS, "-i", ff.url(src), "-map", "0", "-c", "copy", "-map_metadata", "0"]
    if timecode.strip():
        argv += ["-metadata:s:v:0", f"timecode={timecode.strip()}"]
    if reel:
        argv += ["-metadata:s:v:0", f"reel_name={reel}"]
    argv += [ff.url(path)]
    try:
        ff.run(argv, "writing the timecode (the container may not hold these streams)", ctx)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    out = ff.probe(path, ctx)
    mime = common.video_mime(out)
    return {"file": ctx.emit_file(path, mime, meta=ff.file_meta(out, mime))}
