"""Subtitle nodes: LoadSubtitles, SaveSubtitles and MuxSubtitles (soft subtitles into a video file, no re-encoding).
Cues travel between nodes as one JSON string (see formats.py), the same string Whisper speech to text writes."""

from __future__ import annotations

from pathlib import Path

import graft as g
from graft import In, Out

from graft_media import ffmpeg as ff
from graft_media import common, sinks
from graft_media.subtitles import formats as fmt

SUBTITLE_EXTENSIONS = ["srt", "vtt"]
MAX_BYTES = 16 * 1024 * 1024
CUES_INPUT = "String"


def _cues(text: str) -> list:
    try:
        return fmt.loads(text)
    except fmt.SubtitleError as exc:
        raise g.UserError(f"subtitles: {exc}") from None


@g.node(
    id="LoadSubtitles",
    version="1.0",
    title="Load subtitles",
    category="video/subtitles",
    keywords=["srt", "vtt", "webvtt", "captions", "subtitle file", "cues", "transcript"],
    description="Read an SRT or WebVTT file into cues. The cues output is the JSON string subtitle nodes pass around; text is every cue "
                "one after another; segments, starts and ends hold one entry per cue, so a Map node can run a subgraph on each cue. "
                "offset moves every time by that many seconds.",
    inputs=[
        In("file", "File<text/*>", widget=g.w.text_file(*SUBTITLE_EXTENSIONS), extensions=SUBTITLE_EXTENSIONS),
        In("offset", "Float", default=0.0, min=-3600.0, max=3600.0, step=0.01, description="Seconds added to every time (negative = earlier)."),
    ],
    outputs=[Out("cues", CUES_INPUT), Out("text", "String"), Out("segments", "List<String>"), Out("starts", "List<Float>"),
             Out("ends", "List<Float>")],
    device="cpu",
)
def load_subtitles(ctx: g.Context, *, file, offset) -> dict:
    path = Path(file.path)
    if not path.is_file():
        raise g.UserError(f"subtitle file {path.name!r} does not exist")
    if path.stat().st_size > MAX_BYTES:
        raise g.UserError(f"subtitle file {path.name!r} is larger than {MAX_BYTES >> 20} MiB")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    cues = _cues(text)
    if not cues:
        raise g.UserError(f"{path.name!r} has no subtitle cues (is it an SRT or WebVTT file?)")
    if offset:
        cues = fmt.shift(cues, float(offset))
    return _outputs(cues)


def _outputs(cues: list) -> dict:
    return {"cues": fmt.dumps(cues), "text": "\n".join(c["text"].replace("\n", " ") for c in cues),
            "segments": [c["text"] for c in cues], "starts": [float(c["start"]) for c in cues], "ends": [float(c["end"]) for c in cues]}


@g.node(
    id="SaveSubtitles",
    version="1.0",
    title="Save subtitles",
    category="video/subtitles",
    keywords=["write srt", "export vtt", "captions", "subtitle file", "save transcript"],
    description="Write cues to <prefix>_NNNNN.srt or .vtt in the output folder.",
    inputs=[
        In("cues", CUES_INPUT, description="Cues JSON, as from Whisper or Load subtitles (an SRT or WebVTT text works too)."),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        sinks.SAVE_FOLDER,
        In("format", "String", default="srt", choices=SUBTITLE_EXTENSIONS),
    ],
    outputs=[Out("file", "File<text/*>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_subtitles(ctx: g.Context, *, cues, filename_prefix, folder="", format) -> dict:
    items = _cues(cues)
    if not any(c["text"].strip() for c in items):
        raise g.UserError("subtitles: there is no text to save")
    path = sinks.output_path(ctx, "SaveSubtitles", filename_prefix, format)
    try:
        path.write_text(fmt.format_cues(items, format), encoding="utf-8", newline="\n")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    mime = "text/vtt" if format == "vtt" else "application/x-subrip"
    return {"file": ctx.emit_file(path, mime, meta={"mime": mime, "cues": len(items)})}


CONTAINERS = {"mp4": ("mp4", "mov_text", "srt"), "mkv": ("mkv", "srt", "srt"), "webm": ("webm", "webvtt", "vtt")}


def pick_container(choice: str, source: Path) -> str:
    """mp4, mkv or webm: the choice, or with auto the source's own container (mp4/mov/m4v -> mp4, webm -> webm, anything else -> mkv)."""
    if choice != "auto":
        return choice
    suffix = source.suffix.lower()
    return "mp4" if suffix in (".mp4", ".m4v", ".mov") else "webm" if suffix == ".webm" else "mkv"


def mux_args(src_url: str, subs_url: str, out_url: str, container: str, language: str, title: str) -> list[str]:
    """The ffmpeg command: video and audio copied, the subtitles added as one soft track (switched on by default)."""
    ext, codec, _ = CONTAINERS[container]
    meta = ["-metadata:s:s:0", f"language={language}"] + (["-metadata:s:s:0", f"title={title}"] if title else [])
    return [ff.find("ffmpeg"), *ff.BASE, "-y", *ff.INPUT_OPTS, "-i", src_url, *ff.INPUT_OPTS, "-i", subs_url,
            "-map", "0:v?", "-map", "0:a?", "-map", "1:0", "-c:v", "copy", "-c:a", "copy", "-c:s", codec, *meta,
            "-disposition:s:0", "default", "-f", {"mp4": "mp4", "mkv": "matroska", "webm": "webm"}[container], out_url]


@g.node(
    id="MuxSubtitles",
    version="1.0",
    title="Add soft subtitles",
    category="video/subtitles",
    keywords=["mux subtitles", "embed subtitles", "soft subs", "closed captions", "mov_text", "add captions to video"],
    description="Add the cues to a video file as a selectable subtitle track (soft subtitles). Picture and sound are copied without "
                "re-encoding. mp4 stores them as mov_text, mkv as SRT, webm as WebVTT; auto keeps the source's container "
                "(mp4/mov -> mp4, webm -> webm, anything else -> mkv). Subtitle tracks the source already has are dropped. "
                "Use the burn-in node for subtitles drawn into the picture.",
    inputs=[
        In("video", "File<video/*>"),
        In("cues", CUES_INPUT, description="Cues JSON, as from Whisper or Load subtitles (an SRT or WebVTT text works too)."),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        sinks.SAVE_FOLDER,
        In("container", "String", default="auto", choices=["auto", *CONTAINERS]),
        In("language", "String", default="eng", description="Three-letter language code of the track (eng, deu, jpn...)."),
        In("title", "String", default="", advanced=True, description="Track name shown by players."),
    ],
    outputs=[Out("file", "File<video/*>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def mux_subtitles(ctx: g.Context, *, video, cues, filename_prefix, folder="", container, language, title) -> dict:
    items = _cues(cues)
    if not any(c["text"].strip() for c in items):
        raise g.UserError("subtitles: there is no text to add")
    src = Path(video.path)
    info = ff.probe(src, ctx)
    if not info.has_video and not info.has_audio:
        raise g.UserError(f"{src.name!r} has no picture or sound to add subtitles to")
    box = pick_container(container, src)
    ext, _, subs_ext = CONTAINERS[box]
    code = "".join(ch for ch in (language or "eng").lower() if ch.isalpha())[:3] or "eng"
    subs = ctx.temp_path("." + subs_ext)
    subs.write_text(fmt.format_cues(items, subs_ext), encoding="utf-8", newline="\n")
    path = sinks.output_path(ctx, "MuxSubtitles", filename_prefix, ext)
    try:
        ff.run(mux_args(ff.url(src), ff.url(subs), ff.url(path), box, code, title.strip()), "adding the subtitle track", ctx)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    finally:
        subs.unlink(missing_ok=True)
    out = ff.probe(path, ctx)
    mime = common.video_mime(out)
    return {"file": ctx.emit_file(path, mime, meta=ff.file_meta(out, mime))}
