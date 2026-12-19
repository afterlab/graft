"""Long videos in chunks: Split video into chunks, Save video chunk and Join video chunks.

A long clip (a lazy Video from Load video clip, or the video output of Load video) is cut into chunks of a fixed number
of frames; a Map over the chunks processes each one on its own (only that chunk's frames are decoded), Save video chunk
writes each processed chunk into the job folder as soon as it finishes, and Join video chunks concatenates the segments
without re-encoding and puts the source sound back. A run that stops leaves the finished chunks behind: the next run
of the same graph skips them (Split gives only the chunks still to do), so it resumes from the last finished chunk.
"""

from __future__ import annotations

import os
from pathlib import Path

import graft as g
from graft import In, Out

from graft_media import chunks as jobs
from graft_media import common, sinks, typed_io
from graft_media import ffmpeg as ff
from graft_media import lazy_video as lv
from graft_media import video_formats as vf
from graft_media import video_io as vio

VIDEO_FILE = "File<video/*>"
CHUNK_FORMATS = {"mp4": "mp4", "webm": "webm", "prores": "mov"}


def _fps(video: g.VideoValue) -> float:
    if video.fps_num and video.fps_den:
        return video.fps_num / video.fps_den
    return float(video.fps)


def _count(video: g.VideoValue) -> int:
    if isinstance(video, lv.LazyVideo):
        return video.frame_count if not video.loaded else int(video.frames.shape[0])
    if video.frames is None:
        raise g.UserError("this video has neither frames nor a file it can be read from")
    return int(video.frames.shape[0])


def _slice(video: g.VideoValue, first: int, end: int) -> g.VideoValue:
    """Frames first .. end of a video: a lazy value stays lazy (nothing is decoded), an in-memory one is a view."""
    if lv.is_lazy(video):
        return video.sub(first, end)  # type: ignore[union-attr]
    fps = _fps(video)
    audio = None
    if video.audio is not None:
        w = video.audio.waveform
        rate = int(video.audio.sample_rate)
        a, b = round(first * rate / fps), round(end * rate / fps)
        audio = g.AudioValue(waveform=w[..., a:b], sample_rate=rate, labels=video.audio.labels)
    return g.VideoValue(frames=video.frames[first:end], fps=video.fps, audio=audio, fps_num=video.fps_num, fps_den=video.fps_den)


@g.node(
    id="SplitVideoChunks",
    version="1.0",
    title="Split video into chunks",
    category="video",
    keywords=["long video", "chunked video", "process long clip", "resume video", "segments", "batch frames"],
    description="Cut a video into chunks of chunk_frames frames for a Map: each chunk is a Video of its own whose frames are read from the "
                "file only when the chunk is processed, so a clip of any length goes through the graph with the memory of one chunk. "
                "Overlap leads each chunk in with that many frames of the one before (context for temporal models; Save video chunk "
                "drops them). The job folder <outputs>/<job>-chunks keeps the plan and the finished chunks; with resume on, the chunks "
                "already saved are left out of the lists, so a stopped run carries on where it ended. Change the processing and the "
                "finished chunks stay as they were: turn resume off once (or use another job name) to redo them.",
    inputs=[
        In("video", "Video"),
        In("chunk_frames", "Int", default=120, min=1, max=100000, step=1, description="Frames per chunk (the last one is shorter)."),
        In("overlap", "Int", default=0, min=0, max=10000, step=1, description="Frames of the previous chunk each chunk starts with; dropped when it is saved."),
        In("job", "String", default="", description="Name of the job folder in the output folder (a/b/name allowed); empty = the video file's name."),
        In("resume", "Bool", default=True, description="Skip the chunks a previous run of the same job already saved; off starts the job over."),
    ],
    outputs=[Out("chunks", "List<Video>"), Out("indexes", "List<Int>"), Out("job", "String"), Out("total", "Int"), Out("remaining", "Int")],
    device="cpu",
    cache="none",
)
def split_video_chunks(ctx: g.Context, *, video, chunk_frames, overlap, job, resume) -> dict:
    total = _count(video)
    pieces = jobs.plan_pieces(total, int(chunk_frames), int(overlap))
    lazy = isinstance(video, lv.LazyVideo)
    if lazy:
        signature = {"source": video.identity()}  # type: ignore[union-attr]
        name = Path(video.source.path).stem  # type: ignore[union-attr]
    else:
        signature = {"frames": jobs.frames_digest(video.frames)}
        name = "video"
    fps = _fps(video)
    signature.update(frames=total, fps=round(fps, 6))
    folder = jobs.job_dir(jobs.outputs_dir(ctx), str(job).strip() or name)
    audio: dict | None = None
    rng = video.audio_range() if lazy else None  # type: ignore[union-attr]
    if rng is not None:  # the sound stays in the source file; Join cuts the same range from it
        audio = {"path": str(rng[0].resolve()), "start": rng[1], "duration": rng[2]}
    elif (video.audio_present if lazy else video.audio is not None):  # type: ignore[union-attr]
        audio = {"file": "audio.flac"}
    plan, done = jobs.open_job(folder, signature, pieces, {"fps": fps, "audio": audio, "name": name}, bool(resume))
    if audio is not None and "file" in audio and not (folder / audio["file"]).is_file():
        typed_io.write_flac(ctx, video.audio, folder / audio["file"])
    todo = [p for p in pieces if p.index not in done]
    ctx.log.info("%d chunks of up to %d frames (%d frames in all); %d already finished, %d to do; job folder %s",
                 len(pieces), int(chunk_frames), total, len(done), len(todo), folder.name)
    return {"chunks": [_slice(video, p.start, p.end) for p in todo], "indexes": [p.index for p in todo], "job": str(folder),
            "total": len(pieces), "remaining": len(todo)}


@g.node(
    id="SaveVideoChunk",
    version="1.0",
    title="Save video chunk",
    category="video",
    keywords=["write chunk", "long video", "resume video"],
    description="Write one processed chunk of Split video into chunks into its job folder (inside the Map): the overlap frames are dropped "
                "(scaled when the processing changed the frame count), the segment is encoded without sound and marked finished once "
                "it is complete, so a later run skips it. All chunks of a job must use one format and codec, because Join video chunks "
                "copies them without re-encoding.",
    inputs=[
        In("video", "Video"),
        In("job", "String", description="The job output of Split video into chunks."),
        In("index", "Int", default=0, min=0, step=1, description="The chunk's entry of Split's indexes list."),
        In("format", "String", default="mp4", choices=list(CHUNK_FORMATS), description="mp4 (H.264 or H.265), webm (VP9) or ProRes HQ in a mov."),
        In("quality", "Int", default=80, min=0, max=100, step=1, description="100 is visually lossless, 0 the smallest file (mp4, webm)."),
        In("codec", "String", default="auto", choices=["auto", "h264", "h265", "vp9", "av1"], advanced=True),
        In("pixel_format", "String", default="yuv420p", choices=["yuv420p", "yuv444p"], advanced=True),
    ],
    outputs=[Out("file", VIDEO_FILE)],
    device="cpu",
    cache="none",
)
def save_video_chunk(ctx: g.Context, *, video, job, index, format, quality, codec, pixel_format) -> dict:
    folder = Path(str(job))
    plan = jobs.load_plan(folder)
    index = int(index)
    piece = next((p for p in plan["chunks"] if int(p["index"]) == index), None)
    if piece is None:
        raise g.UserError(f"the job has no chunk {index} (it has {len(plan['chunks'])}); wire index from Split video into chunks")
    if format not in CHUNK_FORMATS:
        raise g.UserError(f"format must be one of {', '.join(CHUNK_FORMATS)}, got {format!r}")
    n_in = int(piece["end"]) - int(piece["start"])
    n = _count(video)
    lead = round(int(piece["lead"]) * n / n_in) if n_in else 0
    if lead >= n:
        raise g.UserError(f"chunk {index} has {n} frames, all of them overlap with the chunk before ({lead}); lower overlap")
    fps = _fps(video)
    ext = CHUNK_FORMATS[format]
    seg = folder / jobs.segment_name(index, ext)
    tmp = seg.with_name(seg.name + ".part")
    body = _slice(video, lead, n)
    stream = body.stream(ctx) if lv.is_lazy(body) else None  # type: ignore[union-attr]
    frames = stream if stream is not None else common.frames_of(body.frames, "video frames")
    try:
        if format == "prores":
            vf.encode_ext(ctx, frames, fps, tmp, vf.Options(format="prores", prores_profile="hq"))  # type: ignore[arg-type]
            encoder = "prores_ks"
        else:
            chosen = vio.choose(format, codec)
            if chosen.container != format:
                raise g.UserError(f"this ffmpeg build cannot write {format}; choose another chunk format")
            vio.encode(ctx, frames, fps, tmp, chosen=chosen, crf=vio.crf_for(chosen.family, int(quality)), pix_fmt=pixel_format)  # type: ignore[arg-type]
            encoder = chosen.encoder
        os.replace(tmp, seg)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        if stream is not None:
            stream.close()
    info = ff.probe(seg, ctx)
    jobs.write_json(jobs.marker_path(folder, index), {
        "index": index, "file": seg.name, "frames": n - lead, "fps": fps, "ext": ext, "codec": encoder, "width": info.width,
        "height": info.height, "pix_fmt": "yuv422p10le" if format == "prores" else pixel_format})
    mime = common.video_mime(info)
    return {"file": ctx.emit_file(seg, mime, meta=ff.file_meta(info, mime, role="chunk", chunk=index))}


@g.node(
    id="JoinVideoChunks",
    version="1.0",
    title="Join video chunks",
    category="video",
    keywords=["concatenate chunks", "long video", "merge segments", "resume video"],
    description="Concatenate every chunk of a job, in order and without re-encoding, into <prefix>_NNNNN in the output folder, with the "
                "source video's sound for the same time range (or the audio file given, or none). Wire the Map's file list into chunks "
                "so it runs after them. A chunk that is not finished (it failed, or the run was stopped) is named in the error; run the "
                "graph again and only the missing chunks are made.",
    inputs=[
        In("job", "String", description="The job output of Split video into chunks."),
        In("chunks", "List<" + VIDEO_FILE + ">", description="The files of Save video chunk (the Map's output): joining waits for them."),
        In("filename_prefix", "String", default="", description="May name sub-folders (a/b/name); empty = the job's name."),
        sinks.SAVE_FOLDER,
        In("sound", "String", default="source", choices=["source", "none"], description="source: the original sound of the chunked range."),
        In("audio", "File<audio/*>", optional=True, description="Use this sound instead (cut or padded to the video's length)."),
        In("keep_chunks", "Bool", default=True, description="Keep the chunk files after joining (a later run with the same job reuses them)."),
    ],
    outputs=[Out("file", VIDEO_FILE)],
    device="cpu",
    cache="none",
    output_node=True,
)
def join_video_chunks(ctx: g.Context, *, job, chunks, filename_prefix, folder="", sound, audio, keep_chunks) -> dict:
    folder = Path(str(job))
    plan = jobs.load_plan(folder)
    track: tuple[Path, float, float] | None = None
    if audio is not None:
        track = (Path(audio.path), 0.0, 0.0)
    elif sound == "source" and isinstance(plan.get("audio"), dict):
        a = plan["audio"]
        if "file" in a:
            track = (folder / str(a["file"]), 0.0, 0.0)
        elif Path(str(a.get("path", ""))).is_file():
            track = (Path(str(a["path"])), float(a.get("start", 0.0)), float(a.get("duration", 0.0)))
        else:
            ctx.log.warning("the source video is gone; joining without its sound")
    name = str(plan.get("name") or folder.name.removesuffix("-chunks"))
    out_ext = _probe_ext(folder, plan)
    path = sinks.output_path(ctx, "JoinVideoChunks", str(filename_prefix).strip() or name, out_ext)
    try:
        result = jobs.join(ctx, folder, path, audio=track)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    if not keep_chunks:
        jobs.remove(folder)
    info = ff.probe(path, ctx)
    mime = common.video_mime(info)
    ctx.log.info("joined %d chunks, %d frames at %.3f fps", result["chunks"], result["frames"], result["fps"])
    return {"file": ctx.emit_file(path, mime, meta=ff.file_meta(info, mime))}


def _probe_ext(folder: Path, plan: dict) -> str:
    for p in plan.get("chunks", []):
        m = jobs.finished(folder, int(p["index"]))
        if m is not None:
            return str(m["ext"])
    return "mp4"
