"""Chunked processing of long videos: the plan of a job folder, the finished-chunk markers, and the join.

A job folder (`<outputs>/<job>-chunks/`) holds `plan.json` (what is being cut: the source identity, chunk size and
overlap, the frame ranges, the audio to put back), one `chunk_NNNNN.<ext>` segment per finished chunk with its
`chunk_NNNNN.json` marker (written last, after the segment is complete), and the concat list of the join. A run
that stops (crash, cancel, a failed chunk) leaves the finished chunks; the next run with the same plan skips them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_media import ffmpeg as ff

PLAN = "plan.json"
PLAN_VERSION = 1
_CHUNK_FILE = re.compile(r"^chunk_\d{5}\.(mp4|webm|mov|json)(\.part)?$")


@dataclass
class Piece:
    index: int
    start: int  # first frame of the piece, its lead-in included (value frame index)
    end: int  # exclusive
    lead: int  # lead-in frames (overlap with the previous chunk), dropped when the chunk is saved

    def as_json(self) -> dict[str, int]:
        return {"index": self.index, "start": self.start, "end": self.end, "lead": self.lead}


def plan_pieces(total: int, size: int, overlap: int) -> list[Piece]:
    """Chunks of `size` own frames (the last one shorter), each but the first led in by `overlap` frames of the one before."""
    if size < 1:
        raise g.UserError("chunk_frames must be at least 1")
    if not 0 <= overlap < size:
        raise g.UserError(f"overlap must be between 0 and chunk_frames - 1 ({size - 1}), got {overlap}")
    out = []
    for i, own in enumerate(range(0, total, size)):
        start = max(own - overlap, 0)
        out.append(Piece(i, start, min(own + size, total), own - start))
    return out


def outputs_dir(ctx: g.Context) -> Path:
    """The output folder of the run: the worker's (every node knows it), else an output node's sink."""
    d = getattr(ctx, "outputs_dir", None)
    if d:
        return Path(d)
    sink = ctx.sink()
    if sink and sink.get("output_dir"):
        return Path(sink["output_dir"])
    raise g.UserError("the host gave this node no output folder for the chunk job")


def job_dir(output_dir: str | Path, job: str) -> Path:
    from graft_core.image.save import safe_prefix  # the prefix rules of the save nodes (sub-folders, plain names)

    sub, stem = safe_prefix(job, "long_video")
    base = Path(output_dir)
    return (base / sub if sub else base) / f"{stem}-chunks"


def frames_digest(frames: torch.Tensor) -> str:
    """A cheap identity of in-memory frames: a strided sample of the pixels and the shape."""
    t = frames.detach()
    step = max(1, t.shape[0] // 16)
    sample = (t[::step, ::8, ::8].float().clamp(0, 1) * 255).to(torch.uint8).cpu().contiguous().numpy()
    return hashlib.sha256(repr(tuple(t.shape)).encode() + sample.tobytes()).hexdigest()


def segment_name(index: int, ext: str) -> str:
    return f"chunk_{index:05d}.{ext}"


def marker_path(folder: Path, index: int) -> Path:
    return folder / segment_name(index, "json")


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def finished(folder: Path, index: int) -> dict[str, Any] | None:
    """The marker of a chunk whose segment is complete, else None."""
    m = read_json(marker_path(folder, index))
    if not m or m.get("index") != index:
        return None
    seg = folder / str(m.get("file", ""))
    return m if seg.is_file() and seg.stat().st_size > 0 else None


def clear(folder: Path) -> int:
    """Removes the chunk files of a job folder (only names this module writes)."""
    n = 0
    for p in folder.iterdir():
        if p.is_file() and (_CHUNK_FILE.match(p.name) or p.name in ("concat.txt", "audio.flac")):
            p.unlink(missing_ok=True)
            n += 1
    return n


def remove(folder: Path) -> None:
    """Deletes a job folder's chunk files and plan (and the folder when nothing else is in it)."""
    clear(folder)
    (folder / PLAN).unlink(missing_ok=True)
    try:
        folder.rmdir()
    except OSError:
        pass


def open_job(folder: Path, signature: dict[str, Any], pieces: list[Piece], extra: dict[str, Any], resume: bool) -> tuple[dict[str, Any], set[int]]:
    """Writes or reuses the plan; returns it and the indexes already finished. A plan for other frames, or resume off,
    starts the job folder over."""
    folder.mkdir(parents=True, exist_ok=True)
    old = read_json(folder / PLAN)
    plan = {"version": PLAN_VERSION, "signature": signature, "chunks": [p.as_json() for p in pieces], **extra}
    if resume and old is not None and old.get("version") == PLAN_VERSION and old.get("signature") == signature \
            and old.get("chunks") == plan["chunks"]:
        for p in folder.iterdir():
            if p.name.endswith(".part") and _CHUNK_FILE.match(p.name):
                p.unlink(missing_ok=True)  # a segment the stopped run was writing
        done = {p.index for p in pieces if finished(folder, p.index)}
        if old != plan:
            write_json(folder / PLAN, plan)
        return plan, done
    if old is not None or any(_CHUNK_FILE.match(p.name) for p in folder.iterdir()):
        clear(folder)
    write_json(folder / PLAN, plan)
    return plan, set()


def load_plan(folder: Path) -> dict[str, Any]:
    plan = read_json(folder / PLAN)
    if plan is None or plan.get("version") != PLAN_VERSION:
        raise g.UserError(f"{folder.name!r} is not a chunk job folder (no plan.json); wire job from Split video into chunks")
    return plan


AUDIO_CODEC = {"mp4": ["-c:a", "aac", "-b:a", "192k"], "webm": ["-c:a", "libopus", "-b:a", "160k"], "mov": ["-c:a", "pcm_s16le"]}
MUXER = {"mp4": "mp4", "webm": "webm", "mov": "mov"}


def join(ctx: g.Context, folder: Path, out: Path, *, audio: tuple[Path, float, float] | None) -> dict[str, Any]:
    """Concatenates every chunk segment of the plan (stream copy) into `out`, with the audio range muxed back.
    A missing chunk is a user error naming it; mismatching segments too."""
    plan = load_plan(folder)
    pieces = plan["chunks"]
    markers = [finished(folder, int(p["index"])) for p in pieces]
    missing = [int(p["index"]) for p, m in zip(pieces, markers) if m is None]
    if missing:
        shown = ", ".join(str(i) for i in missing[:12]) + (" ..." if len(missing) > 12 else "")
        raise g.UserError(f"{len(missing)} of {len(pieces)} chunks are not finished (chunk {shown}): they failed or did not run. "
                          f"Run the graph again: Split video into chunks skips the finished ones.")
    keys = {(m["ext"], m["codec"], m["width"], m["height"], round(float(m["fps"]), 6), m.get("pix_fmt")) for m in markers}  # type: ignore[index]
    if len(keys) != 1:
        raise g.UserError("the finished chunks were saved with different settings (format, codec, size or fps); "
                          "turn resume off on Split video into chunks to redo them with one setting")
    ext, _, _, _, fps, _ = next(iter(keys))
    listing = folder / "concat.txt"
    listing.write_text("ffconcat version 1.0\n" + "".join(f"file {m['file']}\n" for m in markers), encoding="utf-8")  # type: ignore[index]
    frames = sum(int(m["frames"]) for m in markers)  # type: ignore[index]
    length = frames / float(fps)
    argv = [ff.find("ffmpeg"), *ff.BASE, "-y", "-f", "concat", "-safe", "1", *ff.INPUT_OPTS, "-i", ff.url(listing)]
    if audio is not None:
        path, start, dur = audio
        argv += ["-ss", ff.seconds(start)] + (["-t", ff.seconds(dur)] if dur > 0 else []) + [*ff.INPUT_OPTS, "-i", ff.url(path)]
    argv += ["-map", "0:v:0", "-c:v", "copy"]
    if audio is not None:
        argv += ["-map", "1:a:0", "-af", "apad", "-t", f"{length:.6f}", *AUDIO_CODEC[ext]]
    argv += ["-sn", "-dn", "-map_metadata", "-1"] + (["-movflags", "+faststart"] if ext in ("mp4", "mov") else []) + ["-f", MUXER[ext], ff.url(out)]
    ctx.progress(0, 1, "encode", f"joining {len(markers)} chunks")
    ff.run(argv, "joining the chunks", ctx)
    ctx.progress(1, 1, "encode")
    return {"frames": frames, "fps": float(fps), "chunks": len(markers), "ext": ext}
