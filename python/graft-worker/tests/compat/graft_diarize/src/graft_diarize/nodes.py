"""DiarizeSpeakers: who speaks when, with pyannote.audio, and the speaker of each Whisper segment."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

import graft as g
import torch
from graft import In, Out

# pyannote.audio 4 sends usage metrics to its maintainers by default; a Graft plugin never phones home.
os.environ["PYANNOTE_METRICS_ENABLED"] = "false"

RATE = 16000


class PipelineModule(torch.nn.Module):
    """A pyannote pipeline for the model manager: its networks are submodules (so the manager sizes and places them); the
    pipeline itself rides along unregistered."""

    def __init__(self, pipeline: Any):
        super().__init__()
        object.__setattr__(self, "pipeline", pipeline)
        self.nets = torch.nn.ModuleList(_networks(pipeline))


def _networks(obj: Any, depth: int = 0, seen: set[int] | None = None) -> list[torch.nn.Module]:
    seen = set() if seen is None else seen
    found: list[torch.nn.Module] = []
    if isinstance(obj, dict):
        values = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        values = list(obj)
    else:
        values = list(vars(obj).values()) if hasattr(obj, "__dict__") else []
    for value in values:
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, torch.nn.Module):
            found.append(value)
        elif depth < 3 and isinstance(value, (dict, list, tuple)):
            # pyannote.audio 4 keeps its inferences (segmentation, embedding) in a dict on the pipeline.
            found += _networks(value, depth + 1, seen)
        elif depth < 3 and hasattr(value, "__dict__") and not isinstance(value, (str, bytes, Path)):
            found += _networks(value, depth + 1, seen)
    return found


def load_pipeline(config_yaml: Path) -> PipelineModule:
    """The pipeline of a local pyannote folder (config.yaml next to its model sub-folders), offline."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    with warnings.catch_warnings():
        # torchcodec (pyannote's file decoder) may not find FFmpeg; audio is handed over in memory, so it is never used.
        warnings.filterwarnings("ignore", message=".*torchcodec is not installed correctly.*")
        from pyannote.audio import Pipeline

    try:
        from pyannote.audio.telemetry import set_telemetry_metrics

        set_telemetry_metrics(False)
    except ImportError:
        pass
    try:
        pipeline = Pipeline.from_pretrained(str(config_yaml))
    except Exception as exc:  # noqa: BLE001 - pyannote raises many types for a broken folder
        raise g.ModelLoadError(f"{config_yaml.parent.name}: the pyannote pipeline cannot be loaded ({type(exc).__name__}: {str(exc)[:200]})") from exc
    if pipeline is None:
        raise g.ModelLoadError(f"{config_yaml}: not a pyannote pipeline")
    module = PipelineModule(pipeline)
    if len(module.nets) == 0:
        raise g.ModelLoadError(f"{config_yaml}: the pipeline has no networks (is it a speaker diarization pipeline?)")
    return module


def to_mono(waveform: torch.Tensor, rate: int) -> torch.Tensor:
    """`[1, S]` float32 mono at 16 kHz from an audio value's `[B, C, S]` (the first item of a batch)."""
    w = waveform.float()
    if w.ndim == 3:
        w = w[0]
    if w.ndim == 1:
        w = w[None]
    if w.ndim != 2 or w.shape[-1] == 0:
        raise g.UserError(f"audio must have shape [batch, channels, samples], got {tuple(waveform.shape)}")
    w = w.mean(0, keepdim=True)
    if rate != RATE:
        import torchaudio.functional as AF

        w = AF.resample(w, rate, RATE)
    return w.contiguous()


def turns_of(annotation: Any) -> list[dict[str, Any]]:
    """Speaker turns `{start, end, speaker}` in time order from a pyannote Annotation."""
    out = [{"start": round(float(seg.start), 3), "end": round(float(seg.end), 3), "speaker": str(label)}
           for seg, _, label in annotation.itertracks(yield_label=True)]
    return sorted(out, key=lambda t: (t["start"], t["end"]))


def speaker_of(start: float, end: float, turns: list[dict[str, Any]], reach: float = 1.0) -> str:
    """The speaker that overlaps [start, end] longest; with no overlap, the speaker of the nearest turn within `reach`
    seconds; "" when there is none."""
    best, best_t = "", 0.0
    totals: dict[str, float] = {}
    for t in turns:
        o = min(end, t["end"]) - max(start, t["start"])
        if o > 0:
            totals[t["speaker"]] = totals.get(t["speaker"], 0.0) + o
    for spk, total in totals.items():
        if total > best_t:
            best, best_t = spk, total
    if best:
        return best
    near, gap = "", reach
    for t in turns:
        d = max(t["start"] - end, start - t["end"], 0.0)
        if d <= gap:
            near, gap = t["speaker"], d
    return near


def rename(turns: list[dict[str, Any]], prefix: str) -> dict[str, str]:
    """pyannote labels to `prefix` + 1, 2, ... in order of first appearance (an empty prefix keeps pyannote's labels)."""
    order: list[str] = []
    for t in turns:
        if t["speaker"] not in order:
            order.append(t["speaker"])
    return {s: (f"{prefix}{i + 1}" if prefix else s) for i, s in enumerate(order)}


@g.node(
    id="DiarizeSpeakers",
    version="1.0",
    title="Speaker diarization (pyannote)",
    category="audio/speech",
    keywords=["diarization", "diarize", "speakers", "who spoke", "speaker labels", "pyannote", "dubbing", "transcript speakers"],
    description="Find who speaks when with a pyannote.audio pipeline (speaker-diarization-community-1 or 3.1, which you download "
                "yourself after accepting its terms on Hugging Face). Turns are exclusive by default (one speaker at a time, the form "
                "transcripts need); allow overlaps for every turn. Give Whisper speech to text's cues, or its starts and ends, to get the "
                "speaker of each segment (the speaker overlapping it longest): speakers has one entry per segment for a Map node and cues "
                "comes back with a speaker field (and the label before the text when label_text is on). Runs offline; pyannote's usage "
                "metrics are switched off.",
    inputs=[
        In("audio", "Audio"),
        In("pipeline", "File<application/yaml>", extensions=[".yaml", ".yml"], label="Pipeline config",
           description="config.yaml of the downloaded pyannote pipeline folder (with its segmentation, embedding and plda sub-folders)."),
        In("speakers", "Int", default=0, min=0, max=32, description="Number of speakers when known; 0 = estimate."),
        In("min_speakers", "Int", default=0, min=0, max=32, advanced=True, description="Lower bound when estimating; 0 = none."),
        In("max_speakers", "Int", default=0, min=0, max=32, advanced=True, description="Upper bound when estimating; 0 = none."),
        In("overlaps", "Bool", default=False, description="Keep overlapping speech (several speakers at once) instead of one speaker per moment."),
        In("label_prefix", "String", default="Speaker ", advanced=True,
           description="Speakers are named this plus 1, 2, ... in order of first appearance; empty keeps pyannote's SPEAKER_00 labels."),
        In("cues", "String", default="", optional=True, description="Whisper's cues JSON ([{start, end, text}, ...]) to label."),
        In("starts", "List<Float>", optional=True, description="Segment starts in seconds (Whisper's starts), with ends."),
        In("ends", "List<Float>", optional=True, description="Segment ends in seconds (Whisper's ends), with starts."),
        In("label_text", "Bool", default=False, advanced=True, description="Put the speaker before each cue's text (\"Speaker 1: ...\")."),
        g.residency_input(),
    ],
    outputs=[Out("turns", "String"), Out("turn_starts", "List<Float>"), Out("turn_ends", "List<Float>"), Out("turn_speakers", "List<String>"),
             Out("speakers", "List<String>"), Out("cues", "String"), Out("speaker_count", "Int")],
    device="gpu",
    cache="memory",
)
def diarize_speakers(ctx: g.Context, *, audio, pipeline, speakers: int = 0, min_speakers: int = 0, max_speakers: int = 0, overlaps: bool = False,
                     label_prefix: str = "Speaker ", cues: str = "", starts=None, ends=None, label_text: bool = False, residency: str = "auto") -> dict:
    config_yaml = Path(pipeline.path)
    if not config_yaml.is_file():
        raise g.UserError(f"{config_yaml} is not a file; pick the config.yaml of a pyannote pipeline folder")
    given = _segments(cues, starts, ends)
    wave = to_mono(audio.waveform, int(audio.sample_rate))
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    entry = ctx.models.get(f"graftext.diarize:{config_yaml.resolve()}", load=lambda: load_pipeline(config_yaml), label=config_yaml.parent.name,
                           arch="pyannote_diarization", residency=g.residency_of(residency))
    kwargs: dict[str, int] = {}
    if speakers > 0:
        kwargs["num_speakers"] = int(speakers)
    else:
        if min_speakers > 0:
            kwargs["min_speakers"] = int(min_speakers)
        if max_speakers > 0:
            kwargs["max_speakers"] = int(max_speakers)

    def hook(step: str, _artefact: Any, file: Any = None, completed: int | None = None, total: int | None = None, **_: Any) -> None:
        ctx.check_cancelled()
        if completed is not None and total:
            ctx.progress(int(completed), int(total), step.replace("_", " "))

    with ctx.models.use(entry, device=device):
        pipe = entry.module.pipeline
        pipe.to(next(entry.module.parameters()).device)
        result = pipe({"waveform": wave, "sample_rate": RATE}, hook=hook, **kwargs)
    annotation = getattr(result, "speaker_diarization", result)
    if not overlaps:
        annotation = getattr(result, "exclusive_speaker_diarization", None) or annotation
    raw = turns_of(annotation)
    names = rename(raw, label_prefix)
    turns = [{**t, "speaker": names[t["speaker"]]} for t in raw]
    seg_speakers = [speaker_of(s["start"], s["end"], turns) for s in given]
    labelled = []
    for s, spk in zip(given, seg_speakers):
        cue = {**s, "speaker": spk}
        if label_text and spk and "text" in cue:
            cue["text"] = f"{spk}: {cue['text']}"
        labelled.append(cue)
    count = len(names)
    ctx.log.info("pyannote: %.1f s of audio, %d speaker(s), %d turn(s)%s", wave.shape[-1] / RATE, count, len(turns),
                 f", {len(given)} segment(s) labelled" if given else "")
    return {"turns": json.dumps(turns, ensure_ascii=False), "turn_starts": [t["start"] for t in turns], "turn_ends": [t["end"] for t in turns],
            "turn_speakers": [t["speaker"] for t in turns], "speakers": seg_speakers, "cues": json.dumps(labelled, ensure_ascii=False),
            "speaker_count": count}


def _segments(cues: str, starts, ends) -> list[dict[str, Any]]:
    """The segments to label: the cues JSON when given, else starts/ends; none is an empty list."""
    if cues and cues.strip():
        try:
            items = json.loads(cues)
        except json.JSONDecodeError as exc:
            raise g.UserError(f"cues is not JSON: {exc}") from None
        if not isinstance(items, list) or not all(isinstance(c, dict) and "start" in c and "end" in c for c in items):
            raise g.UserError("cues must be a JSON list of objects with start and end (Whisper speech to text's cues)")
        return [{**c, "start": float(c["start"]), "end": float(c["end"])} for c in items]
    if starts is None and ends is None:
        return []
    if starts is None or ends is None or len(starts) != len(ends):
        raise g.UserError("starts and ends must be given together, with one end per start")
    return [{"start": float(s), "end": float(e)} for s, e in zip(starts, ends)]
