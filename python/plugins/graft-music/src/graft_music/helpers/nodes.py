"""Music helper nodes: Detect BPM, Time stretch (to a speed or a target tempo, pitch kept) and Join on beats."""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_music import downloads as _downloads  # noqa: F401  (the files Graft offers to download)
from graft_music.helpers import dsp

AUDIO = "Audio"
CAT = "music/tools"
g.category_label("music/tools", "Tools")


def _clip(a: g.AudioValue) -> tuple[torch.Tensor, int]:
    w = a.waveform
    if w.ndim == 2:
        w = w.unsqueeze(0)
    if w.ndim != 3 or w.shape[0] != 1:
        raise g.UserError(f"this node takes one audio clip [1, channels, samples], got {tuple(a.waveform.shape)}")
    return w[0].detach().float().cpu(), int(a.sample_rate)


@g.node(
    id="DetectBPM", version="1.0", title="Detect BPM", category=CAT, keywords=["tempo", "bpm", "beat detection", "beats"],
    description="Estimate the tempo of a clip and track its beats: BPM, the first beat's time, the beat times (seconds, comma "
                "separated) and a 0..1 confidence. Half and double tempo are the usual ambiguities; the range limits them.",
    inputs=[In("audio", AUDIO), In("min_bpm", "Float", default=60.0, min=30.0, max=300.0),
            In("max_bpm", "Float", default=200.0, min=30.0, max=300.0)],
    outputs=[Out("bpm", "Float"), Out("first_beat", "Float"), Out("beats", "String"), Out("confidence", "Float")],
    device="cpu",
)
def detect_bpm(ctx: g.Context, *, audio, min_bpm, max_bpm) -> dict:
    if min_bpm >= max_bpm:
        raise g.UserError("min_bpm must be below max_bpm")
    x, rate = _clip(audio)
    env = dsp.onset_envelope(x, rate)
    bpm, conf = dsp.tempo(env, lo=float(min_bpm), hi=float(max_bpm), prior=min(max(120.0, min_bpm), max_bpm))
    times = dsp.beats(env, bpm) if bpm > 0 else []
    ctx.log.info("tempo %.2f BPM (confidence %.2f), %d beats", bpm, conf, len(times))
    return {"bpm": round(bpm, 2), "first_beat": round(times[0], 3) if times else 0.0,
            "beats": ", ".join(f"{t:.3f}" for t in times), "confidence": round(conf, 3)}


@g.node(
    id="TimeStretch", version="1.0", title="Time stretch", category=CAT, keywords=["tempo change", "speed up", "slow down", "wsola", "stretch"],
    description="Change a clip's speed without changing its pitch (WSOLA). Give a speed factor, or a source and target BPM "
                "(target / source is the factor).",
    inputs=[In("audio", AUDIO), In("speed", "Float", default=1.0, min=0.25, max=4.0, description="2 = twice as fast (half the length)."),
            In("source_bpm", "Float", default=0.0, min=0.0, max=300.0, description="With target_bpm: replaces speed."),
            In("target_bpm", "Float", default=0.0, min=0.0, max=300.0)],
    outputs=[Out("audio", AUDIO)],
    device="cpu",
)
def time_stretch(ctx: g.Context, *, audio, speed, source_bpm, target_bpm) -> dict:
    x, rate = _clip(audio)
    factor = float(target_bpm) / float(source_bpm) if source_bpm > 0 and target_bpm > 0 else float(speed)
    if not 0.25 <= factor <= 4.0:
        raise g.UserError(f"speed factor {factor:.3f} is outside 0.25..4")
    y = dsp.time_stretch(x, rate, factor)
    return {"audio": g.AudioValue(waveform=y.clamp(-1.0, 1.0)[None].contiguous(), sample_rate=rate, labels=audio.labels)}


@g.node(
    id="BeatConcat", version="1.0", title="Join on beats", category=CAT, keywords=["beat aligned concat", "bar aligned join", "crossfade on beat"],
    description="Join two clips at a beat or bar of the first: the first is cut at the last whole bar (or beat) before its end, "
                "the second starts there, with a crossfade of a number of beats. The tempo comes from Detect BPM or is typed.",
    inputs=[In("a", AUDIO), In("b", AUDIO), In("bpm", "Float", default=120.0, min=30.0, max=300.0),
            In("first_beat", "Float", default=0.0, min=0.0, max=600.0, description="Seconds of the first beat of a."),
            In("align", "String", default="bar", choices=["bar", "beat"]), In("beats_per_bar", "Int", default=4, min=1, max=12),
            In("crossfade_beats", "Float", default=1.0, min=0.0, max=16.0)],
    outputs=[Out("audio", AUDIO), Out("join_at", "Float")],
    device="cpu",
)
def beat_concat(ctx: g.Context, *, a, b, bpm, first_beat, align, beats_per_bar, crossfade_beats) -> dict:
    from graft_core.toolkit import audio as ops

    xa, ra = _clip(a)
    xb, rb = _clip(b)
    if rb != ra:
        xb = ops.resample(xb, rb, ra)
    xa, xb = ops.match_channels([xa, xb])
    beat = 60.0 / float(bpm)
    unit = beat * (int(beats_per_bar) if align == "bar" else 1)
    dur = xa.shape[-1] / ra
    units = int((dur - float(first_beat)) // unit)
    if units < 1:
        raise g.UserError(f"clip a is shorter than one {align} at {bpm} BPM")
    cut = float(first_beat) + units * unit
    fade = max(0.0, min(float(crossfade_beats) * beat, dur - cut, xb.shape[-1] / ra))  # b's first beat lands on the cut
    head = xa[:, : int(round((cut + fade) * ra))]
    out = ops.concat([head, xb], ra, seconds=fade)
    return {"audio": g.AudioValue(waveform=out.clamp(-1.0, 1.0)[None].contiguous(), sample_rate=ra), "join_at": round(cut, 3)}
