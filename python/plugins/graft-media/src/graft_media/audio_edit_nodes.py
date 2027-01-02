"""Audio editing nodes: AudioFromFile, EncodeAudio, AudioInfo, CompareAudio, resample and channel layout, trim/pad/fit,
concat and crossfade, mix, gain and fade, loudness, and audio-latent geometry. The DSP is graft_core.audio.ops; audio moves
between nodes as typed Audio values ([1, channels, samples] float32)."""

from __future__ import annotations

from pathlib import Path

import graft as g
from graft import In, Out

from graft_core.toolkit import audio as ops
from graft_media import audio_io, audio_tensor, typed_io
from graft_media import audio_latent as lat
from graft_media import ffmpeg as ff

AUDIO = "Audio"
AUDIO_FILE = "File<audio/*>"
CURVES = ["equal_power", "linear"]
LATENT_ARCHES = [*lat.FAMILIES, lat.CUSTOM]


def _dsp(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except ops.AudioError as e:
        raise g.UserError(str(e)) from None


def _read(ctx: g.Context, a: g.AudioValue) -> tuple:
    """The clip as [channels, samples] float32 and its rate; a batch of several clips is refused."""
    w = a.waveform
    if w.ndim == 2:
        w = w.unsqueeze(0)
    if w.ndim != 3 or w.shape[-1] < 1:
        raise g.UserError(f"audio must be [batch, channels, samples] with at least one sample, got {tuple(a.waveform.shape)}")
    if w.shape[0] != 1:
        raise g.UserError(f"this node takes one audio clip, got a batch of {w.shape[0]}; split the batch first")
    return w[0].detach().float().cpu(), int(a.sample_rate)


def _out(ctx: g.Context, x, rate: int, like: g.AudioValue | None = None, **extra) -> dict:
    """The clip as an output; made from `like`, it keeps the names of its channels."""
    labels = like.labels if like is not None and like.labels and len(like.labels) == x.shape[0] else None
    return {"audio": g.AudioValue(waveform=x.float().unsqueeze(0).contiguous(), sample_rate=int(rate), labels=labels), **extra}


def _align(ctx: g.Context, clips: list) -> tuple[list, int]:
    """Every clip at the first one's rate."""
    out, rate = [], 0
    for a in clips:
        x, r = _read(ctx, a)
        rate = rate or r
        out.append(_dsp(ops.resample, x, r, rate))
    return out, rate


# ---- load, encode, inspect, compare ----


@g.node(
    id="AudioFromFile",
    version="1.0",
    title="Audio from file",
    category="audio",
    keywords=["load audio range", "audio resample on load", "mono", "stereo"],
    description="Load audio for a path that arrives as text or a file: an optional time range, a target sample rate and a mono or stereo layout, with the "
                "rate, channels and length as outputs. To pick a file by hand, use Load audio.",
    inputs=[
        In("file", "File<audio/*>", widget=g.w.audio()),
        In("start", "Float", default=0.0, min=0.0, step=0.01, description="Start in seconds."),
        In("duration", "Float", default=0.0, min=0.0, step=0.01, description="Length in seconds; 0 = to the end."),
        In("sample_rate", "Int", label="Sample rate", default=0, min=0, max=384000, step=1, description="Target rate in Hz; 0 keeps the file's rate."),
        In("channels", "String", default="keep", choices=["keep", "mono", "stereo"]),
    ],
    outputs=[Out("audio", AUDIO), Out("sample_rate", "Int"), Out("channels", "Int"), Out("duration", "Float")],
    device="cpu",
)
def audio_from_file(ctx: g.Context, *, file, start, duration, sample_rate, channels) -> dict:
    a = typed_io.read_audio(ctx, Path(file.path), start=float(start), duration=float(duration))
    x, rate = a.waveform[0], int(a.sample_rate)
    if channels == "mono":
        x = ops.to_mono(x)
    elif channels == "stereo":
        x = ops.to_stereo(x)
    elif channels != "keep":
        raise g.UserError(f"channels must be keep, mono or stereo, got {channels!r}")
    if sample_rate > 0:
        x, rate = _dsp(ops.resample, x, rate, int(sample_rate)), int(sample_rate)
    return _out(ctx, x, rate, sample_rate=rate, channels=int(x.shape[0]), duration=x.shape[1] / rate)


@g.node(
    id="EncodeAudio",
    version="1.0",
    title="Encode audio",
    category="audio",
    keywords=["flac", "mp3", "vorbis", "id3", "tags", "metadata", "lyrics"],
    description="Encode an Audio value to FLAC, WAV, MP3, Opus or Ogg Vorbis in the temp folder, with the prompt, lyrics and workflow written as tags "
                "(Vorbis comments, or ID3 in MP3). The file goes on to a node that takes an audio file, such as Remux video.",
    inputs=[In("audio", AUDIO), In("format", "String", default="flac", choices=list(audio_io.FORMATS)),
            In("quality", "Int", default=80, min=0, max=100, step=1, description="mp3, opus and vorbis only."), *audio_io.TAG_INPUTS],
    outputs=[Out("file", AUDIO_FILE)],
    device="cpu",
)
def encode_audio(ctx: g.Context, *, audio, format, quality, title, prompt, lyrics, workflow) -> dict:
    if format not in audio_io.FORMATS:
        raise g.UserError(f"format must be one of {list(audio_io.FORMATS)}, got {format!r}")
    audio_io.encode_args(format, quality)
    ext, mime = audio_io.FORMATS[format]
    x, rate = _read(ctx, audio)
    src = audio_tensor.write(ctx, x, rate)  # 24-bit FLAC intermediate
    path = ctx.temp_path("." + ext)
    audio_io.transcode(ctx, Path(src.path), path, format, int(quality), tags={"title": title, "prompt": prompt, "lyrics": lyrics, "workflow": workflow})
    return {"file": ctx.emit_file(path, mime, meta=ff.file_meta(ff.probe(path, ctx), mime))}


@g.node(
    id="AudioInfo",
    version="1.0",
    title="Audio info",
    category="audio",
    keywords=["sample rate", "duration", "channels", "peak"],
    description="Sample rate, channels, length and the peak level of audio.",
    inputs=[In("audio", AUDIO)],
    outputs=[Out("sample_rate", "Int"), Out("channels", "Int"), Out("duration", "Float"), Out("samples", "Int"), Out("peak_db", "Float", label="Peak dBFS")],
    device="cpu",
)
def audio_info(ctx: g.Context, *, audio) -> dict:
    x, rate = _read(ctx, audio)
    peak = ops.sample_peak_db(x)
    return {"sample_rate": rate, "channels": int(x.shape[0]), "duration": x.shape[1] / rate, "samples": int(x.shape[1]), "peak_db": peak if peak > -200 else -200.0}


@g.node(
    id="CompareAudio",
    version="1.0",
    title="Compare audio",
    category="preview/compare",
    keywords=["ab audio", "before after audio", "listen compare"],
    description="Put two audio clips in the viewer for A/B listening. With match loudness on, B is scaled to A's integrated loudness so the "
                "comparison is not decided by volume. Both are shown at the shorter one's channel layout.",
    inputs=[In("a", AUDIO), In("b", AUDIO), In("match_loudness", "Bool", default=True)],
    outputs=[Out("a", AUDIO_FILE), Out("b", AUDIO_FILE)],
    device="cpu",
    cache="none",
    output_node=True,
    writes="session",
    view=g.views.compare("a", "b", "audio"),
)
def compare_audio(ctx: g.Context, *, a, b, match_loudness) -> dict:
    xa, ra = _read(ctx, a)
    xb, rb = _read(ctx, b)
    if match_loudness:
        try:
            xb = ops.gain(xb, ops.integrated_loudness(xa, ra) - ops.integrated_loudness(xb, rb))
        except ops.AudioError:
            ctx.log.info("clip shorter than 0.4 s: loudness not matched")
    return {"a": audio_tensor.write(ctx, xa, ra), "b": audio_tensor.write(ctx, xb, rb)}


# ---- rate and channels ----


@g.node(
    id="Resample", version="1.0", title="Resample audio", category="audio/edit", keywords=["sample rate", "convert rate", "48k", "44.1k"],
    description="Change the sample rate (polyphase Kaiser filter); the length in seconds stays the same.",
    inputs=[In("audio", AUDIO), In("sample_rate", "Int", default=48000, min=1000, max=384000, step=1)],
    outputs=[Out("audio", AUDIO), Out("sample_rate", "Int")], device="cpu",
)
def resample(ctx: g.Context, *, audio, sample_rate) -> dict:
    x, r = _read(ctx, audio)
    return _out(ctx, _dsp(ops.resample, x, r, int(sample_rate)), int(sample_rate), audio, sample_rate=int(sample_rate))


@g.node(
    id="ToMono", version="1.0", title="Audio to mono", category="audio/edit", keywords=["downmix", "mono"],
    description="Average all channels into one.", inputs=[In("audio", AUDIO)], outputs=[Out("audio", AUDIO)], device="cpu",
)
def to_mono(ctx: g.Context, *, audio) -> dict:
    x, r = _read(ctx, audio)
    return _out(ctx, ops.to_mono(x), r)


@g.node(
    id="ToStereo", version="1.0", title="Audio to stereo", category="audio/edit", keywords=["upmix", "stereo", "duplicate channel"],
    description="Copy a mono clip to left and right; a clip with more than two channels keeps its first two.",
    inputs=[In("audio", AUDIO)], outputs=[Out("audio", AUDIO)], device="cpu",
)
def to_stereo(ctx: g.Context, *, audio) -> dict:
    x, r = _read(ctx, audio)
    return _out(ctx, ops.to_stereo(x), r)


@g.node(
    id="SplitChannels", version="1.0", title="Split audio channels", category="audio/edit", keywords=["left", "right", "separate channels"],
    description="The left and right channel of a stereo clip as two mono clips (a mono clip gives the same clip twice).",
    inputs=[In("audio", AUDIO)], outputs=[Out("left", AUDIO), Out("right", AUDIO)], device="cpu",
)
def split_channels(ctx: g.Context, *, audio) -> dict:
    x, r = _read(ctx, audio)
    st = ops.to_stereo(x)
    return {"left": _out(ctx, st[:1], r)["audio"], "right": _out(ctx, st[1:], r)["audio"]}


@g.node(
    id="JoinChannels", version="1.0", title="Join audio channels", category="audio/edit", keywords=["stereo from two", "merge channels"],
    description="Two clips become the left and right channel of one stereo clip (each is averaged to mono first; the shorter is padded with silence).",
    inputs=[In("left", AUDIO), In("right", AUDIO)], outputs=[Out("audio", AUDIO)], device="cpu",
)
def join_channels(ctx: g.Context, *, left, right) -> dict:
    (a, b), r = _align(ctx, [left, right])
    return _out(ctx, _dsp(ops.join_channels, [a, b]), r)


# ---- length ----


@g.node(
    id="TrimAudio", was=["Trim"], version="1.1", title="Trim audio", category="audio/edit", keywords=["cut", "crop audio", "range"],
    description="Keep the part between start and end (seconds); end 0 = to the end.",
    inputs=[In("audio", AUDIO), In("start", "Float", default=0.0, min=0.0, step=0.01, description="Start in seconds."), In("end", "Float", default=0.0, min=0.0, step=0.01, description="End in seconds; 0 = to the end.")],
    outputs=[Out("audio", AUDIO), Out("duration", "Float")], device="cpu",
    view=g.views.audio_range("audio", "start", "end"),
)
def trim(ctx: g.Context, *, audio, start, end) -> dict:
    x, r = _read(ctx, audio)
    y = _dsp(ops.trim, x, r, float(start), float(end))
    if y.shape[1] == 0:
        raise g.UserError(f"trim leaves nothing: start {start:g} s is past the end of the {x.shape[1] / r:.2f} s clip")
    return _out(ctx, y, r, audio, duration=y.shape[1] / r)


@g.node(
    id="Pad", version="1.0", title="Pad audio", category="audio/edit", keywords=["silence", "add silence"],
    description="Add silence before and after.",
    inputs=[In("audio", AUDIO), In("before", "Float", default=0.0, min=0.0, step=0.01, description="Silence before the sound, in seconds."), In("after", "Float", default=0.0, min=0.0, step=0.01, description="Silence after the sound, in seconds.")],
    outputs=[Out("audio", AUDIO)], device="cpu",
)
def pad(ctx: g.Context, *, audio, before, after) -> dict:
    x, r = _read(ctx, audio)
    return _out(ctx, ops.pad(x, r, float(before), float(after)), r, audio)


@g.node(
    id="FitLength", version="1.0", title="Fit audio length", category="audio/edit", keywords=["exact length", "match duration", "pad or cut"],
    description="Make the clip exactly this long: cut what is over and pad silence where it is short. The align choice says which side is cut or padded.",
    inputs=[In("audio", AUDIO), In("seconds", "Float", default=10.0, min=0.01, step=0.01, description="Length of the result in seconds."), In("align", "String", default="start", choices=["start", "end", "center"],
            description="start keeps the beginning (cuts or pads the end); end keeps the end; center splits it.")],
    outputs=[Out("audio", AUDIO)], device="cpu",
)
def fit_length(ctx: g.Context, *, audio, seconds, align) -> dict:
    x, r = _read(ctx, audio)
    return _out(ctx, _dsp(ops.fit_length, x, r, float(seconds), align), r, audio)


# ---- joining ----


@g.node(
    id="Concat", version="1.0", title="Concat audio", category="audio/edit", keywords=["join audio", "append", "sequence", "crossfade"],
    description="Play the clips one after another, optionally overlapping each junction with a crossfade (the total is shorter by the overlaps). "
                "Clips are brought to the first one's sample rate.",
    inputs=[In("audios", "List<Audio>"), In("crossfade", "Float", default=0.0, min=0.0, step=0.01, description="Seconds of overlap at each junction."),
            In("curve", "String", default="equal_power", choices=CURVES)],
    outputs=[Out("audio", AUDIO), Out("duration", "Float")], device="cpu",
)
def concat(ctx: g.Context, *, audios, crossfade, curve) -> dict:
    if not audios:
        raise g.UserError("Concat needs at least one clip")
    clips, r = _align(ctx, audios)
    y = _dsp(ops.concat, clips, r, float(crossfade), curve)
    return _out(ctx, y, r, duration=y.shape[1] / r)


@g.node(
    id="Crossfade", version="1.0", title="Crossfade audio", category="audio/edit", keywords=["blend", "transition", "overlap"],
    description="A, then B, with the end of A fading into the start of B over the given seconds (clamped to the shorter clip).",
    inputs=[In("a", AUDIO), In("b", AUDIO), In("seconds", "Float", default=1.0, min=0.0, step=0.01, description="Length of the overlap in seconds."), In("curve", "String", default="equal_power", choices=CURVES)],
    outputs=[Out("audio", AUDIO)], device="cpu",
)
def crossfade(ctx: g.Context, *, a, b, seconds, curve) -> dict:
    clips, r = _align(ctx, [a, b])
    return _out(ctx, _dsp(ops.crossfade, clips[0], clips[1], r, float(seconds), curve), r)


def _mix_out(ctx, clips, r, gains, offsets, prevent_clip) -> dict:
    y = _dsp(ops.mix, clips, r, gains_db=gains, offsets=offsets, prevent_clip=bool(prevent_clip))
    return _out(ctx, y, r, duration=y.shape[1] / r)


@g.node(
    id="Mix", version="1.0", title="Mix audio", category="audio/edit", keywords=["overlay", "sum", "layer", "music under voice"],
    description="Play A and B together: B starts at its offset and each has its own gain in dB. The result is as long as the later end; "
                "with prevent clip, a sum above full scale is scaled down.",
    inputs=[In("a", AUDIO), In("b", AUDIO), In("gain_a", "Float", label="Gain A (dB)", default=0.0, min=-96.0, max=48.0, step=0.1),
            In("gain_b", "Float", label="Gain B (dB)", default=0.0, min=-96.0, max=48.0, step=0.1), In("offset_b", "Float", label="Offset B", default=0.0, min=0.0, step=0.01),
            In("prevent_clip", "Bool", label="Prevent clipping", default=True)],
    outputs=[Out("audio", AUDIO), Out("duration", "Float")], device="cpu",
)
def mix(ctx: g.Context, *, a, b, gain_a, gain_b, offset_b, prevent_clip) -> dict:
    clips, r = _align(ctx, [a, b])
    return _mix_out(ctx, clips, r, [float(gain_a), float(gain_b)], [0.0, float(offset_b)], prevent_clip)


@g.node(
    id="MixList", version="1.0", title="Mix audio list", category="audio/edit", keywords=["overlay many", "layers", "stems together"],
    description="Play a list of clips together. Every clip gets the same gain; clip n starts n times the stagger after the first.",
    inputs=[In("audios", "List<Audio>"), In("gain_db", "Float", label="Gain each (dB)", default=0.0, min=-96.0, max=48.0, step=0.1),
            In("stagger", "Float", default=0.0, min=0.0, step=0.01, description="Seconds between the starts of consecutive clips."), In("prevent_clip", "Bool", label="Prevent clipping", default=True)],
    outputs=[Out("audio", AUDIO), Out("duration", "Float")], device="cpu",
)
def mix_list(ctx: g.Context, *, audios, gain_db, stagger, prevent_clip) -> dict:
    if not audios:
        raise g.UserError("Mix list needs at least one clip")
    clips, r = _align(ctx, audios)
    return _mix_out(ctx, clips, r, [float(gain_db)] * len(clips), [i * float(stagger) for i in range(len(clips))], prevent_clip)


@g.node(
    id="PlaceAt", version="1.0", title="Place audio at", category="audio/edit", keywords=["offset", "position in time", "delay"],
    description="Put the clip on a silent track at the offset (seconds). Length 0 makes the track just long enough; a set length cuts whatever falls past it.",
    inputs=[In("audio", AUDIO), In("offset", "Float", default=0.0, min=0.0, step=0.01, description="Where the sound begins, in seconds."), In("length", "Float", default=0.0, min=0.0, step=0.01, description="Length of the result in seconds; 0 = just long enough.")],
    outputs=[Out("audio", AUDIO)], device="cpu",
)
def place_at(ctx: g.Context, *, audio, offset, length) -> dict:
    x, r = _read(ctx, audio)
    return _out(ctx, ops.place_at(x, r, float(offset), float(length)), r, audio)


# ---- level ----


@g.node(
    id="Gain", version="1.0", title="Audio gain", category="audio/edit", keywords=["volume", "louder", "quieter", "db"],
    description="Change the level by a number of decibels.",
    inputs=[In("audio", AUDIO), In("gain_db", "Float", label="Gain (dB)", default=0.0, min=-96.0, max=48.0, step=0.1)],
    outputs=[Out("audio", AUDIO)], device="cpu",
)
def gain(ctx: g.Context, *, audio, gain_db) -> dict:
    x, r = _read(ctx, audio)
    return _out(ctx, ops.gain(x, float(gain_db)), r, audio)


@g.node(
    id="Fade", version="1.0", title="Fade audio", category="audio/edit", keywords=["fade in", "fade out"],
    description="Fade the start in and the end out (seconds; clamped to the clip length).",
    inputs=[In("audio", AUDIO), In("fade_in", "Float", default=0.0, min=0.0, step=0.01, description="Length of the fade at the start, in seconds (0 = none)."), In("fade_out", "Float", default=0.0, min=0.0, step=0.01, description="Length of the fade at the end, in seconds (0 = none)."),
            In("curve", "String", default="equal_power", choices=CURVES)],
    outputs=[Out("audio", AUDIO)], device="cpu",
)
def fade(ctx: g.Context, *, audio, fade_in, fade_out, curve) -> dict:
    x, r = _read(ctx, audio)
    return _out(ctx, _dsp(ops.fade, x, r, float(fade_in), float(fade_out), curve), r, audio)


@g.node(
    id="Normalize", version="1.0", title="Normalize audio", category="audio/edit", keywords=["loudness", "lufs", "peak", "true peak", "level"],
    description="Scale to a peak level (dBFS) or an integrated loudness (LUFS, ITU-R BS.1770-4). In LUFS mode the gain is lowered when the "
                "true peak would pass the ceiling. Silence is passed on unchanged.",
    inputs=[In("audio", AUDIO), In("mode", "String", default="lufs", choices=["peak", "lufs"]),
            In("target", "Float", default=-16.0, min=-70.0, max=0.0, step=0.1, description="dBFS (peak) or LUFS (lufs)."),
            In("true_peak_ceiling", "Float", label="True-peak ceiling (dBTP)", default=-1.0, min=-20.0, max=0.0, step=0.1, description="lufs mode only.")],
    outputs=[Out("audio", AUDIO), Out("gain_db", "Float", label="Applied gain (dB)")], device="cpu",
)
def normalize(ctx: g.Context, *, audio, mode, target, true_peak_ceiling) -> dict:
    x, r = _read(ctx, audio)
    y, db = _dsp(ops.normalize, x, r, mode, float(target), float(true_peak_ceiling))
    return _out(ctx, y, r, audio, gain_db=float(db))


@g.node(
    id="MeasureLoudness", version="1.0", title="Measure loudness", category="audio/edit", keywords=["lufs", "true peak", "bs.1770", "r128"],
    description="Integrated loudness (LUFS), sample peak and true peak (dB) of audio. Needs at least 0.4 s.",
    inputs=[In("audio", AUDIO)], outputs=[Out("lufs", "Float", label="LUFS"), Out("peak_db", "Float", label="Peak dBFS"), Out("true_peak_db", "Float", label="True peak dBTP")],
    device="cpu",
)
def measure_loudness(ctx: g.Context, *, audio) -> dict:
    x, r = _read(ctx, audio)
    floor = -200.0
    return {"lufs": _dsp(ops.integrated_loudness, x, r), "peak_db": max(ops.sample_peak_db(x), floor), "true_peak_db": max(ops.true_peak_db(x, r), floor)}


# ---- audio latent time ----


@g.node(
    id="SecondsToLatentFrames", version="1.0", title="Seconds to latent frames", category="audio/latent", keywords=["audio latent length", "time to frames"],
    description="How many latent frames a model family uses for this many seconds of audio (a family's latent rate is fixed by its autoencoder).",
    inputs=[In("arch", "String", default=LATENT_ARCHES[0], choices=LATENT_ARCHES), In("seconds", "Float", default=10.0, min=0.0, step=0.01, description="Length in seconds."),
            In("rounding", "String", default="round", choices=["round", "ceil", "floor"]),
            In("custom_rate", "Float", default=0.0, min=0.0, step=0.01, advanced=True, description="Frames per second, for arch custom.")],
    outputs=[Out("frames", "Int")], device="cpu",
)
def seconds_to_latent_frames(ctx: g.Context, *, arch, seconds, rounding, custom_rate) -> dict:
    try:
        return {"frames": lat.seconds_to_frames(arch, float(seconds), rounding, float(custom_rate))}
    except ValueError as e:
        raise g.UserError(str(e)) from None


@g.node(
    id="LatentFramesToSeconds", version="1.0", title="Latent frames to seconds", category="audio/latent", keywords=["audio latent length", "frames to time"],
    description="The seconds of audio that a number of latent frames of a model family cover.",
    inputs=[In("arch", "String", default=LATENT_ARCHES[0], choices=LATENT_ARCHES), In("frames", "Int", default=250, min=0, step=1),
            In("custom_rate", "Float", default=0.0, min=0.0, step=0.01, advanced=True, description="Frames per second, for arch custom.")],
    outputs=[Out("seconds", "Float")], device="cpu",
)
def latent_frames_to_seconds(ctx: g.Context, *, arch, frames, custom_rate) -> dict:
    try:
        return {"seconds": lat.frames_to_seconds(arch, int(frames), float(custom_rate))}
    except ValueError as e:
        raise g.UserError(str(e)) from None


@g.node(
    id="EmptyAudioLatent", version="1.1", title="Empty audio latent", category="audio/latent", keywords=["blank audio latent", "audio noise start"],
    description="A zero audio latent of a model family for this many seconds (the sampler adds the noise). Frames per second and the latent layout come from the family.",
    inputs=[In("arch", "String", default=LATENT_ARCHES[0], choices=LATENT_ARCHES), In("seconds", "Float", default=10.0, min=0.01, step=0.01, description="Length in seconds."),
            In("batch", "Int", default=1, min=1, max=64, step=1),
            In("custom_rate", "Float", default=0.0, min=0.0, step=0.01, advanced=True, description="Frames per second, for arch custom."),
            In("custom_channels", "Int", default=0, min=0, step=1, advanced=True, description="Latent channels, for arch custom."),
            In("custom_features", "Int", default=0, min=0, step=1, advanced=True, description="Features per frame, for arch custom; 0 = a [B, C, L] latent.")],
    outputs=[Out("latent", "Latent<A>"), Out("frames", "Int")], type_params={"A": g.arch(from_input="arch")}, device="cpu",
)
def empty_audio_latent(ctx: g.Context, *, arch, seconds, batch, custom_rate, custom_channels, custom_features) -> dict:
    import torch

    try:
        frames = lat.seconds_to_frames(arch, float(seconds), "round", float(custom_rate))
        shape = lat.empty_shape(arch, frames, int(batch), int(custom_channels), int(custom_features))
    except ValueError as e:
        raise g.UserError(str(e)) from None
    return {"latent": g.LatentValue(samples=torch.zeros(shape), arch=arch), "frames": frames}


@g.node(
    id="AudioLatentMask", version="1.1", title="Audio latent mask", category="audio/latent", keywords=["repaint region", "audio inpaint mask", "noise mask"],
    description="Mark a time range of an audio latent to be regenerated (1) and keep the rest (0): sets the latent's noise mask from start and end seconds "
                "(end 0 = to the end). Needs the latent's frame rate: the sample rate of its family, or the custom rate.",
    type_params={"A": g.arch()},
    inputs=[In("latent", "Latent<A>"), In("start", "Float", default=0.0, min=0.0, step=0.01, description="Start of the region in seconds."), In("end", "Float", default=0.0, min=0.0, step=0.01, description="End of the region in seconds; 0 = to the end."),
            In("custom_rate", "Float", default=0.0, min=0.0, step=0.01, advanced=True, description="Frames per second, when the latent's arch is not a known audio family.")],
    outputs=[Out("latent", "Latent<A>")], device="cpu",
)
def audio_latent_mask(ctx: g.Context, *, latent, start, end, custom_rate) -> dict:
    import torch

    from graft_core.toolkit.video import with_samples

    if latent.parts:
        raise g.UserError("Audio latent mask takes the sound's latent, and this one holds picture and sound: separate them with Split audio-video "
                          "latent, mask the audio, and put them together again with Join audio-video latent")
    x = latent.samples
    if x.ndim not in (3, 4):
        raise g.UserError(f"an audio latent is [B, C, L] or [B, C, L, F], got {tuple(x.shape)}")
    arch = latent.arch if latent.arch in lat.FAMILIES else lat.CUSTOM
    try:
        fps = lat.rate_of(arch, float(custom_rate))
    except ValueError as e:
        raise g.UserError(str(e)) from None
    n = x.shape[2]
    a = min(int(round(float(start) * fps)), n)
    b = n if float(end) <= 0 else min(max(int(round(float(end) * fps)), a), n)
    if b <= a:
        raise g.UserError(f"the range {start:g}-{end:g} s covers no latent frame (the latent is {n / fps:.2f} s)")
    m = torch.zeros((x.shape[0], 1, n) + ((1,) if x.ndim == 4 else ()), dtype=torch.float32)
    m[:, :, a:b] = 1.0
    return {"latent": with_samples(latent, x, noise_mask=m)}


@g.node(
    id="VAEEncodeAudio", version="1.0", title="VAE encode audio", category="audio/latent", keywords=["audio to latent", "encode audio"],
    description="Encode audio into a latent with an audio VAE. The audio is resampled to the VAE's sample rate and, where the VAE needs it, made mono or stereo.",
    type_params={"A": g.arch()},
    inputs=[In("vae", "Vae<A>", label="VAE", requires=["encoder"]), In("audio", AUDIO)],
    outputs=[Out("latent", "Latent<A>")], device="gpu", models=["vae"],
)
def vae_encode_audio(ctx: g.Context, *, vae, audio) -> dict:
    from graft_core.toolkit.family import vae_for

    x, rate = _read(ctx, audio)
    want = int(vae.descriptor.get("sample_rate") or 0)
    if want and want != rate:
        x, rate = _dsp(ops.resample, x, rate, want), want
    chans = int(vae.descriptor.get("audio_channels") or 0)
    if chans == 1:
        x = ops.to_mono(x)
    elif chans == 2:
        x = ops.to_stereo(x)
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry):
        samples = vae_for(vae.descriptor).encode(entry.module, x.unsqueeze(0), tile=None, overlap=0, check=ctx.check_cancelled)
    return {"latent": g.LatentValue(samples=samples, arch=vae.arch, sample_rate=rate)}


@g.node(
    id="VAEDecodeAudio", version="1.0", title="VAE decode audio", category="audio/latent", keywords=["latent to audio", "decode audio", "vocoder"],
    description="Decode an audio latent into audio with an audio VAE (the family's decoder and vocoder, picked by the VAE).",
    type_params={"A": g.arch()},
    inputs=[In("vae", "Vae<A>", label="VAE"), In("latent", "Latent<A>")],
    outputs=[Out("audio", AUDIO)], device="gpu", models=["vae"],
)
def vae_decode_audio(ctx: g.Context, *, vae, latent) -> dict:
    from graft_core.toolkit.family import vae_for

    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry):
        wave = vae_for(vae.descriptor).decode(entry.module, latent.samples, tile=None, overlap=0, check=ctx.check_cancelled)
    rate = int(vae.descriptor.get("sample_rate") or latent.sample_rate or 0)
    if rate <= 0:
        raise g.UserError("this VAE does not say its audio sample rate")
    if wave.ndim == 2:
        wave = wave.unsqueeze(0)
    return {"audio": g.AudioValue(waveform=wave.detach().float().cpu().clamp(-1.0, 1.0).contiguous(), sample_rate=rate)}
