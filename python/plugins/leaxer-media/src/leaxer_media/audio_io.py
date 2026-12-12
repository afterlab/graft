"""Audio through ffmpeg: extract a time range, a silent track, transcode, and the decision what a viewer can play."""

from __future__ import annotations

from pathlib import Path

import leaxer as lx

from leaxer_media import ffmpeg as ff

# format -> (extension, mime, ffmpeg arguments for quality q in 0..100)
FORMATS = {
    "flac": ("flac", "audio/flac"),
    "wav": ("wav", "audio/wav"),
    "mp3": ("mp3", "audio/mpeg"),
    "opus": ("opus", "audio/ogg"),
}
PLAYABLE_FORMATS = ("wav", "flac", "mp3", "ogg")  # ffprobe format_name; ogg only with vorbis


def encode_args(fmt: str, quality: int) -> list[str]:
    q = min(max(int(quality), 0), 100)
    have = ff.encoders()
    need = {"mp3": "libmp3lame", "opus": "libopus"}.get(fmt)
    if need and need not in have:
        raise lx.UserError(f"this ffmpeg build has no {need} encoder, so {fmt} cannot be written; choose flac or wav")
    if fmt == "flac":
        return ["-c:a", "flac", "-compression_level", "8"]
    if fmt == "wav":
        return ["-c:a", "pcm_s16le"]
    if fmt == "mp3":
        return ["-c:a", "libmp3lame", "-q:a", str(round(9 - q * 0.09))]  # VBR: 100 -> V0, 0 -> V9
    if fmt == "opus":
        return ["-c:a", "libopus", "-b:a", f"{round(24 + q * 1.4)}k", "-vbr", "on", "-f", "ogg"]
    raise lx.UserError(f"format must be one of {list(FORMATS)}, got {fmt!r}")


def _range(start: float, duration: float) -> list[str]:
    out = ["-ss", ff.seconds(start)] if start > 0 else []
    return out + (["-t", ff.seconds(duration)] if duration > 0 else [])


def extract_flac(ctx: lx.Context, src: Path, out: Path, *, start: float = 0.0, duration: float = 0.0) -> None:
    """The audio of `src` in the range, losslessly as FLAC (a video's picture is dropped)."""
    ff.run([ff.find("ffmpeg"), *ff.BASE, "-y", *_range(start, duration), *ff.INPUT_OPTS, "-i", ff.url(src), "-map", "0:a:0", "-vn", "-sn",
            "-c:a", "flac", "-f", "flac", ff.url(out)], "extracting the audio", ctx)


def silent_flac(ctx: lx.Context, out: Path, duration: float, *, sample_rate: int = 44100, channels: int = 2) -> None:
    layout = "mono" if channels == 1 else "stereo"
    ff.run([ff.find("ffmpeg"), *ff.BASE, "-y", "-f", "lavfi", "-i", f"anullsrc=r={sample_rate}:cl={layout}", "-t", ff.seconds(max(duration, 0.001)),
            "-c:a", "flac", "-f", "flac", ff.url(out)], "making a silent track", ctx)


def transcode(ctx: lx.Context, src: Path, out: Path, fmt: str, quality: int, *, start: float = 0.0, duration: float = 0.0) -> None:
    ff.run([ff.find("ffmpeg"), *ff.BASE, "-y", *_range(start, duration), *ff.INPUT_OPTS, "-i", ff.url(src), "-map", "0:a:0", "-vn", "-sn",
            *encode_args(fmt, quality), *(["-f", fmt] if fmt in ("wav", "mp3", "flac") else []), ff.url(out)], "encoding the audio", ctx)


def viewer_suffix(info: ff.MediaInfo) -> str | None:
    """File suffix when `src` can be kept as it is for the app's decoder (wav, flac, mp3, ogg vorbis), else None."""
    names = set(info.format_name.split(","))
    if "wav" in names and info.audio_codec.startswith("pcm"):
        return ".wav"
    if "flac" in names:
        return ".flac"
    if "mp3" in names:
        return ".mp3"
    if "ogg" in names and info.audio_codec == "vorbis":
        return ".ogg"
    return None
