"""Save Video beyond mp4 and webm: GIF, animated WebP, APNG and ProRes (with alpha), loop count, ping-pong, deliverable
encode presets, and a stream-copy remux. The frame loop is the same pipe as video_io.encode: rgb24 (rgba with an alpha
plane) bytes into ffmpeg, never temp images."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import In

from graft_media import common, sinks
from graft_media import ffmpeg as ff
from graft_media import video_io as vio

FORMATS = ["mp4", "webm", "gif", "webp", "apng", "prores"]
ANIMATED = ("gif", "webp", "apng")
EXTENSION = {"mp4": "mp4", "webm": "webm", "gif": "gif", "webp": "webp", "apng": "apng", "prores": "mov"}
PRORES_PROFILES = {"proxy": 0, "lt": 1, "standard": 2, "hq": 3, "4444": 4}
DITHERS = ["bayer", "floyd_steinberg", "sierra2_4a", "none"]

# Deliverable encode presets: each sets the format, codec, quality and pixel format (and the ProRes profile) in one choice.
PRESETS: dict[str, dict] = {
    "web_h264": dict(format="mp4", codec="h264", quality=80, pixel_format="yuv420p"),
    "web_small": dict(format="mp4", codec="h264", quality=55, pixel_format="yuv420p"),
    "web_vp9": dict(format="webm", codec="vp9", quality=75, pixel_format="yuv420p"),
    "high_quality_h264": dict(format="mp4", codec="h264", quality=95, pixel_format="yuv420p"),
    "archive_h265": dict(format="mp4", codec="h265", quality=90, pixel_format="yuv420p"),
    "master_prores_hq": dict(format="prores", prores_profile="hq"),
    "master_prores_4444": dict(format="prores", prores_profile="4444"),
    "share_gif": dict(format="gif", dither="bayer"),
    "share_webp": dict(format="webp", quality=80, lossless=False),
}
PRESET_CHOICES = ["custom", *PRESETS]


def extra_inputs() -> list[In]:
    """The inputs the format work adds to Save video and its file version (appended after the existing ones)."""
    return [
        In("preset", "String", default="custom", choices=PRESET_CHOICES,
           description="A deliverable preset sets format, codec, quality and pixel format at once; custom uses the inputs below."),
        In("prores_profile", "String", default="hq", choices=list(PRORES_PROFILES), advanced=True, description="ProRes profile (format prores)."),
        In("alpha", "Mask", optional=True, description="Opacity per frame (1 = opaque) for ProRes 4444, animated WebP and APNG; a single mask applies to every frame."),
        In("loop", "Int", default=0, min=0, max=65535, step=1, advanced=True, description="GIF, WebP and APNG: how many times it plays; 0 = forever."),
        In("ping_pong", "Bool", default=False, advanced=True, description="Play forward then back: the frames are followed by the same frames reversed (without repeating the ends)."),
        In("dither", "String", default="bayer", choices=DITHERS, advanced=True, description="GIF palette dither."),
        In("lossless", "Bool", default=False, advanced=True, description="Animated WebP: lossless instead of quality-based."),
    ]


@dataclass
class Options:
    format: str = "mp4"
    codec: str = "auto"
    quality: int = 80
    pixel_format: str = "yuv420p"
    preset: str = "custom"
    prores_profile: str = "hq"
    loop: int = 0
    ping_pong: bool = False
    dither: str = "bayer"
    lossless: bool = False

    def resolved(self) -> "Options":
        if self.preset == "custom":
            return self
        if self.preset not in PRESETS:
            raise g.UserError(f"unknown preset {self.preset!r}; choose one of {', '.join(PRESET_CHOICES)}")
        return replace(self, **PRESETS[self.preset])


def ping_pong(frames: torch.Tensor) -> torch.Tensor:
    """Frames then the same frames reversed without the two ends: n frames become 2n-2 (n < 3 stays as it is)."""
    if frames.shape[0] < 3:
        return frames
    return torch.cat([frames, frames.flip(0)[1:-1]], dim=0)


def alpha_plane(alpha: g.MaskValue | torch.Tensor | None, n: int, h: int, w: int) -> torch.Tensor | None:
    """The mask as `[n, h, w]` float 0..1 matching the frames; one mask is repeated over every frame."""
    if alpha is None:
        return None
    t = alpha.tensor if isinstance(alpha, g.MaskValue) else alpha
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.ndim == 4:
        t = t[..., 0]
    if t.ndim != 3 or t.shape[1:] != (h, w):
        raise g.UserError(f"alpha must be a mask of {w}x{h} like the frames, got {tuple(t.shape)}")
    if t.shape[0] == 1 and n > 1:
        t = t.expand(n, h, w)
    elif t.shape[0] != n:
        raise g.UserError(f"alpha has {t.shape[0]} masks for {n} frames; give one mask or one per frame")
    return t.detach().float().clamp(0.0, 1.0)


def plays(loop: int) -> int:
    return max(int(loop), 0)


def _gif_loop(loop: int) -> int:
    """ffmpeg's gif `-loop`: 0 forever, -1 play once, N repeats after the first play."""
    p = plays(loop)
    return 0 if p == 0 else (-1 if p == 1 else p - 1)


def _args(fmt: str, o: Options, has_alpha: bool, profile: int | None, w: int) -> tuple[list[str], list[str], str, bool]:
    """(video filter chain, output codec args, muxer, takes audio)."""
    if fmt == "gif":
        graph = f"split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither={o.dither}"
        return [graph], ["-loop", str(_gif_loop(o.loop))], "gif", False
    if fmt == "webp":
        if "libwebp_anim" not in ff.encoders():
            raise g.UserError("this ffmpeg build has no animated WebP encoder (libwebp_anim); choose another format or install a fuller ffmpeg build")
        q = min(max(int(o.quality), 0), 100)
        if o.lossless:
            pix = "bgra"
            args = ["-lossless", "1", "-quality", "100", "-compression_level", "4"]
        else:
            pix = "yuva420p" if has_alpha else "yuv420p"
            args = ["-lossless", "0", "-quality", str(q), "-compression_level", "4"]
        return [], ["-c:v", "libwebp_anim", *args, "-loop", str(plays(o.loop)), "-pix_fmt", pix], "webp", False
    if fmt == "apng":
        return [], ["-c:v", "apng", "-plays", str(plays(o.loop)), "-pix_fmt", "rgba" if has_alpha else "rgb24"], "apng", False
    if "prores_ks" not in ff.encoders():
        raise g.UserError("this ffmpeg build has no ProRes encoder (prores_ks); choose another format or install a fuller ffmpeg build")
    assert profile is not None
    pad = [] if profile == 4 or w % 2 == 0 else ["pad=ceil(iw/2)*2:ih"]
    pix = ("yuva444p10le" if has_alpha else "yuv444p10le") if profile == 4 else "yuv422p10le"
    return pad, ["-c:v", "prores_ks", "-profile:v", str(profile), "-vendor", "apl0", "-pix_fmt", pix], "mov", True


def encode_ext(ctx: g.Context, frames: torch.Tensor, fps: float, out: Path, o: Options, *, alpha: torch.Tensor | None = None,
               audio: Path | None = None) -> float:
    """Encode `[F, H, W, 3]` frames as gif, webp, apng or prores. Returns the length in seconds."""
    fmt = o.format
    if not (fps > 0 and math.isfinite(fps)):
        raise g.UserError(f"fps must be positive, got {fps}")
    n, h, w, _ = frames.shape
    if n < 1:
        raise g.UserError("there are no frames to encode")
    profile = None
    if fmt == "prores":
        if o.prores_profile not in PRORES_PROFILES:
            raise g.UserError(f"prores_profile must be one of {', '.join(PRORES_PROFILES)}, got {o.prores_profile!r}")
        profile = PRORES_PROFILES[o.prores_profile]
    uses_alpha = alpha is not None and (fmt in ("webp", "apng") or (fmt == "prores" and profile == 4))
    if alpha is not None and not uses_alpha:
        ctx.log.info("alpha ignored: %s does not store it (use prores 4444, webp or apng)", o.format if fmt != "prores" else "prores " + o.prores_profile)
    if fmt == "gif" and (w > 65535 or h > 65535):
        raise g.UserError("a GIF side may not exceed 65535 pixels")
    vf, codec_args, muxer, takes_audio = _args(fmt, o, uses_alpha, profile, w)
    if audio is not None and not takes_audio:
        ctx.log.info("audio not written: %s files carry no sound", fmt)
        audio = None
    length = n / fps
    raw = "rgba" if uses_alpha else "rgb24"
    bpp = 4 if uses_alpha else 3
    argv = [ff.find("ffmpeg"), *ff.BASE, "-y", "-f", "rawvideo", "-pix_fmt", raw, "-s", f"{w}x{h}", "-framerate", f"{fps:.6f}", "-i", "pipe:0"]
    if audio is not None:
        argv += [*ff.INPUT_OPTS, "-i", ff.url(audio)]
    argv += ["-map", "0:v:0"] + (["-map", "1:a:0"] if audio is not None else [])
    if vf:
        argv += ["-vf", ",".join(vf)]
    argv += [*codec_args, "-fps_mode", "passthrough"]
    if audio is not None:
        argv += ["-af", "apad", "-t", f"{length:.6f}", "-c:a", "pcm_s16le"]
    argv += ["-f", muxer, ff.url(out)]
    per_chunk = max(vio.CHUNK_BYTES // (w * h * bpp), 1)
    with ff.Proc(argv, stdin=True, ctx=ctx) as proc:
        for at in range(0, n, per_chunk):
            ctx.check_cancelled()
            rgb = vio.to_uint8(frames[at : at + per_chunk])
            if uses_alpha:
                a = (alpha[at : at + per_chunk].clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()[..., None]
                rgb = np.concatenate([rgb, a], axis=-1)
            if not proc.write(memoryview(np.ascontiguousarray(rgb))):
                break
            ctx.progress(min(at + per_chunk, n), n, "encode")
        proc.close_stdin()
        proc.finish(f"encoding the {fmt}", ctx)
    return length


def save(ctx: g.Context, node: str, frames: torch.Tensor, fps: float, audio: Path | None, alpha, prefix: str, o: Options) -> dict:
    """The shared body of Save video and its file version: preset, ping-pong, then the mp4/webm path or the new formats."""
    o = o.resolved()
    if o.format not in FORMATS:
        raise g.UserError(f"format must be one of {', '.join(FORMATS)}, got {o.format!r}")
    mask = alpha_plane(alpha, frames.shape[0], frames.shape[1], frames.shape[2])
    if o.ping_pong:
        frames = ping_pong(frames)
        if mask is not None:
            mask = ping_pong(mask)
    chosen = vio.choose(o.format, o.codec) if o.format in ("mp4", "webm") else None
    path = sinks.output_path(ctx, node, prefix, chosen.container if chosen else EXTENSION[o.format])
    try:
        if chosen is not None:
            if mask is not None:
                ctx.log.info("alpha ignored: %s does not store it (use prores 4444, webp or apng)", chosen.container)
            vio.encode(ctx, frames, fps, path, chosen=chosen, crf=vio.crf_for(chosen.family, o.quality), pix_fmt=o.pixel_format, audio=audio)
        else:
            encode_ext(ctx, frames, fps, path, o, alpha=mask, audio=audio)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    info = ff.probe(path, ctx)
    mime = common.video_mime(info)
    return {"file": ctx.emit_file(path, mime, meta=ff.file_meta(info, mime, codec=chosen.encoder if chosen else info.video_codec))}


# ---- remux: change the container, cut or swap the sound, never touch the picture ----

REMUX_FORMATS = ["mp4", "mov", "mkv", "webm"]
REMUX_MUXER = {"mp4": "mp4", "mov": "mov", "mkv": "matroska", "webm": "webm"}
REMUX_AUDIO = {"mp4": "aac", "mov": "aac", "mkv": "aac", "webm": "libopus"}


def remux(ctx: g.Context, src: Path, out: Path, fmt: str, *, start: float, duration: float, drop_audio: bool, audio: Path | None) -> None:
    """Stream-copy the video (and the source audio unless dropped or replaced) into `out`. A start or duration cuts at the
    nearest earlier keyframe. A replacement audio file is the only thing that is encoded (AAC, Opus for webm)."""
    if fmt not in REMUX_FORMATS:
        raise g.UserError(f"format must be one of {', '.join(REMUX_FORMATS)}, got {fmt!r}")
    argv = [ff.find("ffmpeg"), *ff.BASE, "-y"]
    if start > 0:
        argv += ["-ss", ff.seconds(start)]
    argv += [*ff.INPUT_OPTS, "-i", ff.url(src)]
    if audio is not None:
        argv += [*ff.INPUT_OPTS, "-i", ff.url(audio)]
    if duration > 0:
        argv += ["-t", ff.seconds(duration)]
    argv += ["-map", "0:v:0", "-c:v", "copy"]
    if audio is not None:
        argv += ["-map", "1:a:0", "-c:a", REMUX_AUDIO[fmt], "-shortest"]
    elif drop_audio:
        argv += ["-an"]
    else:
        argv += ["-map", "0:a?", "-c:a", "copy"]
    argv += ["-sn", "-dn", "-map_metadata", "-1"]
    if fmt in ("mp4", "mov"):
        argv += ["-movflags", "+faststart"]
    argv += ["-f", REMUX_MUXER[fmt], ff.url(out)]
    ff.run(argv, "remuxing the video (the codecs may not fit that container; use Save video to re-encode)", ctx)
