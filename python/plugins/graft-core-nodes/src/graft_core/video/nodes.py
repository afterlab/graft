"""Video nodes in core: Video values from and to frames, frame rate resampling, frame counts by a family's frames rule,
frame guides, context windows and the video VAE nodes.

A Video value (`graft.VideoValue`) is one clip: frames `[F, H, W, 3]` in 0..1, its fps and optional audio at the
audio's own rate. Wherever a clip and its audio are put together the audio is fitted to the frames by sample count:
`round(frames * sample_rate / fps)` samples, cut or padded with silence (`fit_audio`). graft.media saves, previews
and loads Video values (Save video muxes the audio at its native rate).
"""

from __future__ import annotations

import inspect
import math

import graft as g
import torch
from graft import In, Out

from graft_core.components.vae.registry import vae_for
from graft_core.family.registry import families, find_family
from graft_core.family.descriptor import derive
from graft_core.latent.size import crop_input, crop_to as crop_back
from graft_core.sampling import extensions
from graft_core.video import context, frames as vf
from graft_core.audio.ops import fit_audio
from graft_core.video.guides import FRAME_GUIDES, ROLES, FrameGuides, Guide

GUIDES_TY = f"Opaque<{FRAME_GUIDES}>"
SILENT_RATE = 48000


def _fps(video: g.VideoValue) -> float:
    if video.fps_num and video.fps_den:
        return video.fps_num / video.fps_den
    return float(video.fps)


def _frames_of(video: g.VideoValue) -> torch.Tensor:
    if video.frames is None:
        raise g.UserError("this video is not loaded into memory; load its frames first (Load video)")
    f = video.frames
    if f.ndim != 4 or f.shape[-1] not in (1, 3, 4):
        raise g.UserError(f"video frames must be [frames, height, width, channels], got {tuple(f.shape)}")
    return f.float()[..., :3] if f.shape[-1] != 1 else f.float().expand(*f.shape[:-1], 3)


def _clip(frames: torch.Tensor, fps: float, audio: g.AudioValue | None, like: g.VideoValue | None = None) -> g.VideoValue:
    exact = like is not None and like.fps_num and like.fps_den and abs(_fps(like) - fps) < 1e-9
    return g.VideoValue(frames=frames.contiguous(), fps=float(fps), audio=fit_audio(audio, frames.shape[0], fps),
                        fps_num=like.fps_num if exact else None, fps_den=like.fps_den if exact else None)


@g.node(
    id="VideoFromFrames",
    version="1.0",
    title="Video from frames",
    category="video",
    keywords=["images to video", "frames to video", "make video", "combine frames", "add audio"],
    description="Make a Video value from an image batch (one frame per image) at the given frame rate, with optional audio. "
                "The audio is cut or padded with silence to the clip's length by sample count (its own sample rate is kept).",
    inputs=[
        In("images", "Image"),
        In("fps", "Float", label="FPS", default=24.0, min=0.01, max=1000.0, step=0.001),
        In("audio", "Audio", optional=True),
    ],
    outputs=[Out("video", "Video")],
    device="cpu",
)
def video_from_frames(ctx: g.Context, *, images: g.ImageValue, fps: float, audio: g.AudioValue | None = None) -> dict:
    if fps <= 0:
        raise g.UserError("fps must be above 0")
    frames = images.tensor.float()
    if frames.shape[-1] == 4:
        frames = frames[..., :3]
    return {"video": _clip(frames, float(fps), audio)}


@g.node(
    id="VideoFrames",
    version="1.0",
    title="Video frames",
    category="video",
    keywords=["video to images", "split video", "extract frames", "video audio", "frame count"],
    description="The frames of a Video value as an image batch, with its frame rate, frame count and audio. A clip without "
                "audio gives silence of the clip's length (has audio is then off).",
    inputs=[In("video", "Video")],
    outputs=[Out("images", "Image"), Out("fps", "Float", label="FPS"), Out("frame_count", "Int"), Out("audio", "Audio"),
             Out("has_audio", "Bool")],
    device="cpu",
)
def video_frames(ctx: g.Context, *, video: g.VideoValue) -> dict:
    frames = _frames_of(video)
    fps = _fps(video)
    audio = fit_audio(video.audio, frames.shape[0], fps) if video.audio is not None else g.AudioValue(
        waveform=torch.zeros(1, 1, max(1, round(frames.shape[0] * SILENT_RATE / fps))), sample_rate=SILENT_RATE)
    return {"images": g.ImageValue(tensor=frames.contiguous()), "fps": float(fps), "frame_count": int(frames.shape[0]),
            "audio": audio, "has_audio": video.audio is not None}


def resample_indexes(frames: int, fps_in: float, fps_out: float) -> list[int]:
    """Source frame per output frame at the new rate: the nearest earlier-or-equal source time (frames dropped when
    slowing down, repeated when speeding up); the clip keeps its duration."""
    n = max(1, round(frames * fps_out / fps_in))
    return [min(frames - 1, int(math.floor(i * fps_in / fps_out + 1e-6))) for i in range(n)]


@g.node(
    id="ResampleFps",
    version="1.0",
    title="Resample frame rate",
    category="video",
    keywords=["change fps", "frame rate", "drop frames", "duplicate frames", "retime"],
    description="Change a clip's frame rate by dropping or repeating frames (no interpolation; Interpolate frames makes new "
                "ones). The duration stays the same; the audio is kept and fitted to the new frame count.",
    inputs=[In("video", "Video"), In("fps", "Float", label="FPS", default=24.0, min=0.01, max=1000.0, step=0.001)],
    outputs=[Out("video", "Video"), Out("frame_count", "Int")],
    device="cpu",
)
def resample_fps(ctx: g.Context, *, video: g.VideoValue, fps: float) -> dict:
    if fps <= 0:
        raise g.UserError("fps must be above 0")
    frames = _frames_of(video)
    src = _fps(video)
    idx = resample_indexes(frames.shape[0], src, float(fps))
    out = frames.index_select(0, torch.tensor(idx))
    ctx.log.info("frame rate %.3f -> %.3f: %d -> %d frames", src, fps, frames.shape[0], out.shape[0])
    return {"video": _clip(out, float(fps), video.audio, video), "frame_count": int(out.shape[0])}


def _video_layout(arch: str):
    family = find_family(arch)
    layout = family.layout(arch) if family is not None else None
    if layout is not None and layout.kind == "av":
        layout = (layout.parts or {}).get("video")
    if layout is None or layout.kind != "video":
        known = sorted({f.arch for f in families() if f.layout().kind in ("video", "av")})
        raise g.UserError(f"{arch!r} is not a video family; known video families: {', '.join(known) or 'none loaded'}")
    return layout


@g.node(
    id="VideoLength",
    version="1.0",
    title="Video length",
    category="video",
    keywords=["frames for seconds", "duration", "frame count", "latent frames", "4n+1", "frames rule"],
    description="Frame count for a duration (or a frame count) rounded to a video family's frames rule (Wan 4n+1, LTX 8n+1, "
                "H3 17n+5), with the latent frames it makes and its length in seconds.",
    inputs=[
        In("arch", "String", default="wan21", description="The video family's architecture id (wan21, wan22, ltx2, h3, ...)."),
        In("mode", "String", default="seconds", choices=["seconds", "frames"]),
        In("seconds", "Float", default=5.0, min=0.0, max=36000.0, step=0.01, description="Length of the clip in seconds."),
        In("frames", "Int", default=81, min=1, max=1000000),
        In("fps", "Float", label="FPS", default=16.0, min=0.01, max=1000.0, step=0.001),
        In("rounding", "String", default="nearest", choices=list(vf.MODES)),
    ],
    outputs=[Out("frames", "Int"), Out("latent_frames", "Int"), Out("seconds", "Float")],
    device="cpu",
)
def video_length(ctx: g.Context, *, arch: str, mode: str, seconds: float, frames: int, fps: float, rounding: str) -> dict:
    layout = _video_layout(arch)
    if rounding not in vf.MODES:
        raise g.UserError(f"rounding must be one of {list(vf.MODES)}, got {rounding!r}")
    if fps <= 0:
        raise g.UserError("fps must be above 0")
    n = vf.frames_for_seconds(layout, seconds, fps, rounding) if mode == "seconds" else vf.valid_frames(layout, frames, rounding)
    return {"frames": int(n), "latent_frames": int(vf.latent_frames(layout, n)), "seconds": float(vf.seconds_for_frames(n, fps))}


@g.node(
    id="FrameGuide",
    version="1.0",
    title="Frame guide",
    category="video",
    keywords=["keyframe", "first frame", "last frame", "first last frame", "reference image", "control frame", "flf2v"],
    description="Add a guide to a list for a video model: a picture (or several consecutive frames) at a frame of the clip. "
                "Keyframe: the clip passes through it there (frame 0 = first frame, -1 = last frame). Reference: an identity "
                "or style picture, not a frame of the clip. Control: a control frame (pose, depth) at that frame.",
    inputs=[
        In("guides", GUIDES_TY, optional=True, description="Guides to add to (none: a new list)."),
        In("image", "Image", description="One picture, or a batch of consecutive frames starting at the frame index."),
        In("frame_index", "Int", default=0, min=-1000000, max=1000000, description="Pixel frame; negative counts from the end."),
        In("strength", "Float", default=1.0, min=0.0, max=1.0, step=0.01, description="How closely the clip keeps to the guide, 0 to 1."),
        In("role", "String", default="keyframe", choices=list(ROLES)),
    ],
    outputs=[Out("guides", GUIDES_TY)],
    device="cpu",
)
def frame_guide(ctx: g.Context, *, image: g.ImageValue, frame_index: int, strength: float, role: str,
                guides: FrameGuides | None = None) -> dict:
    base = guides if guides is not None else FrameGuides()
    pixels = image.tensor.float()[..., :3].contiguous()
    return {"guides": base.add(Guide(pixels, int(frame_index), float(strength), str(role)))}


@g.node(
    id="ContextWindows",
    version="1.0",
    title="Context windows",
    category="sampling/advanced",
    keywords=["long video", "sliding window", "context options", "freenoise", "loop video", "uniform context"],
    description="Sample a clip longer than the model's length in overlapping windows whose predictions are blended every "
                "step. Window and overlap are in pixel frames, rounded to the family's frames rule. Looped windows wrap "
                "around so the clip loops. Changes the model's descriptor only.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("window_frames", "Int", default=81, min=1, max=100000, description="Pixel frames per window."),
        In("overlap_frames", "Int", default=16, min=0, max=100000, description="Pixel frames shared by neighbouring windows."),
        In("schedule", "String", default="uniform", choices=list(context.SCHEDULES)),
        In("fuse", "String", default="pyramid", choices=list(context.FUSES), description="Blend weights across a window."),
        In("causal_anchor", "Bool", default=False, widget=g.w.toggle(), advanced=True,
           description="Give each later window the frame before it as a throwaway first frame (causal models)."),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    models=["model"],
)
def context_windows(ctx: g.Context, *, model, window_frames: int, overlap_frames: int, schedule: str, fuse: str,
                    causal_anchor: bool) -> dict:
    family = find_family(model.arch)
    kind = family.layout(model.arch).kind if family is not None else "video"
    if kind in ("image", "audio"):
        raise g.UserError(f"Context windows cut a long clip into pieces, and {family.title} makes {'still pictures' if kind == 'image' else 'sound'}: "
                          "take the node out (Tiled upscale works on large pictures piece by piece)")
    if schedule not in context.SCHEDULES or fuse not in context.FUSES:
        raise g.UserError(f"schedule must be one of {list(context.SCHEDULES)} and fuse one of {list(context.FUSES)}")
    descriptor = extensions.with_hook(model.descriptor, context.HOOK, window_frames=int(window_frames),
                                      overlap_frames=int(overlap_frames), schedule=schedule, fuse=fuse,
                                      causal_anchor=bool(causal_anchor))
    return {"model": derive(model, **{extensions.HOOKS_KEY: descriptor[extensions.HOOKS_KEY]})}


# --- video VAE nodes ---------------------------------------------------------------------------------------------


def _accepts(fn, name: str) -> bool:
    params = inspect.signature(fn).parameters.values()
    return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def _codec_kwargs(fn, ctx: g.Context, chunk: int) -> dict:
    kw = {}
    if _accepts(fn, "memory_mode"):
        kw["memory_mode"] = ctx.memory_mode
    if chunk and _accepts(fn, "chunk"):
        kw["chunk"] = int(chunk)
    return kw


def _video_vae(vae: g.ModelHandle) -> None:
    if str(vae.descriptor.get("vae") or "kl") == "kl":
        raise g.UserError("this is an image VAE: encode or decode the frames as an image batch with VAE encode / VAE decode")


def family_fps(arch: str) -> float:
    """The frame rate the clips of `arch`'s family play at; 24 when the family does not say."""
    family = find_family(arch)
    return (family.layout(arch).fps if family is not None else None) or 24.0


def _vae_layout(vae: g.ModelHandle):
    entry = vae_for(vae.descriptor)
    layout = entry.layout(vae.arch) if entry.layout is not None else None
    if layout is None:
        family = find_family(vae.arch)
        layout = family.layout(vae.arch) if family is not None else None
    if layout is not None and layout.kind == "av":
        layout = (layout.parts or {}).get("video")
    return layout if layout is not None and layout.kind == "video" else None


@g.node(
    id="VAEEncodeVideo",
    version="1.0",
    title="VAE encode video",
    category="latent/vae",
    keywords=["encode video", "video to latent", "video vae encode", "VAEEncode video"],
    description="Encode a clip with a video VAE into one video latent [1, C, T, h, w] that keeps the clip's fps. Frames are cut "
                "to the VAE's frame rule (e.g. 4n+1) and sides to its multiple. Long clips run in time chunks and, when "
                "tiled or short of memory, in spatial tiles.",
    type_params={"A": g.arch()},
    inputs=[
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("video", "Video"),
        In("tiled", "Bool", default=False, widget=g.w.toggle(), description="Encode in overlapping spatial tiles."),
        In("tile_size", "Int", default=512, min=128, max=4096, step=32, advanced=True, description="Tile side in pixels."),
        In("temporal_chunk", "Int", default=0, min=0, max=1024, advanced=True,
           description="Latent frames per time chunk after the first (VAEs that chunk in time); 0 = the VAE's own choice."),
    ],
    outputs=[Out("latent", "Latent<A>")],
    device="gpu",
    models=["vae"],
)
def vae_encode_video(ctx: g.Context, *, vae: g.ModelHandle, video: g.VideoValue, tiled: bool, tile_size: int,
                     temporal_chunk: int) -> dict:
    _video_vae(vae)
    if not vae.descriptor.get("can_encode", True):
        raise g.UserError("vae.no_encoder: this VAE file has no usable encoder (a decoder-only VAE decodes only)")
    frames = _frames_of(video)
    layout = _vae_layout(vae)
    keep = vf.valid_frames(layout, frames.shape[0], "down") if layout is not None else frames.shape[0]
    if keep > frames.shape[0]:
        raise g.UserError(f"the clip has {frames.shape[0]} frames; this VAE needs at least {keep}")
    mult = layout.pixel_multiple if layout is not None else int(vae.descriptor.get("spatial") or 8)
    h, w = frames.shape[1] // mult * mult, frames.shape[2] // mult * mult
    if h < mult or w < mult:
        raise g.UserError(f"the frames ({frames.shape[2]}x{frames.shape[1]}) are smaller than the VAE's {mult}-pixel step")
    if (keep, h, w) != tuple(frames.shape[:3]):
        ctx.log.info("clip %dx%d x%d cut to %dx%d x%d (frames rule, multiple of %d)", frames.shape[2], frames.shape[1],
                     frames.shape[0], w, h, keep, mult)
    pixels = frames[:keep, :h, :w].permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    codec = vae_for(vae.descriptor)
    entry = ctx.models.materialize(vae)
    workspace = 0
    if codec.workspace is not None and layout is not None:  # idle models leave for an encode as they do for a decode
        workspace = codec.workspace((1, layout.channels, (keep - 1) // (layout.temporal or 1) + 1, h // layout.spatial, w // layout.spatial),
                                    entry.module)
    with ctx.models.use(entry, workspace=workspace):
        samples = codec.encode(entry.module, pixels, tile=tile_size if tiled else None, overlap=tile_size // 4, check=ctx.check_cancelled,
                               **_codec_kwargs(codec.encode, ctx, temporal_chunk))
    if samples.ndim != 5:
        raise g.UserError(f"this VAE gave a {samples.ndim}-D latent for a clip; it is not a video VAE")
    return {"latent": g.LatentValue(samples=samples.float().cpu(), arch=vae.arch, fps=_fps(video))}


@g.node(
    id="VAEDecodeVideo",
    version="1.1",
    title="VAE decode video",
    category="latent/vae",
    keywords=["decode video", "latent to video", "video vae decode", "VAEDecode video"],
    description="Decode a video latent into a clip at the latent's fps (or the one given), with optional audio fitted to the "
                "clip's length. Long latents run in time chunks; tiled (or short of memory) in spatial tiles.",
    type_params={"A": g.arch()},
    inputs=[
        In("vae", "Vae<A>", label="VAE"),
        In("latent", "Latent<A>"),
        In("fps", "Float", label="FPS", default=0.0, min=0.0, max=1000.0, step=0.001, description="0 = the latent's fps (else the model family's)."),
        In("audio", "Audio", optional=True),
        In("tiled", "Bool", default=False, widget=g.w.toggle()),
        In("tile_size", "Int", default=512, min=128, max=4096, step=32, advanced=True, description="Tile side in pixels."),
        In("overlap", "Int", default=64, min=0, max=1024, step=8, advanced=True, description="Tile overlap in pixels."),
        In("temporal_chunk", "Int", default=0, min=0, max=1024, advanced=True,
           description="Latent frames per time chunk after the first (VAEs that chunk in time); 0 = the VAE's own choice."),
        crop_input(),
    ],
    outputs=[Out("video", "Video")],
    device="gpu",
    models=["vae"],
)
def vae_decode_video(ctx: g.Context, *, vae: g.ModelHandle, latent: g.LatentValue, fps: float, tiled: bool, tile_size: int,
                     overlap: int, temporal_chunk: int, crop_to: str = "", audio: g.AudioValue | None = None) -> dict:
    _video_vae(vae)
    samples = latent.samples
    if samples.ndim != 5:
        raise g.UserError(f"VAE decode video takes a video latent [B, C, T, h, w], got {tuple(samples.shape)}")
    if samples.shape[0] != 1:
        raise g.UserError(f"the latent holds {samples.shape[0]} clips; a Video value is one clip (VAE decode gives all frames)")
    want = vae.descriptor.get("latent_channels")
    if want is not None and samples.shape[1] != want:
        raise g.UserError(f"this VAE works on {want}-channel latents, the latent has {samples.shape[1]}")
    codec = vae_for(vae.descriptor)
    entry = ctx.models.materialize(vae)
    workspace = codec.workspace(tuple(int(n) for n in samples.shape), entry.module) if codec.workspace is not None else 0
    with ctx.models.use(entry, workspace=workspace):
        out = codec.decode(entry.module, samples, tile=tile_size if tiled else None, overlap=overlap, check=ctx.check_cancelled,
                           **_codec_kwargs(codec.decode, ctx, temporal_chunk))
    if out.ndim != 5:
        raise g.UserError(f"this VAE decoded a {out.ndim}-D result; it is not a video VAE")
    rate = float(fps) or float(latent.fps or 0.0) or family_fps(latent.arch)
    out = crop_back(ctx, out[0, :3], crop_to, vae.arch)  # [3, F, H, W]
    frames = out.permute(1, 2, 3, 0).float().cpu().clamp_(0.0, 1.0)
    return {"video": _clip(frames, rate, audio)}
