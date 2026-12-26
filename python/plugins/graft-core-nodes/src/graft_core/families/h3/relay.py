"""MiniMax H3 relay hires (MiniMaxH3RelayHires): a take sampled small decides the clip, its frames are upscaled to the target
size, encoded, and the transformer redraws only their detail in a few steps from a middle sigma, the sound kept as it is.

Behaviour of ComfyUI-H3-RelayHires `H3RelayHires` (tazmannner, MIT; SOURCE.md): the frames go through an upscale model at its own
scale and are area-resized to width x height (bicubic when the model's output is smaller), or through Lanczos without one; the
video VAE encodes them; the sampler runs `steps` euler steps on linspace(sigma_start, 0, steps + 1) with one pass (CFG 1) on the
take's conditioning, the take's sound part kept (noise mask 0); keyframes of the conditioning made for the take's size are
dropped (the redrawn frames carry them); a window > 0 runs the generated video's attention in temporal windows with anchor frames
(adapter `windowed`). Graft encodes with the H3 video VAE itself, so the tiny taeh3 encoder and its low-band correction
(`assist_vae`) have no counterpart here.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.conditioning import references
from graft_core.families.h3 import config as C
from graft_core.families.h3.adapter import PIECES_KEY, REF2VA_DESCS, WINDOW_KEY
from graft_core.sampling import settings

ARCH = "h3"
UPSCALE_TY = "Opaque<graft.core.upscale_model>"
CHUNK = 8  # frames upscaled at a time


def target_frames(ctx: g.Context, frames: torch.Tensor, width: int, height: int, upscale_model: Any = None) -> torch.Tensor:
    """[N, H, W, 3] -> [N, height, width, 3] float32 0..1: through the upscale model at its scale then area-resized (bicubic
    up), a few frames at a time, or Lanczos."""
    from graft_core.image.scale import resize_image
    from graft_core.image.upscale import release_after_use, upscale_image

    out = []
    for i in range(0, frames.shape[0], CHUNK):
        x = frames[i:i + CHUNK, ..., :3].float()
        if upscale_model is None:
            out.append(resize_image(x, width, height, "lanczos").clamp(0, 1).cpu())
            continue
        s = upscale_image(ctx, upscale_model, x, 512, 32, progress=False).movedim(-1, 1)
        mode = "area" if s.shape[-1] >= width else "bicubic"
        s = F.interpolate(s.clamp(0, 1), size=(height, width), mode=mode, **({} if mode == "area" else {"align_corners": False}))
        out.append(s.clamp(0, 1).movedim(1, -1).float().cpu())
        ctx.check_cancelled()
    if upscale_model is not None:
        release_after_use(ctx, upscale_model)
    return torch.cat(out)


def fitting_keyframes(cond: g.ConditioningValue, h: int, w: int) -> tuple[g.ConditioningValue, int]:
    """The conditioning without the keyframes (FL2VA or frame guides) whose latent is not of the target's latent size h x w,
    and how many were dropped."""
    dropped = 0
    entries = []
    for e in cond.entries:
        keep = []
        for r in references.of(e):
            if r.desc not in REF2VA_DESCS and tuple(r.latent.shape[-2:]) != (h, w):
                dropped += 1
                continue
            keep.append(r)
        extras = {k: v for k, v in (e.extras or {}).items() if k != references.KEY and not str(k).startswith(references.TENSOR)}
        entries.append(g.CondEntry(cross_attn=e.cross_attn, pooled=e.pooled, extras=extras))
        one = g.ConditioningValue(arch=cond.arch, entries=[entries[-1]])
        for r in keep:
            one = references.add(one, r.latent, id=r.id, desc=r.desc, src_bbox=r.src_bbox, tgt_bbox=r.tgt_bbox)
        entries[-1] = one.entries[0]
    return g.ConditioningValue(arch=cond.arch, entries=entries), dropped


def relay_model(model: g.ModelHandle, window: int, anchor_stride: int) -> g.ModelHandle:
    """The model with the sound part kept (denoise 0), its wide layers in pieces and, with a window, the windowed video attention."""
    descriptor = dict(model.descriptor)
    sampling = dict(descriptor.get("sampling") or {})
    per_part = {k: dict(v) for k, v in (sampling.get("per_part") or {}).items()}
    per_part["audio"] = {**per_part.get("audio", {}), "denoise": 0.0}
    descriptor["sampling"] = {**sampling, "per_part": per_part}
    descriptor[PIECES_KEY] = True
    if window > 0:
        descriptor[WINDOW_KEY] = {"window": int(window), "anchor_stride": int(anchor_stride)}
        descriptor = settings.note(descriptor, "relay_hires.window", "Relay hires (MiniMax H3)", descriptor[WINDOW_KEY])
    return g.ModelHandle(descriptor=descriptor, key=model.key, arch=model.arch)


def sigmas_of(sigma_start: float, steps: int) -> list[float]:
    return [float(s) for s in torch.linspace(float(sigma_start), 0.0, int(steps) + 1)]


@g.node(
    id="MiniMaxH3RelayHires",
    version="1.0",
    title="Relay hires (MiniMax H3)",
    category="latent/upscale",
    keywords=["relay hires", "h3 relay hires", "hires fix video", "detail pass", "upscale and redraw", "2 mp", "minimax", "h3"],
    description="Redraw a MiniMax H3 take at a larger size: its frames are upscaled to width x height (with an upscale model at "
                "its own scale, then resized; Lanczos without one), encoded by the video VAE, and the transformer redraws their "
                "detail in a few euler steps from sigma_start down to 0 on the take's conditioning (one pass), its sound kept as "
                "it is. 0.60 keeps a 0.5 MP take, higher redraws more. A window over 0 lets each video frame see only the latent "
                "frames near it and every anchor_stride-th one (faster at 2 MP; keep the anchors, or still lines boil). "
                "Keyframes made for the take's size are dropped: the frames already show them. Decode the result with Split "
                "audio-video latent and VAE decode.",
    inputs=[
        In("model", "Model<h3>", description="The take's model (Ref2VA or FL2VA), usually with a few-step LoRA."),
        In("positive", "Conditioning<h3>", description="The take's conditioning."),
        In("latent", "Latent<h3>", description="The take's latent (Empty MiniMax H3 latent or the sampled one): its frame count, and the sound that is kept."),
        In("images", "Image", description="The take's frames (decoded, or rendered)."),
        In("vae", "Vae<h3>", label="Video VAE", requires=["encoder"]),
        In("width", "Int", default=1920, min=64, max=8192, step=32),
        In("height", "Int", default=1088, min=64, max=8192, step=32),
        In("upscale_model", UPSCALE_TY, optional=True, description="An upscale model (Load upscale model); none: Lanczos."),
        In("sigma_start", "Float", default=0.60, min=0.05, max=0.95, step=0.01,
           description="Where the redraw starts: 0.60 for a 0.5 MP take keeps it, 0.45 from 1 MP; higher redraws more."),
        In("steps", "Int", default=1, min=1, max=8),
        In("window", "Int", default=0, min=0, max=16, description="Latent frames on either side a video frame attends to (0 = all)."),
        In("anchor_stride", "Int", default=8, min=1, max=64, advanced=True, description="With a window: every n-th latent frame is seen by all."),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed()),
        In("tiled", "Bool", default=True, widget=g.w.toggle(), advanced=True, description="Encode the frames in spatial tiles."),
    ],
    outputs=[Out("latent", "Latent<h3>")],
    device="gpu",
    models=["model", "vae", "upscale_model"],
    chain=True,
    cache="disk",
)
def minimax_h3_relay_hires(ctx: g.Context, *, model: g.ModelHandle, positive: g.ConditioningValue, latent: g.LatentValue, images: g.ImageValue,
                           vae: g.ModelHandle, width: int, height: int, upscale_model: Any = None, sigma_start: float = 0.60, steps: int = 1,
                           window: int = 0, anchor_stride: int = 8, seed: int = 0, tiled: bool = True) -> dict:
    from graft_core.components.vae.registry import vae_for
    from graft_core.families.h3 import video_vae
    from graft_core.sampling.run import Request, sample

    if vae.descriptor.get("vae") != video_vae.VAE_ID:
        raise g.UserError("the VAE input takes the MiniMax H3 video VAE")
    if width % (C.SPATIAL * C.PATCH) or height % (C.SPATIAL * C.PATCH):
        raise g.UserError(f"MiniMax H3 needs sides that are multiples of {C.SPATIAL * C.PATCH}, got {width}x{height}")
    parts = latent.parts or {}
    if "video" not in parts or "audio" not in parts:
        raise g.UserError("relay hires needs the take's joint latent (Empty MiniMax H3 latent or the sampled one)")
    want = int(parts["video"].shape[2])
    frames = images.tensor
    if frames.shape[0] < C.MIN_FRAMES or C.align_frames(frames.shape[0]) != frames.shape[0] or C.latent_frames(frames.shape[0]) != want:
        raise g.UserError(f"the take has {want} latent frames; {frames.shape[0]} frames came in (MiniMax H3 takes {C.FRAMES_RULE.split('-')[0]} "
                          f"frames, the take's count)")
    up = target_frames(ctx, frames, int(width), int(height), upscale_model)
    pixels = up.permute(3, 0, 1, 2).unsqueeze(0).contiguous()
    del up
    codec = vae_for(vae.descriptor)
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry):
        video = codec.encode(entry.module, pixels, tile=512 if tiled else None, overlap=128, check=ctx.check_cancelled).float().cpu()
    del pixels
    if tuple(video.shape[2:3]) != (want,):
        raise g.UserError(f"the encoded frames give {video.shape[2]} latent frames, the take {want}")
    h, w = int(video.shape[-2]), int(video.shape[-1])
    cond, dropped = fitting_keyframes(positive, h, w)
    audio = parts["audio"]
    joint = g.LatentValue(samples=video, arch=latent.arch, parts={"video": video, "audio": audio}, fps=latent.fps,
                          sample_rate=latent.sample_rate)
    sig = sigmas_of(sigma_start, steps)
    ctx.log.info("MiniMax H3 relay hires: %dx%d x%d -> %dx%d via %s, sigmas %s, window %d%s", frames.shape[2], frames.shape[1], frames.shape[0],
                 width, height, "the upscale model" if upscale_model is not None else "lanczos", [round(s, 3) for s in sig], window,
                 f", {dropped} keyframe(s) of the take's size dropped" if dropped else "")
    req = Request(seed=int(seed), steps=int(steps), cfg=1.0, sampler="euler", scheduler="simple", sigmas=sig)
    out = sample(ctx, model=relay_model(model, int(window), int(anchor_stride)), positive=cond, negative=None, latent=joint, req=req)
    return {"latent": out}
