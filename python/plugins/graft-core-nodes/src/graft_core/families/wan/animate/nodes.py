"""Wan 2.2 Animate nodes: Load Wan Animate model, Wan Animate to video (one 77-frame segment: the reference character,
the pose and face videos of the driving clip, optional background and person mask for replacement, the previous
segment's last frames to continue from), Wan Animate decode (the reference latent frame dropped, the overlap frames of a
continuing segment dropped, appended to the video so far) and Wan Animate preprocess (`preprocess.py`: pose and face
videos from a driving clip). Text, CLIP vision, sampling and the VAE are the Wan and shared nodes.

A long driving video is several segments: segment k starts at frame k x (77 - overlap) of the driving videos and
continues from the video so far; the release's overlap is 1 (or 5).
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.components import onnx
from graft_core.families.wan import config as wan_config
from graft_core.families.wan.adapter import CLIP_KEY, CONCAT_KEY
from graft_core.families.wan.animate import family as AF
from graft_core.families.wan.animate import loaders
from graft_core.families.wan.animate.network import FACE_SIZE, KEY
from graft_core.families.wan.nodes import MEMORY_MODES, WEIGHT_DTYPES, _clip_descriptor, _nbytes, clip_features
from graft_core.families.wan.s2v.nodes import _frames, decode, encode
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.image.scale import cover_crop
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.sampling.settings import with_inputs
from graft_core.video.frames import latent_frames, parse_rule, pixel_frames

RULE = parse_rule(wan_config.FRAMES_RULE)
OVERLAPS = [1, 5]
DEVICES = ["auto", "gpu", "cpu"]
NEARLY = 0.05  # share of a side `letterbox` crops rather than adding bars


@g.node(
    id="LoadWanAnimateModel",
    was=["LoadWanAnimate"],
    version="1.1",
    title="Load Wan Animate model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "wan", "wan 2.2", "animate", "character animation", "character replacement", "motion transfer", "mocap",
        "load diffusion model", "diffusion model loader", "load unet", "unet",
    ],
    description="Load the Wan 2.2 Animate 14B DiT from a single file (bf16, fp16, scaled fp8, int8 and the other quantised formats "
                "and GGUF stay as stored). Its defaults: shift 5, 20 steps, CFG 1 (above 1 only for expression control), 30 fps. "
                "The relight LoRA (replacement lighting) loads with Load LoRA.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", "wan21.animate")),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the file; quantised files stay as stored). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_wan_animate(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info, cfg = loaders.inspect(path)
    except (ValueError, KeyError, WeightsFormatError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    nbytes = _nbytes(path, info, weight_dtype)
    base = cfg.base
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype,
                     arch=AF.ARCH, nbytes=nbytes, variant=AF.ARCH, sampling=AF.sampling_block(), compute_dtype="bf16",
                     weight_dtype=weight_dtype, storage=info.storage, memory_mode=memory_mode,
                     options={"dim": base.dim, "ffn_dim": base.ffn_dim, "model_type": "animate"})
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: %s, %d blocks, width %d, %d face blocks, file storage %s%s, about %.2f GB; defaults: shift %g, %d steps, "
                 "CFG %g, %g fps", name, AF.TITLE, base.num_layers, base.dim, cfg.face_blocks, info.storage,
                 f" ({info.quant})" if info.quant else "", nbytes / 1e9, AF.SHIFT, AF.STEPS, AF.CFG, AF.FPS)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=AF.ARCH,
                   residency=residency)
    return {"model": handle(desc)}


# Stays apart from `cover_crop`: the bars branch cuts sizes with int() and fills a colour, where the shared fit rounds.
def letterbox(frames: torch.Tensor, width: int, height: int, fill: float = 0.0) -> torch.Tensor:
    """`[F, H, W, C]` scaled to fit width x height and centred on `fill` (the release's padding_resize). A shape that nearly
    fits (16:9 at 832x480) is scaled to cover it and cropped instead: the bars would be a few lines in every frame."""
    f, h, w, c = frames.shape
    if (h, w) == (height, width):
        return frames
    ratio = (h / w) / (height / width)
    if 1 - min(ratio, 1 / ratio) <= NEARLY:
        x = cover_crop(frames.permute(0, 3, 1, 2).float(), width, height, "bilinear", resize_same=True)
        return x.permute(0, 2, 3, 1).clamp(0, 1)
    if h / w > height / width:
        nh, nw = height, int(height / h * w)
    else:
        nh, nw = int(width / w * h), width
    x = F.interpolate(frames.permute(0, 3, 1, 2).float(), size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    out = torch.full((f, c, height, width), float(fill))
    top, left = (height - nh) // 2, (width - nw) // 2
    out[:, :, top:top + nh, left:left + nw] = x
    return out.permute(0, 2, 3, 1).clamp(0, 1)


def pingpong(n: int, start: int, count: int) -> list[int]:
    """Frame indexes start .. start + count of a clip of n frames continued back and forth past its end (the release's
    inputs_padding)."""
    if n == 1:
        return [0] * count
    period = 2 * (n - 1)
    out = []
    for i in range(start, start + count):
        j = i % period
        out.append(j if j < n else period - j)
    return out


def i2v_mask(latents: int, h: int, w: int, keep: int, pixels: torch.Tensor | None = None) -> torch.Tensor:
    """`get_i2v_mask` of the release: `[4, latents, h, w]` from a per-pixel-frame mask `[(latents - 1) 4 + 1, h, w]`
    (zeros when None), its first `keep` frames set to 1, frame 0 repeated 4 times."""
    frames = pixel_frames(RULE, latents)
    m = torch.zeros(frames, h, w) if pixels is None else pixels.clone().float()
    m[:keep] = 1.0
    m = torch.cat([m[:1].repeat(4, 1, 1), m[1:]])
    return m.view(latents, 4, h, w).transpose(0, 1).contiguous()


@g.node(
    id="WanAnimateToVideo",
    references=g.refs.slots(picture=["reference_image"]),
    version="1.1",
    title="Wan Animate to video",
    category="conditioning/video",
    keywords=["WanAnimateToVideo", "animate", "character animation", "character replacement", "motion transfer", "pose", "wan"],
    description="Wan 2.2 Animate conditioning for one segment, frames long: the reference character (fitted to "
                "the size), its CLIP vision features, the segment's frames of the pose video and the 512 x 512 face video (Wan "
                "Animate preprocess makes both from a driving clip); the clip plays at the pose video's frame rate. Replace mode: with a background video and a person mask "
                "the character is put into the driving clip (the relight LoRA helps it match the light). To continue a longer "
                "clip, give the video so far: its last overlap frames start this segment. Decode with Wan Animate decode.",
    type_params={"A": g.arch()},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>"),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("clip_vision", "ModelFile<clip_vision>", label="CLIP vision", widget=g.w.model("clip_vision"), description="CLIP ViT-H/14 (clip_vision_h)."),
        In("reference_image", "Image", label="Reference image", was=["ref_image"]),
        In("pose_video", "Video"),
        In("face_video", "Video", description="512 x 512 face crops, one per pose frame."),
        In("background_video", "Video", optional=True, description="Replace mode: the driving clip with the person removed."),
        In("mask_video", "Video", optional=True, description="Replace mode: the person mask (white) per frame."),
        In("previous_video", "Video", optional=True, description="The video so far (Wan Animate decode of the previous segment)."),
        In("segment", "Int", default=0, min=0, max=9999, description="Which segment: it starts at frame segment x (frames - overlap)."),
        In("overlap", "Int", default=1, min=1, max=5, description="Frames a segment takes from the previous one (the release uses 1 or 5)."),
        In("width", "Int", default=832, min=64, max=4096, step=16),
        In("height", "Int", default=480, min=64, max=4096, step=16),
        In("frames", "Int", default=AF.SEGMENT, min=5, max=401, step=4, description="Frames per segment (4n+1; the release uses 77).", was=["length"]),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>"), Out("latent", "Latent<A>"), Out("segments", "Int")],
    device="gpu",
    models=["vae", "clip_vision"],
)
def wan_animate_to_video(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, vae: g.ModelHandle,
                         clip_vision: g.ModelFileRef, reference_image: g.ImageValue, pose_video: g.VideoValue, face_video: g.VideoValue,
                         segment: int, overlap: int, width: int, height: int, frames: int, background_video: g.VideoValue | None = None,
                         mask_video: g.VideoValue | None = None, previous_video: g.VideoValue | None = None) -> dict:
    if vae.arch.split(".")[0] != "wan21":
        raise g.UserError(f"Wan Animate to video takes the Wan 2.1 VAE (Load VAE with family wan21), got {vae.arch}")
    if width % 16 or height % 16:
        raise g.UserError(f"Wan Animate needs sides that are multiples of 16, got {width}x{height}")
    if (frames - 1) % 4:
        raise g.UserError(f"frames must be 4n+1 (the release uses 77), got {frames}")
    if not OVERLAPS[0] <= overlap <= OVERLAPS[-1]:
        raise g.UserError(f"overlap must be within {OVERLAPS[0]}..{OVERLAPS[-1]}")
    if (background_video is None) != (mask_video is None):
        raise g.UserError("replace mode needs both the background video and the person mask video")
    if segment > 0 and previous_video is None:
        raise g.UserError("a segment after the first continues from the video so far: wire previous_video")
    pose_all = _frames(pose_video)
    n = pose_all.shape[0]
    stride = frames - overlap
    segments = 1 if n <= frames else 1 + -(-(n - frames) // stride)
    start = segment * stride
    idx = pingpong(n, start, frames)
    keep = overlap if segment > 0 else 0
    latents = latent_frames(RULE, frames)
    lh, lw = height // 8, width // 8

    pose = letterbox(pose_all[idx], width, height)
    faces = _frames(face_video)
    face = faces[pingpong(faces.shape[0], start, frames)]
    if tuple(face.shape[1:3]) != (FACE_SIZE, FACE_SIZE):
        face = F.interpolate(face.permute(0, 3, 1, 2), size=(FACE_SIZE, FACE_SIZE), mode="bilinear", align_corners=False,
                             antialias=True).permute(0, 2, 3, 1)
    face = (face.permute(3, 0, 1, 2).unsqueeze(0) * 2 - 1).contiguous()  # [1, 3, T, 512, 512] in -1..1

    ref_px = letterbox(reference_image.tensor[:1, ..., :3].float(), width, height)  # [1, H, W, 3]
    ref_lat = encode(ctx, vae, ref_px)[:, :, :1]
    y_ref = torch.cat([i2v_mask(1, lh, lw, 1)[None], ref_lat], dim=1)  # [1, 20, 1, h, w]
    pose_lat = encode(ctx, vae, pose)

    prev = None
    if keep:
        prev = letterbox(_frames(previous_video)[-keep:], width, height)
    if background_video is not None:
        bg = letterbox(_frames(background_video)[pingpong(_frames(background_video).shape[0], start, frames)], width, height)
        masks = _frames(mask_video)
        person = letterbox(masks[pingpong(masks.shape[0], start, frames)], width, height)[..., 0]
        if prev is not None:
            bg = torch.cat([prev, bg[keep:]])
        y_reft = encode(ctx, vae, bg)
        cell = F.interpolate((1.0 - person)[:, None], size=(lh, lw), mode="nearest")[:, 0]
        msk = i2v_mask(latents, lh, lw, keep, cell)
    else:
        clip_px = torch.full((frames, height, width, 3), 0.5)  # zeros in the VAE's -1..1 range
        if prev is not None:
            clip_px[:keep] = prev
        y_reft = encode(ctx, vae, clip_px)
        msk = i2v_mask(latents, lh, lw, keep)
    y = torch.cat([y_ref, torch.cat([msk[None], y_reft[:, :, :latents]], dim=1)], dim=2)  # [1, 20, 1 + latents, h, w]

    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    cv = ctx.models.materialize(handle(_clip_descriptor(ctx, clip_vision, device)))
    with ctx.models.use(cv, device=device), torch.inference_mode():
        clip = clip_features(cv.module, ref_px)
    common = {CONCAT_KEY: y, CLIP_KEY: clip}
    pos = {**common, KEY: {"pose": pose_lat[:, :, :latents], "face": face, "drop": keep}}
    neg = {**common, KEY: {"pose": pose_lat[:, :, :latents], "face": torch.full_like(face, -1.0), "drop": keep}}
    ctx.log.info("Wan Animate segment %d of %d: driving frames %d..%d of %d, %dx%d, %s%s", segment + 1, segments, start, start + frames - 1, n,
                 width, height, "replace mode" if background_video is not None else "animation",
                 f", continuing from the last {keep} frame(s)" if keep else "")

    def add(cond: g.ConditioningValue, extra: dict) -> g.ConditioningValue:
        return g.ConditioningValue(arch=cond.arch, entries=[with_inputs(e, "Wan Animate to video", extra, KEY) for e in cond.entries])

    latent = g.LatentValue(samples=torch.zeros(1, 16, latents + 1, lh, lw), arch=vae.arch, fps=float(pose_video.fps or AF.FPS))
    return {"positive": add(positive, pos), "negative": add(negative, neg), "latent": latent, "segments": segments}


@g.node(
    id="WanAnimateDecode",
    version="1.0",
    title="Wan Animate decode",
    category="latent/vae",
    keywords=["animate", "decode", "wan"],
    description="Decode a Wan Animate or Animate-2 segment: the reference latent frame is dropped, a continuing segment drops its overlap "
                "frames, and the result is appended to the video so far. max_frames (0 = all) cuts the video to the driving "
                "clip's length; optional audio is fitted to it.",
    type_params={"A": g.arch()},
    inputs=[
        In("vae", "Vae<A>", label="VAE"),
        In("latent", "Latent<A>"),
        In("positive", "Conditioning<A>", description="The positive output of the segment's Wan Animate to video node."),
        In("previous_video", "Video", optional=True),
        In("max_frames", "Int", default=0, min=0, max=100000),
        In("audio", "Audio", optional=True),
    ],
    outputs=[Out("video", "Video")],
    device="gpu",
    models=["vae"],
)
def wan_animate_decode(ctx: g.Context, *, vae: g.ModelHandle, latent: g.LatentValue, positive: g.ConditioningValue, max_frames: int,
                       previous_video: g.VideoValue | None = None, audio: g.AudioValue | None = None) -> dict:
    from graft_core.video.nodes import _clip

    from graft_core.families.wan.animate.animate2 import KEY as KEY2

    info = next(((e.extras or {}).get(k) for e in positive.entries for k in (KEY, KEY2) if k in (e.extras or {})), None)
    if info is None:
        raise g.UserError("positive is not from Wan Animate to video or Wan Animate-2 to video")
    fps = float(latent.fps or (AF.FPS2 if any(KEY2 in (e.extras or {}) for e in positive.entries) else AF.FPS))
    samples = latent.samples.float()
    if samples.ndim != 5 or samples.shape[0] != 1 or samples.shape[2] < 2:
        raise g.UserError(f"Wan Animate decode takes one Animate latent [1, 16, 1 + T, h, w], got {tuple(samples.shape)}")
    frames = decode(ctx, vae, samples[:, :, 1:])[int(info.get("drop", 0)):]
    if previous_video is not None:
        frames = torch.cat([letterbox(_frames(previous_video), frames.shape[2], frames.shape[1]), frames])
    if max_frames:
        frames = frames[:max_frames]
    return {"video": _clip(frames, fps, audio)}


def _entry(ctx: g.Context, ref: g.ModelFileRef, tag: str, build: Any, extra: str = "", **kw: Any) -> Any:
    path = Path(ctx.resolve_model(ref))
    key = hashlib.sha256("\0".join(("graft_core.wan_animate", tag, file_identity(ref, path), extra)).encode()).hexdigest()
    return ctx.models.get(key, load=lambda: build(path), label=ref.name or path.name, arch="annotator", **kw)


def _graph(ctx: g.Context, ref: g.ModelFileRef, tag: str, provider: str) -> Any:
    """The entry of an ONNX graph, with its size: the manager takes it off the card when the video model needs the room."""
    try:
        size = onnx.nbytes(Path(ctx.resolve_model(ref)))
    except ValueError as err:
        raise g.UserError(str(err)) from err
    return _entry(ctx, ref, tag, lambda p: onnx.OnnxModel(p, provider), provider, bytes_hint=size, offload=onnx.WHOLE)


def _resample(frames: torch.Tensor, fps: float, target: float) -> torch.Tensor:
    """The release's get_frame_indices: the clip at `target` fps by nearest source frame."""
    if target <= 0 or abs(fps - target) < 1e-6:
        return frames
    n = frames.shape[0]
    count = max(1, int(n / fps * target))
    idx = np.clip(np.round(np.arange(count) / target * fps).astype(int), 0, n - 1)
    return frames[torch.from_numpy(idx)]


def _u8(frames: torch.Tensor) -> np.ndarray:
    return (frames.clamp(0, 1) * 255.0).round().to(torch.uint8).numpy()


def driving_rate(own: float, fps: float) -> float:
    """The rate a driving clip is used at: `fps` at most. A slower clip raised to it would only repeat frames and stutter."""
    return min(own, fps) if fps > 0 else own


def _video(frames: np.ndarray | torch.Tensor, fps: float) -> g.VideoValue:
    from graft_core.video.nodes import _clip

    t = torch.from_numpy(np.ascontiguousarray(frames)).float() / 255.0 if isinstance(frames, np.ndarray) else frames.float()
    return _clip(t, fps, None)


@g.node(
    id="WanAnimatePreprocess",
    version="1.0",
    title="Wan Animate preprocess",
    category="conditioning/video",
    keywords=["animate", "pose", "face", "vitpose", "yolo", "sam2", "character replacement", "mocap", "motion capture", "wan"],
    description="The Wan 2.2 Animate inputs from a driving clip, as the release makes them: the clip at no more than fps, the person found "
                "with the YOLOv10m detector, whole-body keypoints with ViTPose-H (both ONNX graphs, run by onnxruntime), the "
                "pose video (the release's skeleton and hands on black) and the 512 x 512 face video. With a SAM2 checkpoint "
                "also the replacement inputs: the person's mask per frame (SAM2 tracking from body keypoints, grown) and the "
                "background video with the person cut out.",
    inputs=[
        In("video", "Video", description="The driving clip (one person)."),
        In("detector", "ModelFile<annotator>", widget=g.w.model("annotator", "dwpose_det"), description="yolov10m.onnx of the release's process_checkpoint."),
        In("pose_model", "ModelFile<annotator>", widget=g.w.model("annotator", "dwpose_pose"),
           description="ViTPose-H whole-body (end2end.onnx, its tensor files beside it)."),
        In("sam", "ModelFile<sam>", label="SAM2", optional=True, widget=g.w.model("sam"),
           description="Replacement mode: a SAM2 checkpoint (the release uses sam2_hiera_large.pt)."),
        In("fps", "Float", default=AF.FPS, min=0.0, max=240.0, description="The clip is brought down to this frame rate (a slower clip, or 0, keeps its own); the model was trained at 30."),
        In("mask_grow", "Int", default=3, min=0, max=20, advanced=True, description="Replacement mode: 7 x 7 dilations of the mask."),
        In("mask_grid", "Int", default=1, min=1, max=64, advanced=True,
           description="Replacement mode: the mask's box is split into this many columns and rows; each touched cell is filled."),
        In("device", "String", default="auto", choices=DEVICES, advanced=True),
    ],
    outputs=[Out("pose_video", "Video"), Out("face_video", "Video"), Out("background_video", "Video"), Out("mask_video", "Video")],
    device="gpu",
    models=["detector", "pose_model", "sam"],
)
def wan_animate_preprocess(ctx: g.Context, *, video: g.VideoValue, detector: g.ModelFileRef, pose_model: g.ModelFileRef, fps: float,
                           mask_grow: int, mask_grid: int, device: str, sam: g.ModelFileRef | None = None) -> dict:
    from graft_core.families.wan.animate import preprocess as P

    if device not in DEVICES:
        raise g.UserError(f"device must be one of {DEVICES}")
    try:
        provider = onnx.provider_for(device)
    except ValueError as err:
        raise g.UserError(str(err)) from err
    own = float(video.fps or fps or AF.FPS)
    rate = driving_rate(own, float(fps))
    frames = _resample(_frames(video), own, rate)
    rgb = _u8(frames)
    n, h, w = rgb.shape[:3]
    det, pos = _graph(ctx, detector, "yolo", provider), _graph(ctx, pose_model, "vitpose", provider)
    kps = []
    with ctx.models.use(det, pos, device=onnx.use_device(provider)):
        for i, frame in enumerate(rgb):
            ctx.check_cancelled()
            ctx.progress(i, n, "pose")
            kps.append(P.keypoints(pos.module, frame, P.detect_person(det.module, frame)))
    poses = P.metas(kps, w, h)
    pose_frames = np.stack([P.draw_pose(m) for m in poses])
    face_frames = np.stack([P.face_crop(f, P.face_box(m)) for f, m in zip(rgb, poses)])
    missing = sum(P.face_box(m) is None for m in poses)
    ctx.log.info("Wan Animate preprocess: %d frames at %g fps, %dx%d, ONNX on %s%s", n, rate, w, h, provider,
                 f"; no face box in {missing} frame(s) (whole frame used)" if missing else "")
    if sam is None:
        return {"pose_video": _video(pose_frames, rate), "face_video": _video(face_frames, rate), "background_video": _video(frames, rate),
                "mask_video": _video(np.zeros((n, h, w, 3), np.uint8), rate)}

    dev = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")

    def load(path: Path) -> torch.nn.Module:
        try:
            return P.build_sam(P.read_sam(path))
        except (ValueError, KeyError, RuntimeError) as err:
            raise g.Unsupported(f"{path.name}: {err}") from err

    entry = _entry(ctx, sam, "sam2_video", load)
    with ctx.models.use(entry, device=dev):
        masks = P.track_masks(entry.module, rgb, poses, dev, ctx.check_cancelled)
    grown = np.stack([P.grid_fill(P.grow(m, 7, mask_grow), mask_grid, mask_grid) for m in masks])
    background = rgb * (1 - grown[..., None])
    ctx.log.info("SAM2 masks: person in %d of %d frames", int((grown.reshape(n, -1).max(1) > 0).sum()), n)
    return {"pose_video": _video(pose_frames, rate), "face_video": _video(face_frames, rate), "background_video": _video(background, rate),
            "mask_video": _video(np.repeat(grown[..., None] * 255, 3, axis=-1), rate)}



# -- Animate-2 ---------------------------------------------------------------------------------------------------------

@g.node(
    id="LoadWanAnimate2Model",
    was=["LoadWanAnimate2"],
    version="1.1",
    title="Load Wan Animate-2 model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "wan", "wan 2.2", "animate 2", "animate-2", "motion transfer", "character animation", "load diffusion model",
        "diffusion model loader", "load unet", "unet",
    ],
    description="Load the Wan 2.2 Animate-2 14B DiT from a single file (blocks.N.block.* names). Animate-2 copies the motion "
                "of a driving clip in context (no pose or face videos). Its defaults: shift 5, 40 steps, CFG 3, 81-frame "
                "segments at 24 fps. Its reference keys and values are large (about 27 GB in bf16 for 81 frames at "
                "832x480): kv_cache_device cpu keeps them in RAM.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", "wan21.animate2")),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the file; quantised files stay as stored). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        In("kv_cache_device", "String", default="gpu", choices=["gpu", "cpu"], advanced=True,
           description="Where the reference pass's keys and values are kept.", was=["kv_cache"]),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_wan_animate2(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, memory_mode: str, kv_cache_device: str,
                      residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES or kv_cache_device not in ("gpu", "cpu"):
        raise g.UserError(f"weight_dtype must be one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}, kv_cache_device gpu or cpu")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info, cfg = loaders.inspect2(path)
    except (ValueError, KeyError, WeightsFormatError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    nbytes = _nbytes(path, info, weight_dtype)
    desc = component(loaders.LOADER2, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype,
                     arch=AF.ARCH2, nbytes=nbytes, variant=AF.ARCH2, sampling=AF.sampling_block(AF.SHIFT2), compute_dtype="bf16",
                     weight_dtype=weight_dtype, storage=info.storage, memory_mode=memory_mode,
                     options={"dim": cfg.dim, "ffn_dim": cfg.ffn_dim, "model_type": "animate2", "kv_cache": kv_cache_device})
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: %s, %d blocks, width %d, file storage %s%s, about %.2f GB; defaults: shift %g, %d steps, CFG %g, %g fps",
                 name, AF.TITLE2, cfg.num_layers, cfg.dim, info.storage, f" ({info.quant})" if info.quant else "", nbytes / 1e9, AF.SHIFT2,
                 AF.STEPS2, AF.CFG2, AF.FPS2)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER2)(desc), bytes_hint=nbytes, label=desc["name"], arch=AF.ARCH2,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="WanAnimate2ToVideo",
    references=g.refs.slots(picture=["reference_image"]),
    version="1.1",
    title="Wan Animate-2 to video",
    category="conditioning/video",
    keywords=["animate 2", "animate-2", "motion transfer", "character animation", "wan"],
    description="Wan 2.2 Animate-2 conditioning for one segment, frames long: the reference character (letterboxed to the "
                "size) and its CLIP vision features, the segment's frames of the driving clip (its motion is copied in "
                "context, with the reference prompt and the CLIP features of the clip's first frame), and to continue a "
                "longer clip the video so far (its last overlap frames start this segment). Decode with Wan Animate decode.",
    type_params={"A": g.arch()},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>"),
        In("reference", "Conditioning<A>", description=f"The reference prompt of the driving clip (diffusers' default: {AF.REF_PROMPT2})."),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("clip_vision", "ModelFile<clip_vision>", label="CLIP vision", widget=g.w.model("clip_vision"), description="CLIP ViT-H/14 (clip_vision_h)."),
        In("reference_image", "Image", label="Reference image", was=["ref_image"]),
        In("driving_video", "Video", description="The driving clip, at the model's 24 fps (Video resample)."),
        In("previous_video", "Video", optional=True, description="The video so far (Wan Animate decode of the previous segment)."),
        In("segment", "Int", default=0, min=0, max=9999),
        In("overlap", "Int", default=1, min=0, max=40, description="Frames a segment takes from the previous one."),
        In("width", "Int", default=832, min=64, max=4096, step=16),
        In("height", "Int", default=480, min=64, max=4096, step=16),
        In("frames", "Int", default=AF.SEGMENT2, min=5, max=401, step=4, description="Frames per segment (4n+1).", was=["length"]),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>"), Out("latent", "Latent<A>"), Out("segments", "Int")],
    device="gpu",
    models=["vae", "clip_vision"],
)
def wan_animate2_to_video(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, reference: g.ConditioningValue,
                          vae: g.ModelHandle, clip_vision: g.ModelFileRef, reference_image: g.ImageValue, driving_video: g.VideoValue,
                          segment: int, overlap: int, width: int, height: int, frames: int,
                          previous_video: g.VideoValue | None = None) -> dict:
    from graft_core.families.wan.animate.animate2 import KEY as KEY2

    if vae.arch.split(".")[0] != "wan21":
        raise g.UserError(f"Wan Animate-2 to video takes the Wan 2.1 VAE (Load VAE with family wan21), got {vae.arch}")
    if width % 16 or height % 16 or (frames - 1) % 4:
        raise g.UserError(f"Wan Animate-2 needs sides that are multiples of 16 and 4n+1 frames, got {width}x{height}, {frames}")
    if not 0 <= overlap < frames:
        raise g.UserError("overlap must be below the segment's frames")
    if segment > 0 and previous_video is None:
        raise g.UserError("a segment after the first continues from the video so far: wire previous_video")
    if not reference.entries:
        raise g.UserError("the reference prompt is empty")
    drive = _frames(driving_video)
    n = drive.shape[0]
    stride = frames - overlap
    segments = 1 if n <= frames else 1 + -(-(n - frames) // stride)
    start = segment * stride
    keep = overlap if segment > 0 else 0
    latents = latent_frames(RULE, frames)
    lh, lw = height // 8, width // 8

    seg = letterbox(drive[pingpong(n, start, frames)], width, height)
    drv_lat = encode(ctx, vae, seg)[:, :, :latents]
    driving = torch.cat([drv_lat, torch.ones(1, 4, latents, lh, lw), drv_lat], dim=1)  # latents | all-ones mask | latents

    ref_px = letterbox(reference_image.tensor[:1, ..., :3].float(), width, height)
    ref_lat = encode(ctx, vae, ref_px)[:, :, :1]
    y_ref = torch.cat([i2v_mask(1, lh, lw, 1)[None], ref_lat], dim=1)
    cond_px = torch.full((frames, height, width, 3), 0.5)
    if keep:
        cond_px[:keep] = letterbox(_frames(previous_video)[-keep:], width, height)
    y_seg = encode(ctx, vae, cond_px)[:, :, :latents]
    y = torch.cat([y_ref, torch.cat([i2v_mask(latents, lh, lw, keep)[None], y_seg], dim=1)], dim=2)

    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    cv = ctx.models.materialize(handle(_clip_descriptor(ctx, clip_vision, device)))
    with ctx.models.use(cv, device=device), torch.inference_mode():
        clip = clip_features(cv.module, ref_px)
        drv_clip = clip_features(cv.module, letterbox(drive[:1], width, height))
    ref_ctx = reference.entries[0].cross_attn.float()
    ref_ctx = (ref_ctx if ref_ctx.ndim == 3 else ref_ctx[None])[:1]
    common = {CONCAT_KEY: y, CLIP_KEY: clip}
    info = {"driving": driving, "context": ref_ctx, "clip": drv_clip, "drop": keep}
    ctx.log.info("Wan Animate-2 segment %d of %d: driving frames %d..%d of %d, %dx%d%s", segment + 1, segments, start, start + frames - 1,
                 n, width, height, f", continuing from the last {keep} frame(s)" if keep else "")

    def add(cond: g.ConditioningValue, extra: dict) -> g.ConditioningValue:
        return g.ConditioningValue(arch=cond.arch, entries=[with_inputs(e, "Wan Animate-2 to video", extra, KEY2) for e in cond.entries])

    latent = g.LatentValue(samples=torch.zeros(1, 16, latents + 1, lh, lw), arch=vae.arch, fps=AF.FPS2)
    return {"positive": add(positive, {**common, KEY2: {**info, "uncond": False}}),
            "negative": add(negative, {**common, KEY2: {**info, "uncond": True}}), "latent": latent, "segments": segments}
