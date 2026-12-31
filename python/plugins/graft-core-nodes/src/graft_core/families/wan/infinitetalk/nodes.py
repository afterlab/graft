"""InfiniteTalk / MultiTalk nodes: Load Wan InfiniteTalk model (Wan 2.1 I2V 14B plus the InfiniteTalk or MultiTalk file),
Wan InfiniteTalk to video (one clip: the reference picture or the reference video's frame, the speech of one or two
people, the video so far to continue) and Wan InfiniteTalk decode (decodes a clip, drops its motion frames when it
continues the video, appends it and muxes the speech). Text encoding, sampling and the VAE are the Wan and shared nodes
(Load Wan text encoder, Text encode (Wan), Sampler with CFG = the text guidance, Load VAE with family wan21).

A long speech is several clips (`segments` tells how many): clip 0 starts from the reference picture; clip k takes the
video so far as `previous_video` and starts k x (length - motion frames) frames in. InfiniteTalk keeps the reference
picture (or, for video dubbing, the reference video's frame at the clip's start) as each clip's conditioning frame and
continues from the last 9 frames; MultiTalk's own streaming conditions each clip on the last 25 frames instead.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.families.wan import nodes as wan_nodes
from graft_core.families.wan import config as wan_config
from graft_core.families.wan.adapter import CLIP_KEY, CONCAT_KEY
from graft_core.families.wan.infinitetalk import audio as A
from graft_core.families.wan.infinitetalk import family as FAM
from graft_core.families.wan.infinitetalk import guidance, loaders
from graft_core.families.wan.infinitetalk.adapter import KEY
from graft_core.families.wan.inspect import NotWan
from graft_core.families.wan.s2v.audio import SAMPLE_RATE
from graft_core.families.wan.s2v.nodes import _frames, decode, encode, pick, resized
from graft_core.families.wan.s2v.nodes import audio_encoder as wav2vec2_handle
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.sampling.settings import with_inputs
from graft_core.video.frames import latent_frames, parse_rule, valid_frames

RULE = parse_rule(wan_config.FRAMES_RULE)
MODES = ["infinitetalk", "multitalk"]
ORDERS = ["together", "one after the other"]
FACE_SCALE = 0.05  # the release's default regions of two people: the left and right halves, 5 % in from each edge


@g.node(
    id="LoadWanInfiniteTalkModel",
    was=["LoadWanInfiniteTalk"],
    version="1.1",
    title="Load Wan InfiniteTalk model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "wan", "wan 2.1", "infinitetalk", "infinite talk", "multitalk", "multi talk", "talking head", "lip sync",
        "dubbing", "audio driven", "speech to video", "infinitetalk model patch", "load diffusion model", "diffusion model loader", "load unet",
        "unet",
    ],
    description="Load InfiniteTalk or MultiTalk (audio-driven talking video) on Wan 2.1 I2V 14B: the Wan 2.1 I2V 14B DiT (480p or "
                "720p; bf16, fp16, scaled fp8, the other quantised formats and GGUF stay as stored) and the InfiniteTalk or MultiTalk "
                "file from model_patches (single or multi; fp32, fp16 or fp8 as stored), or one Wan file with the audio branch "
                "merged in. Defaults: shift 7 (11 suits 720p), 40 steps, text guidance 5 (the Sampler's CFG) and audio guidance 4, "
                "25 fps, 81-frame clips. A model larger than the card streams block by block; a VRAM budget keeps that much on the "
                "card.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ("wan21.infinitetalk", "wan21.i2v14b", "wan21.magref14b", "wan21.fun14b")), description="Wan 2.1 I2V 14B (480p or 720p)."),
        In("patch", "ModelFile<model_patch>", label="InfiniteTalk file", optional=True, widget=g.w.model("model_patch"),
           description="The InfiniteTalk or MultiTalk audio branch (single for one speaker, multi for two); not needed when the Wan "
                       "file has it merged in."),
        In("weight_dtype", "String", default="auto", choices=wan_nodes.WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the files; quantised files stay as stored). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=wan_nodes.MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        In("budget_gb", "Float", default=0.0, min=0.0, max=256.0, step=0.5, advanced=True, label="VRAM budget (GB)",
           description="0: no cap. Otherwise the GB of this model kept on the card; the rest streams block by block (partial residency)."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_wan_infinitetalk(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, memory_mode: str, budget_gb: float = 0.0,
                          patch: g.ModelFileRef | None = None, residency: str = "auto") -> dict:
    if weight_dtype not in wan_nodes.WEIGHT_DTYPES or memory_mode not in wan_nodes.MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {wan_nodes.WEIGHT_DTYPES}, memory_mode one of {wan_nodes.MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    ppath = ctx.resolve_model(patch) if patch is not None else None
    try:
        files = loaders.inspect(path, ppath)
    except (NotWan, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    info, cfg = files.base, files.config
    nbytes = wan_nodes._nbytes(path, info, weight_dtype)
    identity = file_identity(file, path)
    extra: dict[str, Any] = {"budget_gb": float(budget_gb)} if budget_gb and budget_gb > 0 else {}
    if not files.merged:
        nbytes += ppath.stat().st_size
        pid = file_identity(patch, ppath)
        identity = hashlib.sha256(f"{identity}+{pid}".encode()).hexdigest()
        extra["patch_path"] = str(ppath)
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=identity, dtype=weight_dtype, arch=FAM.ARCH,
                     nbytes=nbytes, variant=FAM.ARCH, sampling=FAM.sampling_block(), compute_dtype="bf16", weight_dtype=weight_dtype,
                     storage=info.storage, memory_mode=memory_mode,
                     options={"dim": cfg.base.dim, "ffn_dim": cfg.base.ffn_dim, "model_type": "infinitetalk", **extra})
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: %s, %d blocks, width %d, file storage %s%s; audio branch from %s (%s, %d tokens per frame and person, "
                 "%d wav2vec2 values per frame); about %.2f GB; defaults: shift %g, %d steps, text CFG %g, audio CFG %g, %g fps",
                 name, FAM.TITLE, cfg.base.num_layers, cfg.base.dim, info.storage, f" ({info.quant})" if info.quant else "",
                 "the same file" if files.merged else (patch.name or ppath.name), files.patch_storage or info.storage, cfg.context_tokens,
                 cfg.feature_width, nbytes / 1e9, FAM.SHIFT, FAM.STEPS, FAM.CFG, FAM.AUDIO_CFG, FAM.FPS)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=FAM.ARCH,
                   residency=residency)
    return {"model": handle(desc)}


def fit_mask(mask: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """`[H0, W0]` scaled (nearest) to cover width x height and centre-cropped, as the release's resize_and_centercrop."""
    h0, w0 = mask.shape[-2:]
    scale = max(height / h0, width / w0)
    nh, nw = math.ceil(scale * h0), math.ceil(scale * w0)
    m = F.interpolate(mask.float()[None, None], size=(nh, nw), mode="nearest")[0, 0]
    top, left = int(round((nh - height) / 2.0)), int(round((nw - width) / 2.0))
    return m[top:top + height, left:left + width]


def regions(src: tuple[int, int], width: int, height: int, latent: tuple[int, int], masks: list[g.MaskValue | None]) -> torch.Tensor:
    """`[3, h, w]` latent-size regions of person 1, person 2 and the background: from the given masks, else the release's
    left and right halves of the reference picture (`src` = its height, width)."""
    sh, sw = src
    people = []
    for i, given in enumerate(masks):
        if given is not None:
            t = given.tensor.float()
            people.append((t.reshape(-1, *t.shape[-2:])[0] > 0.5).float())
            continue
        m = torch.zeros(sh, sw)
        half = sw // 2
        m[int(sh * FACE_SCALE):int(sh * (1 - FACE_SCALE)), int(half * FACE_SCALE + i * half):int(half * (1 - FACE_SCALE) + i * half)] = 1.0
        people.append(m)
    fitted = [fit_mask(m, width, height) for m in people]
    background = ((fitted[0] + fitted[1]) <= 0).float()
    out = torch.stack([*fitted, background])
    return (F.interpolate(out[None], size=latent, mode="nearest")[0] > 0).float()


def speech(audio: g.AudioValue, audio_2: g.AudioValue | None, order: str) -> list[torch.Tensor]:
    """The people's 16 kHz waves, equal length: side by side (together) or the second after the first."""
    waves = [A.prepare(audio)] + ([A.prepare(audio_2)] if audio_2 is not None else [])
    if len(waves) == 1:
        return waves
    a, b = waves
    if order == "one after the other":
        return [torch.cat([a, a.new_zeros(b.shape[0])]), torch.cat([b.new_zeros(a.shape[0]), b])]
    n = max(a.shape[0], b.shape[0])
    return [F.pad(a, (0, n - a.shape[0])), F.pad(b, (0, n - b.shape[0]))]


@g.node(
    id="WanInfiniteTalkToVideo",
    references=g.refs.slots(picture=["reference_image"], sound=["audio", "audio_2"]),
    version="1.1",
    title="Wan InfiniteTalk to video",
    category="conditioning/video",
    keywords=["WanInfiniteTalkToVideo", "MultiTalk", "InfiniteTalk", "talking head", "lip sync", "dubbing", "video dubbing", "speech to video",
              "audio to video", "two speakers", "conversation", "wav2vec2", "wan"],
    description="Talking-video conditioning for InfiniteTalk / MultiTalk, one segment, frames long at 25 fps: the reference picture (or, "
                "for video dubbing, the reference video's frame at the clip's start) as the start frame and CLIP features, the speech's "
                "wav2vec2 features (chinese-wav2vec2-base) for the clip's frames, a second speaker with an InfiniteTalk multi or "
                "MultiTalk file, and, to continue a longer video, the video so far (its last motion frames start the clip). The "
                "negative side gets silence; the Sampler's CFG is the text guidance, audio guidance mixes in one more pass (the "
                "prompt's negative with the speech). Decode with Wan InfiniteTalk decode; segments tells how many segments the speech fills.",
    type_params={"A": g.arch()},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>"),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("clip_vision", "ModelFile<clip_vision>", label="CLIP vision", widget=g.w.model("clip_vision"), description="CLIP ViT-H/14 (clip_vision_h)."),
        In("audio_encoder", "ModelFile<audio_encoder>", widget=g.w.model("audio_encoder"),
           description="chinese-wav2vec2-base (the release's speech encoder; transformers names, one file)."),
        In("audio", "Audio", label="Speech", description="Person 1's speech (any language; 16 kHz mono after loudness normalisation)."),
        In("audio_2", "Audio", label="Speech (person 2)", optional=True,
           description="A second speaker (needs the multi file): person 1 is on the left, person 2 on the right unless masks say otherwise."),
        In("reference_image", "Image", label="Reference image", optional=True, was=["ref_image"]),
        In("ref_video", "Video", label="Reference video", optional=True,
           description="Video dubbing: each clip's conditioning frame is this video's frame at the clip's start (25 fps timeline)."),
        In("previous_video", "Video", optional=True, description="The video so far (Wan InfiniteTalk decode of the clips before): continue it."),
        In("segment", "Int", default=0, min=0, max=9999, description="Which segment of the speech; segment k starts k x (frames - motion frames) frames in.", was=["clip"]),
        In("width", "Int", default=832, min=64, max=4096, step=16),
        In("height", "Int", default=480, min=64, max=4096, step=16),
        In("frames", "Int", default=FAM.CLIP_FRAMES, min=5, max=401, step=4, description="Frames per segment (4n+1; the release uses 81).", was=["length"]),
        In("audio_cfg", "Float", default=FAM.AUDIO_CFG, min=0.0, max=30.0, step=0.1, label="Audio guidance",
           description="The release: 4 with text guidance (Sampler CFG) 5; with a step-distillation LoRA, CFG 1 and audio guidance 2."),
        In("mode", "String", default="infinitetalk", choices=MODES, advanced=True,
           description="infinitetalk: each clip keeps the reference frame; multitalk: a clip is conditioned on the last frames of the video so far."),
        In("motion_frames", "Int", default=0, min=0, max=97, step=4, advanced=True,
           description="Frames a clip takes over from the video so far (4n+1); 0: 9 for infinitetalk, 25 for multitalk."),
        In("audio_order", "String", default="together", choices=ORDERS, advanced=True,
           description="Two speakers: their speech as given (together) or person 2's after person 1's."),
        In("mask_1", "Mask", optional=True, advanced=True, description="Person 1's region in the reference picture (two speakers)."),
        In("mask_2", "Mask", optional=True, advanced=True, description="Person 2's region in the reference picture (two speakers)."),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>"), Out("latent", "Latent<A>"), Out("segments", "Int", was=["clips"]),
             Out("audio", "Audio")],
    device="gpu",
    models=["vae", "clip_vision", "audio_encoder"],
)
def wan_infinitetalk_to_video(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, vae: g.ModelHandle,
                              clip_vision: g.ModelFileRef, audio_encoder: g.ModelFileRef, audio: g.AudioValue, segment: int, width: int,
                              height: int, frames: int, audio_cfg: float, mode: str = "infinitetalk", motion_frames: int = 0,
                              audio_order: str = "together", audio_2: g.AudioValue | None = None, reference_image: g.ImageValue | None = None,
                              ref_video: g.VideoValue | None = None, previous_video: g.VideoValue | None = None,
                              mask_1: g.MaskValue | None = None, mask_2: g.MaskValue | None = None) -> dict:
    if vae.arch.split(".")[0] != "wan21":
        raise g.UserError(f"Wan InfiniteTalk to video takes the Wan 2.1 VAE (Load VAE with family wan21), got {vae.arch}")
    if mode not in MODES or audio_order not in ORDERS:
        raise g.UserError(f"mode must be one of {MODES}, audio_order one of {ORDERS}")
    if width % 16 or height % 16:
        raise g.UserError(f"InfiniteTalk needs sides that are multiples of 16 (the release uses multiples of 64), got {width}x{height}")
    if reference_image is None and ref_video is None:
        raise g.UserError("set a reference image (or a reference video for dubbing)")
    if valid_frames(RULE, frames) != frames:
        frames = valid_frames(RULE, frames)
        ctx.log.info("frames rounded down to %d (4n+1)", frames)
    motion = motion_frames or (FAM.MOTION_FRAMES if mode == "infinitetalk" else FAM.MULTITALK_MOTION_FRAMES)
    if (motion - 1) % 4 or motion >= frames:
        raise g.UserError(f"motion_frames must be 4n+1 and below frames ({frames}), got {motion}")
    fps = FAM.FPS
    latents, lh, lw = latent_frames(RULE, frames), height // 8, width // 8

    waves = speech(audio, audio_2, audio_order)
    entry = ctx.models.materialize(wav2vec2_handle(ctx, audio_encoder))
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    with ctx.models.use(entry, device=device):
        states = [A.frame_states(entry.module, w, fps) for w in waves]
    total = max(s.shape[0] for s in states)
    starts = A.clip_starts(total, frames, motion)
    if segment >= len(starts):
        raise g.UserError(f"the speech fills {len(starts)} segment(s) of {frames} frames with {motion} motion frames; segment {segment} is past its end")
    start = starts[segment]
    windows = torch.stack([A.windows(s, start, frames) for s in states]).to(torch.bfloat16)  # [people, frames, 5, layers, width]

    if ref_video is not None:
        vframes = _frames(ref_video)
        got = pick(vframes, float(ref_video.fps or fps), fps, start, 1)
        picture = got[0] if got.shape[0] else vframes[-1]
        src = tuple(vframes.shape[1:3])
        picture = wan_nodes.fit(g.ImageValue(tensor=picture[None]), width, height)
    else:
        src = tuple(reference_image.tensor.shape[1:3])
        picture = wan_nodes.fit(reference_image, width, height)

    prev = None
    if segment > 0:
        if previous_video is None:
            raise g.UserError(f"segment {segment} continues the video so far: wire the previous segment's Wan InfiniteTalk decode to previous_video")
        prev = resized(_frames(previous_video)[-motion:], width, height)
        if prev.shape[0] < motion:
            raise g.UserError(f"the video so far has {prev.shape[0]} frames; this clip takes over its last {motion}")
    keep = [0]
    cond = picture[None]
    if prev is not None and mode == "multitalk":
        cond, keep = prev, list(range(motion))
    pixels = torch.full((frames, height, width, 3), 0.5)  # 0 in the VAE's -1..1 range: the release's zero frames
    pixels[: cond.shape[0]] = cond
    y = encode(ctx, vae, pixels)[:, :, :latents]
    concat = torch.cat([wan_nodes.frame_mask(frames, latents, lh, lw, keep), y], dim=1)
    if prev is None:
        kept = y[:, :, :1]
    elif mode == "multitalk":
        kept = y[:, :, : 1 + (motion - 1) // 4]
    else:
        kept = encode(ctx, vae, prev)[:, :, : 1 + (motion - 1) // 4]
    samples = torch.zeros(1, 16, latents, lh, lw)
    samples[:, :, : kept.shape[2]] = kept
    noise_mask = torch.ones(1, 1, latents, lh, lw)
    noise_mask[:, :, : kept.shape[2]] = 0.0

    cv = ctx.models.materialize(handle(wan_nodes._clip_descriptor(ctx, clip_vision, device)))
    with ctx.models.use(cv, device=device), torch.inference_mode():
        clip_tokens = wan_nodes.clip_features(cv.module, cond[-1:])

    masks = regions(src, width, height, (lh, lw), [mask_1, mask_2]) if len(waves) > 1 else None
    common = {CONCAT_KEY: concat, CLIP_KEY: clip_tokens}
    talk = {"audio": windows, "masks": masks, "start": start, "drop": 0 if prev is None else motion, "length": frames}
    spec = {"audio_cfg": float(audio_cfg), "negative": negative.entries[0].cross_attn,
            "schedule": {k: v for k, v in (negative.entries[0].extras or {}).items() if k.startswith(guidance.SCHEDULE)}}
    ctx.log.info("InfiniteTalk segment %d of %d (%s): frames %d..%d of %d at %g fps, %dx%d (%d latent frames, %d kept), %d speaker(s), audio "
                 "guidance %g", segment + 1, len(starts), mode, start, start + frames - 1, total, fps, width, height, latents, kept.shape[2],
                 len(waves), audio_cfg)

    def add(cond_value: g.ConditioningValue, extra: dict) -> g.ConditioningValue:
        return g.ConditioningValue(arch=cond_value.arch, entries=[with_inputs(e, "Wan InfiniteTalk to video", extra, KEY) for e in cond_value.entries])

    mix = torch.stack(waves).sum(dim=0)
    return {"positive": add(positive, {**common, KEY: talk, guidance.CFG_KEY: spec}),
            "negative": add(negative, {**common, KEY: {"audio": None, "masks": None}}),
            "latent": g.LatentValue(samples=samples, arch=vae.arch, noise_mask=noise_mask, fps=fps),
            "segments": len(starts),
            "audio": g.AudioValue(waveform=mix[None, None].contiguous(), sample_rate=SAMPLE_RATE)}


@g.node(
    id="WanInfiniteTalkDecode",
    version="1.0",
    title="Wan InfiniteTalk decode",
    category="latent/vae",
    keywords=["infinitetalk", "multitalk", "decode", "wan"],
    description="Decode an InfiniteTalk / MultiTalk clip: a clip that continues the video drops its motion frames, the rest is appended "
                "to the video so far. With the speech wired the video is cut to the speech's length (the last clip runs past it) "
                "and the speech is muxed in.",
    type_params={"A": g.arch()},
    inputs=[
        In("vae", "Vae<A>", label="VAE"),
        In("latent", "Latent<A>"),
        In("positive", "Conditioning<A>", description="The positive output of the clip's Wan InfiniteTalk to video node."),
        In("previous_video", "Video", optional=True),
        In("audio", "Audio", optional=True, description="The audio output of Wan InfiniteTalk to video."),
    ],
    outputs=[Out("video", "Video")],
    device="gpu",
    models=["vae"],
)
def wan_infinitetalk_decode(ctx: g.Context, *, vae: g.ModelHandle, latent: g.LatentValue, positive: g.ConditioningValue,
                            previous_video: g.VideoValue | None = None, audio: g.AudioValue | None = None) -> dict:
    from graft_core.video.nodes import _clip

    info = next(((e.extras or {}).get(KEY) for e in positive.entries if (e.extras or {}).get(KEY, {}).get("length")), None)
    if info is None:
        raise g.UserError("positive is not from Wan InfiniteTalk to video")
    samples = latent.samples.float()
    if samples.ndim != 5 or samples.shape[0] != 1:
        raise g.UserError(f"Wan InfiniteTalk decode takes one video latent [1, 16, T, h, w], got {tuple(samples.shape)}")
    frames = decode(ctx, vae, samples)[int(info["drop"]):]
    before = 0
    if previous_video is not None:
        prev = _frames(previous_video)
        before = prev.shape[0]
        if tuple(prev.shape[1:3]) != tuple(frames.shape[1:3]):
            prev = resized(prev, frames.shape[2], frames.shape[1])
        frames = torch.cat([prev, frames])
    if audio is not None:
        limit = A.frame_count(int(audio.waveform.shape[-1] * SAMPLE_RATE / int(audio.sample_rate)), FAM.FPS)
        if limit > before:
            frames = frames[:limit]
    ctx.log.info("Wan InfiniteTalk decode: %d new frames, %d in all at %g fps", frames.shape[0] - before, frames.shape[0], FAM.FPS)
    return {"video": _clip(frames, FAM.FPS, audio)}
