"""Wan 2.2 S2V nodes: Load Wan S2V model, Wan sound to video (the conditioning of one clip: reference picture, speech,
optional pose video, the previous clip to continue from) and Wan S2V decode (the clip decoded after its reference or
motion frames, as the release does, appended to the previous clip). Text encoding, sampling and the VAE are the Wan and
shared nodes (Load Wan text encoder, Text encode (Wan), Sampler, Load VAE with family wan21).

A long speech is several clips: clip 0 starts from the reference picture; clip k takes the video so far as
`previous_video` (its last 73 frames are the motion frames) and its own audio window (`segment`).
"""

from __future__ import annotations


import graft as g
import torch
from graft import In, Out

from graft_core.components.vae.registry import vae_for
from graft_core.families.wan.nodes import MEMORY_MODES, WEIGHT_DTYPES, _nbytes, fit
from graft_core.families.wan.s2v import audio as A
from graft_core.families.wan.s2v import family as F
from graft_core.families.wan.s2v import loaders
from graft_core.families.wan.s2v.adapter import KEY
from graft_core.families.wan.s2v.network import LAT_MOTION_FRAMES, MOTION_FRAMES
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.loading.state_dict import WeightsFormatError, read_header
from graft_core.sampling.settings import with_inputs

CLIP_FRAMES = 80  # infer_frames of the release (4n)
FIRST_DROP = 3  # the first clip drops 3 frames after decoding behind the reference latent


@g.node(
    id="LoadWanS2VModel",
    was=["LoadWanS2V"],
    version="1.1",
    title="Load Wan S2V model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "wan", "wan 2.2", "s2v", "speech to video", "sound to video", "talking head", "lip sync", "audio driven",
        "load diffusion model", "diffusion model loader", "load unet", "unet",
    ],
    description="Load the Wan 2.2 S2V 14B speech-to-video DiT from a single file (bf16, fp16, scaled fp8, the other quantised "
                "formats and GGUF stay as stored). Its defaults: shift 3, 40 steps, CFG 4.5, 16 fps.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", "wan21.s2v")),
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
def load_wan_s2v(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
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
                     arch=F.ARCH, nbytes=nbytes, variant=F.ARCH, sampling=F.sampling_block(), compute_dtype="bf16",
                     weight_dtype=weight_dtype, storage=info.storage, memory_mode=memory_mode,
                     options={"dim": base.dim, "ffn_dim": base.ffn_dim, "model_type": "s2v"})
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: %s, %d blocks, width %d, audio injected after blocks %s, file storage %s%s, about %.2f GB; defaults: "
                 "shift %g, %d steps, CFG %g, %g fps", name, F.TITLE, base.num_layers, base.dim, list(cfg.inject), info.storage,
                 f" ({info.quant})" if info.quant else "", nbytes / 1e9, F.SHIFT, F.STEPS, F.CFG, F.FPS)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=F.ARCH,
                   residency=residency)
    return {"model": handle(desc)}


def audio_encoder(ctx: g.Context, ref: g.ModelFileRef) -> g.ModelHandle:
    """A handle on the wav2vec2 file (fp16 on an accelerator, fp32 on the CPU)."""
    path = ctx.resolve_model(ref)
    header, _ = read_header(path)
    try:
        A.find_prefix(header)
    except A.NotWav2Vec2 as err:
        raise g.UserError(f"{ref.name or path.name}: {err}") from err
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    dtype = "fp16" if device.type == "cuda" else "fp32"
    params = sum(int(torch.Size(getattr(t, "shape", ())).numel()) for t in header.values())
    return handle(component(A.LOADER, "audio encoder", ref=ref, path=path, identity=file_identity(ref, path), dtype=dtype, arch="wav2vec2",
                            nbytes=params * (2 if dtype == "fp16" else 4)))


def delayed(audio: g.AudioValue, seconds: float) -> g.AudioValue:
    """`audio` after that much silence. The decoded video starts FIRST_DROP frames into the first clip; the release plays the
    speech from its start beside it, so its lips are 0.19 s early. Generated for the delayed speech, they are in time."""
    rate = int(audio.sample_rate)
    return g.AudioValue(waveform=torch.nn.functional.pad(audio.waveform, (round(seconds * rate), 0)), sample_rate=rate)


def speech_features(ctx: g.Context, ref: g.ModelFileRef, audio: g.AudioValue, clip_frames: int, fps: float) -> tuple[torch.Tensor, int]:
    """wav2vec2 features of `audio` at the video's frame times, whole clips: (`[1, 25, 1024, clips * clip_frames]`, clips)."""
    entry = ctx.models.materialize(audio_encoder(ctx, ref))
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    with ctx.models.use(entry, device=device), torch.inference_mode():
        return A.features(entry.module, audio, fps=fps, clip_frames=clip_frames)


def _frames(video: g.VideoValue) -> torch.Tensor:
    frames = video.frames
    if frames is None:
        from graft_core.video.nodes import _frames_of

        frames = _frames_of(video)
    return frames[..., :3].float()


def resized(frames: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """`[F, H, W, 3]` scaled to cover width x height and centre-cropped (each frame as Wan image to video does)."""
    if tuple(frames.shape[1:3]) == (height, width):
        return frames
    return torch.stack([fit(g.ImageValue(tensor=f[None]), width, height) for f in frames])


def pick(frames: torch.Tensor, src_fps: float, fps: float, start: int, count: int) -> torch.Tensor:
    """`count` frames from frame `start` of a `fps` timeline, taken from a `src_fps` clip (nearest frame); past the
    end: none (the caller pads)."""
    idx = [round((start + i) * src_fps / fps) for i in range(count)]
    idx = [i for i in idx if i < frames.shape[0]]
    return frames[idx] if idx else frames[:0]


def encode(ctx: g.Context, vae: g.ModelHandle, pixels: torch.Tensor) -> torch.Tensor:
    """`[F, H, W, 3]` in 0..1 -> the Wan 2.1 latent `[1, 16, T, h, w]` (float32, CPU)."""
    codec = vae_for(vae.descriptor)
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry):
        z = codec.encode(entry.module, pixels.permute(3, 0, 1, 2).unsqueeze(0).contiguous(), check=ctx.check_cancelled)
    return z.float().cpu()


def decode(ctx: g.Context, vae: g.ModelHandle, latent: torch.Tensor) -> torch.Tensor:
    """`[1, 16, T, h, w]` -> `[F, H, W, 3]` in 0..1."""
    codec = vae_for(vae.descriptor)
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry):
        out = codec.decode(entry.module, latent, check=ctx.check_cancelled)
    return out[0, :3].permute(1, 2, 3, 0).float().cpu().clamp_(0.0, 1.0)


@g.node(
    id="WanSoundToVideo",
    references=g.refs.slots(picture=["reference_image"], sound=["audio"]),
    version="1.1",
    title="Wan sound to video",
    category="conditioning/video",
    keywords=["WanS2VToVideo", "WanSoundImageToVideo", "WanSoundImageToVideoExtend", "s2v", "speech to video", "talking head", "lip sync", "audio to video",
              "wav2vec2", "wan"],
    description="Speech-to-video conditioning for Wan 2.2 S2V, one segment, frames long at 16 fps: the reference picture "
                "(the person, kept at model time 0), the speech's wav2vec2 features for this clip's time window, an optional pose "
                "video (16 fps) and, to continue a longer video, the video so far (its last 73 frames are the motion frames). "
                "The negative side gets the same inputs with silent audio. Decode with Wan S2V decode. segments tells how many "
                "segments the speech fills.",
    type_params={"A": g.arch()},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>"),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("audio_encoder", "ModelFile<audio_encoder>", widget=g.w.model("audio_encoder"),
           description="wav2vec2-large English (wav2vec2_large_english or the release's wav2vec2-large-xlsr-53-english)."),
        In("audio", "Audio"),
        In("reference_image", "Image", label="Reference image", was=["ref_image"]),
        In("pose_video", "Video", optional=True, description="Pose frames (for example DWPose) at 16 fps; the clip's window is used."),
        In("previous_video", "Video", optional=True,
           description="The video so far (Wan S2V decode of the previous clip): continue from its last 73 frames."),
        In("segment", "Int", default=0, min=0, max=999, description="Which segment of the speech: pictures segment x frames .. (segment + 1) x frames.", was=["clip"]),
        In("width", "Int", default=832, min=64, max=4096, step=16),
        In("height", "Int", default=480, min=64, max=4096, step=16),
        In("frames", "Int", default=CLIP_FRAMES, min=4, max=400, step=4, description="Frames per segment (4n; the release uses 80).", was=["length"]),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>"), Out("latent", "Latent<A>"),
             Out("segments", "Int", was=["clips"])],
    device="gpu",
    models=["vae", "audio_encoder"],
)
def wan_sound_to_video(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, vae: g.ModelHandle,
                       audio_encoder: g.ModelFileRef, audio: g.AudioValue, reference_image: g.ImageValue, segment: int, width: int, height: int,
                       frames: int, pose_video: g.VideoValue | None = None, previous_video: g.VideoValue | None = None) -> dict:
    if vae.arch.split(".")[0] != "wan21":
        raise g.UserError(f"Wan sound to video takes the Wan 2.1 VAE (Load VAE with family wan21), got {vae.arch}")
    if width % 16 or height % 16:
        raise g.UserError(f"Wan S2V needs sides that are multiples of 16 (the release uses multiples of 64), got {width}x{height}")
    if frames % 4:
        raise g.UserError(f"frames must be a multiple of 4 (the release uses 80), got {frames}")
    fps = F.FPS
    feats, clips = speech_features(ctx, audio_encoder, delayed(audio, FIRST_DROP / fps), frames, fps)
    if segment >= clips:
        raise g.UserError(f"the speech fills {clips} segment(s) of {frames} frames; segment {segment} is past its end")
    window = feats[..., segment * frames:(segment + 1) * frames]
    latents = frames // 4

    ref = encode(ctx, vae, fit(reference_image, width, height)[None])[:, :, :1]
    if pose_video is not None:
        late = FIRST_DROP if segment == 0 else 0  # as the speech: the first frame stands in for the dropped ones
        pose = resized(pick(_frames(pose_video), float(pose_video.fps or fps), fps, segment * frames - FIRST_DROP + late, frames - late), width, height)
        pose = torch.cat([pose[:1].expand(late, -1, -1, -1), pose])
        if pose.shape[0] < frames:  # past the pose video's end: black (-1), as the reference pads
            pose = torch.cat([pose, torch.zeros(frames - pose.shape[0], height, width, 3)])
        cond = encode(ctx, vae, torch.cat([pose[:1], pose]))[:, :, 1:]
    else:
        cond = torch.zeros(1, 16, latents, height // 8, width // 8)
    motion = None
    if previous_video is not None:
        prev = resized(_frames(previous_video)[-MOTION_FRAMES:], width, height)
        if prev.shape[0] < MOTION_FRAMES:  # the reference's motion buffer starts as zeros (gray)
            prev = torch.cat([torch.full((MOTION_FRAMES - prev.shape[0], height, width, 3), 0.5), prev])
        motion = encode(ctx, vae, prev)[:, :, :LAT_MOTION_FRAMES]
    if tuple(cond.shape[2:]) != (latents, height // 8, width // 8):
        raise g.UserError(f"the pose latents are {tuple(cond.shape[2:])}, expected {(latents, height // 8, width // 8)}")
    common = {"ref": ref, "motion": motion, "cond": cond, "drop_motion": motion is None, "length": frames}
    pos = {**common, "audio": window}
    neg = {**common, "audio": torch.zeros_like(window)}
    ctx.log.info("Wan S2V segment %d of %d: %d frames %dx%d (%d latent frames), %s, %s", segment + 1, clips, frames, width, height, latents,
                 "pose video" if pose_video is not None else "no pose video",
                 "continuing from the previous video" if motion is not None else "first clip (no motion frames)")

    def add(cond_value: g.ConditioningValue, extra: dict) -> g.ConditioningValue:
        return g.ConditioningValue(arch=cond_value.arch, entries=[with_inputs(e, "Wan sound to video", {KEY: extra}) for e in cond_value.entries])

    latent = g.LatentValue(samples=torch.zeros(1, 16, latents, height // 8, width // 8), arch=vae.arch, fps=fps)
    return {"positive": add(positive, pos), "negative": add(negative, neg), "latent": latent, "segments": clips}


@g.node(
    id="WanS2VDecode",
    version="1.0",
    title="Wan S2V decode",
    category="latent/vae",
    keywords=["s2v", "speech to video", "decode", "wan"],
    description="Decode a Wan S2V clip the way the release does: behind its motion frames (or, for the first clip, its "
                "reference latent, then the first 3 frames dropped), and append it to the previous video. Optional audio is "
                "fitted to the whole video.",
    type_params={"A": g.arch()},
    inputs=[
        In("vae", "Vae<A>", label="VAE"),
        In("latent", "Latent<A>"),
        In("positive", "Conditioning<A>", description="The positive output of the clip's Wan sound to video node."),
        In("previous_video", "Video", optional=True),
        In("audio", "Audio", optional=True),
    ],
    outputs=[Out("video", "Video")],
    device="gpu",
    models=["vae"],
)
def wan_s2v_decode(ctx: g.Context, *, vae: g.ModelHandle, latent: g.LatentValue, positive: g.ConditioningValue,
                   previous_video: g.VideoValue | None = None, audio: g.AudioValue | None = None) -> dict:
    from graft_core.video.nodes import _clip

    info = next(((e.extras or {}).get(KEY) for e in positive.entries if KEY in (e.extras or {})), None)
    if info is None:
        raise g.UserError("positive is not from Wan sound to video")
    samples = latent.samples.float()
    if samples.ndim != 5 or samples.shape[0] != 1:
        raise g.UserError(f"Wan S2V decode takes one video latent [1, 16, T, h, w], got {tuple(samples.shape)}")
    length = int(info["length"])
    if info.get("motion") is not None:
        frames = decode(ctx, vae, torch.cat([info["motion"].float(), samples], dim=2))[-length:]
    else:
        frames = decode(ctx, vae, torch.cat([info["ref"].float(), samples], dim=2))[-length:][FIRST_DROP:]
    if previous_video is not None:
        prev = _frames(previous_video)
        if tuple(prev.shape[1:3]) != tuple(frames.shape[1:3]):
            prev = resized(prev, frames.shape[2], frames.shape[1])
        frames = torch.cat([prev, frames])
    ctx.log.info("Wan S2V decode: %d new frames, %d in all at %g fps", frames.shape[0] - (0 if previous_video is None else
                 _frames(previous_video).shape[0]), frames.shape[0], F.FPS)
    return {"video": _clip(frames, F.FPS, audio)}
