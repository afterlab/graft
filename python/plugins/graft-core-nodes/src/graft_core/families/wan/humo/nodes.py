"""Wan HuMo nodes: Load Wan HuMo model, Wan HuMo to video (reference pictures, audio, guidance) and Wan HuMo trim
references (drops the pictures' latent frames before decoding). Text encoder, VAE, sampler and decoder are the shared
Wan ones."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.components.vae.registry import vae_for
from graft_core.families.wan.adapter import CONCAT_KEY
from graft_core.families.wan.humo import audio as A
from graft_core.families.wan.humo import config as HC
from graft_core.families.wan.humo import guidance  # noqa: F401  (registers the guidance extension)
from graft_core.families.wan.humo import loaders
from graft_core.families.wan.humo.network import AUDIO_KEY, REF_KEY
from graft_core.families.wan.magref.compose import fit_pad, flatten
from graft_core.families.wan.magref.nodes import pictures_of
from graft_core.families.wan.nodes import MEMORY_MODES, WEIGHT_DTYPES, _nbytes
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.family.latent import latents_to_frames, shape_for
from graft_core.families.wan.family import WAN21
from graft_core.family.fitting import fitting
from graft_core.family.registry import find_family
from graft_core.latent.value import with_samples
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.sampling.settings import with_inputs

MAX_PICTURES = 4
for _v in HC.VARIANTS.values():
    g.arch_spec(_v.arch, _v.title, parent="wan21", sampling=fitting(WAN21.sampling(_v.arch)))


@g.node(
    id="LoadWanHuMoModel",
    was=["LoadWanHuMo"],
    version="1.1",
    title="Load Wan HuMo model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "humo", "HuMo", "audio driven", "talking", "lip sync", "human video", "wan", "load diffusion model",
        "diffusion model loader", "load unet", "unet",
    ],
    description="Load a HuMo video DiT (text + reference pictures + audio to human video) from a single file: HuMo 17B (the "
                "Wan 2.1 14B layout with the conditioning channels) or HuMo 1.7B (the 1.3B layout), each with its audio "
                "projection and per-block audio cross-attention; bf16, fp16, fp8, scaled fp8, the other quantised formats and "
                "GGUF stay as stored. Wire it to the Sampler with the conditioning of Wan HuMo to video.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ("wan21.humo17b", "wan21.humo1_7b"))),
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
def load_wan_humo(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = loaders.inspect(path)
    except (loaders.NotHuMo, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    cfg = info.config.wan
    variant = HC.variant_of(cfg.concat_channels)
    v = HC.VARIANTS[variant]
    nbytes = _nbytes(path, info, weight_dtype)
    sampling = {"kind": "flow", "prediction": "flow", "shift": {"mode": "shift", "shift": v.shift}}
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype,
                     arch="wan21", nbytes=nbytes, variant=variant, sampling=sampling, compute_dtype="bf16", weight_dtype=weight_dtype,
                     storage=info.storage, memory_mode=memory_mode, options={"dim": cfg.dim, "ffn_dim": cfg.ffn_dim, "model_type": "humo"})
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: %s, %d blocks, width %d, %d input channels, audio %d tokens of %d per latent frame, file storage %s%s, "
                 "about %.2f GB; defaults: shift %g, %d steps, text scale (cfg) %g, audio scale %g%s, %g fps", name, v.title, cfg.num_layers,
                 cfg.dim, cfg.in_dim, info.config.audio_tokens, info.config.audio_dim, info.storage, f" ({info.quant})" if info.quant else "",
                 nbytes / 1e9, v.shift, v.steps, v.scale_t, v.scale_a, f", image scale {v.scale_i:g}" if v.scale_i else "", HC.FPS)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch="wan21",
                   residency=residency)
    return {"model": handle(desc)}


def _encode(ctx: g.Context, codec: Any, entry: Any, clip: torch.Tensor) -> torch.Tensor:
    """`clip` `[F, H, W, 3]` in 0..1 -> its latent `[1, 16, T, h, w]` (float32, CPU)."""
    with ctx.models.use(entry):
        return codec.encode(entry.module, clip.permute(3, 0, 1, 2).unsqueeze(0).contiguous(), check=ctx.check_cancelled).float().cpu()


@g.node(
    id="WanHuMoToVideo",
    references=g.refs.slots(picture=["references"], sound=["audio"]),
    version="1.1",
    title="Wan HuMo to video",
    category="conditioning/video",
    keywords=["HuMo", "humo", "audio to video", "talking head", "lip sync", "speech driven", "human video", "subject reference",
              "text image audio", "wan"],
    description="Conditioning for HuMo: up to four reference pictures of the person (or props) and an audio track (speech or "
                "singing, encoded with Whisper-large-v3) on the positive prompt, and HuMo's guidance mix of text, picture and "
                "audio passes (the Sampler's cfg is the text scale; audio_scale and image_scale are the others). Without "
                "pictures the clip follows text and audio; without audio, text and pictures. The latent holds the clip and one "
                "latent frame per picture after it: sample it, then Wan HuMo trim references before VAE decode video. HuMo was "
                "trained on 97-frame clips at 25 fps (480p and 720p).",
    type_params={"A": g.arch()},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>"),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("audio", "Audio", optional=True),
        In("audio_encoder", "ModelFile<audio_encoder>", label="audio encoder", optional=True, widget=g.w.model("audio_encoder"),
           description="Whisper-large-v3 (whisper_large_v3): needed with audio."),
        In("references", "Image", optional=True, variadic=(1, MAX_PICTURES),
           description="Reference pictures (at most 4 in all; a batch counts as several), each fitted to the video size on white."),
        In("width", "Int", default=832, min=32, max=4096, step=16),
        In("height", "Int", default=480, min=32, max=4096, step=16),
        In("frames", "Int", default=HC.FRAMES, min=1, max=1025, step=4, description="Pixel frames (4n+1) at 25 fps.", was=["length"]),
        In("audio_scale", "Float", default=HC.VARIANTS["wan21.humo17b"].scale_a, min=0.0, max=30.0, step=0.1,
           description="Audio guidance (HuMo 17B 5.5, HuMo 1.7B 7.5)."),
        In("image_scale", "Float", default=HC.VARIANTS["wan21.humo1_7b"].scale_i, min=0.0, max=30.0, step=0.1,
           description="Picture guidance, HuMo 1.7B only (4.0); HuMo 17B mixes the pictures through the text scale."),
        In("step_change", "Float", default=HC.VARIANTS["wan21.humo17b"].step_change, min=0.0, max=1000.0, step=1.0, advanced=True,
           description="HuMo 17B: above this model time (of 1000) the negative pass keeps the pictures; below it the text scale "
                       "is lowered by 2 (the release's rule)."),
        In("batch", "Int", default=1, min=1, max=16, advanced=True),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>"), Out("latent", "Latent<A>")],
    device="gpu",
    models=["vae", "audio_encoder"],
)
def wan_humo_to_video(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, vae: g.ModelHandle, width: int,
                      height: int, frames: int, audio_scale: float, image_scale: float, step_change: float, batch: int,
                      audio: g.AudioValue | None = None, audio_encoder: g.ModelFileRef | None = None,
                      references: list[g.ImageValue] | None = None) -> dict:
    if vae.arch != "wan21":
        raise g.UserError(f"Wan HuMo takes the Wan 2.1 VAE (Load VAE with family wan21), got {vae.arch}")
    layout = find_family("wan21").layout("wan21")
    if width % layout.pixel_multiple or height % layout.pixel_multiple:
        raise g.UserError(f"Wan needs sides that are multiples of {layout.pixel_multiple}, got {width}x{height}")
    pictures = pictures_of(references)
    if len(pictures) > MAX_PICTURES:
        raise g.UserError(f"Wan HuMo takes at most {MAX_PICTURES} reference pictures, got {len(pictures)}")
    if audio is not None and audio_encoder is None:
        raise g.UserError("audio needs the audio encoder: set a Whisper-large-v3 file (whisper_large_v3) on audio encoder")
    video = tuple(shape_for(layout, batch=batch, width=width, height=height, frames=frames))
    latents, lh, lw = (int(n) for n in video[2:])
    asked, frames = frames, latents_to_frames(layout, latents)
    if frames != asked:
        ctx.log.info("%d frames rounded down to %d (4n+1)", asked, frames)
    n = max(1, len(pictures))
    total = latents + n
    codec = vae_for(vae.descriptor)
    entry = ctx.models.materialize(vae)
    if pictures:
        ref = torch.cat([_encode(ctx, codec, entry, fit_pad(flatten(p), width, height)[0][None]) for p in pictures], dim=2)[:, :, :, :lh, :lw]
    else:
        ref = torch.zeros(1, video[1], 1, lh, lw)
    zero = _encode(ctx, codec, entry, torch.full(((total - 1) * 4 + 1, height, width, 3), 0.5))[:, :, :total, :lh, :lw]
    mask = torch.zeros(1, 4, total, lh, lw)
    mask[:, :, latents:] = 1.0
    y_null = torch.cat([mask, zero], dim=1)
    y_image = torch.cat([mask, torch.cat([zero[:, :, :latents], ref], dim=2)], dim=1)
    ref_zero = torch.zeros_like(ref)
    pos: dict[str, Any] = {CONCAT_KEY: y_image if pictures else y_null, REF_KEY: ref if pictures else ref_zero}
    if audio is not None:
        device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
        enc = ctx.models.materialize(handle(A.whisper_descriptor(ctx, audio_encoder, device)))
        with ctx.models.use(enc, device=device):
            emb = A.features(enc.module, audio, check=ctx.check_cancelled)
        pos[AUDIO_KEY] = A.windows(emb, frames, extra=n)
        ctx.log.info("audio: %.2f s, %d feature frames at 25 fps for %d frames (%.2f s)", audio.waveform.shape[-1] / audio.sample_rate,
                     emb.shape[0], frames, frames / HC.FPS)
    pos[guidance.KEY] = {"image": bool(pictures), "audio": audio is not None, "scale_a": float(audio_scale), "scale_i": float(image_scale),
                         "step_change": float(step_change), "refs": n, "y_image": y_image, "ref_zero": ref_zero}
    neg = {CONCAT_KEY: y_null, REF_KEY: ref_zero}
    mode = "text, pictures and audio" if pictures and audio is not None else "text and audio" if audio is not None else \
        "text and pictures" if pictures else "text only (no pictures, no audio: plain guidance)"
    ctx.log.info("Wan HuMo: %s; %d frames %dx%d (%d latent frames + %d reference frame%s)", mode, frames, width, height, latents, n,
                 "" if n == 1 else "s")

    def add(cond: g.ConditioningValue, extras: dict) -> g.ConditioningValue:
        return g.ConditioningValue(arch=cond.arch, entries=[with_inputs(e, "Wan HuMo to video", extras, AUDIO_KEY, REF_KEY) for e in cond.entries])

    samples = torch.zeros(video[0], video[1], total, lh, lw)
    return {"positive": add(positive, pos), "negative": add(negative, neg),
            "latent": g.LatentValue(samples=samples, arch="wan21", fps=HC.FPS)}


@g.node(
    id="WanHuMoTrimLatent",
    version="1.0",
    title="Wan HuMo trim references",
    category="latent/video",
    keywords=["HuMo", "humo", "trim latent", "drop reference frames", "wan"],
    description="Drop the reference pictures' latent frames that Wan HuMo to video appends after the clip, so VAE decode "
                "video gives only the generated frames. Takes the positive conditioning of the same Wan HuMo node.",
    type_params={"A": g.arch()},
    inputs=[In("latent", "Latent<A>"), In("positive", "Conditioning<A>")],
    outputs=[Out("latent", "Latent<A>")],
    device="cpu",
)
def wan_humo_trim_latent(ctx: g.Context, *, latent: g.LatentValue, positive: g.ConditioningValue) -> dict:
    params = next(((e.extras or {})[guidance.KEY] for e in positive.entries if guidance.KEY in (e.extras or {})), None)
    if params is None:
        raise g.UserError("the positive conditioning is not from Wan HuMo to video")
    n = int(params["refs"])
    s = latent.samples
    if s.ndim != 5 or s.shape[2] <= n:
        raise g.UserError(f"expected a video latent longer than {n} frames, got {tuple(s.shape)}")
    mask = latent.noise_mask[:, :, :-n] if latent.noise_mask is not None and latent.noise_mask.ndim == 5 else latent.noise_mask
    return {"latent": with_samples(latent, s[:, :, :-n].contiguous(), noise_mask=mask, fps=latent.fps or HC.FPS)}
