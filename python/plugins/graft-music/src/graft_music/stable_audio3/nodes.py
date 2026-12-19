"""Stable Audio 3 nodes: loaders (the checkpoint's network, the SAME autoencoder, the T5Gemma encoder) and Stable Audio 3
Generate (text to audio, audio to audio, inpaint and continuation, LoRA through Load LoRA)."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit import descriptors as d
from graft_core.toolkit.sampling import unread_settings
from graft_core.toolkit.text import template, register_recipe, Recipe, TapSpec
from graft_music.stable_audio3 import dit, pipeline as P, vae as V
from graft_music.stable_audio3 import family as fam

ARCH = fam.ARCH
AUDIO = "Audio"
CAT = "music/stable-audio3"
LOADER = "graft_music.stable_audio3_dit"
MAX_SECONDS = dit.MAX_SECONDS

# T5Gemma b-b-ul2 encoder, last hidden state, no special tokens, 256 tokens, the real tokens only (diffusers
# StableAudio3Pipeline.encode_prompt; the DiT fills the unused positions with its learned padding embedding).
RECIPE = register_recipe(Recipe(id="stable_audio3", version=1, render=template("{}"), taps=TapSpec(layers=(-1,)), padding="right",
                                max_length=dit.TEXT_TOKENS, post="masked_list"))


@g.model_loader(LOADER)
def load_network(descriptor: dict) -> torch.nn.Module:
    from graft_core.toolkit.weights import open_state_dict

    dtype = {"fp32": torch.float32, "fp16": torch.float16}.get(str(descriptor.get("dtype")), torch.bfloat16)
    state = open_state_dict(descriptor["path"])
    prefix = dit.prefix_of(state)
    cfg = dit.config_from_shapes({k: tuple(v.shape) for k, v in state.items()}, prefix)
    try:
        return dit.build(cfg, state, dtype, prefix)
    except ValueError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'model')}: {err}") from err


def _variant(path: Path, choice: str) -> str:
    if choice in ("distilled", "base"):
        return choice
    return "base" if "base" in (path.name + " " + path.parent.name).lower() else "distilled"


@g.node(
    id="LoadStableAudio3Model", was=["LoadStableAudio3"], version="1.1", title="Load Stable Audio 3 model", category=CAT, keywords=["stable audio", "sa3", "stable audio 3", "sfx", "music model", "load diffusion model", "UNETLoader"],
    description="Load a Stable Audio 3 checkpoint (small music, small sfx or medium; the file also holds the SAME autoencoder, which "
                "Load Stable Audio 3 VAE reads). variant auto takes 'base' from the file name: distilled models sample in 8 ping-pong "
                "steps without guidance, base models in about 50 steps with guidance.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[In("file", "ModelFile<diffusion_model>", was=["model"], widget=g.w.model("diffusion_model", ARCH)),
            In("variant", "String", default="auto", choices=["auto", "distilled", "base"]),
            In("dtype", "String", default="auto", choices=["auto", "bf16", "fp16", "fp32"], advanced=True, description="auto: bf16."), g.residency_input()],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
)
def load_stable_audio3(ctx: g.Context, *, file: g.ModelFileRef, variant: str, dtype: str, residency: str = "auto") -> dict:
    dtype = "bf16" if dtype == "auto" else dtype
    from graft_core.toolkit.weights import read_header

    path = ctx.resolve_model(file)
    try:
        tensors, _ = read_header(path)
        cfg = dit.config_from_shapes({k: tuple(v.shape) for k, v in tensors.items()})
    except (KeyError, ValueError, OSError) as err:
        raise g.ModelLoadError(f"{file.name or path.name}: not a Stable Audio 3 checkpoint ({err})") from err
    v = _variant(path, variant)
    desc = d.component(LOADER, "DiT", ref=file, path=path, identity=d.file_identity(file, path), dtype=dtype, arch=ARCH,
                       nbytes=path.stat().st_size, variant=v, family=ARCH)
    desc = g.with_residency(desc, residency)
    ctx.log.info("Stable Audio 3 %s: %d blocks, width %d, %d memory tokens, %s time features", v, cfg["depth"], cfg["embed_dim"],
                 cfg["memory_tokens"], "learned" if cfg["learned_time"] else "exponential")
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(LOADER)(desc), bytes_hint=desc["bytes"], label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": d.handle(desc)}


@g.node(
    id="LoadStableAudio3VAE", version="1.1", title="Load Stable Audio 3 VAE", category=CAT, keywords=["same autoencoder", "stable audio vae"],
    description="Load the SAME autoencoder of Stable Audio 3 (44.1 kHz stereo, 256 channels, 4096x), from its own file or from the "
                "checkpoint that holds it (pretransform.model.*). The core Load VAE node loads the same files.",
    inputs=[In("vae", "ModelFile<vae>", label="VAE", widget=g.w.model("vae", ARCH)),
            In("dtype", "String", default="auto", choices=["auto", "bf16", "fp16", "fp32"], advanced=True, description="auto: bf16."), g.residency_input()],
    outputs=[Out("vae", f"Vae<{ARCH}>", label="VAE")],
    device="cpu",
)
def load_vae(ctx: g.Context, *, vae: g.ModelFileRef, dtype: str, residency: str = "auto") -> dict:
    dtype = "bf16" if dtype == "auto" else dtype
    from graft_core.toolkit.weights import read_header

    path = ctx.resolve_model(vae)
    tensors, _ = read_header(path)
    found = V.detect({k: tuple(t.shape) for k, t in tensors.items()})
    if found is None:
        raise g.ModelLoadError(f"{vae.name or path.name}: not the Stable Audio 3 SAME autoencoder")
    found = {k: v for k, v in found.items() if k not in ("label", "arch")}
    desc = d.component(V.LOADER, "VAE", ref=vae, path=path, identity=d.file_identity(vae, path), dtype=dtype, arch=ARCH,
                       nbytes=path.stat().st_size, standalone=True, vae=V.VAE_ID, options=found)
    desc = g.with_residency(desc, residency)
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(V.LOADER)(desc), bytes_hint=desc["bytes"], label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"vae": d.handle(desc)}


@g.node(
    id="LoadStableAudio3TextEncoder", version="1.0", title="Load Stable Audio 3 text encoder", category=CAT,
    keywords=["t5gemma", "stable audio text encoder"],
    description="Load the T5Gemma b-b-ul2 encoder (one safetensors file with the tokenizer inside) that Stable Audio 3 reads prompts with.",
    inputs=[In("file", "ModelFile<text_encoder>", widget=g.w.model("text_encoder", "t5gemma_b")),
            In("device", "String", default="auto", choices=["auto", "gpu", "stream", "cpu"], advanced=True), g.residency_input()],
    outputs=[Out("clip", f"Clip<{ARCH}>", label="Text encoder")],
    device="cpu",
    cache="memory",
)
def load_text_encoder(ctx: g.Context, *, file: g.ModelFileRef, device: str, residency: str = "auto") -> dict:
    from graft_core.toolkit.text import load_text_encoder as load_encoder

    return {"clip": load_encoder(ctx, file, arch=ARCH, device=device, residency=residency, expect=("t5gemma",))}


def _wave(audio: g.AudioValue | None) -> torch.Tensor | None:
    """First clip as stereo [2, S] at 44.1 kHz in -1..1."""
    if audio is None:
        return None
    from graft_core.toolkit.audio import resample_sinc as resample

    w = audio.waveform
    if w.ndim == 2:
        w = w.unsqueeze(0)
    w = w[0].detach().float().cpu()
    if w.shape[0] == 1:
        w = w.repeat(2, 1)
    w = w[:2]
    if int(audio.sample_rate) != V.SAMPLE_RATE:
        w = resample(w, int(audio.sample_rate), V.SAMPLE_RATE)
    return w.clamp(-1.0, 1.0)


def _text(ctx: g.Context, clip: g.ModelHandle, prompt: str) -> torch.Tensor:
    """The prompt's T5Gemma tokens `[n, 768]` (float32, CPU); an empty prompt has none (the DiT pads the whole sequence)."""
    if not prompt.strip():
        return torch.zeros(0, 0)
    from graft_core.toolkit.text import encode_with

    return encode_with(ctx, clip, RECIPE, [prompt]).embeds[0].float().cpu()


@g.node(
    id="StableAudio3Generate", version="1.0", title="Stable Audio 3 generate", category=CAT,
    keywords=["stable audio", "text to audio", "sound effect", "music", "audio to audio", "inpaint", "continue", "extend"],
    description="Generate audio with Stable Audio 3 from a prompt (T5Gemma). text2audio makes duration seconds from noise. audio2audio "
                "varies the source (init_noise_level: 1 = from scratch, small = close to the source). inpaint regenerates "
                "region_start..region_end of the source and keeps the rest; continue keeps the source and writes on to duration "
                "seconds. Distilled models: 8 steps, no guidance. Base models: about 50 steps with guidance (negative prompt optional).",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[
        In("model", "Model<A>"),
        In("clip", "Clip<A>", label="Text encoder"),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("prompt", "String", default="", multiline=True, widget=g.w.prompt()),
        In("negative_prompt", "String", default="", multiline=True, advanced=True, description="Guided (base) models only; empty = unconditional."),
        In("mode", "String", default="text2audio", choices=P.MODES),
        In("duration", "Float", default=10.0, min=0.0, max=MAX_SECONDS, step=0.1,
           description="Seconds (small models up to 120, medium up to 380). 0 = the source's length."),
        In("audio", AUDIO, optional=True, label="Source audio", description="audio2audio, inpaint and continue."),
        In("init_noise_level", "Float", default=0.8, min=0.01, max=1.0, step=0.01, description="audio2audio: how far the source is noised."),
        In("region_start", "Float", default=0.0, min=0.0, max=MAX_SECONDS, step=0.01, description="inpaint: start of the part to regenerate, seconds."),
        In("region_end", "Float", default=0.0, min=0.0, max=MAX_SECONDS, step=0.01, description="inpaint: end of that part (0 = to the end)."),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("steps", "Int", default=0, min=0, max=200, widget=g.w.slider(), description="0 = 8 (distilled) or 50 (base)."),
        In("cfg", "Float", default=0.0, min=0.0, max=15.0, step=0.1, advanced=True, description="0 = 1 (distilled, off) or 5 (base)."),
        In("logsnr_min", "Float", default=-6.2, min=-20.0, max=0.0, step=0.1, advanced=True),
        In("logsnr_max", "Float", default=2.0, min=0.0, max=20.0, step=0.1, advanced=True),
        In("batch", "Int", default=1, min=1, max=8, advanced=True),
    ],
    outputs=[Out("audio", AUDIO), Out("latent", "Latent<A>")],
    view=g.views.audio_range("audio", "region_start", "region_end"),
    device="gpu", models=["model", "clip", "vae"],
)
def stable_audio3_generate(ctx: g.Context, *, model, clip, vae, prompt, negative_prompt, mode, duration, audio=None, init_noise_level,
                           region_start, region_end, seed, steps, cfg, logsnr_min, logsnr_max, batch) -> dict:
    from graft_core.toolkit.family import vae_for
    from graft_core.toolkit.lora import use_model

    unread_settings(ctx, model)
    if mode not in P.MODES:
        raise g.UserError(f"mode must be one of {P.MODES}, got {mode!r}")
    base = model.descriptor.get("variant") == "base"
    steps = int(steps) or (50 if base else 8)
    scale = float(cfg) or (5.0 if base else 1.0)
    src = _wave(audio)
    if mode != "text2audio" and src is None:
        raise g.UserError(f"mode {mode} needs a source audio")
    src_seconds = 0.0 if src is None else src.shape[-1] / V.SAMPLE_RATE
    dur = float(duration) if float(duration) > 0 else (src_seconds if mode in ("audio2audio", "inpaint") else 0.0)
    if dur <= 0:
        raise g.UserError("set a duration above 0" + (" (continue needs it longer than the source)" if mode == "continue" else ""))
    if dur > MAX_SECONDS:
        raise g.UserError(f"duration is at most {MAX_SECONDS:g} seconds, got {dur:g}")
    if mode == "continue" and dur <= src_seconds + 0.25:
        raise g.UserError(f"continue writes past the source: duration {dur:g} s is not longer than the source's {src_seconds:.2f} s")
    frames, wave_len, b = P.frames_for(dur), int(dur * V.SAMPLE_RATE), int(batch)
    venc = vae_for(vae.descriptor)
    v_entry = ctx.models.materialize(vae)
    ref = None
    if src is not None:
        with ctx.models.use(v_entry):
            ref = venc.encode(v_entry.module, src[None], check=ctx.check_cancelled).float().cpu()
    guided = scale > 1.0
    pos_text = _text(ctx, clip, prompt)
    neg_text = _text(ctx, clip, negative_prompt) if guided else None
    with use_model(ctx, model) as m_entry:
        net = m_entry.module
        pos = net.context(pos_text, dur)
        neg = net.context(neg_text, dur) if guided else None
        x = ctx.noise(int(seed), (b, V.CHANNELS, frames)).float().cpu()
        sigmas = dit.logsnr_sigmas(steps, 1.0, float(logsnr_min), float(logsnr_max))
        keep = z = None
        if mode == "audio2audio":
            n = float(init_noise_level)
            z = torch.zeros(1, V.CHANNELS, frames)
            m = min(frames, ref.shape[-1])
            z[..., :m] = ref[:1, :, :m]
            x = (1.0 - n) * z + n * x
            sigmas = dit.logsnr_sigmas(steps, n, float(logsnr_min), float(logsnr_max))
        elif mode in ("inpaint", "continue"):
            try:
                keep = P.keep_mask(frames, region_start, region_end) if mode == "inpaint" else torch.ones(1, 1, frames)
            except ValueError as err:
                raise g.UserError(str(err)) from err
            have = ref.shape[-1] if mode == "inpaint" else max(1, int(src_seconds * V.SAMPLE_RATE // V.RATIO))
            keep[..., have:] = 0.0  # frames past the source are always generated
            z = ref
        local = P.local_condition(frames, b, z, keep)
        ctx.log.info("Stable Audio 3 %s %s: %.2f s, %d latent frames, %d steps, %s", "base" if base else "distilled", mode, dur, frames,
                     steps, f"guidance {scale:g}" if guided else "no guidance")
        lat = P.sample(net, pos, neg, x, sigmas, local=local, cfg=scale, pingpong=not base, seed=int(seed), check=ctx.check_cancelled,
                       progress=lambda i, t: ctx.progress(i, t))
    with ctx.models.use(v_entry):
        wave = venc.decode(v_entry.module, lat, check=ctx.check_cancelled).float().cpu()
    wave = wave[..., :wave_len]
    peak = wave.abs().amax(dim=(1, 2), keepdim=True)
    if bool((peak > 1.0).any()):
        wave = wave / peak.clamp(min=1.0)
    return {"audio": g.AudioValue(waveform=wave.clamp(-1.0, 1.0).contiguous(), sample_rate=V.SAMPLE_RATE),
            "latent": g.LatentValue(samples=lat, arch=ARCH, sample_rate=V.SAMPLE_RATE)}
