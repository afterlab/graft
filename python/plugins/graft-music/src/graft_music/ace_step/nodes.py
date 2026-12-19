"""ACE-Step 1.5 nodes: loaders (DiT, text encoder, 5 Hz LM), the plan / codes language-model node, audio to codes,
and ACE-Step generate (every task: text to music, cover, repaint, lego, extract, complete)."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit import descriptors as d
from graft_core.toolkit.sampling import unread_settings
from graft_music.ace_step import family as fam
from graft_music.ace_step import loader, pipeline as P, text as T
from graft_music.ace_step import vae as V

ARCH = fam.ARCH
AUDIO = "Audio"
CAT = "music/ace-step"


def _dtype_input():
    return In("dtype", "String", default="auto", choices=["auto", "bf16", "fp16", "fp32"], advanced=True,
              description="Weights and compute dtype (auto: bf16, as upstream on a GPU).")


def _nbytes(path: Path) -> int:
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*.safetensors"))
    return path.stat().st_size


@g.node(
    id="LoadAceStepModel", was=["LoadAceStep"], version="1.1", title="Load ACE-Step 1.5 model", category=CAT, keywords=["ace step", "acestep", "music model", "dit", "load diffusion model", "UNETLoader"],
    description="Load an ACE-Step 1.5 DiT file (turbo, base, sft or XL; the ACE-Music and the Comfy-Org files share the layout). "
                "The variant comes from the config.json beside the file or its name unless set; a silence_latent.pt beside it is used, "
                "else the silence latent is made with the VAE.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[In("file", "ModelFile<diffusion_model>", was=["model"], widget=g.w.model("diffusion_model", ARCH)),
            In("variant", "String", default="auto", choices=["auto", "turbo", "base", "sft"],
               description="turbo: CFG-distilled, 8 steps. base / sft: guidance, 32 / 50 steps, and the lego, extract and complete tasks."),
            _dtype_input(), g.residency_input()],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
)
def load_ace_step(ctx: g.Context, *, file: g.ModelFileRef, variant: str, dtype: str, residency: str = "auto") -> dict:
    dtype = "bf16" if dtype == "auto" else dtype
    from graft_core.toolkit.weights import read_header

    path = ctx.resolve_model(file)
    try:
        tensors, _ = read_header(path)
        cfg = loader.config_from_shapes({k: tuple(v.shape) for k, v in tensors.items()})
    except (KeyError, ValueError, OSError) as err:
        raise g.ModelLoadError(f"{file.name or path.name}: not an ACE-Step 1.5 DiT ({err})") from err
    v = loader.variant_of(path, variant)
    silence = loader.silence_file(path)
    xl = " XL" if cfg.hidden_size != 2048 else ""
    desc = d.component(loader.DIT_LOADER, "DiT", ref=file, path=path, identity=d.file_identity(file, path), dtype=dtype, arch=ARCH,
                       nbytes=_nbytes(path), variant=v, family=ARCH, options={"silence": str(silence) if silence else None})
    desc = g.with_residency(desc, residency)
    ctx.log.info("ACE-Step 1.5%s %s: %d layers, width %d%s", xl, v, cfg.num_hidden_layers, cfg.hidden_size,
                 "" if silence else "; no silence_latent.pt beside it, the VAE makes one")
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(loader.DIT_LOADER)(desc), bytes_hint=desc["bytes"], label=desc["name"],
                   arch=ARCH, residency=residency)
    return {"model": d.handle(desc)}


@g.node(
    id="LoadAceStepVAE", version="1.1", title="Load ACE-Step VAE", category=CAT, keywords=["ace step vae", "oobleck", "music vae"],
    description="Load the ACE-Step 1.5 audio VAE (Oobleck, 48 kHz stereo, 64 channels at 25 frames per second; the diffusers and the "
                "stable-audio-tools layouts). The core Load VAE node loads the same files.",
    inputs=[In("vae", "ModelFile<vae>", label="VAE", widget=g.w.model("vae", ARCH)),
            In("dtype", "String", default="auto", choices=["auto", "fp32", "bf16", "fp16"], advanced=True,
               description="auto: fp32, as upstream (the decoder is sensitive to half precision)."), g.residency_input()],
    outputs=[Out("vae", f"Vae<{ARCH}>", label="VAE")],
    device="cpu",
)
def load_vae(ctx: g.Context, *, vae: g.ModelFileRef, dtype: str, residency: str = "auto") -> dict:
    dtype = "fp32" if dtype == "auto" else dtype
    from graft_core.toolkit.weights import read_header, VAE_PREFIXES

    path = ctx.resolve_model(vae)
    tensors, _ = read_header(path)
    prefix = next((p for p in VAE_PREFIXES if any(k.startswith(p) for k in tensors)), "")
    shapes = {k[len(prefix):]: tuple(t.shape) for k, t in tensors.items() if k.startswith(prefix)}
    try:
        found = V.detect(shapes)
    except ValueError as err:
        raise g.Unsupported(f"{vae.name or path.name}: {err}") from err
    if found is None:
        raise g.ModelLoadError(f"{vae.name or path.name}: not the ACE-Step 1.5 VAE (an Oobleck VAE, 64 channels, hop 1920, stereo)")
    found = dict(found)
    found.pop("label", None)
    found.pop("arch", None)
    desc = d.component(V.LOADER, "VAE", ref=vae, path=path, identity=d.file_identity(vae, path), dtype=dtype, arch=ARCH,
                       nbytes=_nbytes(path), standalone=True, vae=V.VAE_ID, options=found)
    desc = g.with_residency(desc, residency)
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(V.LOADER)(desc), bytes_hint=desc["bytes"], label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"vae": d.handle(desc)}


@g.node(
    id="LoadAceStepTextEncoder", version="1.1", title="Load ACE-Step text encoder", category=CAT,
    keywords=["qwen3 embedding", "ace step text encoder"],
    description="Load the Qwen3-Embedding-0.6B folder ACE-Step 1.5 encodes captions and lyrics with (weights and tokenizer.json).",
    inputs=[In("encoder", "ModelDir<text_encoder>", label="Text encoder", widget=g.w.model("text_encoder", ARCH)), _dtype_input(),
            g.residency_input()],
    outputs=[Out("clip", f"Clip<{ARCH}>", label="Text encoder")],
    device="cpu",
)
def load_text_encoder(ctx: g.Context, *, encoder: g.ModelDirRef, dtype: str, residency: str = "auto") -> dict:
    dtype = "bf16" if dtype == "auto" else dtype
    path = Path(ctx.resolve_model(encoder))
    desc = d.component(T.TE_LOADER, "text encoder", ref=encoder, path=path, identity=d.file_identity(encoder, path), dtype=dtype,
                       arch=ARCH, nbytes=_nbytes(path))
    desc = g.with_residency(desc, residency)
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(T.TE_LOADER)(desc), bytes_hint=desc["bytes"], label=desc["name"],
                   arch=ARCH, residency=residency)
    return {"clip": d.handle(desc)}


@g.node(
    id="LoadAceStepLM", version="1.1", title="Load ACE-Step language model", category=CAT, keywords=["ace step lm", "acestep-5Hz-lm", "planner"],
    description="Load an ACE-Step 5 Hz language model folder (0.6B, 1.7B or 4B; Qwen3 with the audio-code vocabulary).",
    inputs=[In("lm", "ModelDir<llm>", label="Language model", widget=g.w.model("llm", fam.LM_ARCH)), _dtype_input(),
            g.residency_input()],
    outputs=[Out("lm", f"Model<{fam.LM_ARCH}>", label="LM")],
    device="cpu",
)
def load_lm(ctx: g.Context, *, lm: g.ModelDirRef, dtype: str, residency: str = "auto") -> dict:
    dtype = "bf16" if dtype == "auto" else dtype
    path = Path(ctx.resolve_model(lm))
    desc = d.component(T.LM_LOADER, "5 Hz LM", ref=lm, path=path, identity=d.file_identity(lm, path), dtype=dtype, arch=fam.LM_ARCH,
                       nbytes=_nbytes(path))
    desc = g.with_residency(desc, residency)
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(T.LM_LOADER)(desc), bytes_hint=desc["bytes"], label=desc["name"],
                   arch=fam.LM_ARCH, residency=residency)
    return {"lm": d.handle(desc)}


def _metas_inputs():
    return [
        In("bpm", "Int", default=0, min=0, max=T.BPM_MAX, description="Beats per minute, 30 to 300; 0 leaves it to the model."),
        In("keyscale", "String", default="", description="Key and scale, e.g. \"A minor\" or \"F# major\"; empty leaves it to the model."),
        In("time_signature", "String", default="auto", choices=T.TIME_SIGNATURES, description="Beats per bar (2, 3, 4 or 6)."),
        In("language", "String", default="en", choices=T.LANGUAGES, description="Language of the lyrics (unknown for instrumentals)."),
    ]


def _bpm(v: int) -> int | None:
    if not v:
        return None
    if not T.BPM_MIN <= v <= T.BPM_MAX:
        raise g.UserError(f"bpm must be between {T.BPM_MIN} and {T.BPM_MAX} (or 0 for none), got {v}")
    return int(v)


@g.node(
    id="AceStepPlan", version="1.1", title="ACE-Step plan and audio codes", category=CAT,
    keywords=["ace step lm", "thinking", "audio codes", "chain of thought", "metas"],
    description="The 5 Hz language model plans the song (BPM, key, time signature, duration, language and a rewritten caption, "
                "for what is not set) and writes its 5 Hz audio codes (5 per second). Feed the codes and the plan into ACE-Step generate.",
    inputs=[
        In("lm", f"Model<{fam.LM_ARCH}>", label="LM"),
        In("caption", "String", default="", widget=g.w.structured_caption()),
        In("lyrics", "String", default="", widget=g.w.lyrics(max_chars=T.MAX_LYRIC_CHARS)),
        *_metas_inputs(),
        In("duration", "Float", default=0.0, min=0.0, max=float(T.DURATION_MAX), description="Seconds (10 to 600); 0 leaves it to the model."),
        In("write_codes", "Bool", default=True, description="Off: only the plan (no audio codes)."),
        In("rewrite_caption", "Bool", default=True, description="Use the model's caption instead of yours."),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("temperature", "Float", default=0.85, min=0.0, max=2.0, advanced=True),
        In("cfg", "Float", default=2.0, min=1.0, max=10.0, advanced=True, description="Guidance of the codes phase (1 = off)."),
        In("top_k", "Int", default=0, min=0, max=1000, advanced=True, description="0 = off."),
        In("top_p", "Float", default=0.9, min=0.0, max=1.0, advanced=True, description="1 = off."),
        In("negative_prompt", "String", default="NO USER INPUT", advanced=True, description="The codes phase's unconditional prompt.", was=["negative"]),
    ],
    outputs=[Out("caption", "String"), Out("lyrics", "String"), Out("bpm", "Int"), Out("keyscale", "String"),
             Out("time_signature", "String"), Out("language", "String"), Out("duration", "Float"), Out("codes", "String"),
             Out("plan", "String")],
    device="gpu", models=["lm"],
)
def ace_step_plan(ctx: g.Context, *, lm, caption, lyrics, bpm, keyscale, time_signature, language, duration, write_codes, rewrite_caption,
                  seed, temperature, cfg, top_k, top_p, negative_prompt) -> dict:
    unread_settings(ctx, lm)
    user = {"bpm": _bpm(bpm), "keyscale": keyscale.strip() or None,
            "timesignature": None if time_signature in ("auto", "") else time_signature,
            "duration": int(duration) if duration else None, "language": language if language and language != "unknown" else None}
    if user["duration"] is not None and not T.DURATION_MIN <= user["duration"] <= T.DURATION_MAX:
        raise g.UserError(f"duration must be between {T.DURATION_MIN} and {T.DURATION_MAX} seconds (or 0), got {duration}")
    entry = ctx.models.materialize(lm)
    with ctx.models.use(entry):
        planner = entry.module
        meta: dict = {}
        if not all(user[k] is not None for k in ("bpm", "keyscale", "timesignature", "duration")):
            ctx.progress(0, 2, activity="plan", message="planning the song")
            toks = T.generate(planner, T.plan_prompt(caption, lyrics), max_tokens=512, temperature=temperature, top_k=top_k,
                              top_p=top_p, seed=seed, stop=(planner.think_end, planner.im_end, planner.eos), check=ctx.check_cancelled)
            meta = T.parse_plan(planner.tokenizer.decode(toks, skip_special_tokens=False))
            ctx.log.info("plan: %s", {k: v for k, v in meta.items() if k != "caption"})
        meta.update({k: v for k, v in user.items() if v is not None})
        if not rewrite_caption or not meta.get("caption"):
            meta["caption"] = caption
        dur = float(meta.get("duration") or 30)
        dur = min(max(dur, T.DURATION_MIN), T.DURATION_MAX)
        meta["duration"] = int(dur)
        cot = T.cot_text(meta)
        codes = ""
        if write_codes:
            n = int(round(dur * T.CODES_PER_SECOND))
            prompt = T.plan_prompt(caption, lyrics) + cot + "\n\n"
            neg = T.chat(negative_prompt.strip() or "NO USER INPUT") + "<think>\n\n</think>\n\n"
            toks = T.generate(planner, prompt, max_tokens=n, temperature=temperature, top_k=top_k, top_p=top_p, seed=int(seed) + 1,
                              cfg=float(cfg), negative=neg, codes_only=True, exact=n, check=ctx.check_cancelled,
                              progress=lambda i, t: ctx.progress(i, t, activity="codes"))
            codes = T.codes_to_string([t - planner.code0 for t in toks])
    bpm_out = meta.get("bpm") if isinstance(meta.get("bpm"), int) else 0
    ts = str(meta.get("timesignature") or "auto").split("/")[0]
    lang = str(meta.get("language") or language or "unknown")
    return {"caption": str(meta.get("caption") or caption), "lyrics": lyrics, "bpm": int(bpm_out or 0),
            "keyscale": str(meta.get("keyscale") or keyscale), "time_signature": ts if ts in T.TIME_SIGNATURES else "auto",
            "language": lang if lang in T.LANGUAGES else "unknown", "duration": float(dur), "codes": codes, "plan": cot}


def _wave(audio: g.AudioValue | None) -> torch.Tensor | None:
    """First clip as stereo [2, S] at 48 kHz in -1..1."""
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


def _silence(model, vae_entry, vae_desc, frames: int) -> torch.Tensor:
    """The model's silence latent `[1, L, 64]`, or (no silence_latent.pt) the VAE posterior mean of digital silence."""
    if model.silence is not None:
        return model.silence
    n = max(frames, P.REF_FRAMES)
    z = V.encode_mean(vae_entry.module, torch.zeros(1, 2, n * V.HOP), sample=False)
    return z.transpose(1, 2).float().cpu()


@g.node(
    id="AceStepGenerate", version="1.1", title="ACE-Step generate", category=CAT,
    keywords=["ace step", "text to music", "song", "cover", "repaint", "remix", "lego", "extract", "stems", "complete", "music generation"],
    description="Generate music with ACE-Step 1.5. text2music from caption and lyrics (with the LM's audio codes when wired); cover "
                "re-sings the source's structure (strength: how long the source steers); repaint regenerates start..end of the source; "
                "lego writes one track over the source, extract pulls one track out, complete adds tracks (base / sft models). "
                "A reference audio sets the timbre.",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[
        In("model", "Model<A>"),
        In("clip", "Clip<A>", label="Text encoder"),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("task", "String", default="text2music", choices=T.TASKS),
        In("caption", "String", default="", widget=g.w.structured_caption()),
        In("lyrics", "String", default="", widget=g.w.lyrics(max_chars=T.MAX_LYRIC_CHARS),
           description="Section tags ([Verse], [Chorus]) on their own lines; [Instrumental] or empty for none."),
        *_metas_inputs(),
        In("duration", "Float", default=30.0, min=float(T.DURATION_MIN), max=float(T.DURATION_MAX),
           description="Seconds, for text2music (a source sets the length otherwise)."),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("steps", "Int", default=8, min=1, max=200, widget=g.w.slider(),
           description="8 for turbo (at most 20), 32 for base, 50 for sft."),
        In("shift", "Float", default=3.0, min=1.0, max=5.0, description="Flow time shift (3 as upstream)."),
        In("cfg", "Float", default=7.0, min=1.0, max=15.0, description="base / sft only (turbo is CFG-distilled).", was=["guidance"]),
        In("src_audio", AUDIO, optional=True, label="Source audio", description="cover, repaint, lego, extract and complete."),
        In("reference_audio", AUDIO, optional=True, description="Timbre reference (30 s are taken from its front, middle and back)."),
        In("codes", "String", default="", description="5 Hz audio codes (<|audio_code_N|> tokens) from ACE-Step plan or Audio to codes; "
                                                     "with codes, text2music becomes a cover of them."),
        In("track", "String", default="vocals", choices=T.TRACK_NAMES, description="lego and extract: the track."),
        In("complete_tracks", "String", default="", description="complete: track names to add, comma separated (e.g. drums, bass)."),
        In("cover_strength", "Float", default=1.0, min=0.0, max=1.0, description="cover: the share of steps that follow the source."),
        In("cover_noise", "Float", default=0.0, min=0.0, max=1.0, advanced=True,
           description="cover: start from the noised source instead of pure noise (0 = pure noise)."),
        In("repaint_start", "Float", default=0.0, min=-600.0, max=600.0, description="Seconds; below 0 extends the start."),
        In("repaint_end", "Float", default=-1.0, min=-1.0, max=1200.0, description="Seconds; -1 = end of the source, past it extends."),
        In("repaint_mode", "String", default="balanced", choices=["balanced", "conservative", "aggressive"], advanced=True),
        In("repaint_strength", "Float", default=0.5, min=0.0, max=1.0, advanced=True, description="balanced mode: 0 keeps most of the source."),
        In("chunk_mask_mode", "String", default="auto", choices=["auto", "explicit"], advanced=True,
           description="Kept for upstream parity: lego-trained sft models read it from the caption; other models ignore it."),
        In("guidance_mode", "String", default="apg", choices=["apg", "adg", "cfg"], advanced=True),
        In("cfg_start", "Float", default=0.0, min=0.0, max=1.0, advanced=True),
        In("cfg_end", "Float", default=1.0, min=0.0, max=1.0, advanced=True),
        In("method", "String", default="ode", choices=["ode", "sde"], advanced=True),
        In("sampler", "String", default="euler", choices=["euler", "heun"], advanced=True),
        In("dcw", "String", default="auto", choices=["auto", "on", "off"], advanced=True,
           description="Wavelet differential correction (auto: on for turbo, as upstream)."),
        In("noise", "String", default="graft", choices=["graft", "upstream"], advanced=True,
           description="graft: CPU noise (same on any GPU). upstream: the noise ACE-Step's own pipeline draws for the seed."),
        In("batch", "Int", default=1, min=1, max=8, advanced=True),
    ],
    outputs=[Out("audio", AUDIO), Out("latent", "Latent<A>")],
    view=g.views.audio_range("audio", "repaint_start", "repaint_end"),
    device="gpu", models=["model", "clip", "vae"],
)
def ace_step_generate(ctx: g.Context, *, model, clip, vae, task, caption, lyrics, bpm, keyscale, time_signature, language, duration,
                      seed, steps, shift, cfg, src_audio=None, reference_audio=None, codes="", track="vocals", complete_tracks="",
                      cover_strength=1.0, cover_noise=0.0, repaint_start=0.0, repaint_end=-1.0, repaint_mode="balanced",
                      repaint_strength=0.5, chunk_mask_mode="auto", guidance_mode="apg", cfg_start=0.0, cfg_end=1.0, method="ode",
                      sampler="euler", dcw="auto", noise="graft", batch=1) -> dict:
    from graft_core.toolkit.family import vae_for

    unread_settings(ctx, model)
    code_ids = T.parse_codes(codes)
    if codes.strip() and not code_ids:
        raise g.UserError("codes holds no <|audio_code_N|> tokens")
    if task == "text2music" and code_ids:
        task = "cover"
    if task not in T.TASKS:
        raise g.UserError(f"unknown task {task!r}")
    src = _wave(src_audio)
    if task != "text2music" and src is None and not code_ids:
        raise g.UserError(f"task {task} needs a source audio")
    if task == "text2music":
        cover_strength, cover_noise = 1.0, 0.0
    variant = model.descriptor.get("variant", "turbo")
    turbo = variant == "turbo"
    if turbo and task in T.BASE_ONLY:
        ctx.log.warning("%s is trained into the base and sft models; the turbo model may ignore it", task)
    req = P.Request(
        task=task, caption=caption, lyrics=lyrics, language=language, bpm=_bpm(bpm), keyscale=keyscale,
        time_signature="" if time_signature == "auto" else time_signature, duration=float(duration), track=track,
        complete_tracks=[t.strip() for t in complete_tracks.split(",") if t.strip()], src=src, ref=_wave(reference_audio),
        codes=code_ids or None, repaint_start=float(repaint_start), repaint_end=None if repaint_end < 0 else float(repaint_end),
        repaint_mode=repaint_mode, repaint_strength=float(repaint_strength), chunk_mask_mode=chunk_mask_mode,
        cover_strength=float(cover_strength), cover_noise=float(cover_noise), steps=int(steps), shift=float(shift),
        guidance=1.0 if turbo else float(cfg), guidance_mode=guidance_mode, cfg_start=float(cfg_start), cfg_end=float(cfg_end),
        method=method, sampler=sampler, dcw=None if dcw == "auto" else dcw == "on", seed=int(seed), batch=int(batch))
    if turbo and steps > 20:
        ctx.log.warning("turbo samples at most 20 steps; using 20")
    m_entry, t_entry, v_entry = ctx.models.materialize(model), ctx.models.materialize(clip), ctx.models.materialize(vae)
    venc = vae_for(vae.descriptor)

    with ctx.models.use(v_entry):
        frames = int((src.shape[-1] if src is not None else req.duration * V.SAMPLE_RATE) // V.HOP) + 1
        silence = _silence(m_entry.module, v_entry, vae.descriptor, frames)

        def encode(wave):
            return venc.encode(v_entry.module, wave[None], check=ctx.check_cancelled)[0].transpose(0, 1).float().cpu()

        refer = encode(P.reference_clip(req.ref, req.seed))[None] if req.ref is not None else silence[:, : P.REF_FRAMES]
        refer = refer.repeat(req.batch, 1, 1)
        order = torch.arange(req.batch)

        hints_fn = None
        if code_ids:
            def hints_fn(ids):
                with ctx.models.use(m_entry):
                    net = m_entry.module.net
                    dev = net.null_condition_emb.device
                    return net.hints_from_codes(torch.tensor(ids, device=dev)[None])[0].float().cpu()

        prep = P.prepare(req, encode=encode, silence=silence, hints_from_codes=hints_fn)
    with ctx.models.use(t_entry):
        cond = P.encode_text(t_entry.module, prep, req.batch, cover_strength=req.cover_strength)
    shape = (req.batch, prep.src_latents.shape[1], prep.src_latents.shape[2])
    with ctx.models.use(m_entry):
        net = m_entry.module.net
        dev, dt = net.null_condition_emb.device, net.null_condition_emb.dtype
        if noise == "upstream":
            gens = [torch.Generator(device=dev).manual_seed(int(req.seed) + i) for i in range(req.batch)]
            z = torch.cat([torch.randn((1,) + shape[1:], generator=gn, device=dev, dtype=dt) for gn in gens])
        else:
            z = ctx.noise(int(req.seed), shape)
        ctx.log.info("ACE-Step %s %s: %d latent frames (%.1f s), %d steps", variant, task, shape[1], shape[1] / P.FPS, req.steps)
        lat = P.sample(net, cond, prep, refer, order, silence, req, turbo=turbo, noise=z, check=ctx.check_cancelled,
                       progress=lambda i, t: ctx.progress(i, t))
    lat = lat.float().cpu()
    with ctx.models.use(v_entry):
        wave = venc.decode(v_entry.module, lat.transpose(1, 2), check=ctx.check_cancelled).float().cpu()
    wave = wave[..., : prep.target_samples]
    peak = wave.abs().amax(dim=(1, 2), keepdim=True)
    if bool((peak > 1.0).any()):
        wave = wave / peak.clamp(min=1.0)
    if prep.src_wave is not None and prep.repaint_seconds is not None:
        _, _, xfade = P.repaint_config(req.repaint_mode, req.repaint_strength)
        wave = torch.stack([P.splice(w, prep.src_wave, prep.repaint_seconds, xfade) for w in wave])
    latent = g.LatentValue(samples=lat.transpose(1, 2).contiguous(), arch=ARCH, sample_rate=V.SAMPLE_RATE)
    return {"audio": g.AudioValue(waveform=wave.clamp(-1.0, 1.0).contiguous(), sample_rate=V.SAMPLE_RATE), "latent": latent}


@g.node(
    id="AceStepAudioToCodes", version="1.0", title="ACE-Step audio to codes", category=CAT, keywords=["audio codes", "5 hz codes", "tokenize"],
    description="The 5 Hz audio codes of a clip (VAE latents through the DiT's FSQ tokenizer), for covers driven by codes or editing them.",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[In("model", "Model<A>"), In("vae", "Vae<A>", label="VAE", requires=["encoder"]), In("audio", AUDIO)],
    outputs=[Out("codes", "String")],
    device="gpu", models=["model", "vae"],
)
def audio_to_codes(ctx: g.Context, *, model, vae, audio) -> dict:
    from graft_core.toolkit.family import vae_for

    wave = _wave(audio)
    m_entry, v_entry = ctx.models.materialize(model), ctx.models.materialize(vae)
    with ctx.models.use(v_entry):
        lat = vae_for(vae.descriptor).encode(v_entry.module, wave[None], check=ctx.check_cancelled).transpose(1, 2).float().cpu()
        silence = _silence(m_entry.module, v_entry, vae.descriptor, lat.shape[1])
    with ctx.models.use(m_entry):
        net = m_entry.module.net
        dev, dt = net.null_condition_emb.device, net.null_condition_emb.dtype
        _, idx = net.tokenize(lat.to(dev, dt), silence.to(dev, dt))
    return {"codes": T.codes_to_string(idx.flatten().tolist())}
