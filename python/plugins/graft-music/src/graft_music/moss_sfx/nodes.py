"""MOSS-SoundEffect v2.0 nodes: the loaders (DiT, DAC VAE, Qwen3-1.7B text encoder), Text encode (MOSS-SoundEffect) and Empty
MOSS-SoundEffect latent. Sampling is the shared Sampler's, decoding the shared VAE decode audio, cutting to the asked length
the shared Trim audio (the Empty latent node's `seconds` goes to its `end`)."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.toolkit import descriptors as d
from graft_core.toolkit.text import inspect_encoder, load_text_encoder as load_encoder
from graft_music.moss_sfx import family, loaders, text

ARCH = family.ARCH
CAT = "music/moss-sfx"
DTYPES = ["auto", "bf16", "fp16", "fp32"]


@g.node(
    id="LoadMossSfxModel", version="1.0", title="Load MOSS-SoundEffect model", category=CAT,
    keywords=["moss sound effect", "moss sfx", "sound effects", "text to audio", "audio dit", "load diffusion model", "UNETLoader"],
    description="Load the MOSS-SoundEffect v2.0 audio DiT (1.4B, one safetensors file, fp32 in the release; bf16 on the card). "
                "Wire it to the Sampler with Text encode (MOSS-SoundEffect) prompts and an Empty MOSS-SoundEffect latent.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ARCH)),
            In("dtype", "String", default="auto", choices=DTYPES, advanced=True, description="auto: bf16."), g.residency_input()],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
)
def load_moss_sfx_model(ctx: g.Context, *, file: g.ModelFileRef, dtype: str, residency: str = "auto") -> dict:
    path = ctx.resolve_model(file)
    cfg, _ = loaders.dit_config(path)
    dtype = "bf16" if dtype == "auto" else dtype
    desc = d.component(loaders.DIT_LOADER, "DiT", ref=file, path=path, identity=d.file_identity(file, path), dtype=dtype, arch=ARCH,
                       nbytes=path.stat().st_size, family=ARCH)
    desc = g.with_residency(desc, residency)
    ctx.log.info("MOSS-SoundEffect DiT: %d blocks, width %d, %d heads, %d latent channels", cfg["layers"], cfg["dim"], cfg["heads"], cfg["in_dim"])
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.DIT_LOADER)(desc), bytes_hint=desc["bytes"], label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": d.handle(desc)}


@g.node(
    id="LoadMossSfxVAE", version="1.0", title="Load MOSS-SoundEffect VAE", category=CAT, keywords=["dac", "moss vae", "sound effect decoder"],
    description="Load the DAC decoder of MOSS-SoundEffect (the release's vae_128d_48k.pth: 128 latent channels to 48 kHz mono). "
                "The file is a pickle and is read weights-only: one that holds anything but tensors and plain numbers is refused.",
    inputs=[In("vae", "ModelFile<vae>", label="VAE", widget=g.w.model("vae", ARCH)), g.residency_input()],
    outputs=[Out("vae", f"Vae<{ARCH}>", label="VAE")],
    device="cpu",
)
def load_moss_sfx_vae(ctx: g.Context, *, vae: g.ModelFileRef, residency: str = "auto") -> dict:
    path = ctx.resolve_model(vae)
    state, kwargs = loaders.read_vae(path, vae.name or path.name)
    try:
        from graft_music.moss_sfx import dac

        cfg = dac.config_from_state({k: v for k, v in state.items() if k.startswith(("decoder.", "post_quant_conv."))}, kwargs)
    except (KeyError, ValueError) as err:
        raise g.ModelLoadError(f"{vae.name or path.name}: not the MOSS-SoundEffect DAC decoder ({err})") from err
    if cfg["latent"] != family.CHANNELS or cfg["sample_rate"] != family.SAMPLE_RATE:
        raise g.ModelLoadError(f"{vae.name or path.name}: a DAC with {cfg['latent']} latent channels at {cfg['sample_rate']} Hz; "
                               f"MOSS-SoundEffect needs {family.CHANNELS} at {family.SAMPLE_RATE}")
    nbytes = 4 * sum(v.numel() for k, v in state.items() if k.startswith(("decoder.", "post_quant_conv.")))  # what the decoder holds in float32
    del state
    desc = d.component(loaders.VAE_LOADER, "VAE", ref=vae, path=path, identity=d.file_identity(vae, path), dtype="fp32", arch=ARCH,
                       nbytes=nbytes, standalone=True, vae=family.VAE_ID,
                       options={"latent_channels": family.CHANNELS, "can_encode": False, "sample_rate": family.SAMPLE_RATE, "audio_channels": 1})
    desc = g.with_residency(desc, residency)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.VAE_LOADER)(desc), bytes_hint=desc["bytes"], label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"vae": d.handle(desc)}


@g.node(
    id="LoadMossSfxTextEncoder", version="1.0", title="Load MOSS-SoundEffect text encoder", category=CAT,
    keywords=["qwen3 1.7b", "moss text encoder", "load clip"],
    description="Load the Qwen3-1.7B text encoder of MOSS-SoundEffect (the first of the release's two safetensors files holds every tensor "
                "the encoder uses; lm_head is never loaded).",
    inputs=[In("file", "ModelFile<text_encoder>", widget=g.w.model("text_encoder", text.SUBTYPE)),
            In("weight_dtype", "String", default="auto", choices=["auto", "bf16", "fp8_e4m3fn"], advanced=True,
               description="Storage of the linear weights (auto: as the file). Compute is bf16."),
            In("device", "String", default="auto", choices=["auto", "gpu", "stream", "cpu"], advanced=True,
               description="auto: the accelerator when it fits the free memory, else the CPU; stream: layer by layer; cpu: never on the card."),
            g.residency_input()],
    outputs=[Out("clip", f"Clip<{ARCH}>", label="Text encoder")],
    device="cpu",
    cache="memory",
)
def load_moss_sfx_text_encoder(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, device: str, residency: str = "auto") -> dict:
    path = ctx.resolve_model(file)
    try:
        info = inspect_encoder(path)
    except ValueError as err:
        raise g.UserError(f"{file.name or path.name}: MOSS-SoundEffect needs the Qwen3-1.7B text encoder ({err})") from err
    if info.family != "qwen3":
        raise g.UserError(f"{file.name or path.name} is a {info.family} text encoder; MOSS-SoundEffect needs Qwen3-1.7B")
    if info.hidden != text.WIDTH:
        ctx.log.warning("%s is %d wide, Qwen3-1.7B is %d: the DiT of the release cannot read it", file.name or path.name, info.hidden, text.WIDTH)
    return {"clip": load_encoder(ctx, file, arch=ARCH, slot=text.SLOT, weight_dtype=weight_dtype, device=device, residency=residency,
                                 expect=("qwen3",))}


@g.node(
    id="TextEncodeMossSfx", version="1.0", title="Text encode (MOSS-SoundEffect)", category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "prompt", "negative prompt", "sound effect prompt"],
    description="Encode a sound description (English or Chinese) for MOSS-SoundEffect: Qwen3-1.7B's last hidden state, at most 512 tokens, the "
                "padding rows zeroed. seconds above 0 appends `duration: X.Xs` as the model was trained (wire it from Empty MOSS-SoundEffect "
                "latent); 0 leaves the text as written (the negative prompt). An empty text is the unconditional prompt.",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[In("clip", "Clip<A>", label="Text encoder"), In("text", "String", default="", multiline=True, widget=g.w.prompt()),
            In("seconds", "Float", default=0.0, min=0.0, max=family.MAX_SECONDS, step=0.1,
               description="The clip's length, written into the prompt; 0: none (negative prompts).")],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
def text_encode_moss_sfx(ctx: g.Context, *, clip: g.ModelHandle, text: str, seconds: float) -> dict:
    from graft_music.moss_sfx import text as T

    if clip.arch != ARCH:
        raise g.UserError(f"Text encode (MOSS-SoundEffect) takes the Qwen3-1.7B encoder of MOSS-SoundEffect, got {clip.arch}")
    states = T.encode(ctx, clip, text, float(seconds))
    return {"conditioning": g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=states)])}


@g.node(
    id="EmptyMossSfxLatent", version="1.0", title="Empty MOSS-SoundEffect latent", category=CAT, keywords=["blank audio latent", "sound effect length"],
    description="A zero audio latent for MOSS-SoundEffect. The model always works on 30 s of sound: the latent is that long whatever `seconds` is. "
                "Wire `seconds` to Text encode (MOSS-SoundEffect) and to the end of Trim audio, which cuts the decoded sound to the asked length.",
    inputs=[In("seconds", "Float", default=10.0, min=0.1, max=family.MAX_SECONDS, step=0.1, description="Length of the sound, 0.1 to 30 s."),
            In("batch", "Int", default=1, min=1, max=8, advanced=True)],
    outputs=[Out("latent", f"Latent<{ARCH}>"), Out("seconds", "Float")],
    device="cpu",
)
def empty_moss_sfx_latent(ctx: g.Context, *, seconds: float, batch: int) -> dict:
    latent, seconds = family.empty_latent(seconds, batch)
    return {"latent": latent, "seconds": seconds}
