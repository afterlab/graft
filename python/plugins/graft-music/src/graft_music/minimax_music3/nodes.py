"""MiniMax Music 3 nodes: load, generate (the language models' frames), synthesize (flow matching to latents), decode.

The stages are separate nodes so each is cached on its own: change the flow steps or guidance without generating the
frames again. Defaults are the reference recipe (codes: guidance 1.5, top-k 50; flow: 30 Euler steps, guidance 1.7).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit import descriptors as d
from graft_core.toolkit.sampling import unread_settings
from graft_music.minimax_music3 import family, loader, pipeline
from graft_music.minimax_music3 import protocol as p
from graft_music.minimax_music3 import vocoder as voc

FRAMES_KIND = "graft.music.minimax_music3_frames"
LM = "Clip<minimax_music3>"
DIT = "Model<minimax_music3>"
VAE = "Vae<minimax_music3>"
FRAMES = f"Opaque<{FRAMES_KIND}>"
LATENT = "Latent<minimax_music3>"
CATEGORY = "music/minimax-music3"


@g.opaque(FRAMES_KIND)
@dataclass
class MusicFrames:
    """The language models' per-frame hidden states (25 per second) and codes, with the random stream after them."""

    hidden: torch.Tensor  # [F, codebooks * hidden]
    codes: torch.Tensor  # [F, codebooks]
    ended: bool
    rng: torch.Tensor  # the CPU generator's state after the last frame

    def to_bundle(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return {"hidden": self.hidden, "codes": self.codes, "rng": self.rng}, {"ended": self.ended}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> MusicFrames:
        return cls(tensors["hidden"], tensors["codes"], bool(meta.get("ended", False)), tensors["rng"])

    @property
    def seconds(self) -> float:
        return self.hidden.shape[0] / p.FRAME_RATE


def _dtype(choice: str) -> str:
    return ("bf16" if torch.cuda.is_available() else "fp32") if choice == "auto" else choice


def _register(ctx: g.Context, desc: dict, loader_id: str, residency: str) -> dict:
    desc = g.with_residency(desc, residency)
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(loader_id)(desc), bytes_hint=desc["bytes"], label=desc["name"],
                   arch=family.ARCH, residency=residency)
    return desc


@g.node(
    id="LoadMiniMaxMusic3", version="1.0", title="Load MiniMax Music 3", category=CATEGORY,
    keywords=["minimax", "music 3", "song", "music generation", "lyrics to song", "load diffusion model", "UNETLoader"],
    description="Load the MiniMax Music 3 text encoder (global + local language models and the tokenizer), its DiT (flow "
                "transformer + condition encoder) and its Flow-VAE decoder. bf16, fp16, fp32 and int8 files load as they are.",
    inputs=[
        In("text_encoder", "ModelFile<text_encoder>", label="text encoder", widget=g.w.model("text_encoder", family.ARCH),
           description="The MiniMax Music 3 text encoder file (full or pruned; bf16 or int8)."),
        In("dit", "ModelFile<diffusion_model>", label="DiT", widget=g.w.model("diffusion_model", family.ARCH),
           description="The MiniMax Music 3 DiT file (fp32, fp16 or int8)."),
        In("vae", "ModelFile<vae>", label="VAE", widget=g.w.model("vae", family.ARCH), description="The MiniMax Music 3 Flow-VAE decoder file (dav)."),
        In("dtype", "String", default="auto", choices=["auto", "bf16", "fp16", "fp32"], advanced=True,
           description="Compute precision of the language models and the DiT; auto: bf16 on a GPU, fp32 on the CPU. The VAE runs in fp32."),
        g.residency_input(),
    ],
    outputs=[Out("text_encoder", LM, label="text encoder"), Out("dit", DIT, label="DiT"), Out("vae", VAE, label="VAE", caps_from="vae")],
    device="cpu",
)
def load_minimax_music3(ctx: g.Context, *, text_encoder: g.ModelFileRef, dit: g.ModelFileRef, vae: g.ModelFileRef, dtype: str = "auto",
                        residency: str = "auto") -> dict:
    dt = _dtype(dtype)
    lm_path, dit_path, vae_path = ctx.resolve_model(text_encoder), ctx.resolve_model(dit), ctx.resolve_model(vae)
    cfg = loader.lm_config(lm_path)
    ldesc = d.component(loader.LM_LOADER, "language models", ref=text_encoder, path=lm_path,
                        identity=d.file_identity(text_encoder, lm_path), dtype=dt, arch=family.ARCH, nbytes=lm_path.stat().st_size,
                        options={"config": {"layers": cfg.layers, "kv_heads": cfg.kv_heads, "head_dim": cfg.head_dim, "hidden": cfg.hidden, "codebooks": cfg.codebooks}})
    ldesc = _register(ctx, ldesc, loader.LM_LOADER, residency)
    dcfg = loader.dit_config(dit_path)
    ddesc = d.component(loader.DIT_LOADER, "DiT", ref=dit, path=dit_path, identity=d.file_identity(dit, dit_path), dtype=dt,
                        arch=family.ARCH, nbytes=dit_path.stat().st_size,
                        options={"config": {"layers": dcfg.layers, "cond_layers": dcfg.cond_layers, "cond_hidden": dcfg.cond_hidden}})
    ddesc = _register(ctx, ddesc, loader.DIT_LOADER, residency)
    if dcfg.cond_layers != cfg.codebooks or dcfg.cond_hidden != cfg.hidden:
        raise g.UserError(f"the DiT conditions on {dcfg.cond_layers} x {dcfg.cond_hidden} hidden states, the text encoder makes "
                          f"{cfg.codebooks} x {cfg.hidden}: they are not one MiniMax Music 3 set")
    shapes = loader.header_shapes(vae_path)
    found = voc.detect(shapes)
    if found is None:
        raise g.UserError(f"{vae.name or vae_path.name} is not a MiniMax Music 3 Flow-VAE decoder")
    found = {k: v for k, v in found.items() if k not in ("arch", "label")}
    vdesc = d.component(voc.LOADER, "VAE", ref=vae, path=vae_path, identity=d.file_identity(vae, vae_path), dtype="fp32", arch=family.ARCH,
                        nbytes=4 * sum(math.prod(s) for s in shapes.values()), standalone=True, vae=voc.VAE_ID, options=found)
    vdesc = _register(ctx, vdesc, voc.LOADER, residency)
    ctx.log.info("MiniMax Music 3: LM %d layers (hidden %d, %d codebooks), DiT %d layers, %s", cfg.layers, cfg.hidden, cfg.codebooks,
                 dcfg.layers, dt)
    return {"text_encoder": d.handle(ldesc), "dit": d.handle(ddesc), "vae": d.handle(vdesc)}


@g.node(
    id="MiniMaxMusic3Generate", version="1.0", title="MiniMax Music 3 generate", category=CATEGORY,
    keywords=["minimax", "music 3", "song", "lyrics", "caption"],
    description="Generate a song's frames (25 per second) from a music description and lyrics: the global language model writes "
                "one semantic code per frame, the local one the seven residual codes; the song ends where the model ends it or "
                "at max seconds.",
    inputs=[
        In("text_encoder", LM, label="text encoder"),
        In("caption", "String", default="", multiline=True, widget=g.w.structured_caption(),
           description="The music description: genre, BPM, key, mood, vocals, instruments, arrangement (a structured caption: "
                       "global metadata, vocal details, arrangement)."),
        In("lyrics", "String", default="", multiline=True, widget=g.w.lyrics(max_tokens=p.MAX_PROMPT_TOKENS),
           description="Lyrics with section tags such as [Verse] and [Chorus], each tag on its own line (text after a tag on "
                       "its line is dropped). [Instrumental] sections are sung by nobody."),
        In("max_seconds", "Float", default=60.0, min=1.0, max=p.MAX_FRAMES / p.FRAME_RATE,
           description="Longest song, in seconds (up to 6 minutes); the model may end it earlier."),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("cfg", "Float", default=p.AR_CFG, min=0.0, max=10.0, advanced=True, label="CFG",
           description="Classifier-free guidance of the codes against the prompt with its words blanked (1.5 upstream)."),
        In("top_k", "Int", default=p.AR_TOP_K, min=1, max=1024, advanced=True),
    ],
    outputs=[Out("frames", FRAMES), Out("seconds", "Float")],
    device="gpu", models=["text_encoder"],
)
def minimax_music3_generate(ctx: g.Context, *, text_encoder, caption: str, lyrics: str, max_seconds: float, seed: int, cfg: float,
                            top_k: int) -> dict:
    if not caption.strip():
        raise g.UserError("give the song a music description (caption)")
    if not lyrics.strip():
        raise g.UserError("give the song lyrics (use [Instrumental] sections for parts without words)")
    tok = loader.tokenizer(text_encoder.descriptor["path"])
    ids = tok.encode(p.prompt_text(caption, lyrics))
    if len(ids) > p.MAX_PROMPT_TOKENS:
        raise g.UserError(f"the prompt has {len(ids)} tokens; MiniMax Music 3 takes at most {p.MAX_PROMPT_TOKENS}")
    max_frames = min(int(float(max_seconds) * p.FRAME_RATE), p.MAX_FRAMES)
    if max_frames < 1:
        raise g.UserError("max_seconds is shorter than one frame (40 ms)")
    gen = torch.Generator("cpu").manual_seed(int(seed))
    c = text_encoder.descriptor.get("config") or {}
    item = 4 if text_encoder.descriptor["dtype"] == "fp32" else 2
    work = 2 * int(c.get("layers", 36)) * 2 * int(c.get("kv_heads", 8)) * int(c.get("head_dim", 128)) * item * (len(ids) + max_frames + 1)
    entry = ctx.models.materialize(text_encoder)
    with ctx.models.use(entry, workspace=work + (1 << 30)):
        try:
            hidden, codes, ended = pipeline.generate(entry.module, p.prompt_pair(ids), max_frames, generator=gen, cfg=float(cfg),
                                                     top_k=int(top_k), check=ctx.check_cancelled,
                                                     progress=lambda i, n: ctx.progress(i, n, activity="generate"))
        except ValueError as err:
            raise g.UserError(str(err)) from None
    frames = MusicFrames(hidden.cpu(), codes.cpu(), ended, gen.get_state())
    ctx.log.info("MiniMax Music 3: %d prompt tokens, %d frames (%.1f s)%s", len(ids), hidden.shape[0], frames.seconds,
                 "" if ended else ", cut at max_seconds")
    return {"frames": frames, "seconds": frames.seconds}


@g.node(
    id="MiniMaxMusic3Synthesize", version="1.0", title="MiniMax Music 3 synthesize", category=CATEGORY,
    keywords=["minimax", "music 3", "flow matching", "latent"],
    description="Turn the frames into Flow-VAE latents by flow matching, in 8 s windows blended into each other; decode them "
                "with MiniMax Music 3 decode or VAE decode audio.",
    inputs=[
        In("dit", DIT, label="DiT"), In("frames", FRAMES),
        In("steps", "Int", default=p.FLOW_STEPS, min=1, max=200, description="Euler steps per window (30 upstream)."),
        In("cfg", "Float", default=p.FLOW_CFG, min=0.0, max=10.0, label="CFG",
           description="Classifier-free guidance against an empty condition (1.7 upstream)."),
        In("seed", "Int", default=-1, min=-1, max=2**63 - 1, advanced=True,
           description="-1: continue the generate node's random stream (one seed for the whole song, as upstream); else a seed "
                       "for the noise alone."),
    ],
    outputs=[Out("latent", LATENT)],
    device="gpu", models=["dit"],
)
def minimax_music3_synthesize(ctx: g.Context, *, dit, frames: MusicFrames, steps: int, cfg: float, seed: int = -1) -> dict:
    unread_settings(ctx, dit)
    gen = torch.Generator("cpu")
    if int(seed) < 0:
        gen.set_state(frames.rng)
    else:
        gen.manual_seed(int(seed))
    entry = ctx.models.materialize(dit)
    with ctx.models.use(entry, workspace=2 << 30):
        lat = pipeline.synthesize(entry.module, frames.hidden, steps=int(steps), cfg=float(cfg), generator=gen, check=ctx.check_cancelled,
                                  progress=lambda i, n: ctx.progress(i, n))
    return {"latent": g.LatentValue(samples=lat.float().cpu().contiguous(), arch=family.ARCH, sample_rate=p.SAMPLE_RATE)}


@g.node(
    id="MiniMaxMusic3Decode", version="1.0", title="MiniMax Music 3 decode", category=CATEGORY,
    keywords=["minimax", "music 3", "vae decode", "latent to audio"],
    description="Decode MiniMax Music 3 latents to 44.1 kHz stereo audio with the Flow-VAE decoder (in exact tiles, so long songs fit).",
    inputs=[In("vae", VAE, label="VAE"), In("latent", LATENT)],
    outputs=[Out("audio", "Audio")],
    device="gpu", models=["vae"],
)
def minimax_music3_decode(ctx: g.Context, *, vae, latent) -> dict:
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry, workspace=1 << 30):
        wave = voc.decode(entry.module, latent.samples, check=ctx.check_cancelled)
    return {"audio": g.AudioValue(waveform=wave.clamp(-1.0, 1.0).contiguous(), sample_rate=p.SAMPLE_RATE)}
