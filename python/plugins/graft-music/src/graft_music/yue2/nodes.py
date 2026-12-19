"""YuE2 nodes: load, plan (lyrics + style -> ABC score), semantic tokens, synthesize (tokens -> latents), decode.

The stages are separate nodes so a score can be read, edited (the ABC input takes the score widget) and fed back, and
so each stage is cached on its own. `cot`: full plans a chord-annotated score, melody a melody-only score, off skips
the score. A score given on the plan node's `abc` input is used as it is (no planning).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit import descriptors as d
from graft_core.toolkit.sampling import unread_settings
from graft_music.yue2 import family, loader, protocol, sampling
from graft_music.yue2 import vae as yvae
from graft_music.yue2.nar import synthesize as solve
from graft_music.yue2.protocol import Sampling

PLAN_KIND = "graft.music.yue2_plan"
TOKENS_KIND = "graft.music.yue2_tokens"
MODEL = "Model<yue2>"
VAE = "Vae<yue2>"
PLAN = f"Opaque<{PLAN_KIND}>"
TOKENS = f"Opaque<{TOKENS_KIND}>"
CATEGORY = "music/yue2"


@g.opaque(PLAN_KIND)
@dataclass
class YuE2Plan:
    """The request and its score: the exact ABC token ids the semantic stage is prompted with."""

    style: str
    lyrics: str
    cot: str
    seed: int
    abc: str
    abc_ids: list[int] = field(default_factory=list)
    truncated: bool = False

    def to_bundle(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return ({"abc_ids": torch.tensor(self.abc_ids, dtype=torch.int64)},
                {"style": self.style, "lyrics": self.lyrics, "cot": self.cot, "seed": self.seed, "abc": self.abc, "truncated": self.truncated})

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> YuE2Plan:
        return cls(str(meta["style"]), str(meta["lyrics"]), str(meta["cot"]), int(meta["seed"]), str(meta.get("abc", "")),
                   [int(t) for t in tensors["abc_ids"].tolist()], bool(meta.get("truncated", False)))


@g.opaque(TOKENS_KIND)
@dataclass
class YuE2Tokens:
    """The semantic codec tokens (0..32767, one per latent frame) and the plan they continue."""

    plan: YuE2Plan
    codec: list[int]
    truncated: bool = False

    def to_bundle(self) -> tuple[dict[str, Any], dict[str, Any]]:
        tensors, meta = self.plan.to_bundle()
        return {**tensors, "codec": torch.tensor(self.codec, dtype=torch.int64)}, {**meta, "codec_truncated": self.truncated}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> YuE2Tokens:
        return cls(YuE2Plan.from_bundle(tensors, meta), [int(t) for t in tensors["codec"].tolist()], bool(meta.get("codec_truncated", False)))


def _tokenizer(model: g.ModelHandle):
    return loader.tokenizer(model.descriptor["tokenizer"])


def _workspace(model: g.ModelHandle, tokens: int, branches: int = 1) -> int:
    c = model.descriptor.get("config") or {}
    per_token = 2 * int(c.get("layers", 28)) * int(c.get("kv_heads", 8)) * int(c.get("head_dim", 128)) * loader._ITEMSIZE[model.descriptor["dtype"]]
    return branches * tokens * per_token + (256 << 20)


def _prefix(tok, plan: YuE2Plan) -> list[int]:
    return protocol.token_prefix(tok, plan.style, plan.lyrics, plan.cot, None if plan.cot == "off" else plan.abc_ids)


@g.node(
    id="LoadYuE2", version="1.0", title="Load YuE2", category=CATEGORY, keywords=["yue", "song", "music generation", "lyrics to song", "load diffusion model", "UNETLoader"],
    description="Load the YuE2 music model folder (config.json, model.safetensors, qwen.tiktoken) and the YuE2 VAE.",
    inputs=[
        In("model", f"ModelDir<{family.MODEL_KIND}>", widget=g.w.model(family.MODEL_KIND, "yue2"), description="The YuE2-3B folder."),
        In("vae", "ModelFile<vae>", label="VAE", widget=g.w.model("vae", "yue2"), description="model.safetensors of the YuE2-Vae folder."),
        In("dtype", "String", default="auto", choices=["auto", "bf16", "fp32"], advanced=True,
           description="auto: bf16 on a GPU, fp32 on the CPU. The VAE always runs in fp32."),
        g.residency_input(),
    ],
    outputs=[Out("model", MODEL), Out("vae", VAE, label="VAE", caps_from="vae")],
    device="cpu",
)
def load_yue2(ctx: g.Context, *, model: g.ModelDirRef, vae: g.ModelFileRef, dtype: str = "auto", residency: str = "auto") -> dict:
    from graft_core.toolkit.weights import read_header

    folder = Path(model.path)
    cfg, params = loader.check_folder(folder)
    dt = ("bf16" if torch.cuda.is_available() else "fp32") if dtype == "auto" else dtype
    desc = d.component(loader.LOADER, "YuE2", ref=model, path=folder, identity=d.file_identity(model, folder), dtype=dt, arch=family.ARCH,
                       nbytes=loader.nbytes(params, dt),
                       options={"tokenizer": str(folder / "qwen.tiktoken"), "config": {"layers": cfg.layers, "kv_heads": cfg.kv_heads, "head_dim": cfg.head_dim, "hidden": cfg.hidden}})
    desc = g.with_residency(desc, residency)
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(loader.LOADER)(desc), bytes_hint=desc["bytes"], label=desc["name"],
                   arch=family.ARCH, residency=residency)

    vae_path = ctx.resolve_model(vae)
    try:
        tensors, _ = read_header(vae_path)
    except (ValueError, OSError) as err:
        raise g.ModelLoadError(f"{vae.name or vae_path.name}: {err}") from err
    shapes = {k: tuple(t.shape) for k, t in tensors.items()}
    found = yvae.detect(shapes)
    if found is None:
        raise g.UserError(f"{vae.name or vae_path.name} is not a YuE2 VAE file")
    found = {k: v for k, v in found.items() if k not in ("arch", "label")}
    vdesc = d.component(yvae.LOADER, "VAE", ref=vae, path=vae_path, identity=d.file_identity(vae, vae_path), dtype="fp32",
                        arch=family.ARCH, nbytes=4 * sum(math.prod(s) for s in shapes.values()), standalone=True, vae=yvae.VAE_ID,
                        options=found)
    vdesc = g.with_residency(vdesc, residency)
    ctx.models.get(vdesc["key"], load=lambda: g.loaders.lookup(yvae.LOADER)(vdesc), bytes_hint=vdesc["bytes"], label=vdesc["name"],
                   arch=family.ARCH, residency=residency)
    ctx.log.info("YuE2 %s: %d layers, hidden %d, %s", model.name or folder.name, cfg.layers, cfg.hidden, dt)
    return {"model": d.handle(desc), "vae": d.handle(vdesc)}


def _sampling(base: Sampling, **changes: Any) -> Sampling:
    try:
        return Sampling(**{**base.__dict__, **changes}).checked()
    except ValueError as err:
        raise g.UserError(str(err)) from None


@g.node(
    id="YuE2Plan", version="1.0", title="YuE2 plan", category=CATEGORY, keywords=["yue", "abc", "score", "lyrics", "song"],
    description="Plan a song: from style tags and lyrics, write its ABC score (cot full: melody with chords; melody: melody only), "
                "or take the score given on the abc input. cot off plans no score.",
    inputs=[
        In("model", MODEL),
        In("style", "String", default="", multiline=True, description="Style tags: genre, instruments, voice, mood, tempo."),
        In("lyrics", "String", default="", multiline=True, widget=g.w.lyrics(),
           description="Lyrics with section tags such as [Verse] and [Chorus]."),
        In("cot", "String", default="full", choices=list(protocol.COT_MODES), label="score",
           description="full: a melody-and-chords ABC score first; melody: a melody-only score; off: no score."),
        In("abc", "String", default="", optional=True, multiline=True, widget=g.w.abc_score(),
           description="A score to use instead of planning one (needs cot full or melody)."),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("temperature", "Float", default=protocol.ABC_SAMPLING.temperature, min=0.0, max=5.0, advanced=True),
        In("top_p", "Float", default=protocol.ABC_SAMPLING.top_p, min=0.01, max=1.0, advanced=True),
        In("top_k", "Int", default=protocol.ABC_SAMPLING.top_k, min=1, max=1000, advanced=True),
        In("max_tokens", "Int", default=protocol.ABC_SAMPLING.max_tokens, min=1, max=8192, advanced=True,
           description="Longest score the planner may write, in tokens."),
    ],
    outputs=[Out("plan", PLAN), Out("abc", "String", label="ABC")],
    device="gpu", models=["model"],
)
def yue2_plan(ctx: g.Context, *, model, style: str, lyrics: str, cot: str, abc: str | None = None, seed: int, temperature: float,
              top_p: float, top_k: int, max_tokens: int) -> dict:
    unread_settings(ctx, model)
    if cot not in protocol.COT_MODES:
        raise g.UserError(f"cot must be one of {', '.join(protocol.COT_MODES)}")
    if not style.strip() and not lyrics.strip():
        raise g.UserError("give the song a style, lyrics or both")
    tok = _tokenizer(model)
    abc = abc if abc and abc.strip() else ""
    if cot == "off":
        if abc:
            raise g.UserError("a given score needs cot full or melody")
        return {"plan": YuE2Plan(style, lyrics, cot, int(seed), ""), "abc": ""}
    if abc:
        ids = tok.encode(abc)
        ctx.log.info("YuE2 plan: using the given score (%d tokens)", len(ids))
        return {"plan": YuE2Plan(style, lyrics, cot, int(seed), abc, ids), "abc": abc}
    s = _sampling(protocol.ABC_SAMPLING, temperature=float(temperature), top_p=float(top_p), top_k=int(top_k), max_tokens=int(max_tokens))
    prefix = protocol.token_prefix(tok, style, lyrics, cot)
    entry = ctx.models.materialize(model)
    with ctx.models.use(entry, workspace=_workspace(model, len(prefix) + s.max_tokens)):
        ids, truncated = sampling.generate(entry.module, prefix, s, int(seed), "abc", check=ctx.check_cancelled,
                                           progress=lambda i, n: ctx.progress(i, n, activity="generate"))
    if truncated:
        ctx.log.warning("YuE2 plan: the score reached max_tokens (%d) before it ended", s.max_tokens)
    text = tok.decode(ids)
    return {"plan": YuE2Plan(style, lyrics, cot, int(seed), text, ids, truncated), "abc": text}


@g.node(
    id="YuE2Semantic", version="1.0", title="YuE2 semantic tokens", category=CATEGORY, keywords=["yue", "song", "codec tokens"],
    description="Generate the song's semantic codec tokens (25 per second) from a plan; the song ends where the model ends it "
                "or at max seconds.",
    inputs=[
        In("model", MODEL), In("plan", PLAN),
        In("max_seconds", "Float", default=360.0, min=1.0, max=360.0, description="Longest song, in seconds (25 tokens each)."),
        In("cfg", "Float", default=0.0, min=0.0, max=20.0, advanced=True, label="CFG",
           description="Classifier-free guidance against the bare instruction; 0 = the model default (1.0, or 1.01 with cot off)."),
        In("temperature", "Float", default=protocol.SEMANTIC_SAMPLING.temperature, min=0.0, max=5.0, advanced=True),
        In("top_p", "Float", default=protocol.SEMANTIC_SAMPLING.top_p, min=0.01, max=1.0, advanced=True),
        In("top_k", "Int", default=protocol.SEMANTIC_SAMPLING.top_k, min=1, max=32768, advanced=True),
        In("repetition_penalty", "Float", default=protocol.SEMANTIC_SAMPLING.repetition_penalty, min=0.1, max=5.0, advanced=True),
    ],
    outputs=[Out("tokens", TOKENS)],
    device="gpu", models=["model"],
)
def yue2_semantic(ctx: g.Context, *, model, plan: YuE2Plan, max_seconds: float, cfg: float, temperature: float, top_p: float,
                  top_k: int, repetition_penalty: float) -> dict:
    unread_settings(ctx, model)
    tok = _tokenizer(model)
    prefix = _prefix(tok, plan)
    budget = max(1, int(round(float(max_seconds) * protocol.FRAMES_PER_SECOND)))
    s = _sampling(protocol.SEMANTIC_SAMPLING, temperature=float(temperature), top_p=float(top_p), top_k=int(top_k),
                  repetition_penalty=float(repetition_penalty), max_tokens=budget)
    guidance = float(cfg) if cfg > 0 else protocol.default_guidance(plan.cot)
    negative = protocol.negative_prefix(tok, plan.cot, plan.abc_ids) if guidance != 1.0 else None
    entry = ctx.models.materialize(model)
    with ctx.models.use(entry, workspace=_workspace(model, len(prefix) + s.max_tokens, 2 if negative else 1)):
        ids, truncated = sampling.generate(entry.module, prefix, s, plan.seed, "semantic", negative=negative, cfg=guidance,
                                           legacy_off=plan.cot == "off", check=ctx.check_cancelled,
                                           progress=lambda i, n: ctx.progress(i, n, activity="generate"))
    if not ids:
        raise g.UserError("the model ended the song before its first token")
    ctx.log.info("YuE2 semantic: %d tokens (%.1f s)%s", len(ids), len(ids) / protocol.FRAMES_PER_SECOND,
                 ", cut at max_seconds" if truncated else "")
    return {"tokens": YuE2Tokens(plan, [t - protocol.CODEC_OFFSET for t in ids], truncated)}


@g.node(
    id="YuE2Synthesize", version="1.0", title="YuE2 synthesize", category=CATEGORY, keywords=["yue", "song", "flow matching", "acoustic"],
    description="Turn semantic tokens into VAE latents (one 64-channel frame per token) by flow matching; decode them with YuE2 "
                "decode or VAE decode audio.",
    inputs=[In("model", MODEL), In("tokens", TOKENS),
            In("steps", "Int", default=protocol.ODE_STEPS, min=1, max=128, description="Midpoint ODE steps (32 upstream).")],
    outputs=[Out("latent", "Latent<yue2>")],
    device="gpu", models=["model"],
)
def yue2_synthesize(ctx: g.Context, *, model, tokens: YuE2Tokens, steps: int) -> dict:
    unread_settings(ctx, model)
    tok = _tokenizer(model)
    prefix = _prefix(tok, tokens.plan)
    entry = ctx.models.materialize(model)
    with ctx.models.use(entry, workspace=_workspace(model, len(prefix) + len(tokens.codec), 2)):
        lat = solve(entry.module, prefix, tokens.codec, tokens.plan.seed, int(steps), check=ctx.check_cancelled,
                    progress=lambda i, n: ctx.progress(i, n))
    return {"latent": g.LatentValue(samples=lat.T.unsqueeze(0).contiguous(), arch=family.ARCH, sample_rate=yvae.SAMPLE_RATE)}


@g.node(
    id="YuE2Decode", version="1.0", title="YuE2 decode", category=CATEGORY, keywords=["yue", "vae decode", "latent to audio"],
    description="Decode YuE2 latents to 48 kHz stereo audio with the YuE2 VAE (in exact tiles, so long songs fit).",
    inputs=[In("vae", VAE, label="VAE"), In("latent", "Latent<yue2>")],
    outputs=[Out("audio", "Audio")],
    device="gpu", models=["vae"],
)
def yue2_decode(ctx: g.Context, *, vae, latent) -> dict:
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry, workspace=1 << 30):
        wave = yvae.decode(entry.module, latent.samples, check=ctx.check_cancelled)
    return {"audio": g.AudioValue(waveform=wave.clamp(-1.0, 1.0).contiguous(), sample_rate=yvae.SAMPLE_RATE)}
