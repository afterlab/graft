"""ACE Music V1 Flash nodes: the three loaders, ACE Flash generate (plan, optional ABC score, music tokens and the
streamed render: each 30.72 s window is rendered by the DiT and decoded as soon as its tokens exist and its stable
audio is sent to the preview while the language model goes on), ACE Flash render (the DiT and decoder again on a
song's tokens, another seed or sampler) and ACE Flash check score.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit import descriptors as d
from graft_core.toolkit.sampling import unread_settings
from graft_music.ace_flash import contract as C
from graft_music.ace_flash import family as fam
from graft_music.ace_flash import loader
from graft_music.ace_flash import timeline as TL

ARCH = fam.ARCH
LM_ARCH = fam.LM_ARCH
AUDIO = "Audio"
CAT = "music/ace-flash"
SONG_KIND = "graft.music.ace_flash_song"
SONG = f"Opaque<{SONG_KIND}>"
LANGUAGES = ["en", "zh", "ja", "ko", "es", "pt", "fr", "de", "ru", "it", "th", "vi", "id", "sv", "pl", "ms", "uk", "ro", "tl",
             "hu", "tr", "da", "cs", "hi", "nl", "sr", "af", "bg", "no", "el"]
TIME_SIGNATURES = ["auto", "2", "3", "4", "6"]


@g.opaque(SONG_KIND)
@dataclass
class FlashSong:
    """What the language model wrote: plan, DiT condition, ABC score and the music tokens (25 per second)."""

    plan: str
    condition: dict[str, Any]
    abc: str
    music_tokens: list[int] = field(default_factory=list)
    language: str = "en"

    def to_bundle(self) -> tuple[dict[str, Any], dict[str, Any]]:
        return ({"music_tokens": torch.tensor(self.music_tokens, dtype=torch.int64)},
                {"plan": self.plan, "condition": json.dumps(self.condition), "abc": self.abc, "language": self.language})

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> FlashSong:
        return cls(str(meta["plan"]), json.loads(meta["condition"]), str(meta.get("abc", "")),
                   [int(t) for t in tensors["music_tokens"].tolist()], str(meta.get("language", "en")))


def _nbytes(path: Path) -> int:
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*.safetensors"))
    return path.stat().st_size


def _register(ctx: g.Context, loader_id: str, part: str, ref, path: Path, dtype: str, arch: str, residency: str, **extra) -> dict:
    desc = d.component(loader_id, part, ref=ref, path=path, identity=d.file_identity(ref, path), dtype=dtype, arch=arch,
                       nbytes=_nbytes(path), options=extra)
    if extra.get("depth"):
        desc["key"] += f":loop{extra['depth']}"
    desc = g.with_residency(desc, residency)
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(loader_id)(desc), bytes_hint=desc["bytes"], label=desc["name"],
                   arch=arch, residency=residency)
    return desc


def gated_delta_kernels() -> str:
    """Which gated-delta path transformers' Qwen3.5 layers take: the fla kernels when they import, else the PyTorch form."""
    from importlib.util import find_spec

    fla = find_spec("fla") is not None
    conv = find_spec("causal_conv1d") is not None
    return ("fla" if fla else "torch recurrent (no fla)") + (", causal_conv1d" if conv else ", torch conv")


@g.node(
    id="LoadAceFlashLM", version="1.1", title="Load ACE Flash language model", category=CAT,
    keywords=["ace music", "flash", "looped", "qwen3.5", "language model"],
    description="Load an ACE Music V1 Flash language-model folder: lm (bf16), lm-int8, lm-int4 (group 32), lm-fp8 or lm-mxfp8, "
                "with its tokenizer and loop weights. Loop depth: how many times the 8 core layers run per token "
                "(2 as upstream; the model was trained at 1, 2 and 3).",
    inputs=[In("lm", "ModelDir<llm>", label="Language model", widget=g.w.model("llm", LM_ARCH)),
            In("loop_depth", "String", default="2", choices=["1", "2", "3"]),
            In("dtype", "String", default="auto", choices=["auto", "bf16", "fp16", "fp32"], advanced=True,
               description="Compute dtype (auto: bf16, as upstream on a GPU); quantised folders stay quantised and dequantise per layer."),
            g.residency_input()],
    outputs=[Out("lm", f"Model<{LM_ARCH}>", label="LM")],
    device="cpu",
)
def load_lm(ctx: g.Context, *, lm: g.ModelDirRef, loop_depth: str, dtype: str, residency: str = "auto") -> dict:
    dtype = "bf16" if dtype == "auto" else dtype
    from graft_music.ace_flash import quant

    path = Path(ctx.resolve_model(lm))
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8")) if (path / "config.json").is_file() else {}
    try:
        precision = quant.precision(cfg)
    except Exception as err:  # noqa: BLE001
        raise g.Unsupported(f"{lm.name or path.name}: {err}") from err
    desc = _register(ctx, loader.LM_LOADER, "language model", lm, path, dtype, LM_ARCH, residency, depth=int(loop_depth),
                     precision=precision)
    ctx.log.info("ACE Flash language model %s, loop depth %s (%d logical layers), gated-delta kernels: %s", precision, loop_depth,
                 16 + 8 * int(loop_depth), gated_delta_kernels())
    return {"lm": d.handle(desc)}


@g.node(
    id="LoadAceFlashModel", was=["LoadAceFlash"], version="1.1", title="Load ACE Flash model", category=CAT, keywords=["ace music", "flash", "dit", "music model", "load diffusion model", "UNETLoader"],
    description="Load the ACE Music V1 Flash DiT folder (dit: config.json, weights.safetensors, tokenizer/): the 2B flow "
                "transformer and the caption and lyrics encoders.",
    type_params={"A": g.arch(bound=ARCH, from_model_file="folder")},
    inputs=[In("folder", "ModelDir<diffusion_model>", was=["model"], widget=g.w.model("diffusion_model", ARCH)),
            In("dtype", "String", default="auto", choices=["auto", "bf16", "fp16", "fp32"], advanced=True, description="auto: bf16."), g.residency_input()],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
)
def load_dit(ctx: g.Context, *, folder: g.ModelDirRef, dtype: str, residency: str = "auto") -> dict:
    dtype = "bf16" if dtype == "auto" else dtype
    path = Path(ctx.resolve_model(folder))
    desc = _register(ctx, loader.DIT_LOADER, "DiT", folder, path, dtype, ARCH, residency, family=ARCH)
    return {"model": d.handle(desc)}


@g.node(
    id="LoadAceFlashDecoder", version="1.1", title="Load ACE Flash audio decoder", category=CAT,
    keywords=["ace music", "flash", "decoder", "vocoder"],
    description="Load the ACE Music V1 Flash audio decoder (decoder/weights.safetensors): latents to 48 kHz stereo through a "
                "predicted spectrum and an inverse STFT.",
    type_params={"A": g.arch(bound=ARCH, from_model_file="decoder")},
    inputs=[In("decoder", "ModelFile<vae>", label="Decoder", widget=g.w.model("vae", ARCH)),
            In("dtype", "String", default="auto", choices=["auto", "fp16", "fp32", "bf16"], advanced=True,
               description="auto: fp16, as upstream on a GPU (about 54 dB from fp32); the inverse STFT always runs in fp32."),
            g.residency_input()],
    outputs=[Out("decoder", "Vae<A>", label="Decoder")],
    device="cpu",
)
def load_decoder(ctx: g.Context, *, decoder: g.ModelFileRef, dtype: str, residency: str = "auto") -> dict:
    dtype = "fp16" if dtype == "auto" else dtype
    path = ctx.resolve_model(decoder)
    desc = _register(ctx, loader.DECODER_LOADER, "decoder", decoder, path, dtype, ARCH, residency, standalone=True,
                     vae=loader.VAE_ID)
    return {"decoder": d.handle(desc)}


# ---------------------------------------------------------------------------------------------- rendering


def render(ctx: g.Context, dit, dec, condition: dict[str, Any], tokens: Iterable[int | None], *, seed: int, steps: int,
           sampler: str, redo: int, language: str, stream: bool, whole: bool = False) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Render windows as their music tokens arrive. `tokens` yields token ids, or None as a "nothing new" tick.
    Yields (stable PCM [S, 2], latent so far); streams each stable piece to the preview of the `audio` output."""
    timeline = TL.Timeline(redo)
    music: list[int] = []

    def window(w: TL.Window) -> tuple[torch.Tensor, torch.Tensor]:
        ref = timeline.reference(w)
        latent = dit.generate(music[w.start: w.end], condition, ref, seed=seed, redo=w.redo, steps=steps, sampler=sampler,
                              fallback_language=language, check=ctx.check_cancelled).float().cpu()
        pcm_start = timeline.committed - w.start * TL.SAMPLES_PER_FRAME
        pcm = dec.decode(latent, start_sample=pcm_start, check=ctx.check_cancelled)
        ctx.log.info("ACE Flash window %d-%d (%.1f s) rendered", w.start, w.end, (w.end - w.start) / TL.FRAME_RATE)
        return timeline.accept(w, latent, pcm, pcm_start=pcm_start)

    def emit(piece: torch.Tensor) -> None:
        if stream and len(piece):
            ctx.audio_chunk("audio", piece.T.clamp(-1.0, 1.0), TL.SAMPLE_RATE)

    if whole:
        music.extend(t for t in tokens if t is not None)
        if not music:
            return
        latent = dit.generate(music, condition, torch.empty((0, TL.LATENT_DIM)), seed=seed, steps=steps, sampler=sampler,
                              full_context=True, fallback_language=language, check=ctx.check_cancelled).float().cpu()
        pcm = dec.decode(latent, check=ctx.check_cancelled)
        emit(pcm)
        yield pcm, latent
        return
    for token in tokens:
        if token is not None:
            music.append(token)
        w = timeline.next_window(len(music), False)
        if w is not None:
            _, pcm = window(w)
            emit(pcm)
            yield pcm, timeline.latent
    while (w := timeline.next_window(len(music), True)) is not None:
        _, pcm = window(w)
        emit(pcm)
        yield pcm, timeline.latent
    _, tail = timeline.finish()
    emit(tail)
    yield tail, timeline.latent


def _outputs(pieces: list[torch.Tensor], latent: torch.Tensor) -> dict[str, Any]:
    wave = torch.cat(pieces) if pieces else torch.zeros((0, 2))
    audio = g.AudioValue(waveform=wave.T.unsqueeze(0).clamp(-1.0, 1.0).contiguous(), sample_rate=TL.SAMPLE_RATE)
    lat = g.LatentValue(samples=latent.T.unsqueeze(0).contiguous(), arch=ARCH, sample_rate=TL.SAMPLE_RATE)
    return {"audio": audio, "latent": lat}


def _render_inputs() -> list[In]:
    return [
        In("steps", "Int", default=16, min=1, max=100, description="Solver intervals per window (16 as upstream; midpoint runs two "
                                                                     "network passes per interval)."),
        In("sampler", "String", default="midpoint", choices=["midpoint", "euler", "ab3"], advanced=True),
        In("redo", "String", default="16", choices=["12", "16", "32"], advanced=True,
           description="Frames of the previous window's overlap rendered again and blended at each seam."),
        In("streaming", "Bool", default=True, advanced=True,
           description="Render 30.72 s windows while the tokens arrive and play them as they are ready; off renders the "
                       "whole song in one DiT pass after the last token."),
    ]


@g.node(
    id="AceFlashGenerate", version="1.0", title="ACE Flash generate", category=CAT,
    keywords=["ace music", "flash", "song", "text to music", "lyrics", "abc", "score", "streaming", "music generation"],
    description="A whole song with ACE Music V1 Flash (up to 10 minutes of 48 kHz stereo). The language model writes a plan "
                "(tempo, key, metre, length), an optional ABC score, then 25 music tokens per second; the DiT and the "
                "decoder render 30.72 s windows as soon as their tokens exist and the preview plays them while the rest is "
                "written. A score on the score input is followed instead of writing one (an edited score, or a cover's).",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[
        In("lm", f"Model<{LM_ARCH}>", label="LM"),
        In("model", "Model<A>", label="DiT"),
        In("decoder", "Vae<A>", label="Decoder"),
        In("caption", "String", default="", multiline=True, description="The description of the song (genre, mood, voice, instruments)."),
        In("lyrics", "String", default="", widget=g.w.lyrics(max_chars=4000),
           description="Section tags ([Verse], [Chorus]) on their own lines; empty or [Instrumental] for none."),
        In("write_score", "Bool", default=True, description="Let the model write an ABC melody-and-chords score before the music."),
        In("score", "String", default="", optional=True, multiline=True, widget=g.w.abc_score(),
           description="An ABC score to follow (K: header and at least one complete bar); its key, metre and tempo fill the plan."),
        In("bpm", "Int", default=0, min=0, max=300, description="0 leaves the tempo to the model."),
        In("keyscale", "String", default="", description="e.g. \"A minor\"; empty leaves it to the model."),
        In("time_signature", "String", default="auto", choices=TIME_SIGNATURES),
        In("duration", "Float", default=0.0, min=0.0, max=600.0, description="Seconds; 0 lets the model plan the length (30 s at least)."),
        In("max_duration", "Float", default=600.0, min=1.0, max=600.0, advanced=True, description="Ceiling of a planned length."),
        In("language", "String", default="en", choices=LANGUAGES, advanced=True,
           description="The lyrics' language when the plan names none (for the DiT's language line)."),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        *_render_inputs(),
        In("music_temperature", "Float", default=1.0, min=0.05, max=2.0, advanced=True),
        In("music_top_k", "Int", default=100, min=1, max=1000, advanced=True),
        In("music_top_p", "Float", default=0.95, min=0.01, max=1.0, advanced=True),
        In("music_penalty", "Float", default=1.2, min=1.0, max=2.0, advanced=True,
           description="Window repetition penalty over the last music_window tokens."),
        In("music_window", "Int", default=50, min=0, max=100, advanced=True),
        In("score_temperature", "Float", default=0.7, min=0.05, max=2.0, advanced=True),
        In("plan_temperature", "Float", default=1.0, min=0.05, max=2.0, advanced=True),
    ],
    outputs=[Out("audio", AUDIO), Out("abc", "String", label="ABC"), Out("plan", "String"), Out("song", SONG),
             Out("latent", "Latent<A>")],
    device="gpu", models=["lm", "model", "decoder"],
)
def generate(ctx: g.Context, *, lm, model, decoder, caption, lyrics, write_score, score="", bpm, keyscale, time_signature, duration,
             max_duration=600.0, language="en", seed, steps=16, sampler="midpoint", redo="16", streaming=True, music_temperature=1.0,
             music_top_k=100, music_top_p=0.95, music_penalty=1.2, music_window=50, score_temperature=0.7,
             plan_temperature=1.0) -> dict:
    from graft_music.ace_flash import lm as L

    unread_settings(ctx, lm, model)
    if not str(caption).strip():
        raise g.UserError("ACE Flash needs a caption")
    if len(caption) + len(lyrics) > 4096:
        raise g.UserError("caption and lyrics together must fit 4096 characters")
    given_score = ""
    metas: dict[str, Any] = {}
    if score and score.strip():
        given_score = C.completed_abc_prefix(score.strip() + "\n")
        if not given_score:
            raise g.UserError("the score needs a K: header and at least one complete bar")
        metas = C.score_metas(given_score)
    sampling = {k: dict(v) for k, v in C.SAMPLING_DEFAULTS.items()}
    sampling["music"].update(temperature=float(music_temperature), top_k=int(music_top_k), top_p=float(music_top_p),
                             penalty=float(music_penalty), window=int(music_window))
    sampling["abc"]["temperature"] = float(score_temperature)
    sampling["plan"]["temperature"] = float(plan_temperature)
    req = L.Request(caption=caption, lyrics=lyrics, seed=int(seed), abc=bool(write_score) or bool(given_score), score=given_score,
                    duration=float(duration) or None, max_duration=float(max_duration),
                    bpm=float(bpm) if bpm else metas.get("bpm"), keyscale=keyscale.strip() or metas.get("keyscale"),
                    timesignature=None if time_signature == "auto" else time_signature, sampling=sampling)
    if req.timesignature is None and metas.get("timesignature"):
        req.timesignature = metas["timesignature"]
    entries = ctx.models.materialize(lm), ctx.models.materialize(model), ctx.models.materialize(decoder)
    song = L.Song()
    pieces: list[torch.Tensor] = []
    latent = torch.empty((0, TL.LATENT_DIM))
    target = [C.code_budget(req.duration) if req.duration else 0]
    with torch.inference_mode(), ctx.models.use(*entries):
        flm, dit, dec = (e.module for e in entries)
        ctx.log.info("ACE Flash: %s language model, loop depth %d", flm.precision, flm.depth)

        def tokens() -> Iterator[int | None]:
            for kind, value in flm.stages(req, song, check=ctx.check_cancelled, log=ctx.log.info):
                if kind == "plan":
                    meta = song.metadata
                    target[0] = int(song.condition["duration_seconds"] * TL.FRAME_RATE)
                    ctx.log.info("ACE Flash plan: %s bpm, %s, %s/4, %s s", meta.get("bpm", "?"), meta.get("keyscale", "?"),
                                 meta.get("timesignature", "?"), song.condition["duration_seconds"])
                    ctx.progress(0, max(1, target[0]), "generate", "writing the score" if req.abc else "writing music tokens")
                elif kind == "abc":
                    ctx.log.info("ACE Flash score: %d lines", song.abc.count("\n"))
                else:
                    n = len(song.music_tokens)
                    if n % 25 == 0:
                        ctx.progress(min(n, max(1, target[0])), max(1, target[0]), "generate")
                    yield value
            yield None

        # The DiT condition is written with the plan, before the first music token: render() reads it from here.
        condition: dict[str, Any] = {}

        def with_condition() -> Iterator[int | None]:
            for t in tokens():
                condition.update(song.condition)
                yield t

        for piece, latent in render(ctx, dit, dec, condition, with_condition(), seed=int(seed), steps=int(steps), sampler=sampler,
                                    redo=int(redo), language=language, stream=bool(streaming), whole=not streaming):
            pieces.append(piece)
    for w in song.warnings:
        ctx.log.warning("ACE Flash: %s", w)
    if song.abc:
        problems = C.validate_abc(song.abc)
        if problems:
            ctx.log.warning("ACE Flash score: %s", "; ".join(problems))
    ctx.log.info("ACE Flash: %d music tokens (%.1f s)", len(song.music_tokens), len(song.music_tokens) / TL.FRAME_RATE)
    out = _outputs(pieces, latent)
    return {**out, "abc": song.abc, "plan": song.plan,
            "song": FlashSong(song.plan, song.condition, song.abc, list(song.music_tokens), language)}


@g.node(
    id="AceFlashRender", version="1.0", title="ACE Flash render", category=CAT, keywords=["ace music", "flash", "render", "dit", "re-render"],
    description="Render a song's music tokens again with the DiT and the decoder (another seed, sampler or number of steps), "
                "without the language model.",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[In("model", "Model<A>", label="DiT"), In("decoder", "Vae<A>", label="Decoder"), In("song", SONG),
            In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed()), *_render_inputs()],
    outputs=[Out("audio", AUDIO), Out("latent", "Latent<A>")],
    device="gpu", models=["model", "decoder"],
)
def render_song(ctx: g.Context, *, model, decoder, song: FlashSong, seed, steps=16, sampler="midpoint", redo="16", streaming=True) -> dict:
    unread_settings(ctx, model)
    if not song.music_tokens:
        raise g.UserError("the song has no music tokens")
    entries = ctx.models.materialize(model), ctx.models.materialize(decoder)
    pieces: list[torch.Tensor] = []
    latent = torch.empty((0, TL.LATENT_DIM))
    with torch.inference_mode(), ctx.models.use(*entries):
        dit, dec = (e.module for e in entries)
        for piece, latent in render(ctx, dit, dec, song.condition, iter(song.music_tokens), seed=int(seed), steps=int(steps),
                                    sampler=sampler, redo=int(redo), language=song.language, stream=bool(streaming),
                                    whole=not streaming):
            pieces.append(piece)
    return _outputs(pieces, latent)


@g.node(
    id="AceFlashCheckScore", version="1.0", title="ACE Flash check score", category=CAT, keywords=["abc", "score", "validate"],
    description="Check an ABC score the way ACE Flash reads it: a K: header, complete bars (an unfinished last bar is cut), "
                "balanced chord quotes; outputs the score as the model will follow it and its key, metre and tempo.",
    inputs=[In("score", "String", default="", multiline=True, widget=g.w.abc_score())],
    outputs=[Out("score", "String"), Out("ok", "Bool"), Out("report", "String")],
    device="cpu",
)
def check_score(ctx: g.Context, *, score: str) -> dict:
    problems = C.validate_abc(score)
    kept = C.completed_abc_prefix(score.strip() + "\n") if score.strip() else ""
    metas = C.score_metas(kept) if kept else {}
    report = "; ".join(problems) if problems else "ok: " + ", ".join(f"{k} {v}" for k, v in metas.items())
    return {"score": kept, "ok": not problems, "report": report}
