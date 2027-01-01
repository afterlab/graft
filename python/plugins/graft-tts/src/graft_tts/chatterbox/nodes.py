"""ChatterboxSpeak and PerthDetect: text to speech and voice cloning with Chatterbox (English, Turbo, multilingual)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_tts.chatterbox import pipeline
from graft_tts.chatterbox.perth import PerthWatermarker

# A folder with one Chatterbox variant's files is a `tts` model; the arch names the variant.
g.model_rule("tts", folder=True, arch="chatterbox", files=["ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "tokenizer.json"],
             description="Chatterbox English folder (ve, t3_cfg, s3gen, tokenizer.json)")
g.model_rule("tts", folder=True, arch="chatterbox_turbo",
             files=["ve.safetensors", "t3_turbo_v1.safetensors", "s3gen_meanflow.safetensors", "vocab.json", "merges.txt"],
             description="Chatterbox Turbo folder (ve, t3_turbo_v1, s3gen_meanflow, GPT-2 tokenizer files)")
g.model_rule("tts", folder=True, arch="chatterbox_multilingual",
             files=["ve.safetensors", "t3_mtl23ls_v3.safetensors", "s3gen.safetensors", "grapheme_mtl_merged_expanded_v1.json"],
             description="Chatterbox multilingual V3 folder (ve, t3_mtl23ls_v3, s3gen, grapheme tokenizer)")

# Perth's watermark network: upstream's checkpoint folder, the declared model `perth-implicit` (kind `watermark`).
g.model_rule("watermark", folder=True, arch="perth", files=["perth_net_250000.pth.tar"],
             description="Perth implicit watermark folder (perth_net_250000.pth.tar)")

ARCH = {"english": "chatterbox", "turbo": "chatterbox_turbo", "multilingual": "chatterbox_multilingual"}
PERTH_MISSING = ("the Perth watermark network is not installed: download \"Perth watermark network (Chatterbox)\" "
                 "(graft.tts, perth-implicit) in Models and pick it in Watermark network")
_watermarkers: dict[str, PerthWatermarker] = {}
# Text helpers the multilingual model was trained with that Graft does not ship, and what stays undone without them.
HELPERS = {
    "ja": ("pykakasi", "kanji are not converted to hiragana"),
    "he": ("dicta_onnx", "vowel marks are not added"),
    "zh": ("spacy_pkuseg", "the text is not split into words"),
    "ru": ("russian_text_stresser", "stress marks are not added"),
}


def _perth(network) -> PerthWatermarker:
    """The watermarker of the `watermark_model` folder, loaded once per folder; a clear error when it is not there."""
    if network is None:
        raise g.UserError(PERTH_MISSING + ", or turn watermark off")
    folder = Path(network.path)
    key = str(folder)
    if key not in _watermarkers:
        try:
            _watermarkers[key] = PerthWatermarker(folder)
        except FileNotFoundError:
            raise g.UserError(f"{PERTH_MISSING} ({folder.name} has no perth_net_250000.pth.tar)") from None
        except (RuntimeError, ValueError, OSError) as exc:
            raise g.ModelLoadError(f"the Perth watermark network in {folder.name} could not be read: {exc}") from exc
    return _watermarkers[key]


def _device(ctx: g.Context) -> torch.device:
    return torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")


@g.node(
    id="ChatterboxSpeak",
    references=g.refs.spoken(sound="reference"),
    version="1.0",
    title="Chatterbox speak",
    category="audio/speech",
    keywords=["tts", "text to speech", "chatterbox", "voice clone", "voice cloning", "turbo", "multilingual", "speech", "say", "narration"],
    description="Speak text with Chatterbox (24 kHz), cloning the voice of a short reference clip. The folder decides the model: "
                "English (exaggeration and cfg_weight steer emotion and pacing), Turbo (350M, fast, paralinguistic tags in the text: "
                "[laugh], [chuckle], [cough] ...; needs a reference over 5 s; ignores exaggeration, cfg_weight and min_p) and multilingual V3 "
                "(23 languages, pick language). Without a reference the model's built-in voice is used. Long text is spoken in pieces at "
                "sentence ends. Every clip carries Perth's inaudible watermark, as upstream does; turn watermark off to leave it out. "
                "Runs offline.",
    inputs=[
        In("model", "ModelDir<tts>", widget=g.w.model("tts")),
        In("watermark_model", "ModelDir<watermark>", optional=True, label="Watermark network", widget=g.w.model("watermark"),
           description="Perth's watermark network (perth-implicit in Models), needed while watermark is on."),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("reference", "Audio", optional=True, description="The voice to clone: a clean clip of 6 s or more (Turbo: over 5 s). Empty: built-in voice."),
        In("language", "String", default="en", choices=list(pipeline.LANGUAGES), description="Multilingual model only. Japanese, Hebrew, Chinese and Russian are spoken from the text as it is written (the model's "
                                                                                       "own text helpers for them are not part of Graft), so they can sound less clean."),
        In("exaggeration", "Float", default=0.5, min=0.0, max=2.0, step=0.05, widget=g.w.slider(),
           description="Emotion intensity. Higher is more expressive and faster; lower cfg_weight with it."),
        In("cfg_weight", "Float", default=0.5, min=0.0, max=1.0, step=0.05, widget=g.w.slider(),
           description="Guidance towards the reference's pacing. 0 also stops an accent from the reference leaking into another language."),
        In("temperature", "Float", default=0.8, min=0.05, max=2.0, step=0.05, advanced=True),
        In("top_p", "Float", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True, description="0 = the model's own default (1.0; Turbo 0.95)."),
        In("min_p", "Float", default=0.05, min=0.0, max=0.5, step=0.01, advanced=True),
        In("top_k", "Int", default=1000, min=0, max=5000, step=1, advanced=True, description="Turbo only."),
        In("repetition_penalty", "Float", default=1.2, min=1.0, max=2.0, step=0.05, advanced=True),
        In("pause", "Float", default=0.0, min=0.0, max=5.0, step=0.05, advanced=True, description="Seconds of silence between spoken pieces."),
        In("normalize_loudness", "Bool", default=True, widget=g.w.toggle(), advanced=True, description="Turbo: level the reference clip to -27 LUFS first."),
        In("watermark", "Bool", default=True, widget=g.w.toggle(), advanced=True,
           description="Add Perth's inaudible watermark (on by default, as upstream). Off leaves the speech unmarked."),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(), advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("audio", "Audio")],
    device="gpu", models=["model"],
    cache="memory",
)
def chatterbox_speak(ctx: g.Context, *, model, text, reference=None, watermark_model=None, language, exaggeration, cfg_weight, temperature, top_p, min_p, top_k,
                     repetition_penalty, pause, normalize_loudness, watermark, seed, residency: str = "auto") -> dict:
    if not str(text).strip():
        raise g.UserError("there is no text to speak")
    folder = Path(model.path)
    perth = _perth(watermark_model) if watermark else None  # before the long run, so a missing network fails at once
    try:
        variant = pipeline.detect_variant(folder)
    except pipeline.ChatterboxError as exc:
        raise g.UserError(str(exc)) from None
    if variant == "multilingual" and language in HELPERS and importlib.util.find_spec(HELPERS[language][0]) is None:
        ctx.log.warning("%s is not installed, so %s: the speech can sound less clean", *HELPERS[language])
    device = _device(ctx)
    entry = ctx.models.get(f"graft.tts.chatterbox:{model.sha256 or folder}", arch=ARCH[variant], label=model.name or folder.name,
                           load=lambda: pipeline.load_bundle(folder), residency=residency)
    try:
        with ctx.models.use(entry, device=device):
            bundle = entry.module
            if reference is not None:
                conds = pipeline.prepare_conditionals(bundle, pipeline.mono_24k(reference.waveform, reference.sample_rate),
                                                      exaggeration=float(exaggeration), normalize_loudness=bool(normalize_loudness))
            elif (folder / "conds.pt").is_file():
                conds = pipeline.Conditionals.load(folder / "conds.pt")
            else:
                raise g.UserError("connect a reference clip: this folder has no built-in voice (conds.pt)")
            samples = pipeline.synthesize(
                bundle, conds, str(text), language=language, exaggeration=float(exaggeration), cfg_weight=float(cfg_weight),
                temperature=float(temperature), top_p=float(top_p) or (0.95 if variant == "turbo" else 1.0), min_p=float(min_p),
                top_k=int(top_k), repetition_penalty=float(repetition_penalty), seed=int(seed), pause=float(pause),
                progress=lambda i, n: ctx.progress(i, n, "speak"), cancel=ctx.check_cancelled)
    except pipeline.ChatterboxError as exc:
        raise g.UserError(str(exc)) from None
    wav = samples.numpy()
    if perth is not None:
        wav = perth.apply(wav, pipeline.SAMPLE_RATE)
    ctx.log.info("%s: %.1f s of speech%s", variant, wav.shape[0] / pipeline.SAMPLE_RATE, ", watermarked" if watermark else "")
    out = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)).reshape(1, 1, -1)
    return {"audio": g.AudioValue(out, pipeline.SAMPLE_RATE)}


@g.node(
    id="PerthDetect",
    version="1.0",
    title="Perth watermark detect",
    category="audio/speech",
    keywords=["watermark", "perth", "detect", "chatterbox", "synthetic speech"],
    description="Read Perth's watermark score of a clip (the detector Chatterbox's watermark is made for): about 1 when the clip carries "
                "the watermark, about 0 when it does not. Speech only; heavy re-encoding or editing lowers the score.",
    inputs=[
        In("audio", "Audio"),
        In("model", "ModelDir<watermark>", label="Watermark network", widget=g.w.model("watermark"),
           description="Perth's watermark network (perth-implicit in Models)."),
    ],
    outputs=[Out("score", "Float"), Out("watermarked", "Bool")],
    device="cpu",
    cache="memory",
)
def perth_detect(ctx: g.Context, *, audio, model) -> dict:
    if audio.waveform.ndim == 3 and audio.waveform.shape[0] != 1:
        raise g.UserError(f"this node takes one audio clip, got a batch of {audio.waveform.shape[0]}; split the batch first")
    wave = audio.waveform[0].float().mean(dim=0).numpy()
    score = _perth(model).detect(wave, int(audio.sample_rate))
    return {"score": score, "watermarked": score >= 0.5}
