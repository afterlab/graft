"""KokoroSpeak: text to speech with Kokoro-82M (English voices, 24 kHz Audio)."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_tts.kokoro import model as km
from graft_tts.kokoro import pipeline
from graft_tts.kokoro.g2p import english_g2p

# A folder that holds Kokoro's files is a `tts` model of arch `kokoro`; the spaCy English folder is a `g2p_model`.
g.model_rule("tts", folder=True, arch="kokoro", files=["config.json", "kokoro-v1_0.pth"],
             description="Kokoro-82M folder (config.json, kokoro-v1_0.pth, voices/)")
g.model_rule("g2p_model", folder=True, arch="spacy_en", files=["meta.json", "config.cfg", "tagger/model"],
             description="spaCy English pipeline folder (en_core_web_sm)")


def _device(ctx: g.Context) -> torch.device:
    return torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")


@g.node(
    id="KokoroSpeak",
    version="1.0",
    title="Kokoro speak",
    category="audio/speech",
    keywords=["tts", "text to speech", "kokoro", "voice", "narration", "speech", "say"],
    description="Speak text with Kokoro-82M (24 kHz, English voices). `voice` is one preset (af_heart, bm_george, ...) or a blend "
                "(af_heart:0.7,af_bella:0.3; American and British voices are not mixed). `speed` stretches speech; a new line "
                "starts a new piece, `pause` seconds of silence go between pieces. Markup [word](/phonemes/) sets a "
                "pronunciation. The phonemes that were spoken come out as text. Runs offline.",
    inputs=[
        In("model", "ModelDir<tts>", widget=g.w.model("tts")),
        In("text_front_end", "ModelDir<g2p_model>", label="Text front end", widget=g.w.model("g2p_model"),
           description="spaCy English folder (en_core_web_sm) Kokoro's pronunciation rules read."),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("voice", "String", default="af_heart", description="A preset voice, or a blend: af_heart:0.7,af_bella:0.3."),
        In("speed", "Float", default=1.0, min=0.5, max=2.0, step=0.05, widget=g.w.slider()),
        In("pause", "Float", default=0.0, min=0.0, max=5.0, step=0.05, advanced=True, description="Seconds of silence between pieces."),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(), advanced=True, description="Noise of the vocoder's voicing."),
        g.residency_input(),
    ],
    references=g.refs.spoken(),
    outputs=[Out("audio", "Audio"), Out("phonemes", "String")],
    device="gpu", models=["model"],
    cache="memory",
)
def kokoro_speak(ctx: g.Context, *, model, text_front_end, text, voice, speed, pause, seed, residency: str = "auto") -> dict:
    mix = pipeline.parse_voice(voice)
    folder = Path(model.path)
    packs = [km.load_voice(folder, n) for n in mix.names]
    g2p = english_g2p(Path(text_front_end.path), mix.british)
    entry = ctx.models.get(f"graft.tts.kokoro:{model.sha256 or folder}", arch="kokoro", label=model.name or folder.name,
                           load=lambda: km.load_model(folder), residency=residency)
    device = _device(ctx)
    with ctx.models.use(entry, device=device):
        samples, phonemes = pipeline.synthesize(entry.module, g2p, packs, mix.weights, text, speed=float(speed), pause=float(pause),
                                                seed=int(seed), cancel=ctx.check_cancelled)
    ctx.log.info("%s: %.1f s of speech, %d phonemes", voice, samples.numel() / km.SAMPLE_RATE, len(phonemes.replace("\n", "")))
    return {"audio": g.AudioValue(samples.reshape(1, 1, -1).contiguous(), km.SAMPLE_RATE), "phonemes": phonemes}
