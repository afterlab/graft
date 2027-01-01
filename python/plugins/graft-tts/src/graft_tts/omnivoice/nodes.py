"""OmniVoiceSpeak: text to speech with OmniVoice (600+ languages, 24 kHz): a voice of the model's choosing, a voice designed from attributes,
or a voice cloned from a clip with its transcript."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_tts.omnivoice import pipeline
from graft_tts.omnivoice.config import OmniVoiceError
from graft_tts.omnivoice.loader import check_folder, load_bundle

# A folder with OmniVoice's files is a `tts` model of its own arch (its config.json says model_type omnivoice).
g.model_rule("tts", folder=True, arch="omnivoice", config={"model_type": "omnivoice"},
             files=["config.json", "model.safetensors", "tokenizer.json", "audio_tokenizer/config.json", "audio_tokenizer/model.safetensors"],
             description="OmniVoice folder (config.json, model.safetensors, tokenizer.json, audio_tokenizer/)")


def _device(ctx: g.Context) -> torch.device:
    return torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")


@g.node(
    id="OmniVoiceSpeak",
    references=g.refs.spoken(sound="reference", said="reference_text", said_needed=True),
    version="1.0",
    title="OmniVoice speak",
    category="audio/speech",
    keywords=["tts", "text to speech", "omnivoice", "k2-fsa", "voice clone", "voice cloning", "voice design", "speech", "multilingual",
              "600 languages", "24 kHz", "narration", "laughter", "pronunciation", "pinyin"],
    description="Speak text with OmniVoice, which knows more than 600 languages. With nothing else wired it picks a voice that fits; voice "
                "attributes (\"female, young adult, british accent\") design one. A reference clip with its transcript clones its voice. "
                "Marks such as [laughter] or [sigh] in the text are spoken as sounds; pinyin with tone digits (ZHE2 SHI4) and CMU phonemes "
                "in brackets ([B EY1 S]) fix a pronunciation. The weights are for non-commercial use (CC-BY-NC). Runs offline.",
    inputs=[
        In("model", "ModelDir<tts>", widget=g.w.model("tts")),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("language", "String", default="", optional=True,
           description="A language name (German) or id (de). Empty: the model decides; naming the language is a little better."),
        In("voice", "String", default="", optional=True,
           description="Voice attributes, comma separated, at most one of each kind: male or female; child, teenager, young adult, "
                       "middle-aged, elderly; very low, low, moderate, high or very high pitch; whisper; an accent (british accent, "
                       "indian accent ...) or a Chinese dialect (四川话 ...)."),
        In("reference", "Audio", optional=True, description="A clip of the voice to clone: 3 to 10 seconds of clean speech."),
        In("reference_text", "String", default="", multiline=True, optional=True,
           description="What the reference clip says, word for word (a Whisper node can write it)."),
        In("steps", "Int", default=32, min=4, max=64, step=1, description="Decoding steps: more is a little cleaner and slower; 16 is fast."),
        In("guidance", "Float", default=2.0, min=0.0, max=6.0, step=0.1, widget=g.w.slider(),
           description="How firmly the text is followed (0 switches the comparison pass off)."),
        In("speed", "Float", default=1.0, min=0.5, max=2.0, step=0.05, widget=g.w.slider(),
           description="Above 1 shortens the speech, below 1 lengthens it."),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(), advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("audio", "Audio")],
    device="gpu", models=["model"],
    cache="memory",
)
def omnivoice_speak(ctx: g.Context, *, model, text, language="", voice="", reference=None, reference_text="", steps, guidance, speed, seed,
                    residency: str = "auto") -> dict:
    if not str(text).strip():
        raise g.UserError("there is no text to speak")
    folder = Path(model.path)
    try:
        check_folder(folder)
        device = _device(ctx)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        entry = ctx.models.get(f"graft.tts.omnivoice:{model.sha256 or folder}:{dtype}", arch="omnivoice", label=model.name or folder.name,
                               load=lambda: load_bundle(folder, dtype), residency=residency)
        with ctx.models.use(entry, device=device):
            bundle = entry.module
            rate = bundle.codec.sample_rate
            clip = pipeline.to_mono(reference.waveform, reference.sample_rate, rate) if reference is not None else None
            wav = pipeline.speak(bundle, str(text), language=str(language or ""), voice=str(voice or ""), reference=clip,
                                 reference_text=str(reference_text or ""), steps=int(steps), guidance=float(guidance), speed=float(speed),
                                 seed=int(seed), progress=lambda i, n: ctx.progress(i, n, "speak"), cancel=ctx.check_cancelled)
    except OmniVoiceError as exc:
        raise g.UserError(str(exc)) from None
    ctx.log.info("omnivoice: %.1f s of speech", wav.shape[0] / rate)
    return {"audio": g.AudioValue(torch.from_numpy(wav).float().reshape(1, 1, -1).contiguous(), rate)}
