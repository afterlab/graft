"""VoxCPM2Speak: text to speech with VoxCPM2 (48 kHz, 30 languages): plain, voice design from a description, cloning from a clip with
optional style, and "ultimate" cloning that continues the clip from its transcript."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_tts.voxcpm import pipeline
from graft_tts.voxcpm.config import VoxCPMError
from graft_tts.voxcpm.loader import check_folder, load_bundle

# A folder with VoxCPM2's files is a `tts` model of its own arch (its config.json says architecture voxcpm2).
g.model_rule("tts", folder=True, arch="voxcpm2", config={"architecture": "voxcpm2"}, files=["config.json", "model.safetensors", "tokenizer.json"],
             description="VoxCPM2 folder (config.json, model.safetensors, audiovae.pth, tokenizer files)")


def _device(ctx: g.Context) -> torch.device:
    return torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")


@g.node(
    id="VoxCPM2Speak",
    references=g.refs.spoken(sound="reference", said="reference_text"),
    version="1.0",
    title="VoxCPM2 speak",
    category="audio/speech",
    keywords=["tts", "text to speech", "voxcpm", "voxcpm2", "openbmb", "voice clone", "voice cloning", "voice design", "style", "speech",
              "multilingual", "48 kHz", "narration"],
    description="Speak text with VoxCPM2 (48 kHz, 30 languages and Chinese dialects, no language setting needed). With nothing else wired it "
                "speaks in a voice of its own; a voice description (\"a young woman, gentle and sweet voice\") designs one. A reference clip "
                "clones its voice, and the description then steers the style (\"slightly faster, cheerful tone\"). With the clip's transcript "
                "in reference_text the model continues the clip: the closest clone. The speech appears in the Audio preview as it is made "
                "(stream). Runs offline.",
    inputs=[
        In("model", "ModelDir<tts>", widget=g.w.model("tts")),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("voice", "String", default="", multiline=True, optional=True,
           description="Voice design (no reference) or style control (with a reference): gender, age, tone, emotion, pace."),
        In("reference", "Audio", optional=True, description="A clip of the voice to clone (a few seconds of clean speech)."),
        In("reference_text", "String", default="", multiline=True, optional=True,
           description="What the reference clip says, word for word: the model then continues the clip (ultimate cloning)."),
        In("cfg", "Float", default=2.0, min=1.0, max=10.0, step=0.1, widget=g.w.slider(),
           description="Guidance: higher follows the text and the description more closely."),
        In("steps", "Int", default=10, min=1, max=100, step=1, description="Diffusion steps per 0.16 s of speech."),
        In("stream", "Bool", default=True, widget=g.w.toggle(), advanced=True,
           description="Play the speech in the Audio preview while it is made. Off: a run that does not stop by itself is tried again "
                       "with the next seed (up to three times), as the authors' code does."),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(), advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("audio", "Audio")],
    device="gpu", models=["model"],
    cache="memory",
)
def voxcpm2_speak(ctx: g.Context, *, model, text, voice="", reference=None, reference_text="", cfg, steps, stream, seed,
                  residency: str = "auto") -> dict:
    if not str(text).strip():
        raise g.UserError("there is no text to speak")
    folder = Path(model.path)
    try:
        check_folder(folder)
        device = _device(ctx)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        entry = ctx.models.get(f"graft.tts.voxcpm2:{model.sha256 or folder}:{dtype}", arch="voxcpm2", label=model.name or folder.name,
                               load=lambda: load_bundle(folder, dtype), residency=residency)
        with ctx.models.use(entry, device=device):
            bundle = entry.module
            rate = bundle.cfg.vae.out_sample_rate
            clip = None
            if reference is not None:
                clip = pipeline.to_mono(reference.waveform, reference.sample_rate, bundle.cfg.vae.sample_rate)
            elif str(reference_text or "").strip():
                raise g.UserError("reference_text is the transcript of a reference clip: connect the clip too")

            def emit(pcm: torch.Tensor) -> None:
                ctx.stream("audio", g.AudioValue(pcm.reshape(1, 1, -1), rate))

            wav = pipeline.speak(bundle, str(text), voice=str(voice or ""), reference=clip, reference_text=str(reference_text or ""),
                                 cfg_value=float(cfg), steps=int(steps), seed=int(seed), on_audio=emit if stream else None,
                                 progress=lambda i, n: ctx.progress(i, n, "speak"), cancel=ctx.check_cancelled)
    except VoxCPMError as exc:
        raise g.UserError(str(exc)) from None
    ctx.log.info("voxcpm2: %.1f s of speech", wav.shape[0] / rate)
    return {"audio": g.AudioValue(wav.float().reshape(1, 1, -1).contiguous(), rate)}
