"""Qwen3TTSSpeak: text to speech with Qwen3-TTS (12 Hz models): Base voice cloning, CustomVoice speakers, VoiceDesign from a description."""

from __future__ import annotations

from pathlib import Path

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_tts.qwen3tts import pipeline
from graft_tts.qwen3tts.loader import Qwen3TTSError, check_folder, load_bundle

# A folder with the Qwen3-TTS files is a `tts` model; the type (Base, CustomVoice, VoiceDesign) is read from its config.json.
g.model_rule("tts", folder=True, arch="qwen3_tts", config={"model_type": "qwen3_tts"},
             files=["config.json", "model.safetensors", "vocab.json", "merges.txt", "speech_tokenizer/model.safetensors"],
             description="Qwen3-TTS folder (config.json, model.safetensors, tokenizer files, speech_tokenizer/)")

LANGUAGES = ["auto", "english", "chinese", "german", "italian", "portuguese", "spanish", "japanese", "korean", "french", "russian"]
SPEAKERS = ["", "ryan", "aiden", "vivian", "serena", "uncle_fu", "dylan", "eric", "ono_anna", "sohee"]
TEXT_MODES = ["auto", "text first", "text with speech"]


def _device(ctx: g.Context) -> torch.device:
    return torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")


@g.node(
    id="Qwen3TTSSpeak",
    references=g.refs.spoken(sound="reference", said="reference_text"),
    version="1.0",
    title="Qwen3-TTS speak",
    category="audio/speech",
    keywords=["tts", "text to speech", "qwen3", "qwen", "voice clone", "voice cloning", "voice design", "custom voice", "speech", "narration"],
    description="Speak text with Qwen3-TTS (24 kHz, 12.5 Hz speech tokens, 10 languages). The folder decides the mode: Base clones the voice "
                "of a reference clip (3 s or more; with reference_text the model continues the clip, with x_vector_only it keeps only the "
                "speaker's timbre), CustomVoice speaks as one of 9 built-in speakers (the 1.7B model also takes an instruct line for style "
                "and emotion), VoiceDesign invents a voice from the description in instruct. The speech appears in the Audio preview as it "
                "is made (stream). Runs offline.",
    inputs=[
        In("model", "ModelDir<tts>", widget=g.w.model("tts")),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("language", "String", default="auto", choices=LANGUAGES, description="auto lets the model pick from the text."),
        In("reference", "Audio", optional=True, description="Base only: the voice to clone, a clean clip of 3 s or more."),
        In("reference_text", "String", default="", multiline=True, optional=True,
           description="Base only: what the reference clip says (needed unless x_vector_only is on)."),
        In("x_vector_only", "Bool", default=False, widget=g.w.toggle(),
           description="Base only: keep just the speaker's timbre from the reference, no transcript needed; the voice is less close."),
        In("speaker", "String", default="", choices=SPEAKERS, description="CustomVoice only: one of the 9 built-in speakers."),
        In("instruct", "String", default="", multiline=True, optional=True,
           description="CustomVoice (1.7B) and VoiceDesign: how the voice should sound, for example \"a calm older man, slow, warm\"."),
        In("temperature", "Float", default=0.9, min=0.05, max=2.0, step=0.05, widget=g.w.slider(), advanced=True),
        In("top_k", "Int", default=50, min=0, max=3000, step=1, advanced=True),
        In("top_p", "Float", default=1.0, min=0.0, max=1.0, step=0.01, advanced=True),
        In("repetition_penalty", "Float", default=1.05, min=1.0, max=2.0, step=0.01, advanced=True),
        In("subtalker_temperature", "Float", default=0.9, min=0.05, max=2.0, step=0.05, advanced=True,
           description="Temperature of the fine codebooks (codebooks 1 to 15)."),
        In("subtalker_top_k", "Int", default=50, min=0, max=2048, step=1, advanced=True),
        In("subtalker_top_p", "Float", default=1.0, min=0.0, max=1.0, step=0.01, advanced=True),
        In("greedy", "Bool", default=False, widget=g.w.toggle(), advanced=True, description="No sampling: always the most likely token."),
        In("max_new_tokens", "Int", default=4096, min=64, max=16384, step=64, advanced=True,
           description="Frames of speech, 12.5 per second (4096 is about 5.5 minutes)."),
        In("text_mode", "String", default="auto", choices=TEXT_MODES, advanced=True,
           description="text first: the whole text goes in before speech starts (CustomVoice and VoiceDesign default); "
                       "text with speech: the text is fed in step by step (Base default)."),
        In("stream", "Bool", default=True, widget=g.w.toggle(), advanced=True, description="Play the speech in the Audio preview while it is made."),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(), advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("audio", "Audio")],
    device="gpu", models=["model"],
    cache="memory",
)
def qwen3_tts_speak(ctx: g.Context, *, model, text, language, reference=None, reference_text="", x_vector_only, speaker, instruct="", temperature,
                    top_k, top_p, repetition_penalty, subtalker_temperature, subtalker_top_k, subtalker_top_p, greedy, max_new_tokens, text_mode,
                    stream, seed, residency: str = "auto") -> dict:
    if not str(text).strip():
        raise g.UserError("there is no text to speak")
    folder = Path(model.path)
    try:
        cfg = check_folder(folder)
        device = _device(ctx)
        entry = ctx.models.get(f"graft.tts.qwen3tts:{model.sha256 or folder}", arch="qwen3_tts", label=model.name or folder.name,
                               load=lambda: load_bundle(folder), residency=residency)
        sampling = pipeline.Sampling(
            do_sample=not greedy, temperature=float(temperature), top_k=int(top_k), top_p=float(top_p), repetition_penalty=float(repetition_penalty),
            sub_do_sample=not greedy, sub_temperature=float(subtalker_temperature), sub_top_k=int(subtalker_top_k),
            sub_top_p=float(subtalker_top_p), max_new_tokens=int(max_new_tokens))
        non_streaming = {"auto": cfg.kind != "base", "text first": True, "text with speech": False}[text_mode]
        with ctx.models.use(entry, device=device):
            bundle = entry.module
            voice = None
            if cfg.kind == "base":
                if reference is None:
                    raise g.UserError("this is a Base model: connect a reference clip to clone")
                voice = pipeline.make_voice(bundle, pipeline.to_mono_24k(reference.waveform, reference.sample_rate), str(reference_text or ""),
                                            bool(x_vector_only))

            def emit(pcm: torch.Tensor) -> None:
                ctx.audio_chunk("audio", pcm, pipeline.SAMPLE_RATE)

            wav = pipeline.speak(bundle, str(text), language=language, speaker=speaker, instruct=str(instruct or ""), voice=voice,
                                 non_streaming=non_streaming, s=sampling, seed=int(seed), on_audio=emit if stream else None,
                                 progress=lambda i, n: ctx.progress(i, n, "speak"), cancel=ctx.check_cancelled)
    except Qwen3TTSError as exc:
        raise g.UserError(str(exc)) from None
    ctx.log.info("qwen3-tts %s %s: %.1f s of speech", cfg.size, cfg.kind, wav.shape[0] / pipeline.SAMPLE_RATE)
    out = torch.from_numpy(np.ascontiguousarray(wav.numpy(), dtype=np.float32)).reshape(1, 1, -1)
    return {"audio": g.AudioValue(out, pipeline.SAMPLE_RATE)}
