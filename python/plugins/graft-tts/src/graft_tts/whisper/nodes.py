"""WhisperTranscribe: speech to text with OpenAI Whisper (large-v3-turbo files) through transformers."""

from __future__ import annotations

import json
from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_tts.whisper import pipeline

# A folder with the Whisper files is an stt model of arch whisper_stt.
# The config says whisper: other transformers folders (Florence-2, for one) ship the same four files.
g.model_rule("stt", folder=True, arch="whisper_stt", config={"model_type": "whisper"},
             files=["config.json", "model.safetensors", "preprocessor_config.json", "tokenizer.json"],
             description="Whisper folder (config.json, model.safetensors, tokenizer and preprocessor files)")

LANGUAGES = ["auto", "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi",
             "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te",
             "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr",
             "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk",
             "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su"]


@g.node(
    id="WhisperTranscribe",
    version="1.0",
    title="Whisper speech to text",
    category="audio/speech",
    keywords=["stt", "speech to text", "transcribe", "transcription", "whisper", "subtitles", "captions", "asr", "dictation"],
    description="Transcribe speech with Whisper (large-v3-turbo files). Timestamps: segment gives Whisper's own segments, word times "
                "every word and groups the words into cues (a cue ends at a sentence end, at a pause over one second or at max_chars). "
                "cues is the JSON string the subtitle nodes read (Save subtitles, Add soft subtitles); segments, starts and ends hold one "
                "entry per cue for a Map node. Language auto detects it per 30 s window; translate renders speech in another language "
                "as English (the turbo model was not trained for it; use the full large-v3 files for translation). Runs offline.",
    inputs=[
        In("model", "ModelDir<stt>", widget=g.w.model("stt")),
        In("audio", "Audio"),
        In("language", "String", default="auto", choices=LANGUAGES, description="Spoken language, or auto to detect it."),
        In("task", "String", default="transcribe", choices=["transcribe", "translate"]),
        In("timestamps", "String", default="segment", choices=["segment", "word"]),
        In("max_chars", "Int", default=84, min=0, max=400, step=1, advanced=True,
           description="Longest cue in characters when timestamps is word; 0 = no limit."),
        In("beams", "Int", default=1, min=1, max=8, step=1, advanced=True, description="Beam search width; 1 is greedy."),
        In("batch_size", "Int", default=8, min=1, max=32, step=1, advanced=True, description="30 s windows decoded together."),
        g.residency_input(),
    ],
    outputs=[Out("text", "String"), Out("cues", "String"), Out("segments", "List<String>"), Out("starts", "List<Float>"),
             Out("ends", "List<Float>")],
    device="gpu", models=["model"],
    cache="memory",
)
def whisper_transcribe(ctx: g.Context, *, model, audio, language, task, timestamps, max_chars, beams, batch_size, residency: str = "auto") -> dict:
    folder = Path(model.path)
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    try:
        wave = pipeline.to_mono_16k(audio.waveform, int(audio.sample_rate))
    except ValueError as exc:
        raise g.UserError(str(exc)) from None
    entry = ctx.models.get(f"graft.tts.whisper:{model.sha256 or folder}:{dtype}", arch="whisper_stt", label=model.name or folder.name,
                           load=lambda: pipeline.load_model(folder, dtype), residency=residency)
    with ctx.models.use(entry, device=device):
        cues = pipeline.transcribe(entry.module, folder, wave, device=device, dtype=dtype, language=language, task=task, timestamps=timestamps,
                                   max_chars=int(max_chars), beams=int(beams), batch_size=int(batch_size),
                                   progress=lambda i, n: ctx.progress(i, n, "transcribe"), cancel=ctx.check_cancelled)
    ctx.log.info("%.1f s of audio, %d cues", wave.shape[0] / pipeline.RATE, len(cues))
    return {"text": " ".join(c["text"] for c in cues), "cues": json.dumps(cues, ensure_ascii=False), "segments": [c["text"] for c in cues],
            "starts": [float(c["start"]) for c in cues], "ends": [float(c["end"]) for c in cues]}
