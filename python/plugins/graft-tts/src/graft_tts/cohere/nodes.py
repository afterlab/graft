"""CohereTranscribe and CohereAlignText: speech to text and text-to-audio timing with Cohere Transcribe 2.0 (and its Nano) through transformers."""

from __future__ import annotations

import json
from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_tts.cohere import pipeline

# A folder with the Cohere files is an stt model of arch cohere_stt (the config says cohere_asr_v2; Whisper's rule asks for whisper).
g.model_rule("stt", folder=True, arch="cohere_stt", config={"model_type": "cohere_asr_v2"},
             files=["config.json", "model.safetensors", "processor_config.json", "tokenizer.json", "alignment_tokenizer/tokenizer.json"],
             description="Cohere Transcribe folder (config.json, model.safetensors, tokenizer and processor files, alignment_tokenizer/)")

SPOKEN = ["auto", *pipeline.LANGUAGES]
KNOWN = ["Arabic", "German", "Greek", "English", "Spanish", "French", "Italian", "Japanese", "Korean", "Dutch", "Polish", "Portuguese", "Vietnamese", "Chinese"]


def _model(ctx: g.Context, model, residency: str):
    folder = Path(model.path)
    device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    entry = ctx.models.get(f"graft.tts.cohere:{model.sha256 or folder}:{dtype}", arch="cohere_stt", label=model.name or folder.name,
                           load=lambda: pipeline.load_model(folder, dtype), residency=residency)
    return entry, device, dtype


def _wave(audio):
    try:
        return pipeline.to_mono_16k(audio.waveform, int(audio.sample_rate))
    except ValueError as exc:
        raise g.UserError(str(exc)) from None


def _cue_outputs(cues: list[dict]) -> dict:
    return {"cues": json.dumps(cues, ensure_ascii=False), "segments": [c["text"] for c in cues],
            "starts": [float(c["start"]) for c in cues], "ends": [float(c["end"]) for c in cues]}


@g.node(
    id="CohereTranscribe",
    version="1.0",
    title="Cohere speech to text",
    category="audio/speech",
    keywords=["stt", "speech to text", "transcribe", "transcription", "cohere", "subtitles", "captions", "asr", "word timestamps", "nano"],
    description="Transcribe speech with Cohere Transcribe 2.0 or its Nano (14 languages: " + ", ".join(KNOWN) + "). Language auto detects it per piece of "
                "audio (under 4 s of audio, name the language instead). Mode verbatim keeps fillers and repetitions, clean removes them. "
                "Timestamps word times every word with the model's own alignment heads and groups the words into cues (a cue ends at a sentence "
                "end, at a pause over one second or at max_chars); none gives one cue per piece of audio of 14 to 30 s. Outputs are the Whisper "
                "node's: cues is the JSON string the subtitle nodes read; segments, starts and ends hold one entry per cue for a Map node. Runs offline.",
    inputs=[
        In("model", "ModelDir<stt>", widget=g.w.model("stt")),
        In("audio", "Audio"),
        In("language", "String", default="auto", choices=SPOKEN, description="Spoken language, or auto to detect it."),
        In("mode", "String", default="verbatim", choices=pipeline.MODES, description="verbatim keeps disfluencies; clean removes them."),
        In("timestamps", "String", default="word", choices=["none", "word"]),
        In("max_chars", "Int", default=84, min=0, max=400, step=1, advanced=True,
           description="Longest cue in characters when timestamps is word; 0 = no limit."),
        In("beams", "Int", default=1, min=1, max=8, step=1, advanced=True, description="Beam search width; 1 is greedy."),
        In("batch_size", "Int", default=8, min=1, max=32, step=1, advanced=True, description="Pieces of audio (up to 30 s each) decoded together."),
        g.residency_input(),
    ],
    outputs=[Out("text", "String"), Out("cues", "String"), Out("segments", "List<String>"), Out("starts", "List<Float>"), Out("ends", "List<Float>")],
    device="gpu", models=["model"],
    cache="memory",
)
def cohere_transcribe(ctx: g.Context, *, model, audio, language, mode, timestamps, max_chars, beams, batch_size, residency: str = "auto") -> dict:
    wave = _wave(audio)
    entry, device, dtype = _model(ctx, model, residency)
    with ctx.models.use(entry, device=device):
        try:
            cues = pipeline.transcribe(entry.module, wave, device=device, dtype=dtype, language=language, mode=mode, timestamps=timestamps,
                                       max_chars=int(max_chars), beams=int(beams), batch_size=int(batch_size),
                                       progress=lambda i, n: ctx.progress(i, n, "transcribe"), cancel=ctx.check_cancelled, warn=ctx.log.warning)
        except ValueError as exc:
            raise g.UserError(str(exc)) from None
    ctx.log.info("%.1f s of audio, %d cues", wave.shape[0] / pipeline.RATE, len(cues))
    return {"text": pipeline.cue_text(cues, pipeline.language_code(language)), **_cue_outputs(cues)}


@g.node(
    id="CohereAlignText",
    version="1.0",
    title="Cohere align text",
    category="audio/speech",
    keywords=["forced alignment", "align", "lyrics", "karaoke", "subtitles", "captions", "word timestamps", "cohere", "timing"],
    description="Time a text you already have against its audio with Cohere Transcribe's alignment heads: every word gets a start and an end "
                "(10 ms steps), grouped into cues like the speech to text node. Words the audio does not reach, or that cannot be timed, are "
                "listed in unaligned (the text may not match the audio). Works on long audio. Language auto guesses Chinese and Japanese by "
                "script (their text is timed piece by piece, not word by word). Runs offline.",
    inputs=[
        In("model", "ModelDir<stt>", widget=g.w.model("stt")),
        In("audio", "Audio"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt(), description="What is said, in the order it is said."),
        In("language", "String", default="auto", choices=SPOKEN),
        In("max_chars", "Int", default=84, min=0, max=400, step=1, advanced=True, description="Longest cue in characters; 0 = no limit."),
        In("batch_size", "Int", default=8, min=1, max=32, step=1, advanced=True, description="Pieces of audio (35 s each) run together."),
        g.residency_input(),
    ],
    names_in=[],
    outputs=[Out("cues", "String"), Out("segments", "List<String>"), Out("starts", "List<Float>"), Out("ends", "List<Float>"), Out("unaligned", "List<String>")],
    device="gpu", models=["model"],
    cache="memory",
)
def cohere_align_text(ctx: g.Context, *, model, audio, text, language, max_chars, batch_size, residency: str = "auto") -> dict:
    if not text.strip():
        raise g.UserError("Cohere align text needs the text to time")
    wave = _wave(audio)
    entry, device, dtype = _model(ctx, model, residency)
    with ctx.models.use(entry, device=device):
        try:
            cues, unaligned, error = pipeline.align_text(entry.module, wave, text.strip(), device=device, dtype=dtype, language=language,
                                                         max_chars=int(max_chars), batch_size=int(batch_size),
                                                         progress=lambda i, n: ctx.progress(i, n, "align"), cancel=ctx.check_cancelled)
        except ValueError as exc:
            raise g.UserError(str(exc)) from None
    if error:
        ctx.log.warning("%s", error)
    ctx.log.info("%.1f s of audio, %d cues, %d unaligned words", wave.shape[0] / pipeline.RATE, len(cues), len(unaligned))
    return {**_cue_outputs(cues), "unaligned": unaligned}
