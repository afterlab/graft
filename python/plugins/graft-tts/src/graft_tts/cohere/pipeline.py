"""Cohere Transcribe 2.0 speech to text through transformers' own classes: transcription in blocks, word times from the model's alignment
heads, and the timing of a text the user already has. Long audio is cut at quiet moments into pieces of at most 30 s (the model takes 35 s),
so the progress bar moves and a cancel stops between groups of pieces."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Callable

import graft as g
import numpy as np
import torch

from graft_tts.cohere import ctc
from graft_tts.whisper.pipeline import RATE, WINDOW_SECONDS, block_edges, group_words, to_mono_16k

__all__ = ["LANGUAGES", "MODES", "RATE", "align_text", "cue_text", "load_model", "to_mono_16k", "transcribe"]

LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
MODES = ["verbatim", "clean"]
MIN_DETECT_SECONDS = 4.0  # the card: under 4 s the language is detected weakly, so the user names it


@functools.cache
def model_class() -> type:
    """transformers' model whose `device` is where it computes. `generate` makes its start and stop token tensors there; asked of a
    parameter, a model whose blocks are streamed to a small card says CPU, and the tokens would land away from the inputs."""
    from transformers import CohereAsrV2ForConditionalGeneration

    class GraftCohereAsrV2(CohereAsrV2ForConditionalGeneration):
        @property
        def device(self) -> torch.device:
            return g.module_device(self)

    return GraftCohereAsrV2


def load_model(folder: Path, dtype: torch.dtype):
    """The model with its processor (feature extractor, tokenizer and the alignment tokenizer) as `model.graft_processor`."""
    from transformers import AutoProcessor

    model = model_class().from_pretrained(str(folder), dtype=dtype, local_files_only=True).eval()
    model.graft_processor = AutoProcessor.from_pretrained(str(folder), local_files_only=True)
    return model


def language_code(language: str) -> str | None:
    """"auto" (or empty) is None, which makes the model detect the language; anything else must be one of its 14."""
    if not language or language.lower() == "auto":
        return None
    if language not in LANGUAGES:
        raise ValueError(f"language {language!r} is not one of Cohere Transcribe's: {', '.join(LANGUAGES)}")
    return language


def _time_words(processor: Any, texts: Any, logits: Any, attention_mask: torch.Tensor, language: Any, audio_chunk_index: Any = None):
    """processor.align_word_timestamps with the CTC functions of ctc.py (the method asks for torchaudio; its wrapped function does not)."""
    ctc.install()
    align = type(processor).align_word_timestamps
    align = getattr(align, "__wrapped__", align)
    return align(processor, texts, logits, attention_mask, language, audio_chunk_index=audio_chunk_index)


@torch.inference_mode()
def alignment_logits(model: Any, inputs: Any) -> Any:
    """The word timestamp and word boundary heads' logits of the features in `inputs` (one encoder pass)."""
    head = model.config.alignment_head_config
    encoded = model.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"],
                                  output_hidden_states=[head.word_timestamp_layer + 1, head.word_boundary_layer + 1])
    return model.get_alignment_logits(encoded, inputs["input_features"], inputs["attention_mask"])


def unspaced(language: str | None, text: str) -> bool:
    """Whether this text is written without spaces between words (Chinese and Japanese, named or, with language auto, guessed from the script)."""
    from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as module

    return language in module._NO_SPACE_LANGS or (language is None and module._is_chinese_or_japanese_script(text))


def cue_text(cues: list[dict], language: str | None) -> str:
    """All the cues' text in one string: joined by a space, or by nothing for text written without spaces."""
    texts = [c["text"] for c in cues]
    return ("" if unspaced(language, "".join(texts)) else " ").join(texts)


def words_of(processor: Any, text: str, language: str | None, chunks: list[dict], offset: float) -> list[dict]:
    """The words of `text` with their times, from what the processor timed (`chunks`, [{"text", "timestamp": (start, end)}]), shifted by offset s.

    The processor times only the words that have labels in the timing head. A word without any (punctuation on its own, a character the head
    has no class for: in Japanese some of the text) stays in the text, glued to the word before it (to the next at the start); a word with
    labels the audio did not reach is not part of the result. Chinese and Japanese are timed token by token and a character can be several
    byte tokens: tokens are joined until the characters are whole, so that no cue starts or ends inside one."""
    no_space = unspaced(language, text)
    words = processor._map_to_ctc_labels(text, no_space)
    pieces = processor.tokenizer.tokenize(text) if no_space else [w for w, _ in words]
    labelled = [i for i, (_, labels) in enumerate(words) if labels]
    timed = dict(zip(labelled, chunks))  # the first len(chunks) labelled words are the timed ones
    units: list[dict] = []
    pending: list[str] = []
    for i, piece in enumerate(pieces):
        if i in timed:
            start, end = timed[i]["timestamp"]
            units.append({"start": float(start) + offset, "end": float(end) + offset, "pieces": [*pending, piece]})
            pending = []
        elif not words[i][1]:
            (units[-1]["pieces"] if units else pending).append(piece)

    def join(parts: list[str]) -> str:
        return processor.tokenizer.convert_tokens_to_string(parts) if no_space else " ".join(parts)

    broken = chr(0xFFFD)
    out: list[dict] = []
    for unit in units:
        if out and no_space and broken in join(out[-1]["pieces"]):
            out[-1]["pieces"] += unit["pieces"]
            out[-1]["end"] = unit["end"]
        else:
            out.append(unit)
    return [{"start": u["start"], "end": u["end"], "text": join(u["pieces"]).strip()} for u in out]


def transcribe(model: Any, wave: np.ndarray, *, device: torch.device, dtype: torch.dtype, language: str, mode: str, timestamps: str,
               max_chars: int, beams: int, batch_size: int, progress: Callable[[int, int], None], cancel: Callable[[], None],
               warn: Callable[[str], None] = lambda _: None) -> list[dict]:
    """The cues of the whole audio. timestamps "word": the words timed by the model, grouped into cues (each keeps its words); "none":
    one cue per piece of audio, with the piece's start and end."""
    lang = language_code(language)
    if lang is None and len(wave) < MIN_DETECT_SECONDS * RATE:
        raise ValueError(f"the audio is under {MIN_DETECT_SECONDS:.0f} s long, too short to detect its language: set the language")
    processor = model.graft_processor
    edges = block_edges(wave, WINDOW_SECONDS)
    pieces = list(zip(edges, edges[1:]))
    step = max(int(batch_size), 1)
    beams = max(int(beams), 1)
    cues: list[dict] = []
    words: list[dict] = []
    for first in range(0, len(pieces), step):
        cancel()
        progress(first, len(pieces))
        group = pieces[first:first + step]
        inputs = processor.apply_transcription_request([wave[a:b] for a, b in group], language=lang, transcript_mode=mode).to(device, dtype=dtype)
        # The model's own fused way (generate with return_alignment_logits, one encoder pass) is not used: it builds its special-token
        # tensors on the model's device, which is the CPU while blocks are streamed to a small card, and it needs greedy decoding.
        out = model.generate(**inputs, num_beams=beams)
        texts = [t.strip() for t in processor.decode(out, skip_special_tokens=True)]
        if timestamps != "word":
            cues += [{"start": round(a / RATE, 3), "end": round(b / RATE, 3), "text": t} for (a, b), t in zip(group, texts) if t]
            continue
        timed = _time_words(processor, texts, alignment_logits(model, inputs), inputs["attention_mask"], [lang] * len(texts))
        for (a, _), text, result in zip(group, texts, timed):
            words += words_of(processor, text, lang, result["chunks"], a / RATE)
            if result["unaligned_words"] or result["alignment_error"]:
                warn(f"words without a time near {a / RATE:.1f} s: {result['alignment_error'] or len(result['unaligned_words'])}")
    progress(len(pieces), len(pieces))
    if timestamps != "word":
        return cues
    cues = group_words(words, max_chars)
    for cue in cues:  # tokens of Chinese and Japanese are timed one by one: their cue text has no spaces
        if unspaced(lang, cue["text"]):
            cue["text"] = "".join(w["text"] for w in cue["words"])
    return cues


def align_text(model: Any, wave: np.ndarray, text: str, *, device: torch.device, dtype: torch.dtype, language: str, max_chars: int,
               batch_size: int, progress: Callable[[int, int], None], cancel: Callable[[], None]) -> tuple[list[dict], list[str], str | None]:
    """Times a text the user has against the audio: (cues with their words, the words that got no time, what went wrong or None).
    The processor cuts long audio into overlapping 35 s chunks; the heads run on a few chunks at a time and the text is aligned across all."""
    lang = language_code(language)
    processor = model.graft_processor
    features = processor(audio=[wave])
    features = {"input_features": features["input_features"], "attention_mask": features["attention_mask"]} | {"audio_chunk_index": features["audio_chunk_index"]}
    rows = features["input_features"].shape[0]
    step = max(int(batch_size), 1)
    parts = []
    for first in range(0, rows, step):
        cancel()
        progress(first, rows)
        piece = {k: features[k][first:first + step].to(device, dtype=dtype if k == "input_features" else None) for k in ("input_features", "attention_mask")}
        parts.append(alignment_logits(model, piece))
    progress(rows, rows)
    frames = max(p.word_timestamp_logits.shape[1] for p in parts)
    pad = lambda x, n: torch.nn.functional.pad(x, (0, 0, 0, n - x.shape[1]))  # noqa: E731
    boundary = [p.word_boundary_logits for p in parts]
    spectro = max(b.shape[1] for b in boundary)
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

    merged = CohereAsrV2AlignmentLogits(word_timestamp_logits=torch.cat([pad(p.word_timestamp_logits, frames) for p in parts]),
                                        word_boundary_logits=torch.cat([pad(b, spectro) for b in boundary]))
    result = _time_words(processor, text, merged, features["attention_mask"].to(merged.word_timestamp_logits.device), lang,
                         audio_chunk_index=features["audio_chunk_index"])
    cues = group_words(words_of(processor, text, lang, result["chunks"], 0.0), max_chars)
    for cue in cues:
        if unspaced(lang, cue["text"]):
            cue["text"] = "".join(w["text"] for w in cue["words"])
    return cues, [w["text"] for w in result["unaligned_words"]], result["alignment_error"]
