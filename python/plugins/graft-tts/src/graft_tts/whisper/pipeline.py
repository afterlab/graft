"""Whisper speech to text through transformers' own Whisper classes and its speech-recognition pipeline (no openai-whisper
package). Long audio is cut into blocks at quiet moments so a cancel and the progress bar act between blocks; inside a block
the pipeline's 30 s windows with a stride do the rest."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

RATE = 16000
BLOCK_SECONDS = 120.0  # one pipeline call; blocks are cut at the quietest 50 ms near this length (a 5 minute clip is 3 blocks)
WINDOW_SECONDS = 24.0  # segment timestamps: one window per clip piece, 14 to 30 s long (block_edges keeps the last under 1.25x)
SENTENCE_END = tuple(".?!" + chr(0x2026) + chr(0x3002) + chr(0xFF1F) + chr(0xFF01))


def load_model(folder: Path, dtype: torch.dtype):
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(str(folder), dtype=dtype, local_files_only=True)
    return model.eval()


def to_mono_16k(waveform: torch.Tensor, rate: int) -> np.ndarray:
    """[B, C, S] or [C, S] float samples -> mono float32 at 16 kHz (band-limited resampling by FFT)."""
    w = waveform.detach().float().cpu()
    if w.ndim == 3:
        if w.shape[0] != 1:
            raise ValueError(f"Whisper takes one audio clip, got a batch of {w.shape[0]}")
        w = w[0]
    if w.ndim != 2 or w.shape[-1] < 1:
        raise ValueError(f"audio must be [channels, samples] with at least one sample, got {tuple(waveform.shape)}")
    mono = w.mean(dim=0)
    if rate != RATE:
        n_out = max(int(round(mono.numel() * RATE / rate)), 1)
        spec = torch.fft.rfft(mono)
        keep = min(spec.numel(), n_out // 2 + 1)
        out = torch.zeros(n_out // 2 + 1, dtype=spec.dtype)
        out[:keep] = spec[:keep]
        mono = torch.fft.irfft(out, n=n_out) * (n_out / mono.numel())
    return mono.clamp(-1.0, 1.0).numpy().astype(np.float32, copy=False)


def block_edges(wave: np.ndarray, block: float = BLOCK_SECONDS) -> list[int]:
    """Sample indices [0, ..., len] that cut the audio into blocks of about block seconds, each cut at the quietest 50 ms
    within 10 s before the nominal cut."""
    n, size, frame = len(wave), int(block * RATE), int(0.05 * RATE)
    edges = [0]
    while n - edges[-1] > size + size // 4:
        nominal = edges[-1] + size
        lo = nominal - 10 * RATE
        seg = np.abs(wave[lo:nominal])
        usable = len(seg) // frame * frame
        energy = seg[:usable].reshape(-1, frame).mean(axis=1)
        edges.append(lo + int(energy.argmin()) * frame + frame // 2)
    edges.append(n)
    return edges


def _end_of(words: list[dict], i: int, fallback: float) -> float:
    end = words[i].get("end")
    if end is None:
        end = words[i + 1]["start"] if i + 1 < len(words) else fallback
    return max(float(end), float(words[i]["start"]))


def clean_words(chunks: list[dict], offset: float, duration: float) -> list[dict]:
    """Pipeline word chunks -> [{"start", "end", "text"}] in seconds from the start of the whole audio; a missing end time
    becomes the next word's start (or the block's end)."""
    words = []
    for c in chunks:
        start, end = c["timestamp"]
        text = str(c["text"])
        if start is None or not text.strip():
            continue
        words.append({"start": float(start) + offset, "end": None if end is None else float(end) + offset, "text": text.strip()})
    for i, w in enumerate(words):
        w["end"] = _end_of(words, i, offset + duration)
    return words


def group_words(words: list[dict], max_chars: int = 84, max_gap: float = 1.0) -> list[dict]:
    """Words -> cues: a cue ends after a sentence end, when adding the next word would pass max_chars, or at a pause longer than
    max_gap seconds. Every cue keeps its words."""
    cues: list[dict] = []
    cur: list[dict] = []

    def flush() -> None:
        if cur:
            cues.append({"start": round(cur[0]["start"], 3), "end": round(cur[-1]["end"], 3), "text": " ".join(w["text"] for w in cur),
                         "words": [{"start": round(w["start"], 3), "end": round(w["end"], 3), "text": w["text"]} for w in cur]})
            cur.clear()

    for w in words:
        if cur:
            length = sum(len(x["text"]) + 1 for x in cur) + len(w["text"])
            if (max_chars > 0 and length > max_chars) or w["start"] - cur[-1]["end"] > max_gap:
                flush()
        cur.append(w)
        if w["text"].endswith(SENTENCE_END):
            flush()
    flush()
    return cues


def clean_segments(chunks: list[dict], offset: float, duration: float) -> list[dict]:
    """Pipeline segment chunks -> cues (a missing end time is the next start, or the block's end; no time past the block's end)."""
    segs = [c for c in chunks if c["timestamp"][0] is not None and str(c["text"]).strip()]
    cues = []
    for i, c in enumerate(segs):
        start, end = c["timestamp"]
        if end is None:
            end = segs[i + 1]["timestamp"][0] if i + 1 < len(segs) else duration
        start = min(float(start), duration)
        end = min(max(float(end), start), duration)
        cues.append({"start": round(start + offset, 3), "end": round(end + offset, 3), "text": str(c["text"]).strip()})
    return cues


def transcribe(model: Any, folder: Path, wave: np.ndarray, *, device: torch.device, dtype: torch.dtype, language: str, task: str,
               timestamps: str, max_chars: int, beams: int, batch_size: int, progress: Callable[[int, int], None],
               cancel: Callable[[], None]) -> list[dict]:
    """The cues of the whole audio. timestamps: "segment" (Whisper's own segments) or "word" (words grouped into cues, word
    times kept in each cue)."""
    from transformers import AutoTokenizer, WhisperFeatureExtractor, pipeline

    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
    extractor = WhisperFeatureExtractor.from_pretrained(str(folder), local_files_only=True)
    pipe = pipeline("automatic-speech-recognition", model=model, tokenizer=tokenizer, feature_extractor=extractor, device=device, dtype=dtype, ignore_warning=True)
    kwargs: dict[str, Any] = {"task": task, "num_beams": max(int(beams), 1)}
    if language and language.lower() != "auto":
        kwargs["language"] = language
    step = max(int(batch_size), 1)
    if timestamps != "word":
        # Whisper's own segments come from one 30 s window at a time: the pipeline's chunk merge drops the segment times inside
        # its chunks (a 5 minute clip came out as cues of over 100 s). Windows of at most 30 s are cut at quiet moments and
        # decoded step at a time; the progress bar moves per group.
        edges = block_edges(wave, WINDOW_SECONDS)
        pieces = list(zip(edges, edges[1:]))
        cues: list[dict] = []
        for i in range(0, len(pieces), step):
            cancel()
            progress(i, len(pieces))
            group = pieces[i:i + step]
            outs = pipe([{"raw": wave[a:b], "sampling_rate": RATE} for a, b in group], batch_size=step, return_timestamps=True,
                        generate_kwargs=kwargs)
            for (a, b), out in zip(group, outs):
                cues += clean_segments(out.get("chunks", []), a / RATE, (b - a) / RATE)
        progress(len(pieces), len(pieces))
        return cues
    edges = block_edges(wave)
    words: list[dict] = []
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        cancel()
        progress(i, len(edges) - 1)
        block = {"raw": wave[a:b], "sampling_rate": RATE}
        out = pipe(block, chunk_length_s=30, stride_length_s=5, batch_size=step, return_timestamps="word", generate_kwargs=kwargs)
        words += clean_words(out.get("chunks", []), a / RATE, (b - a) / RATE)
    progress(len(edges) - 1, len(edges) - 1)
    return group_words(words, max_chars)
