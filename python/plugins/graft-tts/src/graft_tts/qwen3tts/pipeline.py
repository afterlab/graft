"""Qwen3-TTS generation: prompt building (Base voice clone, CustomVoice, VoiceDesign), the talker / code predictor sampling loop,
reference voice preparation and decoding with streamed chunks. Follows QwenLM/Qwen3-TTS (Apache-2.0) `generate`."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .loader import Bundle, Qwen3TTSError
from .net import KVCache, speaker_mel

log = logging.getLogger(__name__)

SAMPLE_RATE = 24000
FRAME_RATE = 12.5
MAX_REFERENCE_SECONDS = 30
MIN_NEW_TOKENS = 2  # upstream: the stop token is not allowed in the first two steps


@dataclass
class Sampling:
    do_sample: bool = True
    temperature: float = 0.9
    top_k: int = 50
    top_p: float = 1.0
    repetition_penalty: float = 1.05
    sub_do_sample: bool = True
    sub_temperature: float = 0.9
    sub_top_k: int = 50
    sub_top_p: float = 1.0
    max_new_tokens: int = 4096


@dataclass
class Voice:
    """A reference voice: the speaker encoder's x-vector, and for in-context cloning the reference codes and transcript."""

    spk_embedding: torch.Tensor  # [D]
    ref_code: torch.Tensor | None = None  # [T, 16] long
    ref_text: str = ""


# ---------------------------------------------------------------- sampling


def process_and_sample(logits: torch.Tensor, *, do_sample: bool, temperature: float, top_k: int, top_p: float,
                       generator: torch.Generator | None) -> torch.Tensor:
    """One token [1, 1] from float logits [1, V] (temperature, then top-k, then top-p, as transformers' warpers)."""
    if not do_sample:
        return logits.argmax(dim=-1, keepdim=True)
    if temperature != 1.0:
        logits = logits / temperature
    if top_k and top_k > 0:
        k = min(top_k, logits.shape[-1])
        logits = logits.masked_fill(logits < torch.topk(logits, k)[0][..., -1, None], float("-inf"))
    if top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=False)
        remove = sorted_logits.softmax(dim=-1).cumsum(dim=-1) <= (1 - top_p)
        remove[..., -1:] = False
        logits = logits.masked_fill(remove.scatter(1, idx, remove), float("-inf"))
    return torch.multinomial(F.softmax(logits, dim=-1), 1, generator=generator)


# ---------------------------------------------------------------- reference voice


def to_mono_24k(waveform: torch.Tensor, rate: int) -> torch.Tensor:
    """An Audio value's [B, C, S] to one mono 24 kHz waveform [S] (first batch item, channels averaged)."""
    from .audio import resample

    w = waveform[0].float().mean(dim=0)
    return resample(w, int(rate), SAMPLE_RATE)


def _mel_filters() -> torch.Tensor:
    from .audio import mel_filters

    return mel_filters(SAMPLE_RATE, 1024, 128, 0.0, 12000.0)


@torch.inference_mode()
def make_voice(b: Bundle, wave24: torch.Tensor, ref_text: str, x_vector_only: bool) -> Voice:
    if b.speaker_encoder is None:
        raise Qwen3TTSError("this model has no speaker encoder: voice cloning needs a Base model")
    secs = wave24.shape[0] / SAMPLE_RATE
    if secs < 0.5:
        raise Qwen3TTSError("the reference clip is shorter than half a second")
    if secs < 3.0:
        log.warning("the reference clip is %.1f s; 3 s or more clones the voice better", secs)
    if secs > MAX_REFERENCE_SECONDS:
        log.warning("the reference clip is %.0f s; only the first %d s are read", secs, MAX_REFERENCE_SECONDS)
        wave24 = wave24[: MAX_REFERENCE_SECONDS * SAMPLE_RATE]
    wave24 = wave24.to(b.device, torch.float32)
    mel = speaker_mel(wave24, _mel_filters())
    spk = b.speaker_encoder(mel)[0].to(b.dtype)
    code = None
    if not x_vector_only:
        if not ref_text.strip():
            raise Qwen3TTSError("write what the reference clip says in reference_text, or switch on x_vector_only")
        code = encode_codes(b, wave24)
    return Voice(spk, code, ref_text.strip())


@torch.inference_mode()
def encode_codes(b: Bundle, wave24: torch.Tensor) -> torch.Tensor:
    """The speech tokenizer's codes [frames, 16] of a 24 kHz mono waveform [S] (Mimi, first 16 of 32 codebooks)."""
    out = b.mimi.encode(wave24.float()[None, None].to(b.device), return_dict=True)
    frames = -(-wave24.shape[0] // b.codec.hop)
    return out.audio_codes[0, : b.codec.valid_quantizers, :frames].transpose(0, 1).contiguous()


# ---------------------------------------------------------------- prompt


def encode_text(b: Bundle, text: str) -> torch.Tensor:
    return b.tokenizer(text, return_tensors="pt").input_ids.to(b.device)


def assistant_text(text: str) -> str:
    return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"


def _codec_ids(b: Bundle, ids: list[int]) -> torch.Tensor:
    return b.talker.codec_embed(torch.tensor([ids], device=b.device))


def build_prompt(b: Bundle, text: str, *, language: str, speaker: str = "", instruct: str = "", voice: Voice | None = None,
                 non_streaming: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The talker's prefill embeddings [1, L, D], the trailing text embeddings [1, Tt, D] added one per step, and the pad embedding."""
    cfg, tk, dev = b.cfg, b.talker, b.device
    ids = encode_text(b, assistant_text(text))
    if ids.shape[1] < 9:
        raise Qwen3TTSError("there is no text to speak")

    lang = (language or "auto").lower()
    if lang != "auto" and lang not in cfg.languages:
        raise Qwen3TTSError(f"unsupported language {language!r}; use auto or one of {', '.join(sorted(cfg.languages))}")
    spk = (speaker or "").lower()
    if voice is None and spk:
        if spk not in cfg.speakers:
            raise Qwen3TTSError(f"unknown speaker {speaker!r}; this model has {', '.join(sorted(cfg.speakers)) or 'none'}")
    language_id = None if lang == "auto" else cfg.languages[lang]
    dialect = cfg.dialects.get(spk, False) if spk else False
    if lang in ("chinese", "auto") and dialect:
        language_id = cfg.languages[str(dialect)]

    tts_bos, tts_eos, tts_pad = tk.text_embed(torch.tensor([[cfg.tts_bos, cfg.tts_eos, cfg.tts_pad]], device=dev)).chunk(3, dim=1)

    if language_id is None:
        prefill = [cfg.codec_nothink, cfg.codec_think_bos, cfg.codec_think_eos]
    else:
        prefill = [cfg.codec_think, cfg.codec_think_bos, language_id, cfg.codec_think_eos]
    codec_a = _codec_ids(b, prefill)
    codec_b = _codec_ids(b, [cfg.codec_pad, cfg.codec_bos])
    if voice is not None:
        speaker_embed = voice.spk_embedding.view(1, 1, -1)
    elif spk:
        speaker_embed = tk.codec_embed(torch.tensor(cfg.speakers[spk], device=dev)).view(1, 1, -1)
    else:
        speaker_embed = None
    codec_in = torch.cat([codec_a, codec_b] if speaker_embed is None else [codec_a, speaker_embed, codec_b], dim=1)

    parts = []
    if instruct.strip():
        parts.append(tk.text_embed(encode_text(b, f"<|im_start|>user\n{instruct.strip()}<|im_end|>\n")))
    role = tk.text_embed(ids[:, :3])
    pads = torch.cat((tts_pad.expand(-1, codec_in.shape[1] - 2, -1), tts_bos), dim=1) + codec_in[:, :-1]
    prompt = torch.cat((role, pads), dim=1)

    if voice is not None and voice.ref_code is not None:
        ref_ids = encode_text(b, f"<|im_start|>assistant\n{voice.ref_text}<|im_end|>\n")[:, 3:-2]
        icl, trailing = _icl_prompt(b, ids[:, 3:-5], ref_ids, voice.ref_code, tts_pad, tts_eos, non_streaming)
        parts += [prompt, icl]
    else:
        first = tk.text_embed(ids[:, 3:4]) + codec_in[:, -1:]
        prompt = torch.cat([prompt, first], dim=1)
        if non_streaming:
            prompt = prompt[:, :-1]
            body = torch.cat((tk.text_embed(ids[:, 3:-5]), tts_eos), dim=1)
            body = body + _codec_ids(b, [cfg.codec_pad] * body.shape[1])
            parts += [prompt, body, tts_pad + _codec_ids(b, [cfg.codec_bos])]
            trailing = tts_pad
        else:
            parts.append(prompt)
            trailing = torch.cat((tk.text_embed(ids[:, 4:-5]), tts_eos), dim=1)
    return torch.cat(parts, dim=1), trailing, tts_pad


def _icl_prompt(b: Bundle, text_ids, ref_ids, ref_code, tts_pad, tts_eos, non_streaming):
    tk, cfg = b.talker, b.cfg
    text_embed = torch.cat([tk.text_embed(torch.cat([ref_ids, text_ids], dim=-1)), tts_eos], dim=1)
    cols = [tk.codec_embed(ref_code[:, :1])]
    cols += [tk.code_predictor.model.codec_embedding[i - 1](ref_code[:, i : i + 1]) for i in range(1, cfg.code_groups)]
    codec_embed = torch.cat(cols, dim=1).sum(1).unsqueeze(0)
    codec_embed = torch.cat([_codec_ids(b, [cfg.codec_bos]), codec_embed], dim=1)
    t_len, c_len = text_embed.shape[1], codec_embed.shape[1]
    if non_streaming:
        icl = text_embed + _codec_ids(b, [cfg.codec_pad] * t_len)
        return torch.cat([icl, codec_embed + tts_pad], dim=1), tts_pad
    if t_len > c_len:
        return text_embed[:, :c_len] + codec_embed, text_embed[:, c_len:]
    return torch.cat([text_embed] + [tts_pad] * (c_len - t_len), dim=1) + codec_embed, tts_pad


# ---------------------------------------------------------------- generation


@torch.inference_mode()
def generate_codes(b: Bundle, prompt: torch.Tensor, trailing: torch.Tensor, tts_pad: torch.Tensor, s: Sampling, generator: torch.Generator,
                   *, on_frame: Callable[[int, torch.Tensor], None] | None = None, cancel: Callable[[], None] | None = None) -> torch.Tensor:
    """The talker loop: codes [frames, 16] (the stop frame excluded). One frame is 80 ms."""
    cfg, tk = b.cfg, b.talker
    pred = tk.code_predictor
    groups, eos, vocab = cfg.code_groups, cfg.codec_eos, cfg.talker.vocab
    cache = KVCache(cfg.talker.layers)
    hidden = tk.model.run(prompt, cache)[:, -1:]
    logits = tk.codec_head(hidden)[:, -1].float()
    suppress = torch.zeros(vocab, dtype=torch.bool, device=prompt.device)
    suppress[vocab - 1024 : vocab] = True
    suppress[eos] = False
    seen = torch.zeros(vocab, dtype=torch.bool, device=prompt.device)
    frames: list[torch.Tensor] = []
    for step in range(s.max_new_tokens):
        if cancel is not None:
            cancel()
        lg = logits
        if s.repetition_penalty != 1.0:
            pen = torch.where(lg < 0, lg * s.repetition_penalty, lg / s.repetition_penalty)
            lg = torch.where(seen[None], pen, lg)
        lg = lg.masked_fill(suppress[None], float("-inf"))
        if step < MIN_NEW_TOKENS:
            lg[:, eos] = float("-inf")
        tok = process_and_sample(lg, do_sample=s.do_sample, temperature=s.temperature, top_k=s.top_k, top_p=s.top_p, generator=generator)
        if int(tok) == eos:
            break
        seen[tok[0, 0]] = True
        embed0 = tk.codec_embed(tok)
        # codebooks 1..15 of this frame from the talker's hidden state and codebook 0
        pcache = KVCache(pred.cfg.layers)
        ph = pred.model.run(pred.project(torch.cat([hidden, embed0], dim=1)), pcache)[:, -1:]
        codes = []
        embeds = [embed0]
        for g in range(groups - 1):
            lgp = pred.lm_head[g](ph)[:, -1].float()
            ctok = process_and_sample(lgp, do_sample=s.sub_do_sample, temperature=s.sub_temperature, top_k=s.sub_top_k, top_p=s.sub_top_p,
                                      generator=generator)
            codes.append(ctok)
            emb = pred.model.codec_embedding[g](ctok)
            embeds.append(emb)
            if g < groups - 2:
                ph = pred.model.run(pred.project(emb), pcache)[:, -1:]
        frame = torch.cat([tok] + codes, dim=1)[0]
        frames.append(frame)
        if on_frame is not None:
            on_frame(len(frames), frame)
        nxt = torch.stack(embeds, dim=0).sum(0)
        nxt = nxt + (trailing[:, step : step + 1] if step < trailing.shape[1] else tts_pad)
        hidden = tk.model.run(nxt, cache)[:, -1:]
        logits = tk.codec_head(hidden)[:, -1].float()
    if not frames:
        raise Qwen3TTSError("the model stopped before producing any speech; try other text or another seed")
    return torch.stack(frames, dim=0)


class StreamDecoder:
    """Decodes frames as they arrive for the preview: the first chunk after `first` frames, then every `every` frames, each with up to
    25 frames of left context (the final audio is decoded again in one pass)."""

    def __init__(self, b: Bundle, emit: Callable[[torch.Tensor], None], first: int = 12, every: int = 25, left: int = 25):
        self.b, self.emit, self.first, self.every, self.left = b, emit, first, every, left
        self.frames: list[torch.Tensor] = []
        self.done = 0

    def push(self, frame: torch.Tensor) -> None:
        self.frames.append(frame)
        n = len(self.frames) - self.done
        if n >= (self.first if self.done == 0 else self.every):
            self._flush()

    def _flush(self) -> None:
        end, ctx = len(self.frames), min(self.left, self.done)
        codes = torch.stack(self.frames[self.done - ctx : end], dim=0).t()[None]
        wav = self.b.decoder(codes)[0, 0, ctx * self.b.codec.hop :]
        self.done = end
        self.emit(wav.float().cpu())

    def finish(self) -> None:
        if len(self.frames) > self.done:
            self._flush()


@torch.inference_mode()
def decode_codes(b: Bundle, codes: torch.Tensor, ref_code: torch.Tensor | None = None) -> torch.Tensor:
    """Waveform [S] at 24 kHz. With in-context cloning the reference codes are decoded in front and cut off again (upstream's rule)."""
    full = codes if ref_code is None else torch.cat([ref_code.to(codes.device), codes], dim=0)
    wav = b.decoder.chunked(full.t()[None])[0, 0].float().cpu()
    if ref_code is not None:
        wav = wav[int(ref_code.shape[0] / max(full.shape[0], 1) * wav.shape[0]) :]
    return wav


def speak(b: Bundle, text: str, *, language: str, speaker: str, instruct: str, voice: Voice | None, non_streaming: bool, s: Sampling,
          seed: int, on_audio: Callable[[torch.Tensor], None] | None = None, progress: Callable[[int, int], None] | None = None,
          cancel: Callable[[], None] | None = None) -> torch.Tensor:
    """Speech [S] at 24 kHz for one text (before any trimming)."""
    kind = b.cfg.kind
    if kind == "base" and voice is None:
        raise Qwen3TTSError("this is a Base model: connect a reference clip (voice cloning)")
    if kind == "custom_voice" and not speaker:
        raise Qwen3TTSError("this is a CustomVoice model: pick a speaker")
    if kind == "voice_design" and not instruct.strip():
        raise Qwen3TTSError("this is a VoiceDesign model: describe the voice in instruct")
    if kind != "base":
        voice = None
    if kind == "voice_design":
        speaker = ""
    if b.cfg.size == "0b6" and kind == "custom_voice":
        instruct = ""  # the 0.6B CustomVoice model does not take instructions (upstream drops them)
    if kind == "base":
        instruct, speaker = "", ""
    prompt, trailing, pad = build_prompt(b, text, language=language, speaker=speaker, instruct=instruct, voice=voice, non_streaming=non_streaming)
    estimate = int(min(s.max_new_tokens, max(40, len(text) * 1.3)))
    stream = StreamDecoder(b, on_audio) if on_audio is not None else None
    gen = torch.Generator(device=b.device).manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)

    def frame(n: int, f: torch.Tensor) -> None:
        if stream is not None:
            stream.push(f)
        if progress is not None:
            progress(min(n, estimate), estimate)

    codes = generate_codes(b, prompt, trailing, pad, s, gen, on_frame=frame, cancel=cancel)
    if stream is not None:
        stream.finish()
    if progress is not None:
        progress(estimate, estimate)
    return decode_codes(b, codes, voice.ref_code if voice is not None else None)
