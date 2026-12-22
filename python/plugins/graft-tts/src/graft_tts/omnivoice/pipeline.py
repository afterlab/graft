"""OmniVoice generation: the prompt (style tokens, text, reference codes, a masked target), the masked decoding (a few steps that each fill in the
most confident positions of all eight codebooks, with guidance against an unconditioned pass), long text in pieces, and the clean-up of the
decoded sound. Follows k2-fsa/OmniVoice (Apache-2.0) models/omnivoice.py (_prepare_inference_inputs, _generate_iterative,
_generate_chunked, create_voice_clone_prompt, _post_process_audio)."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import graft as g
import numpy as np
import torch
from graft_core.toolkit.sampling import cfg_mix

from . import audio as clean
from . import text as tx
from .config import (CHUNK_SECONDS, CHUNK_THRESHOLD_SECONDS, FADE_SECONDS, LAYER_PENALTY, PAD_SECONDS, POSITION_TEMPERATURE, T_SHIFT, OmniVoiceError)
from .languages import resolve_language
from .loader import Bundle

log = logging.getLogger(__name__)

MIN_REFERENCE_SECONDS = 0.5  # after the silence in it is cut
LONG_REFERENCE_SECONDS = 20.0  # the authors advise 3 to 10 s; longer is slow and clones worse
FALLBACK_REF_TEXT, FALLBACK_REF_FRAMES = "Nice to meet you.", 25  # the speed of speech assumed when there is no reference


@dataclass
class Reference:
    codes: torch.Tensor  # [codebooks, T]
    text: str
    rms: float  # of the clip before it was brought up to a usable level


def to_mono(waveform: torch.Tensor, rate: int, want: int) -> torch.Tensor:
    """An Audio value's [B, C, S] to one mono waveform [S] at `want` Hz (first batch item, channels averaged)."""
    from graft_core.toolkit import audio as dsp

    w = waveform[0].float().mean(dim=0)
    return w if int(rate) == want else dsp.resample_sinc(w, int(rate), want)


@torch.inference_mode()
def prepare_reference(b: Bundle, wave: torch.Tensor, text: str) -> Reference:
    """A clip (mono, at the codec's rate) and its transcript as reference codes: brought up to a usable level (the original level is kept
    for the output), silence cut, trimmed to whole codec frames, the transcript closed with a full stop."""
    rate, hop = b.codec.sample_rate, b.codec.cfg.hop_length
    w = wave.float().cpu().numpy()
    rms = float(np.sqrt(np.mean(w ** 2))) if w.size else 0.0
    if 0 < rms < 0.1:
        w = w * (0.1 / rms)
    w = clean.remove_silence(w, rate, mid_sil=200, lead_sil=100, trail_sil=200)
    if w.shape[0] < MIN_REFERENCE_SECONDS * rate:
        raise OmniVoiceError("the reference clip has less than half a second of speech in it: use a clean clip of 3 to 10 seconds")
    if w.shape[0] / rate > LONG_REFERENCE_SECONDS:
        log.warning("the reference clip is %.0f s long; 3 to 10 s clones better and runs faster", w.shape[0] / rate)
    w = w[: w.shape[0] - w.shape[0] % hop]
    dev = g.module_device(b.codec)
    codes = b.codec.encode(torch.from_numpy(w).to(dev, torch.float32)[None, None])[0]
    return Reference(codes.cpu(), tx.add_punctuation(text), rms)


def estimate_tokens(b: Bundle, text: str, ref_text: str | None, ref_frames: int | None, speed: float = 1.0) -> int:
    """How many codec frames the text takes, by the speed of the reference (a standard sentence at a standard speed without one)."""
    if ref_frames is None or not ref_text:
        ref_text, ref_frames = FALLBACK_REF_TEXT, FALLBACK_REF_FRAMES
    est = tx.estimate_duration(text, ref_text, ref_frames)
    if speed > 0 and speed != 1.0:
        est = est / speed
    return max(1, int(est))


def prompt_ids(b: Bundle, text: str, target_len: int, *, ref: Reference | None, lang: str | None, instruct: str | None, denoise: bool = True
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """[1, codebooks, L] ids and [L] audio mask: style tokens, the text between its markers, the reference codes, then target_len masks."""
    cfg, tok = b.cfg, b.tokenizer
    style = ("<|denoise|>" if denoise and ref is not None else "")
    style += f"<|lang_start|>{lang or 'None'}<|lang_end|><|instruct_start|>{instruct or 'None'}<|instruct_end|>"
    style_ids = torch.tensor(tok(style), dtype=torch.long)
    full = tx.combine_text(text, ref.text if ref is not None else None)
    text_ids = torch.tensor(tx.tokenize_with_marks(f"<|text_start|>{full}<|text_end|>", tok), dtype=torch.long)
    parts = [style_ids.repeat(cfg.codebooks, 1), text_ids.repeat(cfg.codebooks, 1)]
    if ref is not None:
        parts.append(ref.codes.long())
    parts.append(torch.full((cfg.codebooks, target_len), cfg.mask_id, dtype=torch.long))
    ids = torch.cat(parts, dim=1)[None]
    audio_start = ids.shape[2] - target_len - (ref.codes.shape[1] if ref is not None else 0)
    mask = torch.zeros(ids.shape[2], dtype=torch.bool)
    mask[audio_start:] = True
    return ids, mask


def time_steps(steps: int, t_shift: float) -> list[float]:
    t = torch.linspace(0.0, 1.0, steps + 1)
    return (t_shift * t / (1 + (t_shift - 1) * t)).tolist()


def unmask_schedule(target_len: int, codebooks: int, steps: int) -> list[int]:
    """How many of the target's positions (all codebooks together) are filled in at each step."""
    ts = time_steps(steps, T_SHIFT)
    total = target_len * codebooks
    left, plan = total, []
    for s in range(steps):
        n = left if s == steps - 1 else min(math.ceil(total * (ts[s + 1] - ts[s])), left)
        plan.append(int(n))
        left -= int(n)
    return plan


def gumbel(x: torch.Tensor, temperature: float, generator: torch.Generator) -> torch.Tensor:
    scaled = x / temperature
    u = torch.rand(scaled.shape, generator=generator).to(scaled.device)
    return scaled + -torch.log(-torch.log(u + 1e-10) + 1e-10)


def predict(c: torch.Tensor, u: torch.Tensor | None, guidance: float, mask_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The most likely code and its log-probability at every position, from the conditioned logits (and the unconditioned ones for guidance)."""
    cl = torch.log_softmax(c, dim=-1)
    if u is not None and guidance != 0:
        cl = torch.log_softmax(cfg_mix(cl, torch.log_softmax(u, dim=-1), guidance + 1.0, from_cond=True), dim=-1)  # cl + guidance * (cl - ul)
    cl[..., mask_id] = -math.inf
    best = cl.max(dim=-1)
    return best.indices, best.values


@torch.inference_mode()
def generate_tokens(b: Bundle, text: str, target_len: int, *, ref: Reference | None, lang: str | None, instruct: str | None, steps: int,
                    guidance: float, generator: torch.Generator, on_step: Callable[[], None] | None = None,
                    cancel: Callable[[], None] | None = None) -> torch.Tensor:
    """The audio codes [codebooks, target_len] of one text, filled in over `steps` passes."""
    cfg, net = b.cfg, b.net
    dev = g.module_device(net)
    ids, amask = prompt_ids(b, text, target_len, ref=ref, lang=lang, instruct=instruct)
    n, length, t = (2 if guidance != 0 else 1), ids.shape[2], target_len
    batch_ids = torch.full((n, cfg.codebooks, length), cfg.mask_id, dtype=torch.long, device=dev)
    batch_mask = torch.zeros((n, length), dtype=torch.bool, device=dev)
    attn = torch.zeros((n, 1, length, length), dtype=torch.bool, device=dev)
    batch_ids[0], batch_mask[0], attn[0] = ids[0].to(dev), amask.to(dev), True
    if n == 2:  # the unconditioned pass sees the target only; its padding reads itself
        batch_ids[1, :, :t], batch_mask[1, :t] = ids[0, :, -t:].to(dev), amask[-t:].to(dev)
        attn[1, :, :t, :t] = True
        if length > t:
            pad = torch.arange(t, length, device=dev)
            attn[1, :, pad, pad] = True
    tokens = torch.full((cfg.codebooks, t), cfg.mask_id, dtype=torch.long, device=dev)
    layer = torch.arange(cfg.codebooks, device=dev).view(-1, 1)
    plan = unmask_schedule(t, cfg.codebooks, steps)
    for step in range(steps):
        if cancel:
            cancel()
        hidden = net.hidden(batch_ids, batch_mask, attn)
        cond = net.logits(hidden[0:1, length - t:length]).float()[0]
        uncond = net.logits(hidden[1:2, :t]).float()[0] if n == 2 else None
        if plan[step] > 0:
            pred, score = predict(cond, uncond, guidance, cfg.mask_id)
            score = gumbel(score - layer * LAYER_PENALTY, POSITION_TEMPERATURE, generator)
            score = score.masked_fill(tokens != cfg.mask_id, -math.inf)
            pick = score.flatten().topk(plan[step]).indices
            flat = tokens.flatten()
            flat[pick] = pred.flatten()[pick]
            tokens = flat.view(cfg.codebooks, t)
            batch_ids[0, :, length - t:length] = tokens
            if n == 2:
                batch_ids[1, :, :t] = tokens
        if on_step:
            on_step()
    return tokens


def decode(b: Bundle, codes: torch.Tensor) -> np.ndarray:
    dev = g.module_device(b.codec)
    return b.codec.decode(codes.to(dev)[None])[0, 0].float().cpu().numpy()


def speak(b: Bundle, text: str, *, language: str = "", voice: str = "", reference: torch.Tensor | None = None, reference_text: str = "",
          steps: int = 32, guidance: float = 2.0, speed: float = 1.0, seed: int = 0, progress: Callable[[int, int], None] | None = None,
          cancel: Callable[[], None] | None = None) -> np.ndarray:
    """Speech for `text`: [S] float32 at the codec's rate (24 kHz). `reference` is a mono clip at that rate and needs its transcript."""
    text = str(text).strip()
    if not text:
        raise OmniVoiceError("there is no text to speak")
    lang = resolve_language(language)
    instruct = tx.resolve_instruct(voice, use_zh=bool(tx.ZH_RE.search(text)))
    ref = None
    if reference is not None:
        if not str(reference_text).strip():
            raise OmniVoiceError("a reference clip needs its transcript in reference_text (what the clip says, word for word)")
        ref = prepare_reference(b, reference, reference_text)
    elif str(reference_text).strip():
        raise OmniVoiceError("reference_text is the transcript of a reference clip: connect the clip too")
    rate, frame_rate = b.codec.sample_rate, b.codec.frame_rate
    generator = torch.Generator().manual_seed(int(seed) % (2 ** 63))
    ref_frames = ref.codes.shape[1] if ref is not None else None
    total = estimate_tokens(b, text, ref.text if ref else None, ref_frames, speed)

    pieces: list[tuple[str, int, Reference | None]]
    if total <= CHUNK_THRESHOLD_SECONDS * frame_rate:
        pieces = [(text, total, ref)]
    else:  # long text: sentences in pieces of about CHUNK_SECONDS, each in the voice of the reference (of the first piece when there is none)
        per_char = total / len(text)
        chunks = tx.chunk_text(text, int(CHUNK_SECONDS * frame_rate / per_char), min_chunk_len=3)
        pieces = [(c, estimate_tokens(b, c, ref.text if ref else None, ref_frames, speed), ref) for c in chunks]
    done, count = 0, steps * len(pieces)

    def tick() -> None:
        nonlocal done
        done += 1
        if progress:
            progress(done, count)

    parts: list[np.ndarray] = []
    first: Reference | None = None
    for i, (chunk, length, chunk_ref) in enumerate(pieces):
        if ref is None and i > 0:
            chunk_ref = first
            length = estimate_tokens(b, chunk, first.text, first.codes.shape[1], speed)
        codes = generate_tokens(b, chunk, length, ref=chunk_ref, lang=lang, instruct=instruct, steps=steps, guidance=guidance,
                                generator=generator, on_step=tick, cancel=cancel)
        if ref is None and i == 0:
            first = Reference(codes.cpu(), chunk, 0.0)
        parts.append(decode(b, codes))
    wave = clean.cross_fade(parts, rate) if len(parts) > 1 else parts[0]
    return finish(wave, rate, ref.rms if ref is not None else None)


def finish(wave: np.ndarray, rate: int, ref_rms: float | None) -> np.ndarray:
    """Cut long silences, bring the level to the reference's (or the peak to 0.5 without one), fade and pad the ends."""
    wave = clean.remove_silence(wave, rate, mid_sil=500, lead_sil=100, trail_sil=100)
    if wave.shape[0] == 0:
        raise OmniVoiceError("the model made no speech this time: try another seed, or longer text")
    if ref_rms is not None and ref_rms < 0.1:
        wave = wave * (ref_rms / 0.1)
    elif ref_rms is None:
        peak = float(np.abs(wave).max())
        if peak > 1e-6:
            wave = wave / peak * 0.5
    return clean.fade_and_pad(wave, rate, pad=PAD_SECONDS, fade=FADE_SECONDS)
