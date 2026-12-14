"""Text to speech for one request: split, phonemise, cut into pieces of at most 510 phonemes, run the model, join."""

from __future__ import annotations

import re
from dataclasses import dataclass

import graft as g
import torch

from .model import MAX_PHONEMES, SAMPLE_RATE, KModel

_VOICE = re.compile(r"^[a-z]{2}_[a-z0-9]+$")
# Voice prefixes whose language misaki's English rules can read: American (a) and British (b).
ENGLISH = {"a": False, "b": True}
_WATERFALL = ("!.?…", ":;", ",—")
_BUMPS = {")", "”"}


@dataclass
class VoiceMix:
    names: list[str]
    weights: list[float]
    british: bool


def parse_voice(spec: str) -> VoiceMix:
    """`af_heart`, or a blend: `af_heart,af_bella` (equal) or `af_heart:0.7,af_bella:0.3` (weights, normalised)."""
    names: list[str] = []
    weights: list[float] = []
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        name, _, w = part.partition(":")
        name = name.strip()
        if not _VOICE.match(name):
            raise g.UserError(f"'{name}' is not a Kokoro voice name (like af_heart or bm_george)")
        try:
            weight = float(w) if w.strip() else 1.0
        except ValueError:
            raise g.UserError(f"the weight '{w}' of voice {name} is not a number") from None
        if weight <= 0:
            raise g.UserError(f"the weight of voice {name} must be above 0")
        names.append(name)
        weights.append(weight)
    if not names:
        raise g.UserError("name at least one voice, e.g. af_heart")
    langs = {n[0] for n in names}
    bad = sorted(langs - set(ENGLISH))
    if bad:
        raise g.Unsupported(f"voices starting with {', '.join(bad)} need a grapheme-to-phoneme front end that is not part of Graft "
                            "(it would need GPL code); the English voices (af_, am_, bf_, bm_) work")
    if len(langs) > 1:
        raise g.UserError("blend American (a) and British (b) voices separately: they use different pronunciation lists")
    total = sum(weights)
    return VoiceMix(names, [w / total for w in weights], ENGLISH[names[0][0]])


def _ps(tokens) -> str:
    return "".join((t.phonemes or "") + (" " if t.whitespace else "") for t in tokens).strip()


def _split_point(tokens, next_len: int) -> int:
    """Where to cut the tokens so far: after the last sentence end, else clause end, else comma, that fits."""
    for marks in _WATERFALL:
        z = next((i for i, t in reversed(list(enumerate(tokens))) if (t.phonemes or "") in set(marks)), None)
        if z is None:
            continue
        z += 1
        if z < len(tokens) and (tokens[z].phonemes or "") in _BUMPS:
            z += 1
        if next_len - len(_ps(tokens[:z])) <= MAX_PHONEMES:
            return z
    return len(tokens)


def pieces(tokens):
    """Phoneme strings of at most 510 characters, cut at punctuation where possible."""
    held: list = []
    count = 0
    for t in tokens:
        t.phonemes = t.phonemes or ""
        nxt = t.phonemes + (" " if t.whitespace else "")
        if count + len(nxt.rstrip()) > MAX_PHONEMES:
            z = _split_point(held, count + len(nxt.rstrip()))
            if _ps(held[:z]):
                yield _ps(held[:z])
            held = held[z:]
            count = len(_ps(held))
            if not held:
                nxt = nxt.lstrip()
        held.append(t)
        count += len(nxt)
    if _ps(held):
        yield _ps(held)


def synthesize(model: KModel, g2p, packs: list[torch.Tensor], weights: list[float], text: str, *, speed: float, pause: float,
               seed: int, cancel=None) -> tuple[torch.Tensor, str]:
    """Float32 samples [N] at 24 kHz and the phoneme text."""
    voice = sum(p * w for p, w in zip(packs, weights))
    paragraphs = [p for p in re.split(r"\n+", text) if p.strip()]
    if not paragraphs:
        raise g.UserError("the text is empty")
    chunks: list[torch.Tensor] = []
    phoneme_lines: list[str] = []
    gap = torch.zeros(int(round(pause * SAMPLE_RATE)))
    devices = [model.device] if model.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed) % (2**63))
        for paragraph in paragraphs:
            _, tokens = g2p(paragraph)
            for ps in pieces(tokens):
                if cancel is not None:
                    cancel()
                ref_s = voice[len(ps) - 1]
                audio = model(ps, ref_s, speed).cpu()
                if chunks and gap.numel():
                    chunks.append(gap)
                chunks.append(audio)
                phoneme_lines.append(ps)
    if not chunks:
        raise g.UserError("nothing to say: the text has no words Kokoro can read")
    return torch.cat(chunks), "\n".join(phoneme_lines)
