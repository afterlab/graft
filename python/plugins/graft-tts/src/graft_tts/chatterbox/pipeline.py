"""Chatterbox in Graft: load a model folder, build the voice conditioning from a reference clip, generate speech.

Three variants share one pipeline and are told apart by the files in the folder:
  english       ve + t3_cfg + s3gen + tokenizer.json            T3 0.5B Llama, 10-step S3Gen, classifier-free guidance
  turbo         ve + t3_turbo_v1 + s3gen_meanflow + GPT-2 vocab  350M GPT-2 T3, two-step S3Gen, paralinguistic tags
  multilingual  ve + t3_mtl23ls_v3 + s3gen + grapheme tokenizer  23 languages
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from .audio import integrated_loudness, resample
from .models.s3gen import S3GEN_SR, S3Gen
from .models.s3gen.const import S3GEN_SIL
from .models.s3tokenizer import S3_SR, S3_TOKEN_RATE, drop_invalid_tokens
from .models.t3 import T3
from .models.t3.modules.cond_enc import T3Cond
from .models.t3.modules.t3_config import T3Config
from .models.tokenizers import EnTokenizer, MTLTokenizer
from .models.voice_encoder import VoiceEncoder

log = logging.getLogger(__name__)

SAMPLE_RATE = S3GEN_SR
MAX_SPEECH_TOKENS = 1000  # upstream's cap for one utterance (about 40 s)

LANGUAGES = {
    "ar": "Arabic", "da": "Danish", "de": "German", "el": "Greek", "en": "English", "es": "Spanish", "fi": "Finnish", "fr": "French",
    "he": "Hebrew", "hi": "Hindi", "it": "Italian", "ja": "Japanese", "ko": "Korean", "ms": "Malay", "nl": "Dutch", "no": "Norwegian",
    "pl": "Polish", "pt": "Portuguese", "ru": "Russian", "sv": "Swedish", "sw": "Swahili", "tr": "Turkish", "zh": "Chinese",
}

FILES = {
    "english": ["ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "tokenizer.json"],
    "turbo": ["ve.safetensors", "t3_turbo_v1.safetensors", "s3gen_meanflow.safetensors", "vocab.json", "merges.txt"],
    "multilingual": ["ve.safetensors", "t3_mtl23ls_v3.safetensors", "s3gen.safetensors", "grapheme_mtl_merged_expanded_v1.json"],
}


class ChatterboxError(ValueError):
    """A problem the user can fix (missing file, reference too short)."""


def detect_variant(folder: Path) -> str:
    if (folder / "t3_turbo_v1.safetensors").is_file():
        return "turbo"
    if (folder / "t3_mtl23ls_v3.safetensors").is_file():
        return "multilingual"
    if (folder / "t3_cfg.safetensors").is_file():
        return "english"
    raise ChatterboxError("not a Chatterbox folder: none of t3_cfg.safetensors, t3_turbo_v1.safetensors or t3_mtl23ls_v3.safetensors is there")


def punc_norm(text: str, variant: str) -> str:
    """Upstream's text clean-up for text that comes from people or language models."""
    if len(text) == 0:
        return "You need to add some text for me to talk."
    if text[0].islower():
        text = text[0].upper() + text[1:]
    text = " ".join(text.split())
    pairs = [("…", ", "), (":", ","), ("—", "-"), ("–", "-"), (" ,", ","), ("“", '"'), ("”", '"'), ("‘", "'"), ("’", "'")]
    if variant != "turbo":
        pairs = [("...", ", ")] + pairs + [(" - ", ", "), (";", ", ")]
    for old, new in pairs:
        text = text.replace(old, new)
    text = text.rstrip(" ")
    enders = {".", "!", "?", "-", ","} | ({"、", "，", "。", "？", "！"} if variant == "multilingual" else set())
    if not any(text.endswith(p) for p in enders):
        text += "."
    return text


def split_text(text: str, limit: int = 300) -> list[str]:
    """Pieces of at most about `limit` characters, cut after sentence ends (one piece when the text is short)."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return [text]
    sentences = re.split(r"(?<=[.!?。！？])\s+", text)
    pieces, cur = [], ""
    for s in sentences:
        if cur and len(cur) + 1 + len(s) > limit:
            pieces.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        pieces.append(cur)
    return pieces


@dataclass
class Conditionals:
    """What a reference voice gives T3 (speaker embedding, speech prompt tokens, emotion) and S3Gen (prompt tokens, mels, x-vector)."""

    t3: T3Cond
    gen: dict

    def to(self, device) -> "Conditionals":
        self.t3 = self.t3.to(device=device)
        self.gen = {k: (v.to(device=device) if torch.is_tensor(v) else v) for k, v in self.gen.items()}
        return self

    @classmethod
    def load(cls, path: Path) -> "Conditionals":
        raw = torch.load(path, map_location="cpu", weights_only=True)
        return cls(T3Cond(**raw["t3"]), raw["gen"])


class Bundle(nn.Module):
    """The networks of one Chatterbox folder; the tokenizer is a plain attribute."""

    def __init__(self, variant: str, ve: VoiceEncoder, t3: T3, s3gen: S3Gen, tokenizer):
        super().__init__()
        self.variant, self.tokenizer = variant, tokenizer
        self.ve, self.t3, self.s3gen = ve, t3, s3gen

    @property
    def device(self) -> torch.device:
        return next(self.t3.parameters()).device


def _need(folder: Path, names: list[str]) -> None:
    missing = [n for n in names if not (folder / n).is_file()]
    if missing:
        raise ChatterboxError("missing in the model folder: " + ", ".join(missing))


def t3_config(variant: str) -> T3Config:
    if variant == "english":
        return T3Config.english_only()
    if variant == "multilingual":
        return T3Config.multilingual()
    hp = T3Config(text_tokens_dict_size=50276)  # turbo: GPT-2 medium backbone, no position embeddings of its own
    hp.llama_config_name = "GPT2_medium"
    hp.speech_tokens_dict_size = 6563
    hp.input_pos_emb = None
    hp.speech_cond_prompt_len = 375
    hp.use_perceiver_resampler = False
    hp.emotion_adv = False
    return hp


def load_bundle(folder: Path) -> Bundle:
    variant = detect_variant(folder)
    _need(folder, FILES[variant])
    ve = VoiceEncoder()
    ve.load_state_dict(load_file(str(folder / "ve.safetensors")))
    t3 = T3(t3_config(variant))
    t3.load_state_dict(load_file(str(folder / FILES[variant][1])))
    if variant == "turbo":
        del t3.tfmr.wte  # the speech and text embeddings are T3's own
    s3gen = S3Gen(meanflow=variant == "turbo")
    state = load_file(str(folder / FILES[variant][2]))
    result = s3gen.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if k not in S3Gen.ignore_state_dict_missing]
    if missing or result.unexpected_keys:
        raise ChatterboxError(f"S3Gen weights do not fit: missing {missing[:3]}, unexpected {list(result.unexpected_keys)[:3]}")
    if variant == "english":
        tokenizer = EnTokenizer(str(folder / "tokenizer.json"))
    elif variant == "multilingual":
        tokenizer = MTLTokenizer(str(folder / "grapheme_mtl_merged_expanded_v1.json"))
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(folder))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    bundle = Bundle(variant, ve, t3, s3gen, tokenizer)
    return bundle.eval().requires_grad_(False)


def mono_24k(waveform: torch.Tensor, sample_rate: int) -> np.ndarray:
    """An Audio value's [B, C, S] to one mono 24 kHz waveform (first batch item, channels averaged)."""
    w = waveform[0].float().mean(dim=0)
    return resample(w, int(sample_rate), SAMPLE_RATE).numpy()


@torch.inference_mode()
def prepare_conditionals(bundle: Bundle, wav24: np.ndarray, *, exaggeration: float, normalize_loudness: bool = True) -> Conditionals:
    """The voice from a reference clip. Turbo reads up to 15 s for T3 and needs more than 5 s; the others read 6 s."""
    device, turbo = bundle.device, bundle.variant == "turbo"
    if turbo and len(wav24) / SAMPLE_RATE <= 5.0:
        raise ChatterboxError("Turbo needs a reference clip longer than 5 seconds")
    if len(wav24) < SAMPLE_RATE // 2:
        raise ChatterboxError("the reference clip is shorter than half a second")
    if turbo and normalize_loudness:
        try:
            gain = 10.0 ** ((-27 - integrated_loudness(wav24, SAMPLE_RATE)) / 20.0)
            if math.isfinite(gain) and gain > 0.0:
                wav24 = wav24 * gain
        except ValueError as exc:
            log.warning("loudness normalisation skipped: %s", exc)
    ref16 = resample(torch.from_numpy(np.ascontiguousarray(wav24, dtype=np.float32)), SAMPLE_RATE, S3_SR).numpy()
    gen = bundle.s3gen.embed_ref(wav24[: 10 * SAMPLE_RATE], SAMPLE_RATE, device=device)
    tokens = None
    if plen := bundle.t3.hp.speech_cond_prompt_len:
        tokens, _ = bundle.s3gen.tokenizer.forward([ref16[: (15 if turbo else 6) * S3_SR]], max_len=plen)
        tokens = torch.atleast_2d(tokens).to(device)
    ve_embed = torch.from_numpy(bundle.ve.embeds_from_wavs([ref16], sample_rate=S3_SR)).mean(dim=0, keepdim=True).to(device)
    t3 = T3Cond(speaker_emb=ve_embed, cond_prompt_speech_tokens=tokens, emotion_adv=exaggeration * torch.ones(1, 1, 1)).to(device=device)
    return Conditionals(t3, gen)


def with_exaggeration(conds: Conditionals, exaggeration: float, device) -> Conditionals:
    t = conds.t3
    return Conditionals(T3Cond(speaker_emb=t.speaker_emb, cond_prompt_speech_tokens=t.cond_prompt_speech_tokens,
                               emotion_adv=exaggeration * torch.ones(1, 1, 1)).to(device=device), conds.gen)


@torch.inference_mode()
def _speak_piece(bundle: Bundle, conds: Conditionals, text: str, *, language: str | None, cfg_weight: float, temperature: float,
                 top_p: float, min_p: float, top_k: int, repetition_penalty: float, generator: torch.Generator, cancel) -> torch.Tensor:
    t3, device, variant = bundle.t3, bundle.device, bundle.variant
    text = punc_norm(text, variant)
    if variant == "turbo":
        ids = bundle.tokenizer(text, return_tensors="pt", padding=True, truncation=True).input_ids.to(device)
        tokens = t3.inference_turbo(t3_cond=conds.t3, text_tokens=ids, temperature=temperature, top_k=top_k, top_p=top_p,
                                    repetition_penalty=repetition_penalty, max_gen_len=MAX_SPEECH_TOKENS, generator=generator, cancel=cancel)
        tokens = tokens[tokens < 6561].to(device)
        silence = torch.tensor([S3GEN_SIL] * 3, dtype=torch.long, device=device)
        wav, _ = bundle.s3gen.inference(speech_tokens=torch.cat([tokens, silence]), ref_dict=conds.gen, n_cfm_timesteps=2)
        return wav.squeeze(0).detach().float().cpu()
    if variant == "multilingual":
        ids = bundle.tokenizer.text_to_tokens(text, language_id=language.lower() if language else None).to(device)
    else:
        ids = bundle.tokenizer.text_to_tokens(text).to(device)
    ids = torch.cat([ids, ids], dim=0)  # a second row is the unconditional branch of classifier-free guidance
    ids = F.pad(F.pad(ids, (1, 0), value=t3.hp.start_text_token), (0, 1), value=t3.hp.stop_text_token)
    tokens = t3.inference(t3_cond=conds.t3, text_tokens=ids, max_new_tokens=MAX_SPEECH_TOKENS, temperature=temperature, top_p=top_p,
                          min_p=min_p, repetition_penalty=repetition_penalty, cfg_weight=cfg_weight, generator=generator, cancel=cancel)
    tokens = drop_invalid_tokens(tokens[0])
    tokens = tokens[tokens < 6561].to(device)  # a trained T3 emits nothing else; keeps a stray id out of S3Gen's embedding
    wav, _ = bundle.s3gen.inference(speech_tokens=tokens, ref_dict=conds.gen)
    wav = wav.squeeze(0).detach().float().cpu()
    if variant == "multilingual":  # the last token is emitted just before the stop token and decodes to about 40 ms of noise
        wav = wav[: max(1, int(tokens.shape[-1]) - 1) * (SAMPLE_RATE // S3_TOKEN_RATE)]
    return wav


def synthesize(bundle: Bundle, conds: Conditionals, text: str, *, language: str | None, exaggeration: float, cfg_weight: float,
               temperature: float, top_p: float, min_p: float, top_k: int, repetition_penalty: float, seed: int, pause: float = 0.0,
               progress=None, cancel=None) -> torch.Tensor:
    """24 kHz mono samples [S] (before the watermark). Long text is spoken in pieces at sentence ends."""
    device = bundle.device
    if bundle.variant == "multilingual" and language and language.lower() not in LANGUAGES:
        raise ChatterboxError(f"unsupported language {language!r}; use one of {', '.join(LANGUAGES)}")
    conds = with_exaggeration(conds, exaggeration, device) if bundle.variant != "turbo" else conds.to(device)
    pieces = split_text(text)
    generator = torch.Generator(device=device).manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    gap = torch.zeros(int(pause * SAMPLE_RATE))
    out = []
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)  # S3Gen's noise comes from the global generator
        for i, piece in enumerate(pieces):
            if progress:
                progress(i, len(pieces))
            if out and gap.numel():
                out.append(gap)
            out.append(_speak_piece(bundle, conds, piece, language=language, cfg_weight=cfg_weight, temperature=temperature, top_p=top_p,
                                    min_p=min_p, top_k=top_k, repetition_penalty=repetition_penalty, generator=generator, cancel=cancel))
    return torch.cat(out)
