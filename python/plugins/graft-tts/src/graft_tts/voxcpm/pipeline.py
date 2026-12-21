"""VoxCPM2 generation: the prompt of each mode (plain, voice design, clone from a reference clip, "ultimate" clone that continues the clip
from its transcript), the autoregressive loop (text-semantic LM -> residual LM -> local DiT patch by patch, the stop head ending it), and
decoding to 48 kHz with streamed pieces. Follows OpenBMB/VoxCPM (Apache-2.0) core.py and model/voxcpm2.py (_generate_with_prompt_cache,
_inference)."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass

import graft as g
import torch

from .config import VoxCPMError
from .loader import Bundle

log = logging.getLogger(__name__)

AUDIO_START, REF_START, REF_END = 101, 103, 104
MIN_PATCHES = 2  # upstream min_len: the stop head is not listened to before this
MAX_PATCHES = 4096  # upstream max_len of VoxCPM.generate
BADCASE_RATIO = 6.0  # upstream: at most 6 patches per text token (+10); a run that reaches it is a bad case, tried again with seed + 1
BADCASE_TRIES = 3
CONTEXT_PATCHES = 3  # upstream streaming_prefix_len - 1: trailing patches of a continued clip that the decoder hears first


@dataclass
class Prompt:
    tokens: torch.Tensor  # [L] long (0 where audio is)
    feats: torch.Tensor  # [L, P, D] float32 (0 where text is)
    text_mask: torch.Tensor  # [L] 1 for text
    audio_mask: torch.Tensor  # [L] 1 for audio
    target_tokens: int  # tokens of the text to speak (the length cap)


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).replace("\n", " ")).strip()


def with_voice(text: str, voice: str) -> str:
    """Voice design and style control: the description in parentheses in front of the text (upstream's form)."""
    voice = clean_text(voice)
    if not voice:
        return text
    if not (voice.startswith("(") and voice.endswith(")")):
        voice = f"({voice})"
    return voice + text


def to_mono(waveform: torch.Tensor, rate: int, want: int) -> torch.Tensor:
    """An Audio value's [B, C, S] to one mono waveform [S] at `want` Hz (first batch item, channels averaged)."""
    from graft_core.toolkit import audio as dsp

    w = waveform[0].float().mean(dim=0)
    return w if int(rate) == want else dsp.resample_sinc(w, int(rate), want)


@torch.inference_mode()
def encode_clip(b: Bundle, wave16: torch.Tensor, *, pad_left: bool) -> torch.Tensor:
    """A 16 kHz clip [S] to latent patches [T, P, D]: padded to whole patches (on the left for a clip the speech continues, as upstream)."""
    cfg = b.cfg
    patch = cfg.patch_size * cfg.vae.chunk
    if wave16.shape[0] < patch:
        raise VoxCPMError("the reference clip is too short (under a fifth of a second)")
    extra = (-wave16.shape[0]) % patch
    wave16 = torch.nn.functional.pad(wave16, (extra, 0) if pad_left else (0, extra))
    dev = g.module_device(b.audio_vae)
    z = b.audio_vae.encode(wave16.to(dev, torch.float32)[None])[0]  # [D, T * P]
    return z.view(cfg.vae.latent_dim, -1, cfg.patch_size).permute(1, 2, 0).float().cpu()


def build_prompt(b: Bundle, text: str, *, reference: torch.Tensor | None = None, prompt_text: str = "",
                 prompt: torch.Tensor | None = None) -> Prompt:
    """The prefill sequence. `reference` (patches of a clip, voice cloning): [REF_START, clip, REF_END] in front; `prompt` with
    `prompt_text` (the clip and its transcript): the transcript before the text and the clip after AUDIO_START, so the model continues it."""
    cfg = b.cfg
    p, d = cfg.patch_size, cfg.vae.latent_dim
    ids = b.tokenizer((prompt_text if prompt is not None else "") + text) + [AUDIO_START]
    n = len(ids)
    tokens, feats = [torch.tensor(ids, dtype=torch.long)], [torch.zeros(n, p, d)]
    tmask, amask = [torch.ones(n)], [torch.zeros(n)]
    if reference is not None:
        r = reference.shape[0]
        tokens.insert(0, torch.tensor([REF_START] + [0] * r + [REF_END], dtype=torch.long))
        feats.insert(0, torch.cat([torch.zeros(1, p, d), reference.float(), torch.zeros(1, p, d)]))
        tmask.insert(0, torch.cat([torch.ones(1), torch.zeros(r), torch.ones(1)]))
        amask.insert(0, torch.cat([torch.zeros(1), torch.ones(r), torch.zeros(1)]))
    if prompt is not None:
        q = prompt.shape[0]
        tokens.append(torch.zeros(q, dtype=torch.long))
        feats.append(prompt.float())
        tmask.append(torch.zeros(q))
        amask.append(torch.ones(q))
    return Prompt(torch.cat(tokens), torch.cat(feats), torch.cat(tmask), torch.cat(amask), len(b.tokenizer(text)))


@torch.inference_mode()
def generate(b: Bundle, pr: Prompt, *, steps: int, cfg_value: float, max_patches: int, generator: torch.Generator,
             on_patch: Callable[[int, torch.Tensor], None] | None = None, cancel: Callable[[], None] | None = None) -> torch.Tensor:
    """The new latent patches [T, P, D] (float32, on the CPU). One patch is 0.16 s."""
    m, cfg = b.model, b.cfg
    dev, dtype = g.module_device(m), b.dtype
    from .net import KVCache

    length = pr.tokens.shape[0] + max_patches + 1
    tokens = pr.tokens.to(dev)[None]
    feats = pr.feats.to(dev, dtype)[None]
    tm = pr.text_mask.to(dev, dtype)[None, :, None]
    am = pr.audio_mask.to(dev, dtype)[None, :, None]
    feat_embed = m.embed_audio(feats)
    text_embed = m.base_lm.embed_tokens(tokens) * cfg.lm.embed_scale
    lm_cache = KVCache(cfg.lm, length, dev, dtype)
    res_cache = KVCache(cfg.residual, length, dev, dtype)
    enc = m.base_lm(tm * text_embed + am * feat_embed, cache=lm_cache)
    enc = m.fsq_layer(enc) * am + enc * tm
    lm_hidden = enc[:, -1]
    residual_hidden = m.residual_lm(m.fusion_concat_proj(torch.cat((enc, am * feat_embed), dim=-1)), cache=res_cache)[:, -1]
    prev = feats[:, -1]  # [1, P, D]: the last prompt patch (zeros after text)
    out: list[torch.Tensor] = []
    for i in range(max_patches):
        if cancel is not None:
            cancel()
        noise = torch.randn((1, cfg.feat_dim, cfg.patch_size), generator=generator).to(dev, dtype)
        patch = m.feat_decoder(m.dit_condition(lm_hidden, residual_hidden), prev.transpose(1, 2), noise, steps, cfg_value).transpose(1, 2)
        out.append(patch[0].float().cpu())
        if on_patch is not None:
            on_patch(i + 1, out[-1])
        prev = patch
        if i > MIN_PATCHES and int(m.stop(lm_hidden).argmax(dim=-1)[0]) == 1:
            break
        embed = m.embed_audio(patch[:, None])  # [1, 1, H]
        lm_hidden = m.fsq_layer(m.base_lm(embed, cache=lm_cache)[:, -1])
        residual_hidden = m.residual_lm(m.fusion_concat_proj(torch.cat((lm_hidden, embed[:, 0]), dim=-1))[:, None], cache=res_cache)[:, -1]
    return torch.stack(out)


class Decoder:
    """Decodes patches to 48 kHz as they come: the VAE's causal convolutions carry on from the previous piece, so the pieces joined are
    the whole decode. `context` patches (the end of a continued clip) are heard first and their sound dropped (upstream's cut)."""

    def __init__(self, b: Bundle, emit: Callable[[torch.Tensor], None] | None, context: torch.Tensor | None = None, first: int = 2,
                 every: int = 4):
        self.b, self.emit, self.first, self.every = b, emit, first, every
        self.pending: list[torch.Tensor] = []
        self.pieces: list[torch.Tensor] = []
        self.started = False
        self.scope = b.audio_vae.streaming()
        self.scope.__enter__()
        if context is not None and context.shape[0]:
            self._decode(list(context))

    def _decode(self, patches: list[torch.Tensor]) -> torch.Tensor:
        z = torch.stack(patches).flatten(0, 1).t()[None]  # [1, D, T * P]
        return self.b.audio_vae.decode(z.to(g.module_device(self.b.audio_vae), torch.float32))[0].float().cpu()

    def push(self, patch: torch.Tensor) -> None:
        self.pending.append(patch)
        if len(self.pending) >= (self.every if self.started else self.first):
            self.flush()

    def flush(self) -> None:
        if self.pending:
            wav = self._decode(self.pending)
            self.pending, self.started = [], True
            self.pieces.append(wav)
            if self.emit is not None:
                self.emit(wav)

    def finish(self) -> torch.Tensor:
        try:
            self.flush()
        finally:
            self.scope.__exit__(None, None, None)
        return torch.cat(self.pieces) if self.pieces else torch.zeros(0)


@torch.inference_mode()
def speak(b: Bundle, text: str, *, voice: str = "", reference: torch.Tensor | None = None, reference_text: str = "", cfg_value: float = 2.0,
          steps: int = 10, seed: int = 0, on_audio: Callable[[torch.Tensor], None] | None = None,
          progress: Callable[[int, int], None] | None = None, cancel: Callable[[], None] | None = None) -> torch.Tensor:
    """Speech [S] at the VAE's output rate (48 kHz). `reference`: a 16 kHz clip [S] to clone; with `reference_text` (its transcript)
    the model continues the clip ("ultimate" cloning: the clip is the reference and the prompt, as upstream recommends)."""
    target = with_voice(clean_text(text), voice)
    if not clean_text(text):
        raise VoxCPMError("there is no text to speak")
    ref_feat = prompt_feat = context = None
    if reference is not None:
        ref_feat = encode_clip(b, reference, pad_left=False)
        if clean_text(reference_text):
            prompt_feat = encode_clip(b, reference, pad_left=True)
    pr = build_prompt(b, target, reference=ref_feat, prompt_text=clean_text(reference_text), prompt=prompt_feat)
    room = b.cfg.max_length - pr.tokens.shape[0] - 1  # upstream's KV cache holds max_length positions in all
    if room < 10 * MIN_PATCHES:
        raise VoxCPMError(f"the text and reference take {pr.tokens.shape[0]} of the model's {b.cfg.max_length} positions and leave no room "
                          "for the speech: shorten the text or the reference clip")
    max_patches = min(int(pr.target_tokens * BADCASE_RATIO + 10), MAX_PATCHES, room)
    if prompt_feat is not None:
        context = pr.feats[pr.audio_mask > 0][-CONTEXT_PATCHES:]  # upstream: the last audio patches of the prompt
    estimate = max(8, min(max_patches, int(len(target) * 0.45)))
    tries = 1 if on_audio is not None else BADCASE_TRIES  # upstream: no retry while streaming
    for attempt in range(tries):
        generator = torch.Generator().manual_seed((int(seed) + attempt) & 0x7FFFFFFFFFFFFFFF)
        dec = Decoder(b, on_audio, context) if on_audio is not None else None

        def patch(n: int, p: torch.Tensor, dec=dec) -> None:
            if dec is not None:
                dec.push(p)
            if progress is not None:
                progress(min(n, estimate - 1), estimate)

        try:
            patches = generate(b, pr, steps=int(steps), cfg_value=float(cfg_value), max_patches=max_patches, generator=generator,
                               on_patch=patch, cancel=cancel)
        except BaseException:
            if dec is not None:
                dec.finish()
            raise
        if dec is not None:
            wav = dec.finish()
            break
        if patches.shape[0] < pr.target_tokens * BADCASE_RATIO or attempt == tries - 1:
            dec = Decoder(b, None, context)
            for p in patches:
                dec.pending.append(p)
            wav = dec.finish()
            break
        log.info("voxcpm2: %d patches for %d text tokens looks like a bad case; trying again with seed %d", patches.shape[0],
                 pr.target_tokens, int(seed) + attempt + 1)
    if progress is not None:
        progress(estimate, estimate)
    return wav
