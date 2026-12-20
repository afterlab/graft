"""MiniMax Music 3 generation: the autoregressive frames, the chunked flow matching and the stitched latents.

Ported step for step from diffusers `modular_pipelines/minimax_music3` (Apache-2.0; configs/minimax_music3/SOURCE.md):
the same guidance, top-k sampling, overlap carry and crop, so a CPU generator with the same seed gives the same codes and
latents as the reference pipeline. One difference by design: instead of vocoding every window and cutting the
waveforms, the windows' latents are cut at the same frames and joined into one latent sequence (the windows agree
exactly over the cut, and the decoder's receptive field is far inside the dropped margins), so the result is an
ordinary latent that any decode node can take.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from graft_core.toolkit.sampling import cfg_mix

from graft_music.minimax_music3 import protocol as p
from graft_music.minimax_music3.dit import MusicDiT
from graft_music.minimax_music3.lm import KVCache, MusicLM


def _depth_codes(lm: MusicLM, last: torch.Tensor, semantic: torch.Tensor, cfg: float, top_k: int,
                 generator: torch.Generator | None) -> tuple[torch.Tensor, torch.Tensor]:
    """The residual codes c1..c7 of one frame (rows: conditional, unconditional) and the conditional depth hidden states."""
    dec = lm.model.audio_decoder
    c = lm.config
    sequence = [dec.projection(last).unsqueeze(1), dec.projection(lm.embed_code(semantic)).unsqueeze(1)]
    codes, hidden_parts = [semantic], []
    for index in range(1, c.codebooks):
        hidden = dec(torch.cat(sequence, dim=1))[:, -1]
        hidden_parts.append(hidden[:1])
        logits = dec.audio_heads[index - 1](hidden)
        cond, uncond = logits[:1].float(), logits[1:2].float()
        code = p.sample_top_k(cfg_mix(cond, uncond, cfg), top_k, generator).repeat(2)
        codes.append(code)
        if index < c.codebooks - 1:
            embed = lm.model.audio_extra_embedding(code + (index - 1) * c.code_vocab)
            sequence.append(dec.projection(embed).unsqueeze(1))
    return torch.stack(codes, dim=1), torch.cat(hidden_parts, dim=-1)


@torch.no_grad()
def generate(lm: MusicLM, ids: torch.Tensor, max_frames: int, *, generator: torch.Generator | None, cfg: float = p.AR_CFG,
             top_k: int = p.AR_TOP_K, check: Callable[[], None] | None = None,
             progress: Callable[[int, int], None] | None = None) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Prompt pair `[2, S]` -> frame hidden states `[F, codebooks * hidden]`, codes `[F, codebooks]` and whether the model
    ended the song (False: cut at `max_frames`)."""
    if not 0 < max_frames <= p.MAX_FRAMES:
        raise ValueError(f"max_frames must be 1..{p.MAX_FRAMES}")
    ids = ids.to(lm.device)
    cache = KVCache(lm, 2, ids.shape[1] + max_frames + 1)
    last = lm.forward_embeds(lm.model.embed_tokens_prefill(ids), cache)
    hiddens, all_codes, ended = [], [], False
    # the first step only moves past <|audio_start|>; its frame is fed back but not kept
    for frame in range(max_frames + 1):
        guided = p.guided_semantic(lm.semantic_logits(last), cfg, top_k)
        sampled = p.sample_top_k(guided, top_k, generator)
        if int(sampled.item()) == p.AUDIO_END:
            ended = True
            break
        semantic = (sampled - p.CODE_OFFSET).repeat(2)
        codes, depth = _depth_codes(lm, last, semantic, cfg, top_k, generator)
        if frame > 0:
            hiddens.append(torch.cat((last[:1], depth), dim=-1))
            all_codes.append(codes[0])
            if progress is not None:
                progress(len(hiddens), max_frames)
            if len(hiddens) >= max_frames:
                break
        last = lm.forward_embeds(lm.embed_frame(codes), cache)
        if check is not None:
            check()
    if not hiddens:
        raise ValueError("the model ended the song before its first frame")
    return torch.cat(hiddens, dim=0), torch.stack(all_codes, dim=0), ended


def _noise(shape: tuple[int, ...], generator: torch.Generator | None, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if generator is not None and generator.device.type != torch.device(device).type:
        return torch.randn(shape, generator=generator, device=generator.device, dtype=dtype).to(device)
    return torch.randn(shape, generator=generator, device=device, dtype=dtype)


def sigmas(steps: int) -> torch.Tensor:
    """The flow times of the reference schedule (inverted linear sigmas): `steps + 1` values from 0 to 1."""
    import numpy as np

    s = torch.from_numpy(np.linspace(1.0, 1.0 / steps, steps).astype(np.float32))
    return torch.cat([1.0 - s, torch.ones(1)])


@torch.no_grad()
def synthesize(dit: MusicDiT, frames: torch.Tensor, *, steps: int = p.FLOW_STEPS, cfg: float = p.FLOW_CFG,
               generator: torch.Generator | None, check: Callable[[], None] | None = None,
               progress: Callable[[int, int], None] | None = None, chunks_out: list | None = None) -> torch.Tensor:
    """Frame hidden states `[F, D]` -> stitched latents `[1, 128, L]`, window by window (200 frames, hop 100)."""
    frames = frames.unsqueeze(0) if frames.ndim == 2 else frames
    n = frames.shape[1]
    starts = p.chunk_starts(n)
    times = sigmas(int(steps)).to(dit.device)
    previous_latent = previous_condition = None
    chunks = []
    total, done = len(starts) * int(steps), 0
    for k, start in enumerate(starts):
        cond = dit.condition(frames[:, start:min(start + p.CHUNK_FRAMES, n)]).to(dit.dtype)
        overlap = 0
        if previous_latent is not None:
            overlap = min(previous_latent.shape[-1], cond.shape[1])
            cond[:, :overlap] = previous_condition[:, :overlap]
        latents = _noise((1, dit.config.channels, cond.shape[1]), generator, dit.device, cond.dtype)
        noise_prompt = latents[..., :overlap].clone() if overlap > 0 else None
        both = torch.cat((cond, torch.zeros_like(cond)), dim=0)
        for i in range(int(steps)):
            t = times[i]
            if overlap > 0:
                tv = t.to(latents.dtype)
                latents[..., :overlap] = (1.0 - (1.0 - 1e-6) * tv) * noise_prompt + tv * previous_latent[..., :overlap]
            tt = t.expand(2).to(latents.dtype)
            v_cond, v_uncond = dit(latents.expand(2, -1, -1), tt, both).chunk(2, dim=0)
            velocity = cfg_mix(v_cond, v_uncond, cfg)
            latents = (latents.float() + (times[i + 1] - t) * velocity).to(velocity.dtype)
            done += 1
            if progress is not None:
                progress(done, total)
            if check is not None:
                check()
        if overlap > 0:
            latents[..., :overlap] = previous_latent[..., :overlap]
        lo = max(0, latents.shape[-1] - 2 * p.OVERLAP_LATENT)
        hi = max(lo, latents.shape[-1] - p.OVERLAP_LATENT)
        previous_latent, previous_condition = latents[..., lo:hi], cond[:, lo:hi]
        chunks.append(latents)
    if chunks_out is not None:
        chunks_out.extend(chunks)
    return stitch(chunks)


def stitch(chunks: list[torch.Tensor]) -> torch.Tensor:
    """The windows' latents cut where the reference cuts their waveforms (86 frames left, 258 right) and joined."""
    kept = []
    for i, z in enumerate(chunks):
        left = 0 if i == 0 else p.CROP_LEFT
        right = 0 if i == len(chunks) - 1 else p.CROP_RIGHT
        kept.append(z[..., left:z.shape[-1] - right])
    return torch.cat(kept, dim=-1)
