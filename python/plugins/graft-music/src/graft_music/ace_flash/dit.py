"""The ACE Music V1 Flash DiT: two causal Qwen3.5 text towers (caption and lyrics, 1024 wide) and a 2B bidirectional
Qwen3.5 flow transformer (24 layers, gated linear attention 3 of 4 layers with alternating scan direction, a learned
refiner read on layers 18-23) that turns one music token per frame plus the two text conditions into a 128-channel
latent at 25 frames per second, one streaming window at a time.

Ported from ACE-Music/ACE-Music-V1-Flash (Apache-2.0): `acemusic/backend/pytorch/dit.py`, `dit_model.py`, `dit_tower.py`,
`dit_sampling.py`, `dit_noise.py`, `acemusic/solver.py`. The decoder layers are transformers' Qwen3.5 classes; the gated delta
rule runs on transformers' torch form (flash-linear-attention is used by transformers when it is installed).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from functools import cache
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from graft_core.toolkit.attention import attention

from graft_music.ace_flash import contract as C
from graft_music.ace_flash.timeline import LATENT_DIM, WINDOW_FRAMES

SAMPLERS = ("midpoint", "euler", "ab3")
REFINER_LAYERS = range(18, 24)


def _qwen():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    return qwen


def text_config(spec: dict[str, Any]):
    from transformers import Qwen3_5TextConfig

    cfg = Qwen3_5TextConfig.from_dict(dict(spec))
    cfg._attn_implementation = "sdpa"
    return cfg


# ---------------------------------------------------------------------------------------------- tower


def _gdn_with_query(mixer, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The GDN output and its post-convolution query channels (the refiner's read)."""
    output = mixer(hidden)
    width = mixer.key_dim
    projected = F.linear(hidden, mixer.in_proj_qkv.weight[:width]).transpose(1, 2)
    conv = mixer.conv1d
    q = F.conv1d(projected, conv.weight[:width].to(projected.dtype), None, padding=conv.padding, groups=width)
    q = F.silu(q[..., : hidden.shape[1]])
    return output, q.transpose(1, 2).reshape(*hidden.shape[:2], -1, mixer.head_k_dim)


def _attention_with_query(mixer, hidden, positions, mask):
    qwen = _qwen()
    output, _ = mixer(hidden, position_embeddings=positions, attention_mask=mask)
    projected = mixer.q_proj(hidden).reshape(*hidden.shape[:2], -1, 2 * mixer.head_dim)
    query = mixer.q_norm(projected[..., : mixer.head_dim]).transpose(1, 2)
    query, _ = qwen.apply_rotary_pos_emb(query, query, *positions)
    return output, query.transpose(1, 2)


@cache
def _refiner_layer():
    """The class of the refiner's layers: a decoder layer that reads 16 learned rows with the audio rows' queries after the mixer, before
    the first residual."""
    qwen = _qwen()

    class RefinerLayer(qwen.Qwen3_5DecoderLayer):
        def __init__(self, config, index: int) -> None:
            super().__init__(config, index)
            self.register_buffer("refiner_key", torch.zeros(16, config.hidden_size))
            self.register_buffer("refiner_value", torch.zeros(16, config.hidden_size))
            self.register_buffer("refiner_scale", torch.zeros((), dtype=torch.float32))

        def forward(self, hidden, positions, mask, reverse, audio_start):
            normalized = self.input_layernorm(hidden)
            if hasattr(self, "self_attn"):
                mixed, query = _attention_with_query(self.self_attn, normalized, positions, mask)
            else:
                scan = normalized if reverse is None else normalized[:, reverse]
                mixed, query = _gdn_with_query(self.linear_attn, scan)
                if reverse is not None:
                    mixed, query = mixed[:, reverse], query[:, reverse]
            heads, width = query.shape[-2:]
            keys = self.refiner_key.unflatten(-1, (heads, width)).transpose(0, 1).to(query.dtype)
            values = self.refiner_value.unflatten(-1, (heads, width)).transpose(0, 1).to(query.dtype)
            audio_q = query[:, audio_start:].transpose(1, 2)
            b = audio_q.shape[0]
            update = attention(audio_q.contiguous(), keys.unsqueeze(0).expand(b, -1, -1, -1).contiguous(),
                               values.unsqueeze(0).expand(b, -1, -1, -1).contiguous())
            update = update.transpose(1, 2).flatten(2)
            audio = mixed[:, audio_start:] + (self.refiner_scale.float() * update.float()).to(mixed.dtype)
            residual = hidden + torch.cat((mixed[:, :audio_start], audio), dim=1)
            return residual + self.mlp(self.post_attention_layernorm(residual))

    return RefinerLayer


class Tower(nn.Module):
    """Qwen3.5 decoder layers, a final norm and the rotary table; bidirectional for the flow transformer."""

    def __init__(self, spec: dict[str, Any], *, bidirectional: bool, refiner: bool = False):
        super().__init__()
        qwen = _qwen()
        config = text_config(spec)
        self.bidirectional = bidirectional
        self.layers = nn.ModuleList((_refiner_layer() if refiner and i in REFINER_LAYERS else qwen.Qwen3_5DecoderLayer)(config, i)
                                    for i in range(config.num_hidden_layers))
        self.norm = qwen.Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
        for layer in self.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.is_causal = not bidirectional
            else:
                layer.linear_attn.norm = qwen.Qwen3_5RMSNormGated(layer.linear_attn.head_v_dim, eps=config.rms_norm_eps)
        self.has_refiner = refiner
        self.rotary = qwen.Qwen3_5TextRotaryEmbedding(config)

    def positions(self, length: int, dtype: torch.dtype, device: torch.device):
        ids = torch.arange(length, device=device)[None, :]
        return self.rotary(torch.empty(0, device=device, dtype=dtype), ids)

    def forward(self, hidden, positions, mask=None, reverse=None, audio_start=None):
        for index, layer in enumerate(self.layers):
            if self.has_refiner and index in REFINER_LAYERS:
                direction = reverse if index % 2 and hasattr(layer, "linear_attn") else None
                hidden = layer(hidden, positions, mask, direction, audio_start)
            elif hasattr(layer, "self_attn"):
                hidden = layer(hidden, position_embeddings=positions, attention_mask=mask)
            elif self.bidirectional and index % 2:
                hidden = layer(hidden[:, reverse], position_embeddings=positions)[:, reverse]
            else:
                hidden = layer(hidden, position_embeddings=positions)
        return self.norm(hidden)


# ---------------------------------------------------------------------------------------------- flow model


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden: int, freq: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(freq, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.freq = freq

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq // 2
        freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, dtype=torch.float32) / half).to(t.device)
        args = t.reshape(-1)[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(self.mlp[0].weight.dtype)
        return self.mlp(emb).reshape(*t.shape, -1)


class FlowModel(nn.Module):
    """In-context timestep token, patch size one: [prompt, lyrics, null vocal reference, t, audio frames]."""

    def __init__(self, hidden: int, text_width: int, spec: dict[str, Any], *, music_vocab: int = C.MUSIC_TOKEN_VOCAB,
                 music_width: int = 512, time_rows: int = 4096):
        super().__init__()
        self.target_proj = nn.Linear(LATENT_DIM, hidden)
        self.src_proj = nn.Linear(LATENT_DIM, hidden)
        self.proj_in = nn.Conv1d(4 * hidden, hidden, 1)
        self.proj_out = nn.ConvTranspose1d(hidden, hidden, 1)
        self.prompt_proj = nn.Linear(text_width, hidden)
        self.lyric_proj = nn.Linear(text_width, hidden)
        self.flow_head = nn.Linear(hidden, LATENT_DIM)
        self.t_embed = TimestepEmbedding(hidden)
        self.embeddings = nn.Module()
        self.embeddings.mask_embed = nn.Embedding(2, hidden)
        self.embeddings.time_embed = nn.Embedding(time_rows, hidden)
        self.embeddings.ace_music_token_embed = nn.Embedding(music_vocab, music_width)
        self.embeddings.ace_music_token_proj = nn.Linear(music_width, hidden, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.zeros(1, 1, hidden))
        self.transformer = Tower(spec, bidirectional=True, refiner=True)

    def prepare_window(self, source, chunk_mask, music_tokens, prompt, lyric):
        dtype = self.proj_in.weight.dtype
        length = len(source)
        device = source.device
        pos = torch.arange(length, device=device)
        table = self.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)
        static_tail = torch.cat([self.src_proj(source.to(dtype)), self.embeddings.mask_embed(chunk_mask), table(marks)], dim=-1)
        music_h = self.embeddings.ace_music_token_proj(self.embeddings.ace_music_token_embed(music_tokens))
        prefix = torch.cat([self.prompt_proj(prompt.to(dtype)), self.lyric_proj(lyric.to(dtype)),
                            self.vocal_ref_encoder.null_token.to(dtype)], dim=1)
        total = prefix.shape[1] + 1 + length
        positions = self.transformer.positions(total, prefix.dtype, device)
        reverse = torch.arange(total - 1, -1, -1, device=device, dtype=torch.long)
        return prefix, static_tail, music_h, positions, reverse

    def forward(self, value, time, prepared):
        prefix, static_tail, music_h, positions, reverse = prepared
        dtype = self.proj_in.weight.dtype
        length = value.shape[0]
        audio_4d = torch.cat([self.target_proj(value.to(dtype)), static_tail], dim=-1)
        audio_h = F.linear(audio_4d, self.proj_in.weight[:, :, 0], self.proj_in.bias) + music_h
        time_h = self.t_embed(time.to(value.device)).unsqueeze(1).to(dtype)
        packed = torch.cat([prefix, time_h, audio_h.unsqueeze(0)], dim=1)
        hidden = self.transformer(packed, positions, reverse=reverse, audio_start=packed.shape[1] - length)
        out = F.linear(hidden[0, -length:], self.proj_out.weight[:, :, 0].T, self.proj_out.bias)
        return self.flow_head(out)


class TextEncoder(nn.Module):
    """Token table (kept on the host: a song looks up a few hundred rows) and a causal Qwen3.5 tower."""

    def __init__(self, spec: dict[str, Any], vocab: int):
        super().__init__()
        self.tower = Tower(spec, bidirectional=False)
        self.vocab = vocab
        self.embed_tokens = nn.Embedding(vocab, int(spec["hidden_size"]))

    def forward(self, ids: list[int], device: torch.device) -> torch.Tensor:
        idx = torch.tensor([ids], dtype=torch.long)
        table = self.embed_tokens.weight
        tokens = table[idx.to(table.device)].to(device)
        positions = self.tower.positions(len(ids), tokens.dtype, device)
        return self.tower(tokens, positions)


class FlashDiT(nn.Module):
    """The whole DiT file: flow model, prompt and lyrics encoders, the silence latent, the text tokenizer."""

    def __init__(self, config: dict[str, Any], vocab: int, *, music_vocab: int, music_width: int, time_rows: int,
                 silence_frames: int):
        super().__init__()
        tower, text = config["tower"], config["text_tower"]
        self.config = config
        self.model = FlowModel(int(tower["hidden_size"]), int(text["hidden_size"]), tower, music_vocab=music_vocab,
                               music_width=music_width, time_rows=time_rows)
        self.prompt_encoder = TextEncoder(text, vocab)
        self.lyrics_encoder = TextEncoder(text, vocab)
        self.register_buffer("silence_latents", torch.zeros(1, silence_frames, LATENT_DIM))
        self.register_buffer("prompt_null_emb", torch.zeros(1, int(text["hidden_size"])))
        self.register_buffer("lyrics_null_emb", torch.zeros(1, int(text["hidden_size"])))
        self.tokenizer = None
        self.text_cache: dict[str, OrderedDict] = {"prompt": OrderedDict(), "lyric": OrderedDict()}

    @property
    def device(self) -> torch.device:
        return self.model.proj_in.weight.device

    # ------------------------------------------------------------------ conditions

    def conditions(self, condition: dict[str, Any], fallback_language: str) -> tuple[torch.Tensor, torch.Tensor]:
        texts = C.format_condition(condition, fallback_language)
        out = []
        for name, text, limit, enc in zip(("prompt", "lyric"), texts, (512, 2048), (self.prompt_encoder, self.lyrics_encoder)):
            cache = self.text_cache[name]
            key = (text, str(self.device))
            if key not in cache:
                ids = self.tokenizer.encode(text, add_special_tokens=False).ids[:limit]
                cache[key] = enc(ids, self.device)
                if len(cache) > 8:
                    cache.popitem(last=False)
            cache.move_to_end(key)
            out.append(cache[key])
        return out[0], out[1]

    # ------------------------------------------------------------------ one window

    @torch.inference_mode()
    def generate(self, music_tokens: list[int], condition: dict[str, Any], reference: torch.Tensor, *, seed: int, redo: int = 0,
                 steps: int = 16, sampler: str = "midpoint", shift: float | None = None, full_context: bool = False,
                 fallback_language: str = "en", check: Callable[[], None] | None = None,
                 noise: torch.Tensor | None = None) -> torch.Tensor:
        """Denoise one window (or the whole song with `full_context`); `reference` is the previous window's overlap latent
        ([overlap, 128]), of which the first `overlap - redo` frames are kept and the next `redo` blended."""
        device = self.device
        frames = len(music_tokens)
        reference = torch.as_tensor(reference, dtype=torch.float32).to(device)
        if reference.ndim != 2 or reference.shape[1] != LATENT_DIM or not 0 <= redo <= len(reference) < frames:
            raise ValueError("invalid reference or overlap for a DiT window")
        if not full_context and frames > WINDOW_FRAMES:
            raise ValueError("the music tokens exceed one streaming window")
        prompt, lyric = self.conditions(condition, fallback_language)
        padded = frames + (frames % 2 if full_context else 0)
        silence = self.silence_latents[0].float().to(device)
        source = silence.repeat(math.ceil(padded / len(silence)), 1)[:padded]
        codes = torch.as_tensor(music_tokens, dtype=torch.long, device=device)
        codes = torch.cat((codes, codes[-1:].expand(padded - frames)))
        if noise is None:
            rows = frames if full_context else WINDOW_FRAMES
            noise = seeded_noise(rows, int(seed))[:frames].to(device)
        initial = torch.cat((noise, source[frames:]))
        mask = torch.arange(padded, device=device) < frames
        chunk_mask = mask.long()
        locked = len(reference) - redo
        window = self.model.prepare_window(source, chunk_mask, codes, prompt, lyric)

        def velocity(x0, eps, t):
            if check is not None:
                check()
            state = (1 - t) * x0 + t * eps
            if locked:
                state[:locked] = (1 - t) * reference[:locked] + t * noise[:locked]
            value = torch.where(mask[:, None], state, source)
            return self.model(value, torch.tensor([t], device=device), window).float()

        nfe = evaluations(sampler, steps)
        result = flow_sample(sampler, velocity, initial, nfe, float(self.config.get("sampler", {}).get("shift", 1.0)
                                                                  if shift is None else shift))[:frames]
        result[:locked] = reference[:locked]
        if redo:
            blend = torch.linspace(0, 1, redo, device=device)[:, None]
            result[locked: len(reference)] = torch.lerp(reference[locked:], result[locked: len(reference)], blend)
        return result.float()


# ---------------------------------------------------------------------------------------------- noise and solvers


def seeded_noise(frames: int, seed: int) -> torch.Tensor:
    """The release's DiT noise: MLX's float32 normal from Threefry2x32-20 on the split counter (CPU, numpy), so a seed
    gives the same window noise on any device and the same as the official backends."""
    half = frames * LATENT_DIM // 2
    key_hi, key_lo = (seed >> 32) & 0xFFFFFFFF, seed & 0xFFFFFFFF
    keys = (key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD11BDA)
    left = np.arange(half, dtype=np.uint32) + np.uint32(key_hi)
    right = np.arange(half, 2 * half, dtype=np.uint32) + np.uint32(key_lo)
    rotations = ((13, 15, 26, 6), (17, 29, 16, 24))
    with np.errstate(over="ignore"):
        for block in range(5):
            for s in rotations[block % 2]:
                left += right
                right = left ^ ((right << np.uint32(s)) | (right >> np.uint32(32 - s)))
            left += np.uint32(keys[(block + 1) % 3])
            right += np.uint32((keys[(block + 2) % 3] + block + 1) & 0xFFFFFFFF)
    uniform = np.concatenate((left, right)).astype(np.float32) * np.float32(2.0 ** -32)
    upper = np.nextafter(np.float32(1.0), np.float32(0.0))
    np.minimum(uniform, upper, out=uniform)
    uniform *= 2
    uniform -= upper
    return torch.from_numpy(uniform).erfinv_().mul_(2 ** 0.5).reshape(frames, LATENT_DIM)


def evaluations(sampler: str, steps: int) -> int:
    """Network forwards of `steps` solver intervals: midpoint takes two per interval, AB3 one more for its start."""
    return 2 * steps if sampler == "midpoint" else steps + int(sampler == "ab3")


def euler_times(steps: int, shift: float) -> torch.Tensor:
    if steps < 1:
        raise ValueError("steps must be at least 1")
    u = torch.linspace(1.0, 0.0, steps + 1)
    return (shift * u / (1 + (shift - 1) * u)).to(torch.float32)


def _ab_weights(nodes: list[float], start: float, end: float) -> list[float]:
    middle, half = (start + end) / 2, (start - end) / 2
    points = (middle - half / math.sqrt(3), middle + half / math.sqrt(3))

    def basis(i: int, x: float) -> float:
        v = 1.0
        for j, node in enumerate(nodes):
            if j != i:
                v *= (x - node) / (nodes[i] - node)
        return v

    return [sum(basis(i, x) for x in points) / 2 for i in range(len(nodes))]


def flow_sample(sampler: str, predict, noise: torch.Tensor, nfe: int, shift: float) -> torch.Tensor:
    """Integrate the flow ODE from t = 1 to 0 on the (x0, eps) state pair with exactly `nfe` network forwards."""
    if sampler not in SAMPLERS:
        raise ValueError(f"unknown sampler {sampler!r}")
    x0, eps = torch.zeros_like(noise), noise
    if sampler == "midpoint":
        if nfe % 2:
            raise ValueError("midpoint needs an even number of forwards")
        times = euler_times(nfe // 2, shift).tolist()
        for start, end in zip(times, times[1:]):
            state = (1 - start) * x0 + start * eps
            first = predict(x0, eps, start).float()
            middle = predict(state - start * first, state + (1 - start) * first, (start + end) / 2).float()
            x0, eps = state - start * middle, state + (1 - start) * middle
        return x0
    if sampler == "euler":
        times = euler_times(nfe, shift)
        for i in range(len(times) - 1):
            t = float(times[i])
            v = predict(x0, eps, t)
            state = (1 - t) * x0 + t * eps
            x0, eps = state - t * v, state + (1 - t) * v
        return x0
    if nfe < 2:
        raise ValueError("ab3 needs at least two forwards")
    times = euler_times(nfe - 1, shift)
    history: list[tuple[float, torch.Tensor]] = []
    for i in range(len(times) - 1):
        t = float(times[i])
        step = t - float(times[i + 1])
        state = (1 - t) * x0 + t * eps
        v = predict(x0, eps, t).float()
        history = [(t, v), *history[:2]]
        if i == 0:
            inc = predict(state - t * v, state + (1 - t) * v, t - step / 2).float()
        else:
            w = _ab_weights([n for n, _ in history], t, t - step)
            inc = sum(wi * hv for wi, (_, hv) in zip(w, history, strict=True))
        x0, eps = state - t * inc, state + (1 - t) * inc
    return x0
