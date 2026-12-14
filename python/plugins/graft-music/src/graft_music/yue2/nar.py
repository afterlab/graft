"""The acoustic stage: flow matching from the semantic codec tokens to VAE latents `[frames, 64]`.

Per original context chunk the AR prefix (prompt + the chunk's codec tokens + end token) runs once through the AR weight
set and its keys / values are kept; each velocity call then runs only the latent frames (plus a start and an end slot)
through the NAR weight set, attending to that prefix and to each other. The ODE goes from noise at t = 1 to data at
t = 0 with the midpoint rule; the model time is the logit of t, sigmoid-shifted. The noise of the whole song is drawn
once on the CPU (float32) from the seed and cut at the chunk boundaries.

Ported from multimodal-art-projection/YuE `src/yue2/nar.py` (Apache-2.0; configs/yue2/SOURCE.md).
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from graft_music.yue2.network import YuE2
from graft_music.yue2.protocol import CODEC_OFFSET, CODEC_SIZE, CONTEXT, MUSIC_END, chunk_ranges


class Chunk:
    def __init__(self, model: YuE2, ar_tokens: list[int], noise: torch.Tensor):
        self.model, self.noise = model, noise
        dev, dt = model.device, model.dtype
        self.ar_length, self.nar_length = len(ar_tokens), noise.shape[0] + 2
        if self.ar_length + self.nar_length > CONTEXT:
            raise ValueError("an acoustic chunk exceeds the model context")
        self.cos, self.sin = model.rope(torch.arange(self.ar_length, self.ar_length + self.nar_length, device=dev))
        local = torch.arange(self.nar_length, device=dev).clamp(max=model.config.max_latent_frames - 1)
        self.pos = model.latent_pos_embed.pe[local].to(dt)[None]
        self.cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        backbone = model.model
        ids = torch.tensor([ar_tokens], dtype=torch.long, device=dev)
        cos, sin = model.rope(torch.arange(self.ar_length, device=dev))
        x = backbone.embed_tokens(ids)
        for layer in backbone.layers:
            q, k, v = layer.self_attn.qkv(layer.input_layernorm(x), cos, sin)
            self.cache.append((k, v))
            x = x + layer.self_attn.attend(q, k, v, causal=True)
            x = x + layer.mlp(layer.post_attention_layernorm(x))

    def velocity(self, state: torch.Tensor, raw_t: float) -> torch.Tensor:
        m = self.model
        x = m.vae2llm(F.pad(state, (0, 0, 1, 1))[None])
        x = x + m.time_embedder(m.shifted_time(raw_t).expand(self.nar_length))[None] + self.pos
        for layer, (ar_k, ar_v) in zip(m.model.layers, self.cache):
            q, k, v = layer.nar_self_attn.qkv(layer.nar_input_layernorm(x), self.cos, self.sin)
            x = x + layer.nar_self_attn.attend(q, torch.cat([ar_k, k], 2), torch.cat([ar_v, v], 2))
            x = x + layer.nar_mlp(layer.nar_pre_mlp_layernorm(x))
        return m.llm2vae(m.model.norm(x))[0, 1:-1]

    def solve(self, steps: int, tick: Callable[[], None]) -> torch.Tensor:
        state = self.noise.to(self.model.device, self.model.dtype)
        dt = 1.0 / steps
        for step in range(steps):
            t = 1.0 - step * dt
            first = self.velocity(state, _logit(t))
            mid = state - first * (dt / 2)
            state = state - self.velocity(mid, _logit(t - dt / 2)) * dt
            tick()
        return state.float().cpu()


def _logit(t: float) -> float:
    return torch.logit(torch.tensor(t, dtype=torch.float64)).clamp(-20, 20).item()


@torch.inference_mode()
def synthesize(model: YuE2, prefix: list[int], codec: list[int], seed: int, steps: int = 32, *,
               check: Callable[[], None] | None = None, progress: Callable[[int, int], None] | None = None) -> torch.Tensor:
    """Latents `[frames, 64]` (float32, CPU) for the codec tokens (ids 0..32767) after `prefix`."""
    if not codec or min(codec) < 0 or max(codec) >= CODEC_SIZE:
        raise ValueError("codec tokens must be 0-32767 and at least one")
    ranges = chunk_ranges(len(codec), len(prefix))
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn((len(codec), model.config.latent_dim), dtype=torch.float32, generator=generator)
    total, done, out = steps * len(ranges), 0, []

    def tick():
        nonlocal done
        done += 1
        if progress is not None:
            progress(done, total)
        if check is not None:
            check()

    for a, b in ranges:
        if check is not None:
            check()
        chunk = Chunk(model, list(prefix) + [c + CODEC_OFFSET for c in codec[a:b]] + [MUSIC_END], noise[a:b])
        out.append(chunk.solve(steps, tick))
        del chunk
    latents = torch.cat(out)
    if not torch.isfinite(latents).all():
        raise FloatingPointError("the acoustic stage produced non-finite latents")
    return latents
