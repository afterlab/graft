"""The HuMo DiT (Phantom-video/HuMo `humo/models/wan_modules/model_humo.py` and `humo/models/audio/audio_proj.py`,
Apache-2.0): the Wan network of `graft_core.families.wan.network` with two additions, named as the release.

- `audio_proj`: per latent frame, the window of Whisper features `[8, 5, 1280]` flattened, Linear + ReLU, Linear + ReLU,
  Linear to 16 tokens of 1536, LayerNorm (`audio_proj_glob_{1,2,3,norm}.layer`).
- `blocks.N.audio_cross_attn_wrapper`: after the text cross-attention, `x + attn(norm1_audio(x), audio)` where each latent
  frame's video tokens attend only to that frame's 16 audio tokens (q, k, v, o with RMS-normed q and k; no rotary).

The audio of a call is read from the entries in the patch context (`humo_audio`, `[1, T, 8, 5, 1280]`; none = silence,
as the release's negative pass). HuMo 1.7B (16 input channels) takes its reference latents written over the last latent
frames of the input (`humo_ref`, `[1, 16, n, h, w]`), as the release's 1.7B pipeline does on every pass; HuMo 17B reads
them from the conditioning channels (the shared Wan adapter's `wan_concat`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention
from graft_core.families.wan.network import RMSNorm, WanBlock, WanConfig, WanModel, _layer_norm, _lin
from graft_core.families.wan.network import config_from as wan_config_from

AUDIO_KEY = "humo_audio"
REF_KEY = "humo_ref"


@dataclass(frozen=True)
class HuMoConfig:
    wan: WanConfig = field(default_factory=WanConfig)
    audio_in: int = 8 * 5 * 1280  # window x feature rows x Whisper width
    audio_hidden: int = 512
    audio_tokens: int = 16  # tokens per latent frame
    audio_dim: int = 1536

    @property
    def window_shape(self) -> tuple[int, int, int]:
        return (8, 5, self.audio_in // 40)


def config_from(header: dict[str, Any]) -> HuMoConfig:
    """Sizes from a header (network names, prefix stripped)."""

    def shape(key: str) -> tuple[int, ...]:
        value = header[key]
        return tuple(int(d) for d in getattr(value, "shape", value))

    wan = wan_config_from(header)
    l1, l3 = shape("audio_proj.audio_proj_glob_1.layer.weight"), shape("audio_proj.audio_proj_glob_3.layer.weight")
    dim = shape("audio_proj.audio_proj_glob_norm.layer.weight")[0]
    return HuMoConfig(wan=wan, audio_in=l1[1], audio_hidden=l1[0], audio_tokens=l3[0] // dim, audio_dim=dim)


class _Layer(nn.Module):
    """The release's `DummyAdapterLayer`: a module under `.layer`."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer


class AudioProjection(nn.Module):
    def __init__(self, cfg: HuMoConfig):
        super().__init__()
        self.tokens, self.dim = cfg.audio_tokens, cfg.audio_dim
        self.audio_proj_glob_1 = _Layer(nn.Linear(cfg.audio_in, cfg.audio_hidden))
        self.audio_proj_glob_2 = _Layer(nn.Linear(cfg.audio_hidden, cfg.audio_hidden))
        self.audio_proj_glob_3 = _Layer(nn.Linear(cfg.audio_hidden, cfg.audio_tokens * cfg.audio_dim))
        self.audio_proj_glob_norm = _Layer(nn.LayerNorm(cfg.audio_dim))

    def forward(self, audio: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """`[B, T, 8, 5, 1280]` -> `[B, T * 16, 1536]` (frame-major)."""
        b, t = audio.shape[:2]
        x = audio.reshape(b * t, -1)
        x = torch.relu(_lin(self.audio_proj_glob_1.layer, x.to(dtype), dtype))
        x = torch.relu(_lin(self.audio_proj_glob_2.layer, x, dtype))
        x = _lin(self.audio_proj_glob_3.layer, x, dtype).reshape(b * t, self.tokens, self.dim)
        x = _layer_norm(x.float(), 1e-5, self.audio_proj_glob_norm.layer)
        return x.reshape(b, t * self.tokens, self.dim)


class AudioCrossAttention(nn.Module):
    """`audio_cross_attn`: the video tokens of each latent frame attend to that frame's audio tokens."""

    def __init__(self, dim: int, kv_dim: int, heads: int, eps: float):
        super().__init__()
        self.heads = heads
        self.q, self.o = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.k, self.v = nn.Linear(kv_dim, dim), nn.Linear(kv_dim, dim)
        self.norm_q, self.norm_k = RMSNorm(dim, eps), RMSNorm(dim, eps)

    def forward(self, x: torch.Tensor, audio: torch.Tensor, frames: int, per_frame: int, dtype: torch.dtype) -> torch.Tensor:
        b, n, d = x.shape
        q = self.norm_q(_lin(self.q, x, dtype)).to(dtype).reshape(b * frames, n // frames, self.heads, -1)
        k = self.norm_k(_lin(self.k, audio, dtype)).to(dtype).reshape(b * frames, per_frame, self.heads, -1)
        v = _lin(self.v, audio, dtype).to(dtype).reshape(b * frames, per_frame, self.heads, -1)
        out = attention(q, k, v, layout="bshd").reshape(b, n, d)
        return _lin(self.o, out, dtype)


class AudioWrapper(nn.Module):
    """`audio_cross_attn_wrapper`: LayerNorm (affine) then the audio cross-attention, added to the stream."""

    def __init__(self, dim: int, kv_dim: int, heads: int, eps: float):
        super().__init__()
        self.eps = eps
        self.audio_cross_attn = AudioCrossAttention(dim, kv_dim, heads, eps)
        self.norm1_audio = nn.LayerNorm(dim, eps, elementwise_affine=True)


class HuMoBlock(WanBlock):
    def __init__(self, cfg: WanConfig, audio_dim: int, state: dict[str, Any]):
        super().__init__(cfg)
        self.audio_cross_attn_wrapper = AudioWrapper(cfg.dim, audio_dim, cfg.num_heads, cfg.eps)
        self._state = state  # the call's audio tokens and token layout (set by HuMoModel.forward)

    def forward(self, x: torch.Tensor, e0: torch.Tensor, context: torch.Tensor, img_len: int,
                freqs: tuple[torch.Tensor, torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
        mod = self.modulation.float()
        e = list((mod + e0).chunk(6, dim=1))
        y = self.self_attn((_layer_norm(x, self.eps) * (1 + e[1]) + e[0]).to(dtype), freqs, dtype)
        x = x + y.float() * e[2]
        cross_in = _layer_norm(x, self.eps, self.norm3) if isinstance(self.norm3, nn.LayerNorm) else x
        x = x + self.cross_attn(cross_in.to(dtype), context, img_len, dtype).float()
        w, s = self.audio_cross_attn_wrapper, self._state
        a_in = _layer_norm(x, self.eps, w.norm1_audio).to(dtype)
        x = x + w.audio_cross_attn(a_in, s["audio"], s["frames"], s["per_frame"], dtype).float()
        h = self.ffn[1](_lin(self.ffn[0], (_layer_norm(x, self.eps) * (1 + e[4]) + e[3]).to(dtype), dtype))
        return x + _lin(self.ffn[2], h, dtype).float() * e[5]


def _per_entry(entries: list[Any], key: str, b: int) -> list[torch.Tensor | None]:
    out = []
    for e in entries:
        v = (e.extras or {}).get(key)
        if v is not None:
            v = torch.as_tensor(v)
            v = v.expand(b, *v.shape[1:]) if v.shape[0] == 1 else v
        out.append(v)
    return out


class HuMoModel(WanModel):
    """The HuMo DiT: `forward` as WanModel's, the audio and (1.7B) the reference latents from the patch context's entries."""

    reads = (AUDIO_KEY, REF_KEY)  # the 17B model gets the same pictures through the conditioning channels

    def __init__(self, cfg: HuMoConfig = HuMoConfig()):
        super().__init__(cfg.wan)
        self.humo = cfg
        self._state: dict[str, Any] = {}
        self.blocks = nn.ModuleList([HuMoBlock(cfg.wan, cfg.audio_dim, self._state) for _ in range(cfg.wan.num_layers)])
        self.audio_proj = AudioProjection(cfg)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, clip: torch.Tensor | None = None, *,
                patch_ctx: Any = None, audio: torch.Tensor | None = None, ref: torch.Tensor | None = None, **kw: Any) -> torch.Tensor:
        """`audio` `[B, T, 8, 5, 1280]` and `ref` `[B, 16, n, h, w]` override what the entries carry (direct calls)."""
        nb, _, frames, h, w = x.shape
        entries = list(getattr(patch_ctx, "entries", None) or [])
        b = nb // len(entries) if entries else nb
        win = self.humo.window_shape
        if audio is None:
            parts = _per_entry(entries, AUDIO_KEY, b) if entries else [None]
            parts = [torch.zeros(b, frames, *win) if p is None else p for p in parts]
            audio = torch.cat(parts)
        if audio.shape[1] != frames or tuple(audio.shape[2:]) != win:
            raise ValueError(f"HuMo audio is {tuple(audio.shape[1:])}, the latent has {frames} frames: use the latent of the same "
                             "Wan HuMo node")
        cfg = self.config
        if cfg.concat_channels == 0:  # 1.7B: the reference latents replace the last latent frames on every pass
            refs = [ref] if ref is not None else _per_entry(entries, REF_KEY, b)
            if any(r is not None for r in refs):
                x = x.clone()
                for i, r in enumerate(refs):
                    if r is None:
                        continue
                    r = r.to(x.device, x.dtype)
                    if tuple(r.shape[-2:]) != (h, w):  # the adapter padded an odd side
                        r = F.pad(r, (0, w - r.shape[-1], 0, h - r.shape[-2], 0, 0), mode="replicate")
                    n = r.shape[2]
                    x[i * b:(i + 1) * b, :r.shape[1], frames - n:] = r
        dt = self.compute_dtype
        tokens = self.audio_proj(audio.to(x.device), dt).to(dt)
        self._state.update(audio=tokens, frames=frames // cfg.patch[0], per_frame=self.humo.audio_tokens)
        try:
            return super().forward(x, t, context, clip, patch_ctx=patch_ctx, **kw)
        finally:
            self._state.clear()
