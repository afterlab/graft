"""The Wan 2.2 S2V DiT: Wan-Video/Wan2.2 `wan/modules/s2v/model_s2v.py` (WanModel_S2V), `audio_utils.py`
(CausalAudioEncoder, AudioInjector_WAN), `auxi_blocks.py` (MotionEncoder_tc, CausalConv1d), `motioner.py`
(FramePackMotioner) and `s2v_utils.py` (rope_precompute), Apache-2.0, with the release's parameter names.

The transformer is the Wan network of `families/wan/network.py` (its blocks, head, embeddings and rotary helpers); what
S2V adds:

- the token sequence is [noisy video | reference picture | packed motion latents]; the reference sits at RoPE frame 30,
  the motion latents at negative frames (FramePack: the last latent frame at full size, the 2 before at 1/2, the 16 before
  at 1/4 of the size); `trainable_cond_mask` marks the three parts (0, 1, 2);
- `zero_timestep`: the blocks modulate the noisy tokens with the step's time and the reference / motion tokens with t = 0
  (two segments, as the reference's `WanS2VAttentionBlock`);
- `cond_encoder` adds the encoded pose video to the noisy tokens;
- `casual_audio_encoder` turns the 25 weighted wav2vec2 hidden states into 4 (+1 padding) tokens per latent frame and a
  global vector; after each of the 12 injection blocks the noisy tokens of every latent frame cross-attend to that
  frame's audio tokens, after an AdaLayerNorm by the global vector (`audio_injector`).

Linears and attention run in the compute dtype; norms, modulation, the residual stream and the audio encoder in float32
(the reference's autocast regions).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from graft_core.families.wan import config as C
from graft_core.families.wan.network import (BLOCKS, POST, PRE, CrossAttention, WanBlock, WanConfig, WanModel, _dtype_for, _layer_norm,
                                             _lin, _lin32, config_from, sinusoidal, unpatchify)
from graft_core.patches import PatchContext, point, run_blocks

MOTION_FRAMES = 73  # pixel frames of the previous clip the next one continues from
LAT_MOTION_FRAMES = (MOTION_FRAMES + 3) // 4  # 19
ZIP_BUCKETS = (1, 2, 16)  # FramePack: latent frames at full size, 1/2 and 1/4 (nearest first)
REF_FRAME = 30  # RoPE frame index of the reference picture
INJECT_LAYERS = (0, 4, 8, 12, 16, 20, 24, 27, 30, 33, 36, 39)  # the release's audio_inject_layers (40 blocks)


@dataclass(frozen=True)
class S2VConfig:
    base: WanConfig
    audio_dim: int = 1024  # wav2vec2 width
    audio_layers: int = 25  # wav2vec2 hidden states weighted by casual_audio_encoder.weights
    audio_tokens: int = 4  # per latent frame (one zero padding token follows)
    inject: tuple[int, ...] = INJECT_LAYERS
    cond_dim: int = 16  # pose latent channels (0: no cond_encoder)
    adain: bool = True  # AdaLayerNorm by the global audio vector before each injection (adain_mode attn_norm)


def s2v_config_from(header: dict[str, Any]) -> S2VConfig:
    """Sizes from a header (network names, prefix stripped)."""

    def shape(key: str) -> tuple[int, ...]:
        v = header[key]
        return tuple(int(d) for d in getattr(v, "shape", v))

    base = config_from(header)
    local = shape("casual_audio_encoder.encoder.conv1_local.conv.weight")
    count = len({k.split(".")[2] for k in header if k.startswith("audio_injector.injector.") and k.endswith(".q.weight")})
    if base.num_layers == 40 and count == len(INJECT_LAYERS):
        inject = INJECT_LAYERS
    elif count == 1:
        inject = (0,)
    else:  # other sizes (tiny test networks): spread over the blocks, first and last included
        inject = tuple(sorted({round(i * (base.num_layers - 1) / max(1, count - 1)) for i in range(count)}))
    return S2VConfig(base=base, audio_dim=local[1], audio_layers=shape("casual_audio_encoder.weights")[1],
                     audio_tokens=max(1, local[0] // (base.dim // 4)), inject=inject,
                     cond_dim=shape("cond_encoder.weight")[1] if "cond_encoder.weight" in header else 0,
                     adain="audio_injector.injector_adain_layers.0.linear.weight" in header)


# -- audio encoder -----------------------------------------------------------------------------------------------------

class CausalConv1d(nn.Module):
    def __init__(self, cin: int, cout: int, kernel: int = 3, stride: int = 1):
        super().__init__()
        self.pad = kernel - 1
        self.conv = nn.Conv1d(cin, cout, kernel, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.pad, 0), mode="replicate")
        return F.conv1d(x, self.conv.weight.float(), None if self.conv.bias is None else self.conv.bias.float(), self.conv.stride)


def _ln(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), eps=eps)


class MotionEncoderTC(nn.Module):
    """`MotionEncoder_tc`: causal convolutions with stride 4 in all, per-head local tokens and a global vector."""

    def __init__(self, in_dim: int, hidden: int, heads: int, need_global: bool):
        super().__init__()
        self.heads, self.need_global = heads, need_global
        self.conv1_local = CausalConv1d(in_dim, hidden // 4 * heads, 3)
        if need_global:
            self.conv1_global = CausalConv1d(in_dim, hidden // 4, 3)
            self.final_linear = nn.Linear(hidden, hidden)
        self.conv2 = CausalConv1d(hidden // 4, hidden // 2, 3, stride=2)
        self.conv3 = CausalConv1d(hidden // 2, hidden, 3, stride=2)
        self.padding_tokens = nn.Parameter(torch.zeros(1, 1, 1, hidden))

    def _tail(self, x: torch.Tensor) -> torch.Tensor:
        """[n, c, t] after the first convolution -> [n, t', hidden]."""
        x = F.silu(_ln(x.transpose(1, 2))).transpose(1, 2)
        x = F.silu(_ln(self.conv2(x).transpose(1, 2))).transpose(1, 2)
        return F.silu(_ln(self.conv3(x).transpose(1, 2)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        """`x [B, T, in_dim]` -> (global `[B, T', 1, hidden]` or None, local `[B, T', heads + 1, hidden]`)."""
        b = x.shape[0]
        xc = x.transpose(1, 2).float()
        loc = self.conv1_local(xc)  # [B, heads * c, T]
        loc = loc.reshape(b, self.heads, -1, loc.shape[-1]).flatten(0, 1)  # (b n) c t
        loc = self._tail(loc)  # [(b n), t', hidden]
        loc = loc.reshape(b, self.heads, *loc.shape[1:]).transpose(1, 2)  # b t n c
        loc = torch.cat([loc, self.padding_tokens.float().expand(b, loc.shape[1], 1, -1)], dim=2)
        if not self.need_global:
            return None, loc
        glob = self._tail(self.conv1_global(xc))
        if type(self.final_linear) is nn.Linear:
            glob = F.linear(glob, self.final_linear.weight.float(), self.final_linear.bias.float())
        else:  # quantised (the scaled fp8 release): only the layer itself can read its weight
            glob = self.final_linear(glob).float()
        return glob.unsqueeze(2), loc


class CausalAudioEncoder(nn.Module):
    def __init__(self, cfg: S2VConfig):
        super().__init__()
        self.encoder = MotionEncoderTC(cfg.audio_dim, cfg.base.dim, cfg.audio_tokens, cfg.adain)
        self.weights = nn.Parameter(torch.full((1, cfg.audio_layers, 1, 1), 0.01))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        """`features [B, layers, dim, T]` (float32)."""
        w = F.silu(self.weights.float())
        feat = ((features.float() * w) / w.sum(dim=1, keepdim=True)).sum(dim=1)  # [B, dim, T]
        return self.encoder(feat.permute(0, 2, 1))


class AdaLayerNorm(nn.Module):
    """diffusers' AdaLayerNorm with chunk_dim 1 (shift first), LayerNorm eps 1e-5 without affine."""

    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim * 2)

    def forward(self, x: torch.Tensor, temb: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        emb = _lin(self.linear, F.silu(temb.float()).to(dtype), dtype).float()
        shift, scale = emb.chunk(2, dim=1)
        return _ln(x.float(), 1e-5) * (1 + scale[:, None]) + shift[:, None]


class AudioInjector(nn.Module):
    def __init__(self, cfg: S2VConfig):
        super().__init__()
        d = cfg.base
        self.injector = nn.ModuleList([CrossAttention(d.dim, d.num_heads, d.eps, image=False) for _ in cfg.inject])
        if cfg.adain:
            self.injector_adain_layers = nn.ModuleList([AdaLayerNorm(d.dim) for _ in cfg.inject])


class FramePackMotioner(nn.Module):
    def __init__(self, dim: int, latent: int = 16):
        super().__init__()
        self.proj = nn.Conv3d(latent, dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.proj_2x = nn.Conv3d(latent, dim, kernel_size=(2, 4, 4), stride=(2, 4, 4))
        self.proj_4x = nn.Conv3d(latent, dim, kernel_size=(4, 8, 8), stride=(4, 8, 8))

    def forward(self, motion: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, list[tuple[int, int, int, int, int, int]]]:
        """`motion [B, 16, Tm, h, w]` -> tokens `[B, M, dim]` and the RoPE parts of `rope_part` (the reference's
        drop_mode 'padd' with all three buckets: older frames than 19 are dropped, missing ones are zeros)."""
        b, c, tm, h, w = motion.shape
        total = sum(ZIP_BUCKETS)
        pad = motion.new_zeros(b, c, total, h, w)
        n = min(total, tm)
        if n:
            pad[:, :, -n:] = motion[:, :, -n:]
        far, mid, near = pad.split(list(ZIP_BUCKETS)[::-1], dim=2)  # 16, 2, 1

        def emb(conv: nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
            return conv(x.to(_dtype_for(conv, dtype))).flatten(2).transpose(1, 2).float()

        tokens = torch.cat([emb(self.proj, near), emb(self.proj_2x, mid), emb(self.proj_4x, far)], dim=1)
        b1, b2, b3 = ZIP_BUCKETS
        parts = [(-b1, -b1 + b1, b1, h // 2, w // 2, (h // 2, w // 2)),
                 (-(b1 + b2), -(b1 + b2) + b2 // 2, b2, h // 4, w // 4, (h // 2, w // 2)),
                 (-(b1 + b2 + b3), -(b1 + b2 + b3) + b3 // 4, b3, h // 8, w // 8, (h // 2, w // 2))]
        return tokens, parts


# -- rotary positions --------------------------------------------------------------------------------------------------

def _axis_parts(head_dim: int) -> tuple[int, int, int]:
    c = head_dim // 2
    return c - 2 * (c // 3), c // 3, c // 3


def rope_part(head_dim: int, f0: int, f1: int, span_f: int, h: int, w: int, span_hw: tuple[int, int], h0: int = 0, w0: int = 0,
              device: torch.device | None = None) -> torch.Tensor:
    """Angles `[(f1 - f0) * h * w, head_dim / 2]` of one part of `rope_precompute`: frames f0..f1 (negative: the
    complex conjugate, i.e. negative positions) sampled over `span_f` frames, rows / columns sampled over `span_hw`
    (np.linspace(...).astype(int), as the reference)."""
    seq_f = f1 - f0
    th, tw = span_hw
    if f0 >= 0:
        fs = np.linspace(f0, span_f + f0 - 1, seq_f).astype(int)
        sign = 1.0
    else:
        fs = np.linspace(-f0, -span_f - f0 + 1, seq_f).astype(int)
        sign = -1.0
    hs = np.linspace(h0, th + h0 - 1, h).astype(int)
    ws = np.linspace(w0, tw + w0 - 1, w).astype(int)
    parts = _axis_parts(head_dim)
    out = []
    for axis, (size, pos, view) in enumerate(zip(parts, (fs, hs, ws), ((seq_f, 1, 1), (1, h, 1), (1, 1, w)))):
        inv = 1.0 / torch.pow(10000.0, torch.arange(0, 2 * size, 2, dtype=torch.float64, device=device) / (2 * size))
        p = torch.as_tensor(pos, dtype=torch.float64, device=device) * (sign if axis == 0 else 1.0)  # conj on the time part only
        out.append(torch.outer(p, inv).view(*view, -1).expand(seq_f, h, w, -1))
    return torch.cat(out, dim=-1).reshape(seq_f * h * w, -1)


def rope(head_dim: int, parts: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    ang = torch.cat(parts, dim=0)
    return torch.cos(ang).float(), torch.sin(ang).float()


# -- the network -------------------------------------------------------------------------------------------------------

class S2VBlock(WanBlock):
    """`WanS2VAttentionBlock`: the Wan block with two modulation segments (tokens before `n` at the step's time, the rest at
    t = 0)."""

    def forward(self, x: torch.Tensor, e0: torch.Tensor, e0z: torch.Tensor, n: int, ctx: torch.Tensor,
                freqs: tuple[torch.Tensor, torch.Tensor], dt: torch.dtype) -> torch.Tensor:
        mod = self.modulation.float()
        et = (mod + e0).chunk(6, dim=1)  # each [B, 1, d]
        ez = (mod + e0z).chunk(6, dim=1)  # each [1, 1, d]

        def modulate(v: torch.Tensor, scale: int, shift: int) -> torch.Tensor:
            return torch.cat([v[:, :n] * (1 + et[scale]) + et[shift], v[:, n:] * (1 + ez[scale]) + ez[shift]], dim=1)

        def gate(v: torch.Tensor, i: int) -> torch.Tensor:
            return torch.cat([v[:, :n] * et[i], v[:, n:] * ez[i]], dim=1)

        y = self.self_attn(modulate(_layer_norm(x, self.eps), 1, 0).to(dt), freqs, dt)
        x = x + gate(y.float(), 2)
        cross_in = _layer_norm(x, self.eps, self.norm3) if isinstance(self.norm3, nn.LayerNorm) else x
        x = x + self.cross_attn(cross_in.to(dt), ctx, 0, dt).float()
        hdn = self.ffn[1](_lin(self.ffn[0], modulate(_layer_norm(x, self.eps), 4, 3).to(dt), dt))
        return x + gate(_lin(self.ffn[2], hdn, dt).float(), 5)


class WanS2VModel(WanModel):
    """`forward(x, t, context, s2v=...)`: `x [B, 16, T, h, w]` the noisy latent, `t [B]` the timestep in [0, 1000],
    `context [B, L, 4096]` umT5 states; `s2v`: `ref [B, 16, 1, h, w]` the reference latent, `motion [B, 16, 19, h, w]` the
    previous clip's last 73 frames encoded (None for the first clip: no motion tokens), `cond [B, 16, T, h, w]` the pose
    latents (zeros without a pose video), `audio [B, 25, 1024, 4 T]` the clip's wav2vec2 features (zeros on the
    unconditional side)."""

    block_type = S2VBlock

    def __init__(self, cfg: S2VConfig):
        super().__init__(cfg.base)
        self.s2v = cfg
        d = cfg.base.dim
        if cfg.cond_dim:
            self.cond_encoder = nn.Conv3d(cfg.cond_dim, d, kernel_size=cfg.base.patch, stride=cfg.base.patch)
        self.casual_audio_encoder = CausalAudioEncoder(cfg)
        self.audio_injector = AudioInjector(cfg)
        self.trainable_cond_mask = nn.Embedding(3, d)
        self.frame_packer = FramePackMotioner(d, cfg.base.out_dim)

    def _embed(self, conv: nn.Conv3d, x: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        return conv(x.to(_dtype_for(conv, dt)))

    def _time(self, t: torch.Tensor, dt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        emb = sinusoidal(cfg.freq_dim, t)
        e = _lin32(self.time_embedding[2], F.silu(_lin32(self.time_embedding[0], emb, dt)), dt)
        e0 = _lin32(self.time_projection[1], F.silu(e), dt).unflatten(1, (6, cfg.dim))
        return e, e0

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, clip: torch.Tensor | None = None, *,
                s2v: dict[str, Any] | None = None, patch_ctx: PatchContext | None = None, **_unused: Any) -> torch.Tensor:
        if s2v is None:
            raise ValueError("Wan S2V needs its reference, audio and pose inputs (Wan sound to video)")
        cfg, sc, dt = self.config, self.s2v, self.compute_dtype
        b = x.shape[0]
        dev = x.device
        hd = cfg.dim // cfg.num_heads

        # audio: the first feature frame repeated over the motion frames, encoded, the motion part dropped
        audio = s2v["audio"].to(dev, torch.float32)
        audio = torch.cat([audio[..., :1].expand(*audio.shape[:-1], MOTION_FRAMES), audio], dim=-1)
        glob, local = self.casual_audio_encoder(audio)
        local = local[:, LAT_MOTION_FRAMES:]
        glob = None if glob is None else glob[:, LAT_MOTION_FRAMES:]

        # noisy tokens (+ pose), reference tokens, motion tokens
        tokens = self._embed(self.patch_embedding, x, dt)
        if hasattr(self, "cond_encoder") and s2v.get("cond") is not None:
            tokens = tokens + self._embed(self.cond_encoder, s2v["cond"].to(dev), dt)
        grid = tuple(int(n) for n in tokens.shape[2:])
        f, gh, gw = grid
        n_video = math.prod(grid)
        tokens = tokens.flatten(2).transpose(1, 2).float()
        ref = self._embed(self.patch_embedding, s2v["ref"].to(dev), dt)
        rh, rw = int(ref.shape[3]), int(ref.shape[4])
        ref = ref.flatten(2).transpose(1, 2).float()
        angles = [rope_part(hd, 0, f, f, gh, gw, (gh, gw), device=dev),
                  rope_part(hd, REF_FRAME, REF_FRAME + 1, 1, rh, rw, (rh, rw), device=dev)]
        seq = [tokens, ref]
        ids = [0, 1]
        motion = s2v.get("motion")
        if motion is not None and not s2v.get("drop_motion", False):
            mot, parts = self.frame_packer(motion.to(dev), dt)
            seq.append(mot)
            ids.append(2)
            for f0, f1, span, ph, pw, span_hw in parts:
                angles.append(rope_part(hd, f0, f1, span, ph, pw, span_hw, device=dev))
        lengths = [s.shape[1] for s in seq]
        h = torch.cat(seq, dim=1)
        mask = torch.cat([torch.full((n,), i, dtype=torch.long, device=dev) for n, i in zip(lengths, ids)])
        h = h + self.trainable_cond_mask.weight.float()[mask][None]
        freqs = rope(hd, angles)

        # time: the step's on the noisy tokens, t = 0 on the reference and motion tokens
        tt = torch.as_tensor(t, device=dev).float().reshape(-1)
        tt = tt.expand(b) if tt.numel() == 1 else tt
        e, e0 = self._time(tt, dt)
        _, e0z = self._time(torch.zeros(1, device=dev), dt)

        if context.shape[1] < C.TEXT_LEN:
            context = F.pad(context, (0, 0, 0, C.TEXT_LEN - context.shape[1]))
        ctx = _lin(self.text_embedding[2], self.text_embedding[1](_lin(self.text_embedding[0], context, dt)).to(dt), dt).to(dt)

        frames_audio = local.shape[1]
        if frames_audio != f:
            raise ValueError(f"the audio covers {frames_audio} latent frames, the latent has {f}: use the latent of the same Wan sound to video node")
        inject = {layer: j for j, layer in enumerate(sc.inject)}

        pctx = patch_ctx or PatchContext()
        pctx.extras.update(e0=e0, context=ctx, context_img_len=0, freqs=freqs, grid=grid, seq_len=n_video)
        h = point(PRE, h, pctx)

        def run(block: S2VBlock, hs: torch.Tensor, i: int) -> torch.Tensor:
            hs = block(hs, e0, e0z, n_video, ctx, freqs, dt)
            j = inject.get(i)
            if j is not None:
                hs = self._inject(j, hs, n_video, f, local, glob, dt)
            return hs

        h = run_blocks(BLOCKS, h, pctx, self.blocks, run)
        h = point(POST, h, pctx)
        out = self.head(h[:, :n_video], e, dt)
        return unpatchify(out, grid, cfg.patch, cfg.out_dim)

    def _inject(self, j: int, hs: torch.Tensor, n_video: int, frames: int, local: torch.Tensor, glob: torch.Tensor | None,
                dt: torch.dtype) -> torch.Tensor:
        b, _, c = hs.shape
        per = n_video // frames
        inp = hs[:, :n_video].reshape(b * frames, per, c)
        if glob is not None:
            inp = self.audio_injector.injector_adain_layers[j](inp, glob[:, :, 0].reshape(b * frames, c), dt)
        else:
            inp = _ln(inp.float())
        audio = local.reshape(b * frames, local.shape[2], c).to(dt)
        res = self.audio_injector.injector[j](inp.to(dt), audio, 0, dt).float().reshape(b, n_video, c)
        return torch.cat([hs[:, :n_video] + res, hs[:, n_video:]], dim=1)
