"""The Wan 2.2 Animate DiT: Wan-Video/Wan2.2 `wan/modules/animate/model_animate.py` (WanAnimateModel),
`face_blocks.py` (FaceEncoder, FaceAdapter, FaceBlock) and `motion_encoder.py` (Generator: the LIA appearance encoder,
its motion head and the QR motion directions), Apache-2.0 (diffusers' `transformer_wan_animate.py` ports the same
model under Apache-2.0), with the release's parameter names.

The transformer is the Wan I2V network of `families/wan/network.py` (36 input channels: the noisy latent, a 4-channel
mask and the conditioning latents; the CLIP image projection without FLF2V's position table). Animate adds:

- `pose_patch_embedding`: the encoded pose video, added to the tokens of latent frames 1.. (frame 0 is the reference);
- `motion_encoder` (LIA): each 512 x 512 face crop -> a 512-d motion vector; `face_encoder` (causal convolutions, stride
  4) -> 4 (+1 padding) tokens per latent frame, a zero frame in front for the reference;
- `face_adapter.fuser_blocks`: after blocks 0, 5, 10, ... the video tokens of each latent frame cross-attend to that
  frame's face tokens (RMS-normed q / k per head), added to the residual stream.

The per-entry inputs come from the conditioning entries' `extras["wan_animate"]` (`pose` latents, `face` pixels in
-1..1); the face motion vectors depend on the face pixels only and are computed once per sampling run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention
from graft_core.families.wan import config as C
from graft_core.families.wan.network import (BLOCKS, POST, PRE, RMSNorm, WanBlock, WanConfig, WanModel, _dtype_for, _lin, config_from,
                                             sinusoidal, unpatchify)
from graft_core.families.wan.s2v.adapter import rows
from graft_core.patches import PatchContext, point, run_blocks

KEY = "wan_animate"
FACE_SIZE = 512
FACE_EVERY = 5  # a face block after blocks 0, 5, 10, ...
MOTION_BATCH = 8  # face crops per motion-encoder call (the reference's encode_bs)


@dataclass(frozen=True)
class AnimateConfig:
    base: WanConfig
    motion_dim: int = 512  # motion vector width (style_dim) = face encoder input
    motion_directions: int = 20
    face_heads: int = 4  # face tokens per latent frame (one zero padding token follows)
    face_hidden: int = 1024
    face_blocks: int = 8


def animate_config_from(header: dict[str, Any]) -> AnimateConfig:
    def shape(key: str) -> tuple[int, ...]:
        v = header[key]
        return tuple(int(d) for d in getattr(v, "shape", v))

    base = config_from(header)
    local = shape("face_encoder.conv1_local.conv.weight")
    hidden = shape("face_encoder.conv2.conv.weight")[0]
    blocks = len({k.split(".")[2] for k in header if k.startswith("face_adapter.fuser_blocks.") and k.endswith("linear2.weight")})
    return AnimateConfig(base=base, motion_dim=local[1], motion_directions=shape("motion_encoder.dec.direction.weight")[1],
                         face_heads=local[0] // hidden, face_hidden=hidden, face_blocks=blocks)


# -- motion encoder (LIA) ----------------------------------------------------------------------------------------------

def _kernel(k: tuple[int, ...] = (1, 3, 3, 1)) -> torch.Tensor:
    t = torch.tensor(k, dtype=torch.float32)
    t = t[None, :] * t[:, None]
    return t / t.sum()


class Blur(nn.Module):
    """`upfirdn2d` with up = down = 1: pad, then the (symmetric) FIR kernel per channel."""

    def __init__(self, pad: tuple[int, int]):
        super().__init__()
        self.register_buffer("kernel", _kernel())
        self.pad = pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p0, p1 = self.pad
        x = F.pad(x, [p0, p1, p0, p1])
        c = x.shape[1]
        w = torch.flip(self.kernel.to(x.dtype), [0, 1])[None, None].expand(c, 1, -1, -1)
        return F.conv2d(x, w, groups=c)


class EqualConv2d(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, stride: int = 1, padding: int = 0, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cout, cin, k, k))
        self.bias = nn.Parameter(torch.zeros(cout)) if bias else None
        self.scale = 1 / math.sqrt(cin * k * k)
        self.stride, self.padding = stride, padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = None if self.bias is None else self.bias.to(x.dtype)
        return F.conv2d(x, self.weight.to(x.dtype) * self.scale, b, stride=self.stride, padding=self.padding)


class EqualLinear(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cout, cin))
        self.bias = nn.Parameter(torch.zeros(cout))
        self.scale = 1 / math.sqrt(cin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(x.dtype) * self.scale, self.bias.to(x.dtype))


class FusedLeakyReLU(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x + self.bias.to(x.dtype), 0.2) * math.sqrt(2)


def conv_layer(cin: int, cout: int, k: int, downsample: bool = False, activate: bool = True, bias: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    if downsample:
        p = (4 - 2) + (k - 1)
        layers.append(Blur(((p + 1) // 2, p // 2)))
    layers.append(EqualConv2d(cin, cout, k, stride=2 if downsample else 1, padding=0 if downsample else k // 2, bias=bias and not activate))
    if activate:
        layers.append(FusedLeakyReLU(cout))
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = conv_layer(cin, cin, 3)
        self.conv2 = conv_layer(cin, cout, 3, downsample=True)
        self.skip = conv_layer(cin, cout, 1, downsample=True, activate=False, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.conv2(self.conv1(x)) + self.skip(x)) / math.sqrt(2)


_CHANNELS = {4: 512, 8: 512, 16: 512, 32: 512, 64: 256, 128: 128, 256: 64, 512: 32, 1024: 16}


class EncoderApp(nn.Module):
    def __init__(self, size: int, dim: int, channels: dict[int, int] | None = None):
        super().__init__()
        ch = channels or _CHANNELS
        log = int(math.log2(size))
        self.convs = nn.ModuleList([conv_layer(3, ch[size], 1)])
        cin = ch[size]
        for i in range(log, 2, -1):
            cout = ch[2 ** (i - 1)]
            self.convs.append(ResBlock(cin, cout))
            cin = cout
        self.convs.append(EqualConv2d(cin, dim, 4, padding=0, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = conv(x)
        return x.squeeze(-1).squeeze(-1)


class Encoder(nn.Module):
    def __init__(self, size: int, dim: int, directions: int, channels: dict[int, int] | None = None):
        super().__init__()
        self.net_app = EncoderApp(size, dim, channels)
        self.fc = nn.Sequential(*[EqualLinear(dim, dim) for _ in range(4)], EqualLinear(dim, directions))


class Direction(nn.Module):
    def __init__(self, dim: int, directions: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, directions))


class Synthesis(nn.Module):
    def __init__(self, dim: int, directions: int):
        super().__init__()
        self.direction = Direction(dim, directions)


class MotionEncoder(nn.Module):
    """LIA's `Generator` as Animate uses it: `get_motion(img)` = the motion head's coefficients on the QR-orthonormal
    motion directions (`input @ Q.T`, the reference's diag-embed sum), in float32."""

    def __init__(self, size: int = FACE_SIZE, dim: int = 512, directions: int = 20, channels: dict[int, int] | None = None):
        super().__init__()
        self.enc = Encoder(size, dim, directions, channels)
        self.dec = Synthesis(dim, directions)

    def get_motion(self, img: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        feat = self.enc.fc(self.enc.net_app(img.to(dtype)))
        q, _ = torch.linalg.qr(self.dec.direction.weight.float() + 1e-8)
        return feat.float() @ q.T


# -- face encoder and adapter ------------------------------------------------------------------------------------------

class CausalConv1d(nn.Module):
    def __init__(self, cin: int, cout: int, kernel: int = 3, stride: int = 1):
        super().__init__()
        self.pad = kernel - 1
        self.conv = nn.Conv1d(cin, cout, kernel, stride=stride)

    def forward(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        x = F.pad(x, (self.pad, 0), mode="replicate").to(_dtype_for(self.conv, dtype))
        return self.conv(x) if self.conv.weight.dtype == x.dtype else F.conv1d(x, self.conv.weight.to(x.dtype), self.conv.bias.to(x.dtype),
                                                                              self.conv.stride)


def _ln(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x.float(), (x.shape[-1],), eps=1e-6)


class FaceEncoder(nn.Module):
    def __init__(self, cfg: AnimateConfig):
        super().__init__()
        d, hid = cfg.base.dim, cfg.face_hidden
        self.heads = cfg.face_heads
        self.conv1_local = CausalConv1d(cfg.motion_dim, hid * cfg.face_heads, 3)
        self.conv2 = CausalConv1d(hid, hid, 3, stride=2)
        self.conv3 = CausalConv1d(hid, hid, 3, stride=2)
        self.out_proj = nn.Linear(hid, d)
        self.padding_tokens = nn.Parameter(torch.zeros(1, 1, 1, d))

    def forward(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """`x [B, T, motion_dim]` -> `[B, T', heads + 1, dim]` float32."""
        b = x.shape[0]
        y = self.conv1_local(x.transpose(1, 2), dtype)  # [B, heads * hid, T]
        y = y.reshape(b, self.heads, -1, y.shape[-1]).flatten(0, 1)  # (b n) c t
        y = F.silu(_ln(y.transpose(1, 2))).transpose(1, 2)
        y = F.silu(_ln(self.conv2(y, dtype).transpose(1, 2))).transpose(1, 2)
        y = F.silu(_ln(self.conv3(y, dtype).transpose(1, 2)))
        y = _lin(self.out_proj, y.to(dtype), dtype).float()  # [(b n), t', dim]
        y = y.reshape(b, self.heads, *y.shape[1:]).transpose(1, 2)
        return torch.cat([y, self.padding_tokens.float().expand(b, y.shape[1], 1, -1)], dim=2)


class FaceBlock(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.linear1_kv = nn.Linear(dim, dim * 2)
        self.linear1_q = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)
        self.q_norm = RMSNorm(dim // heads, 1e-6)
        self.k_norm = RMSNorm(dim // heads, 1e-6)

    def forward(self, x: torch.Tensor, motion: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """`x [B, T S, dim]` the video tokens, `motion [B, T, N, dim]` the face tokens per latent frame."""
        b, t, n, c = motion.shape
        kv = _lin(self.linear1_kv, _ln(motion).to(dtype), dtype)  # [B, T, N, 2C]
        k, v = kv.reshape(b, t, n, 2, self.heads, -1).unbind(3)  # "B L N (K H D)"
        q = _lin(self.linear1_q, _ln(x).to(dtype), dtype).reshape(b, x.shape[1], self.heads, -1)
        q = self.q_norm(q).to(dtype)
        k = self.k_norm(k).to(dtype)
        q = q.reshape(b * t, -1, self.heads, q.shape[-1])  # "B (L S) H D -> (B L) S H D"
        out = attention(q, k.reshape(b * t, n, self.heads, -1), v.to(dtype).reshape(b * t, n, self.heads, -1), layout="bshd").flatten(2)
        return _lin(self.linear2, out.reshape(b, -1, c), dtype).float()


class FaceAdapter(nn.Module):
    def __init__(self, cfg: AnimateConfig):
        super().__init__()
        self.fuser_blocks = nn.ModuleList([FaceBlock(cfg.base.dim, cfg.base.num_heads) for _ in range(cfg.face_blocks)])


# -- the network -------------------------------------------------------------------------------------------------------

class WanAnimateModel(WanModel):
    """`forward(x, t, context, clip, patch_ctx=...)` as the Wan network (`x` with the 20 conditioning channels, `clip`
    the reference's CLIP tokens), the pose latents and face pixels read from the patch context's entries."""

    def __init__(self, cfg: AnimateConfig, *, motion_channels: dict[int, int] | None = None, face_size: int = FACE_SIZE):
        super().__init__(cfg.base)
        self.animate = cfg
        d = cfg.base.dim
        self.pose_patch_embedding = nn.Conv3d(cfg.base.out_dim, d, kernel_size=cfg.base.patch, stride=cfg.base.patch)
        self.motion_encoder = MotionEncoder(face_size, cfg.motion_dim, cfg.motion_directions, motion_channels)
        self.face_encoder = FaceEncoder(cfg)
        self.face_adapter = FaceAdapter(cfg)
        self._motion: dict[tuple, torch.Tensor] = {}

    def motion_vectors(self, face: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        """`face [B, 3, T, S, S]` in -1..1 -> `[B, T, motion_dim]` (cached per face tensor)."""
        probe = face.reshape(-1)[:: max(1, face.numel() // 4096)].double()
        key = (id(face), face.data_ptr(), tuple(face.shape), str(dt), float(probe.sum()), float((probe * probe).sum()))
        hit = self._motion.get(key)
        if hit is None:
            dev = self.motion_encoder.dec.direction.weight.device
            b, _c, t = face.shape[:3]
            flat = face.to(dev, torch.float32).permute(0, 2, 1, 3, 4).flatten(0, 1)
            enc = self.motion_encoder
            out = torch.cat([enc.get_motion(flat[i:i + MOTION_BATCH], dt) for i in range(0, flat.shape[0], MOTION_BATCH)])
            hit = out.reshape(b, t, -1)
            if len(self._motion) >= 4:
                self._motion.clear()
            self._motion[key] = hit
        return hit

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, clip: torch.Tensor | None = None, *,
                patch_ctx: PatchContext | None = None, animate: dict[str, Any] | None = None, **_unused: Any) -> torch.Tensor:
        cfg, dt = self.config, self.compute_dtype
        b = x.shape[0]
        dev = x.device
        if animate is None:
            entries = getattr(patch_ctx, "entries", None) or []
            if not entries:
                raise ValueError("Wan Animate needs its pose and face inputs (Wan animate to video)")
            per = b // len(entries)
            animate = rows(entries, KEY, per, ("pose",), dev, "the Wan animate to video inputs")
            # the face motion of each entry, computed once per entry tensor (the same tensors every step)
            vecs = [self.motion_vectors(e.extras[KEY]["face"], dt) for e in entries]
            animate["motion"] = torch.cat([v.expand(per, *v.shape[1:]) if v.shape[0] == 1 else v for v in vecs]).to(dev)
        pe = self.patch_embedding
        tokens = pe(x.to(_dtype_for(pe, dt)))
        pose = self.pose_patch_embedding(animate["pose"].to(dev).to(_dtype_for(self.pose_patch_embedding, dt)))
        tokens = torch.cat([tokens[:, :, :1], tokens[:, :, 1:] + pose.to(tokens.dtype)], dim=2)
        grid = tuple(int(n) for n in tokens.shape[2:])
        seq = math.prod(grid)
        tokens = tokens.flatten(2).transpose(1, 2).float()
        freqs = self.freqs(grid, tokens.device)

        vec = animate.get("motion")
        if vec is None:
            vec = self.motion_vectors(animate["face"], dt)
        motion = self.face_encoder(vec.to(dev), dt)
        motion = torch.cat([motion.new_zeros(b, 1, *motion.shape[2:]), motion], dim=1)  # the reference frame has no face
        if motion.shape[1] != grid[0]:
            raise ValueError(f"the face video covers {motion.shape[1]} latent frames, the latent has {grid[0]}")

        tt = torch.as_tensor(t, device=dev).float().reshape(-1)
        emb = sinusoidal(cfg.freq_dim, tt.expand(b) if tt.numel() == 1 else tt)
        e = _lin(self.time_embedding[2], F.silu(_lin(self.time_embedding[0], emb.to(dt), dt).float()).to(dt), dt).float()
        e0 = _lin(self.time_projection[1], F.silu(e).to(dt), dt).float().unflatten(1, (6, cfg.dim))

        if context.shape[1] < C.TEXT_LEN:
            context = F.pad(context, (0, 0, 0, C.TEXT_LEN - context.shape[1]))
        ctx = _lin(self.text_embedding[2], self.text_embedding[1](_lin(self.text_embedding[0], context, dt)).to(dt), dt)
        img_len = 0
        if clip is not None and hasattr(self, "img_emb"):
            img = self.img_emb(clip, dt).to(ctx.dtype)
            img = img.expand(b, -1, -1) if img.shape[0] == 1 and b > 1 else img
            img_len = img.shape[1]
            ctx = torch.cat([img, ctx], dim=1)
        ctx = ctx.to(dt)

        pctx = patch_ctx or PatchContext()
        pctx.extras.update(e0=e0, context=ctx, context_img_len=img_len, freqs=freqs, grid=grid, seq_len=seq)
        tokens = point(PRE, tokens, pctx)
        face = self.face_adapter.fuser_blocks

        def run(block: WanBlock, h: torch.Tensor, i: int) -> torch.Tensor:
            h = block(h, e0, ctx, img_len, freqs, dt)
            if i % FACE_EVERY == 0 and i // FACE_EVERY < len(face):
                h = h + face[i // FACE_EVERY](h, motion, dt)
            return h

        tokens = run_blocks(BLOCKS, tokens, pctx, self.blocks, run)
        tokens = point(POST, tokens, pctx)
        return unpatchify(self.head(tokens, e, dt), grid, cfg.patch, cfg.out_dim)
