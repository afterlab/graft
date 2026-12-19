"""The SeedVR2 causal video VAE, ported from ByteDance-Seed/SeedVR `models/video_vae_v3/modules/attn_video_vae.py` and
`causal_inflation_lib.py` (Apache-2.0; itself a modification of diffusers' AutoencoderKL blocks).

8x spatial and 4x temporal compression to 16 channels; 3-D convolutions are causal in time (the first frame is repeated
in front instead of zero padding), group norms and the mid-block attention work per frame. Clips are encoded one frame and
then 4 frames at a time, and decoded one latent frame at a time, carrying each convolution's last input frames from chunk to
chunk as the release's memory states do (results equal to one pass over the whole clip).

Memory: a convolution runs over bands of rows with the rows its kernel reaches beside them (equal to one call; the
release's `conv_max_mem`), the carried frames are copies and not views (a view keeps the whole feature map alive), and
norms work frame by frame.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_restore.seedvr2.config import VAEConfig

GROUPS, EPS = 32, 1e-6
BAND_BYTES = 256 << 20  # input of one convolution call; larger ones run in bands of rows
BYTES_PER_PIXEL_IMAGE, BYTES_PER_PIXEL_CLIP = 2000, 16000  # bf16 activations of the decode per output pixel (measured), over
BYTES_BASE = 1100 << 20  # this


def workspace(height: int, width: int, frames: int, itemsize: int = 2) -> int:
    """The activations of encoding or decoding `frames` frames of `height` x `width` px (the decode, which is the larger one),
    in bytes."""
    per_pixel = BYTES_PER_PIXEL_CLIP if frames > 1 else BYTES_PER_PIXEL_IMAGE
    return height * width * per_pixel * itemsize // 2 + BYTES_BASE


class CausalConv3d(nn.Conv3d):
    """Conv3d with causal temporal padding (head frames repeated) and a carried memory of its last input frames."""

    def __init__(self, cin: int, cout: int, kernel, stride=1, padding=0, bias: bool = True):
        k = (kernel,) * 3 if isinstance(kernel, int) else tuple(kernel)
        s = (stride,) * 3 if isinstance(stride, int) else tuple(stride)
        p = (padding,) * 3 if isinstance(padding, int) else tuple(padding)
        super().__init__(cin, cout, k, s, (0, p[1], p[2]), bias=bias)
        self.temporal_padding = p[0]
        self.memory: torch.Tensor | None = None
        self.state = "off"  # off | init | active

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.state != "active":
            self.memory = None
        head = None  # the frames in front of x
        if self.memory is not None:
            head = self.memory.to(x)
        elif self.temporal_padding:
            head = x[:, :, :1].expand(-1, -1, 2 * self.temporal_padding, -1, -1)
        keep = self.kernel_size[0] - self.stride[0]
        if keep > 0 and self.state != "off":
            tail = x[:, :, -keep:]
            if tail.shape[2] < keep and head is not None:
                tail = torch.cat([head[:, :, tail.shape[2] - keep:], tail], dim=2)
            self.memory = tail.detach().clone()
        else:
            self.memory = None
        return self._banded(head, x)

    def _banded(self, head: torch.Tensor | None, x: torch.Tensor) -> torch.Tensor:
        """The convolution of `head` + `x` (joined in time), in bands of output rows."""
        k, s, p = self.kernel_size[1], self.stride[1], self.padding[1]
        b, _, t, h, w = x.shape
        t += 0 if head is None else head.shape[2]
        rows_out = (h + 2 * p - k) // s + 1
        band = max(8, BAND_BYTES // max(1, b * x.shape[1] * t * w * s * x.element_size()))
        if band >= rows_out:
            return super().forward(x if head is None else torch.cat([head, x], dim=2))
        out = None
        for a in range(0, rows_out, band):
            e = min(a + band, rows_out)
            # output row r reads the input rows s * r - p ... s * r - p + k - 1; with padding the band carries its neighbours
            # and the rows the padding made wrong are cut off again (stride 1 only, as every padded convolution here)
            lo, hi = max(0, s * a - p), min(h, s * (e - 1) - p + k)
            part = x[:, :, :, lo:hi] if head is None else torch.cat([head[:, :, :, lo:hi], x[:, :, :, lo:hi]], dim=2)
            y = super().forward(part)
            first = a - lo if p else 0
            if out is None:
                out = y.new_empty(b, y.shape[1], y.shape[2], rows_out, y.shape[4])
            out[:, :, :, a:e] = y[:, :, :, first:first + e - a]
        return out


def group_norm(norm: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    """GroupNorm of each frame on its own (`[B, C, T, H, W]`)."""
    if x.ndim == 4:
        return norm(x)
    weight, bias = norm.weight.to(x.dtype), norm.bias.to(x.dtype)
    out = torch.empty_like(x)
    for i in range(x.shape[2]):
        out[:, :, i] = F.group_norm(x[:, :, i], norm.num_groups, weight, bias, norm.eps)
    return out


def norm_silu(norm: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    return F.silu(group_norm(norm, x), inplace=True)


class ResnetBlock3D(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(GROUPS, cin, eps=EPS)
        self.conv1 = CausalConv3d(cin, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(GROUPS, cout, eps=EPS)
        self.conv2 = CausalConv3d(cout, cout, 3, padding=1)
        self.conv_shortcut = CausalConv3d(cin, cout, 1) if cin != cout else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(norm_silu(self.norm1, x))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        h = self.conv2(norm_silu(self.norm2, h))
        return h.add_(x)


class FrameAttention(nn.Module):
    """diffusers' single-head VAE attention (group norm, q/k/v/out linears, residual), applied to each frame."""

    def __init__(self, c: int):
        super().__init__()
        self.group_norm = nn.GroupNorm(GROUPS, c, eps=EPS)
        self.to_q, self.to_k, self.to_v = nn.Linear(c, c), nn.Linear(c, c), nn.Linear(c, c)
        self.to_out = nn.ModuleList([nn.Linear(c, c)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from graft_core.components.attention import attention

        b, c, t, h, w = x.shape
        y = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        r = y
        y = group_norm(self.group_norm, y).reshape(b * t, c, h * w).transpose(1, 2)
        q, k, v = (m(y)[:, None] for m in (self.to_q, self.to_k, self.to_v))
        o = attention(q.float(), k.float(), v.float()).to(y.dtype)[:, 0]  # upcast softmax, as the release
        o = self.to_out[0](o).transpose(1, 2).reshape(b * t, c, h, w) + r
        return o.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


class MidBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock3D(c, c), ResnetBlock3D(c, c)])
        self.attentions = nn.ModuleList([FrameAttention(c)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        return self.resnets[1](self.attentions[0](x))


class Downsample3D(nn.Module):
    def __init__(self, c: int, temporal: bool):
        super().__init__()
        self.conv = CausalConv3d(c, c, (3 if temporal else 1, 3, 3), stride=(2 if temporal else 1, 2, 2), padding=(1 if temporal else 0, 0, 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Upsample3D(nn.Module):
    def __init__(self, c: int, temporal: bool):
        super().__init__()
        self.temporal = temporal
        self.upscale_conv = nn.Conv3d(c, c * 4 * (2 if temporal else 1), 1)
        self.conv = CausalConv3d(c, c, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = 2 if self.temporal else 1
        b, c, f, h, w = x.shape
        first = self.temporal and self.conv.state != "active"
        y = x.new_empty(b, c, f * z - int(first), h * 2, w * 2)
        for i in range(f):  # frame by frame: "b (x y z c) h w -> b c z (h x) (w y)"
            part = self.upscale_conv(x[:, :, i:i + 1]).reshape(b, 2, 2, z, c, h, w).permute(0, 4, 3, 5, 1, 6, 2).reshape(b, c, z, h * 2, w * 2)
            if first:  # the first latent frame stands for one frame, not two
                at = 0 if i == 0 else i * z - 1
                y[:, :, at:at + (1 if i == 0 else z)] = part[:, :, :1] if i == 0 else part
            else:
                y[:, :, i * z:(i + 1) * z] = part
        return self.conv(y)


class DownBlock(nn.Module):
    def __init__(self, cin: int, cout: int, layers: int, down: bool, temporal: bool):
        super().__init__()
        self.resnets = nn.ModuleList(ResnetBlock3D(cin if i == 0 else cout, cout) for i in range(layers))
        if down:
            self.downsamplers = nn.ModuleList([Downsample3D(cout, temporal)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for r in self.resnets:
            x = r(x)
        if hasattr(self, "downsamplers"):
            x = self.downsamplers[0](x)
        return x


class UpBlock(nn.Module):
    def __init__(self, cin: int, cout: int, layers: int, up: bool, temporal: bool):
        super().__init__()
        self.resnets = nn.ModuleList(ResnetBlock3D(cin if i == 0 else cout, cout) for i in range(layers))
        if up:
            self.upsamplers = nn.ModuleList([Upsample3D(cout, temporal)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for r in self.resnets:
            x = r(x)
        if hasattr(self, "upsamplers"):
            x = self.upsamplers[0](x)
        return x


class Encoder(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        ch = cfg.channels
        n = len(ch)
        self.conv_in = CausalConv3d(3, ch[0], 3, padding=1)
        # temporal downsampling in the last two downsampling blocks (temporal_down_num = 2)
        self.down_blocks = nn.ModuleList(
            DownBlock(ch[max(i - 1, 0)], ch[i], cfg.layers, down=i < n - 1, temporal=i >= n - 3) for i in range(n))
        self.mid_block = MidBlock(ch[-1])
        self.conv_norm_out = nn.GroupNorm(GROUPS, ch[-1], eps=EPS)
        self.conv_out = CausalConv3d(ch[-1], 2 * cfg.latent, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for b in self.down_blocks:
            x = b(x)
        x = self.mid_block(x)
        return self.conv_out(norm_silu(self.conv_norm_out, x))


class Decoder(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        rev = list(reversed(cfg.channels))
        n = len(rev)
        self.conv_in = CausalConv3d(cfg.latent, rev[0], 3, padding=1)
        self.mid_block = MidBlock(rev[0])
        self.up_blocks = nn.ModuleList(
            UpBlock(rev[max(i - 1, 0)], rev[i], cfg.layers + 1, up=i < n - 1, temporal=i < 2) for i in range(n))
        self.conv_norm_out = nn.GroupNorm(GROUPS, rev[-1], eps=EPS)
        self.conv_out = CausalConv3d(rev[-1], 3, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.mid_block(self.conv_in(z))
        for b in self.up_blocks:
            x = b(x)
        return self.conv_out(norm_silu(self.conv_norm_out, x))


class SeedVR2VAE(nn.Module):
    def __init__(self, cfg: VAEConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.has_encoder:
            self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)

    def _state(self, part: nn.Module, state: str) -> None:
        for m in part.modules():
            if isinstance(m, CausalConv3d):
                m.state = state
                if state != "active":
                    m.memory = None

    @torch.inference_mode()
    def encode(self, x: torch.Tensor, chunk: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
        """`x` `[B, 3, T, H, W]` in -1..1 with T = 1 + 4n and H, W multiples of 8 -> (mean, std) `[B, 16, 1 + n, H/8, W/8]`."""
        if not hasattr(self, "encoder"):
            raise RuntimeError("this VAE file has no encoder")
        t = x.shape[2]
        parts = [x] if t <= 1 or chunk >= t else [x[:, :, :1], *x[:, :, 1:].split(chunk, dim=2)]
        outs = []
        try:
            for i, p in enumerate(parts):
                self._state(self.encoder, "off" if len(parts) == 1 else ("init" if i == 0 else "active"))
                outs.append(self.encoder(p))
        finally:
            self._state(self.encoder, "off")
        h = torch.cat(outs, dim=2)
        mean, logvar = h.chunk(2, dim=1)
        return mean, torch.exp(0.5 * logvar.clamp(-30.0, 20.0))

    @torch.inference_mode()
    def decode(self, z: torch.Tensor, chunk: int = 1) -> torch.Tensor:
        """`z` `[B, 16, 1 + n, h, w]` -> `[B, 3, 1 + 4n, 8h, 8w]` in about -1..1."""
        t = z.shape[2]
        parts = [z] if t <= 1 or chunk >= t else [z[:, :, :1], *z[:, :, 1:].split(chunk, dim=2)]
        outs = []
        try:
            for i, p in enumerate(parts):
                self._state(self.decoder, "off" if len(parts) == 1 else ("init" if i == 0 else "active"))
                outs.append(self.decoder(p))
        finally:
            self._state(self.decoder, "off")
        return torch.cat(outs, dim=2)
