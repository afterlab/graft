"""The SeedVR2 causal video VAE, ported from ByteDance-Seed/SeedVR `models/video_vae_v3/modules/attn_video_vae.py` and
`causal_inflation_lib.py` (Apache-2.0; itself a modification of diffusers' AutoencoderKL blocks).

8x spatial and 4x temporal compression to 16 channels; 3-D convolutions are causal in time (the first frame is repeated
in front instead of zero padding), group norms and the mid-block attention work per frame. Clips are encoded in
chunks of 1 + 4 frames then 4 frames, and decoded one latent frame at a time after the first two, carrying each
convolution's last input frames from chunk to chunk exactly as the release's memory states do (results equal to one
pass over the whole clip).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_restore.seedvr2.config import VAEConfig

GROUPS, EPS = 32, 1e-6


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
        if self.memory is not None:
            x = torch.cat([self.memory.to(x), x], dim=2)
        elif self.temporal_padding:
            x = torch.cat([x[:, :, :1].expand(-1, -1, 2 * self.temporal_padding, -1, -1), x], dim=2)
        keep = self.kernel_size[0] - self.stride[0]
        self.memory = x[:, :, -keep:].detach() if (keep > 0 and self.state != "off") else None
        return super().forward(x)


def group_norm(norm: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    """GroupNorm of each frame on its own (`[B, C, T, H, W]`)."""
    if x.ndim == 4:
        return norm(x)
    b, c, t, h, w = x.shape
    y = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    y = F.group_norm(y, norm.num_groups, norm.weight.to(y.dtype), norm.bias.to(y.dtype), norm.eps)
    return y.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


class ResnetBlock3D(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(GROUPS, cin, eps=EPS)
        self.conv1 = CausalConv3d(cin, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(GROUPS, cout, eps=EPS)
        self.conv2 = CausalConv3d(cout, cout, 3, padding=1)
        self.conv_shortcut = CausalConv3d(cin, cout, 1) if cin != cout else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(group_norm(self.norm1, x)))
        h = self.conv2(F.silu(group_norm(self.norm2, h)))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + h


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
        y = self.upscale_conv(x)
        b, _, f, h, w = y.shape
        c = y.shape[1] // (4 * z)
        # "b (x y z c) f h w -> b c (f z) (h x) (w y)"
        y = y.reshape(b, 2, 2, z, c, f, h, w).permute(0, 4, 5, 3, 6, 1, 7, 2).reshape(b, c, f * z, h * 2, w * 2)
        if self.temporal and self.conv.state != "active":
            y = torch.cat([y[:, :, :1], y[:, :, 2:]], dim=2)  # the first latent frame stands for one frame, not two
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
        return self.conv_out(F.silu(group_norm(self.conv_norm_out, x)))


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
        return self.conv_out(F.silu(group_norm(self.conv_norm_out, x)))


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
        if t > 1 + chunk:
            parts = [x[:, :, : 1 + chunk]] + list(x[:, :, 1 + chunk:].split(chunk, dim=2))
        else:
            parts = [x]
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
        if t > 1 + chunk:
            parts = [z[:, :, : 1 + chunk]] + list(z[:, :, 1 + chunk:].split(chunk, dim=2))
        else:
            parts = [z]
        outs = []
        try:
            for i, p in enumerate(parts):
                self._state(self.decoder, "off" if len(parts) == 1 else ("init" if i == 0 else "active"))
                outs.append(self.decoder(p))
        finally:
            self._state(self.decoder, "off")
        return torch.cat(outs, dim=2)
