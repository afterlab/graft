"""The latent upscalers of Kandinsky 6.0 VSR (x2 and x4, on KVAE latents): residual 3-D convolution stacks whose norms are
modulated by the input latent, with nearest 2x upsampling stages.

After diffusers' latent_upscaler_kandinsky6_sr.py (Apache-2.0); see SOURCE.md. The x2 model of the release also stores
the x4-style backbone it was initialised from, which its forward never runs: it is not built here and its tensors are not
loaded (UNUSED), as the release's own GGUF loader does.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_restore.kandinsky_vsr.config import UpscalerConfig

X2_UNUSED = ("input_proj.", "pre_blocks.", "upsample_1.", "mid_blocks.", "mid_output_head.", "upsample_2.", "post_blocks.", "output_proj.")
X4_UNUSED = ("mid_output_head.",)


def unused(key: str, cfg: UpscalerConfig) -> bool:
    """Tensors of the bank file that no forward reads."""
    if not key.startswith("_models."):
        return False
    index, _, rest = key[len("_models."):].partition(".")
    return rest.startswith(X2_UNUSED if cfg.scales[int(index)] == 2 else X4_UNUSED)


class Conv3d(nn.Conv3d):
    """Conv3d that repeats the edge frames in time and zero-pads in space."""

    def __init__(self, cin: int, cout: int, kernel: int):
        super().__init__(cin, cout, kernel, padding=(0, kernel // 2, kernel // 2))
        self.tpad = kernel // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F.pad(x, (0, 0, 0, 0, self.tpad, self.tpad), mode="replicate"))


class RMSNorm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.scale = channels ** 0.5
        self.gamma = nn.Parameter(torch.ones(channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.float(), dim=1).to(x.dtype) * self.scale * self.gamma


class ModulatedNorm(nn.Module):
    def __init__(self, channels: int, zq_channels: int):
        super().__init__()
        self.norm = RMSNorm(channels)
        self.conv_y = nn.Conv3d(zq_channels, channels, kernel_size=1)
        self.conv_b = nn.Conv3d(zq_channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, zq: torch.Tensor) -> torch.Tensor:
        if zq.shape[2:] != x.shape[2:]:
            zq = F.interpolate(zq, size=x.shape[2:], mode="nearest")
        return self.norm(x) * self.conv_y(zq) + self.conv_b(zq)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, zq_channels: int):
        super().__init__()
        self.norm1 = ModulatedNorm(cin, zq_channels)
        self.conv1 = Conv3d(cin, cout, 3)
        self.norm2 = ModulatedNorm(cout, zq_channels)
        self.conv2 = Conv3d(cout, cout, 3)
        self.shortcut = nn.Identity() if cin == cout else nn.Conv3d(cin, cout, kernel_size=1)

    def forward(self, x: torch.Tensor, zq: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x, zq)))
        return self.shortcut(x) + self.conv2(F.silu(self.norm2(h, zq)))


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.spatial_conv = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.linear = nn.Conv3d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=(1, 2, 2), mode="nearest")
        return self.linear(x + self.spatial_conv(x))


class Head(nn.Module):
    def __init__(self, cin: int, cout: int, zq_channels: int):
        super().__init__()
        self.norm = ModulatedNorm(cin, zq_channels)
        self.conv = Conv3d(cin, cout, 3)

    def forward(self, x: torch.Tensor, zq: torch.Tensor) -> torch.Tensor:
        return self.conv(F.silu(self.norm(x, zq)))


class Finisher(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.spatial_conv = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.linear = nn.Conv3d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x + self.spatial_conv(x))


def _stack(widths: list[int], zq: int) -> nn.ModuleList:
    return nn.ModuleList([Block(widths[i], widths[i + 1], zq) for i in range(len(widths) - 1)])


class X2Branch(nn.Module):
    def __init__(self, cfg: UpscalerConfig):
        super().__init__()
        w1, w2, w3 = cfg.widths
        self.adapter = _stack([w1] * (cfg.adapter + 1), cfg.in_ch)
        self.finisher = Finisher(w1)
        self.mid_blocks = _stack([w1] + [w2] * cfg.mid, cfg.in_ch)
        self.upsample = Upsample(w2)
        self.blocks = _stack([w2] + [w3] * cfg.post, cfg.in_ch)
        self.output_proj = Head(w3, cfg.in_ch, cfg.in_ch)

    def forward(self, x: torch.Tensor, zq: torch.Tensor) -> torch.Tensor:
        for b in self.adapter:
            x = b(x, zq)
        x = self.finisher(x)
        for b in self.mid_blocks:
            x = b(x, zq)
        x = self.upsample(x)
        for b in self.blocks:
            x = b(x, zq)
        return self.output_proj(x, zq)


class X2(nn.Module):
    """The x2 model: its own input projection and tail."""

    def __init__(self, cfg: UpscalerConfig):
        super().__init__()
        self.mid_input_proj = nn.Sequential(Conv3d(cfg.in_ch, cfg.widths[0], 3))
        self.x2_branch = X2Branch(cfg)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.x2_branch(self.mid_input_proj(latent), latent)


class X4(nn.Module):
    """The x4 model: two 2x stages."""

    def __init__(self, cfg: UpscalerConfig):
        super().__init__()
        w1, w2, w3 = cfg.widths
        self.input_proj = nn.Sequential(Conv3d(cfg.in_ch, w1, 3))
        self.pre_blocks = _stack([w1] * (cfg.pre + 1), cfg.in_ch)
        self.upsample_1 = Upsample(w1)
        self.mid_blocks = _stack([w1] + [w2] * cfg.mid, cfg.in_ch)
        self.upsample_2 = Upsample(w2)
        self.post_blocks = _stack([w2] + [w3] * cfg.post, cfg.in_ch)
        self.output_proj = Head(w3, cfg.in_ch, cfg.in_ch)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(latent)
        for b in self.pre_blocks:
            x = b(x, latent)
        x = self.upsample_1(x)
        for b in self.mid_blocks:
            x = b(x, latent)
        x = self.upsample_2(x)
        for b in self.post_blocks:
            x = b(x, latent)
        return self.output_proj(x, latent)


class UpscalerBank(nn.Module):
    """[B, 64, T, h, w] scaled KVAE latents -> [B, 64, T, s h, s w] with the model of scale s."""

    def __init__(self, cfg: UpscalerConfig):
        super().__init__()
        self.cfg = cfg
        self._models = nn.ModuleList([X2(cfg) if s == 2 else X4(cfg) for s in cfg.scales])

    def forward(self, latent: torch.Tensor, scale: int) -> torch.Tensor:
        if scale not in self.cfg.scales:
            raise ValueError(f"the latent upscaler bank has no x{scale} model (it has {', '.join(f'x{s}' for s in self.cfg.scales)})")
        return self._models[self.cfg.scales.index(scale)](latent)
