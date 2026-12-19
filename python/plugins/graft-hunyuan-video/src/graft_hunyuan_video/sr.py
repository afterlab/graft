"""HunyuanVideo 1.5 super-resolution: the latent upsamplers and the condition of the super-resolution transformer.

The release upscales a finished 480p (or 720p) clip in latent space (technical report section 3.2 and figure 3, section 4.3):
a separately trained latent upsampler maps the low-resolution latent onto the high-resolution grid, noise is added to that
latent, and the super-resolution transformer (the base DiT initialised from T2V, input widened from 65 to 98 channels)
denoises a fresh noise latent with it concatenated along the channels; the VAE decodes the result. The distilled 720p and
1080p transformers sample with flow shift 2, CFG 1, 6 / 8 steps, and carry the MeanFlow time embedder.

Written from the report and the released files' tensor layout and configs only (no upstream code exists outside the
Tencent repository, which is not used, and diffusers has no super-resolution pipeline). What the layout leaves open is
one place, `Conventions`, each with the reading used here:

- the 98 input channels: the noisy latent, then the 65 channels the base model already reads (condition latent and its
  mask), then the 33 new ones: the low-resolution latent and a mask of ones;
- the noise added to the upsampled latent mixes like a flow-matching sample, `(1 - s) x + s noise`, s = 0.7 by default;
- the latent is resized to the target grid (bilinear, per frame) before the upsampler, which keeps the grid: neither
  network has a resampling layer (720p: `in_conv`, 16 residual blocks of three causal 3x3x3 convolutions, `out_conv`;
  1080p: `conv_in`, two levels of VAE-style residual blocks 256 -> 512 wide with channel RMS norms, `norm_out`,
  `conv_out`), and neither adds its input back (`global_residual` / `is_residual` false in the configs);
- the activation between the 720p upsampler's convolutions is SiLU (the VAE's), none after `in_conv`.

The 720p stage is checked with the released weights: the upsampler, the channel order and the noise mix give the numbers of an
independent implementation, less added noise burns the colours. The 1080p stage is checked on its layout only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_hunyuan_video.vae import CausalConv, Level, RMSNorm

SR_KEY = "sr_latent"  # [1 or B, 32, T, H, W] the noise-augmented upsampled latent (model space)
NOISE_AUGMENTATION = 0.7
LOADER = "graft_hunyuan_video.latent_upsampler"


@dataclass(frozen=True)
class Conventions:
    lr_first: bool = False  # True: [lr, lr mask, cond, cond mask] after the noisy latent
    lr_mask: float = 1.0
    noise_mix: str = "flow"  # flow: (1 - s) x + s n; add: x + s n
    resize: str = "bilinear"
    act: str = "silu"


CONVENTIONS = Conventions()


class NotUpsampler(ValueError):
    """The file is not a HunyuanVideo 1.5 latent upsampler."""


class ConvStack(nn.Module):
    """`blocks.N.block`: conv, act, conv, act, conv, added to the input."""

    def __init__(self, dim: int, act: str):
        super().__init__()
        act_mod = nn.SiLU() if act == "silu" else nn.ReLU()
        self.block = nn.Sequential(CausalConv(dim, dim), act_mod, CausalConv(dim, dim), act_mod, CausalConv(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class Upsampler720(nn.Module):
    """The 720p latent upsampler (`SRTo720pUpsampler`): in_conv, residual conv stacks, out_conv."""

    def __init__(self, cin: int, hidden: int, cout: int, blocks: int, act: str = "silu"):
        super().__init__()
        self.in_conv = CausalConv(cin, hidden)
        self.blocks = nn.ModuleList([ConvStack(hidden, act) for _ in range(blocks)])
        self.out_conv = CausalConv(hidden, cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_conv(x)
        for b in self.blocks:
            h = b(h)
        return self.out_conv(h)


class Upsampler1080(nn.Module):
    """The 1080p latent upsampler (`SRTo1080pUpsampler`): conv_in, VAE residual levels, RMS norm, SiLU, conv_out."""

    def __init__(self, cin: int, widths: list[int], layers: int, cout: int):
        super().__init__()
        self.conv_in = CausalConv(cin, widths[0])
        self.up = nn.ModuleList()
        prev = widths[0]
        for w in widths:
            self.up.append(Level(prev, w, layers, None))
            prev = w
        self.norm_out = RMSNorm(widths[-1])
        self.conv_out = CausalConv(widths[-1], cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        for level in self.up:
            h = level(h)
        return self.conv_out(F.silu(self.norm_out(h)))


def _count(shapes: dict[str, tuple[int, ...]], pattern: str) -> int:
    rx = re.compile(pattern)
    ids = {int(m.group(1)) for k in shapes for m in [rx.match(k)] if m}
    return max(ids) + 1 if ids else 0


def build_from_shapes(shapes: dict[str, tuple[int, ...]]) -> tuple[nn.Module, str]:
    """The upsampler a header describes, on the default device (callers wrap it in `empty_module` for meta), and its
    kind ("720p" | "1080p")."""
    act = CONVENTIONS.act
    if "in_conv.conv.weight" in shapes:
        hidden, cin = shapes["in_conv.conv.weight"][:2]
        cout = shapes["out_conv.conv.weight"][0]
        return Upsampler720(cin, hidden, cout, _count(shapes, r"blocks\.(\d+)\."), act), "720p"
    if "conv_in.conv.weight" in shapes and "up.0.block.0.conv1.conv.weight" in shapes:
        levels = _count(shapes, r"up\.(\d+)\.")
        widths = [shapes[f"up.{i}.block.0.conv1.conv.weight"][0] for i in range(levels)]
        layers = _count(shapes, r"up\.0\.block\.(\d+)\.")
        return Upsampler1080(shapes["conv_in.conv.weight"][1], widths, layers, shapes["conv_out.conv.weight"][0]), "1080p"
    raise NotUpsampler("no in_conv / conv_in + up levels: not a HunyuanVideo 1.5 latent upsampler")


def load(path: str | Path) -> nn.Module:
    """The upsampler of a file, float32 on the CPU (the release files are float32, 0.2 to 0.3 GB)."""
    from safetensors.torch import load_file

    from graft_core.toolkit.weights import empty_module

    state = load_file(str(path))
    shapes = {k: tuple(v.shape) for k, v in state.items()}
    model, kind = empty_module(lambda: build_from_shapes(shapes))
    missing, unexpected = model.load_state_dict({k: v.float() for k, v in state.items()}, strict=False, assign=True)
    if missing or unexpected:
        raise NotUpsampler(f"{Path(path).name}: {len(missing)} missing / {len(unexpected)} unexpected tensors "
                           f"(e.g. {(missing or unexpected)[:3]})")
    model.kind = kind
    return model.eval().requires_grad_(False)


def resize(latent: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """[B, C, T, h0, w0] -> [B, C, T, h, w], each frame resized (`Conventions.resize`)."""
    b, c, t, h0, w0 = latent.shape
    if (h0, w0) == (h, w):
        return latent
    frames = latent.permute(0, 2, 1, 3, 4).reshape(b * t, c, h0, w0).float()
    mode = CONVENTIONS.resize
    out = F.interpolate(frames, size=(h, w), mode=mode, align_corners=False if mode in ("bilinear", "bicubic") else None)
    return out.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


@torch.inference_mode()
def upsample(module: nn.Module, latent: torch.Tensor, h: int, w: int, device: torch.device) -> torch.Tensor:
    """The upsampled latent [B, C, T, h, w] (float32, CPU): resized to the grid, then through the upsampler."""
    x = resize(latent.float(), h, w)
    outs = [module(x[i : i + 1].to(device)).float().cpu() for i in range(x.shape[0])]
    return torch.cat(outs)


def augment(latent: torch.Tensor, strength: float, seed: int) -> torch.Tensor:
    """The noise the release adds to the upsampled latent before the transformer reads it (`Conventions.noise_mix`)."""
    if strength <= 0:
        return latent.float()
    gen = torch.Generator().manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    noise = torch.randn(latent.shape, generator=gen, dtype=torch.float32)
    if CONVENTIONS.noise_mix == "add":
        return latent.float() + strength * noise
    return (1.0 - strength) * latent.float() + strength * noise


def condition(cond: torch.Tensor, lr: torch.Tensor | None) -> torch.Tensor:
    """The channels after the noisy latent: `cond` [b, C + 1, T, H, W] (condition latent + its mask) and, for the
    super-resolution model, the low-resolution latent [b, C, T, H, W] with its mask."""
    if lr is None:
        return cond
    mask = torch.full((lr.shape[0], 1, *lr.shape[2:]), CONVENTIONS.lr_mask, dtype=cond.dtype)
    extra = torch.cat([lr.to(cond.dtype), mask], dim=1)
    return torch.cat([extra, cond] if CONVENTIONS.lr_first else [cond, extra], dim=1)


def describe(module: Any) -> str:
    kind = getattr(module, "kind", "?")
    n = sum(p.numel() for p in module.parameters())
    return f"{kind} latent upsampler, {n / 1e6:.1f}M parameters"
