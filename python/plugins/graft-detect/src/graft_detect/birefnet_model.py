"""BiRefNet (bilateral reference segmentation, MIT) for background removal and matting.

A Swin transformer encoder run twice (full and half resolution, features concatenated), a squeeze block, and a decoder
with deformable ASPP blocks, gradient attention and patch-split input guidance. The layer names follow the published
files so they load as they are; training-only parts (multi-scale outputs, auxiliary heads) exist only so that the file
loads strictly. The architecture follows the reference implementation (github.com/ZhengPeng7/BiRefNet and the Swin
transformer of Microsoft, both MIT); the size of the network (embedding width, depths, heads, window) is read from the
file's shapes, so the general, high-resolution and matting files and the lite variants build from the same code.
Nothing is imported from a remote code repository.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import graft as g
import torch
import torch.nn as nn
import torch.nn.functional as F
from graft_core.toolkit.attention import attention

PROBE = "bb.patch_embed.proj.weight"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Config:
    embed: int
    depths: tuple[int, ...]
    heads: tuple[int, ...]
    window: int


def config_from(state: dict[str, torch.Tensor], name: str) -> Config:
    """The Swin size from the file's shapes; a file that is not a BiRefNet is refused."""
    probe = state.get(PROBE)
    if probe is None or "decoder.ipt_blk5.conv1.weight" not in state or "squeeze_module.0.conv_in.weight" not in state:
        raise g.ModelLoadError(f"{name} is not a BiRefNet file (no Swin encoder with the reference decoder)")
    depths = [0, 0, 0, 0]
    for key in state:
        m = re.fullmatch(r"bb\.layers\.(\d)\.blocks\.(\d+)\.norm1\.weight", key)
        if m:
            depths[int(m.group(1))] = max(depths[int(m.group(1))], int(m.group(2)) + 1)
    heads = tuple(int(state[f"bb.layers.{i}.blocks.0.attn.relative_position_bias_table"].shape[1]) for i in range(4))
    side = round(int(state["bb.layers.0.blocks.0.attn.relative_position_bias_table"].shape[0]) ** 0.5)
    if tuple(probe.shape[1:]) != (3, 4, 4) or min(depths) < 1 or side % 2 == 0:
        raise g.Unsupported(f"{name}: unknown BiRefNet encoder layout")
    return Config(int(probe.shape[0]), tuple(depths), heads, (side + 1) // 2)


def _windows(x: torch.Tensor, w: int) -> torch.Tensor:
    b, h, wd, c = x.shape
    return x.view(b, h // w, w, wd // w, w, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, w * w, c)


def _unwindows(x: torch.Tensor, w: int, h: int, wd: int) -> torch.Tensor:
    c = x.shape[-1]
    return x.view(-1, h // w, wd // w, w, w, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, h, wd, c)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class WindowAttention(nn.Module):
    def __init__(self, dim: int, window: int, heads: int):
        super().__init__()
        self.window, self.heads = window, heads
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        coords = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0)
        index = (rel[:, :, 0] + window - 1) * (2 * window - 1) + (rel[:, :, 1] + window - 1)
        self.register_buffer("relative_position_index", index)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """`x` is [windows * batch, tokens, dim]; `mask` the [windows, tokens, tokens] shift mask or None."""
        b, n, c = x.shape
        h = self.heads
        q, k, v = self.qkv(x).reshape(b, n, 3, h, c // h).permute(2, 0, 3, 1, 4)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(n, n, h).permute(2, 0, 1).to(q.dtype)
        if mask is None:
            out = attention(q, k, v, mask=bias[None])
        else:
            nw = mask.shape[0]
            q, k, v = (t.reshape(b // nw, nw, h, n, c // h) for t in (q, k, v))
            out = attention(q, k, v, mask=bias[None, None] + mask[None, :, None].to(q.dtype)).reshape(b, h, n, c // h)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class SwinBlock(nn.Module):
    def __init__(self, dim: int, heads: int, window: int, shift: int):
        super().__init__()
        self.window, self.shift = window, shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, dim * 4)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        b, h, w, c = x.shape
        ws = self.window
        y = self.norm1(x)
        pad_r, pad_b = (ws - w % ws) % ws, (ws - h % ws) % ws
        y = F.pad(y, (0, 0, 0, pad_r, 0, pad_b))
        hp, wp = y.shape[1:3]
        if self.shift:
            y = torch.roll(y, (-self.shift, -self.shift), (1, 2))
        y = _unwindows(self.attn(_windows(y, ws), mask if self.shift else None), ws, hp, wp)
        if self.shift:
            y = torch.roll(y, (self.shift, self.shift), (1, 2))
        x = x + y[:, :h, :w, :]
        return x + self.mlp(self.norm2(x))


class PatchMerging(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[1:3]
        if h % 2 or w % 2:
            x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], -1)
        return self.reduction(self.norm(x))


class SwinStage(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, window: int, down: bool):
        super().__init__()
        self.window = window
        self.blocks = nn.ModuleList(SwinBlock(dim, heads, window, 0 if i % 2 == 0 else window // 2) for i in range(depth))
        self.downsample = PatchMerging(dim) if down else None

    def shift_mask(self, h: int, w: int, like: torch.Tensor) -> torch.Tensor:
        ws, sh = self.window, self.window // 2
        hp, wp = -(-h // ws) * ws, -(-w // ws) * ws
        img = torch.zeros((1, hp, wp, 1), device=like.device)
        n = 0
        for hs in (slice(0, -ws), slice(-ws, -sh), slice(-sh, None)):
            for wsl in (slice(0, -ws), slice(-ws, -sh), slice(-sh, None)):
                img[:, hs, wsl, :] = n
                n += 1
        win = _windows(img, ws).squeeze(-1)
        diff = win.unsqueeze(1) - win.unsqueeze(2)
        return torch.where(diff != 0, -100.0, 0.0).to(like.dtype)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = self.shift_mask(x.shape[1], x.shape[2], x)
        for blk in self.blocks:
            x = blk(x, mask)
        return x, (self.downsample(x) if self.downsample is not None else x)


class PatchEmbed(nn.Module):
    def __init__(self, embed: int):
        super().__init__()
        self.proj = nn.Conv2d(3, embed, 4, 4)
        self.norm = nn.LayerNorm(embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        x = F.pad(x, (0, (4 - w % 4) % 4, 0, (4 - h % 4) % 4))
        return self.norm(self.proj(x).permute(0, 2, 3, 1))


class Swin(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.patch_embed = PatchEmbed(cfg.embed)
        self.layers = nn.ModuleList(
            SwinStage(cfg.embed * 2**i, cfg.depths[i], cfg.heads[i], cfg.window, i < 3) for i in range(4))
        for i in range(4):
            self.add_module(f"norm{i}", nn.LayerNorm(cfg.embed * 2**i))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.patch_embed(x)
        outs = []
        for i, layer in enumerate(self.layers):
            out, x = layer(x)
            outs.append(getattr(self, f"norm{i}")(out).permute(0, 3, 1, 2).contiguous())
        return outs


class DeformableConv(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, pad: int):
        super().__init__()
        self.pad = pad
        self.offset_conv = nn.Conv2d(cin, 2 * k * k, k, 1, pad)
        self.modulator_conv = nn.Conv2d(cin, k * k, k, 1, pad)
        self.regular_conv = nn.Conv2d(cin, cout, k, 1, pad, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from torchvision.ops import deform_conv2d

        return deform_conv2d(x, self.offset_conv(x), self.regular_conv.weight, None, padding=self.pad, mask=2.0 * torch.sigmoid(self.modulator_conv(x)))


class DeformBranch(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, pad: int):
        super().__init__()
        self.atrous_conv = DeformableConv(cin, cout, k, pad)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.atrous_conv(x)))


class ASPPDeformable(nn.Module):
    def __init__(self, cin: int, mid: int = 256):
        super().__init__()
        self.aspp1 = DeformBranch(cin, mid, 1, 0)
        self.aspp_deforms = nn.ModuleList(DeformBranch(cin, mid, k, k // 2) for k in (1, 3, 7))
        self.global_avg_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU())
        self.conv1 = nn.Conv2d(mid * 5, cin, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.aspp1(x)
        pooled = F.interpolate(self.global_avg_pool(x), size=x1.shape[2:], mode="bilinear", align_corners=True)
        y = torch.cat([x1, *(b(x) for b in self.aspp_deforms), pooled], 1)
        return F.relu(self.bn1(self.conv1(y)))


class DecBlock(nn.Module):
    def __init__(self, cin: int, cout: int, mid: int = 64):
        super().__init__()
        self.conv_in = nn.Conv2d(cin, mid, 3, 1, 1)
        self.bn_in = nn.BatchNorm2d(mid)
        self.dec_att = ASPPDeformable(mid)
        self.conv_out = nn.Conv2d(mid, cout, 3, 1, 1)
        self.bn_out = nn.BatchNorm2d(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn_out(self.conv_out(self.dec_att(F.relu(self.bn_in(self.conv_in(x))))))


class Lateral(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1)

    def forward(self, x):
        return self.conv(x)


class SimpleConvs(nn.Module):
    def __init__(self, cin: int, cout: int, mid: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, mid, 3, 1, 1)
        self.conv_out = nn.Conv2d(mid, cout, 3, 1, 1)

    def forward(self, x):
        return self.conv_out(self.conv1(x))


def _split(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """The picture cut into a grid of `ref`-sized patches, the patches stacked as channels (colour, row, column)."""
    b, c, h, w = x.shape
    gh, gw = h // ref.shape[2], w // ref.shape[3]
    return x.view(b, c, gh, h // gh, gw, w // gw).permute(0, 1, 2, 4, 3, 5).reshape(b, c * gh * gw, h // gh, w // gw)


def _up(x: torch.Tensor, size) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=True)


class Decoder(nn.Module):
    def __init__(self, ch: list[int]):
        super().__init__()
        self.ipt_blk5 = SimpleConvs(3 * 2**10, ch[0] // 8)
        self.ipt_blk4 = SimpleConvs(3 * 2**8, ch[0] // 8)
        self.ipt_blk3 = SimpleConvs(3 * 2**6, ch[1] // 8)
        self.ipt_blk2 = SimpleConvs(3 * 2**4, ch[2] // 8)
        self.ipt_blk1 = SimpleConvs(3, ch[3] // 8)
        self.decoder_block4 = DecBlock(ch[0] + ch[0] // 8, ch[1])
        self.decoder_block3 = DecBlock(ch[1] + ch[0] // 8, ch[2])
        self.decoder_block2 = DecBlock(ch[2] + ch[1] // 8, ch[3])
        self.decoder_block1 = DecBlock(ch[3] + ch[2] // 8, ch[3] // 2)
        self.conv_out1 = nn.Sequential(nn.Conv2d(ch[3] // 2 + ch[3] // 8, 1, 1))
        self.lateral_block4 = Lateral(ch[1], ch[1])
        self.lateral_block3 = Lateral(ch[2], ch[2])
        self.lateral_block2 = Lateral(ch[3], ch[3])
        for i, c in ((4, ch[1]), (3, ch[2]), (2, ch[3])):  # multi-scale outputs and auxiliary heads: training only, kept so the file loads strictly
            setattr(self, f"conv_ms_spvn_{i}", nn.Conv2d(c, 1, 1))
            setattr(self, f"gdt_convs_{i}", nn.Sequential(nn.Conv2d(c, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU()))
            setattr(self, f"gdt_convs_pred_{i}", nn.Sequential(nn.Conv2d(16, 1, 1)))
            setattr(self, f"gdt_convs_attn_{i}", nn.Sequential(nn.Conv2d(16, 1, 1)))

    def _gate(self, i: int, p: torch.Tensor) -> torch.Tensor:
        return p * getattr(self, f"gdt_convs_attn_{i}")(getattr(self, f"gdt_convs_{i}")(p)).sigmoid()

    def forward(self, x, x1, x2, x3, x4) -> torch.Tensor:
        p4 = self._gate(4, self.decoder_block4(torch.cat([x4, self.ipt_blk5(_up(_split(x, x4), x4.shape[2:]))], 1)))
        p3_in = _up(p4, x3.shape[2:]) + self.lateral_block4(x3)
        p3 = self._gate(3, self.decoder_block3(torch.cat([p3_in, self.ipt_blk4(_up(_split(x, p3_in), x3.shape[2:]))], 1)))
        p2_in = _up(p3, x2.shape[2:]) + self.lateral_block3(x2)
        p2 = self._gate(2, self.decoder_block2(torch.cat([p2_in, self.ipt_blk3(_up(_split(x, p2_in), x2.shape[2:]))], 1)))
        p1_in = _up(p2, x1.shape[2:]) + self.lateral_block2(x1)
        p1 = self.decoder_block1(torch.cat([p1_in, self.ipt_blk2(_up(_split(x, p1_in), x1.shape[2:]))], 1))
        p1 = _up(p1, x.shape[2:])
        return self.conv_out1(torch.cat([p1, self.ipt_blk1(_up(_split(x, p1), x.shape[2:]))], 1))


class BiRefNet(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        e = cfg.embed
        ch = [8 * e * 2, 4 * e * 2, 2 * e * 2, e * 2]  # the two scales are concatenated
        self.bb = Swin(cfg)
        self.squeeze_module = nn.Sequential(DecBlock(sum(ch), ch[0]))
        self.decoder = Decoder(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The mask logits [B, 1, H, W] of a normalised image whose sides are multiples of 32."""
        f = self.bb(x)
        half = self.bb(F.interpolate(x, size=(x.shape[2] // 2, x.shape[3] // 2), mode="bilinear", align_corners=True))
        x1, x2, x3, x4 = (torch.cat([a, _up(b, a.shape[2:])], 1) for a, b in zip(f, half))
        x4 = torch.cat([_up(x1, x4.shape[2:]), _up(x2, x4.shape[2:]), _up(x3, x4.shape[2:]), x4], 1)
        return self.decoder(x, x1, x2, x3, self.squeeze_module(x4))


def build_birefnet(state: dict[str, torch.Tensor], name: str, *, device: torch.device, dtype: torch.dtype) -> BiRefNet:
    """The network for a BiRefNet state dict, weights assigned from `state`."""
    from graft_core.toolkit.weights import LoadError, assign_weights, empty_module

    net = empty_module(lambda: BiRefNet(config_from(state, name)))
    try:
        assign_weights(net, state, device=device, dtype=dtype)
    except LoadError as exc:
        raise g.ModelLoadError(f"{name} does not fit the BiRefNet network: {str(exc)[:240]}") from exc
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval()


@torch.no_grad()
def predict(net: BiRefNet, image: torch.Tensor, side: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Foreground probability [H, W] (0..1, at the picture's own size) of one [H, W, 3] image in 0..1."""
    h, w = image.shape[:2]
    x = image.permute(2, 0, 1)[None].to(device=device, dtype=torch.float32)
    x = F.interpolate(x, size=(side, side), mode="bilinear", align_corners=False, antialias=side < min(h, w))
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    logits = net(((x - mean) / std).to(dtype))
    return F.interpolate(logits.float().sigmoid(), size=(h, w), mode="bilinear", align_corners=False)[0, 0].clamp(0, 1)


def _box(x: torch.Tensor, r: int) -> torch.Tensor:
    return F.avg_pool2d(x, 2 * r + 1, stride=1, padding=r, count_include_pad=False)


def estimate_foreground(image: torch.Tensor, alpha: torch.Tensor, radii: tuple[int, int] = (45, 3)) -> torch.Tensor:
    """Straight foreground colours of a matted picture (blur fusion): [H, W, 3] image and [H, W] alpha in, [H, W, 3] out.

    The colour that bled in from the old background is replaced by a blurred estimate of the nearby pure foreground,
    so the cut-out has no halo on a new background."""
    img = image.permute(2, 0, 1)[None]
    a = alpha[None, None]

    def fuse(fg: torch.Tensor, bg: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
        fb = _box(img * a, r) / (_box(a, r) + 1e-5)
        bb = _box(img * (1 - a), r) / (_box(1 - a, r) + 1e-5)
        return (fb + a * (img - a * fb - (1 - a) * bb)).clamp(0, 1), bb

    fg, bg = fuse(img, img, radii[0])
    fg, _ = fuse(fg, bg, radii[1])
    return fg[0].permute(1, 2, 0)
