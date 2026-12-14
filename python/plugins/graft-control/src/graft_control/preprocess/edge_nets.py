"""PiDiNet and the M-LSD line network, written to fit the published annotator weights.

Plain PyTorch definitions (no code is loaded from a weights file); see `networks_SOURCE.md` for origins and licences.

- `PiDiNet`: pixel difference network (Su et al., ICCV 2021), the `carv4` layout with dilation and spatial attention
  heads that the ControlNet soft-edge annotator uses. The pixel-difference convolutions (central, angular, radial) are
  computed from the stored plain 3x3 weights, so the original checkpoint loads unchanged.
- `MobileV2MLSDLarge`: the large M-LSD line segment network (Gu et al., 2021): a MobileNetV2 trunk cut at stage 13
  (four input channels: RGB and a plane of ones), a small decoder, and nine output channels (centre heat map plus
  four endpoint displacements are read by `mlsd.decode`).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

# --------------------------------------------------------------------------------------------- PiDiNet

CARV4 = ["cd", "ad", "rd", "cv"] * 4


class PDConv(nn.Module):
    """A 3x3 convolution whose stored weights are turned into a pixel-difference kernel on the fly."""

    def __init__(self, kind: str, cin: int, cout: int, *, stride: int = 1, padding: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.kind, self.stride, self.padding, self.groups = kind, stride, padding, groups
        self.weight = nn.Parameter(torch.empty(cout, cin // groups, 3, 3))
        self.bias = nn.Parameter(torch.zeros(cout)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, conv = self.weight, F.conv2d
        if self.kind == "cv":
            return conv(x, w, self.bias, self.stride, self.padding, 1, self.groups)
        if self.kind == "cd":
            centre = conv(x, w.sum(dim=(2, 3), keepdim=True), None, self.stride, 0, 1, self.groups)
            return conv(x, w, self.bias, self.stride, self.padding, 1, self.groups) - centre
        flat = w.reshape(w.shape[0], w.shape[1], 9)
        if self.kind == "ad":
            k = (flat - flat[:, :, [3, 0, 1, 6, 4, 2, 7, 8, 5]]).reshape(w.shape)
            return conv(x, k, self.bias, self.stride, self.padding, 1, self.groups)
        if self.kind == "rd":
            big = torch.zeros(w.shape[0], w.shape[1], 25, dtype=w.dtype, device=w.device)
            big[:, :, [0, 2, 4, 10, 14, 20, 22, 24]] = flat[:, :, 1:]
            big[:, :, [6, 7, 8, 11, 13, 16, 17, 18]] = -flat[:, :, 1:]
            return conv(x, big.reshape(w.shape[0], w.shape[1], 5, 5), self.bias, self.stride, 2, 1, self.groups)
        raise ValueError(self.kind)


class _PDCBlock(nn.Module):
    def __init__(self, kind: str, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.stride = stride
        if stride > 1:
            self.pool = nn.MaxPool2d(2, 2)
            self.shortcut = nn.Conv2d(cin, cout, 1)
        self.conv1 = PDConv(kind, cin, cin, groups=cin)
        self.relu2 = nn.ReLU()
        self.conv2 = nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride > 1:
            x = self.pool(x)
        y = self.conv2(self.relu2(self.conv1(x)))
        return y + (self.shortcut(x) if self.stride > 1 else x)


class _CDCM(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.relu1 = nn.ReLU()
        self.conv1 = nn.Conv2d(cin, cout, 1)
        for i, d in enumerate((5, 7, 9, 11), 1):
            setattr(self, f"conv2_{i}", nn.Conv2d(cout, cout, 3, dilation=d, padding=d, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(self.relu1(x))
        return self.conv2_1(x) + self.conv2_2(x) + self.conv2_3(x) + self.conv2_4(x)


class _CSAM(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.relu1 = nn.ReLU()
        self.conv1 = nn.Conv2d(ch, 4, 1)
        self.conv2 = nn.Conv2d(4, 1, 3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.conv2(self.conv1(self.relu1(x))))


class _MapReduce(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class PiDiNet(nn.Module):
    """`[B, 3, H, W]` BGR in 0..1 -> `[B, 1, H, W]` edge probability."""

    def __init__(self, inplane: int = 60, dil: int = 24, pdcs: list[str] | None = None):
        super().__init__()
        pdcs = pdcs or CARV4
        c = inplane
        self.init_block = PDConv(pdcs[0], 3, c)
        # block1_1..3 (no stride), block2_1..4, block3_1..4, block4_1..4 take pdcs[1:16] in order
        layout = [(1, 3, c, c), (2, 4, c, 2 * c), (3, 4, 2 * c, 4 * c), (4, 4, 4 * c, 4 * c)]
        k = 1
        self.fuse = [c, 2 * c, 4 * c, 4 * c]
        for stage, count, cin, cout in layout:
            for j in range(1, count + 1):
                first = j == 1
                setattr(self, f"block{stage}_{j}",
                        _PDCBlock(pdcs[k], cin if first else cout, cout, stride=2 if first and stage > 1 else 1))
                k += 1
        self.dilations = nn.ModuleList(_CDCM(f, dil) for f in self.fuse)
        self.attentions = nn.ModuleList(_CSAM(dil) for _ in self.fuse)
        self.conv_reduces = nn.ModuleList(_MapReduce(dil) for _ in self.fuse)
        self.classifier = nn.Conv2d(4, 1, 1)
        self.counts = (3, 4, 4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        x = self.init_block(x)
        feats = []
        for stage, count in enumerate(self.counts, 1):
            for j in range(1, count + 1):
                x = getattr(self, f"block{stage}_{j}")(x)
            feats.append(x)
        side = [F.interpolate(self.conv_reduces[i](self.attentions[i](self.dilations[i](f))), (h, w), mode="bilinear",
                              align_corners=False) for i, f in enumerate(feats)]
        return torch.sigmoid(self.classifier(torch.cat(side, dim=1)))


# --------------------------------------------------------------------------------------------- M-LSD


def _cbr(cin: int, cout: int, k: int = 3, stride: int = 1, groups: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, (k - 1) // 2, groups=groups, bias=False), nn.BatchNorm2d(cout), nn.ReLU6(True))


class _InvertedResidual(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, expand: int):
        super().__init__()
        hidden = cin * expand
        layers: list[nn.Module] = [_cbr(cin, hidden, 1)] if expand != 1 else []
        layers += [_cbr(hidden, hidden, 3, stride, hidden), nn.Conv2d(hidden, cout, 1, bias=False), nn.BatchNorm2d(cout)]
        self.conv = nn.Sequential(*layers)
        self.use_res = stride == 1 and cin == cout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x) if self.use_res else self.conv(x)


class _MobileNetTrunk(nn.Module):
    SETTING = [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1)]
    TAPS = (1, 3, 6, 10, 13)

    def __init__(self):
        super().__init__()
        feats: list[nn.Module] = [_cbr(4, 32, 3, 2)]
        cin = 32
        for t, c, n, s in self.SETTING:
            for i in range(n):
                feats.append(_InvertedResidual(cin, c, s if i == 0 else 1, t))
                cin = c
        self.features = nn.Sequential(*feats)  # indices 0..13

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = []
        for i, f in enumerate(self.features):
            x = f(x)
            if i in self.TAPS:
                out.append(x)
        return out


def _conv_bn_relu(cin: int, cout: int, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation), nn.BatchNorm2d(cout), nn.ReLU())


class _BlockA(nn.Module):
    def __init__(self, c1: int, c2: int, o1: int, o2: int, upscale: bool = True):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(c2, o2, 1), nn.BatchNorm2d(o2), nn.ReLU(True))
        self.conv2 = nn.Sequential(nn.Conv2d(c1, o1, 1), nn.BatchNorm2d(o1), nn.ReLU(True))
        self.upscale = upscale

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        b, a = self.conv1(b), self.conv2(a)
        if self.upscale:
            b = F.interpolate(b, scale_factor=2.0, mode="bilinear", align_corners=True)
        return torch.cat((a, b), dim=1)


class _BlockB(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = _conv_bn_relu(cin, cin)
        self.conv2 = _conv_bn_relu(cin, cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x) + x)


class _BlockC(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = _conv_bn_relu(cin, cin, 5)
        self.conv2 = _conv_bn_relu(cin, cin)
        self.conv3 = nn.Conv2d(cin, cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3(self.conv2(self.conv1(x)))


class MobileV2MLSDLarge(nn.Module):
    """`[B, 4, H, W]` (RGB scaled to -1..1, plus a plane of ones) -> `[B, 9, H/2, W/2]`: centre logit, four displacements, ..."""

    def __init__(self):
        super().__init__()
        self.backbone = _MobileNetTrunk()
        self.block15, self.block16 = _BlockA(64, 96, 64, 64, upscale=False), _BlockB(128, 64)
        self.block17, self.block18 = _BlockA(32, 64, 64, 64), _BlockB(128, 64)
        self.block19, self.block20 = _BlockA(24, 64, 64, 64), _BlockB(128, 64)
        self.block21, self.block22 = _BlockA(16, 64, 64, 64), _BlockB(128, 64)
        self.block23 = _BlockC(64, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1, c2, c3, c4, c5 = self.backbone(x)
        x = self.block16(self.block15(c4, c5))
        x = self.block18(self.block17(c3, x))
        x = self.block20(self.block19(c2, x))
        x = self.block22(self.block21(c1, x))
        return self.block23(x)[:, 7:]
