"""The two small convolutional annotator networks, written to fit the published weights.

Both are plain PyTorch definitions (no code is ever loaded from a weights file). See `networks_SOURCE.md`
for where the architectures come from and their licences.

- `HedNet`: the ControlNet-flavoured HED edge network (Apache-2.0 architecture): five VGG-style conv blocks,
  a 1x1 projection after each, an input mean parameter `norm`.
- `LineartGenerator`: the "informative drawings" line-art generator (MIT architecture): reflection-padded 7x7
  stem, two stride-2 downsamples, residual blocks with instance norm, two transposed-conv upsamples, 7x7 head
  with a sigmoid. Realistic and coarse weights share the layout (the number of residual blocks is read from
  the state dict).
"""

from __future__ import annotations

import re

import torch
from torch import nn
from torch.nn import functional as F


class _DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int, layers: int):
        super().__init__()
        self.convs = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), *[nn.Conv2d(cout, cout, 3, padding=1) for _ in range(layers - 1)])
        self.projection = nn.Conv2d(cout, 1, 1)

    def forward(self, x: torch.Tensor, pool: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.max_pool2d(x, 2, 2) if pool else x
        for conv in self.convs:
            h = F.relu(conv(h))
        return h, self.projection(h)


class HedNet(nn.Module):
    """`[B, 3, H, W]` RGB in 0..255 -> five side outputs `[B, 1, h_i, w_i]` (logits at 1, 1/2, 1/4, 1/8, 1/16)."""

    def __init__(self):
        super().__init__()
        self.norm = nn.Parameter(torch.zeros(1, 3, 1, 1))
        self.block1, self.block2 = _DoubleConv(3, 64, 2), _DoubleConv(64, 128, 2)
        self.block3, self.block4, self.block5 = _DoubleConv(128, 256, 3), _DoubleConv(256, 512, 3), _DoubleConv(512, 512, 3)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        h = x - self.norm
        h, p1 = self.block1(h)
        h, p2 = self.block2(h, True)
        h, p3 = self.block3(h, True)
        h, p4 = self.block4(h, True)
        _, p5 = self.block5(h, True)
        return [p1, p2, p3, p4, p5]


class _Residual(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3), nn.InstanceNorm2d(ch), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(ch, ch, 3), nn.InstanceNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv_block(x)


class LineartGenerator(nn.Module):
    """`[B, 3, H, W]` RGB in 0..1 (H, W multiples of 4) -> `[B, 1, H, W]` in 0..1, dark lines on white."""

    def __init__(self, blocks: int = 3):
        super().__init__()
        self.model0 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(3, 64, 7), nn.InstanceNorm2d(64), nn.ReLU(True))
        self.model1 = nn.Sequential(
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.InstanceNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.InstanceNorm2d(256), nn.ReLU(True),
        )
        self.model2 = nn.Sequential(*[_Residual(256) for _ in range(blocks)])
        self.model3 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1), nn.InstanceNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1), nn.InstanceNorm2d(64), nn.ReLU(True),
        )
        self.model4 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(64, 1, 7), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model4(self.model3(self.model2(self.model1(self.model0(x)))))

    @staticmethod
    def blocks_in(state: dict[str, torch.Tensor]) -> int:
        return 1 + max((int(m.group(1)) for k in state if (m := re.match(r"model2\.(\d+)\.", k))), default=-1)
