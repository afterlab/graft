"""FILM (Frame Interpolation for Large Motion) network: a shared feature pyramid, bidirectional flow estimated
coarse to fine, and a decoder that fuses the two flow-aligned pyramids into the in-between frame.

Written from the published architecture description (Google Research, Apache-2.0); layer sizes are read from the
state dict. Input and output are RGB 0..1; the frame at any time in (0, 1) comes from scaling the flows.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from graft_media.interp.rife import warp

LEVELS = 7  # image pyramid depth; sides must be a multiple of 2 ** (LEVELS - 1)
FUSION_LEVELS = 5
SUB_LEVELS = 4
PAD_MULTIPLE = 1 << (LEVELS - 1)


class Conv(nn.Module):
    """A convolution with 'same' padding and an optional leaky ReLU (the key is `<name>.conv`)."""

    def __init__(self, cin: int, cout: int, k: int, act: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding="same")
        self.act = nn.LeakyReLU(0.2) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x))


class SubTree(nn.Module):
    def __init__(self, widths: list[tuple[int, int]]):
        super().__init__()
        self.convs = nn.ModuleList([nn.Sequential(Conv(a, b, 3), Conv(b, b, 3)) for a, b in widths])

    def forward(self, x: torch.Tensor, n: int) -> list[torch.Tensor]:
        out = []
        for i, layer in enumerate(self.convs):
            x = layer(x)
            out.append(x)
            if i < n - 1:
                x = F.avg_pool2d(x, 2)
        return out


class Extract(nn.Module):
    def __init__(self, widths: list[tuple[int, int]]):
        super().__init__()
        self.extract_sublevels = SubTree(widths)

    def forward(self, pyramid: list[torch.Tensor]) -> list[torch.Tensor]:
        subs = [self.extract_sublevels(img, min(len(pyramid) - i, SUB_LEVELS)) for i, img in enumerate(pyramid)]
        feats = []
        for i in range(len(pyramid)):
            parts = [subs[i][0]] + [subs[i - j][j] for j in range(1, SUB_LEVELS) if j <= i]
            feats.append(torch.cat(parts, 1))
        return feats


class FlowPredictor(nn.Module):
    def __init__(self, specs: list[tuple[int, int, int]]):
        super().__init__()
        self._convs = nn.ModuleList([Conv(a, b, k, act=i < len(specs) - 1) for i, (a, b, k) in enumerate(specs)])

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        x = torch.cat([a, b], 1)
        for conv in self._convs:
            x = conv(x)
        return x


class PyramidFlow(nn.Module):
    def __init__(self, shared: list, special: list[list]):
        super().__init__()
        self._predictor = FlowPredictor(shared)
        self._predictors = nn.ModuleList([FlowPredictor(s) for s in special])

    def forward(self, fa: list[torch.Tensor], fb: list[torch.Tensor]) -> list[torch.Tensor]:
        n = len(self._predictors)
        v = self._predictor(fa[-1], fb[-1])
        residuals = [v]
        for i in reversed(range(len(fa) - 1)):
            v = F.interpolate(2 * v, size=fa[i].shape[-2:], mode="bilinear", align_corners=False)
            pred = self._predictors[n - 1 - i] if i < n else self._predictor
            r = pred(fa[i], warp(fb[i], v))
            residuals.append(r)
            v = v + r
        return residuals[::-1]


class FuseLevel(nn.Sequential):
    """One level of the decoder: a convolution of what comes from below, then two over it and the level's features."""

    def forward(self, net: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        return self[2](self[1](torch.cat([features, self[0](net)], 1)))


class Fuse(nn.Module):
    def __init__(self, groups: list[list[tuple[int, int, int]]], out_channels: int, out_in: int):
        super().__init__()
        self.convs = nn.ModuleList([FuseLevel(*[Conv(a, b, k) for a, b, k in g]) for g in groups])
        self.output_conv = nn.Conv2d(out_in, out_channels, 1)

    def forward(self, aligned: list[torch.Tensor]) -> torch.Tensor:
        net = aligned[-1]
        for j, group in enumerate(self.convs):
            level = len(self.convs) - 1 - j
            net = F.interpolate(net, size=aligned[level].shape[-2:], mode="nearest")
            net = group(net, aligned[level])
        return self.output_conv(net)


def _convs_of(sd: dict[str, torch.Tensor], prefix: str) -> list[tuple[int, int, int]]:
    out, i = [], 0
    while f"{prefix}.{i}.conv.weight" in sd:
        w = sd[f"{prefix}.{i}.conv.weight"]
        out.append((w.shape[1], w.shape[0], w.shape[2]))
        i += 1
    return out


class FilmNet(nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor]):
        super().__init__()
        ext = []
        i = 0
        while f"extract.extract_sublevels.convs.{i}.0.conv.weight" in sd:
            w = sd[f"extract.extract_sublevels.convs.{i}.0.conv.weight"]
            ext.append((w.shape[1], w.shape[0]))
            i += 1
        self.extract = Extract(ext)
        shared = _convs_of(sd, "predict_flow._predictor._convs")
        special, i = [], 0
        while f"predict_flow._predictors.{i}._convs.0.conv.weight" in sd:
            special.append(_convs_of(sd, f"predict_flow._predictors.{i}._convs"))
            i += 1
        self.predict_flow = PyramidFlow(shared, special)
        groups, j = [], 0
        while f"fuse.convs.{j}.0.conv.weight" in sd:
            groups.append(_convs_of(sd, f"fuse.convs.{j}"))
            j += 1
        out = sd["fuse.output_conv.weight"]
        self.fuse = Fuse(groups, out.shape[0], out.shape[1])

    @classmethod
    def from_state_dict(cls, sd: dict[str, torch.Tensor]) -> "FilmNet":
        net = cls(sd)
        net.load_state_dict(sd, strict=True)
        return net.eval()

    @torch.no_grad()
    def forward(self, img0: torch.Tensor, img1: torch.Tensor, timestep: float | torch.Tensor = 0.5) -> torch.Tensor:
        b = img0.shape[0]
        dt = timestep if torch.is_tensor(timestep) else torch.full((b,), float(timestep), device=img0.device, dtype=img0.dtype)
        dt = dt.view(b, 1, 1, 1)
        p0, p1 = [img0], [img1]
        for _ in range(LEVELS - 1):
            p0.append(F.avg_pool2d(p0[-1], 2))
            p1.append(F.avg_pool2d(p1[-1], 2))
        f0, f1 = self.extract(p0), self.extract(p1)
        fwd = self._synth(self.predict_flow(f0, f1))[:FUSION_LEVELS]
        bwd = self._synth(self.predict_flow(f1, f0))[:FUSION_LEVELS]
        aligned = []
        for i in range(FUSION_LEVELS):
            bf, ff = bwd[i] * dt, fwd[i] * (1 - dt)
            w0 = warp(torch.cat([p0[i], f0[i]], 1), bf)
            w1 = warp(torch.cat([p1[i], f1[i]], 1), ff)
            aligned.append(torch.cat([w0, w1, bf, ff], 1))
        return self.fuse(aligned).clamp(0.0, 1.0)

    @staticmethod
    def _synth(residuals: list[torch.Tensor]) -> list[torch.Tensor]:
        flow = residuals[-1]
        out = [flow]
        for r in reversed(residuals[:-1]):
            flow = r + F.interpolate(2 * flow, size=r.shape[-2:], mode="bilinear", align_corners=False)
            out.append(flow)
        return out[::-1]
