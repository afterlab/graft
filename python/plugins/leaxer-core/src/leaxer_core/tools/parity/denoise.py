"""SDXL denoiser: eps / v / v + zero-terminal-SNR model outputs to x0 estimates, with CFG.

eps: x0 = x - sigma * eps. v: x0 = x / (sigma^2 + 1) - sigma * v / sqrt(sigma^2 + 1). The UNet sees
x / sqrt(sigma^2 + 1) and the continuous timestep t(sigma). CFG mixes the x0 estimates:
u + s * (c - u) (the x0 map is affine with the same coefficients for both, so this equals CFG on the
raw prediction). Cond and uncond run as one batch when their token lengths match.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from leaxer_core.loading.sdxl import Prediction
from leaxer_core.sampling.model_sampling import DiscreteSchedule
from leaxer_core.conditioning.sdxl_text import SdxlText


def size_ids(height: int, width: int, crop_top: int = 0, crop_left: int = 0, target: tuple[int, int] | None = None):
    """SDXL micro-conditioning: [orig_h, orig_w, crop_top, crop_left, target_h, target_w]."""
    th, tw = target or (height, width)
    return torch.tensor([[height, width, crop_top, crop_left, th, tw]], dtype=torch.float32)


@dataclass
class SdxlDenoiser:
    unet: torch.nn.Module
    schedule: DiscreteSchedule
    prediction: Prediction
    positive: SdxlText
    negative: SdxlText | None
    cfg: float
    time_ids: torch.Tensor
    calls: int = 0

    def _forward(self, x: torch.Tensor, sigma: torch.Tensor, texts: list[SdxlText]) -> torch.Tensor:
        param = next(self.unet.parameters())
        n = len(texts)
        c_in = 1.0 / (sigma**2 + 1.0).sqrt()
        t = self.schedule.t(sigma.cpu()).to(param.device).float().expand(x.shape[0] * n)
        context = torch.cat([tx.context.expand(x.shape[0], -1, -1) for tx in texts]).to(param.device, param.dtype)
        pooled = torch.cat([tx.pooled.expand(x.shape[0], -1) for tx in texts]).to(param.device, param.dtype)
        ids = self.time_ids.to(param.device, param.dtype).expand(x.shape[0] * n, -1)
        inp = (x * c_in).repeat(n, 1, 1, 1).to(param.dtype)
        out = self.unet(inp, t, encoder_hidden_states=context, added_cond_kwargs={"text_embeds": pooled, "time_ids": ids})
        self.calls += 1
        model_out = out.sample.float()
        xs = x.repeat(n, 1, 1, 1)
        if self.prediction.kind == "eps":
            return xs - sigma * model_out
        return xs / (sigma**2 + 1.0) - model_out * sigma / (sigma**2 + 1.0).sqrt()

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        if self.negative is None or self.cfg == 1.0:
            return self._forward(x, sigma, [self.positive])
        if self.positive.context.shape == self.negative.context.shape:
            cond, uncond = self._forward(x, sigma, [self.positive, self.negative]).chunk(2)
        else:
            cond = self._forward(x, sigma, [self.positive])
            uncond = self._forward(x, sigma, [self.negative])
        return uncond + (cond - uncond) * self.cfg
