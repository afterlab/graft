"""SANA-Video 2.5's base sampler (NVlabs/Sana `diffusion/scheduler/sana_video25_sampler.py`, Apache-2.0) on Graft's Sampler: its
re-noising update is core's sampler `flow_renoise` (eta 0.6) on core's `uniform` schedule; its two-part guidance rule is the sampler
hook `sana_video25.guidance` here, which the base model's loader puts on the model.

Guidance: the video part at the Sampler's cfg while its sigma is in [0.5, 1], but `video_cfg_high_noise` (3) above sigma 0.85,
then CFG-rescaled at 0.7 on the velocity (the guided velocity scaled to the conditional one's standard deviation over the whole
latent, and blended); the audio part at `audio_cfg` (7) while its sigma is in [0.3, 1], plain. Outside its range a part takes
the conditional prediction. One unconditional pass serves both parts (the empty prompt); the family's `cfg_truncation` skips
it once the video sigma is below 0.5, where the audio's is below 0.3 too.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from graft_core.toolkit.sampling import register_hook

HOOK = "sana_video25.guidance"
DEFAULTS = {"video_cfg_high_noise": 3.0, "high_noise_sigma": 0.85, "video_cfg_from": 0.5, "audio_cfg": 7.0, "audio_cfg_from": 0.3,
            "video_cfg_rescale": 0.7}


def rescale_cfg(cond: torch.Tensor, guided: torch.Tensor, phi: float) -> torch.Tensor:
    """The guided prediction scaled to the conditional one's standard deviation per item (all other dims), blended by `phi`."""
    dims = tuple(range(1, cond.ndim))
    ratio = cond.std(dim=dims, keepdim=True) / guided.std(dim=dims, keepdim=True).clamp_min(1e-8)
    return phi * (guided * ratio) + (1.0 - phi) * guided


def video_scale(cfg: float, sigma: float, p: dict[str, float]) -> float:
    if not p["video_cfg_from"] <= sigma <= 1.0:
        return 1.0
    return p["video_cfg_high_noise"] if sigma > p["high_noise_sigma"] else float(cfg)


def audio_scale(sigma: float, p: dict[str, float]) -> float:
    return p["audio_cfg"] if p["audio_cfg_from"] <= sigma <= 1.0 else 1.0


class SanaGuidance:
    """The two-part rule (module docstring) as the step's CFG formula."""

    own_formula = True

    def __init__(self, params: dict[str, Any], arch: str):
        self.p = {k: float(v) for k, v in {**DEFAULTS, **params}.items() if k in DEFAULTS}
        self.own_formula = arch.split(".")[0] == "sana_video25"

    def mix(self, step: Any) -> Any:
        from graft_core.toolkit.sampling import PartState

        cond, uncond = step.cond, step.uncond
        if not self.own_formula or not isinstance(cond, PartState):
            return None
        if uncond is None:
            return cond
        out = {}
        for k in cond.keys():
            c, u, x, s = cond[k], uncond[k], step.x[k], step.sigma[k]
            sigma = float(torch.as_tensor(s).reshape(-1)[0])
            if k == "video":
                w = video_scale(step.cfg, sigma, self.p)
                if w == 1.0:
                    out[k] = c
                    continue
                vc, vu = (x - c) / s, (x - u) / s  # the velocities (x0 = x - sigma v)
                guided = rescale_cfg(vc, vu + w * (vc - vu), self.p["video_cfg_rescale"])
                out[k] = x - s * guided
            else:
                w = audio_scale(sigma, self.p)
                out[k] = c if w == 1.0 else u + w * (c - u)
        return PartState(out)

    def idle(self) -> str | None:
        return None if self.own_formula else "it is made for SANA-Video 2.5's picture and sound"


register_hook(HOOK, lambda info, params: SanaGuidance(params, info.arch), title="SANA-Video 2.5's two-part guidance")
