"""The network call of InfiniteTalk: the Wan I2V call (`families/wan/adapter.py`: the conditioning channels and CLIP tokens
of the entries) plus each entry's audio inputs (`extras["wan_talk"]`, set by Wan InfiniteTalk to video: the clip's
wav2vec2 windows per person, or None for silence, and the people's regions).

The first latent frames of a clip (the start picture, or the motion frames of the video so far) are kept clean through the
latent's noise mask; the adapter asks for them clean (`per_token_time`) and gives the network the clip's model time on
every token, as the release overwrites those frames at every step and calls the network with one time."""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.families.wan.adapter import WanAdapter

KEY = "wan_talk"


class InfiniteTalkAdapter(WanAdapter):
    def __init__(self, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        super().__init__(module, device, descriptor)
        self.per_token_time = True
        self.reads.add(KEY)

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        t = torch.as_tensor(t)
        if t.ndim == 2:  # the kept frames' tokens carry 0: the clip's time is the largest
            t = t.amax(dim=1)
        b = x_in.shape[0] // len(entries)
        rows: list[dict] = []
        for e in entries:
            info = (e.extras or {}).get(KEY)
            if info is None:
                raise g.UserError("this InfiniteTalk model needs its speech: wire Wan InfiniteTalk to video into both prompts")
            rows += [info] * b
        self.module.pending_talk = rows
        try:
            return super().__call__(x_in, t, entries, extra)
        finally:
            self.module.pending_talk = None
