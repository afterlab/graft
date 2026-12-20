"""HuMo's guidance (Phantom-video/HuMo `humo/generate.py` forward_tia / forward_ta and `generate_1_7B.py`, Apache-2.0), as a
sampler extension on the entries' `humo` extra (set by the Wan HuMo node on the positive prompt).

The Sampler's own passes are the full positive (text, pictures, audio) and the negative (negative text, no pictures, no
audio); its cfg is the text scale. The extension adds the release's other passes (x0 estimates; the mix is affine, so it
equals the release's mix of velocities):

- HuMo 17B, pictures and audio: `neg + scale_a (tia - ti) + scale_t (ti - neg)`, where ti drops the audio; while the model
  time is above step_change (980 of 1000) neg is the negative text with the pictures, after it the plain negative with
  scale_t - 2 (the release's rule).
- HuMo 1.7B, pictures and audio: `neg + scale_i (tia - ta) + scale_a (ta - t) + scale_t (t - neg)` (ta: no pictures; t: no
  pictures, no audio).
- Audio only (no pictures), either size: `neg + scale_a (ta - t) + scale_t (t - neg)`.
- Pictures only (no audio): the audio terms vanish and their passes are skipped.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from graft_core.families.wan.adapter import CONCAT_KEY
from graft_core.families.wan.humo.network import AUDIO_KEY, REF_KEY
from graft_core.sampling import extensions
from graft_core.sampling.guidance import time_fraction

KEY = "humo"


def _with(entries: list[Any], *, drop: tuple[str, ...] = (), **extras: Any) -> list[Any]:
    """The entries with `drop` (and the guidance parameters) removed from their extras and `extras` set."""
    return [replace(e, extras={**{k: v for k, v in (e.extras or {}).items() if k not in drop and k != KEY}, **extras}) for e in entries]


class HuMoGuidance:
    own_formula = True  # settings that replace the CFG formula give way to it

    def __init__(self, info: Any, params: dict[str, Any]):
        self.p = params
        self.big = bool(getattr(info.network, "config", None) is not None and info.network.config.concat_channels)

    def idle(self) -> str | None:
        return None if self.p.get("image") or self.p.get("audio") else ""  # text only: the plain CFG is its formula

    def mix(self, step: Any) -> Any:
        # Three and four predictions at once: sums of differences, rounded in the release's order, which `cfg_mix` of two cannot give.
        p = self.p
        pos = [e for e in step.positive if KEY in (e.extras or {})] or list(step.positive)
        neg_side = step.negative
        if not neg_side:
            return None
        image, audio = bool(p.get("image")), bool(p.get("audio"))
        st, sa = float(step.cfg), float(p["scale_a"])
        full = step.cond
        neg = step.uncond if step.uncond is not None else step.predict(neg_side)
        if self.big:
            if not image and not audio:
                return None
            ti = step.predict(_with(pos, drop=(AUDIO_KEY,))) if audio else full
            if image:
                t = time_fraction(step.ms, step.sigma) * 1000.0  # the release's timestep (flow: sigma x 1000)
                if t > float(p["step_change"]):
                    neg = step.predict(_with(neg_side, **{CONCAT_KEY: p["y_image"]}))
                else:
                    st -= 2.0
            return neg + sa * (full - ti) + st * (ti - neg)
        si = float(p["scale_i"])
        if image:
            ta = step.predict(_with(pos, **{REF_KEY: p["ref_zero"]})) if audio else None
            t_ = step.predict(_with(pos, drop=(AUDIO_KEY,), **{REF_KEY: p["ref_zero"]}))
            ta = t_ if ta is None else ta
            return neg + si * (full - ta) + sa * (ta - t_) + st * (t_ - neg)
        if not audio:
            return None
        t_ = step.predict(_with(pos, drop=(AUDIO_KEY,)))
        return neg + sa * (full - t_) + st * (t_ - neg)


def _factory(info: Any, rows: list[Any]) -> HuMoGuidance | None:
    params = next(((e.extras or {})[KEY] for e in rows if KEY in (e.extras or {})), None)
    return None if params is None else HuMoGuidance(info, params)


extensions.register_extension(KEY, _factory, title="HuMo's text, picture and audio guidance")
