"""LTX-2 guidance (diffusers `guiders/ltx2_guidance.py`, the reference LTX-2 combine) as a sampler hook: the guided x0 of
every part is `cond + (cfg - 1)(cond - uncond) + stg (cond - perturbed) + (modality - 1)(cond - isolated)`, with its own
scales for the video and the audio part.

- CFG: the Sampler's `cfg` for the video part; `audio_cfg` for the audio part (0 takes the Sampler's). With the Sampler's
  cfg at 1 there is no negative pass, so neither part gets a CFG term.
- STG (spatio-temporal guidance): one more pass of the positive entries with the self-attention of `stg_blocks` perturbed
  (values only; block 28 in the release pipelines).
- Modality guidance: one more pass of the positive entries with the audio-to-video and video-to-audio attention off.

A scale that leaves its term out (stg 0, modality 1) skips its pass for both parts when both do.
"""

from __future__ import annotations

from typing import Any

from graft_core.toolkit.sampling import register_hook

HOOK = "ltx2.guidance"
DEFAULTS = {"stg": 1.0, "modality": 3.0, "audio_cfg": 7.0, "audio_stg": 1.0, "audio_modality": 3.0, "stg_blocks": [28]}


class LtxGuidance:
    def __init__(self, params: dict[str, Any], arch: str = "ltx2"):
        self.own_formula = arch.split(".")[0] == "ltx2"  # settings that replace the CFG formula give way to it
        p = {**DEFAULTS, **params}
        self.stg = {"video": float(p["stg"]), "audio": float(p["audio_stg"])}
        self.modality = {"video": float(p["modality"]), "audio": float(p["audio_modality"])}
        self.audio_cfg = float(p["audio_cfg"])
        self.blocks = [int(b) for b in p["stg_blocks"]]

    def mix(self, step: Any) -> Any:
        from graft_core.toolkit.sampling import PartState

        cond, uncond = step.cond, step.uncond
        if not self.own_formula or not isinstance(cond, PartState):
            return None
        stg = iso = None
        if any(self.stg.values()) and self.blocks:
            stg = step.predict(step.positive, {"stg_blocks": self.blocks})
        if any(v != 1.0 for v in self.modality.values()):
            iso = step.predict(step.positive, {"isolate_modalities": True})
        out = {}
        for k in cond.keys():
            c = cond[k]
            p = c
            cfg = step.cfg if k != "audio" or self.audio_cfg <= 0 else self.audio_cfg
            if uncond is not None and cfg != 1.0:
                p = p + (cfg - 1.0) * (c - uncond[k])
            s = self.stg.get(k, 0.0)
            if stg is not None and s:
                p = p + s * (c - stg[k])
            mscale = self.modality.get(k, 1.0)
            if iso is not None and mscale != 1.0:
                p = p + (mscale - 1.0) * (c - iso[k])
            out[k] = p
        return PartState(out)

    def idle(self) -> str | None:
        return None if self.own_formula else "it is made for LTX-2.5's picture and sound"


register_hook(HOOK, lambda info, params: LtxGuidance(params, info.arch), title="LTX guidance")
