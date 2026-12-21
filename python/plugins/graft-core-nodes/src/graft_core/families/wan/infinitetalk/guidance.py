"""The release's text and audio guidance (InfiniteTalk `generate_infinitetalk`, MultiTalk `generate`): with text guidance s
and audio guidance a, three passes per step,

    uncond + s (cond - no_text) + a (no_text - uncond)

(cond: prompt and speech; no_text: negative prompt and speech; uncond: negative prompt and silence), and with s = 1
two passes, no_audio + a (cond - no_audio) (no_audio: prompt and silence). The Sampler's CFG is s and its negative the
uncond side; this sampler extension (registered for the positive entries' `wan_talk_cfg`) adds the extra pass and
re-mixes the x0 estimates (the x0 map is affine with the same coefficients for every pass, so the mix carries over
exactly). a = s is the plain CFG mix and needs no extra pass."""

from __future__ import annotations

from typing import Any

import graft as g

from graft_core.families.wan.infinitetalk.adapter import KEY
from graft_core.sampling import extensions
from graft_core.sampling.cfg import cfg_mix
from graft_core.text.schedule import KEY as SCHEDULE

CFG_KEY = "wan_talk_cfg"


class TalkGuidance:
    own_formula = True  # settings that replace the CFG formula give way to it

    def __init__(self, info: Any) -> None:
        self.device = info.device
        self.made: dict[tuple, Any] = {}
        self.plain = False  # whether a step's plain mix was the release's formula

    def idle(self) -> str | None:
        return "" if self.plain else None

    def _entry(self, key: tuple, cross_attn: Any, extras: dict) -> Any:
        entry = self.made.get(key)
        if entry is None:
            entry = self.made[key] = g.CondEntry(cross_attn=cross_attn.to(self.device), extras=extras)
        return entry

    def mix(self, step: Any) -> Any:
        pos = next((e for e in step.positive if CFG_KEY in (e.extras or {})), None)
        if pos is None:
            return None
        spec = pos.extras[CFG_KEY]
        a, s = float(spec["audio_cfg"]), float(step.cfg)
        extras = {k: v for k, v in pos.extras.items() if k != CFG_KEY}
        if step.uncond is None:  # text guidance 1: the prompt with and without the speech
            if a == 1.0:
                self.plain = True
                return None
            silent = self._entry(("silent", id(spec)), pos.cross_attn, {**extras, KEY: {"audio": None, "masks": None}})
            p = step.predict([silent])
            return cfg_mix(step.cond, p, a)
        if a == s:
            self.plain = True
            return None
        own = {k: v for k, v in extras.items() if not k.startswith(SCHEDULE)}  # the negative prompt switches by its own schedule
        no_text = self._entry(("no_text", id(spec)), spec["negative"], {**own, **spec.get("schedule", {})})
        d = step.predict([no_text])
        return step.uncond + (step.cond - d) * s + (d - step.uncond) * a


extensions.register_extension(CFG_KEY, lambda info, rows: TalkGuidance(info), title="InfiniteTalk's text and audio guidance")
