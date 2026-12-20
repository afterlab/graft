"""LoRA strength schedule (G77's scheduled strength): keyframes `when: multiplier` scale the model's LoRA strengths per step.

A keyframe applies after its switch step (`when` a step number, or a fraction of the run's steps with a point, as in the
prompt schedule), so `0: 1, 0.5: 0` runs the first half with the LoRAs and the second half without; before the first
keyframe the multiplier is 1. `lora` (empty: every LoRA on the model) picks the patches by file name (case-insensitive,
without the extension). When the multiplier changes the live network is brought to the scaled patch set
(`loras.apply.sync`: the base is restored and the set applied again, merged or side path as before; a multiplier of 0 leaves
the patch out); after the run the descriptor's own set is back. Only the first model of a two-expert run is scheduled. CLIP
LoRAs are not (text is encoded before sampling).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from graft_core.loras import engine
from graft_core.loras.apply import Patch, sync
from graft_core.sampling.ext.schedule import step_of, switch_step
from graft_core.sampling.state import main_of

HOOK = "lora_schedule"
_PAIR = re.compile(r"^\s*(\d+(?:\.\d*)?|\.\d+)\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*$")


def parse_keyframes(text: str) -> list[tuple[float, bool, float]]:
    """`when: multiplier` pairs separated by commas, semicolons or new lines; ValueError on anything else."""
    out = []
    for part in re.split(r"[,;\n]", text or ""):
        if not part.strip():
            continue
        m = _PAIR.match(part)
        if m is None:
            raise ValueError(f"keyframe {part.strip()!r}: expected when: multiplier (for example 0.5: 0)")
        out.append((float(m.group(1)), "." in m.group(1), float(m.group(2))))
    if not out:
        raise ValueError("no keyframes (for example 0: 1, 0.5: 0)")
    return out


def multiplier(keyframes: list, step: int, steps: int) -> float:
    m = 1.0
    for when, fraction, value in sorted(keyframes, key=lambda k: switch_step(k[0], bool(k[1]), steps)):
        if step > switch_step(when, bool(fraction), steps):
            m = float(value)
    return m


def _stem(name: str) -> str:
    return Path(str(name)).stem.lower() if name else ""


class LoraSchedule:
    first_expert = HOOK  # the second expert's own schedule is not read

    def __init__(self, info: Any, keyframes: list, selected: list[int]):
        self.info, self.keyframes, self.selected = info, keyframes, set(selected)
        self.patches: list[Patch] | None = None
        self.current = 1.0
        self.sigmas: list[float] | None = None

    def _apply(self, m: float) -> None:
        info = self.info
        entry = info.ctx.models.materialize(info.model)
        if self.patches is None:
            self.patches = engine._patches(info.model, False)
        out = []
        for i, p in enumerate(self.patches):
            s = p.strength * m if i in self.selected else p.strength
            if s == 0.0 and i in self.selected:
                continue
            out.append(p if s == p.strength else Patch((p.signature[0], s, *p.signature[2:]), p.planned, s, p.side, p.bake))
        root = entry.module
        sync(root, engine.components(root, info.model.arch), out, str(info.model.descriptor.get("name") or info.model.key),
             hooks=getattr(entry, "hooks", None), host_copies=info.ctx.models.host_copies)
        self.current = m

    def _ours(self) -> bool:
        return self.info.ctx.models.materialize(self.info.model).module is self.info.network

    def model_call(self, call: Any, x_in: Any, t: Any, sigma: Any, rows: list[Any], extra: Any) -> Any:
        if self.sigmas is None:
            self.sigmas = [float(s) for s in self.info.sigmas.detach().cpu()]
            plan = [multiplier(self.keyframes, k, len(self.sigmas) - 1) for k in range(1, len(self.sigmas))]
            self.info.ctx.log.info("LoRA strength schedule over %d steps: %s", len(plan),
                                   ", ".join(f"step {k + 1}: x{plan[k]:g}" for k in range(len(plan)) if k == 0 or plan[k] != plan[k - 1]))
        step, steps = step_of(self.sigmas, float(main_of(sigma)))
        m = multiplier(self.keyframes, step, steps)
        if m != self.current and self._ours():
            self._apply(m)
        return call(x_in, t, sigma, rows, extra)

    def restore(self) -> None:
        if self.current != 1.0 and self._ours():
            self._apply(1.0)
        self.current = 1.0


def factory(info: Any, params: dict) -> LoraSchedule | None:
    patches = info.model.descriptor.get("patches") or []
    want = _stem(params.get("lora") or "")
    selected = [i for i, p in enumerate(patches) if not want or _stem((p.get("file") or {}).get("name") or "") == want]
    if not selected:
        info.ctx.log.warning("LoRA strength schedule: %s on the model, nothing scheduled",
                             "no LoRA" if not patches else f"no LoRA named {params.get('lora')!r}")
        return None
    return LoraSchedule(info, [tuple(k) for k in params.get("keyframes") or []], selected)
