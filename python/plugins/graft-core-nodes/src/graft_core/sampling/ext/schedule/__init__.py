"""Per-step schedules of a sampler run (PS lane): variation seed (`variation.py`), LoRA strength keyframes (`lora.py`), the
nodes (`nodes.py`, which registers the hooks); the prompt schedule is `graft_core.text.schedule`. `step_of` is shared."""

from __future__ import annotations


def step_of(sigmas: list[float], sigma: float) -> tuple[int, int]:
    """(step from 1, steps) of a network call at `sigma` in a run over `sigmas`: the last schedule sigma at or above it, so
    the extra evaluations of multi-stage samplers keep their step."""
    steps = max(1, len(sigmas) - 1)
    i = 0
    for k in range(steps):
        if sigmas[k] >= sigma - 1e-6 * max(1.0, abs(sigma)):
            i = k
    return i + 1, steps


def switch_step(when: float, fraction: bool, steps: int) -> int:
    """The last step (from 1) before a switch at `when`: a step number, or with `fraction` int(when * steps); clamped."""
    n = int(when * steps) if fraction else int(when)
    return max(0, min(int(steps), n))
