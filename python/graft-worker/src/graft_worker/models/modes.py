"""Memory modes: how much of the model set sits on the accelerator during a call.

- `gpu`: models stay on the accelerator after use (they are offloaded only to make room), so the next run
  finds them resident.
- `model_offload`: the whole module moves to the accelerator for the call and goes back to the CPU after it.
- `sequential_offload`: the module stays on the CPU and runs through group-offload hooks that move one block
  group at a time.
- `auto`: the first of the three that fits the models the call needs, with headroom for activations. After an
  out-of-memory failure the host retries once with `oom_retry`, which moves the choice one step down.
"""

from __future__ import annotations

LEVELS = ("gpu", "model_offload", "sequential_offload")
MODES = ("auto", *LEVELS)
MIN_RESERVE = 512 << 20


def reserve(capacity: int) -> int:
    """Memory kept free for activations: a tenth of the card, at least 512 MiB."""
    return max(MIN_RESERVE, capacity // 10)


def choose(mode: str, *, total: int, largest: int, available: int, escalate: bool) -> str:
    """The level for a call that needs `total` bytes of models (the largest being `largest`) with
    `available` bytes usable (capacity minus the reserve minus what pinned models already hold)."""
    if mode in LEVELS:
        level = LEVELS.index(mode)
    elif total <= available:
        level = 0
    elif largest <= available:
        level = 1
    else:
        level = 2
    return LEVELS[min(level + (1 if escalate else 0), len(LEVELS) - 1)]
