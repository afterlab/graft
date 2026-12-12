"""Memory modes: how much of the model set sits on the accelerator during a call.

- `gpu`: models stay on the accelerator after use (they are offloaded only to make room), so the next run
  finds them resident.
- `model_offload`: the whole module moves to the accelerator for the call and goes back to the CPU after it.
  Models joined in one call that do not fit together run in sequential offload instead (they are pinned
  together, so moving one back cannot make room for another).
- `sequential_offload`: the module stays on the CPU and runs through group-offload hooks that move one block
  group at a time.
- `auto`: `gpu` when the call's models plus its workspace (the activation estimate a node passes to
  `use()`) fit, else `sequential_offload`. Before each call, models of earlier calls leave the accelerator
  until the call's workspace (or, without an estimate, the auto headroom: a quarter of the card) is free, so a
  large decode after a sampler does not run out of memory with the sampler's model still resident. After an
  out-of-memory failure the host retries once with `oom_retry`, which moves the choice one step down.
"""

from __future__ import annotations

LEVELS = ("gpu", "model_offload", "sequential_offload")
MODES = ("auto", *LEVELS)
MIN_RESERVE = 512 << 20


def reserve(capacity: int) -> int:
    """Memory never planned for models: a tenth of the card, at least 512 MiB."""
    return max(MIN_RESERVE, capacity // 10)


def auto_headroom(capacity: int) -> int:
    """What auto mode keeps free for a call's activations when the call gives no workspace estimate: a
    quarter of the card (a 1024x1024 FLUX decode or a 1344x1728 SDXL decode needs 3 to 5 GiB)."""
    return max(reserve(capacity), capacity // 4)


def choose(mode: str, *, total: int, largest: int, available: int, escalate: bool, workspace: int = 0, joined: bool = False) -> str:
    """The level for a call that needs `total` bytes of models (the largest being `largest`; `joined` when
    the call pins several together) and `workspace` bytes of activations, with `available` bytes usable
    (capacity minus the reserve minus what models in use elsewhere hold)."""
    room = available - workspace if workspace < available else available  # a workspace no level can give is the node's to tile
    if mode in LEVELS:
        level = LEVELS.index(mode)
        if level == 1 and joined and total > available:
            level = 2
    else:
        # One model: model_offload would hold the same bytes during the call as gpu. Several pinned together:
        # model_offload cannot place them. Either way the step down from gpu is sequential offload.
        level = 0 if total <= room else 2
    return LEVELS[min(level + (1 if escalate else 0), len(LEVELS) - 1)]
