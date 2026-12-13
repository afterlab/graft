"""Group offloading for sequential memory mode: only one group of blocks of a module sits on the
accelerator at a time. Diffusers modules use diffusers' own implementation (block level with CUDA streams,
leaf level when the blocks would take more than half the accelerator memory free at the time);
any other `torch.nn.Module` gets the generic hooks here, which move a group in before its first block runs
and out after its last block ran. `install` is the manager's group-offload hook; replace
`ModelManager.group_offload_hook` to use another.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger("graft.models")


class GroupOffload:
    """Generic hooks. Groups are chunks of the largest `ModuleList` / `Sequential` (else of the direct
    children that own parameters, else the whole module); everything outside the groups stays on the
    accelerator."""

    removable = True

    def __init__(self, torch: Any, module: Any, onload: Any, offload: Any, blocks_per_group: int = 1) -> None:
        self._module, self._onload, self._offload = module, onload, offload
        self._handles: list[Any] = []
        self._active: int | None = None
        self.onloads = 0
        self.offloads = 0
        self.groups = _groups(torch, module, max(1, blocks_per_group))
        in_group = {id(sub) for g in self.groups for blk in g for sub in blk.modules()}
        for sub in module.modules():
            if id(sub) not in in_group:  # outside the groups: stays on the accelerator
                for p in sub.parameters(recurse=False):
                    p.data = p.data.to(onload)
                for b in sub.buffers(recurse=False):
                    b.data = b.data.to(onload)
        for i, group in enumerate(self.groups):
            for m in group:
                m.to(offload)
            self._handles.append(group[0].register_forward_pre_hook(lambda _m, _a, i=i: self._enter(i)))
            self._handles.append(group[-1].register_forward_hook(lambda _m, _a, _o, i=i: self._leave(i)))

    def _enter(self, i: int) -> None:
        if self._active is not None and self._active != i:
            self._leave(self._active)
        if self._active != i:
            for m in self.groups[i]:
                m.to(self._onload)
            self._active = i
            self.onloads += 1

    def _leave(self, i: int) -> None:
        if self._active == i:
            for m in self.groups[i]:
                m.to(self._offload)
            self._active = None
            self.offloads += 1

    def remove(self) -> bool:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._module.to(self._offload)
        return True

    def describe(self) -> str:
        return f"{len(self.groups)} groups, {self.onloads} onloads, {self.offloads} offloads"


def _groups(torch: Any, module: Any, per_group: int) -> list[list[Any]]:
    stacks = [m for m in module.modules() if isinstance(m, (torch.nn.ModuleList, torch.nn.Sequential)) and len(m) >= 2]
    if stacks:
        blocks = list(max(stacks, key=lambda s: sum(p.numel() for p in s.parameters())))
    else:
        blocks = [c for c in module.children() if any(True for _ in c.parameters())] or [module]
    return [blocks[i : i + per_group] for i in range(0, len(blocks), per_group)]


class DiffusersGroupOffload:
    """Diffusers' group offloading (CUDA streams when the onload device is CUDA): block level, or leaf level
    (one layer at a time) when `leaf`. Diffusers cannot take the hooks off again, so `remove` says no and
    the manager reloads the entry instead. `low_cpu_mem_usage` pins a group's host copy when it is moved in
    instead of pinning a copy of the whole model up front (which torch's host allocator kept after the model
    was gone)."""

    removable = False

    def __init__(self, module: Any, onload: Any, offload: Any, blocks_per_group: int, leaf: bool = False) -> None:
        self.level = "leaf" if leaf else "block"
        module.enable_group_offload(onload_device=onload, offload_device=offload, offload_type=f"{self.level}_level",
                                    num_blocks_per_group=None if leaf else blocks_per_group,
                                    use_stream=getattr(onload, "type", "") == "cuda", low_cpu_mem_usage=True)

    def remove(self) -> bool:
        return False

    def describe(self) -> str:
        return f"diffusers {self.level}-level group offloading"


def _nbytes(module: Any) -> int:
    return sum(t.numel() * t.element_size() for t in [*module.parameters(), *module.buffers()])


def _blocks_too_big(torch: Any, module: Any, onload: Any) -> bool:
    """Whether diffusers' block-level offloading would want more than half the accelerator memory free now.
    It keeps the modules outside the block lists on the card for the whole call and, with a stream, loads the
    next block while one runs: those plus two of the largest block. (An SDXL UNet needs about 5 GiB of it, a
    FLUX transformer well under 1 GiB.)"""
    if getattr(onload, "type", "") != "cuda":
        return False
    blocks = [b for c in module.children() if isinstance(c, (torch.nn.ModuleList, torch.nn.Sequential)) for b in c]
    need = _nbytes(module) - sum(_nbytes(b) for b in blocks) + 2 * max(map(_nbytes, blocks), default=0)
    free, _ = torch.cuda.mem_get_info(onload)
    return need > (free + torch.cuda.memory_reserved(onload) - torch.cuda.memory_allocated(onload)) // 2


def install(torch: Any, module: Any, onload: Any, offload: Any, blocks_per_group: int = 1) -> Any:
    """The default group-offload hook: diffusers' implementation for diffusers modules (leaf level when the
    blocks are too big for the memory free now, e.g. while another program holds most of the card), else the
    generic one."""
    if hasattr(module, "enable_group_offload"):
        return DiffusersGroupOffload(module, onload, offload, blocks_per_group, leaf=_blocks_too_big(torch, module, onload))
    if not hasattr(module, "register_forward_pre_hook"):
        raise TypeError(f"{type(module).__name__} is not a torch module; sequential offload needs one")
    return GroupOffload(torch, module, onload, offload, blocks_per_group)
