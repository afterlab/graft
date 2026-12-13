"""Plumbing of the CT4 gate: per-call timing of the network, host-memory readings, the synthetic union file with a
mode embedder, and a VRAM reading of other processes. Dev tooling; no node imports it."""

from __future__ import annotations

import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

GIB = float(1 << 30)


class CallTimer:
    """Wraps the sampler's network adapter (`run.adapter_for`) so every network call is timed (CUDA synchronised)."""

    def __init__(self) -> None:
        from graft_core.sampling import run

        self.calls: list[float] = []
        inner = run.adapter_for

        def timed(*args: Any, **kw: Any):
            net = inner(*args, **kw)

            def call(x: torch.Tensor, t: torch.Tensor, entries: list[Any], *extra: Any) -> torch.Tensor:
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = net(x, t, entries, *extra)  # extra: the sampler extensions' merged kwargs, when there are any
                torch.cuda.synchronize()
                self.calls.append(time.perf_counter() - start)
                return out

            return call

        run.adapter_for = timed

    def take(self) -> tuple[int, float]:
        """(calls, median ms) since the last take."""
        calls, self.calls = self.calls, []
        return len(calls), (statistics.median(calls) * 1000 if calls else 0.0)


def ram() -> dict[str, float]:
    """Host memory of this process in GiB: resident, peak resident since the last `reset_peak`, torch's pinned cache."""
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmRSS", "VmHWM"):
            fields[key] = int(rest.split()[0]) * 1024 / GIB
    pinned = 0.0
    try:
        pinned = torch.cuda.host_memory_stats().get("allocated_bytes.current", 0) / GIB
    except (AttributeError, RuntimeError):
        pass
    return {"rss": fields.get("VmRSS", 0.0), "peak": fields.get("VmHWM", 0.0), "pinned": pinned}


def reset_peak() -> None:
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        pass


def others_vram_gib() -> float:
    """VRAM used on the card by processes other than this one (nvidia-smi total minus this process)."""
    try:
        total = float(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], check=True,
                                     capture_output=True, text=True).stdout.split()[0]) / 1024
        mine = 0.0
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], check=True,
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            pid, _, used = line.partition(",")
            if pid.strip() == str(os.getpid()):
                mine = float(used) / 1024
        return total - mine
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return float("nan")


def synthetic_union(path: Path, modes: int = 10) -> Path:
    """A small FLUX ControlNet in the diffusers layout with a mode embedder (one double and one single block) for the
    mode path: diffusers initialises its residual layers to zero, so its residuals are exactly zero."""
    if path.exists():
        return path
    from diffusers import FluxControlNetModel
    from safetensors.torch import save_file

    torch.manual_seed(0)
    model = FluxControlNetModel(num_layers=1, num_single_layers=1, guidance_embeds=True, num_mode=modes)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}, str(path))
    del model
    return path
