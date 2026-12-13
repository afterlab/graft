"""Gate-only helpers that the product never calls: they read real files and run samplers outside a node."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from graft_core.loading.state_dict import WeightsFormatError, read_header
from graft_core.loras.files import LoraFileError, check_format
from graft_core.sampling.model_sampling import ZTSNR_FINAL_ALPHA_BAR
from graft_core.sampling.samplers import SAMPLERS, Callback, Denoise, NoiseSource, cpu_noise


def ztsnr_sigma_max() -> float:
    return math.sqrt((1.0 - ZTSNR_FINAL_ALPHA_BAR) / ZTSNR_FINAL_ALPHA_BAR)


def run_sampler(
    name: str,
    denoise: Denoise,
    sigmas: torch.Tensor,
    *,
    seed: int,
    shape: tuple[int, ...],
    device: torch.device | str,
    latent: torch.Tensor | None = None,
    callback: Callback = None,
) -> torch.Tensor:
    """SD-family gate helper: noise the start latent (pure noise when `latent` is None) and run sampler
    `name` over `sigmas`. From pure noise the first input is scaled by sqrt(1 + sigma_max^2), so it has
    unit variance after the model's input scaling (zero-terminal-SNR schedules start at ~4.5e3)."""
    if name not in SAMPLERS:
        raise ValueError(f"sampler must be one of {sorted(SAMPLERS)}, got {name!r}")
    sigmas = sigmas.to(device)
    n = cpu_noise(seed, shape).to(device)
    if latent is None:
        x = n * (1.0 + sigmas[0] ** 2).sqrt()
    else:
        x = latent.to(device) + n * sigmas[0]
    return SAMPLERS[name](denoise, x, sigmas, noise=NoiseSource(seed, x, sigmas), callback=callback)


def header_tensors(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    """Meta tensors of the right shapes (no data) and the metadata: enough to plan and report."""
    path = Path(path)
    check_format(path)
    try:
        table, meta = read_header(path)
    except (WeightsFormatError, OSError) as err:
        raise LoraFileError(f"{path.name}: {err}") from err
    return {k: torch.empty(v.shape, device="meta") for k, v in table.items()}, meta


def weight_bytes(module: nn.Module) -> int:
    """Bytes held by the module's parameters and buffers in their storage format."""
    seen: set[int] = set()
    total = 0
    for t in [*module.parameters(), *module.buffers()]:
        if t is None or t.is_meta or id(t) in seen:
            continue
        seen.add(id(t))
        total += t.numel() * t.element_size()
    return total
