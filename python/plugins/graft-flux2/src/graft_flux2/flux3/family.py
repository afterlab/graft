"""The FLUX 3 family spec (graft_core.family): Image Klein, distilled and base, on the shared sampler, latent, LoRA and
reference nodes.

Arch ids: `flux3` (the latent: the FLUX.2 VAE's 128 channels at 1/16, typed for FLUX 3 by the Flux3VAE node),
`flux3.klein` (the step-distilled flow map: 16 Euler steps, no CFG, each call also told the time the step jumps to) and
`flux3.base` (50 steps, CFG 3.5 with a negative prompt). Both sample rectified flow on the constant sigma shift 6.93 over
`linspace(1, 1/n, n)` (diffusers `Flux3SetTimestepsStep`). The `flux3.schedule` sampler hook (on every FLUX 3 model's
descriptor) makes the `simple` scheduler's full schedules exactly the release's `linspace(1, 1/n, n)` (simple's table
steps of 1/1000 are within one step of it) and, for flow maps, passes each call the next sigma. Text: Qwen3-VL-4B through the
decoder-LLM runtime, recipe `flux3`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_core.toolkit.family import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, fitting, register_family
from graft_core.toolkit import sampling as extensions

from graft_flux2.flux3 import text  # noqa: F401  (registers the recipe)
from graft_flux2.flux3.adapter import TARGET
from graft_flux2.flux3.network import POINTS

ARCH = "flux3"
VARIANTS = {"flux3.klein": "FLUX 3 Image Klein", "flux3.base": "FLUX 3 Image Klein base"}

SHIFT_VALUE = 6.93
SHIFT = {"mode": "shift", "shift": SHIFT_VALUE}
LATENT = LatentLayout(kind="image", channels=128, spatial=16, pixel_multiple=16)
PREVIEW = str(Path(__file__).resolve().parents[3] / "preview_matrices.json")  # the FLUX.2 VAE's latent space
HOOK = "flux3.schedule"
DISTILLED = {"steps": 16, "cfg": 1.0}
BASE = {"steps": 50, "cfg": 3.5}


def sampling_block() -> dict[str, Any]:
    """The descriptor's `sampling` block: rectified flow on the constant sigma shift."""
    return {"kind": "flow", "prediction": "flow", "guidance": False, "shift": dict(SHIFT)}


def _sampling(arch: str) -> SamplingDefaults:
    d = BASE if arch == "flux3.base" else DISTILLED
    return SamplingDefaults(kind="flow", prediction="flow", shift=dict(SHIFT), steps=d["steps"], cfg=d["cfg"], sampler="euler",
                            scheduler="simple", cfg_mode="standard")


g.arch_spec(ARCH, "FLUX 3", latent={"channels": 128, "downscale": 16}, sampling=fitting(_sampling(ARCH)))
for _arch, _title in VARIANTS.items():
    g.arch_spec(_arch, _title, parent=ARCH, sampling=fitting(_sampling(_arch)))


def release_sigmas(steps: int) -> torch.Tensor:
    """The release's schedule: `linspace(1, 1/n, n)` through the sigma shift, then 0 (float32)."""
    s = torch.linspace(1.0, 1.0 / steps, steps, dtype=torch.float64)
    shifted = SHIFT_VALUE * s / (1.0 + (SHIFT_VALUE - 1.0) * s)
    return torch.cat([shifted, torch.zeros(1, dtype=torch.float64)]).float()


class ScheduleHook:
    """`flux3.schedule`: the release's full schedule in place of a `simple`-like one, and the flow map's target time."""

    def __init__(self, info: Any, flow_map: bool):
        self.info, self.flow_map = info, flow_map

    def sigmas(self, sigmas: torch.Tensor, ms: Any) -> torch.Tensor:
        """A full schedule whose unshifted times are within one table step (1/1000) of the release's (the `simple`
        scheduler's) becomes the release's; anything else (other schedulers, partial or wired schedules) is kept."""
        n = len(sigmas) - 1
        if n < 1 or float(sigmas[-1]) != 0.0 or abs(float(sigmas[0]) - 1.0) > 1e-6:
            return sigmas
        exact = release_sigmas(n).to(sigmas.device)
        if float((unshift(sigmas[:-1].double()) - unshift(exact[:-1].double())).abs().max()) <= 1.001e-3:
            return exact
        return sigmas

    def model_call(self, call: Any, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[Any], extra: Any) -> torch.Tensor:
        if self.flow_map:  # on the module, not in `extra`: the step cache keys its streams by the extra arguments
            object.__setattr__(self.info.network, TARGET, next_sigma(self.info.sigmas, float(sigma)))
        return call(x_in, t, sigma, rows, extra)

    def restore(self) -> None:
        if self.flow_map and TARGET in vars(self.info.network):
            delattr(self.info.network, TARGET)


def unshift(sigma: torch.Tensor) -> torch.Tensor:
    """The time before the sigma shift: t = sigma / (s - (s - 1) sigma)."""
    return sigma / (SHIFT_VALUE - (SHIFT_VALUE - 1.0) * sigma)


def next_sigma(schedule: torch.Tensor, sigma: float) -> float:
    """The schedule's value after `sigma` (the one at or just above it); 0 after the last."""
    values = [float(v) for v in schedule]
    for i, v in enumerate(values):
        if v <= sigma + 1e-6:
            if abs(v - sigma) <= 1e-6:
                return values[i + 1] if i + 1 < len(values) else 0.0
            return v  # an in-between evaluation (a multi-stage sampler): the next schedule value below it
    return 0.0


extensions.register_hook(HOOK, lambda info, params: ScheduleHook(info, bool(params.get("flow_map"))), title="FLUX 3's schedule")


def _inspect(path: Path) -> Any:
    from graft_flux2.flux3.network import inspect_transformer

    return inspect_transformer(path)


def _load(descriptor: dict) -> Any:
    from graft_flux2.flux3.loaders import load_flux3_transformer

    return load_flux3_transformer(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.toolkit.sampling import compute_dtype

    from graft_flux2.flux3.adapter import Flux3Adapter

    return Flux3Adapter(module, device, dtype=compute_dtype("flow", module, descriptor))


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_flux2.flux3.lora import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Peak activations of one call: `rows` sequences of the latent's cells, as many reference cells and ~1000 text tokens
    through one 3072-wide block in bf16 (qkv, the 18432-wide MLP input, residuals)."""
    tokens = int(shape[-2]) * int(shape[-1])
    return int(rows * (2 * tokens + 1024) * (3 * 3072 + 18432 + 4 * 3072) * 2)


SPEC = FamilySpec(
    arch=ARCH,
    title="FLUX 3",
    variants=VARIANTS,
    latent=LATENT,
    references=True,
    sampling=_sampling,
    adapter=_adapter,
    inspect=_inspect,
    load_network=_load,
    text=(TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen3vl_4b", options={"recipe": text.RECIPE_ID}),),
    vae="flux2",
    lora=_lora,
    lora_component="transformer",
    preview=PREVIEW,
    patch_points=POINTS,
    activation=_activation,
)

register_family(SPEC)
