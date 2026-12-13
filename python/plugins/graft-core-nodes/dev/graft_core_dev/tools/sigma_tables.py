"""Sigma tables and step schedules of the SDXL denoisers, printed against the closed-form formulas and
against diffusers' `EulerDiscreteScheduler` built from the vendored scheduler config. CPU only.

    python -m graft_core_dev.tools.sigma_tables [--steps 28]

eps: sigma_max ~ 14.61. Zero-terminal-SNR (v-prediction): sigma_max ~ 4.5e3 here (final abar clamped
to 4.897e-8); diffusers clamps the final abar to 2**-24 instead (sigma_max 4096), so only the last
table entry and schedules that start there differ, and the printout shows that difference explicitly.
"""

from __future__ import annotations

import argparse
import math

import torch

from graft_core.configs import load_config
from graft_core.sampling.model_sampling import ZTSNR_FINAL_ALPHA_BAR, DiscreteSchedule
from graft_core_dev.tools.helpers import ztsnr_sigma_max
from graft_core.sampling.schedulers import karras_sigmas, make_sigmas


def formula_sigmas(ztsnr: bool) -> list[float]:
    """Independent float64 evaluation in plain Python of the same closed forms."""
    n, b0, b1 = 1000, 0.00085, 0.012
    betas = [(math.sqrt(b0) + (math.sqrt(b1) - math.sqrt(b0)) * i / (n - 1)) ** 2 for i in range(n)]
    ac, prod = [], 1.0
    for b in betas:
        prod *= 1.0 - b
        ac.append(prod)
    if ztsnr:
        s = [math.sqrt(a) for a in ac]
        s0, sl = s[0], s[-1]
        ac = [((x - sl) * s0 / (s0 - sl)) ** 2 for x in s]
        ac[-1] = ZTSNR_FINAL_ALPHA_BAR
    return [math.sqrt((1 - a) / a) for a in ac]


def diffusers_scheduler(prediction: str, ztsnr: bool, karras: bool):
    from diffusers import EulerDiscreteScheduler

    config = load_config("sdxl", "scheduler", name="scheduler_config.json")
    config.update(
        prediction_type=prediction,
        rescale_betas_zero_snr=ztsnr,
        timestep_spacing="linspace",
        use_karras_sigmas=karras,
    )
    return EulerDiscreteScheduler.from_config(config)


def fmt(xs) -> str:
    return " ".join(f"{float(x):.4f}" for x in xs)


def table_section(label: str, ztsnr: bool, prediction: str) -> None:
    sched = DiscreteSchedule(ztsnr=ztsnr)
    ref = torch.tensor(formula_sigmas(ztsnr), dtype=torch.float64)
    ours = sched.sigmas.double()
    d = diffusers_scheduler(prediction, ztsnr, karras=False)
    theirs = ((1 - d.alphas_cumprod.double()) / d.alphas_cumprod.double()) ** 0.5
    rel_formula = ((ours - ref).abs() / ref).max().item()
    rel_diffusers = ((ours[:-1] - theirs[:-1]).abs() / theirs[:-1]).max().item()
    print(f"== {label}")
    print(f"  sigma_min {float(sched.sigma_min):.6f}   sigma_max {float(sched.sigma_max):.4f}")
    print(f"  table[0:3] {fmt(ours[:3])}   table[-3:] {fmt(ours[-3:])}")
    print(f"  vs closed form (float64)       max rel diff over 1000 entries: {rel_formula:.2e}")
    print(f"  vs diffusers alphas_cumprod    max rel diff over entries 0..998: {rel_diffusers:.2e}")
    print(f"  final entry: ours {float(ours[-1]):.4f}  diffusers {float(theirs[-1]):.4f}")
    t_round = sched.t(sched.sigma(torch.tensor([0.0, 250.5, 500.0, 999.0])))
    print(f"  t(sigma(t)) round trip at t = 0, 250.5, 500, 999: {fmt(t_round)}")


def schedule_section(label: str, ztsnr: bool, prediction: str, steps: int) -> None:
    sched = DiscreteSchedule(ztsnr=ztsnr)
    print(f"== {label}: {steps} steps")
    for name, karras in (("normal", False), ("karras", True)):
        ours = make_sigmas(sched, name, steps)
        d = diffusers_scheduler(prediction, ztsnr, karras)
        d.set_timesteps(steps)
        theirs = d.sigmas.float()
        rel = ((ours - theirs).abs()[:-1] / theirs[:-1]).max().item()
        rel_tail = ((ours - theirs).abs()[1:-1] / theirs[1:-1]).max().item()
        print(f"  {name:7s} ours     first {fmt(ours[:4])} ... last {fmt(ours[-4:])}")
        print(f"  {name:7s} diffusers first {fmt(theirs[:4])} ... last {fmt(theirs[-4:])}")
        print(f"  {name:7s} max rel diff (excluding the final 0): {rel:.2e}; excluding the first sigma too: {rel_tail:.2e}")
        ours_t = sched.t(ours[:-1])
        print(f"  {name:7s} timesteps ours      {fmt(ours_t[:4])} ... {fmt(ours_t[-3:])}")
        print(f"  {name:7s} timesteps diffusers {fmt(d.timesteps[:4])} ... {fmt(d.timesteps[-3:])}")
    if ztsnr:
        d = diffusers_scheduler(prediction, ztsnr, karras=True)
        d.set_timesteps(steps)
        k = karras_sigmas(float(sched.sigma_min), float(d.sigmas[0]), steps)
        rel = ((k - d.sigmas.float()).abs()[:-1] / d.sigmas.float()[:-1]).max().item()
        print(f"  karras from diffusers' own sigma_max ({float(d.sigmas[0]):.1f}) with our formula: max rel diff {rel:.2e}")
        print("  -> the only difference is the clamped final abar (4.897e-8 here, 2**-24 in diffusers)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--steps", type=int, default=28)
    args = ap.parse_args()
    print(f"formula: zero-terminal-SNR sigma_max = sqrt((1 - a) / a) with a = {ZTSNR_FINAL_ALPHA_BAR} -> {ztsnr_sigma_max():.2f}")
    table_section("eps (scaled_linear 0.00085 -> 0.012, 1000 steps)", False, "epsilon")
    table_section("v-prediction + zero-terminal-SNR", True, "v_prediction")
    schedule_section("eps", False, "epsilon", args.steps)
    schedule_section("v + ztsnr", True, "v_prediction", args.steps)


if __name__ == "__main__":
    main()
