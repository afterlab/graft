"""Oracle check of the deterministic samplers: with a denoiser that returns the true x0, every sampler
must stay on the noising path x = alpha(sigma) * x0 + sigma * eps, so its result is known exactly.

    python -m leaxer_core.tools.sampler_oracle

Cases per sampler (euler, ddim, dpmpp_2m, uni_pc) and space (ve, flow): a run whose last sigma is not 0
(the result must be the noised latent at that sigma, as a SamplerAdvanced end_step split with leftover
noise hands to the next sampler), a run to sigma 0, and a SamplerAdvanced-style chain built with the node's
own `sliced_sigmas` (first half with leftover noise, second half from there to 0). uni_pc solves a final
sigma of 0 as UNI_PC_FINAL_SIGMA and divides by its alpha, so its expected value there is
noised(x0, eps, 1e-3) / alpha(1e-3). On flow a first sigma of 1 evaluates lambda with alpha clamped to
FLOW_ALPHA_FLOOR, which moves the multistep samplers' first step by up to that fraction, so flow cases are
held to twice the floor (a wrong scale shows as an error of order 1). CPU only, no model files.
"""

from __future__ import annotations

import torch

from leaxer_core.sampling.model_sampling import DiscreteSchedule, FlowSchedule, ModelSampling
from leaxer_core.sampling.run import Request, sliced_sigmas
from leaxer_core.sampling.samplers import DETERMINISTIC, SAMPLERS, UNI_PC_FINAL_SIGMA
from leaxer_core.sampling.space import FLOW, FLOW_ALPHA_FLOOR, VE, Space

TOL = {VE: 1e-5, FLOW: 2 * FLOW_ALPHA_FLOOR}
SHAPE = (1, 16, 32, 32)


def expected(space: Space, x0: torch.Tensor, eps: torch.Tensor, sigma: float, sampler: str) -> torch.Tensor:
    if sigma == 0 and sampler == "uni_pc":
        s = torch.tensor(UNI_PC_FINAL_SIGMA)
        return (space.alpha(s) * x0 + s * eps) / space.alpha(s)
    s = torch.tensor(sigma, dtype=torch.float64)
    return space.alpha(s) * x0 + s * eps


def run(sampler: str, space: Space, x0: torch.Tensor, x: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
    return SAMPLERS[sampler](lambda _x, _s: x0, x, sigmas.double(), space=space)


def report(label: str, tol: float, out: torch.Tensor, want: torch.Tensor, euler: torch.Tensor | None = None) -> bool:
    rel = float((out - want).norm() / want.norm())
    ratio = float(out.norm() / want.norm())
    vs_euler = "" if euler is None else f"  vs euler rel {float((out - euler).norm() / euler.norm()):.2e}"
    ok = rel <= tol
    print(f"  {label:44s} rel err {rel:.2e}  norm ratio {ratio:.6f}{vs_euler}  {'ok' if ok else 'WRONG'}")
    return ok


def chain(sampler: str, ms: ModelSampling, x0: torch.Tensor, eps: torch.Tensor, steps: int, split: int) -> bool:
    """SamplerAdvanced 0->split with leftover noise, then split->end with no noise added (node sigma slicing)."""
    first_sigmas = sliced_sigmas(ms, Request(0, steps, 1.0, sampler, "simple", end_step=split, return_leftover_noise=True))
    second_sigmas = sliced_sigmas(ms, Request(0, steps, 1.0, sampler, "simple", add_noise=False, start_step=split))
    space = ms.space
    x = space.alpha(first_sigmas[0].double()) * x0 + first_sigmas[0].double() * eps
    first = run(sampler, space, x0, x, first_sigmas)
    s_mid, s_end = float(first_sigmas[-1]), float(second_sigmas[-1])
    ok = report(f"{sampler} chain 0->{split} leftover (sigma {s_mid:.4f})", TOL[space], first, expected(space, x0, eps, s_mid, sampler))
    second = run(sampler, space, x0, first, second_sigmas)
    return report(f"{sampler} chain {split}->{steps} (to sigma {s_end:g})", TOL[space], second, expected(space, x0, eps, s_end, sampler)) and ok


def main() -> int:
    gen = torch.Generator().manual_seed(7)
    x0 = torch.randn(SHAPE, generator=gen, dtype=torch.float64)
    eps = torch.randn(SHAPE, generator=gen, dtype=torch.float64)
    cases = {
        VE: (torch.linspace(14.6, 0.5, 9), torch.cat([torch.linspace(14.6, 0.03, 9), torch.zeros(1)])),
        FLOW: (torch.linspace(1.0, 0.5, 9), torch.linspace(1.0, 0.0, 9)),
    }
    schedules = {VE: DiscreteSchedule(), FLOW: FlowSchedule(None)}
    names = [name for name in SAMPLERS if name in DETERMINISTIC]
    bad = 0
    for space, (partial, full) in cases.items():
        for sigmas, kind in ((partial, f"final sigma {float(partial[-1]):g}"), (full, "final sigma 0")):
            print(f"== {space.name}: sigmas {float(sigmas[0]):g} -> {float(sigmas[-1]):g} ({len(sigmas) - 1} steps), {kind}")
            x = space.alpha(sigmas[0].double()) * x0 + sigmas[0].double() * eps
            euler = run("euler", space, x0, x, sigmas)
            for name in names:
                want = expected(space, x0, eps, float(sigmas[-1]), name)
                bad += not report(name, TOL[space], run(name, space, x0, x, sigmas), want, None if name == "euler" else euler)
        print(f"== {space.name}: SamplerAdvanced chain, 8 steps simple, split at 4")
        for name in names:
            bad += not chain(name, schedules[space], x0, eps, 8, 4)
    tols = ", ".join(f"{space.name} {tol:g}" for space, tol in TOL.items())
    print(f"{'all cases on the noising path' if not bad else f'{bad} case(s) off the noising path'} (tolerance {tols})")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
