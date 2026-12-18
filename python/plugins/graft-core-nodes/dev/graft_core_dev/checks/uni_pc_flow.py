"""UniPC on a flow model is the releases' solver: the scheduler's own sigmas, and a corrector that stays between the x0
estimates of the first steps, where a flow schedule starts at pure noise and the first step is very wide in log-SNR."""

from __future__ import annotations


def run(family, ctx) -> list[str]:
    if family.NAME != "wan":
        return []
    import torch

    from graft_core.sampling.model_sampling import DiscreteSchedule, FlowSchedule
    from graft_core.sampling.run import Request, sliced_sigmas
    from graft_core.sampling.samplers import SAMPLERS
    from graft_core.sampling.schedulers import make_sigmas

    problems = []
    flow, eps = FlowSchedule(None, shift=3.0), DiscreteSchedule()
    request = Request(0, 20, 5.0, "uni_pc", "simple")
    if not torch.equal(sliced_sigmas(flow, request), make_sigmas(flow, "simple", 20)):
        problems.append("a flow run of uni_pc does not use the scheduler's own sigmas")
    if not torch.equal(sliced_sigmas(eps, request), make_sigmas(eps, "simple", 20, discard_penultimate=True)):
        problems.append("an SD run of uni_pc no longer drops the second-to-last sigma")

    # The x0 estimate is 0 at pure noise and 1 from the second call on, the noise is 0: every latent on the way is
    # alpha times a mean of the two estimates, so never above alpha.
    calls = []

    def denoise(x, sigma):
        calls.append(float(sigma))
        return torch.full_like(x, 0.0 if len(calls) == 1 else 1.0)

    sigmas = torch.tensor([1.0, 0.98, 0.96], dtype=torch.float64)
    end = float(SAMPLERS["uni_pc"](denoise, torch.zeros(1, dtype=torch.float64), sigmas, space=flow.space)[0]) / (1.0 - 0.96)
    if not 0.5 < end < 1.0:
        problems.append(f"after two steps the latent holds {end:.2f} times an x0 that went from 0 to 1")
    return problems
