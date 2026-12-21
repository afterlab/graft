"""A sampler for the list of Graft's Sampler node: the midpoint rule. It works with every model the Sampler runs, not only the toy."""

from __future__ import annotations

from graft_core.toolkit.sampling import register_sampler


def midpoint(denoise, x, sigmas, *, noise=None, callback=None, space=None):
    """Second order with two model calls a step: the slope is taken in the middle of the step and used for all of it.

    In both spaces (`space`) the slope of the probability-flow ODE is (x - x0) / sigma, so one formula serves SDXL and flow models.
    The numbers of the schedule stay tensors: for a model with sound each of them holds one number per part."""
    for i in range(len(sigmas) - 1):
        here, there = sigmas[i], sigmas[i + 1]
        x0 = denoise(x, here)
        if callback:
            callback(i, x, x0)  # preview, progress and cancel
        if sigmas.tolist()[i + 1] == 0:
            return x0  # the last step ends on the model's estimate
        middle = (here + there) / 2
        half = x + (x - x0) / here * (middle - here)
        slope = (half - denoise(half, middle)) / middle
        x = x + slope * (there - here)
    return x


register_sampler("example.toy/midpoint", midpoint)
