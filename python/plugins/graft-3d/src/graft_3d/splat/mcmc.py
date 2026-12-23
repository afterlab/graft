"""MCMC densification for 3D Gaussian splat training ("3D Gaussian Splatting as Markov Chain Monte Carlo", Kheradmand et al. 2024).

Adapted from nerfstudio-project/gsplat 1.5.3 (Apache-2.0, the version ComfyUI-H3-Splat vendors; see SOURCE.md):
`gsplat/strategy/mcmc.py` (MCMCStrategy.step_post_backward and its relocate / add steps) and `gsplat/strategy/ops.py` (relocate,
sample_add, inject_noise_to_position, the optimizer-state update), and the relocation kernel of `gsplat/cuda/csrc/RelocationCUDA.cu`
(equation 9 of the paper) written as tensor operations in the kernel's float32 order. Every `refine_every` steps between
`refine_start_iter` and `refine_stop_iter`, Gaussians whose opacity fell to `min_opacity` are moved onto living ones drawn by
opacity, and 5% more are added the same way up to `cap_max`; after every step the centres are nudged by noise shaped by each
Gaussian's covariance, strongest for the transparent ones. The random draws are torch's, in gsplat's order.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from graft_3d.splat.rasterize import covariances

N_MAX = 51  # the binomial table's size, as gsplat's initialize_state builds it
MULTINOMIAL_LIMIT = 2 ** 24


def binomials(n_max: int = N_MAX) -> torch.Tensor:
    b = torch.zeros((n_max, n_max))
    for n in range(n_max):
        for k in range(n + 1):
            b[n, k] = math.comb(n, k)
    return b


def relocation(opacities: torch.Tensor, scales: torch.Tensor, ratios: torch.Tensor, binoms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Equation 9 of the paper, as gsplat's relocation kernel computes it: the opacity and scale each of `ratios` copies of a Gaussian
    gets so that together they look like the one. `ratios` are clamped to 1..n_max."""
    n_max = binoms.shape[0]
    n = ratios.clamp(1, n_max).to(torch.int64)
    new_op = 1.0 - torch.pow(1.0 - opacities, 1.0 / n.to(opacities.dtype))
    denom = torch.zeros_like(opacities)
    for i in range(1, int(n.max()) + 1 if len(n) else 1):
        on = n >= i
        for k in range(i):
            # (-1)^k / sqrt(k + 1) in float32, as the kernel computes it
            coeff = torch.tensor((-1.0) ** k, dtype=torch.float32) / torch.sqrt(torch.tensor(float(k + 1), dtype=torch.float32))
            term = coeff.to(new_op) * new_op ** (k + 1)
            denom = torch.where(on, denom + binoms[i - 1, k].to(opacities) * term, denom)
    return new_op, (opacities / denom)[:, None] * scales


def _sample(weights: torch.Tensor, n: int) -> torch.Tensor:
    if weights.numel() <= MULTINOMIAL_LIMIT:
        return torch.multinomial(weights, n, replacement=True)
    import numpy as np

    w = (weights / weights.sum()).detach().cpu().numpy()
    return torch.from_numpy(np.random.choice(len(w), size=n, p=w, replace=True)).to(weights.device)


@torch.no_grad()
def _update(params: dict[str, torch.nn.Parameter], optimizers: dict[str, torch.optim.Optimizer], param_fn, state_fn) -> None:
    """Replace every parameter by `param_fn(name, p)` and its Adam moments by `state_fn(v)` (gsplat's _update_param_with_optimizer)."""
    for name in list(params):
        old = params[name]
        new = torch.nn.Parameter(param_fn(name, old.data), requires_grad=old.requires_grad)
        params[name] = new
        opt = optimizers.get(name)
        if opt is None:
            continue
        for group in opt.param_groups:
            st = opt.state.pop(old, {})
            for key in list(st):
                if key != "step":
                    st[key] = state_fn(st[key])
            group["params"] = [new]
            opt.state[new] = st


@dataclass
class MCMC:
    cap_max: int = 1_000_000
    noise_lr: float = 5e5
    refine_start_iter: int = 500
    refine_stop_iter: int = 25_000
    refine_every: int = 100
    min_opacity: float = 0.005
    binoms: torch.Tensor = field(default_factory=binomials)

    def step(self, params: dict[str, torch.nn.Parameter], optimizers: dict[str, torch.optim.Optimizer], step: int, lr: float) -> tuple[int, int]:
        """After the optimizer step: relocate and add on refining steps, then the noise. Returns (relocated, added)."""
        self.binoms = self.binoms.to(params["means"].device)
        moved = added = 0
        if self.refine_start_iter < step < self.refine_stop_iter and step % self.refine_every == 0:
            moved = self.relocate(params, optimizers)
            added = self.add(params, optimizers)
        self.noise(params, lr * self.noise_lr)
        return moved, added

    @torch.no_grad()
    def relocate(self, params, optimizers) -> int:
        opac = torch.sigmoid(params["opacities"].flatten())
        dead = opac <= self.min_opacity
        n = int(dead.sum())
        if n == 0:
            return 0
        dead_idx, alive_idx = dead.nonzero(as_tuple=True)[0], (~dead).nonzero(as_tuple=True)[0]
        picked = alive_idx[_sample(opac[alive_idx], n)]
        new_op, new_sc = relocation(opac[picked], torch.exp(params["scales"])[picked], torch.bincount(picked)[picked] + 1, self.binoms)
        new_op = new_op.clamp(min=self.min_opacity, max=1.0 - torch.finfo(torch.float32).eps)

        def param_fn(name, p):
            p = p.clone()
            if name == "opacities":
                p[picked] = torch.logit(new_op)
            elif name == "scales":
                p[picked] = torch.log(new_sc)
            p[dead_idx] = p[picked]
            return p

        def state_fn(v):
            v = v.clone()
            v[picked] = 0
            return v

        _update(params, optimizers, param_fn, state_fn)
        return n

    @torch.no_grad()
    def add(self, params, optimizers) -> int:
        count = len(params["means"])
        n = max(0, min(self.cap_max, int(1.05 * count)) - count)
        if n == 0:
            return 0
        opac = torch.sigmoid(params["opacities"].flatten())
        picked = _sample(opac, n)
        new_op, new_sc = relocation(opac[picked], torch.exp(params["scales"])[picked], torch.bincount(picked)[picked] + 1, self.binoms)
        new_op = new_op.clamp(min=self.min_opacity, max=1.0 - torch.finfo(torch.float32).eps)

        def param_fn(name, p):
            p = p.clone()
            if name == "opacities":
                p[picked] = torch.logit(new_op)
            elif name == "scales":
                p[picked] = torch.log(new_sc)
            return torch.cat([p, p[picked]])

        def state_fn(v):
            return torch.cat([v, torch.zeros((n, *v.shape[1:]), device=v.device, dtype=v.dtype)])

        _update(params, optimizers, param_fn, state_fn)
        return n

    @torch.no_grad()
    def noise(self, params, scale: float) -> None:
        opac = torch.sigmoid(params["opacities"].flatten())
        cov = covariances(params["quats"], params["scales"])
        gate = 1 / (1 + torch.exp(-100 * ((1 - opac) - 0.995)))
        noise = torch.randn_like(params["means"]) * gate[:, None] * scale
        params["means"].add_(torch.einsum("bij,bj->bi", cov, noise))
