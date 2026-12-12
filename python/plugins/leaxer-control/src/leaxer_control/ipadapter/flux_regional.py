"""Masked IP-Adapters on FLUX.1 confined to their mask (contract control-media.md sections 4.3 and 8).

Masking the injection alone does not confine a reference on FLUX: the joint attention of every later block lets the
unmasked image tokens read the changed masked ones, and the base model then redraws the rest of the picture to fit
(CT6 measured both people changing). `RegionalComposite` separates the two regions at the level of the transformer's
prediction. For a network call with masked adapter slots (forward hooks on the transformer; calls without them run
once, unchanged):

- one pass per masked slot `k` on the sampler's latent, with the unmasked slots plus slot `k` (its injection masked
  as before): `v_k`;
- one adapter-free context pass: the unmasked slots only, on the sampler's latent outside the masks and on a shadow
  latent inside them: `v_ctx`. The shadow is the masked region as it would be without the masked adapters: it starts
  as the sampler's latent at the first such call and follows `v_ctx` by an Euler step from call to call
  (`dx/dsigma = v` for rectified flow), per conditioning row;
- the prediction composited on the packed tokens: `v = (1 - U) * v_ctx + sum_k U * m_k / sum_j m_j * v_k`, with `m_k` the
  slot's mask (per batch item, every row of the call) and `U` their union clamped to 1.

Outside the masks the prediction is computed from a picture that never saw the reference, so the rest stays what the
render would be without it (exactly, for the Euler sampler without CFG; other samplers drift by their difference to
an Euler step); inside, the reference applies with the rest of the picture as its context. Cost: one extra transformer
pass per masked slot and call. Rows of a call that is split from the masked rows (another batch chunk) are not
composited.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from leaxer_control.ipadapter.attention import IpRun


@dataclass
class _Shadow:
    entry: Any
    latent: torch.Tensor  # [b, L, C] float32, packed tokens
    sigma: float
    velocity: torch.Tensor | None = None


def _masked(part: Any) -> bool:
    return any(m is not None for m in part.masks)


def _prediction(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output.sample


def _with_prediction(output: Any, v: torch.Tensor) -> Any:
    if isinstance(output, tuple):
        return (v, *output[1:])
    output.sample = v
    return output


class RegionalComposite:
    """Forward hooks on a FLUX transformer that confine masked adapter slots to their masks (module docstring).

    The pre-hook narrows the outer call's plan to the unmasked slots plus the first masked one; the hook runs the other
    masked slots and the context pass through `module.forward` with the outer call's arguments (ControlNet residuals
    included), composites, and puts the full plan back."""

    def __init__(self, network: torch.nn.Module, run: IpRun):
        self.run, self.full, self.passes = run, None, 0
        self.shadows: dict[int, _Shadow] = {}
        self.handles = [network.register_forward_pre_hook(self._pre, with_kwargs=True),
                        network.register_forward_hook(self._post, with_kwargs=True)]

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles, self.shadows = [], {}

    def _pre(self, module: torch.nn.Module, args: tuple, kwargs: dict) -> None:
        parts = self.run.parts
        regional = [p for p in parts if _masked(p)]
        self.full = parts if regional else None
        if regional:
            self.run.parts = [p for p in parts if not _masked(p)] + regional[:1]

    def _post(self, module: torch.nn.Module, args: tuple, kwargs: dict, output: Any) -> Any:
        full, self.full = self.full, None
        if full is None:
            return None
        run = self.run
        common, regional = [p for p in full if not _masked(p)], [p for p in full if _masked(p)]
        hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        masks = [self._item_mask(p, hidden.shape[0], hidden.shape[1]) for p in regional]
        total = torch.stack(masks).sum(0)
        union = total.clamp(max=1.0)
        context = self._context(hidden, union)
        try:
            outs = [_prediction(output)]
            for part in regional[1:]:
                run.parts = common + [part]
                outs.append(_prediction(module.forward(*args, **kwargs)))
            run.parts = common
            if "hidden_states" in kwargs:
                ctx = module.forward(*args, **{**kwargs, "hidden_states": context})
            else:
                ctx = module.forward(context, *args[1:], **kwargs)
            base = _prediction(ctx).float()
        finally:
            run.parts = full
        self._advance(base)
        self.passes += len(regional)
        v = (1.0 - union) * base
        share = union / total.clamp_min(1e-6)
        for m, out in zip(masks, outs):
            v = v + (m * share) * out.float()
        return _with_prediction(output, v.to(outs[0].dtype))

    def _item_mask(self, part: Any, n: int, length: int) -> torch.Tensor:
        """The slot's mask on the packed tokens per batch item (max over its rows), on every row of the call: [N, L, 1]."""
        grid = self.run._mask_grid(part, length)  # [R, L, 1], ones for members without a mask
        rows = torch.zeros(n, length, 1, device=grid.device, dtype=torch.float32)
        rows.index_copy_(0, part.rows, grid)
        b = self.run.b
        return rows.view(n // b, b, length, 1).amax(0).repeat(n // b, 1, 1)

    def _context(self, hidden: torch.Tensor, union: torch.Tensor) -> torch.Tensor:
        """The context pass input: the sampler's latent outside the masks, each row's shadow inside (advanced first)."""
        run, b, sigma = self.run, self.run.b, self.run.sigma
        shadows = []
        for r, entry in enumerate(run.entries):
            now = hidden[r * b:(r + 1) * b].float()
            st = self.shadows.get(id(entry))
            if st is None or st.entry is not entry or st.velocity is None or sigma > st.sigma:
                latent = now.clone()
            else:
                latent = st.latent + (sigma - st.sigma) * st.velocity
            self.shadows[id(entry)] = _Shadow(entry, latent, sigma)
            shadows.append(latent)
        return (hidden.float() * (1.0 - union) + torch.cat(shadows) * union).to(hidden.dtype)

    def _advance(self, base: torch.Tensor) -> None:
        b = self.run.b
        for r, entry in enumerate(self.run.entries):
            self.shadows[id(entry)].velocity = base[r * b:(r + 1) * b].clone()
