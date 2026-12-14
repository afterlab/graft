"""The sampler's Anima network call: each conditioning entry's Qwen3 states and T5 ids go through the LLM adapter once per
sampling run (cached on the adapter), then the DiT runs on the batched contexts at model time t = sigma."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F

from graft_core.patches import PatchContext

log = logging.getLogger(__name__)


def _expand(t: torch.Tensor, b: int) -> torch.Tensor:
    return t.expand(b, *t.shape[1:]) if t.shape[0] == 1 else t


def entry_context(net, entry: Any, device, dtype) -> torch.Tensor:
    """`[1 or B, 512, 1024]`: the LLM adapter on one entry (T5 weights scale their output tokens)."""
    extras = entry.extras or {}
    if "t5_ids" not in extras:
        raise ValueError("this conditioning has no T5 ids: Anima needs Text encode (Anima)")
    source = entry.cross_attn.to(device, dtype)
    ids = torch.as_tensor(extras["t5_ids"]).to(device).long()
    if ids.shape[0] != source.shape[0]:
        ids = _expand(ids, source.shape[0])
    out = net.llm_adapter(source, ids)
    weights = extras.get("t5_weights")
    if weights is not None:
        w = torch.as_tensor(weights).to(device, dtype).reshape(-1, ids.shape[1])
        out = torch.cat([out[:, : w.shape[1]] * w[..., None], out[:, w.shape[1]:]], dim=1)
    return out


class AnimaAdapter:
    def __init__(self, net: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.net, self.device = net, device
        self.dtype = net.t_embedding_norm.weight.dtype  # the compute dtype the loader chose (norms are held in it)
        self._contexts: dict[int, tuple[Any, torch.Tensor]] = {}
        self._warned = False

    def context(self, entry: Any) -> torch.Tensor:
        hit = self._contexts.get(id(entry))
        if hit is not None and hit[0] is entry:
            return hit[1]
        with torch.inference_mode():
            ctx = entry_context(self.net, entry, self.device, self.dtype)
        self._contexts[id(entry)] = (entry, ctx)
        return ctx

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        if extra and not self._warned:
            log.info("Anima ignores these sampler extension inputs: %s", ", ".join(sorted(extra)))
            self._warned = True
        n = x_in.shape[0]
        b = n // len(entries)
        contexts = [_expand(self.context(e), b) for e in entries]
        width = max(c.shape[1] for c in contexts)
        context = torch.cat([F.pad(c, (0, 0, 0, width - c.shape[1])) if c.shape[1] < width else c for c in contexts])
        t = torch.as_tensor(t, device=self.device).float().reshape(-1)
        timestep = t.expand(n) if t.numel() == 1 else t
        pctx = PatchContext(t=timestep, entries=entries)
        out = self.net(x_in.to(self.device, self.dtype), timestep, context, patch_ctx=pctx)
        return out.float()
