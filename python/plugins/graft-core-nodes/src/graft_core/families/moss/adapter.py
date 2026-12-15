"""The sampler's MOSS-Image network call: model time sigma -> MOSS time 1000 sigma, one Qwen3.5 sequence per entry (each
item at its own text length), `extra["skip_layers"]` (the unconditional pass of the family's guidance, skip-layer
guidance) skips whole blocks, and the entries' reference latents (`conditioning.references`, seam SM3; the edit LoRA)
become the t = 0 reference branch whose per-block K/V are computed once per sampling run and skip set and shared by both
CFG sides."""

from __future__ import annotations

import logging
from typing import Any

import graft as g
import torch

from graft_core.conditioning import references
from graft_core.patches import PatchContext

log = logging.getLogger(__name__)
TIME_SCALE = 1000.0
_KNOWN = {"skip_layers"}


def _row(t: torch.Tensor, i: int) -> torch.Tensor:
    return t[i if t.shape[0] > 1 else 0]


def context_of(entry: Any, i: int) -> torch.Tensor:
    """The entry's [L, D] text states for row `i` (an `attention_mask` extra trims padded tokens)."""
    seq = entry.cross_attn
    seq = _row(seq, i) if seq.ndim == 3 else seq
    mask = (entry.extras or {}).get("attention_mask")
    if mask is not None:
        m = torch.as_tensor(mask).reshape(-1, seq.shape[0])
        seq = seq[_row(m, i).to(seq.device).bool()]
    return seq


class MossAdapter:
    def __init__(self, net: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.net, self.device = net, device
        self.dtype = net.dtype
        self._kv: dict[tuple, tuple[list, list]] = {}
        self._warned = False

    def reference_kv(self, refs: list[Any], row: int, skip: frozenset[int]) -> list:
        latents = [_row(r.latent, row) if r.latent.ndim == 4 else r.latent for r in refs]
        for lat in latents:
            if lat.ndim != 3 or lat.shape[0] != self.net.cfg.latent_channels:
                raise g.UserError(f"a MOSS reference is an image latent with {self.net.cfg.latent_channels} channels (VAE Encode with "
                                  f"the FLUX.2 VAE), got {tuple(lat.shape)}")
        key = (skip, tuple((id(r.latent), row if r.latent.shape[0] > 1 else 0) for r in refs))
        hit = self._kv.get(key)
        if hit is None:
            with torch.no_grad():
                kv = self.net.reference_kv(latents, skip)
            hit = ([r.latent for r in refs], kv)  # the tensors are held so their ids stay unique for this run
            self._kv[key] = hit
            log.info("MOSS reference branch: %d reference(s), %d tokens, K/V cached%s", len(latents),
                     sum(int(x.shape[-2] * x.shape[-1]) for x in latents), f" (skipping {sorted(skip)})" if skip else "")
        return hit[1]

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        extra = dict(extra or {})
        unknown = sorted(set(extra) - _KNOWN)
        if unknown and not self._warned:
            log.info("MOSS-Image ignores these sampler extension inputs: %s", ", ".join(unknown))
            self._warned = True
        depth = len(self.net.layers)
        skip = frozenset(int(i) for i in extra.get("skip_layers") or ())
        if any(not 0 <= i < depth for i in skip):
            raise g.UserError(f"MOSS-Image skip layers must be block indices 0..{depth - 1}, got {sorted(skip)}")
        n = x_in.shape[0]
        b = n // len(entries)
        sigma = torch.as_tensor(t, device=self.device).float().reshape(-1)
        if sigma.numel() not in (1, n):
            sigma = sigma.reshape(n, -1)[:, 0]
        times = (sigma.expand(n) if sigma.numel() == 1 else sigma) * TIME_SCALE
        contexts, kvs = [], []
        for entry in entries:
            refs = references.of(entry)
            for i in range(b):
                contexts.append(context_of(entry, i))
                kvs.append(self.reference_kv(refs, i, skip) if refs else None)
        pctx = PatchContext(t=sigma, entries=entries, extras={"extensions": extra})
        out = self.net(x_in.to(self.device, self.dtype), times, contexts, skip=skip, ref_kv=kvs if any(k is not None for k in kvs) else None,
                       patch_ctx=pctx)
        return out.float()
