"""PuLID on the FLUX.1 transformer: the id tokens' cross attention added to the image stream after blocks.

As the release's FLUX model does it: after double block `i` with `i % 2 == 0` and after single block `j` with `j % 4 == 0`,

    img += w * ca_k(id_tokens, img)          (k counts the injection sites: doubles first, then singles)

on the image tokens only (diffusers' blocks return the text and image streams apart). Forward hooks on those blocks add it
for the rows the current plan gives (`IpRun`: sigma window, per-row tokens, uncond tokens on the negative, weight per
site, an optional mask on the packed tokens), before any ControlNet residual of that block; calls without an active PuLID
adapter pass through untouched.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import graft as g
import torch

from graft_control.ipadapter.attention import IpRun
from graft_control.ipadapter.records import PULID_FLUX
from graft_control.ipadapter.weights import flux_blocks

DOUBLE_EVERY, SINGLE_EVERY = 2, 4


def sites(network: torch.nn.Module) -> list[tuple[str, int]]:
    doubles = len(network.transformer_blocks)
    singles = len(network.single_transformer_blocks)
    return [("transformer_blocks", i) for i in range(0, doubles, DOUBLE_EVERY)] + \
        [("single_transformer_blocks", j) for j in range(0, singles, SINGLE_EVERY)]


class PulidFluxRun:
    def __init__(self, network: torch.nn.Module, modules: Mapping[str, Any], ms: Any, device: torch.device, region: Any = None):
        self.sites = sites(network)
        for key, ca in modules.items():
            if len(ca.layers) != len(self.sites):
                raise g.ModelLoadError(f"this PuLID file has {len(ca.layers)} cross attentions; the transformer has {len(self.sites)} "
                                       "injection sites (double blocks every 2, single blocks every 4)")
        names = [f"{group}.{i}" for group, i in self.sites]
        self.run = IpRun(modules, ms, device, names, region=region, blocks=flux_blocks(len(names)), families={PULID_FLUX})
        self.where = f"{len(self.sites)} sites ({sum(g == 'transformer_blocks' for g, _ in self.sites)} double, " \
                     f"{sum(g != 'transformer_blocks' for g, _ in self.sites)} single blocks)"
        self.handles = []
        try:
            for k, (group, i) in enumerate(self.sites):
                block = getattr(network, group)[i]
                self.handles.append(block.register_forward_hook(self._hook(k)))
        except Exception:
            self.remove()
            raise

    def plan(self, x_in: torch.Tensor, sigma: torch.Tensor, rows: list[g.CondEntry]) -> None:
        self.run.plan(x_in, sigma, rows)

    def _hook(self, k: int):
        def hook(module: torch.nn.Module, args: tuple, output: Any) -> Any:
            if not self.run.parts or not isinstance(output, tuple) or len(output) != 2:
                return None
            img = self.inject(k, output[1])
            return None if img is output[1] else (output[0], img)
        return hook

    def inject(self, k: int, img: torch.Tensor) -> torch.Tensor:
        out = None
        for part in self.run.parts:
            if not part.live[k]:
                continue
            ca = part.layers.layers[k]
            delta = ca(part.tokens.to(img.dtype), img.index_select(0, part.rows)).float() * part.scales[k].view(-1, 1, 1)
            mask = self.run._mask_grid(part, img.shape[1])
            if mask is not None:
                delta = delta * mask
            if out is None:
                out = img.clone()
            out.index_add_(0, part.rows, delta.to(img.dtype))
            self.run.applied += 1
        return img if out is None else out

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []
        self.run.parts = []
