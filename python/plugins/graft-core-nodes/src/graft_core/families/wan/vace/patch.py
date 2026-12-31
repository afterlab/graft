"""The VACE branch of a Wan VACE network (`network.VaceWanModel`) on the Wan network's patch points.

Per network call, at `wan.blocks.pre` the VACE contexts of the call's conditioning entries are embedded into context
tokens; after base block `layers[k]` (`wan.blocks.block.<layer>.post`) VACE block k runs on them (block 0 with the
network's patch-embedded tokens) and its hint, times the context's strength, is added to the block's output. That is the
reference's `forward_vace` + `BaseWanAttentionBlock` (every hint is computed before the base blocks there, from the
same inputs; computing hint k just before it is used gives the same numbers and holds one context stream instead of
all hints). Several VACE contexts on one entry (chained Wan VACE nodes) each run the branch and add their hints, as
ComfyUI's list of VACE frames does.

Entry extras (set by the Wan VACE node): `wan_vace` = a list of `{"context": [1, 96, T, h, w], "strength": float,
"refs": int}`. An entry without them takes the first entry's that has them (the reference conditions both CFG sides on
the same context).
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch
import torch.nn.functional as F

from graft_core.families.wan.network import BLOCKS

KEY = "wan_vace"
STATE = "wan_vace.state"


def contexts(entries: list[Any], rows: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(context `[rows, 96, T, h, w]`, strengths `[rows]`) per VACE context of the call, rows in entry order."""
    lists = [list((e.extras or {}).get(KEY) or []) for e in entries]
    first = next((items for items in lists if items), None)
    if first is None:
        return []
    lists = [items or first for items in lists]
    if any(len(items) != len(first) for items in lists):
        raise g.UserError("the positive and negative conditioning carry different Wan VACE contexts: wire the same Wan VACE "
                          "node(s) into both")
    b = rows // len(entries)
    out = []
    for j in range(len(first)):
        ctx = [torch.as_tensor(items[j]["context"]) for items in lists]
        ctx = torch.cat([c.expand(b, *c.shape[1:]) if c.shape[0] == 1 else c for c in ctx])
        scales = torch.tensor([float(items[j]["strength"]) for items in lists for _ in range(b)])
        out.append((ctx, scales))
    return out


class ContextMismatch(RuntimeError):
    """The VACE context does not cover the latent the network got (a RuntimeError: regional areas then run uncropped)."""


def _fit(context: torch.Tensor, shape: tuple[int, ...] | None) -> torch.Tensor:
    """The context on the network's latent grid: an odd latent side was padded (replicate) by the adapter, so is the
    context; a context of other frames or sides is refused."""
    if shape is None:
        return context
    t, h, w = (int(n) for n in shape[2:])
    if context.shape[2] > t or context.shape[3] > h or context.shape[4] > w or h - context.shape[3] > 1 or w - context.shape[4] > 1:
        raise ContextMismatch(f"the Wan VACE context is {tuple(context.shape[2:])} (frames, rows, columns), the latent {(t, h, w)}: use "
                          "the latent of the same Wan VACE node (and Wan VACE trim references only after sampling)")
    ph, pw = h - context.shape[3], w - context.shape[4]
    if ph or pw:
        context = F.pad(context, (0, pw, 0, ph, 0, 0), mode="replicate")
    return context


def _add(hidden: torch.Tensor, hint: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    s = scales.reshape(-1)
    if bool((s == s[0]).all()):
        return hidden + hint * float(s[0])
    return hidden + hint * s.to(hint.device, torch.float32).reshape(-1, 1, 1)


def points(module: Any) -> dict[str, Any]:
    """The patches of one network call by hook-point name (`module` a `VaceWanModel`)."""
    layers = module.vace_config.layers
    last = len(layers) - 1

    def pre(hidden: torch.Tensor, ctx: Any) -> torch.Tensor:
        ctx.extras.pop(STATE, None)
        items = contexts(ctx.entries, hidden.shape[0])
        if not items:
            return hidden
        dtype = ctx.extras["context"].dtype
        streams = [module.embed(_fit(c, ctx.extras.get("latent_shape")).to(hidden.device), hidden.shape[1], dtype) for c, _s in items]
        ctx.extras[STATE] = {"x": hidden, "c": streams, "scales": [s for _c, s in items]}
        return hidden

    def post_of(k: int):
        def post(hidden: torch.Tensor, ctx: Any) -> torch.Tensor:
            state = ctx.extras.get(STATE)
            if not state:
                return hidden
            block = module.vace_blocks[k]
            ex = ctx.extras
            for j, c in enumerate(state["c"]):
                c, hint = block(c, state["x"], ex["e0"], ex["context"], ex["context_img_len"], ex["freqs"], ex["context"].dtype)
                state["c"][j] = c
                hidden = _add(hidden, hint, state["scales"][j])
            state["x"] = None  # only block 0 reads the network's tokens
            if k == last:
                ex.pop(STATE, None)
            return hidden

        return post

    out = {f"{BLOCKS}.pre": pre}
    out.update({f"{BLOCKS}.block.{layer}.post": post_of(k) for k, layer in enumerate(layers)})
    return out
