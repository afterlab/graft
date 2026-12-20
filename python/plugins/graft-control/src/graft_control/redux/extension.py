"""The `style_bias` sampler extension: `attn_bias` strength for Redux tokens on FLUX.1.

`ApplyStyleModel` (attn_bias, strength != 1) records on each conditioning entry where its style tokens sit in the text
sequence and log(strength). The extension adds that value to the attention logits of every query towards those keys
(an additive mask [rows, 1, 1, text + image tokens] given to the transformer's joint attention, double and single blocks
alike), so the style tokens keep their values and only their weight in the softmax changes. The core sampler builds it only
for runs whose entries carry the key; every other run is untouched.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

KEY = "style_bias"


class StyleBiasExtension:
    def __init__(self, info: Any):
        self.info = info
        self.plan: list[list[dict[str, Any]]] = []
        self.handle = None
        self.calls = 0

    def entries(self) -> list[Any]:
        return []

    def install(self) -> None:
        self.handle = self.info.network.register_forward_pre_hook(self._pre, with_kwargs=True)

    def kwargs(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[g.CondEntry]) -> dict[str, Any]:
        b = max(1, x_in.shape[0] // max(1, len(rows)))
        self.plan = [list((r.extras or {}).get(KEY) or []) for r in rows for _ in range(b)]
        return {}

    def _pre(self, module: torch.nn.Module, args: tuple, kwargs: dict[str, Any]):
        text, image = kwargs.get("encoder_hidden_states"), kwargs.get("hidden_states")
        if text is None or image is None or not any(self.plan) or len(self.plan) != text.shape[0]:
            return None
        total = text.shape[1] + image.shape[1]
        mask = torch.zeros(text.shape[0], 1, 1, total, dtype=image.dtype, device=image.device)
        for row, segments in enumerate(self.plan):
            for s in segments:
                if s["start"] + s["count"] > text.shape[1]:
                    raise g.UserError("the style tokens no longer fit the text sequence (the conditioning was cut after Apply style model)")
                mask[row, 0, 0, s["start"]:s["start"] + s["count"]] += float(s["bias"])
        self.calls += 1
        joint = dict(kwargs.get("joint_attention_kwargs") or {})
        joint["attention_mask"] = mask
        return args, {**kwargs, "joint_attention_kwargs": joint}

    def restore(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
            self.info.ctx.log.info("style_bias: attention bias applied in %d network calls", self.calls)


def style_bias_factory(info: Any, entries: list[g.CondEntry]) -> StyleBiasExtension | None:
    if not info.arch.startswith("flux1"):
        raise g.Unsupported(f"the attn_bias strength of a style model is built for FLUX.1; {info.arch} has no support for it (use multiply)")
    if not any(e.extras.get(KEY) for e in entries):
        return None
    return StyleBiasExtension(info)


def register() -> bool:
    try:
        from graft_core.toolkit import sampling as extensions
    except ImportError:
        return False
    extensions.register_extension(KEY, style_bias_factory, title="Apply style model (FLUX.1 Redux)")
    return True


REGISTERED = register()
