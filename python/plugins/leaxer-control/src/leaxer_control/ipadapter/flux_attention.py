"""IP-Adapter image attention on the FLUX.1 transformer's double blocks (contract control-media.md section 8).

The XLabs releases add, in every double block, an attention of the image stream's queries on the adapter's image
tokens, and add its result to the block's image-stream output after the feed-forward (no output projection, no
gate):

    img += sum_adapters  w_block * attn(norm_q(to_q(img_norm)), k_ip(tokens), v_ip(tokens)) * mask

The query is the block's own image-stream query after its RMS norm and before the rotary embedding; heads as the
block's attention. diffusers 0.43's `FluxIPAdapterAttnProcessor` implements the same formula and returns it as a third
output that `FluxTransformerBlock` adds after the feed-forward. Its class is not used as it is because it holds the
adapter weights as submodules of the transformer (they would join the network's own placement and offload hooks
instead of being their own model-manager entries), recomputes the whole joint attention, and has no per-row batching
(CFG rows without the adapter), per-block weights or masks. `FluxIpProcessor` instead wraps the block's own processor
(the text and image attention run unchanged, bit for bit) and returns the image attention as that third output,
so the block applies it exactly where the reference does. The math is checked against diffusers' processor in the
CT6 gate's differential.

The mask is placed on the packed image tokens: the latent's 2x2 patch grid (`h/2 x w/2`, row-major as `pack`),
cut to the sampler's region first (`IpRun`). The adapter's layer i is double block i; the single blocks are left
alone (the release has no single-stream projections).

Masking only the injection does not confine the reference on FLUX: every later block's joint attention lets the
unmasked image tokens read the changed masked ones, so the whole picture follows the reference (measured in CT6).
`flux_regional.RegionalComposite` makes the mask hold.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import leaxer as lx
import torch

from leaxer_control.ipadapter.attention import IpRun

_DOUBLE = re.compile(r"^transformer_blocks\.(\d+)\.attn\.processor$")


def double_names(network: torch.nn.Module) -> list[str]:
    """The double blocks' attention processor names in block order."""
    found = [(int(m.group(1)), n) for n in network.attn_processors if (m := _DOUBLE.match(n))]
    return [n for _, n in sorted(found)]


def _inner(attn: Any) -> int:
    return int(attn.heads) * int(attn.head_dim)


def check_fit(network: torch.nn.Module, names: list[str], modules: Mapping[str, Any], token_dims: Mapping[str, int]) -> None:
    """Every adapter has one layer per double block, with the block's attention width and the tokens' width."""
    attns = [network.get_submodule(n[: -len(".processor")]) for n in names]
    for key, layers in modules.items():
        if len(layers.layers) != len(attns):
            raise lx.ModelLoadError(f"this FLUX IP-Adapter has {len(layers.layers)} layers but the transformer has {len(attns)} double "
                                    "blocks")
        for number, layer, attn in zip(layers.numbers, layers.layers, attns):
            if layer.to_k_ip.out_features != _inner(attn) or layer.to_k_ip.in_features != token_dims[key]:
                raise lx.ModelLoadError(f"FLUX IP-Adapter layer {number} ({layer.to_k_ip.in_features}->{layer.to_k_ip.out_features}) does "
                                        f"not fit the block's attention ({_inner(attn)} wide) or the image tokens ({token_dims[key]} wide)")


def image_query(attn: Any, hidden: torch.Tensor) -> torch.Tensor:
    """The block's image-stream query as its processor computes it before RoPE: `norm_q(to_q(x))`, `[N, L, inner]`."""
    q = attn.to_q(hidden).unflatten(-1, (attn.heads, -1))
    return attn.norm_q(q).flatten(2)


class FluxIpProcessor:
    """A double block's own processor plus the image attention of the current plan, returned as the block's third
    attention output (added to the image stream after the feed-forward)."""

    def __init__(self, original: Any, run: IpRun, index: int):
        self.original, self.run, self.index = original, run, index

    def __call__(self, attn: Any, hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor | None = None,
                 attention_mask: torch.Tensor | None = None, image_rotary_emb: Any = None) -> Any:
        out = self.original(attn, hidden_states, encoder_hidden_states, attention_mask, image_rotary_emb)
        if not self.run.parts or not isinstance(out, tuple) or len(out) != 2:
            return out
        extra = self.run.attend(self.index, attn.heads, lambda: image_query(attn, hidden_states))
        return out if extra is None else (out[0], out[1], extra.to(out[0].dtype))
