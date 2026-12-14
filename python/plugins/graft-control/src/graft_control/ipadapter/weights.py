"""Per-block IP-Adapter weights from `weight_type` (contract control-media.md section 4.3).

Block identities come from the UNet's attention processor names: every cross-attention layer belongs to one
spatial transformer (`down_blocks.<b>.attentions.<a>`, `mid_block.attentions.0`, `up_blocks.<b>.attentions.<a>`).
The transformers are numbered in forward order (down, mid, up), 0..10 for SDXL. Behaviour, following the public
IP-Adapter and InstantStyle descriptions:

- `linear`: the weight everywhere;
- `ease_in` / `ease_out` / `ease_in_out` / `reverse_in_out`: the weight scaled from 1.0 down to 0.05 (or up)
  along the transformer index `t` of `n`: ease_in `0.05 + 0.95 (1 - t/n)`, ease_out `0.05 + 0.95 t/n`,
  ease_in_out `0.05 + 0.95 (1 - |t - n/2| / (n/2))`, reverse_in_out `0.05 + 0.95 |t - n/2| / (n/2)`;
- `weak_input` / `weak_middle` / `weak_output`: x0.2 in the down / mid / up blocks; `strong_middle`: x0.2 outside the mid block;
- SD 1.x: the same block kinds over its 16 transformers (6 down, 1 middle, 9 up), without the InstantStyle types;
- FLUX.1 (`flux_blocks`): every double block of the transformer is one block (`transformer_blocks.<i>`, kind `double`,
  index i of 19); only `FLUX_WEIGHT_TYPES` (linear and the eased types) apply there;
- InstantStyle (SDXL): the style transformer is `up_blocks.0.attentions.1`, the layout (composition) transformer is
  `down_blocks.2.attentions.1`. `style_transfer` = the style transformer only; `composition` = the layout transformer
  only; `strong_style_transfer` = every transformer except the layout one; `style_and_composition` = the style
  transformer at `weight` and the layout transformer at `weight_composition`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

WEIGHT_TYPES = ("linear", "ease_in", "ease_out", "ease_in_out", "reverse_in_out", "weak_input", "weak_output", "weak_middle",
                "strong_middle", "style_transfer", "composition", "strong_style_transfer", "style_and_composition")
STYLE, LAYOUT = "up_blocks.0.attentions.1", "down_blocks.2.attentions.1"
FLUX_WEIGHT_TYPES = ("linear", "ease_in", "ease_out", "ease_in_out", "reverse_in_out")
SD15_WEIGHT_TYPES = WEIGHT_TYPES[:9]  # no InstantStyle blocks: the SD 1.x UNet has no up_blocks.0 transformer to take the style
_NAME = re.compile(r"^(down_blocks|mid_block|up_blocks)(?:\.(\d+))?\.attentions\.(\d+)\.")
_KIND = {"down_blocks": "input", "mid_block": "middle", "up_blocks": "output"}
_ORDER = {"down_blocks": 0, "mid_block": 1, "up_blocks": 2}


@dataclass(frozen=True)
class Block:
    """Where one cross-attention layer sits: its transformer's name, kind (input, middle, output) and forward index."""

    transformer: str
    kind: str
    index: int
    count: int


def blocks_of(processor_names: list[str]) -> list[Block]:
    """The block of every cross-attention processor name (diffusers UNet naming), in the given order."""
    parsed = []
    for name in processor_names:
        m = _NAME.match(name)
        if m is None:
            raise ValueError(f"cannot place attention processor {name!r} in a UNet block")
        group, block, attn = m.group(1), int(m.group(2) or 0), int(m.group(3))
        prefix = f"{group}.attentions.{attn}" if group == "mid_block" else f"{group}.{block}.attentions.{attn}"
        parsed.append((prefix, group, (_ORDER[group], block, attn)))
    order = sorted({(key, prefix) for prefix, _, key in parsed})
    index = {prefix: i for i, (_, prefix) in enumerate(order)}
    return [Block(prefix, _KIND[group], index[prefix], len(order)) for prefix, group, _ in parsed]


def flux_blocks(count: int) -> list[Block]:
    """The blocks of a FLUX.1 transformer's `count` double blocks, in forward order."""
    return [Block(f"transformer_blocks.{i}", "double", i, count) for i in range(count)]


def factor(weight_type: str, weight: float, weight_composition: float, block: Block) -> float:
    """The weight of one layer for an adapter of `weight_type` (module docstring)."""
    t, n = block.index, max(1, block.count)
    half = n / 2.0
    match weight_type:
        case "linear":
            return weight
        case "ease_in":
            return weight * (0.05 + 0.95 * (1.0 - t / n))
        case "ease_out":
            return weight * (0.05 + 0.95 * (t / n))
        case "ease_in_out":
            return weight * (0.05 + 0.95 * (1.0 - abs(t - half) / half))
        case "reverse_in_out":
            return weight * (0.05 + 0.95 * (abs(t - half) / half))
        case "weak_input":
            return weight * (0.2 if block.kind == "input" else 1.0)
        case "weak_middle":
            return weight * (0.2 if block.kind == "middle" else 1.0)
        case "weak_output":
            return weight * (0.2 if block.kind == "output" else 1.0)
        case "strong_middle":
            return weight * (1.0 if block.kind == "middle" else 0.2)
        case "style_transfer":
            return weight if block.transformer == STYLE else 0.0
        case "composition":
            return weight if block.transformer == LAYOUT else 0.0
        case "strong_style_transfer":
            return 0.0 if block.transformer == LAYOUT else weight
        case "style_and_composition":
            return weight if block.transformer == STYLE else weight_composition if block.transformer == LAYOUT else 0.0
    raise ValueError(f"unknown weight_type {weight_type!r}")


def layer_weights(weight_type: str, weight: float, weight_composition: float, blocks: list[Block]) -> list[float]:
    return [factor(weight_type, weight, weight_composition, b) for b in blocks]
