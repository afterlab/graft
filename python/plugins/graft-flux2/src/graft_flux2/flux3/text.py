"""FLUX 3 text conditioning (seam SM8: the family owns its recipe; the decoder-LLM runtime is `graft_core.text`).

As diffusers' `Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds`: one prompt per call as one user turn of the Qwen3-VL chat
template (generation prompt added), right-padded to a multiple of 80 tokens (the window is part of the recipe: the pads are
masked inside Qwen3-VL but the transformer attends to them), pads at position 1 (the training environment's transformers
4.57 behaviour), truncated at 8192 tokens; the hidden states after decoder layers 4, 8, ..., 32 (transformers'
`hidden_states[4, 8, ..., 32]`) concatenated per token: `[1, L, 8 * 2560]` = 20480 for Qwen3-VL-4B. Only 32 of the
encoder's 36 layers are built.
"""

from __future__ import annotations

import json
from typing import Any

from graft_core.text.recipe import chat
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, TapSpec

RECIPE_ID = "flux3"
PAD_MULTIPLE = 80
MAX_LENGTH = 8192
LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
CANVAS = 1000


def flux3_recipe(max_length: int = MAX_LENGTH) -> Recipe:
    return Recipe(id=RECIPE_ID if max_length == MAX_LENGTH else f"{RECIPE_ID}.{max_length}", version=1, render=chat("qwen3_vl"),
                  taps=TapSpec(layers=LAYERS, combine="concat"), padding=f"multiple_of:{PAD_MULTIPLE}", positions="pad_is_1",
                  batch_policy="per_prompt", post="keep_pads", max_length=max_length)


RECIPE = register_recipe(flux3_recipe())


# ---- layout boxes (the box table FLUX 3 reads after the caption) ----
# A layout is a JSON list of rows {"id", "desc", "from": "target" | "ref_image_<n>", "src": box | null, "tgt": box | null}
# with boxes as Graft's normalised x0, y0, x1, y1 (Flux3LayoutBox builds it). The model and its upsampler use
# [y_min, x_min, y_max, x_max]: 0-1 for the upsampler's user boxes, integers on a 0-1000 canvas in the caption's table.


def parse_layout(text: str) -> list[dict[str, Any]]:
    if not (text or "").strip():
        return []
    rows = json.loads(text)
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("a FLUX 3 layout is a JSON list of boxes (build it with FLUX 3 layout box)")
    return rows


def _yx(box: Any) -> list[float] | None:
    if box is None:
        return None
    x0, y0, x1, y1 = (float(v) for v in box)
    return [y0, x0, y1, x1]


def user_boxes(rows: list[dict[str, Any]], *, edit: bool) -> list[dict[str, Any]]:
    """The layout as the upsampler's user boxes (diffusers' `boxes` input): `{id, desc, bbox}` rows for text to image,
    `{id, desc, from, src_bbox, tgt_bbox}` rows for an edit; boxes [y_min, x_min, y_max, x_max] in 0-1."""
    out = []
    for i, row in enumerate(rows):
        rid, desc, origin = str(row.get("id") or f"obj_{i + 1}"), str(row.get("desc") or ""), str(row.get("from") or "target")
        src, tgt = _yx(row.get("src")), _yx(row.get("tgt"))
        if not edit:
            if origin != "target" or tgt is None:
                raise ValueError(f"box {rid}: text to image places new elements only (source target with a box); "
                                 "boxes on reference images need reference images")
            out.append({"id": rid, "desc": desc, "bbox": tgt})
        else:
            out.append({"id": rid, "desc": desc, "from": origin, "src_bbox": src, "tgt_bbox": tgt})
    return out


def table(rows: list[dict[str, Any]], *, edit: bool) -> list[dict[str, Any]]:
    """The layout as the caption's box table (integers on the 0-1000 canvas), as diffusers' `boxes_to_canvas`."""
    from diffusers.modular_pipelines.flux3.prompt_upsampler import boxes_to_canvas

    return boxes_to_canvas(user_boxes(rows, edit=edit))


def with_table(caption: str, rows: list[dict[str, Any]], *, edit: bool) -> str:
    """`caption` followed by the box table, as the upsampler's layout answers are (one space, then the JSON list)."""
    return f"{caption.strip()} {json.dumps(table(rows, edit=edit), ensure_ascii=False)}"
