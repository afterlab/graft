"""Krea 2 reference editing: the in-context recipe of the krea2_edit LoRAs (identity and general edits) trained with the
krea2edit-trainer ai-toolkit extension (Apache-2.0; SOURCE.md). The base
transformer is unchanged; an edit LoRA teaches it to read references.

- Appearance path: every reference is a clean VAE latent packed 2x2 like the target and joined to the sequence the blocks
  attend over at the same flow time, at RoPE frame k + 1 (the target is frame 0, text at the origin). Its rows and
  columns are those of the target grid ("aligned", how the LoRAs were trained); a reference smaller than the target sits
  at the fractional centre offset (target - reference) / 2. "beside" moves it right of the canvas (layout pin off),
  "bag of features" gives all its tokens the target's centre. Only the target tokens are read back. Sequence order is
  [text | target | references] here and [text | references | target] in the trainer: attention is order-free
  (positions ride on RoPE), so the two compute the same values.
- Boost: an additive log(boost) on the attention logits from target queries to a reference's keys (1 = off).
- Semantic path: the instruction is encoded by Qwen3-VL-4B with the reference pictures in the user turn, one
  vision block per picture before the instruction, at the prompt's own length; hidden states 2, 5, ..., 35, the 34-token
  system prefix dropped (the picture features stay in the conditioning). Pictures are capped at `grounding_px` on the
  longest side (Lanczos) first.
- Fit ("fit", the trained protocol): the source keeps its aspect and fits inside the output; near-matched aspects
  (within 8 %) are centre-cropped to fill it, otherwise the source is centre-cropped so the fitted size lands on the
  16-pixel grid exactly and resized there (no squash). "crop": centre-crop to the output aspect, resize to the output.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from graft_core.conditioning import references
from graft_core.families.krea2 import config as C
from graft_core.families.krea2.text import PREFIX, SUFFIX
from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, RenderedPrompt, TapSpec

RECIPE_ID = "krea2_edit"
VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"
GROUNDING_PX = 768  # the trainer's and the inference node's default cap
MAX_REFERENCES = 2  # the LoRAs are trained with one or two (scene, then subject)
FITS = ("fit", "crop")
POSITIONS = ("aligned", "beside", "bag of features")
OPTIONS = "krea2.reference_options"  # entry extra: {reference tensor name: {"position", "boost"}}
CROP_TOL = 0.08


def render(prompt: str, images: Any = None, videos: Any = None) -> RenderedPrompt:
    if videos:
        raise ValueError("Krea 2 edit grounding takes pictures, not videos")
    pics = tuple(images or ())
    return RenderedPrompt(text=PREFIX + VISION_BLOCK * len(pics) + (prompt or "") + SUFFIX, images=pics, extras={"prefix": PREFIX})


RECIPE = register_recipe(Recipe(id=RECIPE_ID, version=1, render=render, taps=TapSpec(layers=C.TEXT_LAYERS, combine="stack"),
                                padding="none", batch_policy="per_prompt", drop_prefix=C.PREFIX_TOKENS, post="masked_list"))


def grounding_picture(image: torch.Tensor, cap: int) -> Any:
    """A PIL picture of an image value `[1, H, W, C]` (or `[H, W, C]`), the longest side at most `cap` (0: as is), Lanczos."""
    from PIL import Image

    from graft_core.text.vision.processing import to_pil

    pic = to_pil(image).convert("RGB")
    if cap > 0 and max(pic.size) > cap:
        s = cap / max(pic.size)
        pic = pic.resize((max(1, round(pic.size[0] * s)), max(1, round(pic.size[1] * s))), Image.Resampling.LANCZOS)
    return pic


def encode(ctx: Any, clip: Any, text: str, pictures: list[Any]) -> torch.Tensor:
    """[1, L, 12 * 2560] (prefix dropped; picture features and the instruction, then the suffix), on the CPU."""
    from graft_core.families.krea2.text import flat
    from graft_core.text.api import encode_with

    out = encode_with(ctx, clip, RECIPE, [text], images=[list(pictures)])
    return flat(out.embeds[0]).cpu()


# Stays: the trainer's own sizes (floored to the pixel grid, a crop at the fit scale), not a cover and crop.
def fit_pixels(image: torch.Tensor, height: int, width: int, mode: str) -> torch.Tensor:
    """`[B, 3, H, W]` -> the reference pixels for a `height x width` output, as the trainer prepares them (`_fit_prep` for
    "fit", the legacy crop for "crop"; bilinear with antialias, the trainer's kernel)."""
    _, _, ih, iw = image.shape
    if mode not in FITS:
        raise ValueError(f"fit must be one of {FITS}, got {mode!r}")
    scale = min(height / ih, width / iw)
    near = ih * scale >= height * (1 - CROP_TOL) and iw * scale >= width * (1 - CROP_TOL)
    if mode == "crop" or near:  # centre-crop to the output aspect, then fill the output
        fill = max(height / ih, width / iw)
        box = (min(ih, int(round(height / fill))), min(iw, int(round(width / fill))))
        size = (height, width)
    else:  # fit inside: the fitted sides floored to the pixel grid, the source cropped to exactly that at the fit scale
        step = C.PIXEL_MULTIPLE
        size = tuple(min(max(step, int(src * scale) // step * step), max(step, out // step * step))
                     for src, out in ((ih, height), (iw, width)))
        box = (min(ih, max(1, int(round(size[0] / scale)))), min(iw, max(1, int(round(size[1] / scale)))))
    top, left = (ih - box[0]) // 2, (iw - box[1]) // 2
    image = image[..., top:top + box[0], left:left + box[1]]
    if tuple(image.shape[-2:]) != size:
        image = F.interpolate(image.float(), size=size, mode="bilinear", antialias=True)
    return image.clamp(0, 1)


def fit_latent(latent: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """A reference latent larger than the target grid (or with odd sides): centre-cropped to the target's aspect and
    resized onto it (bilinear; the pixel path of the Krea 2 edit reference node avoids this)."""
    rh, rw = latent.shape[-2:]
    if rh <= h and rw <= w and rh % C.PATCH == 0 and rw % C.PATCH == 0:
        return latent
    if rh <= h and rw <= w:  # odd sides only: drop the last row / column
        return latent[..., : rh // C.PATCH * C.PATCH, : rw // C.PATCH * C.PATCH]
    s = max(h / rh, w / rw)
    ch, cw = min(rh, int(round(h / s))), min(rw, int(round(w / s)))
    y0, x0 = (rh - ch) // 2, (rw - cw) // 2
    return F.interpolate(latent[..., y0:y0 + ch, x0:x0 + cw].float(), size=(h, w), mode="bilinear").to(latent.dtype)


def options(entry: Any) -> list[dict[str, Any]]:
    """Per reference of an entry, its {position, boost} (defaults: aligned, 1)."""
    extras = entry.extras or {}
    table = extras.get(OPTIONS) or {}
    return [{"position": "aligned", "boost": 1.0, **table.get(item["latent"], {})} for item in extras.get(references.KEY) or []]


def with_options(cond: Any, position: str, boost: float) -> Any:
    """`cond` with the options of its newest reference set (entries are copied)."""
    import graft as g

    entries = []
    for e in cond.entries:
        name = (e.extras.get(references.KEY) or [])[-1]["latent"]
        table = {**(e.extras.get(OPTIONS) or {}), name: {"position": position, "boost": float(boost)}}
        entries.append(g.CondEntry(cross_attn=e.cross_attn, pooled=e.pooled, extras={**e.extras, OPTIONS: table}))
    return g.ConditioningValue(arch=cond.arch, entries=entries)


def positions(grids: list[tuple[int, int]], modes: list[str], h: int, w: int) -> torch.Tensor:
    """Ids `[R, 3]` (frame, row, column) of the references' tokens for a target grid `h x w` (tokens). Reference k is frame
    k + 1. "aligned" (the trainer's geometry): the target's rows and columns, a smaller reference centred by the fractional
    offset (target - reference) / 2. "beside": columns shifted past the canvas (and past the previous beside reference), the
    position shift for conditions that are not spatially aligned with the target (OminiControl). "bag of features": every
    token at the target's centre, so the reference carries no layout."""
    blocks, next_col = [], float(w)
    for frame, ((gh, gw), mode) in enumerate(zip(grids, modes), start=1):
        if mode not in POSITIONS:
            raise ValueError(f"position must be one of {POSITIONS}, got {mode!r}")
        rows = torch.arange(gh, dtype=torch.float32)
        cols = torch.arange(gw, dtype=torch.float32)
        if mode == "aligned":
            rows, cols = rows + max(0.0, (h - gh) / 2), cols + max(0.0, (w - gw) / 2)
        elif mode == "beside":
            rows, cols = rows + max(0.0, (h - gh) / 2), cols + next_col
            next_col += gw
        else:
            rows, cols = torch.full_like(rows, (h - 1) / 2), torch.full_like(cols, (w - 1) / 2)
        grid = torch.stack(torch.broadcast_tensors(torch.full((gh, 1), float(frame)), rows[:, None], cols[None, :]), dim=-1)
        blocks.append(grid.reshape(gh * gw, 3))
    return torch.cat(blocks)


def call_references(entries: list[Any], b: int, h: int, w: int, pack: Any) -> dict[str, Any] | None:
    """The references of a call: tokens `[len(entries) * b, R, 64]`, ids `[R, 3]` and per-reference (token count, boost).
    An entry without references (an ungrounded negative, say) takes the first referenced entry's, as the reference applies
    them to every pass."""
    per = [(references.of(e), options(e)) for e in entries]
    donor = next((p for p in per if p[0]), None)
    if donor is None:
        return None
    per = [p if p[0] else donor for p in per]
    count = len(donor[0])
    if any(len(p[0]) != count for p in per):
        raise ValueError(f"positive and negative carry different reference counts ({sorted({len(p[0]) for p in per})})")
    tokens, grids, modes, boosts = [], [], [], []
    for k in range(count):
        lat = [fit_latent(p[0][k].latent, h, w) for p in per]
        if len({tuple(x.shape[-2:]) for x in lat}) != 1:
            raise ValueError("positive and negative carry references of different sizes")
        if lat[0].ndim != 4 or lat[0].shape[1] != C.LATENT_CHANNELS:
            raise ValueError(f"a Krea 2 reference is a [B, {C.LATENT_CHANNELS}, h, w] image latent, got {tuple(lat[0].shape)}")
        rows = torch.cat([_rows(x, b) for x in lat])
        tokens.append(pack(rows))
        grids.append((rows.shape[-2] // C.PATCH, rows.shape[-1] // C.PATCH))
        modes.append(str(donor[1][k]["position"]))
        boosts.append(float(donor[1][k]["boost"]))
    ids = positions(grids, modes, h // C.PATCH, w // C.PATCH)
    return {"tokens": torch.cat(tokens, dim=1), "ids": ids, "spans": [(gh * gw, bst) for (gh, gw), bst in zip(grids, boosts)]}


def _rows(t: torch.Tensor, b: int) -> torch.Tensor:
    return t.expand(b, *t.shape[1:]) if t.shape[0] == 1 else t[:b] if t.shape[0] >= b else t[:1].expand(b, *t.shape[1:])


def log_boost(boost: float) -> float:
    """The additive attention-logit bias of a reference boost: softmax(qk + log b) weighs that reference's keys b times before
    the normalisation (1 = off; an additive logit bias as in eDiff-I's paint-with-words)."""
    return math.log(max(float(boost), 1e-4))
