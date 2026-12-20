"""Reference latents (seam SM3): the one place that builds reference-latent sequences, their RoPE position offsets and
bounding-box layouts. Families call it. A reference rides on a conditioning entry as plain extras, so conditioning
bundles and the disk cache carry it: `extras["references"]` lists `{latent, id, desc, src_bbox, tgt_bbox}` (JSON) in the
order the nodes added them, and each `latent` names the tensor extra `"reference.<n>"` that holds it.

- `add(cond, latent, ...)` appends a reference to every entry of a conditioning (the Reference latent node).
- `of(entry)` lists an entry's references; `latents(entries, b)` the call's per-reference latents batched like `x_in`
  (entries without that reference get zeros; a call's entries share the reference count, else the first entry's wins).
- `offsets(scheme, n)`: the first RoPE axis per reference. `kontext` (FLUX.1 Kontext: every reference at 1, the target at
  0), `index` (1, 2, 3 ...), `flux2` (FLUX.2's time axis: 10, 20, 30 ...; diffusers `_prepare_image_ids` scale 10),
  `qwen` (Qwen-Image edit: frame index 1, 2, 3 ..., the target is frame 0).
- `sequence(refs, pack, ids, scheme)`: the reference tokens and ids appended after the target's: `pack(latent)` gives
  `[B, n, D]` tokens, `ids(latent, offset)` their positions with the first axis at the reference's offset.
- `layout(refs)`: FLUX 3-style layout values `{id, desc, src_bbox, tgt_bbox}` (boxes as normalised x0, y0, x1, y1).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import graft as g
import torch

KEY = "references"
TENSOR = "reference."
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Reference:
    latent: torch.Tensor  # [B or 1, C, h, w] image or [B or 1, C, T, h, w] video, model space
    id: int | None = None  # the reference's number in a layout (FLUX 3); None: its position in the list, from 1
    desc: str = ""
    src_bbox: Box | None = None  # the part of the reference that is meant (normalised)
    tgt_bbox: Box | None = None  # where it goes in the target (normalised)


def box(value: Any) -> tuple[float, float, float, float] | None:
    """A normalised box from "x0, y0, x1, y1" text or four numbers; empty text is None."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    parts = [float(v) for v in (value.replace(";", ",").split(",") if isinstance(value, str) else value)]
    if len(parts) != 4:
        raise g.UserError(f"a box is four numbers x0, y0, x1, y1 in 0..1, got {value!r}")
    x0, y0, x1, y1 = parts
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise g.UserError(f"a box needs 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, got {value!r}")
    return x0, y0, x1, y1


def _box(v: Any) -> Box | None:
    return None if v is None else tuple(float(x) for x in v)  # type: ignore[return-value]


def of(entry: Any) -> list[Reference]:
    """An entry's references, in order."""
    extras = entry.extras or {}
    out = []
    for item in extras.get(KEY) or []:
        out.append(Reference(latent=extras[item["latent"]], id=item.get("id"), desc=str(item.get("desc") or ""),
                             src_bbox=_box(item.get("src_bbox")), tgt_bbox=_box(item.get("tgt_bbox"))))
    return out


def add(cond: g.ConditioningValue, latent: torch.Tensor, *, id: int | None = None, desc: str = "", src_bbox: Box | None = None,
        tgt_bbox: Box | None = None) -> g.ConditioningValue:
    """`cond` with one more reference on every entry (entries are copied; their extras otherwise unchanged)."""
    entries = []
    for e in cond.entries:
        items = list((e.extras or {}).get(KEY) or [])
        name = f"{TENSOR}{len(items)}"
        item = {"latent": name, "id": id, "desc": desc, "src_bbox": None if src_bbox is None else list(src_bbox),
                "tgt_bbox": None if tgt_bbox is None else list(tgt_bbox)}
        entries.append(g.CondEntry(cross_attn=e.cross_attn, pooled=e.pooled, extras={**e.extras, KEY: [*items, item], name: latent}))
    return g.ConditioningValue(arch=cond.arch, entries=entries)


def _rows(t: torch.Tensor, b: int) -> torch.Tensor:
    return t.expand(b, *t.shape[1:]) if t.shape[0] == 1 else t[:b] if t.shape[0] >= b else t[:1].expand(b, *t.shape[1:])


def latents(entries: list[Any], b: int) -> list[torch.Tensor]:
    """Per reference, its latent for every row of a call (`[len(entries) * b, ...]`); zeros for entries without it."""
    refs = [of(e) for e in entries]
    count = len(refs[0]) if refs else 0
    out = []
    for k in range(count):
        like = refs[0][k].latent
        out.append(torch.cat([_rows(r[k].latent if k < len(r) else torch.zeros_like(like), b) for r in refs]))
    return out


SCHEMES: dict[str, Callable[[int], int]] = {
    "kontext": lambda i: 1,
    "index": lambda i: i + 1,
    "flux2": lambda i: 10 + 10 * i,
    "qwen": lambda i: i + 1,
}


def offsets(scheme: str, n: int) -> list[int]:
    """The first RoPE axis of each of `n` references (module docstring)."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown reference offset scheme {scheme!r} (one of {', '.join(SCHEMES)})")
    return [SCHEMES[scheme](i) for i in range(n)]


def sequence(refs: list[torch.Tensor], pack: Callable[[torch.Tensor], torch.Tensor],
             ids: Callable[[torch.Tensor, int], torch.Tensor], scheme: str) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Reference tokens `[B, n, D]` and their ids `[n, axes]` in reference order (None, None without references)."""
    if not refs:
        return None, None
    tokens, positions = [], []
    for latent, offset in zip(refs, offsets(scheme, len(refs))):
        tokens.append(pack(latent))
        positions.append(ids(latent, offset))
    return torch.cat(tokens, dim=1), torch.cat(positions, dim=0)


def layout(refs: list[Reference]) -> list[dict[str, Any]]:
    """Layout values `{id, desc, src_bbox, tgt_bbox}` of the references that have a box or a description."""
    out = []
    for i, r in enumerate(refs, start=1):
        if r.src_bbox is None and r.tgt_bbox is None and not r.desc:
            continue
        out.append({"id": i if r.id is None else int(r.id), "desc": r.desc,
                    "src_bbox": None if r.src_bbox is None else list(r.src_bbox),
                    "tgt_bbox": None if r.tgt_bbox is None else list(r.tgt_bbox)})
    return out


def renumbered(refs: list[Reference]) -> list[Reference]:
    """The references with their layout ids filled in (position from 1 where unset)."""
    return [r if r.id is not None else replace(r, id=i) for i, r in enumerate(refs, start=1)]
