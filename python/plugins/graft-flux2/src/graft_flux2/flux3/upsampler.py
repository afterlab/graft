"""The FLUX 3 prompt upsampler (black-forest-labs/flux-3-image-klein-pup, a Qwen3.5-9B fine-tune; Apache-2.0) on the core
generation runtime (`graft_core.text.generate`, T4) with the GGUF maps of T5.

One greedy generation per request, as diffusers' `upsample_prompt` (adapted from BFL's `pup.py` / `bbox.py`): the mode
follows the inputs (`t2i`, `i2i` with reference pictures, `t2i_bbox` / `i2i_bbox` with layout boxes); an edit's user
turn is the pictures (each composited on white, resized to the per-count pixel budget with sides multiple of 32 and
re-encoded as JPEG 92, as the upsampler saw them in training) and the release's scaffold around the instruction; layout
boxes are written into the request as the locked box table and re-imposed on the answer (`reconcile_boxes`). The
helpers are diffusers' own (`diffusers.modular_pipelines.flux3.prompt_upsampler`).

The four system prompts ship with the weights (`system_prompts.json` of the release, keys t2i, i2i, t2i_bbox, i2i_bbox)
and are read from the user's files, never shipped here: `<model stem>.system_prompts.json` or `system_prompts.json` beside
the upsampler file or beside its mmproj file, or `system_prompt_<mode>.txt` there; the node's `system` input wins.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import graft as g

MODES = ("t2i", "i2i", "t2i_bbox", "i2i_bbox")


def mode_of(n_images: int, boxes: bool) -> str:
    return ("i2i" if n_images else "t2i") + ("_bbox" if boxes else "")


def candidates(paths: list[Path], mode: str) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        out += [p.parent / f"{p.stem}.system_prompts.json", p.parent / "system_prompts.json", p.parent / f"system_prompt_{mode}.txt"]
    return list(dict.fromkeys(out))


def system_prompt(paths: list[Path], mode: str, given: str = "") -> str:
    """The system turn of `mode` (module docstring); a missing text is a UserError naming where it is looked for."""
    if given.strip():
        return given
    for found in candidates(paths, mode):
        if not found.is_file():
            continue
        if found.suffix == ".txt":
            text = found.read_text(encoding="utf-8").strip()
        else:
            try:
                text = str(json.loads(found.read_text(encoding="utf-8")).get(mode) or "").strip()
            except (ValueError, AttributeError) as err:
                raise g.UserError(f"{found}: not a system_prompts.json of the FLUX 3 upsampler ({err})") from err
        if text:
            return text
    where = ", ".join(str(c) for c in candidates(paths, mode)[:3])
    raise g.UserError(f"the FLUX 3 upsampler's {mode} system prompt ships with its weights and Graft does not include it: put the "
                      f"release's system_prompts.json beside the upsampler file ({where}) or paste the text into the system input")


def pil(image: Any) -> Any:
    """One picture `[H, W, C]` in 0..1 (or a PIL image) as an RGB(A) PIL image."""
    import numpy as np
    import PIL.Image

    if isinstance(image, PIL.Image.Image):
        return image
    arr = (image.detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = arr[..., 0]
    return PIL.Image.fromarray(arr)


def pictures(*values: Any) -> list[Any]:
    """The pictures of Image values (each batch item one picture) and lists of them, in order, as PIL images."""
    out = []
    for value in values:
        if value is None:
            continue
        for item in value if isinstance(value, (list, tuple)) else [value]:
            t = getattr(item, "tensor", item)
            if hasattr(t, "dim") and t.dim() == 4:
                out += [pil(t[i]) for i in range(t.shape[0])]
            else:
                out.append(pil(t))
    return out


def request_turn(request: str, n_images: int, locked: list[dict] | None) -> str:
    """The user turn's text: the request (with the locked box table when there are boxes), inside the release's scaffold
    for an edit."""
    from diffusers.modular_pipelines.flux3.prompt_upsampler import I2I_SCAFFOLD, format_layout_request

    if locked:
        request = format_layout_request(request, locked)
    return I2I_SCAFFOLD[bool(locked)].format(instruction=request) if n_images else request


def upsample(ctx: g.Context, llm: g.ModelHandle, request: str, images: list[Any], boxes: list[dict] | None, *, system: str = "",
             max_new_tokens: int = 0, extra_paths: list[Path] | None = None) -> str:
    from diffusers.modular_pipelines.flux3.prompt_upsampler import MAX_NEW_TOKENS, MAX_REFERENCES, boxes_to_canvas, prepare_reference, reconcile_boxes

    from graft_core.text.generate import generate_with
    from graft_core.text.generation.nodes import prompt_ids

    if len(images) > MAX_REFERENCES:
        raise g.UserError(f"the FLUX 3 upsampler takes at most {MAX_REFERENCES} reference pictures, got {len(images)}")
    mode = mode_of(len(images), bool(boxes))
    path = Path(llm.descriptor["path"])
    paths = [path] + [Path(p) for p in (extra_paths or [])] + ([Path(llm.descriptor["mmproj"])] if llm.descriptor.get("mmproj") else [])
    sys_text = system_prompt(paths, mode, system)
    locked = boxes_to_canvas(boxes) if boxes else None
    try:
        refs = [prepare_reference(im, len(images)) for im in images]
    except ValueError as err:
        raise g.UserError(str(err)) from err
    ids, look = prompt_ids(path, llm.descriptor.get("encoder"), sys_text, request_turn(request, len(refs), locked), refs, False)
    n = int(max_new_tokens) if max_new_tokens > 0 else MAX_NEW_TOKENS
    ctx.log.info("FLUX 3 upsampler: mode %s, %d prompt tokens, %d picture(s), %d box(es), up to %d new tokens", mode, len(ids), len(refs),
                 len(locked or []), n)
    caption = generate_with(ctx, llm, ids, {"greedy": True, "max_new_tokens": n, "seed": 0}, [], look=look).strip()
    if not caption:
        raise g.UserError("the FLUX 3 prompt upsampler returned an empty caption")
    return reconcile_boxes(caption, locked) if locked else caption
