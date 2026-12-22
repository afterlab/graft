"""The magic prompt and the JSON caption of Ideogram 4.6.

The magic prompt (ideogram-oss/ideogram4.6 `lora_magic_prompt.py`, Apache-2.0; SOURCE.md) rewrites a short prompt into
the structured JSON caption the model was trained on, with a LoRA on the same Qwen3-VL-8B as its text encoder. The LoRA
is applied through forward hooks only while the text is written (the image model always reads the plain encoder).
Text to image is two calls, each with its own system prompt and the user turn `Aspect ratio: {ar}\nPrompt: {text}`: the
prompt into a brief, then the brief into the caption (its aspect ratio and boxes dropped, element keys in order). With
pictures it is one call: the pictures (shrunk to 1024 px on the long side as JPEG 90 when larger), then their aspect
ratios in lowest terms and the request; the answer's `instruction_caption` is the prompt. The three system prompts come
with the release (`system_prompts.json`), not with Graft: they are read from beside the LoRA file.

The JSON caption (docs/prompting.md and `caption_verifier.py` of the same release) is built from fields in the key order
the model was trained with, minified.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

TEXT_TO_IMAGE_BRIEF = "text_to_image_brief"
TEXT_TO_IMAGE_CAPTION = "text_to_image_caption"
IMAGE_TO_IMAGE = "image_to_image"
SYSTEM_PROMPT_KEYS = (TEXT_TO_IMAGE_BRIEF, TEXT_TO_IMAGE_CAPTION, IMAGE_TO_IMAGE)
SYSTEM_FILES = ("{stem}.system_prompts.json", "system_prompts.json")
# The LoRA's generation config: sampled, temperature 0.7, top-k 20, top-p 0.8; the release's cap of 4096 new tokens.
SAMPLING = {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "repetition_penalty": 1.0, "max_new_tokens": 4096}
REFERENCE_MAX_SIDE = 1024
REFERENCE_JPEG_QUALITY = 90
MAX_ASPECT = 6

STYLE_PHOTO = ("aesthetics", "lighting", "photo", "medium", "color_palette")
STYLE_ART = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
ELEMENT_OBJ = ("type", "bbox", "desc", "color_palette")
ELEMENT_TEXT = ("type", "bbox", "text", "desc", "color_palette")
INSTRUCTION = ("high_level_instruction", "content_change_instructions", "content_that_stay_the_same", "style_change_instructions",
               "style_that_stay_the_same")
INSTRUCTION_ENTRY = ("type", "desc")
STYLE_PALETTE_MAX, ELEMENT_PALETTE_MAX = 16, 5
_HEX = re.compile(r"^#[0-9A-F]{6}$")


class PromptError(ValueError):
    pass


def dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


# ---- the magic prompt ----


def system_prompts(lora: Path) -> dict[str, str]:
    """The three system prompts the LoRA was trained with, from `system_prompts.json` beside the LoRA file."""
    places = [lora.parent / name.format(stem=lora.stem) for name in SYSTEM_FILES]
    for place in places:
        if place.is_file():
            stored = json.loads(place.read_text(encoding="utf-8"))
            missing = [k for k in SYSTEM_PROMPT_KEYS if not isinstance(stored.get(k), dict) or "text" not in stored[k]]
            if missing:
                raise PromptError(f"{place.name} has no {', '.join(missing)}: use the system_prompts.json of the Ideogram 4.6 release")
            return {k: stored[k]["text"] for k in SYSTEM_PROMPT_KEYS}
    raise PromptError("the magic prompt needs the system prompts of the Ideogram 4.6 release, which Graft does not ship: download "
                      "them with the LoRA (graft models get ideogram-4.6-magic-prompt-lora) or save magic_prompt_lora/system_prompts.json "
                      f"of ideogram-ai/Ideogram-4.6-dev beside the LoRA as {places[0].name} or {places[1].name}")


def lowest_terms(width: int, height: int) -> str:
    """`width:height` reduced by their gcd, clamped to 1:6..6:1."""
    if width <= 0 or height <= 0:
        raise PromptError(f"a size must be positive, not {width}x{height}")
    if width > MAX_ASPECT * height:
        return f"{MAX_ASPECT}:1"
    if height > MAX_ASPECT * width:
        return f"1:{MAX_ASPECT}"
    d = math.gcd(width, height)
    return f"{width // d}:{height // d}"


def text_to_image_turn(aspect_ratio: str, text: str) -> str:
    return f"Aspect ratio: {aspect_ratio}\nPrompt: {text}"


def image_to_image_turn(prompt: str, sizes: Sequence[tuple[int, int]]) -> str:
    lines = [f"  image {i}: {lowest_terms(w, h)}" for i, (w, h) in enumerate(sizes, start=1)]
    return "REFERENCE IMAGE ASPECT RATIOS:\n" + "\n".join(lines) + "\n\nUSER PROMPT:\n" + prompt


def shrink(picture: Any) -> Any:
    """A PIL picture as the LoRA was trained on it: at most 1024 px on its long side (thumbnail, then JPEG at 90)."""
    from PIL import Image

    if max(picture.size) <= REFERENCE_MAX_SIDE:
        return picture
    picture = picture.copy()
    picture.thumbnail((REFERENCE_MAX_SIDE, REFERENCE_MAX_SIDE))
    buffer = io.BytesIO()
    picture.convert("RGB").save(buffer, format="JPEG", quality=REFERENCE_JPEG_QUALITY)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def strip_fences(text: str) -> str:
    """Drop a ```json ... ``` fence around an answer."""
    text = text.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _loads(answer: str, what: str) -> Any:
    try:
        return json.loads(strip_fences(answer))
    except json.JSONDecodeError:
        raise PromptError(f"the magic prompt wrote no JSON {what}: {answer[:300]}") from None


def parse_brief(answer: str) -> str:
    data = _loads(answer, "brief")
    brief = data.get("prompt") if isinstance(data, dict) else None
    if not isinstance(brief, str) or not brief.strip():
        raise PromptError(f"the magic prompt wrote no brief: {answer[:300]}")
    return brief


def order_elements(data: dict) -> dict:
    composition = data.get("compositional_deconstruction")
    elements = composition.get("elements") if isinstance(composition, dict) else None
    if isinstance(elements, list):
        known = [*ELEMENT_TEXT, *ELEMENT_OBJ]
        composition["elements"] = [{k: e[k] for k in [*known, *e] if k in e} if isinstance(e, dict) else e for e in elements]
    return data


def parse_caption(answer: str) -> str:
    """The caption the model reads: no aspect ratio, no boxes, element keys in order, minified."""
    data = _loads(answer, "caption")
    if not isinstance(data, dict):
        raise PromptError(f"the magic prompt wrote no JSON caption: {answer[:300]}")
    data.pop("aspect_ratio", None)
    composition = data.get("compositional_deconstruction")
    for element in (composition.get("elements", []) if isinstance(composition, dict) else []):
        if isinstance(element, dict):
            element.pop("bbox", None)
    return dumps(order_elements(data))


def parse_instruction(answer: str) -> str:
    """`{"instruction_caption": {...}}` of an edit answer, its keys in order (the suggested canvas dropped), minified."""
    data = _loads(answer, "instruction")
    caption = data.get("instruction_caption") if isinstance(data, dict) else None
    if not isinstance(caption, dict):
        raise PromptError(f"the magic prompt wrote no instruction_caption: {answer[:300]}")
    ordered = {}
    for key in INSTRUCTION:
        if key in caption:
            value = caption[key]
            if isinstance(value, list):
                value = [{k: e[k] for k in INSTRUCTION_ENTRY if k in e} if isinstance(e, dict) else e for e in value]
            ordered[key] = value
    return dumps({"instruction_caption": ordered})


def read_lora(path: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, float]]:
    """The magic prompt LoRA: per target (`model.<text module>` / `visual.<vision module>`) its (A, B) and alpha / rank.
    ComfyUI's file (`text_encoders.transformer.` keys with an `.alpha` each) or PEFT's (`base_model.model.model.`, with
    the adapter_config.json beside it)."""
    from safetensors.torch import load_file

    state = load_file(str(path))
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in state.items():
        for prefix, lead in (("text_encoders.transformer.", ""), ("base_model.model.model.language_model.", "model."),
                             ("base_model.model.model.visual.", "visual.")):
            if key.startswith(prefix):
                rest = lead + key[len(prefix):]
                break
        else:
            raise PromptError(f"{path.name} is not the Ideogram 4.6 magic prompt LoRA (key {key})")
        if rest.endswith(".alpha"):
            pairs.setdefault(rest[: -len(".alpha")], {})["alpha"] = tensor
        else:
            target, part, _ = rest.rsplit(".", 2)
            pairs.setdefault(target, {})[part] = tensor
    config = None
    out, scales = {}, {}
    for target, pair in pairs.items():
        if "lora_A" not in pair or "lora_B" not in pair:
            raise PromptError(f"{path.name}: {target} has {sorted(pair)}, not lora_A and lora_B")
        rank = pair["lora_A"].shape[0]
        if "alpha" in pair:
            alpha = float(pair["alpha"])
        else:
            if config is None:
                place = path.parent / "adapter_config.json"
                if not place.is_file():
                    raise PromptError(f"{path.name} has no alpha values: put its adapter_config.json beside it")
                config = json.loads(place.read_text(encoding="utf-8"))
            alpha = float(config["lora_alpha"])
        out[target], scales[target] = (pair["lora_A"], pair["lora_B"]), alpha / rank
    return out, scales


def _module(llm: Any, target: str) -> torch.nn.Module | None:
    """The module a target names; None for the vision tower's when no tower is attached (a call without pictures never
    runs it)."""
    if target.startswith("model."):
        return llm.model.get_submodule(target[len("model."):])
    if target.startswith("visual."):
        tower = getattr(getattr(llm, "_encoder", None), "visual", None)
        return None if tower is None else tower.get_submodule(target[len("visual."):])
    raise PromptError(f"unknown LoRA target {target}")


@contextlib.contextmanager
def hooked(llm: Any, lora: dict[str, tuple[torch.Tensor, torch.Tensor]], scales: dict[str, float]) -> Iterator[None]:
    """The LoRA on `llm` (the text model and an attached vision tower) through forward hooks while inside: each hooked
    linear adds B(A(x)) * alpha / rank, computed in bf16 as the release's `HookedLora` does. Every target is checked
    before the first hook; the vision tower's are left out when no tower is attached (a call without pictures)."""
    targets = []
    for target, (a, b) in lora.items():
        try:
            module = _module(llm, target)
        except AttributeError:
            raise PromptError(f"the magic prompt LoRA targets {target}, which this model does not have: use the Qwen3-VL-8B "
                              "text encoder file") from None
        if module is None:
            continue
        out_f, in_f = getattr(module, "out_features", None), getattr(module, "in_features", None)
        if (out_f, in_f) != (b.shape[0], a.shape[1]):
            raise PromptError(f"the magic prompt LoRA has {tuple(b.shape[:1]) + tuple(a.shape[1:])} for {target}, the model "
                              f"{(out_f, in_f)}: use the Qwen3-VL-8B text encoder file")
        targets.append((module, a, b, scales[target]))
    handles = []

    def hook(a: torch.Tensor, b: torch.Tensor, scale: float):
        cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

        def run(module: torch.nn.Module, args: tuple, output: torch.Tensor) -> torch.Tensor:
            x = args[0]
            if x.device not in cache:
                cache[x.device] = (a.to(x.device, torch.bfloat16), b.to(x.device, torch.bfloat16))
            la, lb = cache[x.device]
            delta = F.linear(F.linear(x.to(torch.bfloat16), la), lb) * scale
            return (output.to(torch.bfloat16) + delta).to(output.dtype)

        return run

    try:
        for module, a, b, scale in targets:
            handles.append(module.register_forward_hook(hook(a, b, scale)))
        yield
    finally:
        for h in handles:
            h.remove()


# ---- the JSON caption ----


def palette(text: str, where: str, most: int) -> list[str]:
    colours = [c.strip().upper() for c in re.split(r"[,\s]+", text or "") if c.strip()]
    for c in colours:
        if not _HEX.match(c):
            raise PromptError(f"{where}: {c} is not a colour as #RRGGBB")
    if len(colours) > most:
        raise PromptError(f"{where}: {len(colours)} colours, at most {most}")
    return colours


def element(line: str, n: int) -> dict:
    """One element line: `text: <the words> | <description> [| #RRGGBB, ...]` or `[obj:] <description> [| #RRGGBB, ...]`."""
    kind, body = "obj", line.strip()
    head, sep, rest = body.partition(":")
    if sep and head.strip().lower() in ("text", "obj"):
        kind, body = head.strip().lower(), rest.strip()
    parts = [p.strip() for p in body.split("|")]
    where = f"element {n}"
    if kind == "text":
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise PromptError(f"{where}: write text: <the words> | <how they look>")
        words, desc, colours = parts[0], parts[1], "|".join(parts[2:])
        if len(words) > 1 and words[0] == words[-1] and words[0] in "\"'":
            words = words[1:-1]
        out = {"type": "text", "text": words, "desc": desc}
    else:
        if not parts[0]:
            raise PromptError(f"{where}: no description")
        desc, colours = parts[0], "|".join(parts[1:])
        out = {"type": "obj", "desc": desc}
    found = palette(colours, where, ELEMENT_PALETTE_MAX)
    if found:
        out["color_palette"] = found
    return out


def caption(*, description: str, style: str, aesthetics: str, lighting: str, look: str, medium: str, colours: str, background: str,
            elements: str) -> str:
    """The minified caption: high_level_description, style_description (photo: aesthetics, lighting, photo, medium,
    color_palette; art: aesthetics, lighting, medium, art_style, color_palette), compositional_deconstruction
    (background, elements), every key in that order; empty fields are left out, background and elements stay."""
    if style not in ("photo", "art"):
        raise PromptError("style is photo or art")
    if not description.strip():
        raise PromptError("the caption needs a high-level description")
    if not look.strip():
        raise PromptError("photo: describe the camera and lens; art: describe the art style")
    fields = {"aesthetics": aesthetics.strip(), "lighting": lighting.strip(), "medium": medium.strip(),
              ("photo" if style == "photo" else "art_style"): look.strip()}
    order = STYLE_PHOTO if style == "photo" else STYLE_ART
    style_desc = {k: fields[k] for k in order if k != "color_palette" and fields.get(k)}
    found = palette(colours, "style colours", STYLE_PALETTE_MAX)
    if found:
        style_desc["color_palette"] = found
    items = [element(line, i) for i, line in enumerate((line for line in elements.splitlines() if line.strip()), start=1)]
    return dumps({"high_level_description": description.strip(), "style_description": style_desc,
                  "compositional_deconstruction": {"background": background.strip(), "elements": items}})
