"""`<lora:name:weight>` prompt tags (A1111 / Forge syntax): `<lora:name>` (weight 1), `<lora:name:w>` (model and
text encoder), `<lora:name:w_model:w_clip>`; `<lyco:...>` is read the same way. Tag names match file names without
their extension, case-insensitively."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

TAG = re.compile(r"<(?:lora|lyco):([^:<>]+)((?::[^:<>]*){0,2})>", re.IGNORECASE)
_SPACES = re.compile(r"[ \t]{2,}")
log = logging.getLogger("graft.prompt")


@dataclass(frozen=True)
class LoraTag:
    name: str
    model_strength: float
    clip_strength: float
    text: str  # the tag as written


def _weight(text: str, tag: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{tag}: {text!r} is not a weight") from None


def find_tags(text: str) -> list[LoraTag]:
    """Every tag in order. A weight that is not a number raises ValueError."""
    out = []
    for m in TAG.finditer(text):
        weights = [w.strip() for w in m.group(2).split(":")[1:]]
        model = _weight(weights[0], m.group(0)) if weights and weights[0] else 1.0
        clip = _weight(weights[1], m.group(0)) if len(weights) > 1 and weights[1] else model
        out.append(LoraTag(m.group(1).strip(), model, clip, m.group(0)))
    return out


def strip_tags(text: str) -> str:
    """The text without its tags (runs of spaces they leave behind folded); unchanged when it has none."""
    if not TAG.search(text):
        return text
    return _SPACES.sub(" ", TAG.sub("", text)).strip()


def strip_for_encoder(text: str) -> str:
    """What a text encoder reads: a prompt's `<lora:...>` tags would be tokenized as words, so they are removed with a
    warning that a Prompt LoRAs node applies them."""
    if not TAG.search(text):
        return text
    names = ", ".join(m.group(0) for m in TAG.finditer(text))
    log.warning("the prompt has LoRA tags (%s): they were removed from the text; a Prompt LoRAs node applies them", names)
    return strip_tags(text)


def name_keys(name: str) -> set[str]:
    """Lower-case forms a tag may use for a model file name (`sub/detail_v2.safetensors`): the name, its last part,
    and both without the extension."""
    name = name.replace("\\", "/").lower()
    leaf = name.rsplit("/", 1)[-1]
    keys = {name, leaf}
    for k in (name, leaf):
        if "." in k.rsplit("/", 1)[-1]:
            keys.add(k.rsplit(".", 1)[0])
    return keys
