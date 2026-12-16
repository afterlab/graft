"""The character card format.

A card is a folder holding `character.json` and its reference images next to it:

    {"name": "Mira", "description": "tall, short silver hair, green eyes", "trigger_words": ["mira_char"],
     "lora": "mira-v2.safetensors", "lora_strength": 0.9, "images": ["front.png", "side.png"]}

`images` are plain file names inside the card folder. `lora` is the file name of a LoRA in a model folder (empty for none).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import graft as g

CARD_FILE = "character.json"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


@dataclass
class Card:
    name: str
    description: str = ""
    trigger_words: list[str] = field(default_factory=list)
    lora: str = ""
    lora_strength: float = 1.0
    images: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"name": self.name, "description": self.description, "trigger_words": self.trigger_words,
                "lora": self.lora, "lora_strength": self.lora_strength, "images": self.images}


def split_words(text: str) -> list[str]:
    """Trigger words from text separated by commas or new lines."""
    return [w.strip() for w in re.split(r"[,\n]", text or "") if w.strip()]


def plain_name(name: str, what: str) -> str:
    """A file or folder name with no directory part."""
    if not name or name != Path(name).name or name in (".", "..") or "\\" in name:
        raise g.UserError(f"{what} {name!r} must be a plain file name")
    return name


def read_card(path: Path) -> Card:
    """Read a card; `path` is its character.json (or the card folder)."""
    path = Path(path)
    if path.is_dir():
        path = path / CARD_FILE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise g.UserError(f"cannot read the character card {path.name}: {exc}") from exc
    if not isinstance(raw, dict) or not str(raw.get("name", "")).strip():
        raise g.UserError(f"{path.name} is not a character card (it needs a name)")
    words = raw.get("trigger_words", [])
    if isinstance(words, str):
        words = split_words(words)
    try:
        strength = float(raw.get("lora_strength", 1.0))
    except (TypeError, ValueError) as exc:
        raise g.UserError(f"{path.name}: lora_strength must be a number") from exc
    return Card(
        name=str(raw["name"]).strip(), description=str(raw.get("description", "")).strip(),
        trigger_words=[str(w).strip() for w in words if str(w).strip()], lora=str(raw.get("lora", "") or "").strip(),
        lora_strength=strength, images=[plain_name(str(i), "reference image") for i in raw.get("images", [])],
    )


def folder_name(name: str) -> str:
    """A safe folder name for a character name."""
    out = re.sub(r"[^\w .-]+", "_", name.strip()).strip(" .")
    if not out:
        raise g.UserError("the character needs a name")
    return out
