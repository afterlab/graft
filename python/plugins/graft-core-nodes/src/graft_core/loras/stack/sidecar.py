"""Trigger words of a LoRA file, read as the model info sidebar and the LoRA picker read them (crates/graft-registry
models/sidecar.rs): the user's `activation text` in `<stem>.json`, Civitai's trained words (`<stem>.civitai.info`,
else LoRA Manager's `<stem>.metadata.json` copy), then the safetensors header's `modelspec.trigger_phrase` and
`ss_output_name`. Missing or unreadable files count as empty."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

JSON_LIMIT = 8 << 20
HEADER_LIMIT = 100 << 20


def _sidecar(model: Path, suffix: str) -> Path:
    name = model.name if model.is_dir() else model.stem
    return model.with_name(f"{name}{suffix}")


def _object(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file() or path.stat().st_size > JSON_LIMIT:
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _metadata(path: Path) -> dict[str, Any]:
    if path.suffix.lower() != ".safetensors":
        return {}
    try:
        with path.open("rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            if size > HEADER_LIMIT:
                return {}
            header = json.loads(f.read(size))
    except (OSError, ValueError, struct.error):
        return {}
    meta = header.get("__metadata__") if isinstance(header, dict) else None
    return meta if isinstance(meta, dict) else {}


def _split(text: Any) -> list[str]:
    return [w.strip() for w in text.split(",") if w.strip()] if isinstance(text, str) else []


def trigger_words(model: Path) -> list[str]:
    """The trigger words to offer, without duplicates (case-insensitive): the user's, Civitai's, then the header's."""
    user = _object(_sidecar(model, ".json")) or {}
    version = _object(_sidecar(model, ".civitai.info"))
    if version is None:
        manager = _object(_sidecar(model, ".metadata.json")) or {}
        version = manager.get("civitai") if isinstance(manager.get("civitai"), dict) else {}
    meta = _metadata(model)
    words = _split(user.get("activation text"))
    trained = version.get("trainedWords")
    if isinstance(trained, list):
        words += [w for t in trained for w in _split(t)]
    words += _split(meta.get("modelspec.trigger_phrase"))
    name = meta.get("ss_output_name")
    if isinstance(name, str) and name.strip():
        words.append(name.strip())
    out: list[str] = []
    for w in words:
        if not any(o.lower() == w.lower() for o in out):
            out.append(w)
    return out
