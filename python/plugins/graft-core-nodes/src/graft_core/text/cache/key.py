"""Cache keys: a SHA-256 over everything that decides an encode's output (docs: text-encoder cache)."""

from __future__ import annotations

import hashlib
import json
from functools import cache
from pathlib import Path
from typing import Any

KEY_VERSION = 1


@cache
def _transformers_version() -> str:
    try:
        from importlib.metadata import version

        return version("transformers")
    except Exception:
        return "unknown"


def _feed(h: Any, obj: Any) -> None:
    """Hash `obj` structurally: tensors, arrays and pictures by content, containers recursively, the rest by JSON / repr."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        h.update(json.dumps(obj).encode())
    elif isinstance(obj, (bytes, bytearray)):
        h.update(b"b" + bytes(obj))
    elif isinstance(obj, (list, tuple)):
        h.update(b"[")
        for item in obj:
            _feed(h, item)
        h.update(b"]")
    elif isinstance(obj, dict):
        h.update(b"{")
        for k in sorted(obj, key=str):
            h.update(str(k).encode())
            _feed(h, obj[k])
        h.update(b"}")
    elif hasattr(obj, "tobytes") and hasattr(obj, "size") and hasattr(obj, "mode"):  # a PIL picture
        h.update(f"img:{obj.mode}:{obj.size}".encode() + obj.tobytes())
    elif hasattr(obj, "detach") and hasattr(obj, "dtype"):  # a torch tensor
        t = obj.detach().cpu().contiguous()
        h.update(f"t:{t.dtype}:{tuple(t.shape)}".encode() + t.view(-1).view(__import__("torch").uint8).numpy().tobytes())
    elif hasattr(obj, "tobytes") and hasattr(obj, "dtype"):  # a numpy array
        h.update(f"a:{obj.dtype}:{obj.shape}".encode() + obj.tobytes())
    elif hasattr(obj, "__dataclass_fields__"):
        h.update(repr(obj).encode())
    else:
        h.update(repr(obj).encode())


def digest(*parts: Any) -> str:
    h = hashlib.sha256()
    h.update(f"graft-te-cache-v{KEY_VERSION}".encode())
    for part in parts:
        _feed(h, part)
        h.update(b"|")
    return h.hexdigest()


@cache
def _file_digest(path: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def embeddings_digest(text: str) -> str:
    """Content hashes of the textual-inversion embeddings a prompt names (`embedding:name`), sorted; empty when none.
    A missing file is keyed by its name (the encode itself reports it)."""
    from graft_core.conditioning.prompt import embedding_ref
    from graft_core.text.embeddings import find_embedding

    import re

    names = sorted({re.sub(r":[-+]?[\d.]+$", "", ref[0]) for word in text.replace("(", " ").replace(")", " ").split()
                    if (ref := embedding_ref(word)) is not None})
    out = []
    for name in names:
        try:
            path = Path(find_embedding(name))
            st = path.stat()
            out.append(f"{name}={_file_digest(str(path), st.st_size, st.st_mtime_ns)}")
        except Exception:
            out.append(f"{name}=missing")
    return ",".join(out)


def encode_key(clip: Any, recipe: Any, prompts: list[str], images: Any = None, videos: Any = None) -> str:
    """The key of one `encode_with` call: encoder identity (content hash, layers, storage, quantisation, LoRA patched
    key), recipe id, version and tap spec, the rendered text of every prompt (the token ids follow from it and the
    encoder's tokenizer), picture and video content, embedding hashes and the transformers version."""
    from graft_core.text.run import plain_text

    d = clip.descriptor
    if isinstance(prompts, str):
        prompts = [prompts]
    encoder = [d.get("identity"), d.get("layers"), d.get("storage"), d.get("quant"), d.get("subtype"), d.get("slot"),
               d.get("patched_key", clip.key)]
    pics = images if images is not None else [None] * len(prompts)
    clips = videos if videos is not None else [None] * len(prompts)
    rendered = []
    for i, p in enumerate(prompts):
        one_pics = pics[i] if isinstance(pics[i], (list, tuple)) or pics[i] is None else [pics[i]]
        one_clips = clips[i] if isinstance(clips[i], (list, tuple)) or clips[i] is None else [clips[i]]
        r = recipe.render(plain_text(p), one_pics or None, one_clips or None)
        rendered.append([r.text, r.extras, list(r.images), list(r.videos), embeddings_digest(p)])
    recipe_part = [recipe.id, recipe.version, recipe.taps, recipe.padding, recipe.positions, recipe.post, recipe.drop_prefix,
                   recipe.max_length, sorted(recipe.outputs), recipe.batch_policy]
    return digest(encoder, recipe_part, rendered, _transformers_version())
