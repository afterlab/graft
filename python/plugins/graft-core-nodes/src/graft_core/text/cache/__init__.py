"""Text-encoder output cache (T6). Encoding a prompt is deterministic for a given encoder, recipe, token sequence and
patch set, so a repeated prompt (the same positive across seeds, the empty or negative prompt of every run) never needs
the encoder again.

- Tier 1: a RAM LRU by bytes (2 GB), shrunk when the host's available RAM is short (`store.ram_budget`).
- Tier 2: safetensors files in the user's data folder (`cache/te`, 5 GB, least recently used by access time first).

`cached_encode` is the decoder-LLM path (`text.api.encode_with`); `get` / `put` serve other encoders (FLUX) with a key
from `key.digest`. The check runs before the model manager is asked for the encoder, so an all-hit run loads nothing.
"""

from __future__ import annotations

from typing import Any, Callable

from graft_core.text.cache.key import digest, embeddings_digest, encode_key  # noqa: F401
from graft_core.text.cache.store import Cache, default_cache

__all__ = ["Cache", "cached_encode", "default_cache", "digest", "embeddings_digest", "encode_key", "get", "put"]


def get(key: str | None) -> Any | None:
    return None if key is None else default_cache().get(key)


def put(key: str | None, value: Any) -> None:
    if key is not None:
        default_cache().put(key, value)


def cached_encode(ctx: Any, clip: Any, recipe: Any, prompts: list[str], images: Any, videos: Any, compute: Callable[[], Any]) -> Any:
    """`compute()` (the encode through the model manager) unless the cache holds this exact encode."""
    try:
        key = encode_key(clip, recipe, prompts, images, videos)
    except Exception:  # a prompt the recipe cannot render: let the real encode raise its own error
        key = None
    hit = get(key)
    if hit is not None:
        ctx.log.info("text encoder output from the cache (%s): the encoder was not used", clip.descriptor.get("name", "text encoder"))
        return hit
    out = compute()
    put(key, out)
    return out
