"""What kind of text encoder a file is, for the message a loader gives when it got another family's file.

`encoder_kind(path)` reads the header only (safetensors or GGUF) and names every encoder a Graft node loads: CLIP, T5, umT5,
byT5, T5Gemma, Gemma, Mistral, the Qwen language models and MiniMax Music 3's. `refuse(name, path, needs)` is the error
that says both what the file is and what the node needs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import graft as g

_CLIP = "text_model.encoder.layers."
_CLIP_EMBEDDING = "text_model.embeddings.token_embedding.weight"
_T5 = "encoder.block.0.layer.0.SelfAttention.q.weight"
_MINIMAX = "model.audio_decoder.projection.weight"
_CLIP_WIDTHS = {768: ("clip_l", "CLIP-L"), 1280: ("clip_g", "CLIP-G")}


@dataclass(frozen=True)
class EncoderKind:
    """The text encoder a file holds."""

    id: str  # the registry's sub-type where it has one: clip_l, t5xxl, umt5_xxl, qwen3vl_8b
    title: str  # "Qwen3-VL-8B"


def subtype_label(subtype: str) -> str:
    """`qwen3vl_8b` -> `Qwen3-VL-8B`, `qwen3_06b` -> `Qwen3-0.6B`."""
    from graft_core.text.registry import FAMILIES, family_of_subtype

    fam = family_of_subtype(subtype)
    if fam is None:
        return subtype
    size = subtype[len(FAMILIES[fam].short) + 1:].split("_")[0]
    size = ("0." + size[1:] if size.startswith("0") and "." not in size else size).upper()
    return f"{FAMILIES[fam].title}-{size}"


def _first(shape: Any, axis: int) -> int:
    dims = tuple(getattr(shape, "shape", None) or ())
    return int(dims[axis]) if len(dims) > axis else 0


def kind_of(header: dict[str, Any], meta: dict[str, Any] | None = None) -> EncoderKind | None:
    """The encoder a header describes; None when no text encoder loader reads such a file."""
    from graft_core.text import encoders, registry

    if any(_CLIP in k for k in header):
        embedding = next((v for k, v in header.items() if k.endswith(_CLIP_EMBEDDING)), None)
        return EncoderKind(*_CLIP_WIDTHS.get(_first(embedding, 1), ("clip", "CLIP")))
    if _MINIMAX in header:
        return EncoderKind("minimax_music3", "MiniMax Music 3")
    try:
        info = encoders.detect(header, meta)
        return EncoderKind(info.subtype, info.title)
    except (ValueError, KeyError, IndexError, TypeError):
        pass
    query = next((v for k, v in header.items() if k.endswith(_T5)), None)
    if query is not None:
        return EncoderKind("t5xxl", "T5-XXL") if _first(query, 0) == 4096 else EncoderKind("t5", "T5")
    try:
        info = registry.detect(header, meta)
        return EncoderKind(info.subtype, subtype_label(info.subtype))
    except (ValueError, KeyError, IndexError, TypeError, StopIteration):
        return None


def encoder_kind(path: str | Path) -> EncoderKind | None:
    """`kind_of` the file at `path`; None for a file that is no text encoder or cannot be read."""
    from graft_core.text.gguf import read_header

    try:
        return kind_of(*read_header(path))
    except Exception:  # noqa: BLE001 - a file that cannot be read has no kind; its loader says what is wrong with it
        return None


def refuse(name: str, path: str | Path, needs: str, kind: EncoderKind | None = None) -> g.UserError:
    """The error for a file of the wrong kind: "clip_l.safetensors is a CLIP-L text encoder; Z-Image needs ..."."""
    kind = kind or encoder_kind(path)
    what = f"is a {kind.title} text encoder" if kind else "is not a text encoder Graft knows"
    return g.UserError(f"{name} {what}; {needs}")


def family_title(arch: str) -> str:
    from graft_core.family.registry import find_family

    spec = find_family(arch)
    return spec.title if spec else arch
