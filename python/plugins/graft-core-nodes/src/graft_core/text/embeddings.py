"""Textual-inversion embeddings for the CLIP-L and CLIP-G text towers.

Files (the `embeddings` model folder): A1111 `.pt` (`string_to_param`), diffusers `.bin` (`{token: tensor}`) and
`.safetensors` (`emb_params`, or `clip_l` and `clip_g` for SDXL). Both pickle formats load with `weights_only`. The
vector count, width and tower come from the shapes: 768 wide = CLIP-L, 1280 wide = CLIP-G. T5 and decoder-LLM
encoders have no embeddings; the syntax is read only on the CLIP path.

In a prompt, `embedding:name` (extension optional, case-insensitive, also inside weights) tokenizes to one
placeholder id per vector (so 75-token chunking counts them); a forward hook on the tower's token embedding swaps
each placeholder for the stored vector. Nothing is hooked when a prompt has none.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import graft as g
import torch

from graft_core.conditioning.prompt import embedding_ref
from graft_core.loading.pickled import load_pickled

EXTENSIONS = (".safetensors", ".pt", ".bin")
WIDTHS = {768: "clip_l", 1280: "clip_g"}
TOWER_LABEL = {"clip_l": "CLIP-L", "clip_g": "CLIP-G"}
BASE = 1 << 20  # placeholder ids start here, far above the 49408-token vocabulary


@dataclass(frozen=True)
class Embedding:
    name: str
    vectors: dict[str, torch.Tensor]  # tower -> [n, width] float32 (a CLIP-L-only file has just clip_l)


def _files(folder: Path) -> list[Path]:
    """Every file below `folder`, sorted. Linked folders are followed, each target once, so a loop ends."""
    seen: set[str] = set()
    out: list[Path] = []
    for at, below, names in os.walk(folder, followlinks=True):
        real = os.path.realpath(at)
        if real in seen:
            below.clear()
            continue
        seen.add(real)
        out += [Path(at) / n for n in names]
    return sorted(out)


def find_embedding(name: str, roots: Iterable[Path] | None = None) -> Path:
    """The file for `name` (with or without extension, any case, optional sub-folder) under `<root>/embeddings`."""
    want = name.strip().lower().replace("\\", "/")
    stem = want.rsplit(".", 1)[0] if want.endswith(EXTENSIONS) else want
    for root in roots if roots is not None else g.model_folders():
        folder = root / "embeddings"
        for path in _files(folder):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            rel = path.relative_to(folder).with_suffix("").as_posix().lower()
            if rel == stem or path.stem.lower() == stem:
                return path
    raise g.UserError(f"embedding '{name}' was not found in the embeddings folder of any model folder")


def _tensors(blob: dict, path: Path) -> dict[str, torch.Tensor]:
    """The tower-named tensors of a loaded file, whichever of the three layouts it uses."""
    if "string_to_param" in blob:  # A1111
        blob = blob["string_to_param"]
    if "clip_l" in blob or "clip_g" in blob:
        found = {k: blob[k] for k in ("clip_l", "clip_g") if k in blob}
    elif "emb_params" in blob:
        found = {"emb_params": blob["emb_params"]}
    else:  # diffusers {token: tensor}
        found = {k: v for k, v in blob.items() if isinstance(v, torch.Tensor)}
    if not found:
        raise g.UserError(f"embedding file {path.name} holds no tensors")
    out: dict[str, torch.Tensor] = {}
    for key, tensor in found.items():
        t = tensor.detach().float().cpu()
        t = t.reshape(1, -1) if t.ndim == 1 else t
        if t.ndim != 2 or t.shape[-1] not in WIDTHS:
            raise g.UserError(f"embedding file {path.name}: tensor '{key}' has shape {tuple(t.shape)}; "
                              "a CLIP-L embedding is [n, 768] and a CLIP-G embedding [n, 1280]")
        out[WIDTHS[t.shape[-1]]] = t
    return out


def load_embedding(path: str | Path) -> Embedding:
    path = Path(path)
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        blob = load_file(str(path))
    else:
        blob = load_pickled(path)
        if not isinstance(blob, dict):
            raise g.UserError(f"embedding file {path.name} is not a dictionary of tensors")
    return Embedding(path.stem, _tensors(blob, path))


class EmbeddingTable:
    """The embeddings one prompt uses and their placeholder ids."""

    def __init__(self) -> None:
        self.rows: list[Embedding] = []  # one entry per placeholder id: the embedding, indexed below
        self.index: list[int] = []  # placeholder -> vector index in its embedding
        self._loaded: dict[str, Embedding] = {}

    def __bool__(self) -> bool:
        return bool(self.rows)

    def tokenize(self, word: str, tokenize) -> list[int]:
        """Ids of one prompt word: placeholders for an `embedding:name` reference (then the punctuation after it),
        else `tokenize(word)`."""
        ref = embedding_ref(word)
        if ref is None:
            return tokenize(word)
        name, tail = ref
        key = name.lower()
        if key not in self._loaded:
            self._loaded[key] = load_embedding(find_embedding(name))
        emb = self._loaded[key]
        count = max(v.shape[0] for v in emb.vectors.values())
        ids = []
        for k in range(count):
            ids.append(BASE + len(self.rows))
            self.rows.append(emb)
            self.index.append(k)
        return ids + (tokenize(tail) if tail else [])

    def _vectors(self, tower: str, width: int) -> torch.Tensor:
        out = torch.zeros(len(self.rows), width)
        for slot, (emb, k) in enumerate(zip(self.rows, self.index)):
            vec = emb.vectors.get(tower)
            if vec is None:
                have = " and ".join(TOWER_LABEL[t] for t in emb.vectors)
                raise g.UserError(f"embedding '{emb.name}' has {have} vectors only, but this prompt goes through the "
                                  f"{TOWER_LABEL[tower]} encoder ({width} wide)")
            out[slot] = vec[min(k, vec.shape[0] - 1)]
        return out

    @contextmanager
    def inject(self, tower, name: str):
        """Hook the token embedding of a CLIP text tower (`tower` = the transformer with `.embeddings`) so
        placeholder ids read this table's vectors for `name` ("clip_l" or "clip_g"). No-op for an empty table."""
        if not self.rows:
            yield
            return
        tok = tower.embeddings.token_embedding
        table = self._vectors(name, tok.embedding_dim)
        state: dict = {}

        def pre(_module, args):
            ids = args[0]
            mask = ids >= BASE
            state["mask"], state["slot"] = mask, (ids - BASE).clamp(min=0)
            return (ids.masked_fill(mask, 0), *args[1:])

        def post(_module, _args, out):
            mask = state["mask"]
            if not mask.any():
                return out
            out = out.clone()
            out[mask] = table.to(out.device, out.dtype)[state["slot"][mask]]
            return out

        handles = [tok.register_forward_pre_hook(pre), tok.register_forward_hook(post)]
        try:
            yield
        finally:
            for h in handles:
                h.remove()
