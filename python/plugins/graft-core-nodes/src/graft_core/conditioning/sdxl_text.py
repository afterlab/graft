"""SDXL text encoding: both CLIP encoders, clip skip, chunking, weighting, pooled output.

Rules: each chunk is BOS + 75 tokens + EOS = 77 positions, CLIP-L pads with the end token (49407) and
CLIP-G with token 0. Hidden states are taken at `last_layer` (-1 = last layer, -2 = penultimate, the
SDXL default) *without* the final layer norm; a `last_layer` deeper than the encoder has layers uses
the normed final output. Chunks are encoded separately and concatenated on the token axis; CLIP-L
(768) and CLIP-G (1280) features are concatenated to 2048. Pooled = CLIP-G's projected final-layer EOS
feature of the first chunk. Weighting `comfy`: z = z_empty + (z - z_empty) * w per token, with z_empty
the encoding of an empty prompt; `a1111`: z * w, then rescaled to the unweighted mean.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from graft import module_device

from graft_core.conditioning.prompt import CHUNK_TOKENS, pack_chunks, parse_prompt
from graft_core.configs import CLIP_BOS, CLIP_EOS, clip_tokenizer
from graft_core.loading.sdxl import text_tower
from graft_core.text.embeddings import EmbeddingTable

WEIGHTINGS = ("comfy", "a1111")
_PAD = {"clip_l": CLIP_EOS, "clip_g": 0}


@dataclass
class SdxlText:
    context: torch.Tensor  # [1, 77 * chunks, 2048]
    pooled: torch.Tensor  # [1, 1280]
    chunks: int
    weights: list[list[float]]


def tokenize_prompt(text: str, table: EmbeddingTable | None = None) -> list[list[tuple[int, float]]]:
    """Chunks of (id, weight). `embedding:name` words become placeholder ids collected in `table` (with `table` None
    the prompt must not use any, so there are no placeholders to resolve)."""
    tok = clip_tokenizer()
    table = table if table is not None else EmbeddingTable()
    return pack_chunks(parse_prompt(text), lambda word: table.tokenize(word, lambda w: tok(w, add_special_tokens=False)["input_ids"]))


def _ids(chunk: list[tuple[int, float]], pad: int) -> tuple[list[int], list[float]]:
    ids = [CLIP_BOS] + [t for t, _ in chunk] + [CLIP_EOS]
    weights = [1.0] + [w for _, w in chunk] + [1.0]
    fill = CHUNK_TOKENS + 2 - len(ids)
    return ids + [pad] * fill, weights + [1.0] * fill


@torch.inference_mode()
def _run(model, ids: torch.Tensor, last_layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Hidden states at `last_layer` and the normed final output of a CLIP text tower."""
    out = text_tower(model)(input_ids=ids, output_hidden_states=True)
    layers = len(out.hidden_states) - 1
    hidden = out.last_hidden_state if -last_layer > layers else out.hidden_states[last_layer]
    return hidden.float(), out.last_hidden_state


def _weigh(z: torch.Tensor, weights: torch.Tensor, empty: torch.Tensor | None, mode: str) -> torch.Tensor:
    w = weights[..., None]
    if mode == "comfy":
        return empty + (z - empty) * w
    mean = z.mean()
    z = z * w
    return z * (mean / z.mean())


def encode_sdxl(clip_l, clip_g, text: str, *, last_layer: int = -2, weighting: str = "comfy", device=None) -> SdxlText:
    """Both encoders on `device` (default: where the encoders run)."""
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}")
    if not -48 <= last_layer <= -1:
        raise ValueError("last_layer must be a negative layer index (-1 = last)")
    table = EmbeddingTable()
    chunks = tokenize_prompt(text, table)
    weighted = any(w != 1.0 for chunk in chunks for _, w in chunk)
    batch = chunks + ([[]] if weighted else [])  # the empty prompt rides along for comfy weighting
    feats = []
    weights = None
    pooled = None
    for name, model in (("clip_l", clip_l), ("clip_g", clip_g)):
        device = device or module_device(model)
        rows = [_ids(chunk, _PAD[name]) for chunk in batch]
        ids = torch.tensor([r[0] for r in rows], device=device)
        weights = torch.tensor([r[1] for r in rows], device=device)
        with table.inject(text_tower(model), name):
            hidden, final = _run(model, ids, last_layer)
        if weighted:
            empty = hidden[-1:] if weighting == "comfy" else None
            hidden = _weigh(hidden[:-1], weights[:-1], empty, weighting)
        feats.append(hidden[: len(chunks)])
        if name == "clip_g":
            eos = (ids[:1] == CLIP_EOS).int().argmax(dim=-1)
            pooled = model.text_projection(final[:1][torch.arange(1, device=device), eos]).float()
    context = torch.cat(feats, dim=-1).reshape(1, -1, feats[0].shape[-1] + feats[1].shape[-1])
    return SdxlText(context=context, pooled=pooled, chunks=len(chunks), weights=weights[: len(chunks)].tolist())
