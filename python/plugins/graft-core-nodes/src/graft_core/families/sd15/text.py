"""SD 1.x text encoding on the shared CLIP path (conditioning/sdxl_text.py: tokenizer, 75-token chunks, weights):
CLIP-L alone, hidden states at the chosen layer with the final layer norm applied (clip skip 1 = the last layer),
context [1, 77 * chunks, 768], no pooled output."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from graft import module_device

from graft_core.conditioning.sdxl_text import WEIGHTINGS, _ids, _PAD, _weigh, tokenize_prompt
from graft_core.loading.sdxl import text_tower
from graft_core.text.embeddings import EmbeddingTable


@dataclass
class Sd15Text:
    context: torch.Tensor  # [1, 77 * chunks, 768]
    chunks: int
    weights: list[list[float]]


@torch.inference_mode()
def _hidden(model, ids: torch.Tensor, last_layer: int) -> torch.Tensor:
    tower = text_tower(model)
    out = tower(input_ids=ids, output_hidden_states=True)
    layers = len(out.hidden_states) - 1
    if last_layer == -1 or -last_layer > layers:
        return out.last_hidden_state.float()
    return tower.final_layer_norm(out.hidden_states[last_layer]).float()


def encode_sd15(clip_l, text: str, *, last_layer: int = -1, weighting: str = "comfy", device=None) -> Sd15Text:
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}")
    if not -48 <= last_layer <= -1:
        raise ValueError("last_layer must be a negative layer index (-1 = last)")
    table = EmbeddingTable()
    chunks = tokenize_prompt(text, table)
    weighted = any(w != 1.0 for chunk in chunks for _, w in chunk)
    batch = chunks + ([[]] if weighted else [])  # the empty prompt rides along for comfy weighting
    device = device or module_device(clip_l)
    rows = [_ids(chunk, _PAD["clip_l"]) for chunk in batch]
    ids = torch.tensor([r[0] for r in rows], device=device)
    weights = torch.tensor([r[1] for r in rows], device=device)
    with table.inject(text_tower(clip_l), "clip_l"):
        hidden = _hidden(clip_l, ids, last_layer)
    if weighted:
        hidden = _weigh(hidden[:-1], weights[:-1], hidden[-1:] if weighting == "comfy" else None, weighting)
    z = hidden[: len(chunks)]
    return Sd15Text(context=z.reshape(1, -1, z.shape[-1]), chunks=len(chunks), weights=weights[: len(chunks)].tolist())
