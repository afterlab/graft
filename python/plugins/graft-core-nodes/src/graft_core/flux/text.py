"""FLUX text conditioning: CLIP-L pooled (77 tokens) + the T5-XXL sequence padded to a fixed length.

T5 runs without an attention mask, so padding takes part in every token's encoding and the length is
fixed before encoding: 512 for dev and 256 for schnell (the reference implementation's lengths). Weight
markup (`(word:1.2)`, `[word]`, `BREAK`) is stripped from the text both encoders see here; applying
weights to the CLIP part is the conditioning node's job.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from graft_core.conditioning.prompt import parse_prompt, strip_embeddings
from graft_core.configs import CLIP_BOS, CLIP_EOS, clip_tokenizer, t5_tokenizer
from graft_core.loading.sdxl import build_clip_l
from graft_core.loading.state_dict import open_state_dict, select_prefix
from graft_core.loading.sdxl import text_tower
from graft_core.text.embeddings import EmbeddingTable

T5_LENGTHS = {"dev": 512, "schnell": 256}
CLIP_TOKENS = 77
CLIP_PREFIXES = ("text_encoders.clip_l.transformer.", "clip_l.transformer.", "cond_stage_model.transformer.")


@dataclass
class FluxText:
    t5: torch.Tensor  # [1, max_length, 4096], float32 on the CPU
    pooled: torch.Tensor  # [1, 768], float32 on the CPU
    max_length: int
    tokens: int  # T5 tokens before padding (incl. </s>)


def plain_text(prompt: str) -> str:
    """The prompt without weight markup or `BREAK` (escaped brackets stay literal)."""
    return " ".join(" ".join(s.text.split()) for s in parse_prompt(prompt) if not s.is_break and s.text.strip())


def load_clip_l(path: str | Path, *, device: str | torch.device, dtype: torch.dtype = torch.float16):
    """CLIP-L text model from a standalone file (Hugging Face names, optional export prefix)."""
    return build_clip_l(select_prefix(open_state_dict(path), CLIP_PREFIXES), device=device, dtype=dtype)


@torch.inference_mode()
def clip_pooled(clip_l, prompt: str) -> torch.Tensor:
    """CLIP-L pooled output (final-norm EOS feature) of BOS + up to 75 tokens + EOS, padded with EOS."""
    tok, table = clip_tokenizer(), EmbeddingTable()
    plain = lambda w: tok(w, add_special_tokens=False)["input_ids"]  # noqa: E731
    ids = [i for word in plain_text(prompt).split(" ") if word for i in table.tokenize(word, plain)][: CLIP_TOKENS - 2]
    ids = [CLIP_BOS, *ids, CLIP_EOS]
    ids += [CLIP_EOS] * (CLIP_TOKENS - len(ids))
    param = next(clip_l.parameters())
    with table.inject(text_tower(clip_l), "clip_l"):
        out = clip_l(input_ids=torch.tensor([ids], device=param.device))
    return out.pooler_output.float().cpu()


def t5_ids(prompt: str, max_length: int) -> tuple[torch.Tensor, int]:
    """T5 ids padded (or truncated) to `max_length`, with `</s>`; also the unpadded length."""
    tok = t5_tokenizer()
    text = strip_embeddings(plain_text(prompt))  # T5 has no embeddings
    used = min(len(tok(text)["input_ids"]), max_length)
    ids = tok(text, padding="max_length", max_length=max_length, truncation=True)["input_ids"]
    return torch.tensor([ids]), used


@torch.inference_mode()
def t5_hidden(t5, prompt: str, max_length: int) -> tuple[torch.Tensor, int]:
    """T5 encoder last hidden state for the padded prompt (no attention mask), float32 on the CPU."""
    ids, used = t5_ids(prompt, max_length)
    device = next(p for p in t5.parameters() if not p.is_meta).device
    out = t5(input_ids=ids.to(device)).last_hidden_state
    return out.float().cpu(), used


def encode_flux(clip_l, t5, prompt: str, *, max_length: int) -> FluxText:
    hidden, used = t5_hidden(t5, prompt, max_length)
    return FluxText(hidden, clip_pooled(clip_l, prompt), max_length, used)
