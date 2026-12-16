"""LTX-2.5 text conditioning (seam SM8: the family owns its recipe; Gemma 4 12B is the T3 encoder `graft_core.text.encoders.gemma`).

As diffusers' `LTX2Pipeline._get_gemma_prompt_embeds` and `LTX2TextConnectors` (LTX-2.3 / 2.5 path): the stripped prompt after the
BOS token, left-padded to 1024 tokens (truncated past that); all 49 hidden states (the embedding output and the 48 block
outputs, the last after the final norm) stacked per token `(B, L, 3840, 49)`; per-token RMS norm over the hidden axis of every
layer, flattened to 188160, pads zeroed; one projection per modality from the text-encoder file
(`text_embedding_projection.{video,audio}_aggregate_embed`: 4096 for video, 2048 for audio) after scaling by sqrt(4096 / 3840) and
sqrt(2048 / 3840). The two 1-D connectors that turn these into the DiT's context live in the DiT file and run in the network
call (`dit.adapter`); the conditioning entry carries the projected video features as `cross_attn`, the audio features as
`extras["ltx_audio"]`, the token mask and the frame rate.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from graft_core.text.registry import register_recipe
from graft_core.text.spec import Recipe, RenderedPrompt, TapSpec

RECIPE_ID = "ltx2.gemma"
MAX_LENGTH = 1024
STATES = 49
BOS = "<bos>"
PROJ = "text_embedding_projection."
VIDEO_PROJ, AUDIO_PROJ = PROJ + "video_aggregate_embed", PROJ + "audio_aggregate_embed"
EPS = 1e-6


def _render(prompt: str, images: Any = None, videos: Any = None) -> RenderedPrompt:
    return RenderedPrompt(BOS + prompt.strip())


def ltx_recipe(max_length: int = MAX_LENGTH, states: int = STATES) -> Recipe:
    return Recipe(id=RECIPE_ID if max_length == MAX_LENGTH else f"{RECIPE_ID}.{max_length}", version=1, render=_render,
                  taps=TapSpec(layers=tuple(range(states)), combine="stack"), padding="left", max_length=max_length, post="keep_pads")


RECIPE = register_recipe(ltx_recipe())


class TextProjection(nn.Module):
    """The per-modality feature extractors of the text-encoder file."""

    def __init__(self, width: int, video: int, audio: int, bias: bool):
        super().__init__()
        self.video_aggregate_embed = nn.Linear(width, video, bias=bias)
        self.audio_aggregate_embed = nn.Linear(width, audio, bias=bias)


def projection_shapes(header: dict[str, Any]) -> tuple[int, int, int, bool] | None:
    """(input width, video width, audio width, bias) of the file's projection, or None when it has none."""
    v, a = header.get(VIDEO_PROJ + ".weight"), header.get(AUDIO_PROJ + ".weight")
    if v is None or a is None:
        return None
    return int(v.shape[1]), int(v.shape[0]), int(a.shape[0]), (VIDEO_PROJ + ".bias") in header


def load_projection(path: str | Path, dtype: torch.dtype = torch.bfloat16) -> TextProjection:
    from safetensors import safe_open

    from graft_core.loading.state_dict import read_header

    header, _ = read_header(path)
    shapes = projection_shapes(header)
    if shapes is None:
        raise ValueError(f"{Path(path).name} has no LTX text projection ({VIDEO_PROJ}): use the LTX-2.5 text encoder file")
    width, video, audio, bias = shapes
    with torch.device("meta"):
        module = TextProjection(width, video, audio, bias)
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in module.state_dict():
            state[key] = f.get_tensor(PROJ + key).to(dtype)
    module.load_state_dict(state, assign=True)
    return module.eval().requires_grad_(False)


def per_token_rms_norm(states: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """`(B, L, D, K)` normalised over D for every token and layer (diffusers `per_token_rms_norm`)."""
    variance = torch.mean(states**2, dim=2, keepdim=True)
    return states * torch.rsqrt(variance + eps)


@torch.inference_mode()
def project(module: TextProjection, stacked: torch.Tensor, mask: torch.Tensor, *, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """`stacked` `[B, K, L, D]` (the recipe's taps) and the token mask `[B, L]` -> (video `[B, L, 4096]`, audio `[B, L, 2048]`)."""
    w = module.video_aggregate_embed.weight
    x = stacked.to(device=device, dtype=torch.float32).permute(0, 2, 3, 1)  # [B, L, D, K]
    width = x.shape[2]
    x = per_token_rms_norm(x).flatten(2, 3)
    x = torch.where(mask.to(device).bool().unsqueeze(-1), x, torch.zeros_like(x)).to(w.dtype)
    video_dim = module.video_aggregate_embed.out_features
    audio_dim = module.audio_aggregate_embed.out_features
    video = module.video_aggregate_embed(x * math.sqrt(video_dim / width))
    audio = module.audio_aggregate_embed(x * math.sqrt(audio_dim / width))
    return video, audio
