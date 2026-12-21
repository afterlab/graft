"""The MiniMax Music 3 input contract: prompt template, token ids, sampling rules and the chunk geometry.

The prompt template and its token ids are part of the checkpoint contract (even whitespace changes alter the song), so
the caption clean-up, the lyrics normalisation, the ids and the reference sampling recipe are ported as they are from
diffusers `modular_pipelines/minimax_music3` (Apache-2.0; configs/minimax_music3/SOURCE.md).
"""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F

from graft_core.toolkit.sampling import cfg_mix

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
CAPTION_START, CAPTION_END = "<|caption_start|>", "<|caption_end|>"
LYRICS_START, LYRICS_END = "<|lyrics_start|>", "<|lyrics_end|>"
AUDIO_START = "<|audio_start|>"

AUDIO_END = 151670  # ends the song
AUDIO_CFG = 151654  # replaces the prompt in the unconditional row
CODE_OFFSET = 151675  # id of semantic code 0; every id below it is text
SEMANTIC_CODES = 16384
FULL_VOCAB = 200000  # the released language model's vocabulary; sampling draws over it so seeds match the reference
MAX_PROMPT_TOKENS = 5000
MAX_FRAMES = 9000

FRAME_RATE = 25.0  # language-model frames per second (24 kHz / 960)
SAMPLE_RATE = 44100  # the Flow-VAE decoder's rate (its config; the model card's 32 kHz is not what the files produce)
HOP = 512  # waveform samples per latent frame
LATENT_CHANNELS = 128  # two folded 64-channel streams, left then right
LATENT_RATE = SAMPLE_RATE / HOP

AR_CFG = 1.5  # reference recipe: guidance of the semantic and residual codes
AR_TOP_K = 50
FLOW_CFG = 1.7
FLOW_STEPS = 30

CHUNK_FRAMES, CHUNK_HOP = 200, 100  # flow-matching windows over the frames
OVERLAP_LATENT = 172  # latent frames of a window blended toward the previous window's carry
CROP_LEFT, CROP_RIGHT = 86, 344 - 86  # latent frames dropped when stitching neighbouring windows

_SPECIAL_TAG_RE = re.compile(r"<\|([^|]*)\|>")
_LEADING_TAGS_RE = re.compile(r"^[ \t]*((?:\[[^\]]+\][ \t]*)+)")


def clean_caption(caption: str) -> str:
    """The checkpoint's caption clean-up: special tags written out, markdown headings, bullets and emphasis removed."""

    def _rewrite_special_tag(match: re.Match) -> str:
        inner = match.group(1).strip()
        parts = inner.split(None, 1)
        return f"{parts[0]} is {parts[1]}" if len(parts) == 2 else inner

    text = _SPECIAL_TAG_RE.sub(_rewrite_special_tag, caption)
    lines_out = []
    for line in text.splitlines():
        line = re.sub(r"^\s{0,3}#{1,6}\s+", "", line)
        line = re.sub(r"^\s*[*+-]\s+", "", line)
        line = re.sub(r"^\s*\*\s+", "", line)
        while "**" in line:
            updated = re.sub(r"\*\*([^*]+)\*\*", r"\1", line)
            if updated == line:
                break
            line = updated
        line = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", line)
        lines_out.append(line.rstrip())
    text = "\n".join(lines_out)
    text = re.sub(r"^\s*[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)
    text = text.replace("\N{BULLET} ", "").replace("    ", "")
    return re.sub(r"\n{2,}", "\n", text)


def normalize_lyrics(lyrics: str) -> str:
    """Section tags at the start of a line are kept alone on their line (text after them is dropped), lower-cased."""
    output = []
    for line in lyrics.split("\n"):
        match = _LEADING_TAGS_RE.match(line)
        output.append(match.group(1).strip() if match else line)
    text = "\n".join(output)
    text = text.replace("] ", "]\n")
    text = text.replace(" [", "\n[")
    text = text.replace(" ^ ", "\n")
    text = re.sub(r"\[([^\]]+)\]", lambda match: f"[{match.group(1).lower()}]", text)
    return f"[start]\n{text}"


def prompt_text(caption: str, lyrics: str) -> str:
    return (f"{IM_START}{CAPTION_START}{clean_caption(caption)}{CAPTION_END}"
            f"{LYRICS_START}{normalize_lyrics(lyrics)}{LYRICS_END}{IM_END}{AUDIO_START}")


def prompt_pair(ids: list[int]) -> torch.Tensor:
    """`[2, S]`: the prompt and its unconditional row (all but the first and the last two ids replaced by audio_cfg)."""
    cond = torch.tensor([ids], dtype=torch.long)
    uncond = cond.clone()
    uncond[:, 1:-2] = AUDIO_CFG
    return torch.cat((cond, uncond), dim=0)


def latent_length(frames: int) -> int:
    """Latent frames of `frames` language-model frames (the condition encoder's nearest resampling)."""
    return max(1, int(frames * SAMPLE_RATE / 24000 * 960 / HOP))


def chunk_starts(frames: int) -> list[int]:
    return [0] if frames <= CHUNK_FRAMES else list(range(0, frames - CHUNK_HOP, CHUNK_HOP))


def sample_top_k(logits: torch.Tensor, top_k: int, generator: torch.Generator | None) -> torch.Tensor:
    """One id per row from the top-k of `logits` (float32 maths; drawn on the generator's device, so a CPU generator gives
    the same ids on any device)."""
    values = torch.nan_to_num(logits.float(), nan=-1e9, posinf=1e9, neginf=-1e9)
    k = min(int(top_k), values.shape[-1])
    threshold = torch.topk(values, k, dim=-1).values[..., -1, None]
    values = values.masked_fill(values < threshold, -float("inf"))
    probs = torch.nan_to_num(F.softmax(values, dim=-1), nan=0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    device = generator.device if generator is not None else probs.device
    return torch.multinomial(probs.to(device), 1, generator=generator).squeeze(-1).to(probs.device)


_ALLOWED: dict[tuple[str, int], torch.Tensor] = {}


def _blocked(device: torch.device, codes: int) -> torch.Tensor:
    key = (str(device), codes)
    if key not in _ALLOWED:
        mask = torch.ones(FULL_VOCAB, dtype=torch.bool, device=device)
        mask[CODE_OFFSET:CODE_OFFSET + codes] = False
        mask[AUDIO_END] = False
        _ALLOWED[key] = mask
    return _ALLOWED[key]


def guided_semantic(pruned: torch.Tensor, cfg: float, top_k: int) -> torch.Tensor:
    """`[1, FULL_VOCAB]` guided logits from the pruned head's `[2, 1 + codes]` logits (row 0 conditional; column 0 =
    audio_end, column 1 + c = code c), laid out over the released vocabulary as the reference computes them: only
    audio_end and the codes finite, restricted to the conditional row's top-k."""
    codes = pruned.shape[1] - 1
    full = torch.full((2, FULL_VOCAB), -float("inf"), dtype=torch.float32, device=pruned.device)
    full[:, AUDIO_END] = pruned[:, 0].float()
    full[:, CODE_OFFSET:CODE_OFFSET + codes] = pruned[:, 1:].float()
    blocked = _blocked(pruned.device, codes)
    cond, uncond = full[0:1], full[1:2]
    guided = cfg_mix(cond, uncond, cfg)
    threshold = torch.topk(cond, int(top_k), dim=-1).values[..., -1, None]
    guided = guided.masked_fill(cond < threshold, -float("inf"))
    return guided.masked_fill(blocked.unsqueeze(0), -float("inf"))
