"""YuE2 prompt protocol: token ids, the instruction text per `cot` mode, prompt prefixes and sampling defaults.

From multimodal-art-projection/YuE `src/yue2/protocol.py` (Apache-2.0; configs/yue2/SOURCE.md). The ids are the
checkpoint's: text and ABC use the ordinary BPE ids below `EOD`, the semantic codec its own 32,768 ids from
`CODEC_OFFSET`, and one codec token is one acoustic latent frame (25 per second).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

EOD = 151643
ABC_START, ABC_END = 151847, 151848
MUSIC_START, MUSIC_END = 151851, 151852
CODEC_OFFSET, CODEC_SIZE = 151853, 32768
CONTEXT = 24576
FRAMES_PER_SECOND = 25  # 48 kHz / 1920 samples per latent frame
INSTRUCTIONS = {
    "off": "Generate music with codec tokens from the given conditions.",
    "melody": "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.",
    "full": "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.",
}
COT_MODES = tuple(INSTRUCTIONS)


@dataclass(frozen=True)
class Sampling:
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 100
    repetition_penalty: float = 1.2
    penalty_window: int = 50
    min_tokens: int = 200
    max_tokens: int = 9000

    def checked(self) -> Sampling:
        """The same settings with min_tokens clamped to max_tokens; raises ValueError for values the model cannot take."""
        if not all(math.isfinite(x) for x in (self.temperature, self.top_p, self.repetition_penalty)):
            raise ValueError("sampling numbers must be finite")
        if not 0 <= self.temperature <= 5 or not 0 < self.top_p <= 1 or self.top_k < 1:
            raise ValueError("temperature must be 0-5, top_p above 0 and at most 1, top_k at least 1")
        if self.repetition_penalty <= 0 or not 1 <= self.penalty_window <= 100 or self.max_tokens < 1:
            raise ValueError("repetition penalty must be above 0, its window 1-100 and max tokens at least 1")
        return replace(self, min_tokens=max(0, min(self.min_tokens, self.max_tokens)))


# yue2_generation_config.json ("yue2-native-v1"): the ABC planner and the semantic stage.
ABC_SAMPLING = Sampling(0.7, 0.9, 30, 1.005, 100, 32, 4096)
SEMANTIC_SAMPLING = Sampling()
ODE_STEPS = 32


def default_guidance(cot: str) -> float:
    return 1.01 if cot == "off" else 1.0


def prompt_text(style: str, lyrics: str, cot: str) -> str:
    return f"{INSTRUCTIONS[cot]}\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n"


def _checked_abc(abc_ids: list[int]) -> list[int]:
    ids = [int(t) for t in abc_ids]
    if any(not 0 <= t < EOD for t in ids):
        raise ValueError("ABC ids must stay inside the ordinary text vocabulary")
    return ids


def token_prefix(tokenizer, style: str, lyrics: str, cot: str, abc_ids: list[int] | None = None) -> list[int]:
    """The prompt of the semantic stage (or of the ABC planner when `abc_ids` is None and cot is not off)."""
    base = [EOD] + tokenizer.encode(prompt_text(style, lyrics, cot))
    if cot == "off":
        return base + [ABC_START, ABC_END, MUSIC_START]
    if abc_ids is None:
        return base + [ABC_START]
    return base + [ABC_START] + _checked_abc(abc_ids) + [ABC_END, MUSIC_START]


def negative_prefix(tokenizer, cot: str, abc_ids: list[int]) -> list[int]:
    """The classifier-free-guidance branch: the instruction alone (and the same ABC ids), no tags and no lyrics."""
    base = [EOD] + tokenizer.encode(INSTRUCTIONS[cot])
    if cot == "off":
        return base + [MUSIC_START]
    return base + [ABC_START] + _checked_abc(abc_ids) + [ABC_END, MUSIC_START]


def chunk_ranges(frames: int, prefix_tokens: int, context: int = CONTEXT) -> list[tuple[int, int]]:
    """The acoustic stage's chunks: each sees the prompt, its codec tokens and as many latent frames."""
    size = min((context - prefix_tokens - 3) // 2, CONTEXT)
    if frames < 1 or size < 1:
        raise ValueError("no codec tokens, or a prompt that leaves no acoustic context")
    return [(a, min(a + size, frames)) for a in range(0, frames, size)]
