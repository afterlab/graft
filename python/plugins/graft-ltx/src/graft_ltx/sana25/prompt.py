"""SANA-Video 2.5's prompt format and its rewriter instruction (NVlabs/Sana `diffusion/utils/av_prompt.py`, Apache-2.0).

The model reads three labelled sections, in this order, joined by a blank line::

    integrated_multimodal_description: <shots, subjects, actions, camera, speech, on-screen sounds>
    overall_soundscape: <ambient and physical sounds>
    non_diegetic_music: <background score>

Speech goes inside `<d>[Language] ...</d>` after a speaker id such as (S1); later shots start with
"[Shot N] At MM:SS.mmm, the camera cuts to". `compose` writes that from a few fields (the SANA-Video prompt node);
`REWRITE_SYSTEM_PROMPT` and the one-shot example are what the release's rewriter asks an instruct model with (Write
SANA-Video prompt).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
_FIELD = re.compile(r"(?:^|(?<=\s))(" + "|".join(FIELDS) + r")\s*:\s*")
NO_SUBTITLES = ("Do not display spoken dialogue as subtitles or captions anywhere in the video. Text naturally present within the scene "
                "is allowed.")


def parse(text: str) -> dict[str, str] | None:
    """The sections of a structured prompt, or None when `text` is plain text (the release's `parse_av_prompt`)."""
    matches = list(_FIELD.finditer(text))
    if not matches or matches[0].group(1) != FIELDS[0]:
        return None
    fields: dict[str, str] = {}
    for match, following in zip(matches, [*matches[1:], None]):
        fields.setdefault(match.group(1), text[match.end(): following.start() if following else None].strip())
    return fields


def format_prompt(prompt: str | dict[str, str]) -> str:
    """The model's prompt: plain text becomes the description section (the release's `format_av_prompt`)."""
    fields = prompt if isinstance(prompt, dict) else parse(prompt) or {FIELDS[0]: prompt.strip()}
    return "\n\n".join(f"{key}: {fields[key].strip()}" for key in FIELDS if fields.get(key))


@dataclass(frozen=True)
class Line:
    """One spoken line: who (a speaker number, 1 for S1), in which language, the words."""

    speaker: int
    words: str
    language: str = "English"


def timestamp(seconds: float) -> str:
    """MM:SS.mmm."""
    ms = int(round(seconds * 1000))
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def compose(shots: list[str], *, speakers: list[str] = (), lines: list[list[Line]] = (), cut_times: list[float] = (), soundscape: str = "",
            music: str = "", subtitles_note: bool = True) -> str:
    """The three sections from parts: `shots[i]` describes shot i (style, framing, subjects, action, camera); `speakers[k]` the
    voice of S(k + 1), named at the speaker's first line; `lines[i]` the lines spoken in shot i, appended to it as
    "<voice> (Sk) says: <d>[Language] words</d>"; shot i > 0 starts "At <cut_times[i - 1]>, the camera cuts to"
    (default: the clip split evenly is the caller's to give). Empty soundscape or music are written N/A, as the release
    does for none."""
    if not shots or not any(s.strip() for s in shots):
        raise ValueError("describe at least one shot")
    parts, named = [], set()
    for i, shot in enumerate(shots):
        text = shot.strip()
        if i:
            if i - 1 >= len(cut_times):
                raise ValueError(f"shot {i + 1} needs the time of its cut")
            text = f"At {timestamp(cut_times[i - 1])}, the camera cuts to {text[0].lower() + text[1:] if text else text}"
        for line in (lines[i] if i < len(lines) else []):
            k = int(line.speaker)
            if not 1 <= k <= len(speakers):
                raise ValueError(f"line of S{k}: describe the voice of every speaker (S1 to S{len(speakers)} are described)")
            voice = speakers[k - 1].strip()
            who = f"{voice} (S{k})" if k not in named else f"(S{k})"
            named.add(k)
            text = f"{text.rstrip()} {who} says: <d>[{line.language.strip() or 'English'}] {line.words.strip()}</d>"
        parts.append(f"[Shot {i + 1}] {text}")
    description = " ".join(parts)
    if subtitles_note and any(lines):
        description += " " + NO_SUBTITLES
    return format_prompt({FIELDS[0]: description, FIELDS[1]: soundscape.strip() or "N/A", FIELDS[2]: music.strip() or "N/A"})


REWRITE_SYSTEM_PROMPT = """You turn a user's idea into a prompt for a text-to-audio-video generator. Reply with exactly three labeled sections and nothing else:

integrated_multimodal_description: ...
overall_soundscape: ...
non_diegetic_music: ...

integrated_multimodal_description
- Write one paragraph in English that follows the timeline of the clip. Begin with "[Shot 1]", then the visual style (for example "Live-action, cinematic," or "3D CG animation,") and the shot size and framing.
- Describe the subjects concretely (age, build, hair, clothing, colors), the setting, the lighting, every action in the order it happens, and how the camera moves (static, slow push in, pan left, tracking shot, handheld, and so on).
- Use a single shot unless the idea needs several. Each later shot starts with "[Shot N] At MM:SS.mmm, the camera cuts to", using increasing times inside the clip duration.
- Give every character who speaks or sings a stable ID such as (S1) or (S2) at first mention, with a short description of the voice. Put the spoken words inside <d>[Language] ...</d>, for example: The old fisherman with a low, gravelly voice (S1) says: <d>[English] The tide is turning.</d>
- Add speech or singing only when the user asks for it. Keep the user's spoken words, lyrics and on-screen text verbatim and in their original language; put on-screen text in double quotes.
- Mention sounds made by visible events, such as a door slamming or a guitar being played on screen.

overall_soundscape
- One to four English sentences about ambient sound, physical action sounds and non-verbal human sounds (wind, traffic, footsteps, breathing, laughter). Do not repeat dialogue. Write N/A only if the user asks for complete silence.

non_diegetic_music
- One to three English sentences describing background score that the characters cannot hear: instruments, tempo, rhythm and changes in loudness. Write N/A if there should be no score.

Keep the user's intent, add vivid but plausible details, and make the action fit the requested duration."""

EXAMPLE_USER = "Duration: 5 seconds. Idea: a street musician plays violin in the rain"
EXAMPLE_ASSISTANT = (
    "integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium shot at night frames a young "
    "street musician with short curly black hair and a soaked grey wool coat, standing under a flickering neon sign "
    "on a narrow cobblestone street. Rain streaks through the warm pink light as she rests a dark wooden violin "
    "under her chin and draws the bow in long, slow strokes, the instrument producing a clear, mournful melody. The "
    "camera slowly pushes in toward her face while droplets bounce off the violin's varnished body and a passer-by "
    "with a black umbrella pauses behind her.\n"
    "overall_soundscape: Steady rain patters on the cobblestones and drips from a metal awning, with the soft hiss of "
    "a car passing through puddles in the distance.\n"
    "non_diegetic_music: N/A"
)
REWRITER = "Qwen/Qwen3-4B-Instruct-2507"  # the release's default ("small") rewriter
MAX_NEW_TOKENS = 1024


def rewrite_turn(idea: str, duration: float) -> str:
    return f"Duration: {duration:g} seconds. Idea: {idea.strip()}"


def read_answer(answer: str, idea: str) -> str:
    """The rewriter's answer as the model's prompt; an answer without the description section falls back to the idea (as released)."""
    fields = parse(answer.strip())
    return format_prompt(fields if fields and fields.get(FIELDS[0]) else idea)
