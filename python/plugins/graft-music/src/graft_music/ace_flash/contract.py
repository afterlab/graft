"""ACE Music V1 Flash prompt format, plan parsing, DiT text conditions, sampling defaults and ABC helpers.

Ported from ACE-Music/ACE-Music-V1-Flash (Apache-2.0): `acemusic/lm/contract.py`, `acemusic/lm/conditions.py`, `acemusic/lm/stages.py`
(given-field forcing, the completed-bar ABC rule), `acemusic/options.py` (sampling defaults and ranges, score metas).
The language detection of the DiT language line (py3langid) is not ported: a plan without a language falls back to the
node's language input.
"""

from __future__ import annotations

import math
import re
from typing import Any

SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
MUSIC_TOKEN_RATE_HZ = 25
MUSIC_TOKEN_VOCAB = 32_768
MIN_AUTOMATIC_DURATION_SECONDS = 30
MAX_DURATION_SECONDS = 600
COT_RETRY_SEED_STRIDE = 1_000_003
PLAN_FIELDS = ("bpm", "caption", "duration", "keyscale", "language", "timesignature")
STAGE_LIMITS = {"plan": 1024, "abc": 8192}
FLAT = "\N{MUSIC FLAT SIGN}"

SAMPLING_DEFAULTS = {
    "plan": {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "penalty": 1.0, "window": 0},
    "abc": {"temperature": 0.7, "top_k": 30, "top_p": 0.9, "penalty": 1.005, "window": 100},
    "music": {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2, "window": 50},
}

MUSIC_TOKEN_TASK_INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
CAPTION_PROMPT = "# Instruction\n{}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n"
LYRIC_PROMPT = "# Languages\n{}\n\n# Lyric\n{}<|endoftext|>\n"

# Byte-order mark, zero-width and bidirectional marks stripped from lyric lines.
_MARKS = "".join(map(chr, (0xFEFF, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x061C, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
                            0x2066, 0x2067, 0x2068, 0x2069)))
_BOM = chr(0xFEFF)


def usable_caption(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and text.casefold() not in {"n/a", "none", "null"} else None


def _strip_line_marks(line: str) -> str:
    return line.strip().strip(_MARKS).strip()


def is_instrumental_lyric(value: Any) -> bool:
    text = str(value or "")
    if not _strip_line_marks(text):
        return True
    for line in text.splitlines():
        stripped = _strip_line_marks(line)
        if not stripped or re.fullmatch(r"\[\s*\*\s*\]", stripped):
            continue
        if re.fullmatch(r"(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+", stripped):
            continue
        return False
    return True


def prepare_user_prompt(caption: str, lyrics: str) -> str:
    caption = caption.lstrip(_BOM).strip()
    if not caption:
        raise ValueError("the caption cannot be empty")
    text = lyrics.lstrip(_BOM).replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.strip() for line in text.splitlines())
    if is_instrumental_lyric(text):
        text = "[Instrumental]"
    return f"# Caption\n{caption}\n\n# Lyric\n{text}\n"[:4096]


def build_chat_prompt(user_prompt: str, *, system_prompt: str = SYSTEM_PROMPT) -> str:
    """The trained prompt: the system message stripped of trailing whitespace, no completed empty think block."""
    return (f"<|im_start|>system\n{system_prompt.rstrip()}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n")


def chat_for(caption: str, lyrics: str, abc: bool) -> tuple[str, str]:
    """(user prompt, chat prompt) of one request; `abc` says whether the model plans a score."""
    user = prepare_user_prompt(caption, lyrics)
    return user, build_chat_prompt(user + f"\n\n# Reference\nnone\nuse_abc: {str(bool(abc)).lower()}")


def extract_cot(text: str) -> tuple[str, bool]:
    marker = "</think>"
    if marker in text:
        return text.split(marker, 1)[0] + marker, True
    return text, False


def parse_cot_metadata(cot_text: str) -> dict[str, Any]:
    import yaml

    body = cot_text.replace("<think>", "").replace("</think>", "").strip()
    try:
        parsed = yaml.safe_load(body)
    except Exception as error:  # noqa: BLE001 - any YAML error is a bad plan
        raise ValueError(f"the plan is not valid YAML: {error}") from error
    if not isinstance(parsed, dict):
        raise TypeError(f"the plan must be a YAML mapping, got {type(parsed).__name__}")
    out: dict[str, Any] = {}
    for key in ("caption", "bpm", "keyscale", "timesignature", "duration", "language"):
        value = parsed.get(key)
        if key == "caption":
            value = usable_caption(value)
        if value in (None, "", "N/A"):
            continue
        out[key] = str(value) if key == "timesignature" else value
    return out


def code_budget(duration_seconds: float) -> int:
    """Exact music-token ceiling of a duration (25 per second)."""
    if not math.isfinite(duration_seconds) or not 0 < duration_seconds <= MAX_DURATION_SECONDS:
        raise ValueError(f"duration must be finite and in (0, {MAX_DURATION_SECONDS}] seconds")
    budget = math.floor(duration_seconds * MUSIC_TOKEN_RATE_HZ)
    if budget < 2:
        raise ValueError("the duration must allow at least two music tokens")
    return budget


def plan_duration(meta: dict[str, Any]) -> float:
    value = meta.get("duration")
    if isinstance(value, bool):
        raise TypeError("the plan duration must be a number")
    try:
        duration = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("the plan duration must be a number") from error
    if not math.isfinite(duration):
        raise ValueError("the plan duration must be finite")
    return duration


def automatic_duration(meta: dict[str, Any]) -> float:
    """The planned length clamped to 30..600 s (the floor applies when the model chose the length itself)."""
    return max(MIN_AUTOMATIC_DURATION_SECONDS, min(plan_duration(meta), MAX_DURATION_SECONDS))


def replace_cot_field(cot_text: str, key: str, value: str) -> str:
    """Change one YAML value of the plan (or add the field), keeping everything else byte for byte."""
    import yaml

    start = cot_text.index("<think>") + len("<think>")
    end = cot_text.index("</think>", start)
    node = yaml.compose(cot_text[start:end])
    if not isinstance(node, yaml.MappingNode):
        raise TypeError("the plan must be a YAML mapping")
    matches = [v for k, v in node.value if k.value == key]
    if len(matches) > 1:
        raise ValueError(f"the plan has duplicate {key} fields")
    if matches:
        f = matches[0]
        return cot_text[: start + f.start_mark.index] + value + cot_text[start + f.end_mark.index:]
    return cot_text[:end].rstrip() + f"\n{key}: {value}\n" + cot_text[end:]


def given_plan_prefix(text: str, given: dict[str, str]) -> str | None:
    """The plan cut at the first given field that is missing or written differently, with that field written as
    given (for the model to go on from); None when every given field reads as given."""
    fields = [(m.start(), m.group(1), m.group(2).strip()) for m in re.finditer(r"(?m)^([a-z_]+):(.*)$", text)]
    for key in PLAN_FIELDS:
        if key not in given:
            continue
        written = next((f for f in fields if f[1] == key), None)
        if written is not None and written[2] == given[key]:
            continue
        if written is not None:
            cut = written[0]
        else:
            later = [f[0] for f in fields if f[1] in PLAN_FIELDS and PLAN_FIELDS.index(f[1]) > PLAN_FIELDS.index(key)]
            cut = min(later) if later else text.index("</think>")
        return text[:cut] + f"{key}: {given[key]}\n"
    return None


def completed_abc_prefix(text: str) -> str:
    """The score up to its last complete bar (after a K: header), or "" when it has none."""
    header = re.search(r"^K:[^\n]*\n", text, re.M)
    if header is None:
        return ""
    body = text[header.end():]
    excluded = re.compile(r'^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*', re.M)
    notation = excluded.sub(lambda m: " " * len(m[0]), body)
    boundary = None
    for m in re.finditer(r"\|(?:\||\]|:)?|:\|", notation):
        boundary = m.end()
    if boundary is None or not re.search(r"[A-Ga-gzZ]", notation[:boundary]):
        return ""
    return text[: header.end() + boundary]


def validate_abc(text: str) -> list[str]:
    """Problems of an ABC score for the model (empty when it reads): a K: header and a complete bar of notes."""
    problems = []
    if not re.search(r"^K:", text, re.M):
        problems.append("no K: (key) header line")
    if not completed_abc_prefix(text if text.endswith("\n") else text + "\n"):
        problems.append("no complete bar of notes after the K: header")
    for n, line in enumerate(text.splitlines(), 1):
        if not line.lstrip().startswith("%") and line.count('"') % 2:
            problems.append(f"line {n}: unbalanced chord quotes")
    return problems


def score_metas(abc: str) -> dict[str, Any]:
    """Key, metre and tempo of an ABC score written the way the plan writes them."""
    metas: dict[str, Any] = {}
    key = re.search(r"^K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*$", abc, re.M)
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        metas["keyscale"] = f"{key[1]}{key[2].replace('b', FLAT)} {mode}"
    metre = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc, re.M)
    if metre:
        metas["timesignature"] = metre[1]
    tempo = re.search(r"^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)\s*$", abc, re.M)
    if tempo:
        bpm = float(tempo[3]) * 4 * int(tempo[1]) / int(tempo[2])
        metas["bpm"] = int(bpm) if bpm.is_integer() else round(bpm, 1)
    return metas


def _meta_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    text = str(value).strip()
    return "N/A" if text in {"", "-1", "None", "none", "null", "N/A"} else text


def dit_language(planned: Any, lyrics: str, fallback: str) -> str:
    """One language code for the DiT: "zxx" for lyrics without words, else the plan's first code, else the fallback."""
    words = re.sub(r"\[[^\]]*\]", " ", lyrics or "").strip()
    if not words:
        return "zxx"
    first = str(planned or "").split(",")[0].strip()
    if first and first not in ("unknown", "und", "zxx", "None", "none", "null", "N/A"):
        return first
    return fallback or "en"


def format_condition(condition: dict[str, Any], fallback_language: str = "en") -> tuple[str, str]:
    """(caption prompt, lyric prompt) of the DiT's two text encoders."""
    ts = _meta_text(condition.get("timesignature"))
    if ts != "N/A":
        ts = ts.replace("time signature", "").strip() or "N/A"
    metadata = (f"- bpm: {_meta_text(condition.get('bpm'))}\n- timesignature: {ts}\n"
                f"- keyscale: {_meta_text(condition.get('keyscale'))}\n"
                f"- duration: {math.ceil(float(condition['duration_seconds']))} seconds\n")
    prompt = CAPTION_PROMPT.format(MUSIC_TOKEN_TASK_INSTRUCTION, condition["caption"], metadata)
    lyrics = LYRIC_PROMPT.format(dit_language(condition.get("vocal_language"), condition["lyrics"], fallback_language),
                                 condition["lyrics"])
    return prompt, lyrics
