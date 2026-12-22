"""Text handling of OmniVoice: sentence chunks for long text, punctuation at the end of a transcript, the combined prompt text,
tokenisation with the non-verbal marks, the voice attributes, and the duration estimate. Follows k2-fsa/OmniVoice (Apache-2.0)
utils/text.py, utils/voice_design.py, utils/duration.py and the helpers in models/omnivoice.py."""

from __future__ import annotations

import bisect
import difflib
import re
import unicodedata
from functools import lru_cache

from .config import OmniVoiceError

SPLIT_PUNCTUATION = set(".,;:!?。，；：！？")
CLOSING_MARKS = set("\"'“”‘’）]》>」】")
END_PUNCTUATION = {";", ":", ",", ".", "!", "?", "…", ")", "]", "}", '"', "'", "“", "”", "‘", "’", "；", "：", "，", "。", "！", "？", "、", "……", "）", "】"}
ABBREVIATIONS = {
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "Rev.", "Fr.", "Hon.", "Pres.", "Gov.", "Capt.", "Gen.", "Sen.", "Rep.", "Col.", "Maj.",
    "Lt.", "Cmdr.", "Sgt.", "Cpl.", "Co.", "Corp.", "Inc.", "Ltd.", "Est.", "Dept.", "St.", "Ave.", "Blvd.", "Rd.", "Mt.", "Ft.", "No.", "Jan.",
    "Feb.", "Mar.", "Apr.", "Aug.", "Sep.", "Sept.", "Oct.", "Nov.", "Dec.", "i.e.", "e.g.", "vs.", "Vs.", "Etc.", "approx.", "fig.", "def.",
}


def chunk_text(text: str, chunk_len: int, min_chunk_len: int | None = None) -> list[str]:
    """Split at sentence punctuation (not after an abbreviation such as Mr.), merge sentences up to `chunk_len` characters, and join a
    chunk shorter than `min_chunk_len` to its neighbour."""
    sentences: list[list[str]] = []
    current: list[str] = []
    for token in text:
        if not current and sentences and (token in SPLIT_PUNCTUATION or token in CLOSING_MARKS):
            sentences[-1].append(token)
            continue
        current.append(token)
        if token in SPLIT_PUNCTUATION:
            abbreviation = False
            if token == ".":
                words = "".join(current).strip().split()
                abbreviation = bool(words) and words[-1] in ABBREVIATIONS
            if not abbreviation:
                sentences.append(current)
                current = []
    if current:
        sentences.append(current)

    merged: list[list[str]] = []
    chunk: list[str] = []
    for sentence in sentences:
        if len(chunk) + len(sentence) <= chunk_len:
            chunk.extend(sentence)
        else:
            if chunk:
                merged.append(chunk)
            chunk = sentence
    if chunk:
        merged.append(chunk)

    if min_chunk_len is None:
        final = merged
    else:
        first_short = bool(merged) and len(merged[0]) < min_chunk_len
        final = []
        for i, chunk in enumerate(merged):
            if i == 1 and first_short:
                final[-1].extend(chunk)
            elif len(chunk) >= min_chunk_len or not final:
                final.append(chunk)
            else:
                final[-1].extend(chunk)
    return [s for s in ("".join(c).strip() for c in final) if s]


def add_punctuation(text: str) -> str:
    """A full stop at the end of a transcript that has no closing punctuation (Chinese full stop for Chinese text)."""
    text = text.strip()
    if text and text[-1] not in END_PUNCTUATION:
        text += "。" if any("\u4e00" <= c <= "\u9fff" for c in text) else "."
    return text


def combine_text(text: str, ref_text: str | None = None) -> str:
    """The prompt text: the reference transcript, then the text to speak; no line breaks, full-width brackets as plain ones, no run of
    blanks, no blanks around Chinese characters."""
    full = (ref_text.strip() + " " + text.strip()) if ref_text else text.strip()
    full = re.sub(r"[\r\n]+", "", full)
    full = full.replace("\uff08", "(").replace("\uff09", ")")
    full = re.sub(r"[ \t]+", " ", full)
    cjk = r"[\u4e00-\u9fff]"
    return re.sub(rf"(?<={cjk})\s+|\s+(?={cjk})", "", full)


NONVERBAL = re.compile(r"\[(laughter|sigh|confirmation-en|question-en|question-ah|question-oh|question-ei|question-yi|surprise-ah|surprise-oh|"
                       r"surprise-wa|surprise-yo|dissatisfaction-hnn)\]")


def tokenize_with_marks(text: str, encode) -> list[int]:
    """Token ids of `text`, each non-verbal mark ([laughter] ...) encoded on its own so its ids do not depend on the words around it."""
    ids: list[int] = []
    last = 0
    for m in NONVERBAL.finditer(text):
        if m.start() > last:
            ids += encode(text[last:m.start()])
        ids += encode(m.group())
        last = m.end()
    if last < len(text):
        ids += encode(text[last:])
    return ids


# ---- voice attributes (voice design) ----

ZH_RE = re.compile(r"[\u4e00-\u9fff]")
CATEGORIES: list = [
    {"male": "男", "female": "女"},
    {"child": "儿童", "teenager": "少年", "young adult": "青年", "middle-aged": "中年", "elderly": "老年"},
    {"very low pitch": "极低音调", "low pitch": "低音调", "moderate pitch": "中音调", "high pitch": "高音调", "very high pitch": "极高音调"},
    {"whisper": "耳语"},
    {"american accent", "british accent", "australian accent", "chinese accent", "canadian accent", "indian accent", "korean accent",
     "portuguese accent", "russian accent", "japanese accent"},
    {"河南话", "陕西话", "四川话", "贵州话", "云南话", "桂林话", "济南话", "石家庄话", "甘肃话", "宁夏话", "青岛话", "东北话"},
]
EN_TO_ZH: dict[str, str] = {}
ZH_TO_EN: dict[str, str] = {}
EXCLUSIVE: list[set[str]] = []
for _cat in CATEGORIES:
    if isinstance(_cat, dict):
        EN_TO_ZH.update(_cat)
        ZH_TO_EN.update({v: k for k, v in _cat.items()})
        EXCLUSIVE.append(set(_cat) | set(_cat.values()))
    else:
        EXCLUSIVE.append(set(_cat))
ALL_VALID = set(EN_TO_ZH) | set(ZH_TO_EN) | EXCLUSIVE[-2] | EXCLUSIVE[-1]
VALID_EN = sorted(i for i in ALL_VALID if not ZH_RE.search(i))
VALID_ZH = sorted(i for i in ALL_VALID if ZH_RE.search(i))


def resolve_instruct(instruct: str | None, use_zh: bool = False) -> str | None:
    """Check a comma-separated attribute list (gender, age, pitch, whisper, an English accent or a Chinese dialect; at most one of each
    kind), fix the separator, and write it in one language: the dialect makes it Chinese, the accent English, else `use_zh`."""
    text = (instruct or "").strip()
    if not text:
        return None
    items = [x for x in re.split(r"\s*[,，]\s*", text) if x]
    unknown, normal = [], []
    for raw in items:
        n = raw.strip().lower()
        if n in ALL_VALID:
            normal.append(n)
        else:
            close = difflib.get_close_matches(n, ALL_VALID, n=1, cutoff=0.6)
            unknown.append(f"{raw!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
    if unknown:
        raise OmniVoiceError("these voice attributes are not supported: " + ", ".join(unknown) + ". Use English ones such as male, female, "
                             "child, young adult, elderly, low pitch, high pitch, whisper, british accent, or Chinese ones such as 男, 女, 四川话; "
                             "the list is on the family page")
    dialect, accent = any(n.endswith("话") for n in normal), any(" accent" in n for n in normal)
    if dialect and accent:
        raise OmniVoiceError("a Chinese dialect and an English accent cannot be in one voice description")
    use_zh = True if dialect else False if accent else use_zh
    normal = [(EN_TO_ZH if use_zh else ZH_TO_EN).get(n, n) for n in normal]
    clashes = [[n for n in normal if n in cat] for cat in EXCLUSIVE]
    clashes = [c for c in clashes if len(c) > 1]
    if clashes:
        raise OmniVoiceError("a voice description takes at most one of each kind (gender, age, pitch, whisper, accent, dialect); "
                             "it names two: " + "; ".join(" and ".join(repr(x) for x in c) for c in clashes))
    return ("，" if any(ZH_RE.search(n) for n in normal) else ", ").join(normal)


# ---- duration estimate ----

WEIGHTS = {"cjk": 3.0, "hangul": 2.5, "kana": 2.2, "ethiopic": 3.0, "yi": 3.0, "indic": 1.8, "thai_lao": 1.5, "khmer_myanmar": 1.8,
           "arabic": 1.5, "hebrew": 1.5, "latin": 1.0, "cyrillic": 1.0, "greek": 1.0, "armenian": 1.0, "georgian": 1.0, "punctuation": 0.5,
           "space": 0.2, "digit": 3.5, "mark": 0.0, "default": 1.0}
RANGES = [
    (0x02AF, "latin"), (0x03FF, "greek"), (0x052F, "cyrillic"), (0x058F, "armenian"), (0x05FF, "hebrew"), (0x077F, "arabic"), (0x089F, "arabic"),
    (0x08FF, "arabic"), (0x097F, "indic"), (0x09FF, "indic"), (0x0A7F, "indic"), (0x0AFF, "indic"), (0x0B7F, "indic"), (0x0BFF, "indic"),
    (0x0C7F, "indic"), (0x0CFF, "indic"), (0x0D7F, "indic"), (0x0DFF, "indic"), (0x0EFF, "thai_lao"), (0x0FFF, "indic"),
    (0x109F, "khmer_myanmar"), (0x10FF, "georgian"), (0x11FF, "hangul"), (0x137F, "ethiopic"), (0x139F, "ethiopic"), (0x13FF, "default"),
    (0x167F, "default"), (0x169F, "default"), (0x16FF, "default"), (0x171F, "default"), (0x173F, "default"), (0x175F, "default"),
    (0x177F, "default"), (0x17FF, "khmer_myanmar"), (0x18AF, "default"), (0x18FF, "default"), (0x194F, "indic"), (0x19DF, "indic"),
    (0x19FF, "khmer_myanmar"), (0x1A1F, "indic"), (0x1AAF, "indic"), (0x1B7F, "indic"), (0x1BBF, "indic"), (0x1BFF, "indic"), (0x1C4F, "indic"),
    (0x1C7F, "indic"), (0x1C8F, "cyrillic"), (0x1CBF, "georgian"), (0x1CCF, "indic"), (0x1CFF, "indic"), (0x1D7F, "latin"), (0x1DBF, "latin"),
    (0x1DFF, "default"), (0x1EFF, "latin"), (0x309F, "kana"), (0x30FF, "kana"), (0x312F, "cjk"), (0x318F, "hangul"), (0x9FFF, "cjk"),
    (0xA4CF, "yi"), (0xA4FF, "default"), (0xA63F, "default"), (0xA69F, "cyrillic"), (0xA6FF, "default"), (0xA7FF, "latin"), (0xA82F, "indic"),
    (0xA87F, "default"), (0xA8DF, "indic"), (0xA8FF, "indic"), (0xA92F, "indic"), (0xA95F, "indic"), (0xA97F, "hangul"), (0xA9DF, "indic"),
    (0xA9FF, "khmer_myanmar"), (0xAA5F, "indic"), (0xAA7F, "khmer_myanmar"), (0xAADF, "indic"), (0xAAFF, "indic"), (0xAB2F, "ethiopic"),
    (0xAB6F, "latin"), (0xABBF, "default"), (0xABFF, "indic"), (0xD7AF, "hangul"), (0xFAFF, "cjk"), (0xFDFF, "arabic"), (0xFE6F, "default"),
    (0xFEFF, "arabic"), (0xFFEF, "latin"),
]
BREAKPOINTS = [r[0] for r in RANGES]


@lru_cache(maxsize=4096)
def char_weight(char: str) -> float:
    """Relative speaking time of one character (a Latin letter is 1)."""
    code = ord(char)
    if 65 <= code <= 90 or 97 <= code <= 122:
        return WEIGHTS["latin"]
    if code == 32:
        return WEIGHTS["space"]
    if code == 0x0640:
        return WEIGHTS["mark"]
    category = unicodedata.category(char)
    if category.startswith("M"):
        return WEIGHTS["mark"]
    if category.startswith(("P", "S")):
        return WEIGHTS["punctuation"]
    if category.startswith("Z"):
        return WEIGHTS["space"]
    if category.startswith("N"):
        return WEIGHTS["digit"]
    idx = bisect.bisect_left(BREAKPOINTS, code)
    if idx < len(RANGES):
        return WEIGHTS.get(RANGES[idx][1], WEIGHTS["default"])
    return WEIGHTS["cjk"] if code > 0x20000 else WEIGHTS["default"]


def total_weight(text: str) -> float:
    return sum(char_weight(c) for c in text)


def estimate_duration(target_text: str, ref_text: str, ref_duration: float, low_threshold: float = 50.0, boost: float = 3.0) -> float:
    """The length of `target_text` in the unit of `ref_duration` (here: codec frames), by the reference's speed in weight per frame; a
    short estimate (under `low_threshold`) is raised by a power curve, as the authors do."""
    if ref_duration <= 0 or not ref_text:
        return 0.0
    ref_weight = total_weight(ref_text)
    if ref_weight == 0:
        return 0.0
    estimate = total_weight(target_text) / (ref_weight / ref_duration)
    if estimate < low_threshold:
        return low_threshold * (estimate / low_threshold) ** (1.0 / boost)
    return estimate
