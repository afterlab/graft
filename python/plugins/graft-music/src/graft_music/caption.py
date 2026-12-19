"""Music Caption and Format Lyrics: the structured caption form's text (control-media.md §6: one `Label: value` line
per filled field) and lyrics with section tags, rewritten into what each music model reads.

Targets: `ace_step` (a comma-separated description; BPM, key, time signature, language and duration go to the
metas outputs), `yue2` (space-separated genre tags; lyrics in lower-case sections split by blank lines),
`minimax_music3` (a description that keeps tempo and key), `plain` (the lines as the form wrote them).
"""

from __future__ import annotations

import re

import graft as g
from graft import In, Out

TARGETS = ["ace_step", "yue2", "minimax_music3", "plain"]
FIELDS = ["genre", "subgenre", "bpm", "key", "time signature", "vocals", "timbre", "instruments", "arrangement", "mood", "language",
          "duration"]
DESCRIPTIVE = ["genre", "subgenre", "mood", "vocals", "timbre", "instruments", "arrangement"]
LANG_CODES = {"english": "en", "chinese": "zh", "mandarin": "zh", "cantonese": "yue", "japanese": "ja", "korean": "ko", "spanish": "es",
              "french": "fr", "german": "de", "italian": "it", "portuguese": "pt", "russian": "ru", "arabic": "ar", "hindi": "hi",
              "indonesian": "id", "malay": "ms", "thai": "th", "vietnamese": "vi", "turkish": "tr", "dutch": "nl", "polish": "pl",
              "swedish": "sv", "ukrainian": "uk", "persian": "fa", "hebrew": "he", "greek": "el", "czech": "cs", "finnish": "fi",
              "tagalog": "tl", "filipino": "tl", "instrumental": "unknown", "none": "unknown"}
NOTES = "ABCDEFG"
TAG = re.compile(r"^\s*\[([^\[\]]+)\]\s*$")


def parse(caption: str) -> tuple[dict[str, str], list[str]]:
    """Known fields (labels case-insensitive) and the other lines, in order."""
    fields: dict[str, str] = {}
    other: list[str] = []
    for line in caption.replace("\r\n", "\n").split("\n"):
        if not line.strip():
            continue
        label, sep, value = line.partition(":")
        key = label.strip().lower()
        if sep and key in FIELDS and value.strip():
            fields[key] = value.strip()
        else:
            other.append(line.strip())
    return fields, other


def key_scale(value: str) -> str:
    """`A minor`, `F# major`, `Bb minor` as written; a scale without a note gives nothing (the model needs both)."""
    parts = value.replace("♯", "#").replace("♭", "b").split()
    if len(parts) >= 2 and parts[0][:1].upper() in NOTES and parts[1].lower() in ("major", "minor"):
        return f"{parts[0][:1].upper()}{parts[0][1:]} {parts[1].lower()}"
    return ""


def number(value: str) -> float:
    m = re.search(r"\d+(?:\.\d+)?", value or "")
    return float(m.group(0)) if m else 0.0


def language_code(value: str) -> str:
    v = value.strip().lower()
    if not v:
        return "unknown"
    return LANG_CODES.get(v, v if len(v) <= 3 else "unknown")


def compose(fields: dict[str, str], other: list[str], target: str) -> str:
    desc = [fields[k] for k in DESCRIPTIVE if fields.get(k)] + other
    if target == "ace_step":
        return ", ".join(desc)
    if target == "yue2":
        words = " ".join(desc).replace(",", " ").lower().split()
        return " ".join(words)
    if target == "minimax_music3":
        extra = []
        if fields.get("bpm"):
            extra.append(f"{int(number(fields['bpm']))} BPM")
        if fields.get("key"):
            extra.append(fields["key"])
        return ", ".join(desc + extra)
    return "\n".join([f"{k.capitalize() if k != 'bpm' else 'BPM'}: {v}" for k, v in fields.items()] + other)


@g.node(
    id="MusicCaption", version="1.0", title="Build music caption", category="music", keywords=["caption", "music prompt", "style", "tags"],
    description="A structured music caption (genre, BPM, key, vocals, mood, ...) in the layout a music model reads, plus its "
                "BPM, key, time signature, language and duration as separate values for the model's metas inputs.",
    inputs=[In("caption", "String", default="", widget=g.w.structured_caption()), In("target", "String", default="ace_step", choices=TARGETS)],
    outputs=[Out("caption", "String"), Out("bpm", "Int"), Out("keyscale", "String"), Out("time_signature", "String"),
             Out("language", "String"), Out("duration", "Float")],
    device="cpu",
)
def music_caption(ctx: g.Context, *, caption: str, target: str) -> dict:
    if target not in TARGETS:
        raise g.UserError(f"target must be one of {', '.join(TARGETS)}")
    fields, other = parse(caption)
    ts = fields.get("time signature", "")
    ts = ts.split("/")[0].strip() if ts else ""
    return {"caption": compose(fields, other, target), "bpm": int(number(fields.get("bpm", ""))),
            "keyscale": key_scale(fields.get("key", "")), "time_signature": ts if ts in ("2", "3", "4", "6") else "auto",
            "language": language_code(fields.get("language", "")), "duration": number(fields.get("duration", ""))}


def sections(lyrics: str) -> list[tuple[str | None, list[str]]]:
    """(tag, lines) blocks: a tag on its own line opens a block; blank lines inside a block are dropped."""
    out: list[tuple[str | None, list[str]]] = []
    for raw in lyrics.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.rstrip()
        m = TAG.match(line)
        if m:
            out.append((m.group(1).strip(), []))
        elif line.strip():
            if not out:
                out.append((None, []))
            out[-1][1].append(line.strip())
    return out


def format_lyrics(lyrics: str, target: str) -> tuple[str, int, list[str]]:
    warn: list[str] = []
    blocks = sections(lyrics)
    if not blocks:
        return ("[Instrumental]" if target == "ace_step" else ""), 0, warn
    parts = []
    for tag, lines in blocks:
        if target == "yue2":
            t = re.sub(r"[\s\d:].*$", "", (tag or "verse").strip().lower()) or "verse"
            parts.append("\n".join([f"[{t}]"] + lines))
        else:
            parts.append("\n".join(([f"[{tag}]"] if tag else []) + lines))
    text = "\n\n".join(parts)
    if target == "ace_step" and len(text) > 4096:
        warn.append(f"lyrics are {len(text)} characters; ACE-Step reads the first 4096")
        text = text[:4096]
    if target == "minimax_music3" and len(text) > 3500:
        warn.append(f"lyrics are {len(text)} characters; MiniMax Music takes about 5,000 tokens")
    return text, len(blocks), warn


@g.node(
    id="FormatLyrics", version="1.0", title="Format lyrics", category="music", keywords=["lyrics", "song text", "sections", "verse chorus"],
    description="Lyrics with section tags ([Verse], [Chorus], ...) on their own lines, rewritten for a music model: blank lines between "
                "sections, line breaks kept, tags in the model's form; empty lyrics become [Instrumental] for ACE-Step.",
    inputs=[In("lyrics", "String", default="", widget=g.w.lyrics()), In("target", "String", default="ace_step", choices=TARGETS)],
    outputs=[Out("lyrics", "String"), Out("sections", "Int"), Out("warnings", "String")],
    device="cpu",
)
def format_lyrics_node(ctx: g.Context, *, lyrics: str, target: str) -> dict:
    if target not in TARGETS:
        raise g.UserError(f"target must be one of {', '.join(TARGETS)}")
    text, n, warn = format_lyrics(lyrics, target)
    for w in warn:
        ctx.log.warning(w)
    return {"lyrics": text, "sections": n, "warnings": "\n".join(warn)}
