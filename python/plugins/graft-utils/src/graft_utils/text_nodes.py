"""Text nodes: Dynamic String, Random Line From File, Round Robin and Tag Selector (joining text is graft.std's String
concat, loading a text file graft.media's Load text).

Logic ported from the MIT-licensed isekai-comfy-node pack (see NOTICE). Random choices are driven by a `Seed` input, so
a run is cached and reproducible; Round Robin takes its position from the seed too (see its description).
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import graft as g
from graft import In, Out

TEXT_EXTENSIONS = ["txt", "md", "csv", "json"]
MAX_BYTES = 8 * 1024 * 1024


def read_text_file(file) -> str:
    path = Path(file.path)
    if not path.is_file():
        raise g.UserError(f"text file {path.name!r} does not exist")
    if path.stat().st_size > MAX_BYTES:
        raise g.UserError(f"text file {path.name!r} is larger than {MAX_BYTES // 1024} KiB")
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")  # the original falls back to the system encoding; Latin-1 decodes any bytes


def valid_lines(text: str) -> list[str]:
    """The stripped, non-empty lines (the original's rule for every list-style text input)."""
    return [line.strip() for line in text.splitlines() if line.strip()]


@g.node(
    id="DynamicString", version="1.0", title="Dynamic string",
    category="text/select",
    keywords=["dynamic prompt", "random text", "prompt variants"], description="Pick one line of a multi-line list. The seed decides which: the same seed gives the same line, so the run is "
                "cached and reproducible. Use the seed widget's modes: fixed (always the same line), random (a new line each run) "
                "or increment (a different line on each run of the graph). Blank lines are ignored. Random line from file reads the lines from a file; Wildcard expands choices inside a prompt.",
    inputs=[
        In("text_list", "String", default="ducks\ndogs\ncats\nwhales", multiline=True, label="text list", description="One option per line."),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
    ],
    outputs=[Out("text", "String", label="selected string")],
    device="cpu",
)
def dynamic_string(ctx: g.Context, *, text_list, seed) -> dict:
    lines = valid_lines(text_list)
    if not lines:
        ctx.log.info("the text list is empty; returning an empty string")
        return {"text": ""}
    choice = random.Random(int(seed)).choice(lines)
    ctx.log.info(f"selected: {choice!r}")
    return {"text": choice}


@g.node(
    id="RandomLineFromFile", version="1.0", title="Random line from file",
    category="text/select",
    keywords=["random prompt", "wildcard file", "line picker"], description="Pick one non-blank line of a text file. The same seed always gives the same line of the same file "
                "(Python's random.Random(seed).choice over the stripped, non-empty lines). Dynamic string takes the lines as text.",
    inputs=[
        In("file", "File<text/*>", widget=g.w.text_file(*TEXT_EXTENSIONS), extensions=TEXT_EXTENSIONS),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
    ],
    outputs=[Out("text", "String", label="random line")],
    device="cpu",
)
def random_line_from_file(ctx: g.Context, *, file, seed) -> dict:
    lines = valid_lines(read_text_file(file))
    if not lines:
        ctx.log.info(f"no usable lines in {Path(file.path).name}")
        return {"text": ""}
    choice = random.Random(int(seed)).choice(lines)
    ctx.log.info(f"selected one of {len(lines)} lines of {Path(file.path).name}: {choice!r}")
    return {"text": choice}


@g.node(
    id="RoundRobin", version="1.0", title="Round robin",
    category="text/select",
    keywords=["cycle", "rotate list", "sequence"], description="Walk through a list, giving every item the same number of runs before moving to the next. Graft runs are cached "
                "and deterministic, so the position is not kept in a hidden counter: it is the seed's value. Set the seed to "
                "increment mode starting at 0 and the item advances with every run of the graph (run n gives item "
                "(n // images_per_item) mod item count, and wraps around after the last item); fixed mode pins one position. "
                "batch_count_needed is items x images_per_item, the number of runs for one full pass.",
    inputs=[
        In("text_list", "String", default="Item A\nItem B\nItem C", multiline=True, label="text list", description="One item per line."),
        In("images_per_item", "Int", default=32, min=1, max=1000, step=1, label="images per item"),
        In("position", "Seed", default=g.seed("increment", 0), widget=g.w.seed(), label="position",
           description="Run counter. Use increment mode so every run takes the next step."),
    ],
    outputs=[Out("selected_item", "String", label="selected item"), Out("progress_info", "String", label="progress info"),
             Out("batch_count_needed", "Int", label="batch count needed")],
    device="cpu",
)
def round_robin(ctx: g.Context, *, text_list, images_per_item, position) -> dict:
    items = valid_lines(text_list)
    if not items:
        ctx.log.info("the text list is empty")
        return {"selected_item": "", "progress_info": "No items", "batch_count_needed": 0}
    per = int(images_per_item)
    total = len(items) * per
    step = int(position) % total  # wraps around after a full pass
    index, count = divmod(step, per)
    current = items[index]
    info = f"{current}: {count + 1}/{per} | Total: {step + 1}/{total}"
    ctx.log.info(info)
    return {"selected_item": current, "progress_info": info, "batch_count_needed": total}


def parse_presets(presets: str) -> dict[str, str]:
    """`[Key]` sections (several lines of a section are joined with ", "), else the legacy `Key: tags` lines. Keys are lowercase."""
    lines = presets.splitlines()
    table: dict[str, str] = {}
    if any(re.match(r"^\s*\[.+\]\s*$", line) for line in lines):
        section = None
        for line in (l.strip() for l in lines):
            if not line:
                continue
            m = re.match(r"^\[(.+)\]$", line)
            if m:
                section = m.group(1).strip().lower()
            elif section:
                table[section] = f"{table[section]}, {line}" if section in table else line
    else:
        for line in lines:
            if ":" in line:
                key, value = line.split(":", 1)
                table[key.strip().lower()] = value.strip()
    return table


@g.node(
    id="TagSelector", version="1.0", title="Tag selector",
    category="text/select",
    keywords=["tag", "section", "key text"], description="Look a key up in a table of sections. Presets are written as `[Key]` followed by its text (the lines of a "
                "section are joined with commas), or as `Key: text` lines when there are no sections. Matching ignores case "
                "and surrounding spaces; a key that is not found gives the default value.",
    inputs=[
        In("trigger_word", "String", default="", label="trigger word", description="The key to look up."),
        In("presets", "String", multiline=True, widget=g.w.text(),
           default="[Superman]\nmovie, superhero, dc, comic, blue, red\n\n[Batman]\ndark, knight, gotham, rich, black\n\n"
                   "[Wonder Woman]\namazon, warrior, princess, tiara"),
        In("default_value", "String", default="", optional=True, label="default value", description="Returned when the key is not found."),
    ],
    outputs=[Out("text", "String", label="selected tags")],
    device="cpu",
)
def tag_selector(ctx: g.Context, *, trigger_word, presets, default_value) -> dict:
    default_value = default_value or ""
    key = (trigger_word or "").strip().lower()
    if not key:
        ctx.log.info("no trigger word given")
        return {"text": default_value}
    table = parse_presets(presets)
    if key in table:
        ctx.log.info(f"{trigger_word!r} matched: {table[key][:100]}")
        return {"text": table[key]}
    ctx.log.info(f"{trigger_word!r} not found; using the default value")
    return {"text": default_value}
