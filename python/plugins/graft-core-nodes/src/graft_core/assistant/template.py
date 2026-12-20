"""A conversation as the tokens of one model.

The messages (docs/contracts/assistant-step.md) are written out with the model's own chat template, block by block, so that every block has the same
tokens whatever comes after it. Marks of the model that occur in a text are taken apart first (`Chat.plain`): no file and no tool answer can end a
message. What the model wrote itself in the running turn goes in as the tokens it wrote (`Written`), so nothing of it is read again."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import graft as g

from graft_core.assistant.calls import Format, JsonFormat, XmlFormat

ROLES = {"system": {"text"}, "user": {"text", "pictures"}, "assistant": {"text", "thinking", "calls"}, "tool": {"text", "pictures"}}
PICTURE_PIXELS = 1024 * 1024  # a larger picture is shown smaller: about a thousand tokens each
NOTHING = chr(0x200B)  # a space without width


@dataclass
class Picture:
    path: str
    grid: tuple[int, int, int]
    tokens: int
    at: int  # where its tokens begin


@dataclass
class Written:
    """What a step wrote: its message, and all tokens of it from the mark that opens the answer on."""

    message: dict[str, Any]
    ids: list[int]


@dataclass
class Conversation:
    ids: list[int]
    start: int  # where the messages begin, after the system message and the tools
    newest: int  # where the newest message of the user begins
    answer: int  # where the answer to be written begins, with the marks that open it
    thinks: bool  # the answer begins with thoughts
    pictures: list[Picture] = field(default_factory=list)

    @property
    def keys(self) -> list[int]:
        """The tokens, with those of a picture told apart by what they show."""
        out = list(self.ids)
        for p in self.pictures:
            out[p.at:p.at + p.tokens] = [-1 - hash((p.path, _stamp(p.path))) % 2**62] * p.tokens
        return out


def checked(messages: Any) -> list[dict[str, Any]]:
    """The messages of the request, or a `graft.UserError` that says what is wrong with them."""
    if not isinstance(messages, list) or not messages:
        raise g.UserError("messages must be a list with at least one message")
    for n, m in enumerate(messages):
        role = m.get("role") if isinstance(m, dict) else None
        if role not in ROLES:
            raise g.UserError(f"message {n} has no role of {', '.join(ROLES)}")
        if unknown := sorted(m.keys() - ROLES[role] - {"role"}):
            raise g.UserError(f"message {n} ({role}) has the unknown field {', '.join(unknown)}")
        pictures, calls = m.get("pictures", []), m.get("calls", [])
        good = isinstance(pictures, list) and isinstance(calls, list) and all(isinstance(t, str) for t in (m.get("text"), m.get("thinking", ""), *pictures))
        if not good or not all(isinstance(c, dict) and c.keys() == {"name", "arguments"} and isinstance(c["name"], str) and isinstance(c["arguments"], dict)
                               for c in calls):
            raise g.UserError(f"message {n} ({role}) is not as it should be: text, thinking and pictures are strings, calls have a name and arguments")
        if role == "system" and n:
            raise g.UserError("the system message must be the first")
        if role == "tool" and (n == 0 or messages[n - 1]["role"] not in ("assistant", "tool")):
            raise g.UserError(f"message {n} (tool) follows no call")
    return messages


class Chat:
    """The chat form of one model: its tokenizer, its template and its marks. ChatML with the calls of Qwen."""

    open, close = "<|im_start|>", "<|im_end|>\n"
    thinking, thought = "<think>", "</think>"
    pad = "<|image_pad|>"

    def __init__(self, tokenizer: Any, template: str | None, family: str):
        self.tokenizer, self.family = tokenizer, family
        self.template: str = template or tokenizer.chat_template or ""
        if self.open not in self.template:
            raise g.Unsupported("this model has no chat form the assistant knows")
        self.format: Format = XmlFormat() if "<function=" in self.template else JsonFormat()
        self.can_think = "enable_thinking" in self.template
        self.can_call = self.format.open in self.template
        self._marks = re.compile("|".join(re.escape(t) for t in sorted(tokenizer.get_added_vocab(), key=len, reverse=True)))

    def tokens(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"]) if text else []

    def token(self, mark: str) -> int:
        return int(self.tokenizer.convert_tokens_to_ids(mark))

    def plain(self, value: Any) -> Any:
        """Texts (also inside the arguments of a call) with a space without width in every mark of the model."""
        if isinstance(value, str):
            return self._marks.sub(lambda m: m[0][0] + NOTHING + m[0][1:], value)
        if isinstance(value, list):
            return [self.plain(v) for v in value]
        if isinstance(value, dict):
            return {self.plain(k): self.plain(v) for k, v in value.items()}
        return value

    def _content(self, m: dict[str, Any], sees: bool) -> Any:
        text, pictures = self.plain(m["text"].strip()), m.get("pictures") or []
        if not pictures:
            return text
        if not sees:
            return "\n".join([*(f"[picture: {self.plain(Path(p).name)}]" for p in pictures), text]).strip()
        return [*({"type": "image"} for _ in pictures), {"type": "text", "text": text}]

    def _message(self, m: dict[str, Any], sees: bool) -> dict[str, Any]:
        out = {"role": m["role"], "content": self._content(m, sees)}
        if m.get("thinking"):
            out["reasoning_content"] = self.plain(m["thinking"])
        if m.get("calls"):
            out["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": self.plain(c["arguments"])}} for c in m["calls"]]
        return out

    def conversation(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, thinking: bool, sees: bool,
                     written: Sequence[Written] = ()) -> Conversation:
        """`written`: what the steps of the running turn wrote, in order."""
        if tools and not self.can_call:
            raise g.Unsupported("this model cannot call tools")
        told = [m for m in messages if m["role"] != "system"]
        blocks = [m for n, m in enumerate(told) if not (m["role"] == "tool" and n and told[n - 1]["role"] == "tool")]  # answers to several calls are one
        users = [n for n, m in enumerate(blocks) if m["role"] == "user"]
        text = self.tokenizer.apply_chat_template(
            [self._message(m, sees) for m in messages], chat_template=self.template, tokenize=False, add_generation_prompt=True,
            enable_thinking=thinking and self.can_think, **({"tools": [{"type": "function", "function": t} for t in tools]} if tools else {}))
        parts = [self.open + part for part in text.split(self.open)[1:]]
        head = len(parts) - 1 - len(blocks)
        if head not in (0, 1):
            raise g.Unsupported("this model's chat template does not write one block for every message")
        if thinking and self.can_think and self.thinking not in parts[-1]:
            parts[-1] += self.thinking + "\n"  # Qwen3 writes the mark itself
        out = Conversation([], 0, 0, 0, parts[-1].rstrip().endswith(self.thinking))
        own, last = iter(written), head + users[-1]
        for n, part in enumerate(parts):
            at = out.answer = len(out.ids)
            out.start = at if n == head else out.start
            out.newest = at if n == last else out.newest
            mine = next(own, None) if last < n < len(parts) - 1 and blocks[n - head]["role"] == "assistant" else None
            if mine is not None and same(mine.message, blocks[n - head]):
                out.ids += mine.ids + self.tokens(self.close)
            else:
                out.ids += self.tokens(part)
        if sees:
            self._show(out, [p for m in messages for p in m.get("pictures", ())])
        return out

    def _show(self, out: Conversation, paths: list[str]) -> None:
        """One token stands for every picture so far: make room for all of its own."""
        pad, waiting = self.token(self.pad), iter(paths)
        ids, moved = [], []
        for token in out.ids:
            moved.append(len(ids))
            if token == pad:
                path = next(waiting)
                grid = _grid(self.family, path, _stamp(path))
                out.pictures.append(Picture(path, grid, _tokens(self.family, grid), len(ids)))
                ids += [pad] * out.pictures[-1].tokens
            else:
                ids.append(token)
        out.ids, out.start, out.newest, out.answer = ids, moved[out.start], moved[out.newest], moved[out.answer]


def same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a["text"].strip() == b["text"].strip() and a.get("calls", []) == b.get("calls", [])


def _stamp(path: str) -> int:
    try:
        return os.stat(path).st_mtime_ns
    except OSError as err:
        raise g.UserError(f"the picture {path} cannot be read: {err.strerror}") from err


def picture_inputs(family: str, path: str) -> dict[str, Any]:
    """`pixel_values` and `image_grid_thw` of a picture file."""
    from PIL import Image, ImageOps

    from graft_core.text.vision.processing import image_inputs

    try:
        with Image.open(path) as opened:
            picture = ImageOps.exif_transpose(opened).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as err:
        raise g.UserError(f"the picture {path} cannot be read: {err}") from err
    scale = (PICTURE_PIXELS / (picture.width * picture.height)) ** 0.5
    if scale < 1:
        picture = picture.resize((max(1, round(picture.width * scale)), max(1, round(picture.height * scale))), Image.Resampling.LANCZOS)
    return image_inputs(family, [picture])


@lru_cache(maxsize=256)
def _grid(family: str, path: str, _stamp: int) -> tuple[int, int, int]:
    t, h, w = picture_inputs(family, path)["image_grid_thw"][0].tolist()
    return t, h, w


def _tokens(family: str, grid: tuple[int, int, int]) -> int:
    from graft_core.text.vision.processing import merge_size, tokens_per_image

    return tokens_per_image(grid, merge_size(family))
