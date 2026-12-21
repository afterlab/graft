"""A conversation as the tokens of one model.

The messages (docs/contracts/assistant-step.md) are written out with the model's own chat template, block by block, so that every block has the same
tokens whatever comes after it. Marks of the model that occur in a text are taken apart first (`Chat.plain`): no file and no tool answer can end a
message. What the model wrote itself in the running turn goes in as the tokens it wrote (`Written`), so nothing of it is read again."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import graft as g

from graft_core.assistant.calls import Format, GemmaFormat, JsonFormat, XmlFormat, dumps

ROLES = {"system": {"text"}, "user": {"text", "pictures"}, "assistant": {"text", "thinking", "calls"}, "tool": {"text", "pictures"}}
PICTURE_PIXELS = 1024 * 1024  # a larger picture is shown smaller: about a thousand tokens each
NOTHING = chr(0x200B)  # a space without width


@dataclass
class Picture:
    path: str
    grid: tuple[int, int, int]  # its patches, for the 3-axis positions of Qwen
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
    enough = "\n</think>\n\n"  # ends the thoughts
    pad = "<|image_pad|>"
    around = ("", "")  # marks before and after the tokens of a picture that the template leaves out
    heads = (0, 1)  # how many blocks come before the messages (a system message)
    joins = True  # the answers to several calls are one block

    def __init__(self, tokenizer: Any, template: str | None, family: str):
        self.tokenizer, self.family = tokenizer, family
        self.template: str = template or tokenizer.chat_template or ""
        if self.open not in self.template:
            raise g.Unsupported("this model has no chat form the assistant knows")
        self.format: Format = self._format()
        self.can_think = "enable_thinking" in self.template
        self.can_call = self.format.open in self.template
        self._marks = re.compile("|".join(re.escape(t) for t in sorted(tokenizer.get_added_vocab(), key=len, reverse=True)))

    def _format(self) -> Format:
        return XmlFormat() if "<function=" in self.template else JsonFormat()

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

    def _render(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, thinking: bool, answer: bool = True) -> str:
        """The messages as the template writes them, with the marks that open an answer."""
        return self.tokenizer.apply_chat_template(
            messages, chat_template=self.template, tokenize=False, add_generation_prompt=answer, enable_thinking=thinking and self.can_think,
            **({"tools": [{"type": "function", "function": t} for t in tools]} if tools else {}))

    def conversation(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, thinking: bool, sees: bool,
                     written: Sequence[Written] = ()) -> Conversation:
        """`written`: what the steps of the running turn wrote, in order."""
        if tools and not self.can_call:
            raise g.Unsupported("this model cannot call tools")
        out = self._blocks(messages, tools, thinking, sees, iter(written))
        if sees:
            self._show(out, [p for m in messages for p in m.get("pictures", ())])
        return out

    def _blocks(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], thinking: bool, sees: bool, own: Iterator[Written]) -> Conversation:
        told = [m for m in messages if m["role"] != "system"]
        blocks = [m for n, m in enumerate(told) if not (self.joins and m["role"] == "tool" and n and told[n - 1]["role"] == "tool")]
        users = [n for n, m in enumerate(blocks) if m["role"] == "user"]
        text = self._render([self._message(m, sees) for m in messages], tools, thinking=thinking)
        parts = [self.open + part for part in text.split(self.open)[1:]]
        head = len(parts) - 1 - len(blocks)
        if head not in self.heads:
            raise g.Unsupported("this model's chat template does not write one block for every message")
        if thinking and self.can_think and self.thinking not in parts[-1]:
            parts[-1] += self.thinking + "\n"  # Qwen3 writes the mark itself
        out = Conversation([], 0, 0, 0, parts[-1].rstrip().endswith(self.thinking))
        last = head + users[-1]
        for n, part in enumerate(parts):
            at = out.answer = len(out.ids)
            out.start = at if n == head else out.start
            out.newest = at if n == last else out.newest
            mine = next(own, None) if last < n < len(parts) - 1 and blocks[n - head]["role"] == "assistant" else None
            if mine is not None and same(mine.message, blocks[n - head]):
                out.ids += mine.ids + self.tokens(self.close)
            else:
                out.ids += self.tokens(part)
        return out

    def _show(self, out: Conversation, paths: list[str]) -> None:
        """One token stands for every picture so far: make room for all of its own."""
        pad, waiting, (before, after) = self.token(self.pad), iter(paths), map(self.tokens, self.around)
        ids, moved = [], []
        for token in out.ids:
            moved.append(len(ids))
            if token == pad:
                path = next(waiting)
                grid, tokens = _size(self.family, path, _stamp(path))
                ids += before
                out.pictures.append(Picture(path, grid, tokens, len(ids)))
                ids += [pad] * tokens + after
            else:
                ids.append(token)
        moved.append(len(ids))  # the end, where an answer begins that has no marks of its own
        out.ids, out.start, out.newest, out.answer = ids, moved[out.start], moved[out.newest], moved[out.answer]


class Qwen4Chat(Chat):
    """Qwen4. Its template always begins with a block of its own that tells the reasoning effort, "off" without thoughts and "high" with them
    (the step's limit bounds them), and lists the tools; a system message is the next block. Every answer to a call is a block of its own (role
    `tool`), and the thoughts end without new lines."""

    enough = "</think>"
    heads = (1, 2)
    joins = False
    effort = "Reasoning effort is set to "


class GemmaChat(Chat):
    """Gemma 4. Its template writes a whole turn of the model as one block: what it wrote, the answers to its calls, what it wrote then, and so on
    without a mark between. The turns before the newest message of the user are the template's. The running one is put together from what the template
    makes of every message, in the order the model wrote it (the template puts a text after the calls that followed it)."""

    open, close = "<|turn>", "<turn|>\n"
    thinking, thought, enough = "<|channel>", "<channel|>", "\n<channel|>"
    pad, around = "<|image|>", ("<|image>", "<image|>")
    _model = open + "model\n"
    _answers = re.compile(r"(?:<\|tool_response>.*?<tool_response\|>(?:<\|image\|>)*)+", re.DOTALL)

    def _format(self) -> Format:
        return GemmaFormat()

    def _messages(self, messages: Sequence[dict[str, Any]], sees: bool) -> list[dict[str, Any]]:
        """With numbers on calls and answers: the template finds the name of a tool by them."""
        out, calls, answers = [], 0, 0
        for m in messages:
            new = self._message(m, sees)
            if m["role"] == "tool":
                new["tool_call_id"], answers = str(answers), answers + 1
            else:
                answers = calls
            for call in new.get("tool_calls", ()):
                call["id"], calls = str(calls), calls + 1
            out.append(new)
        return out

    def _blocks(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], thinking: bool, sees: bool, own: Iterator[Written]) -> Conversation:
        last = max(n for n, m in enumerate(messages) if m["role"] == "user")
        text = self._render(self._messages(messages[:last + 1], sees), [described(t) for t in tools], thinking=thinking)
        newest, answer = text.rindex(self.open + "user\n"), text.rindex(self._model)
        start = text.index(self.open)
        if text.startswith("system\n", start + len(self.open)):
            start = text.index(self.open, start + 1)
        out = Conversation([], 0, 0, 0, thinking and self.can_think)
        # After the answers to calls the template opens nothing. Without thoughts the model then opens them by itself, so it gets the empty ones
        # the template gives it at the start of a turn.
        think = self.thinking + "thought\n" + ("" if out.thinks else self.thought)
        for name, part in (("start", text[:start]), ("newest", text[start:newest]), ("answer", text[newest:answer])):
            out.ids += self.tokens(part)
            setattr(out, name, len(out.ids))
        opening, turn = text[answer:] + (think if out.thinks else ""), messages[last + 1:]
        for n, m in enumerate(turn):
            if m["role"] != "assistant":
                continue
            answers = turn[n + 1:next((k for k in range(n + 1, len(turn)) if turn[k]["role"] != "tool"), len(turn))]
            wrote, answered = self._piece(m, answers, sees)
            mine = next(own, None)
            if mine is not None and same(mine.message, m):
                out.ids += mine.ids
            else:
                out.ids += self.tokens(wrote if n else self._model + wrote)
            out.ids += self.tokens(answered)
            out.answer, opening = len(out.ids), think
        out.ids += self.tokens(opening)
        return out

    def _piece(self, message: dict[str, Any], answers: list[dict[str, Any]], sees: bool) -> tuple[str, str]:
        """A message of the running turn: its thoughts, text and calls, and the answers to them."""
        block = self._render([{"role": "user", "content": ""}, *self._messages([message, *answers], sees)], [], thinking=False, answer=False)
        block = block[block.index(self._model) + len(self._model):].removesuffix(self.close).removesuffix("<|tool_response>")
        found = self._answers.search(block)
        at, end = found.span() if found else (len(block), len(block))
        wrote, said = block[:at], block[end:]
        calls = wrote.find(self.format.open)
        calls = calls if calls >= 0 else len(wrote)
        return wrote[:calls] + said + wrote[calls:], block[at:end]


def described(tool: dict[str, Any]) -> dict[str, Any]:
    """A tool for Gemma's template, which shows of a field only its type, its description and the choices of a text: what else the schema says goes into
    the description."""
    schema = tool.get("parameters") or {"type": "object"}
    fields = {name: _described(field) for name, field in (schema.get("properties") or {}).items()}
    return {**tool, "description": tool.get("description", ""), "parameters": {**schema, "type": "object", "properties": fields}}


def _described(schema: Any) -> dict[str, Any]:
    out = dict(schema) if isinstance(schema, dict) else {}
    kinds = [out["type"]] if isinstance(out.get("type"), str) else list(out.get("type", ()))
    if "const" in out:
        out["enum"] = [out.pop("const")]
    if "enum" in out and all(isinstance(v, str) for v in out["enum"]):
        kinds = ["string"]
    shown = {"type", "description", "title", "default", "properties", "required", *(("enum",) if kinds == ["string"] else ()), *(("items",) if kinds == ["array"] else ())}
    more = {k: v for k, v in out.items() if k not in shown} | ({"type": kinds} if len(kinds) > 1 else {})
    if more:
        out["description"] = f"{out.get('description', '')} {dumps(more)}".strip()
    return {**out, "type": kinds[0] if len(kinds) == 1 else ""}


def chat_of(tokenizer: Any, template: str | None, family: str) -> Chat:
    """The chat form of a model, told by its template."""
    text = template or tokenizer.chat_template or ""
    kind = GemmaChat if GemmaChat.open in text else Qwen4Chat if Qwen4Chat.effort in text else Chat
    return kind(tokenizer, template, family)


def same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a["text"].strip() == b["text"].strip() and a.get("calls", []) == b.get("calls", [])


def _stamp(path: str) -> int:
    try:
        return os.stat(path).st_mtime_ns
    except OSError as err:
        raise g.UserError(f"the picture {path} cannot be read: {err.strerror}") from err


def picture_inputs(family: str, path: str) -> dict[str, Any]:
    """`pixel_values` of a picture file and where they are in it (`image_grid_thw`, for Gemma `image_position_ids`)."""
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
def _size(family: str, path: str, _stamp: int) -> tuple[tuple[int, int, int], int]:
    """A picture's grid, and how many tokens it takes."""
    from graft_core.text.vision.processing import merge_size, tokens_per_image

    inputs = picture_inputs(family, path)
    if "image_position_ids" in inputs:
        used = int((inputs["image_position_ids"][0] >= 0).all(-1).sum())
        return (1, 1, used), used
    t, h, w = inputs["image_grid_thw"][0].tolist()
    return (t, h, w), tokens_per_image((t, h, w), merge_size(family))
