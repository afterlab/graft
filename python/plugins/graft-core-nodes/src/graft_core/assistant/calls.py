"""Calls that always parse: which bytes may come next while a model writes a call.

`Machine` runs a small grammar over bytes. A grammar is a tuple of items, one after the other; an item either takes bytes (`Lit`, `One`,
`Body`, `Until`, `Key`, `Number`) or opens into other items (`Choice`, `Later`, `Fields`, `More`, `Params`). The machine is a set of stacks of items, so it
needs no look-ahead, and it never changes: `after(bytes)` is a new one, or None when the bytes do not fit. `forced` is the text that can
only be one thing.

`Schemas` turns the JSON schemas of the tools into such items (the part of JSON Schema that assistant-step.md lists; other words are refused) and
`fits` checks a value against one. How a value is written is a `Notation`: `JSON` as Python's json.dumps does it, or `GEMMA`, each as the chat
templates show it to the model.

A model family's way to write a call is a `Format`: `XmlFormat` (Qwen3.5, Qwen3.8), `JsonFormat` (Qwen3, Qwen3-VL) and `GemmaFormat` (Gemma 4)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Sequence
from copy import copy
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from typing import Any

import graft as g

Items = tuple["Item", ...]
DIGITS = 15  # of a number, so that every language reads the same one
KEY_LENGTH = 64  # of a field no schema names
ANNOTATIONS = {"description", "title", "default", "examples", "format", "$defs", "deprecated", "$comment"}
WORDS = {"type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems", "enum", "const", "anyOf", "oneOf", "minimum",
         "maximum", "$ref"}
TYPES = ("object", "array", "string", "number", "integer", "boolean", "null")


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class Item:
    """`opens` items stand for others; the rest take one byte: `step` gives what is left to come in their place, None when it does not fit.
    `first`: every byte that fits. `over`: the item may also be left here (a number)."""

    opens = False
    over = False

    def open(self) -> Iterable[Items]:
        raise NotImplementedError

    def first(self) -> frozenset[int]:
        raise NotImplementedError

    def step(self, byte: int) -> Items | None:
        raise NotImplementedError


@dataclass(frozen=True)
class Lit(Item):
    data: bytes
    at: int = 0

    def first(self) -> frozenset[int]:
        return frozenset((self.data[self.at],))

    def step(self, byte: int) -> Items | None:
        if byte != self.data[self.at]:
            return None
        return () if self.at + 1 == len(self.data) else (Lit(self.data, self.at + 1),)


def lit(text: str) -> Lit:
    return Lit(text.encode())


@dataclass(frozen=True)
class One(Item):
    """One byte of a set."""

    allowed: frozenset[int]

    def first(self) -> frozenset[int]:
        return self.allowed

    def step(self, byte: int) -> Items | None:
        return () if byte in self.allowed else None


@dataclass(frozen=True)
class Choice(Item):
    options: tuple[Items, ...]
    opens = True

    def open(self) -> Iterable[Items]:
        return self.options


@dataclass(frozen=True, eq=False)
class Later(Item):
    """Items that are made when the machine gets there: schemas may name themselves."""

    make: Callable[[], Items]
    opens = True

    def open(self) -> Iterable[Items]:
        return (self.make(),)


def _one(*ranges: tuple[int, int]) -> One:
    return One(frozenset(b for low, high in ranges for b in range(low, high + 1)))


# First byte of a character of more than one byte -> the bytes that make it whole (the pairs UTF-8 does not allow left out).
_TAIL = _one((0x80, 0xBF))
TAILS: dict[int, Items] = {
    **{b: (_TAIL,) for b in range(0xC2, 0xE0)}, **{b: (_TAIL, _TAIL) for b in range(0xE0, 0xF0)}, **{b: (_TAIL, _TAIL, _TAIL) for b in range(0xF0, 0xF5)},
    0xE0: (_one((0xA0, 0xBF)), _TAIL), 0xED: (_one((0x80, 0x9F)), _TAIL), 0xF0: (_one((0x90, 0xBF)), _TAIL, _TAIL), 0xF4: (_one((0x80, 0x8F)), _TAIL, _TAIL),
}
_HEX = One(frozenset(b"0123456789abcdefABCDEF"))
_ESCAPE = Choice(((One(frozenset(b'"\\/bfnrt')),),  # \u without the halves of a pair (D800 to DFFF)
                  (Lit(b"u"), One(_HEX.allowed - frozenset(b"dD")), _HEX, _HEX, _HEX), (Lit(b"u"), One(frozenset(b"dD")), One(frozenset(b"01234567")), _HEX, _HEX)))


class Body(Item):
    """The inside of a JSON string and its closing quote."""

    _first = frozenset({*range(0x20, 0x80), *TAILS})

    def first(self) -> frozenset[int]:
        return self._first

    def step(self, byte: int) -> Items | None:
        if byte == 0x22:
            return ()
        if byte == 0x5C:
            return (_ESCAPE, self)
        if byte < 0x80:
            return None if byte < 0x20 else (self,)
        tail = TAILS.get(byte)
        return None if tail is None else (*tail, self)


BODY = Body()
STRING: Items = (Lit(b'"'), BODY)


@dataclass(frozen=True)
class Until(Item):
    """Any text up to and with `mark`, whose first character occurs in it once."""

    mark: bytes
    at: int = 0
    _first = frozenset({0x09, 0x0A, *range(0x20, 0x80), *TAILS})

    def first(self) -> frozenset[int]:
        return self._first

    def step(self, byte: int) -> Items | None:
        at = self.at + 1 if byte == self.mark[self.at] else 1 if byte == self.mark[0] else 0
        if at == len(self.mark):
            return ()
        if byte not in self._first:
            return None
        return (*TAILS.get(byte, ()), Until(self.mark, at))


@dataclass(frozen=True)
class Number(Item):
    """A number between two limits, without an exponent. Only digits are taken from which a number within the limits can still be reached."""

    low: Fraction | None
    high: Fraction | None
    whole: bool
    text: str = ""

    def _reaches(self, text: str) -> bool:
        low, high, size = self.low, self.high, text
        if text.startswith("-"):
            if low is not None and low >= 0:
                return False
            low, high, size = None if high is None else -high, None if low is None else -low, text[1:]
        if not size:
            return high is None or high >= 0
        digits, point, rest = size.partition(".")
        if not digits or (len(digits) > 1 and digits[0] == "0") or len(digits) + len(rest) > DIGITS or (point and self.whole):
            return False
        if point and not rest and len(digits) == DIGITS:  # no digit can follow the point
            return False
        value, width = Fraction(size.rstrip(".")), Fraction(1, 10 ** len(rest))
        more = 0 if point or digits == "0" else DIGITS - len(digits)
        if len(digits) + len(rest) == DIGITS:  # nothing can follow
            width = Fraction(0)
        for k in range(more + 1):
            start, end = value * 10**k, (value + width) * 10**k  # [start, end), or start itself
            if (high is None or start <= high) and (low is None or start >= low or (end > low and not (self.whole and end - 1 < low))):
                return True
        return False

    @property
    def over(self) -> bool:  # type: ignore[override]
        if not self.text or self.text in "-" or self.text.endswith("."):
            return False
        value = Fraction(self.text)
        return (self.low is None or value >= self.low) and (self.high is None or value <= self.high)

    def first(self) -> frozenset[int]:
        return frozenset(b for b in (b"-0123456789" if not self.text else b"0123456789." if "." not in self.text else b"0123456789") if self._reaches(self.text + chr(b)))

    def step(self, byte: int) -> Items | None:
        if byte not in b"-.0123456789" or (byte == 0x2D and self.text) or (byte == 0x2E and (not self.text[-1:].isdigit() or "." in self.text)):
            return None
        text = self.text + chr(byte)
        return (replace(self, text=text),) if self._reaches(text) else None


@dataclass(frozen=True)
class Notation:
    """How values are written."""

    literal: Callable[[Any], bytes]  # a fixed value
    text: Items
    comma: str
    key: Callable[[str], str]  # the name of a field, up to its value
    free_key: str  # what a field no schema names begins with
    key_end: int  # the byte that ends such a name
    after_key: Items
    key_bytes: frozenset[int]


JSON = Notation(literal=lambda v: dumps(v).encode(), text=STRING, comma=", ", key=lambda name: dumps(name) + ": ", free_key='"', key_end=0x22,
                after_key=(Lit(b": "),), key_bytes=frozenset(range(0x20, 0x7F)) - frozenset(b'"\\'))

QUOTE, CLOSE = b"\xff", b"\xfe"  # two marks of Gemma's as bytes that no text has, so that only the marks themselves open and close


def _gemma(value: Any) -> bytes:
    """A value as Gemma's chat template writes it: no spaces, names bare and in order, texts between marks."""
    if isinstance(value, str):
        return QUOTE + value.encode() + QUOTE
    if isinstance(value, dict):
        return b"{" + b",".join(k.encode() + b":" + _gemma(value[k]) for k in sorted(value, key=str.lower)) + b"}"
    if isinstance(value, list):
        return b"[" + b",".join(map(_gemma, value)) + b"]"
    return dumps(value).encode()


GEMMA = Notation(literal=_gemma, text=(Lit(QUOTE), Until(QUOTE)), comma=",", key=lambda name: name + ":", free_key="", key_end=0x3A, after_key=(),
                 key_bytes=frozenset(range(0x21, 0x7F)) - frozenset(b':,{}[]<>"\\'))


@dataclass(frozen=True, eq=False)
class Fields(Item):
    """What can come next in an object: a named field that is not there yet, a free one, or the end."""

    schemas: "Schemas"
    schema: dict[str, Any]
    used: frozenset[str] = frozenset()
    opens = True

    def open(self) -> Iterable[Items]:
        named, extra = self.schema.get("properties") or {}, _extra(self.schema)
        note = self.schemas.notation
        comma = note.comma if self.used else ""
        if self.used.issuperset(self.schema.get("required") or ()):
            yield (Lit(b"}"),)
        for name, schema in named.items():
            if name not in self.used:
                yield (lit(comma + note.key(name)), *self.schemas.value(schema), replace(self, used=self.used | {name}))
        if extra is not None:
            begin = comma + note.free_key
            yield (*((lit(begin),) if begin else ()), Key(self, self.used | named.keys(), extra))


@dataclass(frozen=True, eq=False)
class Key(Item):
    """The name of a free field: plain characters, and none that is taken."""

    fields: Fields
    taken: frozenset[str]
    schema: Any
    text: str = ""

    def first(self) -> frozenset[int]:
        note = self.fields.schemas.notation
        if not self.text or self.text in self.taken:
            return note.key_bytes
        return (frozenset() if len(self.text) >= KEY_LENGTH else note.key_bytes) | {note.key_end}

    def step(self, byte: int) -> Items | None:
        if byte not in self.first():
            return None
        note = self.fields.schemas.notation
        if byte == note.key_end:
            return (*note.after_key, *self.fields.schemas.value(self.schema), replace(self.fields, used=self.fields.used | {self.text}))
        return (replace(self, text=self.text + chr(byte)),)


@dataclass(frozen=True, eq=False)
class More(Item):
    """What can come next in an array of `count` entries."""

    schemas: "Schemas"
    schema: dict[str, Any]
    count: int = 0
    opens = True

    def open(self) -> Iterable[Items]:
        if self.count >= self.schema.get("minItems", 0):
            yield (Lit(b"]"),)
        if self.count < self.schema.get("maxItems", float("inf")):
            comma = (lit(self.schemas.notation.comma),) if self.count else ()
            yield (*comma, *self.schemas.value(self.schema.get("items", True)), replace(self, count=self.count + 1))


def _extra(schema: dict[str, Any]) -> Any:
    """The schema of fields an object does not name, None when there may be none."""
    extra = schema.get("additionalProperties", "properties" not in schema)
    return None if extra is False else extra


def _types(schema: dict[str, Any]) -> tuple[str, ...]:
    kind = schema.get("type")
    if kind is None:
        return ("object",) if "properties" in schema else ("array",) if "items" in schema else TYPES
    return (kind,) if isinstance(kind, str) else tuple(kind)


class Schemas:
    """The schemas of one tool. Built once, with every word in them checked."""

    notation = JSON

    def __init__(self, root: Any):
        self.defs = root.get("$defs", {}) if isinstance(root, dict) else {}
        self._made: dict[int, Items] = {}
        self.root = root
        for schema in (root, *self.defs.values()):
            self._check(schema)

    @cached_property
    def gemma(self) -> "Schemas":
        """The same, its values in Gemma's notation."""
        out = copy(self)
        out.notation, out._made = GEMMA, {}
        return out

    def _check(self, schema: Any) -> None:
        if isinstance(schema, bool):
            return
        if not isinstance(schema, dict):
            raise g.UserError(f"a schema is an object, got {schema!r}"[:200])
        unknown = sorted(schema.keys() - WORDS - ANNOTATIONS)
        if unknown:
            raise g.UserError(f"a tool's schema uses {', '.join(unknown)}, which calls cannot be held to")
        options = [w for w in ("$ref", "const", "enum", "anyOf", "oneOf") if w in schema]
        if options and (len(options) > 1 or schema.keys() & {"properties", "items"}):
            raise g.UserError(f"a tool's schema has {' and '.join(sorted(schema.keys() & WORDS))} side by side, which calls cannot be held to")
        if any(t not in TYPES for t in _types(schema)):
            raise g.UserError(f"a tool's schema has the type {schema['type']!r}")
        if schema.get("enum", True) == [] or schema.get("anyOf", schema.get("oneOf", True)) == []:
            raise g.UserError("a tool's schema leaves nothing to choose")
        missing = set(schema.get("required") or ()) - set(schema.get("properties") or {})
        if missing:
            raise g.UserError(f"a tool's schema requires {', '.join(sorted(missing))} without saying what it is")
        self._resolve(schema)
        for part in (*(schema.get("properties") or {}).values(), *(schema.get("anyOf") or schema.get("oneOf") or ()),
                     *(schema[w] for w in ("items", "additionalProperties") if w in schema)):
            self._check(part)

    def _resolve(self, schema: Any) -> Any:
        while isinstance(schema, dict) and "$ref" in schema:
            name = str(schema["$ref"]).removeprefix("#/$defs/")
            if name not in self.defs:
                raise g.UserError(f"a tool's schema names {schema['$ref']}, which is not in its $defs")
            schema = self.defs[name]
        return schema

    def options(self, schema: Any) -> list[dict[str, Any]]:
        """The schema as a list of plain ones: one type each, or fixed values."""
        schema = self._resolve(schema)
        if schema is True or schema is False:
            schema = {}
        if "const" in schema:
            return [{"enum": [schema["const"]]}]
        if "enum" in schema:
            return [{"enum": list(schema["enum"])}]
        if (several := schema.get("anyOf") or schema.get("oneOf")) is not None:
            return [o for s in several for o in self.options(s)]
        return [{**{k: v for k, v in schema.items() if k in WORDS}, "type": t} for t in _types(schema)]

    def value(self, schema: Any) -> Items:
        """A value in the notation."""
        made = self._made.get(id(schema))
        if made is None:
            made = self._made[id(schema)] = (Later(lambda: self._value(schema)),)
        return made

    def _value(self, schema: Any) -> Items:
        options = [self.plain(o) for o in self.options(schema)]
        return options[0] if len(options) == 1 else (Choice(tuple(options)),)

    def plain(self, schema: dict[str, Any]) -> Items:
        """A value of one of `options`."""
        if "enum" in schema:
            return (Choice(tuple((Lit(self.notation.literal(v)),) for v in schema["enum"])),)
        kind = schema["type"]
        if kind == "object":
            return (Lit(b"{"), Fields(self, schema))
        if kind == "array":
            return (Lit(b"["), More(self, schema))
        if kind == "string":
            return self.notation.text
        if kind == "null":
            return (Lit(b"null"),)
        if kind == "boolean":
            return (Choice(((Lit(b"true"),), (Lit(b"false"),))),)
        low, high = (None if schema.get(w) is None else Fraction(str(schema[w])) for w in ("minimum", "maximum"))
        return (Number(low, high, kind == "integer"),)

    def fits(self, value: Any, schema: Any) -> bool:
        return any(self._fits(value, o) for o in self.options(schema))

    def _fits(self, value: Any, schema: dict[str, Any]) -> bool:
        if "enum" in schema:
            return any(type(v) is type(value) and v == value for v in schema["enum"])
        kind = schema["type"]
        if kind == "object":
            if not isinstance(value, dict) or not value.keys() >= set(schema.get("required") or ()):
                return False
            named, extra = schema.get("properties") or {}, _extra(schema)
            return all(self.fits(v, named[k]) if k in named else extra is not None and self.fits(v, extra) for k, v in value.items())
        if kind == "array":
            return (isinstance(value, list) and schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value))
                    and all(self.fits(v, schema.get("items", True)) for v in value))
        if kind == "string":
            return isinstance(value, str)
        if kind == "null":
            return value is None
        if kind == "boolean":
            return isinstance(value, bool)
        number = isinstance(value, int) or (kind == "number" and isinstance(value, float))
        return number and not isinstance(value, bool) and schema.get("minimum", value) <= value <= schema.get("maximum", value)


Stack = tuple["Item", "Stack"] | None


class Machine:
    """Where a call that is being written stands. A stack of None is a call that is complete."""

    def __init__(self, stacks: Iterable[Stack]):
        self.stacks: tuple[Stack, ...] = tuple(dict.fromkeys(s for start in stacks for s in _opened(start)))

    @classmethod
    def of(cls, items: Items) -> "Machine":
        return cls((_push(items, None),))

    def after(self, data: bytes) -> "Machine | None":
        machine = self
        for byte in data:
            found = [_push(left, stack[1]) for stack in machine.stacks if stack is not None and (left := stack[0].step(byte)) is not None]
            if not found:
                return None
            machine = Machine(found)
        return machine

    @property
    def complete(self) -> bool:
        return None in self.stacks

    @cached_property
    def first(self) -> frozenset[int]:
        """Every byte that may come next."""
        return frozenset().union(*(s[0].first() for s in self.stacks if s is not None))

    def forced(self) -> tuple[bytes, "Machine"]:
        """The text that has to come next, and the machine after it."""
        out, machine = bytearray(), self
        while not machine.complete and len(machine.first) == 1:
            byte = next(iter(machine.first))
            out.append(byte)
            machine = machine.after(bytes((byte,)))  # type: ignore[assignment]
        return bytes(out), machine


def _push(items: Sequence[Item], rest: Stack) -> Stack:
    for item in reversed(items):
        rest = (item, rest)
    return rest


def _opened(stack: Stack) -> Iterable[Stack]:
    """The stacks a stack stands for, each with an item on top that takes a byte."""
    waiting = [stack]
    while waiting:
        stack = waiting.pop()
        if stack is None:
            yield None
        elif stack[0].opens:
            waiting += [_push(items, stack[1]) for items in stack[0].open()]
        else:
            yield stack
            if stack[0].over:
                waiting.append(stack[1])


# ---- how a model family writes a call ----


@dataclass(frozen=True)
class Tool:
    name: str
    schemas: Schemas

    @classmethod
    def of(cls, raw: Any) -> "Tool":
        if not isinstance(raw, dict) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", str(raw.get("name"))):
            raise g.UserError(f"a tool needs a name of letters, digits, _, . and -, got {raw!r}"[:200])
        schema = raw.get("parameters") or {"type": "object", "properties": {}}
        if _types(schema) != ("object",) or "$ref" in schema:
            raise g.UserError(f"the parameters of {raw['name']} must be an object")
        try:
            return cls(raw["name"], Schemas(schema))
        except g.UserError as err:
            raise g.UserError(f"{raw['name']}: {err}") from None


class Format:
    """`open` is the token a call begins with; `items` is everything after it, with the closing mark; `name` finds the tool in the text
    written so far; `read` takes a complete call apart. `marks`: the model's own marks that occur inside a call, and the byte that stands for
    each in `items`; `spelled` gives the text with the marks, `text` the one for `name` and `read`, where no text a value holds looks like one."""

    open = "<tool_call>"
    close = "</tool_call>"
    marks: dict[str, bytes] = {}

    def spelled(self, call: bytes) -> str:
        for mark, byte in self.marks.items():
            call = call.replace(byte, mark.encode())
        return call.decode("utf-8", "ignore")

    @staticmethod
    def text(call: bytes) -> str:
        return call.decode("utf-8", "surrogateescape")

    def items(self, tools: Sequence[Tool]) -> Items:
        raise NotImplementedError

    def name(self, text: str) -> str | None:
        raise NotImplementedError

    def read(self, text: str, tools: Sequence[Tool]) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError


class JsonFormat(Format):
    """`{"name": NAME, "arguments": {…}}` between the marks."""

    _name = re.compile(r'\n\{"name": "([^"]+)", ')

    def items(self, tools: Sequence[Tool]) -> Items:
        return (Lit(b'\n{"name": "'), Choice(tuple((lit(f'{t.name}", "arguments": '), *t.schemas.value(t.schemas.root)) for t in tools)), lit("}\n" + self.close))

    def name(self, text: str) -> str | None:
        found = self._name.match(text)
        return found and found[1]

    def read(self, text: str, tools: Sequence[Tool]) -> tuple[str, dict[str, Any]]:
        call = json.loads(text.removesuffix(self.close))
        return call["name"], call["arguments"]


@dataclass(frozen=True, eq=False)
class Params(Item):
    """What can come next in an `XmlFormat` call: a parameter that is not there yet, or the end."""

    tool: Tool
    end: Lit
    used: frozenset[str] = frozenset()
    opens = True

    def open(self) -> Iterable[Items]:
        schema = self.tool.schemas.root
        if self.used.issuperset(schema.get("required") or ()):
            yield (self.end,)
        for name, value in (schema.get("properties") or {}).items():
            if name not in self.used:
                yield (lit(f"<parameter={name}>\n"), *_bare(self.tool.schemas, value), replace(self, used=self.used | {name}))


_PARAM_END = "\n</parameter>\n"


def _bare(schemas: Schemas, schema: Any) -> Items:
    """A parameter's value and its end: text without quotes, everything else as JSON."""
    options, out = schemas.options(schema), []
    if any(o.get("type") == "string" for o in options):  # then any text is a value
        return (Until(_PARAM_END[:-1].encode()), Lit(b"\n"))
    for o in options:
        if "enum" in o:
            out += [(lit((v if isinstance(v, str) else dumps(v)) + _PARAM_END),) for v in o["enum"]]
        elif o["type"] == "boolean":  # the templates show them to the model as Python writes them
            out += [(lit(word + _PARAM_END),) for word in ("true", "false", "True", "False")]
        else:
            out.append((*schemas.plain(o), lit(_PARAM_END)))
    return (Choice(tuple(out)),)


def _constant(word: str) -> Any:
    raise ValueError(word)


def _value(schemas: Schemas, schema: Any, text: str) -> Any:
    """What a parameter's text means: the JSON it spells when the schema takes that, else the text."""
    try:
        value = {"True": True, "False": False}[text] if text in ("True", "False") else json.loads(text, parse_constant=_constant)
        dumps(value).encode()  # numbers without end and halves of characters are no JSON
    except (ValueError, RecursionError):
        return text
    if isinstance(value, str) or (isinstance(value, int) and abs(value) >= 2**63) or not schemas.fits(value, schema):
        return text
    return value


class XmlFormat(Format):
    """`<function=NAME>` with one `<parameter=…>` per argument between the marks."""

    _name = re.compile(r"\n<function=([^>]+)>")
    _param = re.compile(r"<parameter=([^>]+)>\n(.*?)\n</parameter>\n", re.DOTALL)

    def items(self, tools: Sequence[Tool]) -> Items:
        end = lit("</function>\n" + self.close)
        return (Lit(b"\n<function="), Choice(tuple((lit(t.name + ">\n"), Params(t, end)) for t in tools)))

    def name(self, text: str) -> str | None:
        found = self._name.match(text)
        return found and found[1]

    def read(self, text: str, tools: Sequence[Tool]) -> tuple[str, dict[str, Any]]:
        name = self.name(text)
        schemas = next(t.schemas for t in tools if t.name == name)
        named = schemas.root.get("properties") or {}
        return str(name), {k: _value(schemas, named[k], v) for k, v in self._param.findall(text)}


class GemmaFormat(Format):
    """`call:NAME{field:value,…}` between the marks, the values in `GEMMA`."""

    open = "<|tool_call>"
    close = "<tool_call|>"
    marks = {'<|"|>': QUOTE, close: CLOSE}

    _name = re.compile(r"call:([^{]+)\{")
    _plain = re.compile(r"[^,{}\[\]]+")

    def items(self, tools: Sequence[Tool]) -> Items:
        return (Lit(b"call:"), Choice(tuple((lit(t.name), *t.schemas.gemma.value(t.schemas.root)) for t in tools)), Lit(CLOSE))

    def name(self, text: str) -> str | None:
        found = self._name.match(text)
        return found and found[1]

    def read(self, text: str, tools: Sequence[Tool]) -> tuple[str, dict[str, Any]]:
        name = str(self.name(text))
        return name, self._read(text, len(f"call:{name}"))[0]

    def _read(self, text: str, at: int) -> tuple[Any, int]:
        """The value that begins at `at`, and where it ends."""
        quote = self.text(QUOTE)
        if text[at] == quote:
            end = text.index(quote, at + 1)
            return text[at + 1:end], end + 1
        if text[at] not in "{[":
            word = self._plain.match(text, at)
            assert word is not None  # the machine let nothing else through
            return json.loads(word[0]), word.end()
        named, out, at = text[at] == "{", [], at + 1
        while text[at] not in "}]":
            key, at = None, at + (text[at] == ",")
            if named:
                end = text.index(":", at)
                key, at = text[at:end], end + 1
            value, at = self._read(text, at)
            out.append((key, value))
        return (dict(out) if named else [v for _, v in out]), at + 1
