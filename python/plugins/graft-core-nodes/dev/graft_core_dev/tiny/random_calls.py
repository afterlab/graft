"""Calls written from random numbers instead of a model: whatever the scores are, a call parses and fits its schema.

    python -m graft_core_dev.tiny.random_calls [count]     for each way to write a call; 10,000 is what v0.1.1 was checked with

The scores are random for the whole vocabulary of the real tokenizer, with a push for what closes a string, a list or an object, because otherwise no
string would ever end. The tools are those of the assistant in short, with every word a schema may use."""

from __future__ import annotations

import json
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterator

import numpy as np
import torch

from graft_core.assistant.calls import Tool
from graft_core.assistant.template import Chat
from graft_core.assistant.writing import Sampling, Writing
from graft_core.text.tokenize import tokenizer

NODE = {"type": "string", "description": "node id"}
PORT = {"type": "string"}
SCOPE = {"type": "string", "default": "root"}


def _op(name: str, required: list[str], **properties: object) -> dict:
    return {"type": "object", "properties": {"op": {"const": name}, **properties}, "required": ["op", *required], "additionalProperties": False}


TOOLS = [
    {"name": "search_nodes", "description": "Find nodes", "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}, "category": {"type": ["string", "null"]}, "limit": {"type": "integer", "minimum": 1, "maximum": 50}},
        "required": ["query"], "additionalProperties": False}},
    {"name": "get_graph", "description": "The workflow"},
    {"name": "edit_graph", "description": "Change it", "parameters": {
        "type": "object", "required": ["ops"], "additionalProperties": False, "properties": {"label": {"type": "string"}, "ops": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/Op"}}},
        "$defs": {
            "Source": {"anyOf": [{"type": "object", "properties": {"value": {}}, "required": ["value"], "additionalProperties": False},
                                 {"type": "object", "properties": {"from": PORT}, "required": ["from"], "additionalProperties": False}]},
            "Op": {"oneOf": [_op("add_node", ["id", "type"], id=NODE, type={"type": "string"}, inputs={"type": "object", "additionalProperties": {"$ref": "#/$defs/Source"}}, scope=SCOPE),
                             _op("remove_nodes", ["nodes"], nodes={"type": "array", "items": NODE, "maxItems": 4}), _op("connect", ["from", "to"], to=PORT, **{"from": PORT}),
                             _op("set_input", ["to", "value"], to=PORT, value={}), _op("set_node_mode", ["node", "mode"], node=NODE, mode={"enum": ["normal", "bypass", "mute"]})]}}}},
    {"name": "set_selection", "description": "Select", "parameters": {
        "type": "object", "properties": {"op": {"enum": ["set", "add", "clear"]}, "items": {"anyOf": [{"type": "array", "items": NODE}, {"enum": ["root", None, 3]}]}}, "required": ["op"]}},
    {"name": "run", "description": "Run it", "parameters": {
        "type": "object", "properties": {
            "targets": {"anyOf": [{"type": "array", "items": NODE}, {"type": "string", "enum": ["interface", "all_outputs"]}]}, "count": {"type": "integer", "minimum": 1, "maximum": 100},
            "strength": {"type": "number", "minimum": -0.5, "maximum": 2.5}, "wait": {"type": "boolean"}, "seed": {"type": "integer"}, "inputs": {"type": "object"}}}},
    {"name": "open_template", "description": "Open", "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "extra": {}}, "required": ["name"]}},
]
FAMILIES = {"the calls of Qwen3.5 and 3.8": "qwen3_5", "the calls of Qwen3": "qwen3"}


def written(family: str, count: int, seed: int = 0, most: int = 300) -> Iterator[tuple[dict, float, int]]:
    """`count` calls: what was read of each, the time for a token inside it (ms, the state machine and the choice) and the searches."""
    chat = Chat(tokenizer(family), None, family)
    tools, rng = [Tool.of(t) for t in TOOLS], np.random.default_rng(seed)
    vocab = Writing(chat, tools, (0,), thinks=False, thoughts=0).vocab
    push = np.zeros(len(vocab.pieces), dtype=np.float32)
    for i, piece in enumerate(vocab.pieces):
        if piece and (piece in (b'"', b'"}', b'"]', b"}", b"]", b"\n", b"</", b"parameter", b">\n", b">", b"}\n")):
            push[i] = 4
    ends = [(b"\n", b"</"), (b"</", b"parameter"), (b"</parameter", b">")]  # how text without quotes ends
    noise, open_mark = rng.random(2 * len(push), dtype=np.float32) * 5, chat.token(chat.format.open)
    for n in range(count):
        while True:
            w, spent, at = Writing(chat, tools, (0,), thinks=False, thoughts=0), 0.0, 0
            w.take(open_mark)
            while not w.calls and len(w.ids) < most:
                shift = int(rng.integers(len(push)))
                scores = torch.from_numpy(noise[shift:shift + len(push)] + push * float(rng.random() < 0.5))
                for before, then in ends if rng.random() < 0.5 else ():
                    if w._call.endswith(before):
                        scores[vocab.pieces.index(then)] += 9
                started = time.perf_counter()
                tokens = w.forced() or [w.pick(scores, Sampling(temperature=1.0, top_p=1.0, top_k=0, seed=n))]
                for token in tokens:
                    w.take(token)
                spent, at = spent + time.perf_counter() - started, at + 1
            if w.calls:
                break
        yield {"call": w.calls[0], "text": w._call.decode(), "told": w.sent["tool"]}, 1000 * spent / at, w.searches


def unreadable(call: dict) -> str | None:
    """What is wrong with a call."""
    tool = next((t for t in TOOLS if t["name"] == call["call"]["name"]), None)
    if tool is None or call["told"] != call["call"]["name"] + "\n":
        return "no such tool"
    schema = tool.get("parameters", {"type": "object", "properties": {}})
    arguments = json.loads(json.dumps(call["call"]["arguments"], ensure_ascii=False, allow_nan=False).encode().decode())
    if arguments != call["call"]["arguments"]:
        return "does not come back from JSON"
    return None if Tool.of(tool).schemas.fits(arguments, schema) else "does not fit the schema"


def main(count: int) -> int:
    failed = 0
    for title, family in FAMILIES.items():
        names, times, searches, bad = Counter(), [], 0, []
        for call, ms, searched in written(family, count):
            names[call["call"]["name"]] += 1
            times.append(ms)
            searches += searched
            if why := unreadable(call):
                bad.append((why, call))
        failed += len(bad)
        print(f"{title}: {count} calls, {len(bad)} unreadable, {statistics.median(times):.3f} ms per token (median; the slowest call {max(times):.2f}), "
              f"{searches} searches of the whole vocabulary; {dict(names)}", flush=True)
        for why, call in bad[:5]:
            print("  ", why, call)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 10_000))
