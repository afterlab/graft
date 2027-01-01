"""LoraStack and PromptLoras (node-catalog.md 4.5): several LoRAs from one node, each applied exactly as one Load LoRA
node in a chain would apply it, so a stack equals the chain it replaces (same patches, same patched key)."""

from __future__ import annotations

import json
from typing import Any

import graft as g
from graft import In, Out

from graft_core.loras.nodes import load_lora
from graft_core.loras.stack.sidecar import trigger_words
from graft_core.loras.stack.tags import find_tags, name_keys, strip_tags

STRENGTH = {"min": -4.0, "max": 4.0, "step": 0.05}
ROWS = g.w.rows(
    g.w.row_toggle("on", label="On"),
    g.w.row_model("lora", "lora", label="LoRA"),
    g.w.row_number("model_strength", default=1.0, label="Model", **STRENGTH),
    g.w.row_number("clip_strength", default=1.0, label="Text encoder", **STRENGTH),
    files="loras",
)
APPLY = In("apply", "String", default="auto", choices=["auto", "side_path"], advanced=True,
           description="auto merges into fp16 / bf16 weights and uses a side path on quantised ones; side_path never "
                       "touches the base weights.")


def _rows(text: str) -> list[dict[str, Any]]:
    if not text or not text.strip():
        return []
    try:
        rows = json.loads(text)
    except ValueError as err:
        raise g.UserError(f"rows is not a JSON list of rows: {err}") from err
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise g.UserError("rows must be a JSON list of row objects")
    return rows


def _number(row: dict[str, Any], key: str) -> float:
    v = row.get(key, 1.0)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise g.UserError(f"row {key} must be a number, got {v!r}")
    return float(v)


def _refs(items: list[Any] | None) -> list[g.ModelFileRef]:
    """The files of a list input (an inline list of resolved references, as `run_node` passes it, is read too)."""
    from pathlib import Path

    out = []
    for item in items or []:
        if isinstance(item, dict) and item.get("path"):
            item = g.ModelFileRef(path=Path(item["path"]), sha256=item.get("sha256"), name=item.get("name", ""),
                                  kind=item.get("kind", "lora"), arch=item.get("arch"))
        if not isinstance(item, g.ModelFileRef):
            raise g.UserError("loras must be a list of LoRA files")
        out.append(item)
    return out


def _same(ref: Any, file: g.ModelFileRef) -> bool:
    if not isinstance(ref, dict):
        return False
    if ref.get("sha256") and file.sha256:
        return ref["sha256"] == file.sha256
    return str(ref.get("name", "")) == file.name


def pair(rows: list[dict[str, Any]], files: list[g.ModelFileRef]) -> list[tuple[g.ModelFileRef, dict[str, Any]]]:
    """Each file with its row. Rows that name their LoRA (what Graft writes) pair in order with the files, which must be
    the same files; rows without a `lora` key (a hand-written graph) give the settings of the file at their position,
    and files past the last row use the defaults (on, strengths 1)."""
    if any("lora" in r for r in rows):
        named = [r for r in rows if r.get("lora")]
        if len(named) != len(files) or not all(_same(r["lora"], f) for r, f in zip(named, files)):
            raise g.UserError(f"the rows name {len(named)} LoRA file(s) but the loras input holds {len(files)} other "
                              "or differently ordered files: pick the LoRAs again in the stack, or list the rows' files "
                              "in loras in row order")
        return list(zip(files, named))
    return [(f, rows[i] if i < len(rows) else {}) for i, f in enumerate(files)]


def apply_all(ctx: g.Context, model: g.ModelHandle, clip: g.ModelHandle | None, items, apply: str):
    """Chains `load_lora` over (file, model strength, clip strength); rows that change nothing are skipped. Returns the
    model, the clip and the files that were applied."""
    used = []
    for file, sm, sc in items:
        if sm == 0.0 and (clip is None or sc == 0.0):
            continue
        out = load_lora(ctx, model=model, clip=clip, lora=file, strength_model=sm, strength_clip=sc, apply=apply)
        model, clip = out["model"], out["clip"]
        used.append(file)
    return model, clip, used


def _words(ctx: g.Context, files: list[g.ModelFileRef]) -> list[str]:
    out: list[str] = []
    for f in files:
        for w in trigger_words(ctx.resolve_model(f)):
            if not any(o.lower() == w.lower() for o in out):
                out.append(w)
    return out


@g.node(
    id="LoraStack",
    version="1.0",
    title="LoRA stack",
    category="loaders/lora",
    keywords=["Power Lora Loader", "lora stack", "multiple loras", "LoraLoaderStack"],
    description="Several LoRAs on one node: add, remove and reorder rows, each with an on switch and its own model and "
                "text encoder strengths. Applied in row order exactly like a chain of Load LoRA nodes (every family and LoRA "
                "format Load LoRA takes); a row that is off, or has both strengths at 0, changes nothing. Trigger words "
                "lists the trigger words of the LoRAs applied (from their sidecar files and file metadata). In a "
                "hand-written graph, list the files in loras (in row order) and give rows as a JSON list of "
                "{lora, on, model_strength, clip_strength} objects.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("clip", "Clip<A>", label="Text encoder", optional=True, description="Leave empty to patch the model only."),
        In("rows", "String", label="LoRAs", default="[]", widget=ROWS, const_only=True),
        In("loras", "List<ModelFile<lora>>", label="LoRA files", optional=True, advanced=True,
           description="The files of the rows that name a LoRA, in row order (Graft keeps this in step with rows)."),
        APPLY,
    ],
    outputs=[Out("model", "Model<A>"), Out("clip", "Clip<A>", label="Text encoder"),
             Out("trigger_words", "List<String>", label="Trigger words")],
    device="cpu",
    models=["model", "clip"],
)
def lora_stack(ctx: g.Context, *, model: g.ModelHandle, clip: g.ModelHandle | None, rows: str,
               loras: list[g.ModelFileRef] | None, apply: str) -> dict:
    items = []
    for file, row in pair(_rows(rows), _refs(loras)):
        if row.get("on", True) is False:
            continue
        items.append((file, _number(row, "model_strength"), _number(row, "clip_strength")))
    model, clip, used = apply_all(ctx, model, clip, items, apply)
    return {"model": model, "clip": clip, "trigger_words": _words(ctx, used)}


def match(tag_name: str, files: list[g.ModelFileRef]) -> g.ModelFileRef | None:
    want = tag_name.replace("\\", "/").lower()
    found = [f for f in files if want in name_keys(f.name) or want in name_keys(f.path.name)]
    return found[0] if found else None


@g.node(
    id="PromptLoras",
    version="1.0",
    title="Prompt LoRAs",
    category="loaders/lora",
    keywords=["lora tags", "<lora:", "a1111 lora", "prompt lora", "LoraTagLoader"],
    description="Applies the <lora:name:weight> tags of a prompt (also <lora:name:model_weight:clip_weight>) and "
                "outputs the prompt without them, for the text encoder. A tag names a file of LoRA files by its file "
                "name without the extension; Graft adds the files of the tags you type to that list. Each LoRA is "
                "applied like a Load LoRA node, in tag order.",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"),
        In("clip", "Clip<A>", label="Text encoder", optional=True, description="Leave empty to patch the model only."),
        In("text", "String", label="Prompt", default="", multiline=True, widget=g.w.prompt()),
        In("loras", "List<ModelFile<lora>>", label="LoRA files", optional=True,
           widget=g.w.rows(g.w.row_model("lora", "lora", label="LoRA"), tags_from="text")),
        APPLY,
    ],
    text_through={"text": "text"},
    outputs=[Out("model", "Model<A>"), Out("clip", "Clip<A>", label="Text encoder"), Out("text", "String", label="Prompt")],
    device="cpu",
    models=["model", "clip"],
)
def prompt_loras(ctx: g.Context, *, model: g.ModelHandle, clip: g.ModelHandle | None, text: str,
                 loras: list[g.ModelFileRef] | None, apply: str) -> dict:
    files = _refs(loras)
    try:
        tags = find_tags(text)
    except ValueError as err:
        raise g.UserError(str(err)) from err
    items = []
    for tag in tags:
        file = match(tag.name, files)
        if file is None:
            names = ", ".join(f.name for f in files) or "none"
            raise g.UserError(f"{tag.text}: no file named {tag.name!r} in LoRA files (it holds {names}); pick the "
                              "LoRA there, or install it and type the tag again")
        items.append((file, tag.model_strength, tag.clip_strength))
    model, clip, _ = apply_all(ctx, model, clip, items, apply)
    return {"model": model, "clip": clip, "text": strip_tags(text)}
