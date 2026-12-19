"""Caption (Florence-2), TagImage (WD EVA02 tagger) and SaveText (text files and caption sidecars)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.family.descriptor import file_identity
from graft_core.image.save import SAVE_FOLDER, Written, next_numbered, safe_prefix
from graft_core.text.generation.nodes import frames

DEVICES = ["auto", "gpu", "cpu"]
CAPTION_TASKS = ["caption", "detailed_caption", "more_detailed_caption", "object_detection", "dense_region_caption", "region_proposal",
                 "ocr", "ocr_with_region", "phrase_grounding", "open_vocabulary_detection", "region_to_category",
                 "region_to_description", "region_to_ocr"]

# Registry badges of the two releases (plugin header rules), so a model slot of these nodes finds its file.
g.model_rule("annotator", subtype="florence2", description="Florence-2 (DaViT vision tower and BART text decoder)",
             tensors=[{"name": "image_projection"}, {"name": "vision_tower.blocks.0.0.channel_block.channel_attn.fn.qkv.weight"},
                      {"name": "language_model.model.decoder.layers.0.self_attn.k_proj.weight"}])
g.model_rule("annotator", subtype="wd_tagger", description="WD EVA02 large tagger (tag classifier)",
             tensors=[{"name": "patch_embed.proj.weight", "shape": [1024, 3, 14, 14]}, {"name": "blocks.0.mlp.fc1_g.weight"},
                      {"name": "head.weight", "shape": [None, 1024]}])


def _device(ctx: g.Context, choice: str) -> torch.device:
    if choice not in DEVICES:
        raise g.UserError(f"device must be one of {DEVICES}, got {choice!r}")
    have = ctx.device is not None and torch.device(ctx.device).type != "cpu"
    if choice == "cpu" or (choice == "auto" and not have):
        return torch.device("cpu")
    if not have:
        raise g.UserError("device is gpu but this worker has no GPU; use auto or cpu")
    return torch.device(ctx.device)


def _entry(ctx: g.Context, ref: g.ModelFileRef, tag: str, build: Any, dev: torch.device, residency: str):
    """The model-manager entry of a helper model file (built on first use, kept, moved and offloaded like every model)."""
    path = Path(ctx.resolve_model(ref))
    if not path.is_file():
        raise g.UserError(f"model file {ref.name or path.name} was not found")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    key = f"graft.core.{tag}:{file_identity(ref, path)}:{dtype}"

    def load() -> Any:
        try:
            return build(path, dtype)
        except (ValueError, FileNotFoundError, KeyError) as err:
            raise g.ModelLoadError(f"{ref.name or path.name}: {err}") from err

    return ctx.models.get(key, load=load, label=ref.name or path.name, arch=tag, residency=residency)


@g.node(
    id="Caption",
    version="1.1",
    title="Caption (Florence-2)",
    category="text/llm",
    keywords=["florence", "florence-2", "caption", "ocr", "object detection", "grounding", "image to text"],
    description="Caption, detect objects or read text with Microsoft's Florence-2 (MIT). Pick the model.safetensors of a Florence-2 "
                "release; its config.json and tokenizer files must sit beside it. Tasks without input: caption, detailed and "
                "more detailed captions, object detection, dense region caption, region proposal, OCR, OCR with regions. Tasks with "
                "a text input: phrase grounding (a caption), open-vocabulary detection (what to find). Region tasks take a box "
                "as x1,y1,x2,y2 pixels. Boxes come out as text lines and as JSON (pixels).",
    inputs=[
        In("model", "ModelFile<annotator>", widget=g.w.model("annotator", "florence2"), description="The Florence-2 model.safetensors."),
        In("images", "Image"),
        In("task", "String", default="detailed_caption", choices=CAPTION_TASKS),
        In("text", "String", default="", multiline=True, description="Phrase, caption or box for the tasks that take one."),
        In("max_new_tokens", "Int", default=1024, min=8, max=4096, advanced=True),
        In("num_beams", "Int", default=3, min=1, max=8, advanced=True, description="Beam search width; 1 is greedy and faster."),
        In("device", "String", default="auto", choices=DEVICES, advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("texts", "List<String>", label="Texts"), Out("text", "String", label="First text"),
             Out("data", "String", label="JSON (boxes and labels per image)")],
    device="gpu", models=["model"],
)
def caption(ctx: g.Context, *, model: g.ModelFileRef, images: Any, task: str = "detailed_caption", text: str = "", max_new_tokens: int = 1024,
            num_beams: int = 3, device: str = "auto", residency: str = "auto") -> dict:
    from graft_core.text.captioning import florence

    dev = _device(ctx, device)
    pics = frames(images)
    if not pics:
        raise g.UserError("Caption needs at least one image")
    if task not in florence.TASKS:
        raise g.UserError(f"task must be one of {CAPTION_TASKS}, got {task!r}")
    entry = _entry(ctx, model, "florence", florence.load, dev, residency)
    texts: list[str] = []
    data: list[dict[str, Any]] = []
    with ctx.models.use(entry, device=dev):
        for i, pic in enumerate(pics):
            ctx.check_cancelled()
            ctx.progress(i, len(pics), "caption")
            try:
                result = entry.module.run(pic.detach().cpu(), task, text, max_new_tokens=max_new_tokens, num_beams=num_beams,
                                          cancel=ctx.check_cancelled)
            except ValueError as err:
                raise g.UserError(str(err)) from err
            texts.append(result["text"])
            data.append({"boxes": result["boxes"], "labels": result["labels"]})
    ctx.progress(len(pics), len(pics), "caption")
    return {"texts": texts, "text": texts[0], "data": json.dumps(data)}


@g.node(
    id="TagImage",
    version="1.1",
    title="Tag image (WD tagger)",
    category="text/llm",
    keywords=["tagger", "wd14", "wd tagger", "danbooru", "booru tags", "eva02", "caption"],
    description="Booru-style tags of a picture with the WD EVA02 large tagger v3 (Apache-2.0). Pick its model.safetensors; "
                "selected_tags.csv must sit beside it. Tags above the general threshold, and character tags above the character "
                "threshold, come out most likely first as a comma-separated line (a training caption), with the rating.",
    inputs=[
        In("model", "ModelFile<annotator>", widget=g.w.model("annotator", "wd_tagger"), description="The tagger's model.safetensors."),
        In("images", "Image"),
        In("general_threshold", "Float", default=0.35, min=0.0, max=1.0, step=0.01),
        In("character_threshold", "Float", default=0.85, min=0.0, max=1.0, step=0.01),
        In("exclude", "String", default="", multiline=True, advanced=True, description="Tags to leave out, one per line or comma-separated."),
        In("underscores", "Bool", default=False, widget=g.w.toggle(), advanced=True, description="Keep underscores in tags (long_hair, not long hair)."),
        In("prefix", "String", default="", advanced=True, description="Text put in front of the tag line (a trigger word)."),
        In("device", "String", default="auto", choices=DEVICES, advanced=True),
        g.residency_input(),
    ],
    outputs=[Out("texts", "List<String>", label="Tag lines"), Out("text", "String", label="First tag line"),
             Out("rating", "String", label="Rating of the first image")],
    device="gpu", models=["model"],
)
def tag_image(ctx: g.Context, *, model: g.ModelFileRef, images: Any, general_threshold: float = 0.35, character_threshold: float = 0.85,
              exclude: str = "", underscores: bool = False, prefix: str = "", device: str = "auto", residency: str = "auto") -> dict:
    from graft_core.text.captioning import tagger

    dev = _device(ctx, device)
    pics = frames(images)
    if not pics:
        raise g.UserError("TagImage needs at least one image")
    skip = {s.strip() for s in re.split(r"[\n,]", exclude) if s.strip()}
    entry = _entry(ctx, model, "tagger", tagger.load, dev, residency)
    lines: list[str] = []
    ratings: list[str] = []
    with ctx.models.use(entry, device=dev):
        net = entry.module
        for i, pic in enumerate(pics):
            ctx.check_cancelled()
            ctx.progress(i, len(pics), "tag")
            picked = tagger.select(net.tags, net.probabilities(pic.detach().cpu()), general_threshold, character_threshold,
                                   underscores=underscores, exclude=skip)
            body = ", ".join(picked["tags"])
            lines.append(f"{prefix.strip()}, {body}" if prefix.strip() and body else (prefix.strip() or body))
            ratings.append(picked["rating"])
    ctx.progress(len(pics), len(pics), "tag")
    return {"texts": lines, "text": lines[0], "rating": ratings[0]}


_SEGMENT = re.compile(r"[^A-Za-z0-9._ -]+")
MODES = ["overwrite", "append"]


def sidecar_paths(files: list[Any]) -> list[Path]:
    """The `.txt` beside each saved file: same folder, same stem."""
    return [Path(f.path).with_suffix(".txt") for f in files]


def write_text(path: Path, text: str, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "append" and path.exists():
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(("\n" if path.stat().st_size and not _ends_with_newline(path) else "") + text + "\n")
    else:
        path.write_text(text + "\n", encoding="utf-8", newline="\n")


def _ends_with_newline(path: Path) -> bool:
    with open(path, "rb") as f:
        f.seek(-1, 2)
        return f.read(1) == b"\n"


@g.node(
    id="SaveText",
    version="1.0",
    title="Save text",
    category="text/io",
    keywords=["save text", "caption file", "sidecar", "txt", "write text", "training caption"],
    description="Write text to .txt files. With the saved files of Save image connected, each text goes beside its image with the same "
                "name (image_00001.png -> image_00001.txt), the caption sidecar training tools read; the first text is used for every "
                "image when there is only one; with a folder set they go there, under the images' names. Without files, the texts are "
                "written to the output folder as <prefix>_NNNNN.txt. overwrite replaces an existing file (in a folder set here, "
                "only one Graft wrote); append adds the text as a new line.",
    inputs=[
        In("texts", "List<String>", optional=True, description="One text per image (Describe, Caption and Tag image give this)."),
        In("text", "String", default="", multiline=True, optional=True, description="One text, used when texts is not connected."),
        In("files", "List<File<image/*>>", optional=True, description="Saved images (Save image's files): the text files go beside them."),
        In("filename_prefix", "String", default="graft_text", description="Name and optional sub-folders for texts without images."),
        SAVE_FOLDER,
        In("mode", "String", default="overwrite", choices=MODES),
    ],
    outputs=[Out("files", "List<File<text/plain>>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_text(ctx: g.Context, *, texts: Any = None, text: str = "", files: Any = None, filename_prefix: str = "graft_text",
              folder: str = "", mode: str = "overwrite") -> dict:
    if mode not in MODES:
        raise g.UserError(f"mode must be one of {MODES}, got {mode!r}")
    items = [str(t) for t in texts] if isinstance(texts, (list, tuple)) else ([str(texts)] if texts else [])
    if not items and text:
        items = [text]
    if not items:
        raise g.UserError("Save text needs text: connect texts or write one")
    saved = []
    images = [f for f in (files or []) if getattr(f, "path", None)]
    if images:
        if len(items) not in (1, len(images)):
            raise g.UserError(f"{len(items)} texts for {len(images)} images: give one text per image, or one text for all")
        paths = sidecar_paths(images)
        if (sink := ctx.sink()) and str(folder or "").strip():
            paths = [Path(sink.output_dir) / p.name for p in paths]
        ours = Written(ctx, folder)
        if mode == "overwrite":
            ours.check(paths)
        for i, path in enumerate(paths):
            ctx.check_cancelled()
            if not path.exists():
                ours.add(path)
            write_text(path, items[i if len(items) > 1 else 0], mode)
            saved.append(ctx.emit_file(path, "text/plain", meta={"index": i}))
        return {"files": saved}
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("Save text is an output node; the host gave it no output folder")
    sub, stem = safe_prefix(filename_prefix, sink.filename_prefix or "graft_text")
    folder = Path(sink.output_dir) / sub if sub else Path(sink.output_dir)
    for i, item in enumerate(items):
        ctx.check_cancelled()
        path = next_numbered(folder, f"{stem}_", "", "txt")
        write_text(path, item, "overwrite")
        saved.append(ctx.emit_file(path, "text/plain", meta={"index": i}))
    return {"files": saved}
