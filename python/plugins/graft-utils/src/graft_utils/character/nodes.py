"""Character nodes: Character (read a card) and Save Character (write one)."""

from __future__ import annotations

import json
from pathlib import Path

import graft as g
from graft import In, Out

from graft_core.image.load import load_frames
from graft_core.image.save import Written, next_path
from graft_core.image.tensors import rgb_of, to_pil
from graft_utils.character.card import CARD_FILE, Card, folder_name, read_card, split_words

JSON_EXT = ["json"]


@g.node(
    id="Character", version="1.0", title="Character",
    category="text/character",
    keywords=["character card", "persona", "reference images", "trigger words", "lora"],
    description="Read a character card: pick its character.json (a card is a folder with that file and its reference images). "
                "Gives the name, description, trigger words, the reference images (a list, and the first one on its own) and the "
                "card's LoRA file name with its strength. `prompt` is your own prompt (optional) with the trigger words and the "
                "description put in front, ready for a text encoder. Make cards with Save Character or by hand.",
    inputs=[
        In("card", "File<application/json>", widget=g.w.file(*JSON_EXT), extensions=JSON_EXT, description="The card's character.json."),
        In("prompt", "String", default="", multiline=True, optional=True, description="Your prompt; the character is added in front."),
    ],
    outputs=[
        Out("prompt", "String"), Out("name", "String"), Out("description", "String"), Out("trigger_words", "String"),
        Out("images", "List<Image>", label="reference images"), Out("image", "Image", label="first reference"),
        Out("lora", "String", label="LoRA file"), Out("lora_strength", "Float", label="LoRA strength"),
    ],
    device="cpu",
)
def character(ctx: g.Context, *, card, prompt="") -> dict:
    path = Path(card.path)
    c = read_card(path)
    images = []
    for name in c.images:
        file = path.parent / name
        if not file.is_file():
            raise g.UserError(f"{c.name}: the reference image {name} is missing from the card folder")
        images.append(g.ImageValue(load_frames(file)[0][:1]))
    words = ", ".join(c.trigger_words)
    head = ", ".join(s for s in (words, c.description) if s)
    text = ", ".join(s for s in (head, (prompt or "").strip()) if s)
    if not images:
        raise g.UserError(f"{c.name}: the card lists no reference images")
    ctx.log.info("character %s: %d reference image(s)%s", c.name, len(images), f", LoRA {c.lora}" if c.lora else "")
    out = {"prompt": text, "name": c.name, "description": c.description, "trigger_words": words, "images": images,
            "lora": c.lora, "lora_strength": c.lora_strength}
    out["image"] = images[0]
    return out


@g.node(
    id="SaveCharacter", version="1.0", title="Save character",
    category="text/character",
    keywords=["character card", "write card", "persona"],
    description="Write a character card: a folder named after the character inside `folder`, holding character.json and the "
                "reference images as PNG files. Saving again under the same name replaces its card and images (in a folder "
                "set here, only those Graft wrote). Pick the resulting character.json in a Character node.",
    inputs=[
        In("folder", "String", default="", widget=g.w.folder(),
           description="The folder that holds your character cards. Empty: the outputs folder. A relative folder is inside it, and a "
                       "missing one is made."),
        In("name", "String", default=""),
        In("description", "String", default="", multiline=True),
        In("trigger_words", "String", default="", multiline=True, label="trigger words", description="Separated by commas or new lines."),
        In("lora", "String", default="", description="File name of the character's LoRA (leave empty for none)."),
        In("lora_strength", "Float", default=1.0, min=-4.0, max=4.0, step=0.05, label="LoRA strength", widget=g.w.slider()),
        In("images", "Image", optional=True, label="reference images"),
    ],
    outputs=[Out("card", "File<application/json>")],
    device="cpu", cache="none", output_node=True,
)
def save_character(ctx: g.Context, *, folder, name, description, trigger_words, lora, lora_strength, images=None) -> dict:
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("Save character is an output node; the host gave it no output folder")
    folder_path = Path(sink["output_dir"]) / folder_name(name)
    folder_path.mkdir(parents=True, exist_ok=True)
    target, old = folder_path / CARD_FILE, list(folder_path.glob("ref_*.png"))
    ours = Written(ctx, folder)
    ours.check([target, *old])
    for path in old:
        path.unlink()
    files = []
    if images is not None:
        for frame in rgb_of(images):
            ctx.check_cancelled()
            path = next_path(folder_path, "ref", "png")
            to_pil(frame).save(path, format="PNG")
            ours.add(path)
            files.append(path.name)
    c = Card(name=name.strip(), description=description.strip(), trigger_words=split_words(trigger_words),
             lora=lora.strip(), lora_strength=float(lora_strength), images=files)
    ours.add(target)
    target.write_text(json.dumps(c.to_json(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ctx.log.info("saved the character card %s with %d reference image(s)", target, len(files))
    return {"card": ctx.emit_file(target, "application/json", meta={"name": c.name, "images": len(files)})}
