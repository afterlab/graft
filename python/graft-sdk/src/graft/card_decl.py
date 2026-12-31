"""The cards of the model library: `g.declare_card(...)` or `[[tool.graft.cards]]`, written to the manifest's `cards` (contract:
docs/contracts/plugin-manifest.md §2). A card is one model as a person looks for it, with its declared files (`graft.model_decl`) as
versions:

    [[tool.graft.cards]]
    id = "tiny-depth"                        # unique in the plugin
    title = "Tiny Depth"
    maker = "Example Lab"                    # who made the model
    section = "control"                      # one of SECTIONS
    summary = "Shows how far away each part of a picture is"     # one line of at most 72 characters: what it is good for
    tags = ["depth"]                         # optional: more words people search for
    versions = [                             # the best first; a pair of files is in the same order in every version
        { label = "large", models = ["tiny-depth-large"] },
        { label = "small", models = ["tiny-depth-small"] },
        { label = "metric", models = ["tiny-depth-metric"], by_hand = true },   # never recommended: older, or for another job
    ]
    extras = ["tiny-depth-lora"]             # optional: more to download for it
    template = "tiny-depth-map"              # optional: the workflow of Graft that "Try it" opens

`models` and `extras` are ids of declared models of the plugin; `"graft.core/clip-l"` names one of another plugin. What else the template
needs (a text encoder, a VAE) is not written here: Graft reads it from the template. Every rule here is an error for `graft check`; the
app reads past a card it cannot use and lists the plugin's models without it.
"""

from __future__ import annotations

import re
from typing import Any

from graft.model_decl import DeclError

SECTIONS = ("pictures", "video", "music", "speech", "language", "upscale", "control", "3d")
SUMMARY_LENGTH = 72
KEYS = {"id", "title", "maker", "section", "summary", "tags", "versions", "extras", "template", "pick"}
VERSION_KEYS = {"label", "models", "by_hand"}
_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,95}$")
_MODEL = re.compile(r"^([a-z][a-z0-9_]*(\.[a-z0-9_]+)+/)?[a-z0-9][a-z0-9._-]{0,95}$")


def _line(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip() and "\n" not in value


def _ids(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) and _MODEL.match(v) for v in value) and len(set(value)) == len(value)


def _no_unknown(at: str, table: dict[str, Any], known: set[str]) -> None:
    if unknown := set(table) - known:
        raise DeclError(f"{at} has unknown keys {', '.join(sorted(unknown))}")


def _version(at: str, version: Any) -> dict[str, Any]:
    if not isinstance(version, dict) or not _line(version.get("label")):
        raise DeclError(f"{at}: each version is a table with a label, as in {{ label = \"int8\", models = [\"my-model-int8\"] }}")
    at = f"{at}: version {version['label']!r}"
    _no_unknown(at, version, VERSION_KEYS)
    if not _ids(version.get("models")) or not version["models"]:
        raise DeclError(f"{at}: models lists the ids of the declared models it is made of")
    return {"label": version["label"], "models": version["models"], **({"by_hand": True} if version.get("by_hand") else {})}


def cards(tool: dict[str, Any], declared: list[dict[str, Any]], where: str) -> list[dict[str, Any]]:
    """The manifest's `cards` from `[[tool.graft.cards]]`, checked against the plugin's declared models."""
    decls = tool.get("cards", [])
    if not isinstance(decls, list) or not all(isinstance(c, dict) for c in decls):
        raise DeclError(f"{where}: [[tool.graft.cards]] must be an array of tables")
    known = {m["id"] for m in declared}
    out: list[dict[str, Any]] = []
    card_of: dict[str, str] = {}
    for i, card in enumerate(decls):
        cid = card.get("id")
        if not isinstance(cid, str) or not _ID.match(cid) or any(c["id"] == cid for c in out):
            raise DeclError(f"{where}: [[tool.graft.cards]] entry {i}: id must be unique, lower-case letters, digits, '.', '_' or '-'")
        at = f"{where}: card {cid}"
        _no_unknown(at, card, KEYS)
        for key in ("title", "maker", "summary"):
            if not _line(card.get(key)):
                raise DeclError(f"{at}: {key} is one line of text")
        if len(card["summary"]) > SUMMARY_LENGTH:
            raise DeclError(f"{at}: summary has {len(card['summary'])} characters, more than {SUMMARY_LENGTH}")
        if card.get("section") not in SECTIONS:
            raise DeclError(f"{at}: section is one of {', '.join(SECTIONS)}")
        tags, extras = card.get("tags", []), card.get("extras", [])
        if not isinstance(tags, list) or not all(_line(t) for t in tags):
            raise DeclError(f"{at}: tags is a list of words")
        if not _ids(extras):
            raise DeclError(f"{at}: extras lists ids of declared models")
        if "template" in card and not _line(card["template"]):
            raise DeclError(f"{at}: template is the name of a workflow")
        if not isinstance(card.get("versions"), list) or not card["versions"]:
            raise DeclError(f"{at}: versions lists what can be downloaded, at least one")
        versions = [_version(at, v) for v in card["versions"]]
        if len({v["label"] for v in versions}) < len(versions):
            raise DeclError(f"{at}: two versions have the same label")
        if all(v.get("by_hand") for v in versions):
            raise DeclError(f"{at}: one version has to be recommended, so not all are by_hand")
        for model in dict.fromkeys(m for v in versions for m in v["models"]):
            if card_of.setdefault(model, cid) != cid:
                raise DeclError(f"{at}: {model} is a version of the card {card_of[model]} already")
        for model in [*(m for v in versions for m in v["models"]), *extras]:
            if "/" not in model and model not in known:
                raise DeclError(f"{at} names {model!r}, which is no declared model of this plugin")
        out.append({"id": cid, "title": card["title"], "maker": card["maker"], "section": card["section"], "summary": card["summary"],
                    **({"tags": tags} if tags else {}), "versions": versions, **({"extras": extras} if extras else {}),
                    **({"template": card["template"]} if "template" in card else {}), **({"pick": True} if card.get("pick") else {})})
    return out
