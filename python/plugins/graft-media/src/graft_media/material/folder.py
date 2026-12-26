"""A material on disk: `<name>_basecolor.png`, `_normal.png`, `_height.png` (16-bit), `_roughness.png`, `_ao.png`,
optionally `_metallic.png`, and a `material.json` naming them and their conventions."""

from __future__ import annotations

import json
from pathlib import Path

import graft as g
import numpy as np
import torch
from PIL import Image

from graft_media.material.value import COLOR_MAPS, CONVENTIONS, MAPS, MAX_SIDE, Material

FORMAT = "graft.material"
MIME = "application/vnd.graft.material+json"
JSON_NAME = "material.json"
MAX_JSON_BYTES = 64 * 1024


def _png(name: str, t: torch.Tensor) -> Image.Image:
    if name == "height":
        return Image.fromarray((t.numpy() * 65535.0 + 0.5).astype(np.uint16))
    return Image.fromarray((t.numpy() * 255.0 + 0.5).astype(np.uint8))


def write(material: Material, folder: Path, name: str) -> list[Path]:
    """Write the maps and `material.json` into `folder` (which exists); returns the files, the JSON first."""
    files, names = [], {}
    for key, t in material.maps.items():
        names[key] = f"{name}_{key}.png"
        path = folder / names[key]
        _png(key, t).save(path, "PNG", compress_level=4)
        files.append(path)
    # "format" comes first: the app tells a material from other JSON by the start of the file.
    doc = {"format": FORMAT, "version": 1, "name": name, "normal_convention": material.normal_convention,
           "tiling": material.tiling, "color_space": {"basecolor": "srgb"}, "maps": names}
    path = folder / JSON_NAME
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return [path, *files]


def _document(path: Path) -> dict:
    if not path.is_file():
        raise g.UserError(f"{path.name!r} does not exist")
    with path.open("rb") as f:
        data = f.read(MAX_JSON_BYTES + 1)
    try:
        doc = json.loads(data.decode("utf-8")) if len(data) <= MAX_JSON_BYTES else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        doc = None
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise g.UserError(f"{path.name!r} is not a Graft material (a material.json)")
    if doc.get("version") != 1:
        raise g.UserError(f"{path.name!r} is a newer material than this Graft reads")
    return doc


def _map(path: Path, key: str) -> torch.Tensor:
    if not path.is_file():
        raise g.UserError(f"the material's {key} map {path.name!r} does not exist")
    try:
        with Image.open(path) as image:
            if max(image.size) > MAX_SIDE:
                raise g.UserError(f"the {key} map is larger than {MAX_SIDE} px")
            if key in COLOR_MAPS:
                array, top = np.array(image.convert("RGB")), 255.0
            elif image.mode.startswith("I"):
                array, top = np.array(image), 65535.0
            else:
                array, top = np.array(image.convert("L")), 255.0
    except (OSError, Image.DecompressionBombError) as e:
        raise g.UserError(f"the material's {key} map {path.name!r} cannot be read: {e}") from e
    return torch.from_numpy(array.astype(np.float32) / top)


def read(path: Path) -> Material:
    """The material a `material.json` describes."""
    doc = _document(path)
    names = doc.get("maps")
    if not isinstance(names, dict):
        raise g.UserError(f"{path.name!r} names no maps")
    maps = {}
    for key in MAPS:
        name = names.get(key)
        if name is None:
            if key == "metallic":
                continue
            raise g.UserError(f"{path.name!r} names no {key} map")
        if not isinstance(name, str) or not name or name == ".." or any(c in name for c in "/\\:"):
            raise g.UserError(f"the {key} map of {path.name!r} is not a file name beside it")
        maps[key] = _map(path.parent / name, key)
    size = maps["basecolor"].shape[:2]
    for key, t in maps.items():
        if t.shape[:2] != size:
            raise g.UserError(f"the {key} map is {t.shape[1]} x {t.shape[0]}, the base colour {size[1]} x {size[0]}")
    convention = doc.get("normal_convention", CONVENTIONS[0])
    tiling = doc.get("tiling", 1)
    if not isinstance(tiling, int):
        raise g.UserError(f"the tiling of {path.name!r} is not a whole number")
    return Material(maps, convention, tiling)
