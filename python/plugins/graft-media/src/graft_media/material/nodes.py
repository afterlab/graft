"""Make, Split, Save, Load and Preview material. The app draws the material (a sphere, a plane or a cube)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit.images import rgb_of
from graft_core.toolkit.saving import safe_prefix
from graft_media import sinks
from graft_media.material import folder
from graft_media.material.value import CONVENTIONS, KIND, MAX_TILING, Material

MATERIAL = f"Opaque<{KIND}>"
MATERIAL_FILE = f"File<{folder.MIME}>"
#: A map that is not given: a flat surface, half rough, unoccluded, at the middle height.
DEFAULTS = {"normal": (0.5, 0.5, 1.0), "height": 0.5, "roughness": 0.5, "ao": 1.0}


def _one(image: torch.Tensor, name: str) -> torch.Tensor:
    rgb = rgb_of(image).float().cpu()
    if rgb.shape[0] != 1:
        raise g.UserError(f"a material takes one picture per map, {name} has a batch of {rgb.shape[0]}")
    return rgb[0]


def _sized(t: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """[H, W, C] resized to the base colour's size."""
    if tuple(t.shape[:2]) == size:
        return t
    out = torch.nn.functional.interpolate(t.permute(2, 0, 1)[None], size=size, mode="bilinear", align_corners=False, antialias=True)
    return out[0].permute(1, 2, 0)


@g.node(
    id="MakeMaterial",
    version="1.0",
    title="Make material",
    category="image/io",
    keywords=["pbr", "maps to material", "texture set", "normal map", "roughness", "combine maps"],
    description="Put a PBR material together from its maps. Only the base colour is needed: a map that is not given is flat, "
                "half rough (0.5), unoccluded, at the middle height and not metal. The other maps are resized to the base "
                "colour's size; a grey map is the mean of the picture's channels.",
    inputs=[
        In("base_color", "Image", label="Base colour"),
        In("normal", "Image", optional=True, description="Tangent-space normal map."),
        In("height", "Image", optional=True, description="Height (saved as 16-bit)."),
        In("roughness", "Image", optional=True),
        In("ao", "Image", optional=True, label="AO", description="Ambient occlusion."),
        In("metallic", "Image", optional=True),
        In("normal_convention", "String", default="opengl", choices=list(CONVENTIONS),
           description="Which way the normal map's green points: up the picture (OpenGL, glTF, Blender) or down (DirectX, Unreal)."),
        In("tiling", "Int", default=1, min=1, max=MAX_TILING, description="How often the material repeats across a surface."),
    ],
    outputs=[Out("material", MATERIAL)],
    device="cpu",
)
def make_material(ctx: g.Context, *, base_color, normal=None, height=None, roughness=None, ao=None, metallic=None,
                  normal_convention, tiling) -> dict:
    base = _one(base_color, "base colour")
    size = (base.shape[0], base.shape[1])
    maps = {"basecolor": base}
    for name, image in (("normal", normal), ("height", height), ("roughness", roughness), ("ao", ao), ("metallic", metallic)):
        if image is None:
            if name != "metallic":
                value = torch.tensor(DEFAULTS[name])
                maps[name] = value.expand(*size, 3).clone() if name == "normal" else torch.full(size, float(value))
            continue
        t = _sized(_one(image, name), size)
        maps[name] = t if name == "normal" else t.mean(dim=2)
    return {"material": Material(maps, normal_convention, tiling)}


@g.node(
    id="SplitMaterial",
    version="1.0",
    title="Split material",
    category="image/io",
    keywords=["pbr", "material to maps", "extract maps", "normal map", "roughness"],
    description="The maps of a material as pictures (grey maps in all three channels; metallic is black where the material "
                "has none), its normal convention and its tiling.",
    inputs=[In("material", MATERIAL)],
    outputs=[Out("base_color", "Image", label="Base colour"), Out("normal", "Image"), Out("height", "Image"), Out("roughness", "Image"),
             Out("ao", "Image", label="AO"), Out("metallic", "Image"), Out("normal_convention", "String"), Out("tiling", "Int")],
    device="cpu",
)
def split_material(ctx: g.Context, *, material: Material) -> dict:
    def picture(key: str) -> torch.Tensor:
        t = material.maps.get(key)
        if t is None:
            t = torch.zeros(material.height, material.width)
        return (t if t.ndim == 3 else t[..., None].expand(-1, -1, 3).contiguous())[None]

    return {"base_color": picture("basecolor"), "normal": picture("normal"), "height": picture("height"),
            "roughness": picture("roughness"), "ao": picture("ao"), "metallic": picture("metallic"),
            "normal_convention": material.normal_convention, "tiling": material.tiling}


def _numbered_folder(parent: Path, stem: str) -> Path:
    """A new folder `<stem>_NNNNN` under `parent`, numbered after the highest there."""
    parent.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(re.escape(stem) + r"_(\d+)")
    n = max((int(m.group(1)) for p in parent.iterdir() if (m := pattern.match(p.name))), default=0)
    while True:
        n += 1
        out = parent / f"{stem}_{n:05}"
        try:
            out.mkdir()
            return out
        except FileExistsError:
            continue


def _emit(ctx: g.Context, material: Material, files: list[Path], role: str | None = None) -> g.FileValue:
    meta: dict = {"mime": folder.MIME, "width": material.width, "height": material.height, "files": [p.name for p in files[1:]]}
    if role:
        meta["role"] = role
    return ctx.emit_file(files[0], folder.MIME, meta=meta)


@g.node(
    id="SaveMaterial",
    version="1.0",
    title="Save material",
    category="image/io",
    keywords=["export material", "save pbr", "write texture set", "material.json"],
    description="Write a material to a folder `<prefix>_NNNNN` in the output folder: `_basecolor.png`, `_normal.png`, "
                "`_height.png` (16-bit), `_roughness.png`, `_ao.png`, `_metallic.png` when it has one, and `material.json` "
                "naming them and their conventions.",
    inputs=[
        In("material", MATERIAL),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        sinks.SAVE_FOLDER,
    ],
    outputs=[Out("file", MATERIAL_FILE)],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_material(ctx: g.Context, *, material: Material, filename_prefix, folder="") -> dict:
    return _save(ctx, material, filename_prefix)


def _save(ctx: g.Context, material: Material, filename_prefix: str) -> dict:
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("SaveMaterial is an output node; the host gave it no output folder")
    sub, stem = safe_prefix(filename_prefix, sink.filename_prefix or "graft")
    out = Path(sink.output_dir)
    target = _numbered_folder(out / sub if sub else out, stem)
    try:
        files = folder.write(material, target, target.name)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return {"file": _emit(ctx, material, files)}


@g.node(
    id="LoadMaterial",
    version="1.0",
    title="Load material",
    category="image/io",
    keywords=["open material", "import pbr", "material.json", "texture set"],
    description="Open a saved material: its `material.json`, with the maps beside it.",
    inputs=[In("file", MATERIAL_FILE, extensions=["json"])],
    outputs=[Out("material", MATERIAL)],
    device="cpu",
)
def load_material(ctx: g.Context, *, file) -> dict:
    return {"material": folder.read(Path(file.path))}


@g.node(
    id="PreviewMaterial",
    version="1.0",
    title="Preview material",
    category="preview",
    keywords=["show material", "material ball", "pbr viewer", "tiling"],
    description="Show a material in the viewer: on a sphere, a plane or a cube, with the light and the object turned, tiled "
                "1 to 3 times, or one map alone, and save its maps. Nothing is written to the output folder.",
    inputs=[In("material", MATERIAL)],
    outputs=[Out("file", MATERIAL_FILE)],
    device="cpu",
    cache="none",
    output_node=True,
    writes="session",
)
def preview_material(ctx: g.Context, *, material: Material) -> dict:
    target = ctx.temp_path("")
    target.mkdir(parents=True, exist_ok=True)
    return {"file": _emit(ctx, material, folder.write(material, target, "material"), role="preview")}
