"""LoadImagesFromFolder: the images of a folder as lists (images of different sizes stay a list)."""

from __future__ import annotations

import random
import re
from pathlib import Path

import graft as g
import torch
from graft import In, Out
from PIL import ImageOps

from graft_core.image.load import _alpha, open_image
from graft_core.image.tensors import check_side, pil_to_tensor

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
SORTS = ["name", "natural", "mtime", "random"]


def _natural(path: Path):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", path.name)]


def list_images(folder: Path, pattern: str, sort: str, seed: int, recursive: bool) -> list[Path]:
    """The image files of `folder` matching `pattern`, in `sort` order."""
    if sort not in SORTS:
        raise g.UserError(f"sort must be one of {SORTS}, got {sort!r}")
    if not folder.is_dir():
        raise g.UserError(f"the folder {folder} does not exist")
    found = folder.rglob(pattern or "*") if recursive else folder.glob(pattern or "*")
    files = sorted((p for p in found if p.is_file() and p.suffix.lower() in EXTENSIONS), key=lambda p: str(p.relative_to(folder)).lower())
    if sort == "natural":
        files.sort(key=_natural)
    elif sort == "mtime":
        files.sort(key=lambda p: (p.stat().st_mtime, p.name.lower()))
    elif sort == "random":
        random.Random(seed).shuffle(files)
    return files


def load_first_frame(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """`(image [1, H, W, 3], mask [1, H, W])`; the mask is the image's transparency (transparent = selected), else empty."""
    img = ImageOps.exif_transpose(open_image(path).copy())
    check_side(*img.size, what=path.name)
    image = pil_to_tensor(img).unsqueeze(0)
    alpha = _alpha(img)
    mask = torch.zeros(image.shape[:3]) if alpha is None else 1.0 - torch.from_numpy(alpha).unsqueeze(0)
    return image, mask


@g.node(
    id="LoadImagesFromFolder",
    version="1.0",
    title="Load images from folder",
    category="image/io",
    keywords=["batch load", "folder", "directory", "load many images", "image sequence"],
    description="Read the images of a folder (PNG, JPEG, WebP, BMP, GIF, TIFF) as lists, one item per file, so downstream "
                "nodes run once per image. Images of different sizes stay a list. The masks mark transparent "
                "pixels as selected (the 'selection' mode of Load Image). Sort by name, natural order (img2 before img10), modified time or a "
                "seeded shuffle; start skips files and limit caps the count (0 = all). For the numbered frames of a clip, use Load image sequence.",
    inputs=[
        In("folder", "String", default="", widget=g.w.folder(),
           description="The folder to read. A relative one is inside the workflow's folder."),
        In("glob", "String", default="*", description="File name pattern, for example *.png or portrait_*."),
        In("sort", "String", default="natural", choices=SORTS),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(), description="Order for sort = random."),
        In("start", "Int", default=0, min=0, max=1000000, description="Files to skip after sorting."),
        In("limit", "Int", default=0, min=0, max=1000000, description="Most files to load; 0 loads all."),
        In("recursive", "Bool", default=False, description="Also read the sub-folders."),
    ],
    outputs=[
        Out("images", "List<Image>"),
        Out("masks", "List<Mask>"),
        Out("filenames", "List<String>"),
        Out("count", "Int"),
    ],
    device="cpu",
)
def load_images_from_folder(ctx: g.Context, *, folder, glob, sort, seed, start, limit, recursive) -> dict:
    if not str(folder).strip():
        raise g.UserError("choose a folder to load images from")
    files = list_images(Path(str(folder)).expanduser(), glob, sort, int(getattr(seed, "value", seed)), recursive)
    files = files[start:] if limit <= 0 else files[start : start + limit]
    if not files:
        raise g.UserError(f"no images in {folder} match {glob!r} (start {start})")
    images, masks = [], []
    for path in files:
        image, mask = load_first_frame(path)
        images.append(g.ImageValue(image))
        masks.append(g.MaskValue(mask))
    return {"images": images, "masks": masks, "filenames": [p.name for p in files], "count": len(files)}
