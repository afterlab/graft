"""Image grids: concatenate images, lay a list out in a grid, a grid with axis labels, and the value lists of a sweep.

Everything here runs on the CPU in 8-bit RGB through Pillow. Labels use the Inter font of the repository's assets/fonts
(SIL OFL, licence beside the font); when that folder is not found the node falls back to Pillow's built-in font.
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

import graft as g
from graft import In, Out
from PIL import Image, ImageColor, ImageDraw, ImageFont

from graft_core.toolkit.images import check_side, pil_to_tensor, rgb_of, to_pil

DIRECTIONS = ["right", "down"]
MATCHES = ["resize", "pad"]


def frames_of(images) -> list[Image.Image]:
    """Every frame of every image in the list (or of one batch) as 8-bit RGB PIL images."""
    items = images if isinstance(images, (list, tuple)) else [images]
    out = [to_pil(f) for item in items for f in rgb_of(item)]
    if not out:
        raise g.UserError("no images to arrange")
    return out


def colour(text: str) -> tuple[int, int, int]:
    try:
        return ImageColor.getrgb(str(text).strip() or "#000000")[:3]
    except ValueError:
        raise g.UserError(f"{text!r} is not a colour; use a name or a hex value such as #202020") from None


def result(image: Image.Image) -> g.ImageValue:
    check_side(*image.size, what="the grid")
    return g.ImageValue(pil_to_tensor(image).unsqueeze(0))


def concat(frames: list[Image.Image], direction: str, match: str, spacing: int, background) -> Image.Image:
    horizontal = direction == "right"
    cross = (lambda im: im.height) if horizontal else (lambda im: im.width)
    if match == "resize":
        target = cross(frames[0])
        scaled = []
        for im in frames:
            if cross(im) != target:
                k = target / cross(im)
                im = im.resize((max(1, round(im.width * k)), target) if horizontal else (target, max(1, round(im.height * k))), Image.LANCZOS)
            scaled.append(im)
        frames, extent = scaled, target
    else:
        extent = max(cross(im) for im in frames)
    along = sum(im.width if horizontal else im.height for im in frames) + spacing * (len(frames) - 1)
    canvas = Image.new("RGB", (along, extent) if horizontal else (extent, along), background)
    pos = 0
    for im in frames:
        off = (extent - cross(im)) // 2
        canvas.paste(im, (pos, off) if horizontal else (off, pos))
        pos += (im.width if horizontal else im.height) + spacing
    return canvas


def grid_cells(frames: list[Image.Image], columns: int, spacing: int, background, top: int = 0, left: int = 0) -> tuple[Image.Image, int, int, int]:
    """Frames in rows of `columns`, each centred in a cell of the largest size. Returns the canvas, the cell width and height and the row count."""
    columns = max(1, min(columns, len(frames)))
    rows = math.ceil(len(frames) / columns)
    cw, ch = max(im.width for im in frames), max(im.height for im in frames)
    canvas = Image.new("RGB", (left + columns * cw + (columns - 1) * spacing, top + rows * ch + (rows - 1) * spacing), background)
    for i, im in enumerate(frames):
        r, c = divmod(i, columns)
        canvas.paste(im, (left + c * (cw + spacing) + (cw - im.width) // 2, top + r * (ch + spacing) + (ch - im.height) // 2))
    return canvas, cw, ch, rows


@cache
def font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for parent in Path(__file__).resolve().parents:
        path = parent / "assets" / "fonts" / "Inter-Medium.ttf"
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0], box[3] - box[1]


@g.node(
    id="ImageConcat", version="1.0", title="Image concat",
    category="image/transform",
    keywords=["join images", "side by side", "stitch", "combine images", "append"],
    description="Join a list of images into one, side by side (right) or stacked (down). `resize` scales every image to the "
                "first one's height (right) or width (down); `pad` keeps sizes and centres each image on the background. "
                "Spacing is the gap in pixels.",
    inputs=[
        In("images", "List<Image>"),
        In("direction", "String", default="right", choices=DIRECTIONS),
        In("match", "String", default="resize", choices=MATCHES),
        In("spacing", "Int", default=0, min=0, max=1024, step=1, description="Gap between the images in pixels."),
        In("background", "String", default="#000000", description="Colour name or hex value."),
    ],
    outputs=[Out("image", "Image")],
    device="cpu",
)
def image_concat(ctx: g.Context, *, images, direction, match, spacing, background) -> dict:
    return {"image": result(concat(frames_of(images), direction, match, int(spacing), colour(background)))}


@g.node(
    id="ImageGrid", version="1.0", title="Image grid",
    category="image/transform",
    keywords=["contact sheet", "grid", "montage", "tile images", "image grid"],
    description="Lay a list of images out in rows of `columns`, left to right then top to bottom. Every cell has the size of the "
                "largest image; smaller ones are centred. The last row may be short (the rest is background).",
    inputs=[
        In("images", "List<Image>"),
        In("columns", "Int", default=3, min=1, max=64, step=1),
        In("spacing", "Int", default=8, min=0, max=1024, step=1, description="Gap between the images in pixels."),
        In("background", "String", default="#202020", description="Colour name or hex value."),
    ],
    outputs=[Out("image", "Image")],
    device="cpu",
)
def image_grid(ctx: g.Context, *, images, columns, spacing, background) -> dict:
    canvas, *_ = grid_cells(frames_of(images), int(columns), int(spacing), colour(background))
    return {"image": result(canvas)}


@g.node(
    id="XYGrid", version="1.1", title="XY grid",
    category="image/transform",
    keywords=["xy plot", "xy grid", "sweep", "compare", "labelled grid", "parameter comparison"],
    description="An image grid with a label above every column and beside every row, for comparing a sweep. `images` are read "
                "row by row; the column count is `columns`, or the number of x labels when `columns` is 0. With no y labels "
                "there is one label row only. An optional title sits on top.",
    inputs=[
        In("images", "List<Image>"),
        In("x_labels", "List<String>", optional=True, label="x labels"),
        In("y_labels", "List<String>", optional=True, label="y labels"),
        In("columns", "Int", default=0, min=0, max=64, step=1, description="0 = the number of x labels (or 3 without labels)."),
        In("font_size", "Int", default=32, min=8, max=256, step=1, label="font size", description="Height of the labels in pixels."),
        In("title", "String", default="", description="Optional line above the grid."),
        In("spacing", "Int", default=8, min=0, max=1024, step=1, advanced=True, description="Gap between the images in pixels."),
        In("background", "String", default="#202020", advanced=True),
        In("text_color", "String", default="#f0f0f0", advanced=True, label="text colour", was=["text_colour"]),
    ],
    outputs=[Out("image", "Image")],
    device="cpu",
)
def xy_grid(ctx: g.Context, *, images, x_labels, y_labels, columns, font_size, title, spacing, background, text_color) -> dict:
    frames = frames_of(images)
    xs = [str(s) for s in (x_labels or [])]
    ys = [str(s) for s in (y_labels or [])]
    columns = int(columns) or len(xs) or 3
    columns = max(1, min(columns, len(frames)))
    bg, fg, spacing, size = colour(background), colour(text_color), int(spacing), int(font_size)
    fnt, pad = font(size), max(4, int(size) // 3)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    line = text_size(probe, "Ag", fnt)[1]
    top = (line + 2 * pad if xs else 0) + (line + 2 * pad if str(title).strip() else 0)
    left = max((text_size(probe, s, fnt)[0] for s in ys), default=-2 * pad) + 2 * pad if ys else 0
    canvas, cw, ch, rows = grid_cells(frames, columns, spacing, bg, top, left)
    # grid_cells sized the canvas for the cells plus the margins; draw the labels into the margins
    draw = ImageDraw.Draw(canvas)
    title_h = line + 2 * pad if str(title).strip() else 0
    if title_h:
        tw, _ = text_size(draw, str(title), fnt)
        draw.text(((canvas.width - tw) // 2, pad), str(title), font=fnt, fill=fg)
    for c, label in enumerate(xs[:columns]):
        tw, _ = text_size(draw, label, fnt)
        draw.text((left + c * (cw + spacing) + (cw - tw) // 2, title_h + pad), label, font=fnt, fill=fg)
    for r, label in enumerate(ys[:rows]):
        draw.text((pad, top + r * (ch + spacing) + (ch - line) // 2), label, font=fnt, fill=fg)
    return {"image": result(canvas)}


def parse_axis(text: str, name: str) -> list[float]:
    parts = [p.strip() for p in str(text).replace("\n", ",").split(",") if p.strip()]
    try:
        return [float(p) for p in parts]
    except ValueError:
        raise g.UserError(f"{name} must be numbers separated by commas, for example 4, 6, 8") from None


def fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


@g.node(
    id="SweepValues", version="1.0", title="Sweep values",
    category="image/transform",
    keywords=["xy sweep", "parameter sweep", "values list", "xy values", "axis values"],
    description="Turn two comma-separated lists of numbers (the x and y axis of a sweep) into the lists a Map node needs: one "
                "entry per grid cell, row by row (every y with every x). `x`/`y` are the values as decimals, `x int`/`y int` as "
                "whole numbers, and the labels (one per axis value) and the column count go to XY grid. Leave y empty for a "
                "single row.",
    inputs=[
        In("x_values", "String", default="1, 2, 3", label="x values", description="Numbers separated by commas."),
        In("y_values", "String", default="", label="y values", description="Numbers separated by commas; empty = one row."),
        In("x_name", "String", default="", label="x name", description="Put before each x label, for example cfg."),
        In("y_name", "String", default="", label="y name"),
    ],
    outputs=[
        Out("x", "List<Float>"), Out("y", "List<Float>"), Out("x_int", "List<Int>", label="x int"), Out("y_int", "List<Int>", label="y int"),
        Out("x_labels", "List<String>", label="x labels"), Out("y_labels", "List<String>", label="y labels"),
        Out("columns", "Int"), Out("count", "Int"),
    ],
    device="cpu",
)
def sweep_values(ctx: g.Context, *, x_values, y_values, x_name, y_name) -> dict:
    xs = parse_axis(x_values, "x values")
    ys = parse_axis(y_values, "y values") or [0.0]
    has_y = bool(str(y_values).strip())
    if not xs:
        raise g.UserError("give at least one x value")
    if len(xs) * len(ys) > 400:
        raise g.UserError(f"{len(xs) * len(ys)} cells is too many for one sweep (limit 400)")
    cells = [(x, y) for y in ys for x in xs]
    label = lambda name, v: f"{name} {fmt(v)}".strip()  # noqa: E731
    return {
        "x": [x for x, _ in cells], "y": [y for _, y in cells],
        "x_int": [int(x) for x, _ in cells], "y_int": [int(y) for _, y in cells],
        "x_labels": [label(str(x_name), x) for x in xs], "y_labels": [label(str(y_name), y) for y in ys] if has_y else [],
        "columns": len(xs), "count": len(cells),
    }
