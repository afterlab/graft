"""Text nodes: Text image, Add title, Add lower third, Burn subtitles, List fonts."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_media import text_nodes
from graft_media.edit.ops import require_frames
from graft_media.text import cues as cue_parse
from graft_media.text import fonts, render
from graft_media.text.render import ALIGNS, ANCHORS, Style

CATEGORY = "video/text"


def style_inputs(size: float = 5.0, box: str = "", stroke: float = 8.0) -> list:
    return [
        In("font", "String", default="Inter", description="Inter, Inter Medium, Inter SemiBold, or the name of a font file in fonts_folder."),
        In("fonts_folder", "String", default="", advanced=True, description="A folder of .ttf / .otf / .ttc fonts (sub-folders too). See List fonts."),
        In("size", "Float", default=size, min=0.5, max=60.0, step=0.1, description="Text height as a percentage of the frame height."),
        In("color", "String", default="#ffffff", description="Colour name or hex (#rrggbb or #rrggbbaa)."),
        In("stroke_color", "String", default="#000000", advanced=True),
        In("stroke", "Float", default=stroke, min=0.0, max=40.0, step=0.5, advanced=True, description="Outline width, percent of the text height."),
        In("shadow", "Bool", default=True, advanced=True),
        In("box_color", "String", default=box, advanced=True, description="Colour of a box behind the text (empty = none)."),
        In("align", "String", default="center", choices=ALIGNS, advanced=True, description="Alignment of the lines of a multi-line text."),
        In("max_width", "Float", default=80.0, min=10.0, max=100.0, step=1.0, advanced=True, description="Wrap lines at this percentage of the frame width."),
    ]


def style_of(kw: dict) -> Style:
    return Style(font=kw["font"], fonts_folder=kw["fonts_folder"], size=kw["size"], color=kw["color"], stroke_color=kw["stroke_color"],
                 stroke=kw["stroke"], shadow=kw["shadow"], box_color=kw["box_color"], align=kw["align"], max_width=kw["max_width"])


def frames_range(fps: float, n: int, start: float, end: float) -> tuple[int, int]:
    first = max(0, round(float(start) * fps))
    last = n if float(end) <= 0 else min(n, round(float(end) * fps))
    if first >= n or last <= first:
        raise g.UserError(f"the text is shown from {start}s to {end or 'the end'}s, outside the clip ({n / fps:.2f}s)")
    return first, last


STYLE_KEYS = ("font", "fonts_folder", "size", "color", "stroke_color", "stroke", "shadow", "box_color", "align", "max_width")


@g.node(
    id="ListFonts",
    version="1.0",
    title="List fonts",
    category=CATEGORY,
    keywords=["fonts", "typeface", "font folder", "installed fonts"],
    description="The font names the text nodes accept: the bundled Inter faces and every font file in fonts_folder.",
    inputs=[In("fonts_folder", "String", default="", description="A folder of .ttf / .otf / .ttc fonts.")],
    outputs=[Out("fonts", "List<String>"), Out("text", "String")],
    device="cpu",
)
def list_fonts(ctx: g.Context, *, fonts_folder="") -> dict:
    names = fonts.available(fonts_folder)
    return {"fonts": names, "text": "\n".join(names)}


@g.node(
    id="TextImage",
    version="1.0",
    title="Text image",
    category=CATEGORY,
    keywords=["render text", "text to image", "title card", "caption image", "text overlay", "text layer"],
    description="Draw text onto a canvas of the given size: a transparent one (the mask is the text's alpha) or on a background colour. "
                "Connect the image and mask to Overlay video to place a title yourself.",
    inputs=[
        In("text", "String", multiline=True, default="Title"),
        In("width", "Int", default=1920, min=64, max=8192, step=8),
        In("height", "Int", default=1080, min=64, max=8192, step=8),
        In("background", "String", default="", description="Background colour; empty = transparent (mask 0 outside the text)."),
        In("anchor", "String", default="center", choices=ANCHORS),
        In("margin", "Float", default=6.0, min=0.0, max=40.0, step=0.5, advanced=True, description="Distance from the edge, percent of the height."),
        *style_inputs(size=8.0, stroke=6.0),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask")],
    device="cpu",
)
def text_image(ctx: g.Context, *, text, width, height, background, anchor, margin, **kw) -> dict:
    W, H = int(width), int(height)
    rgb, alpha = render.text_layer(text, style_of(kw), H, W)
    x, y = render.place(anchor, alpha.shape[1], alpha.shape[0], W, H, margin)
    canvas, a = torch.zeros(H, W, 3), torch.zeros(H, W)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + alpha.shape[1]), min(H, y + alpha.shape[0])
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = rgb[y0 - y:y1 - y, x0 - x:x1 - x]
        a[y0:y1, x0:x1] = alpha[y0 - y:y1 - y, x0 - x:x1 - x]
    if (background or "").strip():
        r, gg, b, ba = render.parse_color(background)
        bg = torch.tensor([r, gg, b], dtype=torch.float32) / 255.0
        canvas = canvas * a[..., None] + bg * (1 - a[..., None])
        a = a + (ba / 255.0) * (1 - a)
    return {"image": g.ImageValue(canvas.unsqueeze(0)), "mask": g.MaskValue(a.unsqueeze(0))}


@g.node(
    id="AddTitle",
    version="1.0",
    title="Add title",
    category=CATEGORY,
    keywords=["title", "caption", "text on video", "burn text", "watermark text", "credits"],
    description="Burn a title into a video from start to end (seconds; end 0 = to the end) with fade in and out. The text is drawn at the "
                "anchor with the chosen font, colour, outline, shadow and optional box. Size and margin are percentages of the frame "
                "height, so a style works at any resolution. Audio and frame rate are kept.",
    inputs=[
        In("video", "Video"),
        In("text", "String", multiline=True, default="Title"),
        In("anchor", "String", default="center", choices=ANCHORS),
        In("start", "Float", default=0.0, min=0.0, step=0.1, description="Seconds."),
        In("end", "Float", default=0.0, min=0.0, step=0.1, description="Seconds; 0 = to the end of the clip."),
        In("fade_in", "Float", default=0.5, min=0.0, max=30.0, step=0.1, description="Seconds."),
        In("fade_out", "Float", default=0.5, min=0.0, max=30.0, step=0.1, description="Seconds."),
        In("margin", "Float", default=6.0, min=0.0, max=40.0, step=0.5, advanced=True, description="Distance from the edge, percent of the height."),
        *style_inputs(size=8.0, stroke=6.0),
    ],
    outputs=[Out("video", "Video")],
    device="cpu",
)
def add_title(ctx: g.Context, *, video, text, anchor, start, end, fade_in, fade_out, margin, **kw) -> dict:
    n, H, W, _ = require_frames(video).shape
    fps = float(video.fps)
    first, last = frames_range(fps, n, start, end)
    rgb, alpha = render.text_layer(text, style_of(kw), H, W)
    x, y = render.place(anchor, alpha.shape[1], alpha.shape[0], W, H, margin)
    fi, fo = round(float(fade_in) * fps), round(float(fade_out) * fps)
    gain = [render.ramp(f, first, last, fi, fo) for f in range(first, last)]
    return {"video": render.composite(video, [dict(rgb=rgb, alpha=alpha, x=x, y=y, first=first, last=last, gain=gain)])}


@g.node(
    id="AddLowerThird",
    version="1.0",
    title="Add lower third",
    category=CATEGORY,
    keywords=["lower third", "name tag", "name title", "speaker name", "chyron", "nameplate"],
    description="Burn a name plate into a video: a name line over a smaller role line on a translucent panel with an accent bar, "
                "sliding in from the left over slide seconds and out again at the end of its time. Shown from start for "
                "duration seconds (0 = to the end).",
    inputs=[
        In("video", "Video"),
        In("name", "String", default="Name"),
        In("role", "String", default="", description="Second, smaller line (empty = none)."),
        In("start", "Float", default=1.0, min=0.0, step=0.1, description="Seconds."),
        In("duration", "Float", default=4.0, min=0.0, step=0.1, description="Seconds; 0 = to the end of the clip."),
        In("slide", "Float", default=0.5, min=0.0, max=5.0, step=0.1, description="Seconds to slide in and out."),
        In("accent_color", "String", default="#ff7a1a"),
        In("panel_color", "String", default="#000000b0", description="Empty = no panel."),
        In("anchor", "String", default="bottom-left", choices=["bottom-left", "bottom-right", "top-left", "top-right"]),
        In("margin", "Float", default=8.0, min=0.0, max=40.0, step=0.5, advanced=True, description="Distance from the edge, percent of the height."),
        *[i for i in style_inputs(size=4.5, stroke=0.0) if i.name not in ("box_color", "align", "max_width")],
    ],
    outputs=[Out("video", "Video")],
    device="cpu",
)
def add_lower_third(ctx: g.Context, *, video, name, role, start, duration, slide, accent_color, panel_color, anchor, margin, **kw) -> dict:
    n, H, W, _ = require_frames(video).shape
    fps = float(video.fps)
    first, last = frames_range(fps, n, start, 0.0 if float(duration) <= 0 else float(start) + float(duration))
    base = style_of({**kw, "box_color": "", "align": "left", "max_width": 60.0})
    lines = [render.text_layer(name, base, H, W)]
    if role.strip():
        small = Style(font=base.font, fonts_folder=base.folder, size=base.size * 0.6, color="#e6e6e6", stroke_color="#000000", stroke=0.0,
                      shadow=False, align="left", max_width=60.0)
        lines.append(render.text_layer(role, small, H, W))
    px = base.px(H)
    pad = max(4, round(px * 0.5))
    panel = render.parse_color(panel_color) if panel_color.strip() else None
    rgb, alpha = render.lower_third(lines, panel=panel, bar=render.parse_color(accent_color), bar_w=max(3, round(px * 0.18)), pad=pad, gap=0)
    lh, lw = alpha.shape
    x, y = render.place(anchor, lw, lh, W, H, margin)
    left = anchor.endswith("left")
    sl = max(0, round(float(slide) * fps))
    xs, gain = [], []
    for f in range(first, last):
        t = min(1.0, (f - first + 1) / (sl + 1)) if sl else 1.0
        u = min(1.0, (last - f) / (sl + 1)) if sl else 1.0
        e = 1 - (1 - min(t, u)) ** 3  # ease out, same curve in and out
        off = round((1 - e) * (lw + x if left else lw + (W - x - lw)))
        xs.append(x - off if left else x + off)
        gain.append(1.0)
    return {"video": render.composite(video, [dict(rgb=rgb, alpha=alpha, x=xs, y=y, first=first, last=last, gain=gain)])}


@g.node(
    id="BurnSubtitles",
    version="1.0",
    title="Burn subtitles",
    category="video/subtitles",
    keywords=["subtitles", "captions", "burn in", "hardcode subtitles", "srt", "vtt", "open captions"],
    description="Draw subtitles into the frames. Give an SRT or WebVTT file, or paste SRT / WebVTT text or a JSON list of "
                "{start, end, text} cues (seconds); offset shifts every cue (seconds, negative = earlier). Cues are drawn at the anchor "
                "with the chosen font, outline and box; size and margin are percentages of the frame height. Audio is kept.",
    inputs=[
        In("video", "Video"),
        In("file", "File<text/*>", optional=True, widget=g.w.text_file("srt", "vtt", "json"), extensions=["srt", "vtt", "json"]),
        In("text", "String", optional=True, multiline=True, description="Pasted subtitles, used when no file is given."),
        In("offset", "Float", default=0.0, min=-3600.0, max=3600.0, step=0.1, description="Seconds added to every cue time."),
        In("anchor", "String", default="bottom-center", choices=ANCHORS),
        In("margin", "Float", default=6.0, min=0.0, max=40.0, step=0.5, advanced=True, description="Distance from the edge, percent of the height."),
        *style_inputs(size=4.5, box="#00000099", stroke=8.0),
    ],
    outputs=[Out("video", "Video"), Out("cue_count", "Int")],
    device="cpu",
)
def burn_subtitles(ctx: g.Context, *, video, file=None, text=None, offset, anchor, margin, **kw) -> dict:
    n, H, W, _ = require_frames(video).shape
    fps = float(video.fps)
    if file is not None:
        raw = text_nodes.read_text(Path(file.path), "auto")
    elif text and text.strip():
        raw = text
    else:
        raise g.UserError("give an SRT / WebVTT file or paste subtitles")
    style = style_of(kw)
    layers: dict[str, tuple] = {}
    jobs = []
    for i, (s, e, words) in enumerate(cue_parse.parse(raw)):
        ctx.check_cancelled()
        first, last = round((s + float(offset)) * fps), round((e + float(offset)) * fps)
        first, last = max(0, first), min(n, max(last, first + 1))
        if first >= n or last <= first:
            continue
        if words not in layers:
            rgb, alpha = render.text_layer(words, style, H, W)
            layers[words] = (rgb, alpha, *render.place(anchor, alpha.shape[1], alpha.shape[0], W, H, margin))
        rgb, alpha, x, y = layers[words]
        jobs.append(dict(rgb=rgb, alpha=alpha, x=x, y=y, first=first, last=last, gain=1.0))
    return {"video": render.composite(video, jobs), "cue_count": len(jobs)}
