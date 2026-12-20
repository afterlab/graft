"""Image effect nodes: Blur, Chromatic Aberration, Color Filter, Edge Enhance, Glare, Grain, Invert, Pixelate, Posterize,
Sharpen and Vignette.

Logic ported from the MIT-licensed isekai-comfy-node pack (see NOTICE). Every node works on 8-bit RGB frames through
Pillow and numpy and processes the whole batch.
"""

from __future__ import annotations

import graft as g
import numpy as np
from graft import In, Out
from PIL import Image, ImageFilter, ImageOps

from graft_utils.common import map_frames, slider



def f(name: str, default: float, lo: float, hi: float, step: float = 0.01, **kw) -> In:
    return In(name, "Float", default=default, min=lo, max=hi, step=step, widget=slider(), **kw)


def arr_image(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


@g.node(id="Blur", version="1.0", title="Blur",
         category="image/effects",
         keywords=["gaussian blur", "ImageBlur", "soften"],
         device="cpu", description="Gaussian or box blur with a radius in pixels (0 leaves the image unchanged).",
         inputs=[In("image", "Image"), In("blur_type", "String", default="gaussian", choices=["gaussian", "box"], label="blur type"),
                 f("radius", 5.0, 0.0, 100.0, 0.1, description="In pixels.")], outputs=[Out("image", "Image")])
def blur(ctx: g.Context, *, image, blur_type, radius) -> dict:
    if radius == 0:
        return {"image": map_frames(ctx, image, lambda im: im)}
    flt = ImageFilter.GaussianBlur(radius) if blur_type == "gaussian" else ImageFilter.BoxBlur(radius)
    return {"image": map_frames(ctx, image, lambda im: im.filter(flt))}


@g.node(id="ChromaticAberration", version="1.0", title="Chromatic aberration",
         category="image/effects",
         keywords=["rgb split", "lens fringe", "aberration"],
         device="cpu",
         description="Shift the red channel by (strength, angle) and the blue channel the opposite way. Offsets are whole pixels "
                     "and the channels wrap around the edge. GLSL shader has a radial one.",
         inputs=[In("image", "Image"), f("strength", 5.0, 0.0, 50.0, 0.1, description="How far the channels move, in pixels."), f("angle", 0.0, 0.0, 360.0, 1.0)],
         outputs=[Out("image", "Image")])
def chromatic_aberration(ctx: g.Context, *, image, strength, angle) -> dict:
    dx, dy = int(strength * np.cos(np.radians(angle))), int(strength * np.sin(np.radians(angle)))

    def run(img: Image.Image) -> Image.Image:
        a = np.array(img)
        if strength == 0 or (dx == 0 and dy == 0):
            return img
        out = a.copy()
        out[:, :, 0] = np.roll(a[:, :, 0], (dy, dx), axis=(0, 1))
        out[:, :, 2] = np.roll(a[:, :, 2], (-dy, -dx), axis=(0, 1))
        return Image.fromarray(out)
    return {"image": map_frames(ctx, image, run)}


SEPIA = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]])


@g.node(id="ColorFilter", version="1.0", title="Color filter",
         category="image/effects",
         keywords=["tint", "color overlay", "colour filter"],
         device="cpu", description="Sepia, grayscale or hard black-and-white (threshold 128), mixed "
         "with the original by intensity. For a correction, use Adjust colors.",
         inputs=[In("image", "Image"), In("filter_type", "String", default="sepia", choices=["none", "sepia", "grayscale", "black_and_white"],
                                          label="filter type"), f("intensity", 1.0, 0.0, 1.0, description="Share of the result, 0 to 1 (0 = the original).")],
         outputs=[Out("image", "Image")])
def color_filter(ctx: g.Context, *, image, filter_type, intensity) -> dict:
    def run(img: Image.Image) -> Image.Image:
        if filter_type == "none" or intensity == 0:
            return img
        if filter_type == "grayscale":
            out = ImageOps.grayscale(img).convert("RGB")
        elif filter_type == "black_and_white":
            out = img.convert("L").point(lambda v: 0 if v < 128 else 255).convert("RGB")
        else:
            out = arr_image(np.asarray(img, dtype=np.float32) @ SEPIA.T)
        return Image.blend(img, out, intensity) if intensity < 1.0 else out
    return {"image": map_frames(ctx, image, run)}


EDGE = {"edge_enhance": ImageFilter.EDGE_ENHANCE, "edge_enhance_more": ImageFilter.EDGE_ENHANCE_MORE, "find_edges": ImageFilter.FIND_EDGES}


@g.node(id="EdgeEnhance", version="1.0", title="Edge enhance",
         category="image/effects",
         keywords=["edge enhance", "outline", "detail enhance"],
         device="cpu", description="Edge enhance, edge enhance more, or find edges (an edge map).",
         inputs=[In("image", "Image"), In("method", "String", default="edge_enhance", choices=list(EDGE))],
         outputs=[Out("image", "Image")])
def edge_enhance(ctx: g.Context, *, image, method) -> dict:
    return {"image": map_frames(ctx, image, lambda im: im.filter(EDGE[method]))}


@g.node(id="Glare", version="1.0", title="Glare",
         category="image/effects",
         keywords=["glow", "halation", "star glare"],
         device="cpu", description="Glow: keep the pixels brighter than the threshold (mean of R, G, B), blur "
         "them with a Gaussian of blur_radius and add the result to the image scaled by intensity.",
         inputs=[In("image", "Image"), f("intensity", 0.5, 0.0, 1.0, description="How much of the glow is added, 0 to 1."), f("threshold", 0.7, 0.0, 1.0, description="Brightness from which a pixel glows, 0 to 1."),
                 f("blur_radius", 15.0, 1.0, 50.0, 0.5)],
         outputs=[Out("image", "Image")])
def glare(ctx: g.Context, *, image, intensity, threshold, blur_radius) -> dict:
    def run(img: Image.Image) -> Image.Image:
        if intensity == 0:
            return img
        a = np.asarray(img, dtype=np.float32) / 255.0
        bright = a * (a.mean(axis=2, keepdims=True) > threshold)
        glow = np.asarray(Image.fromarray((bright * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur_radius)), dtype=np.float32) / 255.0
        return arr_image((a + glow * intensity) * 255)
    return {"image": map_frames(ctx, image, run)}


@g.node(id="Grain", version="1.0", title="Grain",
         category="image/effects",
         keywords=["film grain", "noise", "ImageAddNoise"],
         device="cpu", description="Add film grain: Gaussian (sigma = intensity x 255) or uniform noise, grey or per "
         "channel. The noise comes from the seed, so a run is reproducible. GLSL shader has film grain with size and colour.",
         inputs=[In("image", "Image"), f("intensity", 0.1, 0.0, 1.0, description="Size of the noise as a share of the full range, 0 to 1."), In("grain_type", "String", default="gaussian", choices=["gaussian", "uniform"], label="grain type"),
                 In("monochrome", "Bool", default=True), In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed())],
         outputs=[Out("image", "Image")])
def grain(ctx: g.Context, *, image, intensity, grain_type, monochrome, seed) -> dict:
    rng = np.random.default_rng(int(seed))
    amp = intensity * 255

    def run(img: Image.Image) -> Image.Image:
        if intensity == 0:
            return img
        a = np.asarray(img, dtype=np.float32)
        shape = a.shape[:2] + (1,) if monochrome else a.shape
        noise = rng.normal(0, amp, shape) if grain_type == "gaussian" else rng.uniform(-amp, amp, shape)
        return arr_image(a + noise)
    return {"image": map_frames(ctx, image, run)}


@g.node(id="Invert", version="1.0", title="Invert",
         category="image/effects",
         keywords=["ImageInvert", "negative", "invert colors"],
         device="cpu", description="Invert the colours (negative).",
         inputs=[In("image", "Image")], outputs=[Out("image", "Image")])
def invert(ctx: g.Context, *, image) -> dict:
    return {"image": map_frames(ctx, image, ImageOps.invert)}


@g.node(id="Pixelate", version="1.0", title="Pixelate",
         category="image/effects",
         keywords=["pixel art", "mosaic"],
         device="cpu", description="Shrink to 1/pixel_size of the size with nearest sampling and scale back up "
         "(nearest: hard blocks, bilinear: soft blocks).",
         inputs=[In("image", "Image"), In("pixel_size", "Int", default=10, min=1, max=100, step=1, widget=slider(), label="pixel size"),
                 In("sampling", "String", default="nearest", choices=["nearest", "bilinear"])],
         outputs=[Out("image", "Image")])
def pixelate(ctx: g.Context, *, image, pixel_size, sampling) -> dict:
    up = Image.NEAREST if sampling == "nearest" else Image.BILINEAR

    def run(img: Image.Image) -> Image.Image:
        if pixel_size == 1:
            return img
        w, h = img.size
        small = img.resize((max(1, w // pixel_size), max(1, h // pixel_size)), Image.NEAREST)
        return small.resize((w, h), up)
    return {"image": map_frames(ctx, image, run)}


@g.node(id="Posterize", version="1.0", title="Posterize",
         category="image/effects",
         keywords=["reduce colors", "poster"],
         device="cpu", description="Keep only the top N bits of every channel (1 to 8).",
         inputs=[In("image", "Image"), In("bits", "Int", default=4, min=1, max=8, step=1, widget=slider())],
         outputs=[Out("image", "Image")])
def posterize(ctx: g.Context, *, image, bits) -> dict:
    return {"image": map_frames(ctx, image, lambda im: ImageOps.posterize(im, int(bits)))}


@g.node(id="Sharpen", version="1.0", title="Sharpen",
         category="image/effects",
         keywords=["ImageSharpen", "unsharp mask"],
         device="cpu", description="A fixed sharpen kernel, or an unsharp mask with radius, percent and threshold.",
         inputs=[In("image", "Image"), In("method", "String", default="sharpen", choices=["sharpen", "unsharp_mask"]),
                 f("radius", 2.0, 0.0, 10.0, 0.1, description="In pixels (unsharp_mask)."), In("percent", "Int", default=150, min=0, max=500, step=1, widget=slider()),
                 In("threshold", "Int", default=3, min=0, max=255, step=1, widget=slider(), description="Smallest difference that is sharpened, in levels of 0 to 255 (unsharp_mask).")],
         outputs=[Out("image", "Image")])
def sharpen(ctx: g.Context, *, image, method, radius, percent, threshold) -> dict:
    flt = ImageFilter.SHARPEN if method == "sharpen" else ImageFilter.UnsharpMask(radius=radius, percent=int(percent), threshold=int(threshold))
    return {"image": map_frames(ctx, image, lambda im: im.filter(flt))}


@g.node(id="Vignette", version="1.0", title="Vignette",
         category="image/effects",
         keywords=["darken edges", "lens vignette"],
         device="cpu", description="Darken towards the corners. Distance from the centre is normalised to the "
         "corner; the darkening starts at radius and reaches full intensity softness later.",
         inputs=[In("image", "Image"), f("intensity", 0.5, 0.0, 1.0, description="How dark the corners get, 0 to 1 (1 = black)."), f("radius", 0.8, 0.0, 1.0, description="Where the darkening starts, as a fraction of the way from the centre to a corner."), f("softness", 0.5, 0.01, 1.0)],
         outputs=[Out("image", "Image")])
def vignette(ctx: g.Context, *, image, intensity, radius, softness) -> dict:
    def run(img: Image.Image) -> Image.Image:
        if intensity == 0:
            return img
        w, h = img.size
        cx, cy = w / 2, h / 2
        y, x = np.ogrid[:h, :w]
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / np.sqrt(cx**2 + cy**2)
        mask = 1 - np.clip((dist - radius) / softness, 0, 1) * intensity
        return arr_image(np.asarray(img, dtype=np.float32) * mask[..., None])
    return {"image": map_frames(ctx, image, run)}
