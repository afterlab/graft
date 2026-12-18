"""Latent nodes: EmptyLatent, LatentUpscale, VAEEncode, VAEDecode, SetLatentNoiseMask, LatentBatch
(node-catalog.md section 2, 4.2). Latents are float32 in model space, shaped by the family's layout: `[B, C, h, w]`
image, `[B, C, T, h, w]` video (the spatial nodes work per latent frame); the VAE nodes own the scale / shift
conversion (`loading.vae`)."""

from __future__ import annotations

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.components.vae.registry import vae_for
from graft_core.family.latent import shape_for
from graft_core.family.registry import families, find_family
from graft_core.latent.masks import mask_for

DOWNSCALE = 8  # the KL autoencoder's; other VAEs give theirs through the family's latent layout
# EmptyLatent's arch choices: the families with an image latent, in registration order (sdxl, flux1, then the rest).
IMAGE_ARCHS = [f.arch for f in families() if f.layout().kind == "image"]
# ... and the video families after them (EmptyLatent's frames input).
LATENT_ARCHS = IMAGE_ARCHS + [f.arch for f in families() if f.layout().kind == "video"]
PRESETS = ["1024x1024", "832x1216", "1216x832", "896x1152", "1152x896", "768x1344", "1344x768", "640x1536", "1536x640",
           "1920x1080", "1080x1920", "2560x1440", "1440x2560", "3840x2160", "2160x3840", "custom"]
METHODS = ["nearest", "bilinear", "bicubic", "area", "bislerp"]


def _layout(arch: str):
    family = find_family(arch)
    return None if family is None else family.layout(arch)


def pixel_multiple(arch: str) -> int:
    """Image sides the VAE takes: the family's pixel multiple (its downscale, doubled for FLUX whose latents are packed
    2x2); an arch no family registered takes the KL downscale."""
    layout = _layout(arch)
    return DOWNSCALE if layout is None else layout.pixel_multiple


def _spatial(arch: str) -> int:
    layout = _layout(arch)
    return DOWNSCALE if layout is None else layout.spatial


def _family(arch: str) -> str:
    family = find_family(arch)
    return arch if family is None else family.arch


@g.node(
    id="EmptyLatent",
    version="1.0",
    title="Empty latent",
    category="latent/empty",
    keywords=["EmptyLatentImage", "empty latent image", "blank latent", "EmptySD3LatentImage", "latent size"],
    description="A zero latent of the given size for text-to-image (or text-to-video for a video family: `frames`). "
                "A bucket preset sets the size; `custom` uses width and height. A size off the family's pixel step (8, 16 for FLUX) "
                "is sampled at the next valid size up; the VAE decode's `crop_to` crops it back (an interface size input sets it).",
    type_params={"A": g.arch(from_input="arch")},
    inputs=[
        In("arch", "String", default="sdxl", choices=LATENT_ARCHS, const_only=True, advanced=True),
        In("preset", "String", default="1024x1024", choices=PRESETS),
        In("width", "Int", default=1024, min=64, max=16384, step=8, description="Used by the custom preset."),
        In("height", "Int", default=1024, min=64, max=16384, step=8),
        In("batch", "Int", default=1, min=1, max=64),
        In("frames", "Int", default=33, min=1, max=4096, advanced=True,
           description="Video families: pixel frames (the family's frame rule, e.g. 4n+1, rounds them down)."),
    ],
    outputs=[Out("latent", "Latent<A>")],
    device="cpu",
    comfy=g.comfy("EmptyLatentImage", inputs={"batch_size": "batch"}, outputs=["latent"], widgets=["width", "height", "batch"]),
)
def empty_latent(ctx: g.Context, *, arch: str, preset: str, width: int, height: int, batch: int, frames: int = 33) -> dict:
    if arch not in LATENT_ARCHS:
        raise g.UserError(f"arch must be one of {LATENT_ARCHS}, got {arch!r}")
    if preset != "custom":
        width, height = (int(n) for n in preset.split("x"))
    need = pixel_multiple(arch)
    if width % need or height % need:
        w, h = -(-width // need) * need, -(-height // need) * need
        ctx.log.info("%s samples multiples of %d px: %dx%d is sampled at %dx%d", arch, need, width, height, w, h)
        width, height = w, h
    layout = _layout(arch)
    shape = shape_for(layout, batch=batch, width=width, height=height, frames=frames)
    return {"latent": g.LatentValue(samples=torch.zeros(shape), arch=arch)}


def _resize(t: torch.Tensor, size: tuple[int, int], method: str) -> torch.Tensor:
    """Resize the last two dims; a 5-D `[B, C, T, h, w]` tensor frame by frame."""
    if method == "bislerp":
        from graft_core.latent.bislerp import bislerp

        return bislerp(t, size)
    if t.ndim == 5:
        b, c, n = t.shape[:3]
        flat = t.permute(0, 2, 1, 3, 4).reshape(b * n, c, *t.shape[-2:])
        return _resize(flat, size, method).reshape(b, n, c, *size).permute(0, 2, 1, 3, 4).contiguous()
    if t.ndim != 4:
        raise g.UserError(f"only image and video latents have a size to resize, this one is {tuple(t.shape)}")
    kw = {} if method in ("nearest", "area") else {"align_corners": False}
    return F.interpolate(t, size=size, mode=method, **kw)


@g.node(
    id="LatentUpscale",
    version="1.0",
    title="Upscale latent",
    category="latent/upscale",
    keywords=["LatentUpscale", "LatentUpscaleBy", "upscale latent by", "hires fix"],
    description="Resize a latent by a factor or to a pixel size (the hires-fix building block). The noise mask is resized with it.",
    type_params={"A": g.arch()},
    inputs=[
        In("latent", "Latent<A>"),
        In("method", "String", default="bicubic", choices=METHODS,
           description="bilinear and bislerp soften fine detail more than bicubic: with SDXL give the second pass a denoise "
                       "of 0.6 or more after them, or it can leave horizontal streaks in textures (bicubic is clean at 0.5)."),
        In("mode", "String", default="by_factor", choices=["by_factor", "to_size"]),
        In("factor", "Float", default=1.5, min=0.1, max=8.0, step=0.05),
        In("width", "Int", default=1536, min=64, max=16384, step=8),
        In("height", "Int", default=1536, min=64, max=16384, step=8),
    ],
    outputs=[Out("latent", "Latent<A>")],
    device="cpu",
    comfy=None,
)
def latent_upscale(ctx: g.Context, *, latent: g.LatentValue, method: str, mode: str, factor: float, width: int, height: int) -> dict:
    if method not in METHODS:
        raise g.UserError(f"method must be one of {METHODS}, got {method!r}")
    h, w = latent.samples.shape[-2:]
    if mode == "by_factor":
        new = (round(h * factor), round(w * factor))
    elif mode == "to_size":
        new = (height // _spatial(latent.arch), width // _spatial(latent.arch))
    else:
        raise g.UserError(f"mode must be by_factor or to_size, got {mode!r}")
    even = max(1, pixel_multiple(latent.arch) // _spatial(latent.arch))
    new = tuple(max(even, n // even * even) for n in new)
    samples = _resize(latent.samples.float(), new, method)
    mask = None if latent.noise_mask is None else _resize(latent.noise_mask.float(), new, "bilinear" if method != "nearest" else "nearest")
    ctx.log.info("latent %dx%d -> %dx%d (%s)", w, h, new[1], new[0], method)
    return {"latent": g.LatentValue(samples=samples, arch=latent.arch, noise_mask=mask, batch_index=latent.batch_index)}


# Peak activation memory of a KL decoder per output pixel, in elements: the 128-channel full-resolution blocks hold
# about nine such maps at once (measured: a 1344x1728 SDXL decode in bf16 peaks near 5 GiB).
DECODE_MAPS_PER_PIXEL = 128 * 9


def decode_workspace(shape, multiple: int, module) -> int:
    """The activation estimate of a whole-image decode, for the model manager (`use(workspace=)`); a video latent counts
    each latent frame as an image."""
    shape = tuple(int(n) for n in shape)
    b, h, w = shape[0] * (shape[2] if len(shape) == 5 else 1), shape[-2], shape[-1]
    params = getattr(module, "parameters", None)
    first = next(params(), None) if params else None
    itemsize = first.element_size() if first is not None else 4
    return b * h * multiple * w * multiple * DECODE_MAPS_PER_PIXEL * itemsize


def _check_vae(vae: g.ModelHandle, channels: int | None = None) -> None:
    want = vae.descriptor.get("latent_channels")
    if channels is not None and want is not None and channels != want:
        raise g.UserError(f"this VAE works on {want}-channel latents ({_family(vae.arch)}), the latent has {channels}")


@g.node(
    id="VAEEncode",
    version="1.0",
    title="VAE encode",
    category="latent/vae",
    keywords=["VAEEncode", "VAEEncodeTiled", "encode image", "image to latent"],
    description="Encode an image into a latent (the distribution mean, so it is deterministic). Sides are cropped to the "
                "VAE's multiple. A decoder-only VAE is a compile-time error (vae.no_encoder).",
    type_params={"A": g.arch()},
    inputs=[
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("image", "Image"),
        In("tiled", "Bool", default=False, widget=g.w.toggle(), description="Encode in overlapping tiles to bound memory."),
        In("tile_size", "Int", default=512, min=128, max=2048, step=64, advanced=True, description="Tile side in pixels."),
    ],
    outputs=[Out("latent", "Latent<A>")],
    device="gpu",
    models=["vae"],
    chain=True,
    comfy=g.comfy("VAEEncode", inputs={"pixels": "image"}, outputs=["latent"], widgets=[]),
)
def vae_encode(ctx: g.Context, *, vae: g.ModelHandle, image: g.ImageValue, tiled: bool, tile_size: int) -> dict:
    if not vae.descriptor.get("can_encode", True):
        raise g.UserError("vae.no_encoder: this VAE file has no usable encoder (a decoder-only VAE decodes only)")
    pixels = image.tensor
    mult = pixel_multiple(vae.arch)
    b, h, w, _ = pixels.shape
    ch, cw = h // mult * mult, w // mult * mult
    if ch < mult or cw < mult:
        raise g.UserError(f"the image ({w}x{h}) is smaller than the VAE's {mult}-pixel step")
    if (ch, cw) != (h, w):
        ctx.log.info("image %dx%d cropped to %dx%d (multiple of %d)", w, h, cw, ch, mult)
    nchw = pixels[:, :ch, :cw, :3].permute(0, 3, 1, 2).contiguous()
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry):
        samples = vae_for(vae.descriptor).encode(entry.module, nchw, tile=tile_size if tiled else None, overlap=tile_size // 4,
                                                 check=ctx.check_cancelled)
    _check_vae(vae, samples.shape[1])
    return {"latent": g.LatentValue(samples=samples, arch=vae.arch)}


def _crop_to(ctx: g.Context, nchw: torch.Tensor, crop_to: str, mult: int) -> torch.Tensor:
    """Centre-crop `[N, C, H, W]` to `crop_to` ("WxH"), scaled when the latent was resized after sampling (hires fix)."""
    if not crop_to.strip():
        return nchw
    try:
        w, h = (int(n) for n in crop_to.lower().replace("×", "x").split("x"))
    except ValueError:
        raise g.UserError(f"crop_to must be WxH, got {crop_to!r}") from None
    height, width = nchw.shape[-2:]
    if (width, height) == (w, h):
        return nchw
    kx, ky = width / (-(-w // mult) * mult), height / (-(-h // mult) * mult)
    tw, th = round(w * kx), round(h * ky)
    if abs(kx - ky) > 0.02 or tw > width or th > height:
        ctx.log.info("crop_to %s does not fit the %dx%d image: left as it is", crop_to, width, height)
        return nchw
    top, left = (height - th) // 2, (width - tw) // 2
    return nchw[..., top:top + th, left:left + tw]


@g.node(
    id="VAEDecode",
    version="1.0",
    title="VAE decode",
    category="latent/vae",
    keywords=["VAEDecode", "VAEDecodeTiled", "decode latent", "latent to image"],
    description="Decode a latent into an image. Tiled decoding bounds memory for large images (diffusers' tiled VAE).",
    type_params={"A": g.arch()},
    inputs=[
        In("vae", "Vae<A>", label="VAE"),
        In("latent", "Latent<A>"),
        In("tiled", "Bool", default=False, widget=g.w.toggle()),
        In("tile_size", "Int", default=512, min=128, max=2048, step=64, advanced=True, description="Tile side in pixels."),
        In("overlap", "Int", default=64, min=0, max=512, step=8, advanced=True, description="Tile overlap in pixels."),
        In("crop_to", "String", default="", advanced=True,
           description="WxH: crop the image (centred) to this size, for sizes sampled at the next valid size up. "
                       "An interface size input sets it."),
    ],
    outputs=[Out("image", "Image")],
    device="gpu",
    models=["vae"],
    chain=True,
    comfy=g.comfy("VAEDecode", inputs={"samples": "latent"}, outputs=["image"], widgets=[]),
)
def vae_decode(ctx: g.Context, *, vae: g.ModelHandle, latent: g.LatentValue, tiled: bool, tile_size: int, overlap: int,
               crop_to: str = "") -> dict:
    _check_vae(vae, latent.samples.shape[1])
    entry = ctx.models.materialize(vae)
    shape = tuple(int(n) for n in latent.samples.shape)
    down = _spatial(vae.arch)
    vae_impl = vae_for(vae.descriptor)
    own = vae_impl.workspace  # a VAE that says what it needs also keeps to it (it works in chunks or tiles of its own)
    workspace = own(shape, entry.module) if own is not None else decode_workspace(shape, down, entry.module)
    fits = getattr(ctx.models, "fits", None)
    if not tiled and vae_impl.tile is None and fits is not None and not fits(workspace, entry):
        # A whole-image decode needs more activation memory than the card has beside the VAE: decode in tiles
        # instead of failing and retrying (the retry would only switch the memory mode, which does not help here).
        tiled = True
        ctx.log.info("decoding %dx%d whole needs about %.1f GB of activations beside the VAE, more than fits: decoding in %d px tiles",
                     shape[-1] * down, shape[-2] * down, workspace / 1e9, tile_size)
    if own is None and (tiled or vae_impl.tile is not None):
        side = max(1, min(tile_size if tiled else vae_impl.tile, vae_impl.tile or tile_size) // down)
        workspace = decode_workspace((1, shape[1], min(side, shape[-2]), min(side, shape[-1])), down, entry.module)
    with ctx.models.use(entry, workspace=workspace):
        nchw = vae_impl.decode(entry.module, latent.samples, tile=tile_size if tiled else None, overlap=overlap,
                               check=ctx.check_cancelled)
    if nchw.ndim == 5:  # a video VAE: [B, 3, F, H, W] -> the frames as one image batch
        nchw = nchw.permute(0, 2, 1, 3, 4).reshape(-1, *nchw.shape[1:2], *nchw.shape[-2:])
    nchw = _crop_to(ctx, nchw, crop_to, pixel_multiple(vae.arch))
    return {"image": g.ImageValue(tensor=nchw.permute(0, 2, 3, 1).contiguous())}


@g.node(
    id="SetLatentNoiseMask",
    version="1.0",
    title="Set latent noise mask",
    category="latent/inpaint",
    keywords=["SetLatentNoiseMask", "VAEEncodeForInpaint", "inpaint mask", "latent mask"],
    description="Attach an inpaint mask (1 = repaint, 0 = keep) to a latent; samplers keep the unmasked region on the original.",
    type_params={"A": g.arch()},
    inputs=[In("latent", "Latent<A>"), In("mask", "Mask")],
    outputs=[Out("latent", "Latent<A>")],
    device="cpu",
    comfy=g.comfy("SetLatentNoiseMask", inputs={"samples": "latent"}, outputs=["latent"], widgets=[]),
)
def set_latent_noise_mask(ctx: g.Context, *, latent: g.LatentValue, mask: g.MaskValue) -> dict:
    if latent.samples.ndim != 4:  # video / audio: per latent frame or along the length (latent.masks)
        b = latent.samples.shape[0]
        m = mask_for(mask.tensor, tuple(latent.samples.shape))
        if m.shape[0] not in (1, b):
            raise g.UserError(f"the mask has {m.shape[0]} items, the latent {b}")
        return {"latent": g.LatentValue(samples=latent.samples, arch=latent.arch, batch_index=latent.batch_index, fps=latent.fps,
                                         noise_mask=m.clamp(0, 1).expand(b, *m.shape[1:]).contiguous(), sample_rate=latent.sample_rate)}
    h, w = latent.samples.shape[-2:]
    m = mask.tensor.float().reshape(-1, 1, *mask.tensor.shape[-2:])
    m = F.interpolate(m, size=(h, w), mode="area" if m.shape[-1] >= w else "bilinear", **({} if m.shape[-1] >= w else {"align_corners": False}))
    b = latent.samples.shape[0]
    if m.shape[0] not in (1, b):
        raise g.UserError(f"the mask has {m.shape[0]} items, the latent {b}")
    return {"latent": g.LatentValue(samples=latent.samples, arch=latent.arch, noise_mask=m.clamp(0, 1).expand(b, 1, h, w).contiguous(),
                                     batch_index=latent.batch_index)}


@g.node(
    id="LatentBatch",
    version="1.0",
    title="Batch latents",
    category="latent/batch",
    keywords=["LatentBatch", "combine latents", "batch latents"],
    description="Concatenate latents into one batch; later items are resized to the first one's size (bilinear).",
    type_params={"A": g.arch()},
    inputs=[In("items", "Latent<A>", variadic=(2, None))],
    outputs=[Out("latent", "Latent<A>")],
    device="cpu",
)
def latent_batch(ctx: g.Context, *, items: list[g.LatentValue]) -> dict:
    first = items[0]
    size = tuple(first.samples.shape[-2:])
    for item in items:
        if item.samples.shape[1] != first.samples.shape[1]:
            raise g.UserError("cannot batch latents with different channel counts")
        if item.samples.ndim != first.samples.ndim or (item.samples.ndim == 5 and item.samples.shape[2] != first.samples.shape[2]):
            raise g.UserError("cannot batch latents of different kinds or frame counts")
    samples = torch.cat([i.samples.float() if i.samples.shape[-2:] == size else _resize(i.samples.float(), size, "bilinear") for i in items])
    mask = None
    if any(i.noise_mask is not None for i in items):
        masks = [torch.ones(i.samples.shape[0], 1, *i.samples.shape[2:-2], *size) if i.noise_mask is None
                 else _resize(i.noise_mask.float(), size, "bilinear") for i in items]
        mask = torch.cat(masks)
    return {"latent": g.LatentValue(samples=samples, arch=first.arch, noise_mask=mask)}
