"""HunyuanVideo 1.5 nodes: LoadHunyuanVideo15Model, LoadHunyuanVideo15TextEncoder, LoadHunyuanVideo15GlyphEncoder,
TextEncodeHunyuanVideo15, EmptyHunyuanVideo15Latent, HunyuanVideo15ImageToVideo, HunyuanVideo15LatentUpsample,
HunyuanVideo15SuperResolution. The VAE loads with the core Load VAE
(it registers in the VAE registry on import), sampling, LoRA and the video VAE nodes are the shared ones. Imports every
declaration module so one `modules` entry in pyproject collects them all."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit.descriptors import component, file_identity, handle
from graft_core.toolkit.weights import estimate_bytes, storage_dtype, WeightsFormatError
from graft_core.toolkit import sampling as extensions
from graft_core.toolkit.sampling import with_inputs
from graft_core.toolkit.text import schedulable
from graft_core.toolkit.video import latent_frames, with_samples

from graft_hunyuan_video import downloads as _downloads  # noqa: F401  (the files Graft offers to download)
from graft_hunyuan_video import family, rules, sr, vae  # noqa: F401  (arch id, family spec, header rules, VAE registration)
from graft_hunyuan_video.adapter import COND_KEY, VISION_KEY
from graft_hunyuan_video.config import ARCH, FRAMES_RULE, SPATIAL, TEMPORAL, VARIANTS, VISION_TOKENS
from graft_hunyuan_video.loaders import LOADER
from graft_hunyuan_video.network import NotHunyuanVideo15, inspect

MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
VARIANT_CHOICES = ["auto", *VARIANTS]
FPS = family.LATENT.fps


@g.node(
    id="LoadHunyuanVideo15Model",
    version="1.0",
    title="Load HunyuanVideo 1.5 model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "hunyuan video 1.5", "hunyuanvideo", "text to video", "image to video", "diffusion model loader",
        "load diffusion model", "load unet", "unet",
    ],
    description="Load a HunyuanVideo 1.5 transformer (480p or 720p, text or image to video, cfg- or step-distilled, or the 720p / "
                "1080p super-resolution one) from a single file: bf16 / fp16 / scaled fp8 safetensors, kept in the file's format. "
                "The variant (and so the flow shift, step count and CFG the release uses) is read from the file; set it when the "
                "file does not say. 480p: shift 5, CFG 6, 50 steps; 720p T2V shift 9, I2V shift 7; cfg-distilled files CFG 1; the "
                "step-distilled 480p I2V file 8 to 12 steps at CFG 1; super-resolution shift 2, CFG 1, 6 steps (720p) or 8 (1080p).",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", "hunyuan_video15")),
        In("variant", "String", default="auto", choices=VARIANT_CHOICES, advanced=True,
           description="auto: from the file's metadata or name. Sets the flow shift (the Sampler's steps and CFG stay yours)."),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the linear weights (auto: as the file). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_hunyuan_video15_model(ctx: g.Context, *, file: g.ModelFileRef, variant: str, weight_dtype: str, memory_mode: str,
                               residency: str = "auto") -> dict:
    if variant not in VARIANT_CHOICES or weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"variant must be one of {VARIANT_CHOICES}, weight_dtype one of {WEIGHT_DTYPES} and memory_mode one of "
                          f"{MEMORY_MODES}, got {variant!r} / {weight_dtype!r} / {memory_mode!r}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect(path)
    except (NotHunyuanVideo15, WeightsFormatError, ValueError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    chosen = info.variant if variant == "auto" else variant
    if info.config.super_resolution != chosen.startswith(("720p_sr", "1080p_sr")):
        ctx.log.warning("%s has a %d-channel input; variant %s is for the %s files", name, info.config.in_channels, chosen,
                        "super-resolution" if chosen.endswith("sr_distilled") else "text / image to video")
    elif info.config.meanflow and not chosen.endswith(("step_distilled", "sr_distilled")):
        ctx.log.warning("%s has the MeanFlow time embedder of the step-distilled release; variant %s may not fit it", name, chosen)
    nbytes = estimate_bytes(path, storage_dtype(weight_dtype))
    steps, cfg = family.defaults(chosen)
    desc = component(LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=ARCH,
                     nbytes=nbytes, sampling=family.sampling_block(chosen), compute_dtype="bf16", weight_dtype=weight_dtype,
                     memory_mode=memory_mode, storage=info.storage, variant=chosen)
    if info.config.meanflow:
        desc = extensions.with_hook(desc, family.MEANFLOW_HOOK)
    desc = g.with_residency(desc, residency)
    c = info.config
    ctx.log.info("transformer %s: HunyuanVideo 1.5 %s (%s), %d blocks of %d x %d, %s layout, storage %s held as %s, about %.2f GB; "
                 "release sampling: shift %s, %d steps, CFG %s", name, chosen, VARIANTS[chosen][0], c.layers, c.heads, c.head_dim,
                 info.layout, info.storage, weight_dtype, nbytes / 1e9, family.sampling_block(chosen)["shift"]["shift"], steps, cfg)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="LoadHunyuanVideo15TextEncoder",
    version="1.1",
    title="Load HunyuanVideo 1.5 text encoder",
    category="loaders/text-encoders",
    keywords=["CLIPLoader", "DualCLIPLoader", "qwen2.5-vl", "qwen 2.5 vl 7b", "hunyuan video text encoder", "load clip"],
    description="Load the Qwen2.5-VL-7B text encoder of HunyuanVideo 1.5 (bf16, fp16 or fp8 safetensors; the same file as "
                "Qwen-Image's). Only the 26 layers the conditioning reads are built; the vision tower and lm_head are never loaded. "
                "device auto runs the encoder on the CPU when it does not fit the free accelerator memory; stream offloads it layer "
                "by layer.",
    inputs=[
        In("file", "ModelFile<text_encoder>", widget=g.w.model("text_encoder", "qwen25vl_7b")),
        In("weight_dtype", "String", default="auto", choices=["auto", "bf16", "fp8_e4m3fn"], advanced=True,
           description="Storage of the linear weights (auto: as the file). Compute is bf16.", was=["storage"]),
        In("device", "String", default="auto", choices=["auto", "gpu", "stream", "cpu"], advanced=True,
           description="auto: the accelerator when it fits the free memory, else the CPU; stream: offloaded layer by layer; cpu: never on the card."),
        g.residency_input(),
    ],
    outputs=[Out("clip", f"Clip<{ARCH}>", label="Text encoder")],
    device="cpu",
    cache="memory",
)
def load_hunyuan_video15_text_encoder(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, device: str, residency: str = "auto") -> dict:
    from graft_core.toolkit.text import load_text_encoder

    return {"clip": load_text_encoder(ctx, file, arch=ARCH, weight_dtype=weight_dtype, device=device, vision="off", residency=residency)}


@g.node(
    id="LoadHunyuanVideo15GlyphEncoder",
    version="1.0",
    title="Load HunyuanVideo 1.5 glyph encoder",
    category="loaders/text-encoders",
    keywords=["CLIPLoader", "byt5", "glyph", "text rendering", "hunyuan video"],
    description="Load the byT5-small glyph encoder of HunyuanVideo 1.5 (Glyph-SDXL-v2). It encodes the text a prompt quotes "
                "(\"...\" or curly quotes) so the video can show it written; prompts without quotes do not use it.",
    inputs=[
        In("file", "ModelFile<text_encoder>", widget=g.w.model("text_encoder", "byt5_small")),
        In("device", "String", default="auto", choices=["auto", "gpu", "cpu"], advanced=True,
           description="auto follows the worker's memory mode; cpu keeps it off the card (it is small)."),
        g.residency_input(),
    ],
    outputs=[Out("glyph", f"Clip<{ARCH}>", label="Glyph encoder")],
    device="cpu",
    cache="memory",
)
def load_hunyuan_video15_glyph_encoder(ctx: g.Context, *, file: g.ModelFileRef, device: str, residency: str = "auto") -> dict:
    from graft_core.toolkit.text import load_text_encoder

    return {"glyph": load_text_encoder(ctx, file, arch=ARCH, device=device, residency=residency, expect=("byt5",))}


@g.node(
    id="TextEncodeHunyuanVideo15",
    version="1.0",
    title="Text encode (HunyuanVideo 1.5)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "TextEncodeHunyuanVideo15", "prompt", "negative prompt", "video prompt", "hunyuan"],
    description="Encode a prompt for HunyuanVideo 1.5: Qwen2.5-VL-7B with the release's system turn (layer 26 states), plus the "
                "byT5 glyph tokens of any quoted text when the glyph encoder is wired. Use a second encode (often empty) as the "
                "negative prompt; cfg-distilled models sample at CFG 1 without one.",
    inputs=[
        In("clip", f"Clip<{ARCH}>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("glyph", f"Clip<{ARCH}>", label="Glyph encoder", optional=True),
    ],
    outputs=[Out("conditioning", f"Conditioning<{ARCH}>")],
    device="gpu",
    models=["clip", "glyph"],
    chain=True,
    cache="disk",
)
@schedulable("text")
def text_encode_hunyuan_video15(ctx: g.Context, *, clip: g.ModelHandle, text: str, glyph: g.ModelHandle | None = None) -> dict:
    from graft_hunyuan_video.text import encode_prompt

    if clip.descriptor.get("encoder") == "byt5" or (glyph is not None and glyph.descriptor.get("encoder") not in (None, "byt5")):
        raise g.UserError("wire the Qwen2.5-VL encoder to Text encoder and the byT5 file to Glyph encoder")
    return {"conditioning": encode_prompt(ctx, clip, text, glyph)}


def _check_size(width: int, height: int, length: int) -> int:
    if width % SPATIAL or height % SPATIAL:
        raise g.UserError(f"HunyuanVideo 1.5 latents need sides that are multiples of {SPATIAL}, got {width}x{height}")
    if (length - 1) % TEMPORAL:
        raise g.UserError(f"HunyuanVideo 1.5 takes {FRAMES_RULE} frames (1, 5, ..., 49, ..., 121), got {length}")
    return latent_frames(family.LATENT, length)


@g.node(
    id="EmptyHunyuanVideo15Latent",
    version="1.1",
    title="Empty latent (HunyuanVideo 1.5)",
    category="latent/empty",
    keywords=["EmptyHunyuanVideo15Latent", "EmptyHunyuanLatentVideo", "empty video latent", "text to video"],
    description="A zero HunyuanVideo 1.5 video latent for text to video: 32 channels at 1/16 of the frame size, (frames - 1) / 4 + 1 "
                "latent frames (frames 4n+1), 24 fps. 480p is 848x480, 720p 1280x720.",
    inputs=[
        In("width", "Int", default=848, min=64, max=4096, step=16),
        In("height", "Int", default=480, min=64, max=4096, step=16),
        In("frames", "Int", default=49, min=1, max=1001, step=4, description="Frames (4n+1).", was=["length"]),
        In("batch", "Int", default=1, min=1, max=16),
    ],
    outputs=[Out("latent", f"Latent<{ARCH}>")],
    device="cpu",
)
def empty_hunyuan_video15_latent(ctx: g.Context, *, width: int, height: int, frames: int, batch: int) -> dict:
    t = _check_size(width, height, frames)
    shape = (int(batch), family.LATENT.channels, t, height // SPATIAL, width // SPATIAL)
    return {"latent": g.LatentValue(samples=torch.zeros(shape), arch=ARCH, fps=FPS)}


# Stays: a Pillow picture, whole-number sizes and 8-bit rounding, as diffusers' video processor (`cover_crop` works on floats).
def resize_crop(frame: torch.Tensor, width: int, height: int) -> Any:
    """diffusers' `VideoProcessor.resize(resize_mode="crop")`: scale to cover `width` x `height` (Lanczos), centre crop. A PIL picture."""
    from PIL import Image

    from graft_core.toolkit.images import to_pil

    pic = to_pil(frame)
    ratio, src_ratio = width / height, pic.width / pic.height
    src_w = width if ratio > src_ratio else pic.width * height // pic.height
    src_h = height if ratio <= src_ratio else pic.height * width // pic.width
    resized = pic.resize((src_w, src_h), resample=Image.LANCZOS)
    out = Image.new("RGB", (width, height))
    out.paste(resized, box=(width // 2 - src_w // 2, height // 2 - src_h // 2))
    return out


def _image_encoder(ctx: g.Context, file: g.ModelFileRef, residency: str) -> Any:
    from graft_core.toolkit.text import load_image_encoder

    path = ctx.resolve_model(file)
    key = f"graft.hunyuan_video15.siglip:{file_identity(file, path)}"
    return ctx.models.get(key, load=lambda: load_image_encoder(path, device="cpu", dtype=torch.bfloat16), bytes_hint=path.stat().st_size,
                          label=file.name or path.name, arch=ARCH, residency=residency)


def _with(cond: g.ConditioningValue, extras: dict[str, Any]) -> g.ConditioningValue:
    return g.ConditioningValue(arch=cond.arch, entries=[with_inputs(e, "Image to video (HunyuanVideo 1.5)", extras) for e in cond.entries])


@g.node(
    id="HunyuanVideo15ImageToVideo",
    version="1.1",
    title="Image to video (HunyuanVideo 1.5)",
    category="conditioning/video",
    keywords=["HunyuanVideo15ImageToVideo", "image to video", "i2v", "start image", "first frame", "siglip"],
    description="Condition a HunyuanVideo 1.5 I2V model on a start image: the image is scaled to cover width x height and centre "
                "cropped, encoded with the VAE into the first latent frame of the condition the transformer reads, and through "
                "the SigLIP image encoder into 729 tokens next to the prompt's. Both conditionings get it; the latent is empty "
                "(frames 4n+1, 24 fps). Use an I2V model file.",
    inputs=[
        In("positive", f"Conditioning<{ARCH}>"),
        In("negative", f"Conditioning<{ARCH}>"),
        In("vae", f"Vae<{ARCH}>", label="VAE", requires=["encoder"]),
        In("clip_vision", "ModelFile<clip_vision>", widget=g.w.model("clip_vision"),
           description="The SigLIP so400m-patch14-384 vision tower of the release.", was=["image_encoder"]),
        In("start_image", "Image"),
        In("width", "Int", default=848, min=64, max=4096, step=16),
        In("height", "Int", default=480, min=64, max=4096, step=16),
        In("frames", "Int", default=49, min=1, max=1001, step=4, description="Frames (4n+1).", was=["length"]),
        In("batch", "Int", default=1, min=1, max=16),
        g.residency_input(),
    ],
    outputs=[Out("positive", f"Conditioning<{ARCH}>"), Out("negative", f"Conditioning<{ARCH}>"), Out("latent", f"Latent<{ARCH}>")],
    device="gpu",
    models=["vae", "clip_vision"],
)
def hunyuan_video15_image_to_video(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, vae: g.ModelHandle,
                                   clip_vision: g.ModelFileRef, start_image: g.ImageValue, width: int, height: int, frames: int,
                                   batch: int, residency: str = "auto") -> dict:
    from graft_core.toolkit.family import vae_for
    from graft_core.toolkit.images import compute_device, pil_to_tensor, rgb_of
    from graft_core.toolkit.text import encode_images

    t = _check_size(width, height, frames)
    frame = rgb_of(start_image, "start_image")[0]
    pic = resize_crop(frame, width, height)
    pixels = pil_to_tensor(pic).permute(2, 0, 1)[None, :, None]  # [1, 3, 1, H, W]
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry):
        lat = vae_for(vae.descriptor).encode(entry.module, pixels, check=ctx.check_cancelled)
    lat = lat.float().cpu()
    enc = _image_encoder(ctx, clip_vision, residency)
    with ctx.models.use(enc, device=compute_device(ctx)), torch.inference_mode():
        tokens = encode_images(enc.module, [pic])["last_hidden_state"]
    tokens = tokens.float().cpu()
    if tokens.shape[1] != VISION_TOKENS:
        ctx.log.warning("the image encoder gave %d tokens; HunyuanVideo 1.5 was trained with SigLIP's %d", tokens.shape[1], VISION_TOKENS)
    extras = {COND_KEY: lat, VISION_KEY: tokens}
    ctx.log.info("HunyuanVideo 1.5 I2V: start image %dx%d -> latent %s, %d image tokens", width, height, tuple(lat.shape), tokens.shape[1])
    shape = (int(batch), family.LATENT.channels, t, height // SPATIAL, width // SPATIAL)
    return {"positive": _with(positive, extras), "negative": _with(negative, extras),
            "latent": g.LatentValue(samples=torch.zeros(shape), arch=ARCH, fps=FPS)}


def _upsampler(ctx: g.Context, file: g.ModelFileRef, residency: str) -> Any:
    path = ctx.resolve_model(file)
    key = f"graft.hunyuan_video15.upsampler:{file_identity(file, path)}"

    def load() -> Any:
        try:
            return sr.load(path)
        except (sr.NotUpsampler, WeightsFormatError, ValueError) as err:
            raise g.Unsupported(f"{file.name or path.name}: {err}") from err

    return ctx.models.get(key, load=load, bytes_hint=path.stat().st_size, label=file.name or path.name, arch=ARCH, residency=residency)


def _video_samples(latent: g.LatentValue) -> torch.Tensor:
    s = latent.samples
    if s.ndim == 4:
        s = s.unsqueeze(2)
    if s.ndim != 5 or s.shape[1] != family.LATENT.channels:
        raise g.UserError(f"expected a HunyuanVideo 1.5 video latent [B, {family.LATENT.channels}, T, H, W], got {tuple(s.shape)}")
    return s


@g.node(
    id="HunyuanVideo15LatentUpsample",
    version="1.1",
    title="Latent upsample (HunyuanVideo 1.5)",
    category="latent/upscale",
    keywords=["HunyuanVideo15LatentUpscaleWithModel", "latent upsampler", "super resolution", "720p", "1080p", "upscale video latent"],
    description="Bring a finished HunyuanVideo 1.5 latent (480p, or 720p for 1080p) to a larger frame size with the release's latent "
                "upsampler: each frame is resized to width x height / 16 and refined by the upsampler file (the 720p one for "
                "1280x720, the 1080p one for 1920x1088). Feed the result to Super-resolution (HunyuanVideo 1.5); decoding it "
                "directly gives a soft preview of the upscale.",
    inputs=[
        In("latent", f"Latent<{ARCH}>"),
        In("upscaler", "ModelFile<latent_upscaler>", widget=g.w.model("latent_upscaler"),
           description="hunyuanvideo15_latent_upsampler_720p or _1080p.", was=["upsampler"]),
        In("width", "Int", default=1280, min=64, max=4096, step=16),
        In("height", "Int", default=720, min=64, max=4096, step=16),
        g.residency_input(),
    ],
    outputs=[Out("latent", f"Latent<{ARCH}>")],
    device="gpu", models=["upscaler"],
)
def hunyuan_video15_latent_upsample(ctx: g.Context, *, latent: g.LatentValue, upscaler: g.ModelFileRef, width: int, height: int,
                                    residency: str = "auto") -> dict:
    from graft_core.toolkit.images import compute_device

    if width % SPATIAL or height % SPATIAL:
        raise g.UserError(f"HunyuanVideo 1.5 latents need sides that are multiples of {SPATIAL}, got {width}x{height}")
    samples = _video_samples(latent)
    entry = _upsampler(ctx, upscaler, residency)
    device = compute_device(ctx)
    with ctx.models.use(entry, device=device):
        out = sr.upsample(entry.module, samples, height // SPATIAL, width // SPATIAL, device)
    ctx.log.info("HunyuanVideo 1.5 latent upsample (%s): %s -> %s", sr.describe(entry.module), tuple(samples.shape), tuple(out.shape))
    if latent.noise_mask is not None:
        ctx.log.info("the noise mask ends here: super-resolution works on the whole picture")
    return {"latent": with_samples(latent, out, noise_mask=None, fps=latent.fps or FPS)}


@g.node(
    id="HunyuanVideo15SuperResolution",
    version="1.1",
    title="Super-resolution (HunyuanVideo 1.5)",
    category="conditioning/video",
    keywords=["HunyuanVideo15SuperResolution", "super resolution", "sr", "upscale video", "720p", "1080p", "refine"],
    description="Condition a HunyuanVideo 1.5 super-resolution model (720p or 1080p sr_distilled) on an upsampled latent from "
                "Latent upsample (HunyuanVideo 1.5): noise is added to it (noise_augmentation) and the transformer reads it next "
                "to a fresh noise latent, which this node outputs empty at the same size. Sample at CFG 1, 6 steps (720p) or 8 "
                "(1080p), denoise 1. For an image-to-video clip, wire the start image and the VAE so the first frame stays the "
                "picture; the prompt conditionings may be the ones the first pass used.",
    inputs=[
        In("positive", f"Conditioning<{ARCH}>"),
        In("negative", f"Conditioning<{ARCH}>"),
        In("latent", f"Latent<{ARCH}>", description="The upsampled latent."),
        In("noise_augmentation", "Float", default=sr.NOISE_AUGMENTATION, min=0.0, max=1.0, step=0.01,
           description="How much noise covers the upsampled latent: more lets the model redraw more detail, less keeps it closer."),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(), advanced=True, was=["noise_seed"],
           description="The noise added to the low-resolution clip."),
        In("vae", f"Vae<{ARCH}>", label="VAE", requires=["encoder"], optional=True),
        In("start_image", "Image", optional=True),
    ],
    outputs=[Out("positive", f"Conditioning<{ARCH}>"), Out("negative", f"Conditioning<{ARCH}>"), Out("latent", f"Latent<{ARCH}>")],
    device="gpu",
    models=["vae"],
)
def hunyuan_video15_super_resolution(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, latent: g.LatentValue,
                                     noise_augmentation: float, seed: int, vae: g.ModelHandle | None = None,
                                     start_image: g.ImageValue | None = None) -> dict:
    from graft_core.toolkit.family import vae_for
    from graft_core.toolkit.images import pil_to_tensor, rgb_of

    samples = _video_samples(latent).float().cpu()
    b, _, t, h, w = samples.shape
    low = sr.augment(samples, float(noise_augmentation), int(seed))
    extras: dict[str, Any] = {sr.SR_KEY: low}
    if start_image is not None:
        if vae is None:
            raise g.UserError("wire the VAE too: the start image is encoded into the first frame of the condition")
        pic = resize_crop(rgb_of(start_image, "start_image")[0], w * SPATIAL, h * SPATIAL)
        pixels = pil_to_tensor(pic).permute(2, 0, 1)[None, :, None]
        entry = ctx.models.materialize(vae)
        with ctx.models.use(entry):
            extras[COND_KEY] = vae_for(vae.descriptor).encode(entry.module, pixels, check=ctx.check_cancelled).float().cpu()

    def fit(cond: g.ConditioningValue) -> g.ConditioningValue:
        entries = []
        for e in cond.entries:
            e = with_inputs(e, "Super-resolution (HunyuanVideo 1.5)", extras, sr.SR_KEY)
            ex = dict(e.extras)
            old = ex.get(COND_KEY)
            if old is not None and tuple(torch.as_tensor(old).shape[-2:]) != (h, w):
                ex.pop(COND_KEY)
                ctx.log.warning("the conditioning's start image latent is for the first pass's size; wire start_image and the VAE "
                                "to keep the first frame at %dx%d", w * SPATIAL, h * SPATIAL)
            entries.append(g.CondEntry(cross_attn=e.cross_attn, pooled=e.pooled, extras=ex))
        return g.ConditioningValue(arch=cond.arch, entries=entries)

    ctx.log.info("HunyuanVideo 1.5 super-resolution: latent %s, noise augmentation %.2f%s", tuple(samples.shape), noise_augmentation,
                 ", start image" if COND_KEY in extras else "")
    return {"positive": fit(positive), "negative": fit(negative),
            "latent": with_samples(latent, torch.zeros(b, samples.shape[1], t, h, w), noise_mask=None, fps=latent.fps or FPS)}
