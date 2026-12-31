"""Qwen-Image 2.1 nodes: LoadQwenImage21Model (the transformer), TextEncodeQwenImage21 (text to image) and
TextEncodeQwenImage21Edit (a prompt with condition images: edit, multi-reference). The text encoder is LoadTextEncoder
(family qwen_image21, a Qwen3-VL-8B file), the VAE is LoadVAE (the Qwen-Image 2.1 RGBA VAE); sampling, latents, LoRA and
VAE encode / decode are the shared nodes."""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_core.families.qwen_image21 import config as C
from graft_core.families.qwen_image21 import loaders  # noqa: F401  (registers the model loader)
from graft_core.families.qwen_image21.family import ARCH, TITLE
from graft_core.families.qwen_image21.adapter import SLOTS, check_slots
from graft_core.families.qwen_image21.inspect import NotQwenImage21, inspect, variant_of
from graft_core.families.qwen_image21.text import encode
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.text.schedule import schedulable

MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1}


def _nbytes(path, info, weight_dtype: str) -> int:
    size = path.stat().st_size
    if weight_dtype == "auto" or info.gguf or info.quant:
        return size
    return int(size * _BYTES[weight_dtype] / _BYTES.get(info.storage, 2))


@g.node(
    id="LoadQwenImage21Model",
    was=["LoadQwenImage21"],
    version="1.1",
    title="Load Qwen-Image 2.1 model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "qwen image 2.1", "qwen-image-2.1", "turbo", "diffusion model loader", "load unet", "load diffusion model",
        "unet",
    ],
    description="Load a Qwen-Image 2.1 transformer (base or Turbo) from a single file: bf16, fp8, int8 / ConvRot int8 and the "
                "other quantised formats stay as stored, GGUF stays GGUF. variant picks the schedule (base: 40 steps with the "
                "release's shift; Turbo: its 8 saved sigmas); auto reads it from the file name. Use with Load text encoder "
                "(a Qwen3-VL-8B file) and Load VAE (the Qwen-Image 2.1 VAE).",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ARCH)),
        In("variant", "String", default="auto", choices=["auto", *C.VARIANTS],
           description="The schedule. auto: turbo when the file name says so, else base. Pick turbo for a base file with the "
                       "Turbo LoRA, 8step / 5step for a base file with the matching step LoRA (its own sigmas, no shift, CFG 1)."),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the file; quantised and GGUF files stay as stored). Compute is bf16."),
        In("kv_cache", "Bool", default=True, advanced=True,
           description="Keep the text keys and values of the first step for the later ones (same image, less work per step)."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_qwen_image21(ctx: g.Context, *, file: g.ModelFileRef, variant: str, weight_dtype: str, kv_cache: bool, memory_mode: str,
                      residency: str = "auto") -> dict:
    if variant not in ("auto", *C.VARIANTS) or weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"variant must be auto or one of {C.VARIANTS}, weight_dtype one of {WEIGHT_DTYPES}, memory_mode one of "
                          f"{MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect(path)
    except (NotQwenImage21, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    chosen = variant_of(name, variant)
    nbytes = _nbytes(path, info, weight_dtype)
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=ARCH,
                     nbytes=nbytes, variant=chosen, sampling=C.sampling_block(chosen), compute_dtype="bf16", weight_dtype=weight_dtype,
                     storage=info.storage, memory_mode=memory_mode, options={"kv_cache": bool(kv_cache)})
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: %s %s (%s), %d blocks, width %d, file storage %s%s, about %.2f GB, KV cache %s", name, TITLE, chosen,
                 "set by the node" if variant != "auto" else "from the file name", info.config.layers, info.config.inner, info.storage,
                 f" ({info.quant})" if info.quant else "", nbytes / 1e9, "on" if kv_cache else "off")
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="TextEncodeQwenImage21",
    references=g.refs.words_only("TextEncodeQwenImage21Edit"),
    version="1.0",
    title="Text encode (Qwen-Image 2.1)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "prompt", "positive prompt", "negative prompt", "qwen image 2.1", "qwen3-vl"],
    description="Encode a prompt for Qwen-Image 2.1 with its Qwen3-VL-8B text encoder (the release's template and layer). "
                "Plain text: weight markup is removed. The model samples without guidance; a negative prompt is only read with CFG above 1.",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[
        In("clip", "Clip<A>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
    ],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
@schedulable("text")
def text_encode_qwen_image21(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    context, _ = encode(ctx, clip, text)
    ctx.log.info("encoded %d tokens", context.shape[1])
    return {"conditioning": g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=context)])}


def _pictures(images: list[g.ImageValue | None], alphas: list[g.MaskValue | None]) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    """Every picture of the wired inputs, in input order (each picture of a batch is its own condition image): RGB
    [H, W, 3] and its alpha [H, W] (1 = opaque) or None."""
    from graft_core.image.tensors import rgb_of

    out = []
    for k, (image, alpha) in enumerate(zip(images, alphas), start=1):
        if image is None:
            if alpha is not None:
                raise g.UserError(f"alpha{k} is wired without image{k}")
            continue
        rgb = rgb_of(image, f"image{k}")
        a = None
        if alpha is None and image.tensor.shape[-1] == 4:  # an RGBA image carries its own alpha
            alpha = g.MaskValue(tensor=image.tensor[..., 3].float())
        if alpha is not None:
            a = alpha.tensor.float().reshape(-1, *alpha.tensor.shape[-2:])
            if a.shape[0] not in (1, rgb.shape[0]):
                raise g.UserError(f"alpha{k} has {a.shape[0]} masks for {rgb.shape[0]} pictures")
            a = a.expand(rgb.shape[0], *a.shape[1:])
        out += [(rgb[i], None if a is None else a[i]) for i in range(rgb.shape[0])]
    return out


def _resized(rgb: torch.Tensor, alpha: torch.Tensor | None, side: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The picture at about side x side pixels with its aspect, sides multiples of 32 (Lanczos), and its alpha (ones
    when it has none), [1, h, w, 3] and [1, h, w] in 0..1."""
    from graft_core.image.scale import resize_image, resize_mask
    from graft_core.text.vision.resize import area_size

    h, w = rgb.shape[:2]
    tw, th = area_size(w, h, target=side * side, multiple=C.PIXEL_MULTIPLE)
    tw, th = max(tw, C.PIXEL_MULTIPLE), max(th, C.PIXEL_MULTIPLE)
    pic = resize_image(rgb[None], tw, th, "lanczos").clamp(0, 1)
    if alpha is None:
        return pic, torch.ones(1, th, tw)
    if tuple(alpha.shape) != (h, w):
        alpha = resize_mask(alpha[None], w, h)[0]
    return pic, resize_mask(alpha[None], tw, th, "lanczos").clamp(0, 1)


_N = C.MAX_REFERENCES


@g.node(
    id="TextEncodeQwenImage21Edit",
    references=g.refs.slots(picture=["image_1", "image_2", "image_3", "image_4", "image_5", "image_6"], words={"picture": "the {nth} image"}, pairs=True),
    version="1.1",
    title="Text encode with images (Qwen-Image 2.1)",
    category="conditioning/text-encode",
    keywords=["TextEncodeQwenImageEditPlus", "qwen image 2.1 edit", "image edit", "reference image", "multi reference",
              "ti2i", "instruct edit", "ReferenceLatent"],
    description="Encode an instruction with one or more condition images for Qwen-Image 2.1 (edit, combine, restyle). Each "
                "picture is resized to about resolution x resolution pixels at its own aspect ratio (sides multiples of 32); "
                "that one picture goes to the Qwen3-VL-8B text encoder (alpha composited over white) and through the VAE "
                "(with alpha) into the latent tokens the transformer sees. Every picture of a batch is its own condition "
                "image, in input order. latent is an empty target sized like the last picture; encode a negative prompt "
                "with the same pictures when CFG is above 1.",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[
        In("clip", "Clip<A>", label="Text encoder"),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("image_1", "Image", was=["image1"]),
        *[In(f"image_{k}", "Image", optional=True, was=[f"image{k}"]) for k in range(2, _N + 1)],
        *[In(f"alpha_{k}", "Mask", optional=True, was=[f"alpha{k}"], description=f"Alpha of image_{k}: 1 = opaque (none: opaque).") for k in range(1, _N + 1)],
        In("resolution", "Int", default=C.REFERENCE_SIDE, min=256, max=2048, step=32,
           description="Side of the square area each picture and the target latent are sized to (the release uses 1024)."),
    ],
    outputs=[Out("conditioning", "Conditioning<A>"), Out("latent", "Latent<A>")],
    device="gpu",
    models=["clip", "vae"],
    cache="disk",
)
def text_encode_qwen_image21_edit(ctx: g.Context, *, clip: g.ModelHandle, vae: g.ModelHandle, text: str, resolution: int,
                                  **pictures) -> dict:
    from graft_core.components.vae import wan
    from graft_core.conditioning import references
    from graft_core.text.vision.resize import area_size

    images = [pictures.get(f"image_{k}") for k in range(1, _N + 1)]
    alphas = [pictures.get(f"alpha_{k}") for k in range(1, _N + 1)]
    pics = [_resized(rgb, a, int(resolution)) for rgb, a in _pictures(images, alphas)]
    if not pics:
        raise g.UserError("wire at least one condition image")
    if vae.descriptor.get("latent_channels") not in (None, C.LATENT_CHANNELS):
        raise g.UserError("use the Qwen-Image 2.1 VAE (64 latent channels)")
    rgba = vae.descriptor.get("image_channels") == 4
    vision = [torch.cat([p[0], a[0, ..., None]], dim=-1) for p, a in pics]  # [h, w, 4]: composited over white for the encoder
    try:
        context, slots = encode(ctx, clip, text, vision)
    except ValueError as err:
        raise g.UserError(f"the text encoder could not take the pictures: {err}") from err
    entry = ctx.models.materialize(vae)
    latents = []
    with ctx.models.use(entry):
        for p, a in pics:
            pixels = torch.cat([p, a[..., None]], dim=-1) if rgba else p
            latents.append(wan.encode(entry.module, pixels.permute(0, 3, 1, 2).contiguous(), check=ctx.check_cancelled))
    try:
        check_slots(slots, [tuple(z.shape[-2:]) for z in latents])
    except ValueError as err:
        raise g.UserError(str(err)) from err
    cond = g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=context, extras={SLOTS: slots})])
    for z in latents:
        cond = references.add(cond, z)
    h, w = pics[-1][0].shape[1:3]
    tw, th = area_size(w, h, target=int(resolution) ** 2, multiple=C.PIXEL_MULTIPLE)
    target = torch.zeros(1, C.LATENT_CHANNELS, max(th, C.PIXEL_MULTIPLE) // C.SPATIAL, max(tw, C.PIXEL_MULTIPLE) // C.SPATIAL)
    ctx.log.info("encoded %d tokens with %d condition image(s) (%s), target %dx%d", context.shape[1], len(pics),
                 ", ".join(f"{p.shape[2]}x{p.shape[1]}" for p, _ in pics), target.shape[-1] * C.SPATIAL, target.shape[-2] * C.SPATIAL)
    return {"conditioning": cond, "latent": g.LatentValue(samples=target, arch=ARCH)}
