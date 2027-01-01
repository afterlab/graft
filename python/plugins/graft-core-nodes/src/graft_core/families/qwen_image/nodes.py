"""Qwen-Image nodes: LoadQwenImageModel (the transformer: Qwen-Image, 2512, Edit 2509 / 2511, Layered), TextEncodeQwenImage,
TextEncodeQwenImageEdit (the edit prompt with up to three pictures, which also become the reference latents), and the
Layered pair QwenImageLayeredInput (the input picture as the condition frame, the empty layer latent) and
QwenImageLayeredDecode (the RGBA layers). The text encoder is LoadTextEncoder (family qwen_image, a Qwen2.5-VL-7B
file; vision auto for the edit pictures), the VAE is LoadVAE (the Qwen-Image VAE; the Qwen-Image-Layered RGBA VAE for
Layered); sampling, latents, LoRA and VAE encode / decode are the shared nodes."""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_core.families.qwen_image import config as C
from graft_core.families.qwen_image import layered as L
from graft_core.families.qwen_image import loaders  # noqa: F401  (registers the model loader)
from graft_core.families.qwen_image import tatami  # noqa: F401  (registers Image to material (Tatami))
from graft_core.families.qwen_image import text as _text  # noqa: F401  (registers the recipe)
from graft_core.families.qwen_image.family import ARCH, LAYERED, TITLE
from graft_core.families.qwen_image.inspect import NotQwenImage, inspect
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.sampling import extensions
from graft_core.text.schedule import schedulable

MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
VARIANTS = ["auto", *C.CHOICES]
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1}


def _nbytes(path, info, weight_dtype: str) -> int:
    size = path.stat().st_size
    if weight_dtype == "auto" or info.gguf or info.quant:
        return size
    return int(size * _BYTES[weight_dtype] / _BYTES.get(info.storage, 2))


@g.node(
    id="LoadQwenImageModel",
    was=["LoadQwenImage"],
    version="1.1",
    title="Load Qwen-Image model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "qwen image", "qwen-image", "qwen image 2512", "qwen image edit", "2509", "2511", "qwen image layered", "20b",
        "diffusion model loader", "load unet", "gguf", "load diffusion model", "unet",
    ],
    description="Load a Qwen-Image transformer (20B) from a single file: Qwen-Image, 2512, Qwen-Image-Edit 2509 / 2511 or "
                "Qwen-Image-Layered. bf16, fp8 and mixed fp8 stay as stored, GGUF stays GGUF. Samples with true CFG (4 by default) "
                "and the release's shift. Use with Load text encoder (a Qwen2.5-VL-7B file) and Load VAE (the Qwen-Image VAE, or "
                "the Layered RGBA VAE for Layered). A Q4 GGUF with CFG does not fit 24 GB whole: set a VRAM budget to keep part "
                "of it on the card and stream the rest.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", (ARCH, f"{ARCH}.layered"))),
        In("variant", "String", default="auto", choices=VARIANTS,
           description="Which release the file is. Edit and text-to-image files have the same weights: auto reads layered (and a "
                       "2511 marker some conversions carry) from the file, then edit_2511 / edit_2509 (a name with edit and no 2511) "
                       "and 2512 from the file name. edit_2511 modulates the edit pictures at t = 0; base and 2512 sample the same way."),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the file; quantised and GGUF files stay as stored). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        In("budget_gb", "Float", default=0.0, min=0.0, max=256.0, step=0.5, advanced=True, label="VRAM budget (GB)",
           description="0: no cap. Otherwise the GB of this model kept on the card; the rest streams block by block (partial residency)."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_qwen_image(ctx: g.Context, *, file: g.ModelFileRef, variant: str, weight_dtype: str, memory_mode: str, budget_gb: float = 0.0,
                    residency: str = "auto") -> dict:
    if variant not in VARIANTS or weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"variant must be one of {VARIANTS}, weight_dtype one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect(path)
    except (NotQwenImage, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    layered = bool(info.config.use_additional_t_cond)
    chosen = C.variant_of(name, variant, layered, bool(info.config.zero_cond_t))
    if (chosen == "layered") != layered:
        raise g.Unsupported(f"{name}: " + ("a Qwen-Image-Layered transformer (it has the layer embedding): set variant to auto or layered"
                                           if layered else "not a Qwen-Image-Layered transformer (no layer embedding)"))
    nbytes = _nbytes(path, info, weight_dtype)
    extra = {"budget_gb": float(budget_gb)} if budget_gb and budget_gb > 0 else {}
    if chosen == "edit_2511":
        extra["zero_cond_t"] = True
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype,
                     arch=LAYERED if layered else ARCH, nbytes=nbytes, variant=chosen, sampling=C.sampling_block(chosen),
                     compute_dtype="bf16", weight_dtype=weight_dtype, storage=info.storage, memory_mode=memory_mode, options=extra)
    if extra.get("zero_cond_t"):
        desc["key"] += ":zero_cond_t"
    if layered:
        desc = extensions.with_hook(desc, L.HOOK)
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: %s (%s), %d blocks, width %d, file storage %s%s, about %.2f GB%s", name,
                 C.VARIANTS[f"{ARCH}.{chosen}"], "set by the node" if variant != "auto" else "from the file name", info.config.num_layers,
                 info.config.inner, info.storage, f" ({info.quant})" if info.quant else "", nbytes / 1e9,
                 f", VRAM budget {budget_gb:g} GB" if extra else "")
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="TextEncodeQwenImage",
    references=g.refs.words_only("TextEncodeQwenImageEdit"),
    version="1.0",
    title="Text encode (Qwen-Image)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "prompt", "positive prompt", "negative prompt", "qwen image", "qwen2.5-vl"],
    description="Encode a prompt for Qwen-Image with its Qwen2.5-VL-7B text encoder (the release's template and layer, up to 1024 "
                "tokens). Plain text: weight markup is removed. Qwen-Image samples with true CFG, so the negative prompt is read "
                "(an empty one is the release's single space).",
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
def text_encode_qwen_image(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    context = _text.encode(ctx, clip, text)
    ctx.log.info("encoded %d tokens", context.shape[1])
    return {"conditioning": g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=context)])}


def _pictures(*images: g.ImageValue | None) -> list[torch.Tensor]:
    """The first item of every connected image, `[1, H, W, C]`."""
    return [img.tensor[:1] for img in images if img is not None]


def _encode_rgb(ctx: g.Context, vae: g.ModelHandle, pixels: torch.Tensor) -> torch.Tensor:
    """`[1, H, W, C]` 0..1 -> a model-space latent `[1, 16, h, w]` (RGB; an RGBA VAE adds an opaque alpha)."""
    from graft_core.components.vae.registry import vae_for

    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry):
        return vae_for(vae.descriptor).encode(entry.module, pixels[..., :3].permute(0, 3, 1, 2).contiguous(), check=ctx.check_cancelled)


@g.node(
    id="TextEncodeQwenImageEdit",
    version="1.0",
    title="Text encode (Qwen-Image-Edit)",
    category="conditioning/text-encode",
    keywords=["TextEncodeQwenImageEditPlus", "qwen image edit", "edit prompt", "2509", "2511", "reference image", "multi image edit"],
    description="Encode an edit instruction for Qwen-Image-Edit 2509 / 2511 with up to three pictures: the text encoder reads each "
                "picture (at about 384x384) as \"Picture 1\", \"Picture 2\" ... before the instruction, and with a VAE connected each "
                "picture is also encoded (at about 1024x1024) as a reference the model edits from. Encode the negative prompt with "
                "this node and the same pictures too (an empty negative is the release's single space). Set the output size with "
                "Empty latent (about 1024x1024 in the last picture's aspect is the release's default).",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[
        In("clip", "Clip<A>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("image_1", "Image", optional=True, label="Picture 1"),
        In("image_2", "Image", optional=True, label="Picture 2"),
        In("image_3", "Image", optional=True, label="Picture 3"),
        In("vae", "Vae<A>", optional=True, label="VAE",
           description="The Qwen-Image VAE: the pictures also become reference latents (leave unset to add them with Reference latent)."),
    ],
    references=g.refs.slots(picture=["image_1", "image_2", "image_3"], words={"picture": "Picture {n}"}, pairs=True),
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="gpu",
    models=["clip", "vae"],
    cache="disk",
)
@schedulable("text")
def text_encode_qwen_image_edit(ctx: g.Context, *, clip: g.ModelHandle, text: str, image_1: g.ImageValue | None = None,
                                image_2: g.ImageValue | None = None, image_3: g.ImageValue | None = None,
                                vae: g.ModelHandle | None = None) -> dict:
    from graft_core.conditioning import references

    pictures = _pictures(image_1, image_2, image_3)
    context = _text.encode_edit(ctx, clip, text, pictures)
    cond = g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=context)])
    sizes = []
    if vae is not None:
        for pic in pictures:
            w, h = L.bucket_size(int(pic.shape[2]), int(pic.shape[1]), 1024)
            latent = _encode_rgb(ctx, vae, L.resized(pic[0], w, h)[None])
            cond = references.add(cond, latent)
            sizes.append(f"{w}x{h}")
    ctx.log.info("encoded %d tokens with %d picture(s)%s", context.shape[1], len(pictures),
                 f", references {', '.join(sizes)}" if sizes else "")
    return {"conditioning": cond}


def _rgba_vae(vae: g.ModelHandle) -> None:
    if vae.descriptor.get("image_channels") != 4:
        raise g.UserError("Qwen-Image-Layered needs its RGBA VAE (Load VAE with the Qwen-Image-Layered VAE file)")


@g.node(
    id="QwenImageLayeredInput",
    version="1.0",
    title="Qwen-Image-Layered input",
    category="conditioning/image",
    keywords=["qwen image layered", "layer decomposition", "split into layers", "rgba layers", "psd layers"],
    description="Prepare a picture for Qwen-Image-Layered: it is resized to the release's bucket (about 640x640 or 1024x1024 in its "
                "aspect), encoded with the Layered RGBA VAE and attached to both prompts as the picture to split; the latent holds "
                "the recomposed picture and the layers to sample (one batch row each). Caption the picture in the positive prompt (the release captions "
                "it itself when the prompt is empty; here write the caption, or generate one with a describe node).",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>"),
        In("vae", "Vae<A>", label="VAE", description="The Qwen-Image-Layered RGBA VAE."),
        In("image", "Image"),
        In("alpha", "Mask", optional=True, description="1 = opaque (resized to the image); without one the picture is opaque."),
        In("layers", "Int", default=C.LAYERS, min=1, max=16, description="RGBA layers to split the picture into."),
        In("resolution", "String", default=str(C.RESOLUTION), choices=[str(r) for r in C.RESOLUTIONS],
           description="The release's bucket (640 is recommended for this version)."),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>"), Out("latent", "Latent<A>")],
    device="gpu",
    models=["vae"],
)
def qwen_image_layered_input(ctx: g.Context, *, positive: g.ConditioningValue, negative: g.ConditioningValue, vae: g.ModelHandle,
                             image: g.ImageValue, alpha: g.MaskValue | None = None, layers: int = C.LAYERS,
                             resolution: str = str(C.RESOLUTION)) -> dict:
    from graft_core.components.vae import wan
    from graft_core.conditioning import references

    _rgba_vae(vae)
    if int(resolution) not in C.RESOLUTIONS:
        raise g.UserError(f"resolution must be one of {list(C.RESOLUTIONS)}")
    if not 1 <= int(layers) <= 16:
        raise g.UserError("layers must be 1 to 16")
    if image.tensor.shape[0] > 1:
        ctx.log.warning("the image is a batch of %d: the first picture is split", image.tensor.shape[0])
    pic = L.rgba_picture(image.tensor[0], None if alpha is None else alpha.tensor.reshape(-1, *alpha.tensor.shape[-2:])[0])
    w, h = L.bucket_size(int(pic.shape[1]), int(pic.shape[0]), int(resolution))
    pixels = L.resized(pic, w, h).permute(2, 0, 1)[None].contiguous()
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry):
        cond = wan.encode(entry.module, pixels, check=ctx.check_cancelled)
    samples = torch.zeros(int(layers) + 1, cond.shape[1], cond.shape[-2], cond.shape[-1])  # frames as batch rows (adapter.py)
    ctx.log.info("picture %dx%d -> %dx%d bucket %s, %d layers (latent %s)", pic.shape[1], pic.shape[0], w, h, resolution, layers,
                 tuple(samples.shape))
    return {"positive": references.add(positive, cond), "negative": references.add(negative, cond),
            "latent": g.LatentValue(samples=samples, arch=LAYERED)}


@g.node(
    id="QwenImageLayeredDecode",
    version="1.0",
    title="Qwen-Image-Layered decode",
    category="latent/vae",
    keywords=["qwen image layered", "decode layers", "rgba layers", "transparent layers"],
    description="Decode a sampled Qwen-Image-Layered latent into its RGBA layers, top layer first (the release decodes the "
                "background first; the list is reversed so it stacks like Save layers as PSD and Load PSD): "
                "a list of images and a list of their alphas (1 = opaque). The latent's first row (the recomposed picture) is "
                "not part of the output; VAE decode shows every row in RGB.",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[In("vae", "Vae<A>", label="VAE"), In("latent", "Latent<A>")],
    outputs=[Out("layers", "List<Image>"), Out("alphas", "List<Mask>"), Out("count", "Int")],
    device="gpu",
    models=["vae"],
)
def qwen_image_layered_decode(ctx: g.Context, *, vae: g.ModelHandle, latent: g.LatentValue) -> dict:
    from graft_core.components.vae import wan

    _rgba_vae(vae)
    z = latent.samples
    if z.dim() != 4 or z.shape[0] < 2:
        raise g.UserError(f"a Qwen-Image-Layered latent is [layers + 1, 16, h, w] (Qwen-Image-Layered input), got {tuple(z.shape)}")
    frames = z[1:].flip(0)  # the release's rows run from the background up; the list runs from the top layer down
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry):
        rgba = torch.cat([wan.decode_all(entry.module, f[None], check=ctx.check_cancelled) for f in frames])
    layers = [g.ImageValue(tensor=x[None, :3].permute(0, 2, 3, 1).contiguous()) for x in rgba]
    alphas = [g.MaskValue(x[None, 3].contiguous()) for x in rgba]
    return {"layers": layers, "alphas": alphas, "count": len(layers)}
