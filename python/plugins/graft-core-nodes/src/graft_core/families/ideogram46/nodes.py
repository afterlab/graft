"""Ideogram 4.6 nodes: LoadIdeogram46Model (the transformer), TextEncodeIdeogram46, FitIdeogram46Reference (a reference
picture at a size the model takes, and the output latent of that size), Ideogram46MagicPrompt (the release's prompt
rewriter on the Qwen3-VL-8B), Ideogram46Caption (the JSON caption from fields) and Ideogram46Snapback (an edit keeps the
reference where it changed nothing). The text encoder is LoadTextEncoder (family ideogram46, a Qwen3-VL-8B file), the
VAE is LoadVAE (the FLUX.2 VAE with family ideogram46); references go through Reference latent; sampling, LoRA and VAE
encode / decode are the shared nodes."""

from __future__ import annotations

from typing import Any

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_core.families.ideogram46 import config as C
from graft_core.families.ideogram46 import loaders  # noqa: F401  (registers the model loader)
from graft_core.families.ideogram46 import prompt as P
from graft_core.families.ideogram46.family import ARCH, TITLE
from graft_core.families.ideogram46.inspect import NotIdeogram46, inspect
from graft_core.families.ideogram46.snapback import BLUR, CHANGE_THRESHOLD, FEATHER, snapback
from graft_core.families.ideogram46.text import conditioning, encode
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.text.schedule import schedulable

MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1}
_NC = "Ideogram 4.6 dev is under the Ideogram 4.6 Non-Commercial License: free to use below 1 million USD yearly revenue; above it you need a licence from Ideogram."


@g.node(
    id="LoadIdeogram46Model",
    version="1.0",
    title="Load Ideogram 4.6 model",
    category="loaders/diffusion-model",
    keywords=["UNETLoader", "ideogram", "ideogram 4.6", "diffusion model loader", "load unet", "load diffusion model", "unet"],
    description="Load the Ideogram 4.6 dev transformer from its single file: the int8 ConvRot file stays int8, the bf16 file bf16 "
                "(or fp8 by weight_dtype). variant sets the Sampler: dev 12 steps, 2step / 3step for the step LoRAs (the same "
                "schedule at 2 or 3 steps). Use with Load text encoder (a Qwen3-VL-8B file, family ideogram46) and Load VAE (the "
                "FLUX.2 VAE, family ideogram46). " + _NC,
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ARCH)),
        In("variant", "String", default="dev", choices=list(C.VARIANTS),
           description="dev: 12 steps. 2step / 3step: the step LoRAs' counts (load the LoRA with Load LoRA)."),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the file; int8 files stay int8). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_ideogram46(ctx: g.Context, *, file: g.ModelFileRef, variant: str, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if variant not in C.VARIANTS or weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"variant must be one of {C.VARIANTS}, weight_dtype one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect(path)
    except (NotIdeogram46, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    size = path.stat().st_size
    nbytes = size if weight_dtype == "auto" or info.quant else int(size * _BYTES[weight_dtype] / _BYTES.get(info.storage, 2))
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=ARCH,
                     nbytes=nbytes, variant=variant, sampling=C.sampling_block(variant), compute_dtype="bf16", weight_dtype=weight_dtype,
                     storage=info.storage, memory_mode=memory_mode)
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: %s %s, %d blocks, width %d, file storage %s%s, about %.2f GB", name, TITLE, variant, info.config.layers,
                 info.config.inner, info.storage, f" ({info.quant})" if info.quant else "", nbytes / 1e9)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="TextEncodeIdeogram46",
    references=g.refs.after("ReferenceLatent", latent="latent", words={"picture": "image {n}"}, size=g.refs.sized("FitIdeogram46Reference")),
    version="1.0",
    title="Text encode (Ideogram 4.6)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "prompt", "positive prompt", "negative prompt", "ideogram", "ideogram 4.6", "qwen3-vl"],
    description="Encode a prompt for Ideogram 4.6 with its Qwen3-VL-8B text encoder (the release's template, 13 layers). The model "
                "was trained on JSON captions (Ideogram 4.6 magic prompt or Ideogram 4.6 caption write them); plain text works "
                "too. At most 2048 tokens. It samples without guidance: a negative prompt is only read with CFG above 1.",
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
def text_encode_ideogram46(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    features = encode(ctx, clip, text)
    ctx.log.info("encoded %d tokens", features.shape[1])
    return {"conditioning": conditioning(features, ARCH)}


def reference_size(width: int, height: int) -> tuple[int, int]:
    """The pipeline's `_snap_reference_size`: at most 4096 x 4096 pixels, both sides down to multiples of 32."""
    step = C.REFERENCE_PIXELS
    scale = min(1.0, (C.MAX_REFERENCE_PIXELS / float(width * height)) ** 0.5)
    return max(step, int(width * scale) // step * step), max(step, int(height * scale) // step * step)


def _resize(rgb: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """`[H, W, 3]` in 0..1 -> `[height, width, 3]`, PIL bicubic on 8 bits (the release's resize)."""
    from PIL import Image

    if tuple(rgb.shape[:2]) == (height, width):
        return rgb
    pic = Image.fromarray((rgb.clamp(0, 1).numpy() * 255).round().astype(np.uint8))
    return torch.from_numpy(np.asarray(pic.resize((width, height), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0)


@g.node(
    id="FitIdeogram46Reference",
    version="1.0",
    title="Fit Ideogram 4.6 reference",
    category="conditioning/image",
    keywords=["ideogram", "ideogram 4.6", "reference", "edit", "image to image", "resize"],
    description="Size a reference picture as the release does (at most 4096 x 4096 pixels, sides down to multiples of 32, bicubic) "
                "and give the output latent its size, or width x height when they are set. Encode the picture with VAE encode and "
                "add it with Reference latent; the first reference sets the output size. Sides of 256 to 8192 pixels and an "
                "aspect ratio of at most 6:1.",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[
        In("image", "Image"),
        In("width", "Int", default=0, min=0, max=C.MAX_SIDE, step=C.PIXEL_MULTIPLE, description="Output width (0: the reference's)."),
        In("height", "Int", default=0, min=0, max=C.MAX_SIDE, step=C.PIXEL_MULTIPLE, description="Output height (0: the reference's)."),
    ],
    outputs=[Out("image", "Image"), Out("latent", "Latent<A>")],
    device="cpu",
)
def fit_ideogram46_reference(ctx: g.Context, *, image: g.ImageValue, width: int = 0, height: int = 0) -> dict:
    from graft_core.image.tensors import rgb_of

    rgb = rgb_of(image)
    h, w = rgb.shape[1:3]
    rw, rh = reference_size(w, h)
    problem = C.check_size(rw, rh, f"The reference ({w}x{h} before resizing)")
    if problem:
        raise g.UserError(problem)
    pictures = torch.stack([_resize(rgb[i], rw, rh) for i in range(rgb.shape[0])])
    ow, oh = (int(width), int(height)) if width and height else (rw, rh)
    if (width or height) and not (width and height):
        raise g.UserError("set both width and height, or neither (the reference's size)")
    if ow % C.PIXEL_MULTIPLE or oh % C.PIXEL_MULTIPLE:
        raise g.UserError(f"the output size must be a multiple of {C.PIXEL_MULTIPLE} pixels, not {ow}x{oh}")
    problem = C.check_size(ow, oh, "The output")
    if problem:
        raise g.UserError(problem)
    ctx.log.info("reference %dx%d -> %dx%d, output %dx%d", w, h, rw, rh, ow, oh)
    latent = torch.zeros(1, C.LATENT_CHANNELS, oh // C.SPATIAL, ow // C.SPATIAL)
    return {"image": g.ImageValue(tensor=pictures), "latent": g.LatentValue(samples=latent, arch=ARCH)}


_PICTURES = 4


@g.node(
    id="Ideogram46MagicPrompt",
    version="1.0",
    title="Ideogram 4.6 magic prompt",
    category="text/llm",
    keywords=["ideogram", "ideogram 4.6", "magic prompt", "prompt enhancer", "rewrite prompt", "json caption", "qwen3-vl"],
    description="Rewrite a short prompt into the JSON caption Ideogram 4.6 was trained on, as the release does: its LoRA on the "
                "Qwen3-VL-8B (Load LLM of the text encoder file), applied only while the text is written. Without pictures two "
                "calls (a brief, then the caption) for the width x height aspect ratio; with pictures one call that writes the "
                "edit instruction. The system prompts come with the release: system_prompts.json beside the LoRA file. " + _NC,
    inputs=[
        In("llm", "Opaque<graft.core.llm>", label="LLM"),
        In("lora", "ModelFile<lora>", widget=g.w.model("lora", "qwen3vl_8b"), description="The magic prompt LoRA."),
        In("prompt", "String", default="", multiline=True, widget=g.w.prompt()),
        In("width", "Int", default=C.DEFAULT_SIDE, min=1, max=C.MAX_SIDE, description="Text to image: the output's aspect ratio."),
        In("height", "Int", default=C.DEFAULT_SIDE, min=1, max=C.MAX_SIDE),
        *[In(f"image_{k}", "Image", optional=True, description="A reference picture (edit)." if k == 1 else "") for k in range(1, _PICTURES + 1)],
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("max_new_tokens", "Int", default=P.SAMPLING["max_new_tokens"], min=256, max=8192, advanced=True,
           description="Per call; an answer cut off at it is an error."),
    ],
    outputs=[Out("text", "String"), Out("brief", "String")],
    device="gpu",
    models=["llm"],
)
def ideogram46_magic_prompt(ctx: g.Context, *, llm: g.ModelHandle, lora: g.ModelFileRef, prompt: str, width: int, height: int, seed: int = 0,
                            max_new_tokens: int = 4096, **images: Any) -> dict:
    from PIL import Image

    from graft_core.image.tensors import rgb_of
    from graft_core.text.generate import generate_text

    if not prompt.strip():
        raise g.UserError("write a prompt")
    path = ctx.resolve_model(lora)
    try:
        systems = P.system_prompts(path)
        weights, scales = P.read_lora(path)
    except P.PromptError as err:
        raise g.UserError(str(err)) from err
    pictures = []
    for k in range(1, _PICTURES + 1):
        value = images.get(f"image_{k}")
        if value is not None:
            rgb = rgb_of(value, f"image_{k}")
            pictures += [Image.fromarray((rgb[i].clamp(0, 1).numpy() * 255).round().astype(np.uint8)) for i in range(rgb.shape[0])]
    sampling = {**P.SAMPLING, "max_new_tokens": int(max_new_tokens), "seed": int(seed)}

    def ask(system: str, user: str, shown: list[Any]) -> str:
        answer = generate_text(ctx, llm, user=user, system=system, images=[P.shrink(p) for p in shown], thinking=False, sampling=sampling,
                               writing=lambda model: P.hooked(model, weights, scales), on_token=lambda text: ctx.stream("text", text))
        return answer

    try:
        if pictures:
            text = P.parse_instruction(ask(systems[P.IMAGE_TO_IMAGE], P.image_to_image_turn(prompt, [p.size for p in pictures]), pictures))
            brief = ""
        else:
            ratio = P.lowest_terms(int(width), int(height))
            brief = P.parse_brief(ask(systems[P.TEXT_TO_IMAGE_BRIEF], P.text_to_image_turn(ratio, prompt), []))
            text = P.parse_caption(ask(systems[P.TEXT_TO_IMAGE_CAPTION], P.text_to_image_turn(ratio, brief), []))
    except P.PromptError as err:
        raise g.UserError(str(err)) from err
    ctx.log.info("magic prompt: %d characters%s", len(text), f" from a {len(brief)}-character brief" if brief else f", {len(pictures)} picture(s)")
    return {"text": text, "brief": brief}


@g.node(
    id="Ideogram46Caption",
    version="1.0",
    title="Ideogram 4.6 caption",
    category="text/combine",
    keywords=["ideogram", "ideogram 4.6", "json prompt", "json caption", "structured prompt"],
    description="Write the JSON caption Ideogram 4.6 reads from fields, in the release's key order. Elements: one per line, "
                "'text: <the words> | <how they look> | #RRGGBB, ...' for lettering, '<description> | #RRGGBB, ...' for "
                "anything else (colours optional, at most 5 an element and 16 for the style).",
    inputs=[
        In("description", "String", default="", multiline=True, widget=g.w.prompt(), description="What the picture is, in a sentence or two."),
        In("style", "String", default="photo", choices=["photo", "art"]),
        In("look", "String", default="", multiline=True, description="photo: camera and lens; art: the art style."),
        In("aesthetics", "String", default="", multiline=True),
        In("lighting", "String", default="", multiline=True),
        In("medium", "String", default="", description="photograph, oil painting, 3D render, ..."),
        In("colours", "String", default="", description="Style palette: #RRGGBB, comma separated."),
        In("background", "String", default="", multiline=True),
        In("elements", "String", default="", multiline=True),
    ],
    names_in=[],
    outputs=[Out("text", "String")],
    device="cpu",
)
def ideogram46_caption(ctx: g.Context, *, description: str, style: str, look: str, aesthetics: str, lighting: str, medium: str, colours: str,
                       background: str, elements: str) -> dict:
    try:
        text = P.caption(description=description, style=style, aesthetics=aesthetics, lighting=lighting, look=look, medium=medium,
                         colours=colours, background=background, elements=elements)
    except P.PromptError as err:
        raise g.UserError(str(err)) from err
    return {"text": text}


def _bytes(rgb: torch.Tensor) -> np.ndarray:
    return (rgb.clamp(0, 1).numpy() * 255).round().astype(np.uint8)


@g.node(
    id="Ideogram46Snapback",
    version="1.0",
    title="Ideogram 4.6 snapback",
    category="image/blend",
    keywords=["ideogram", "ideogram 4.6", "snapback", "edit", "keep unchanged", "restore background"],
    description="Bring an edit back to the reference picture's size (bicubic) and, where the edit changed nothing, back to the "
                "reference's own pixels: the change against the reference (blurred) above threshold, or the mask, marks what "
                "changed; feather blends it in, after the edit's colours are matched to the reference around it. As the "
                "release's pipeline does for an edit. Off: only the resize.",
    inputs=[
        In("image", "Image", description="The edit."),
        In("reference", "Image", description="The first reference picture, as loaded."),
        In("mask", "Mask", optional=True, description="Also counted as changed (1 = changed)."),
        In("enabled", "Bool", default=True, widget=g.w.toggle()),
        In("threshold", "Float", default=CHANGE_THRESHOLD, min=0.0, max=255.0, step=0.5, advanced=True,
           description="Mean change over RGB (0-255) that counts as changed."),
        In("blur", "Float", default=BLUR, min=0.0, max=64.0, step=0.5, advanced=True, description="Gaussian sigma of the change map, pixels."),
        In("feather", "Float", default=FEATHER, min=0.0, max=512.0, step=1.0, advanced=True, description="Width of the blend, pixels."),
    ],
    outputs=[Out("image", "Image")],
    device="cpu",
)
def ideogram46_snapback(ctx: g.Context, *, image: g.ImageValue, reference: g.ImageValue, mask: g.MaskValue | None = None, enabled: bool = True,
                        threshold: float = CHANGE_THRESHOLD, blur: float = BLUR, feather: float = FEATHER) -> dict:
    from graft_core.image.scale import resize_mask
    from graft_core.image.tensors import mask_of, rgb_of

    out, ref = rgb_of(image), rgb_of(reference, "reference")
    h, w = ref.shape[1:3]
    masks = None
    if mask is not None:
        m = mask_of(mask)
        if tuple(m.shape[-2:]) != (h, w):
            m = resize_mask(m, w, h, "nearest")
        masks = m > 0.5
    pictures = []
    for i in range(out.shape[0]):
        edit = _resize(out[i], w, h)
        if enabled:
            r = ref[min(i, ref.shape[0] - 1)]
            mk = None if masks is None else masks[min(i, masks.shape[0] - 1)].numpy()
            edit = torch.from_numpy(snapback(_bytes(edit), _bytes(r), mk, threshold=threshold, blur=blur, feather=feather).astype(np.float32) / 255.0)
        pictures.append(edit)
    return {"image": g.ImageValue(tensor=torch.stack(pictures))}
