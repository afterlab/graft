"""FLUX 3 nodes: LoadFlux3Model, LoadFlux3TextEncoder, TextEncodeFlux3, Flux3VAE, EmptyFlux3Latent, Flux3ReferenceImage,
Flux3LayoutBox, LoadFlux3Upsampler and Flux3PromptUpsample. Sampling, LoRA, references (Reference latent) and the VAE
encode / decode nodes are the core pack's shared ones."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit import references
from graft_core.toolkit.descriptors import component, derive, file_identity, handle
from graft_core.toolkit.weights import estimate_bytes, storage_dtype, WeightsFormatError, is_gguf
from graft_core.toolkit import sampling as extensions
from graft_core.packs import encoder_bytes, vision_projector
from graft_core.toolkit.text import encode_with, load_text_encoder, schedulable

from graft_flux2.flux3 import family, rules, upsampler  # noqa: F401  (arch ids, family spec, header rules)
from graft_flux2.flux3 import text as f3text
from graft_flux2.flux3.loaders import LOADER, UPSAMPLER_LOADER
from graft_flux2.flux3.network import UnsupportedTransformer, inspect_transformer

ARCH = family.ARCH
MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
DEVICES = ["auto", "gpu", "stream", "cpu"]
SOURCES = ["target", *(f"reference {i}" for i in range(1, 11))]
LLM = "Opaque<graft.core.llm>"


@g.node(
    id="LoadFlux3Model",
    version="1.0",
    title="Load FLUX 3 model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "flux3", "flux 3", "flux 3 image klein", "klein", "diffusion model loader", "load diffusion model", "load unet",
        "unet",
    ],
    description="Load a FLUX 3 Image Klein transformer from a single file (bf16 safetensors or GGUF, kept in the file's format). "
                "The distilled file (a flow map) samples in 16 Euler steps at CFG 1; the base file in 50 steps at CFG 3.5 with a "
                "negative prompt. Use the simple scheduler: on a full schedule it is exactly the release's.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", "flux3")),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the linear weights (auto: as the file; GGUF files stay quantised). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_flux3_model(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {WEIGHT_DTYPES} and memory_mode one of {MEMORY_MODES}, "
                          f"got {weight_dtype!r} / {memory_mode!r}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect_transformer(path)
    except (UnsupportedTransformer, WeightsFormatError, ValueError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    if info.arch == ARCH:
        ctx.log.warning("%s: a FLUX 3 transformer of an unknown size (width %d, text %d); loaded with sizes from the file", name,
                        info.width, info.text_width)
    if is_gguf(path) and weight_dtype != "auto":
        ctx.log.info("%s is GGUF: weight_dtype %s does not apply, its blocks stay quantised", name, weight_dtype)
    nbytes = estimate_bytes(path, storage_dtype(weight_dtype))
    desc = component(LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=info.arch,
                     nbytes=nbytes, sampling=family.sampling_block(), compute_dtype="bf16", weight_dtype=weight_dtype,
                     memory_mode=memory_mode, storage=info.storage, variant=info.variant)
    desc = extensions.with_hook(desc, family.HOOK, flow_map=info.flow_map)
    desc = g.with_residency(desc, residency)
    d = family.BASE if info.variant == "base" else family.DISTILLED
    ctx.log.info("transformer %s: FLUX 3 %s (%d mode / %d single blocks, width %d, text %d), file storage %s, held as %s, about %.2f GB, "
                 "memory mode %s; sample it in %d steps at CFG %g", name, "base" if info.variant == "base" else "distilled (flow map)",
                 info.config["num_layers"], info.config["num_single_layers"], info.width, info.text_width, info.storage, weight_dtype,
                 nbytes / 1e9, memory_mode, d["steps"], d["cfg"])
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=info.arch,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="LoadFlux3TextEncoder",
    version="1.1",
    title="Load FLUX 3 text encoder",
    category="loaders/text-encoders",
    keywords=["CLIPLoader", "flux3 text encoder", "qwen3-vl 4b", "qwen3vl_4b", "load clip"],
    description="Load the Qwen3-VL-4B text encoder of FLUX 3 (bf16, fp8 or int8 safetensors, or GGUF). Only the 32 layers the "
                "conditioning reads are built; the vision tower and lm_head are never loaded.",
    inputs=[
        In("file", "ModelFile<text_encoder>", widget=g.w.model("text_encoder", "qwen3vl_4b")),
        In("weight_dtype", "String", default="auto", choices=["auto", "bf16", "fp8_e4m3fn"], advanced=True,
           description="Storage of the linear weights (auto: as the file). Compute is bf16.", was=["storage"]),
        In("device", "String", default="auto", choices=DEVICES, advanced=True,
           description="auto: the accelerator when it fits the free memory, else the CPU; stream: offloaded layer by layer; cpu: never on the card."),
        g.residency_input(),
    ],
    outputs=[Out("clip", f"Clip<{ARCH}>", label="Text encoder")],
    device="cpu",
    cache="memory",
)
def load_flux3_text_encoder(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, device: str, residency: str = "auto") -> dict:
    return {"clip": load_text_encoder(ctx, file, arch=ARCH, weight_dtype=weight_dtype, device=device, vision="off", residency=residency)}


def encode(ctx: g.Context, clip: g.ModelHandle, prompt: str, max_length: int = f3text.MAX_LENGTH) -> Any:
    """The prompt through the recipe as written: the runtime's weight-markup stripping (which would eat the box table's
    brackets and the caption's line breaks) is bypassed by rendering the raw text."""
    base = f3text.RECIPE if int(max_length) == f3text.MAX_LENGTH else f3text.flux3_recipe(int(max_length))
    render = base.render
    recipe = replace(base, render=lambda _plain, images=None, videos=None: render(prompt, images, videos))
    return encode_with(ctx, clip, recipe, ["-"])


@g.node(
    id="TextEncodeFlux3",
    references=g.refs.after("graft.core/ReferenceLatent", latent="latent", words={"picture": "the {nth} image"},
                            size=g.refs.sized("Flux3ReferenceImage", set={"references": "one"}, set_several={"references": "several"})),
    version="1.0",
    title="Text encode (FLUX 3)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "flux3 prompt", "flux 3 prompt", "qwen3-vl prompt", "prompt", "negative prompt", "layout"],
    description="Encode a prompt for FLUX 3 with its Qwen3-VL-4B text encoder: the chat template, padded to a multiple of 80 tokens, "
                "the hidden states of layers 4, 8, ..., 32. The text is used as written (no weight markup; FLUX 3 reads long, "
                "detailed captions: see the FLUX 3 prompt upsampler). A layout (FLUX 3 layout box) is appended as the caption's box "
                "table; cite each box in the text as <id>. A negative prompt (base model) is a second encode.",
    inputs=[
        In("clip", f"Clip<{ARCH}>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("layout", "String", optional=True, description="Boxes from FLUX 3 layout box, written after the text as its box table."),
        In("max_length", "Int", default=f3text.MAX_LENGTH, min=80, max=f3text.MAX_LENGTH, step=80, advanced=True,
           description="Tokens kept per prompt (8192 as the release); longer prompts are cut off."),
    ],
    outputs=[Out("conditioning", f"Conditioning<{ARCH}>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
@schedulable("text", literal=True)
def text_encode_flux3(ctx: g.Context, *, clip: g.ModelHandle, text: str, layout: str | None = None, max_length: int = 8192) -> dict:
    prompt = text
    if layout:
        try:
            rows = f3text.parse_layout(layout)
        except (ValueError, TypeError) as err:
            raise g.UserError(f"layout: {err}") from err
        if rows:
            edit = any(str(r.get("from") or "target") != "target" or r.get("src") is not None for r in rows)
            try:
                prompt = f3text.with_table(prompt, rows, edit=edit)
            except ValueError as err:
                raise g.UserError(f"layout: {err}") from err
    out = encode(ctx, clip, prompt, max_length)
    embeds = out.embeds if isinstance(out.embeds, torch.Tensor) else torch.stack(list(out.embeds))
    real = int(out.mask.sum()) if out.mask is not None else embeds.shape[1]
    ctx.log.info("FLUX 3 prompt: %d tokens in a window of %d, conditioning %s", real, embeds.shape[1], tuple(embeds.shape))
    if real >= int(max_length):
        ctx.log.warning("the prompt reached %d tokens and was cut off", int(max_length))
    entry = g.CondEntry(cross_attn=embeds.float().cpu(), extras={"text_tokens": real})
    return {"conditioning": g.ConditioningValue(arch=ARCH, entries=[entry])}



@g.node(
    id="Flux3VAE",
    version="1.0",
    title="FLUX.2 VAE for FLUX 3",
    category="loaders/vae",
    keywords=["flux2 vae", "flux 3 vae", "vae for flux 3"],
    description="Use the FLUX.2 VAE (flux2-vae, from Load VAE) with FLUX 3: the same weights and latent space, typed for FLUX 3 "
                "latents so VAE encode / decode connect to FLUX 3's sampler and references.",
    type_params={"A": g.arch()},
    inputs=[In("vae", "Vae<A>", label="VAE")],
    outputs=[Out("vae", f"Vae<{ARCH}>", label="VAE", caps_from="vae")],
    device="cpu",
)
def flux3_vae(ctx: g.Context, *, vae: g.ModelHandle) -> dict:
    d = vae.descriptor
    if d.get("vae") != "flux2":
        raise g.UserError(f"{d.get('name', 'this VAE')} is not the FLUX.2 VAE (32 channels, batch-norm statistics) that FLUX 3 uses")
    return {"vae": derive(vae, arch=ARCH)}


@g.node(
    id="EmptyFlux3Latent",
    version="1.0",
    title="Empty latent (FLUX 3)",
    category="latent/empty",
    keywords=["empty latent image", "flux3 latent", "flux 3 latent"],
    description="A zero FLUX 3 latent for text to image: 128 channels at 1/16 of the image size (sides multiples of 16).",
    inputs=[
        In("width", "Int", default=1024, min=64, max=8192, step=16),
        In("height", "Int", default=1024, min=64, max=8192, step=16),
        In("batch", "Int", default=1, min=1, max=64),
    ],
    outputs=[Out("latent", f"Latent<{ARCH}>")],
    device="cpu",
)
def empty_flux3_latent(ctx: g.Context, *, width: int, height: int, batch: int) -> dict:
    if width % 16 or height % 16:
        raise g.UserError(f"FLUX 3 latents need sides that are multiples of 16, got {width}x{height}")
    shape = (int(batch), family.LATENT.channels, height // 16, width // 16)
    return {"latent": g.LatentValue(samples=torch.zeros(shape), arch=ARCH)}


@g.node(
    id="Flux3ReferenceImage",
    version="1.0",
    title="FLUX 3 reference image",
    category="image/transform",
    keywords=["flux3 edit", "reference image", "prepare reference", "flux 3 reference"],
    description="Size a picture as FLUX 3 takes a reference (diffusers' Flux3ImageProcessor, from BFL's pipeline). one: the only "
                "reference of an edit is kept whole: downscaled so its canvas fits under 4 megapixels, then reflect-padded to the "
                "16-pixel grid; generate at the canvas size (width, height) and crop the decoded picture back with the crop outputs. "
                "several: each reference of a multi-reference edit is fitted under 1 megapixel and centre-cropped to the grid. Then "
                "VAE encode (FLUX.2 VAE for FLUX 3) and Reference latent.",
    inputs=[
        In("image", "Image"),
        In("references", "String", default="one", choices=["one", "several"]),
    ],
    outputs=[Out("image", "Image"), Out("width", "Int"), Out("height", "Int"), Out("crop_x", "Int"), Out("crop_y", "Int"),
             Out("crop_width", "Int"), Out("crop_height", "Int")],
    device="cpu",
)
def flux3_reference_image(ctx: g.Context, *, image: Any, references: str = "one") -> dict:
    if references not in ("one", "several"):
        raise g.UserError(f"references must be one or several, got {references!r}")
    frames, box = [], None
    for pic in getattr(image, "tensor", image):
        out, box = reference_frame(pic, references == "one")
        frames.append(out)
    sizes = {tuple(f.shape) for f in frames}
    if len(sizes) != 1:
        raise g.UserError("the pictures of one batch came out at different sizes; use one FLUX 3 reference image node per picture")
    h, w = frames[0].shape[:2]
    left, top, right, bottom = box if box is not None else (0, 0, w, h)
    ctx.log.info("FLUX 3 reference: %dx%d (%s)%s", w, h, references,
                 f", the picture is {right - left}x{bottom - top} at {left},{top}" if box is not None else "")
    return {"image": g.ImageValue(torch.stack(frames)), "width": int(w), "height": int(h), "crop_x": int(left), "crop_y": int(top),
            "crop_width": int(right - left), "crop_height": int(bottom - top)}


def reference_frame(pic: torch.Tensor, whole: bool) -> tuple[torch.Tensor, tuple[int, int, int, int] | None]:
    """One picture `[H, W, C]` sized as diffusers' `Flux3ImageProcessor.preprocess` (`fill` when `whole`, else `crop`):
    a needed downscale runs on the 8-bit PIL image with the processor's own resize (Lanczos); padding (reflection, a
    mirror for pictures under one token) and centre cropping run on the float picture, so a picture that needs no
    downscale keeps its values. Returns the picture and, for `fill`, its (left, top, right, bottom) box in the canvas."""
    import numpy as np
    import PIL.Image
    from diffusers.modular_pipelines.flux3.image_processor import Flux3ImageProcessor

    proc = Flux3ImageProcessor()
    pic = pic[..., :3].float().clamp(0, 1)
    h, w = int(pic.shape[0]), int(pic.shape[1])
    probe = PIL.Image.new("RGB", (w, h))
    sized = proc._resize_if_canvas_exceeds_area(probe) if whole else proc._resize_if_exceeds_area(probe, 1024 * 1024)
    if sized.size != (w, h):  # the processor's own downscale, on the picture as 8 bits (what the release resizes)
        resized = proc._resize_if_canvas_exceeds_area(upsampler.pil(pic)) if whole else proc._resize_if_exceeds_area(upsampler.pil(pic), 1024 * 1024)
        pic = torch.from_numpy(np.asarray(resized.convert("RGB"), dtype=np.float32) / 255.0)
        h, w = int(pic.shape[0]), int(pic.shape[1])
    m = proc.config.vae_scale_factor
    if not whole:
        ch, cw = h - h % m, w - w % m
        top, left = (h - ch) // 2, (w - cw) // 2
        return pic[top : top + ch, left : left + cw].contiguous(), None
    ch, cw = proc._get_canvas_height_width(h, w)
    top, left = (ch - h) // 2, (cw - w) // 2
    if (ch, cw) != (h, w):
        mode = "reflect" if min(h, w) > m else "symmetric"
        pic = torch.from_numpy(np.pad(pic.numpy(), ((top, ch - h - top), (left, cw - w - left), (0, 0)), mode=mode))
    return pic.contiguous(), (left, top, left + w, top + h)


def _source(value: str) -> str:
    if value == "target":
        return "target"
    try:
        n = int(value.split()[-1])
    except (ValueError, IndexError):
        raise g.UserError(f"source must be one of {', '.join(SOURCES)}, got {value!r}") from None
    return f"ref_image_{n - 1}"


@g.node(
    id="Flux3LayoutBox",
    version="1.0",
    title="FLUX 3 layout box",
    category="conditioning/guidance",
    keywords=["layout box", "bounding box", "flux3 layout", "place object", "region prompt", "bbox"],
    description="Place one element of a FLUX 3 picture: a box (x0, y0, x1, y1 in 0..1) and what goes there. Chain several; the "
                "layout goes to the FLUX 3 prompt upsampler (which writes the caption around the boxes and keeps them exactly) or "
                "to Text encode (FLUX 3) (cite each box in the prompt as <id>). source target adds a new element; reference N moves "
                "or keeps an element of reference picture N (its box in that picture is source_box).",
    inputs=[
        In("layout", "String", optional=True, description="Boxes so far (chain FLUX 3 layout box nodes)."),
        In("id", "String", default="", description="A short id such as cup_1 (empty: obj_<n>)."),
        In("description", "String", default="", multiline=True, widget=g.w.prompt(), description="What the element is and looks like."),
        In("box", "String", default="0.25, 0.25, 0.75, 0.75", widget=g.w.bbox(single=True),
           description="Where it goes in the output: x0, y0, x1, y1 in 0..1 (empty: removed, for a reference element)."),
        In("source", "String", default="target", choices=SOURCES, description="target: new content; reference N: from that picture."),
        In("source_box", "String", default="", advanced=True, widget=g.w.bbox(single=True),
           description="Its box in the reference picture (x0, y0, x1, y1 in 0..1), for a reference source."),
    ],
    names_in=[],
    outputs=[Out("layout", "String")],
    device="cpu",
)
def flux3_layout_box(ctx: g.Context, *, layout: str | None = None, id: str = "", description: str = "", box: str = "", source: str = "target",
                     source_box: str = "") -> dict:
    try:
        rows = f3text.parse_layout(layout or "")
    except (ValueError, TypeError) as err:
        raise g.UserError(f"layout: {err}") from err
    origin = _source(source)
    tgt, src = references.box(box), references.box(source_box)
    if origin == "target" and (tgt is None or src is not None):
        raise g.UserError("a target box places new content: give its box, and no source_box")
    if origin != "target" and src is None:
        raise g.UserError(f"an element from {source} needs its source_box in that picture")
    rid = id.strip() or f"obj_{len(rows) + 1}"
    rows.append({"id": rid, "desc": description.strip(), "from": origin, "src": None if src is None else list(src),
                 "tgt": None if tgt is None else list(tgt)})
    return {"layout": json.dumps(rows, ensure_ascii=False)}


@g.node(
    id="LoadFlux3Upsampler",
    version="1.1",
    title="Load FLUX 3 prompt upsampler",
    category="loaders/llm",
    keywords=["flux3 pup", "prompt upsampler", "flux 3 prompt enhancer", "qwen3.5", "llm loader"],
    description="Load the FLUX 3 prompt upsampler (a Qwen3.5-9B fine-tune: the GGUF or safetensors file) for the FLUX 3 prompt "
                "upsampler node; mmproj is its GGUF vision file, needed to upsample edits from reference pictures. The release's "
                "system_prompts.json must be beside the model or the mmproj file.",
    inputs=[
        In("file", "ModelFile<text_encoder>", widget=g.w.model("text_encoder", "qwen35_9b")),
        In("mmproj", "ModelFile<text_encoder>", optional=True, widget=g.w.model("text_encoder", "qwen35_9b_mmproj"), description="The upsampler's GGUF vision file (mmproj), for edits."),
        In("weight_dtype", "String", default="auto", choices=["auto", "bf16", "fp8_e4m3fn"], advanced=True,
           description="Storage of the linear weights (auto: as the file; GGUF stays quantised). Compute is bf16.", was=["storage"]),
        In("device", "String", default="auto", choices=DEVICES, advanced=True,
           description="auto: the accelerator when it fits the free memory, else streamed; stream: offloaded layer by layer; cpu: never on the card."),
        g.residency_input(),
    ],
    outputs=[Out("llm", LLM, label="LLM")],
    device="cpu",
    cache="memory",
)
def load_flux3_upsampler(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, device: str, mmproj: g.ModelFileRef | None = None,
                         residency: str = "auto") -> dict:
    from graft_core.toolkit.text import EncoderKind, encoder_refused, subtype_label, NotAnEncoder, inspect_encoder

    if device not in DEVICES:
        raise g.UserError(f"device must be one of {DEVICES}, got {device!r}")
    path = ctx.resolve_model(file)
    needs = "the FLUX 3 prompt upsampler is a Qwen3.5-9B language model"
    try:
        info = inspect_encoder(path)
    except NotAnEncoder as err:
        raise encoder_refused(file.name or path.name, path, needs) from err
    except (WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{file.name or path.name}: {err}") from err
    if info.family != "qwen3_5":
        raise encoder_refused(file.name or path.name, path, needs, EncoderKind(info.subtype, subtype_label(info.subtype)))
    vision = vision_projector(ctx.resolve_model(mmproj), mmproj.name) if mmproj is not None else None
    nbytes = encoder_bytes(path, info, info.layers, weight_dtype)
    tag = weight_dtype + (f":mm{file_identity(mmproj, vision)[:16]}" if vision else "")
    desc = component(UPSAMPLER_LOADER, "LLM", ref=file, path=path, identity=file_identity(file, path), dtype=tag, arch="", nbytes=nbytes,
                     encoder=info.family, subtype=info.subtype, layers=info.layers, storage=weight_dtype, file_storage=info.storage,
                     quant=info.quant, compute_dtype="bf16", device="gpu" if device == "stream" else device,
                     mmproj=str(vision) if vision else None, memory_mode="sequential_offload" if device == "stream" else None)
    desc = g.with_residency(desc, residency)
    ctx.log.info("FLUX 3 upsampler %s: %s, %d layers, held as %s, about %.2f GB%s", file.name or path.name, info.subtype, info.layers,
                 weight_dtype, nbytes / 1e9, ", vision from " + vision.name if vision else ", no vision file (text to image only)")
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(UPSAMPLER_LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch="",
                   residency=residency)
    return {"llm": handle(desc)}


@g.node(
    id="Flux3PromptUpsample",
    version="1.0",
    title="FLUX 3 prompt upsampler",
    category="text/llm",
    keywords=["prompt upsampler", "prompt enhancer", "flux3 pup", "rewrite prompt", "layout caption", "edit instruction"],
    description="Expand a short request into the detailed caption FLUX 3 is trained on, with the FLUX 3 upsampler model (one greedy "
                "run). With reference pictures it writes the edit instruction from them (the same pictures, in the same order, as the "
                "edit's references); with a layout it writes the layout caption, every box cited as <id> and the box table appended, "
                "the given boxes kept exactly. Wire the result into Text encode (FLUX 3).",
    inputs=[
        In("llm", LLM, label="Upsampler"),
        In("prompt", "String", default="", multiline=True, widget=g.w.prompt()),
        In("images", "Image", optional=True, description="Reference pictures (each batch item one reference)."),
        In("more_images", "List<Image>", optional=True, advanced=True, description="More references of other sizes, after images."),
        In("layout", "String", optional=True, description="Boxes from FLUX 3 layout box."),
        In("max_new_tokens", "Int", default=0, min=0, max=8192, advanced=True, description="0: the release's 3584."),
        In("system", "String", default="", multiline=True, advanced=True,
           description="The system prompt; empty reads the release's system_prompts.json beside the model."),
    ],
    outputs=[Out("prompt", "String")],
    device="gpu", models=["llm"],
)
def flux3_prompt_upsample(ctx: g.Context, *, llm: g.ModelHandle, prompt: str = "", images: Any = None, more_images: Any = None,
                          layout: str | None = None, max_new_tokens: int = 0, system: str = "") -> dict:
    if not prompt.strip():
        raise g.UserError("the upsampler needs a request to expand")
    pics = upsampler.pictures(images, more_images)
    try:
        rows = f3text.parse_layout(layout or "")
        boxes = f3text.user_boxes(rows, edit=bool(pics)) if rows else None
    except (ValueError, TypeError) as err:
        raise g.UserError(f"layout: {err}") from err
    out = upsampler.upsample(ctx, llm, prompt, pics, boxes, system=system, max_new_tokens=max_new_tokens)
    ctx.log.info("FLUX 3 upsampled prompt (%d characters): %s", len(out), out[:300])
    return {"prompt": out}
