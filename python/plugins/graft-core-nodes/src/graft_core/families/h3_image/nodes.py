"""MiniMax H3-Image nodes: LoadMiniMaxH3ImageModel (the transformer), TextEncodeMiniMaxH3Image (the H3 encoder and recipe,
families/h3/text.py), TextEncodeMiniMaxH3ImageEdit (pictures as references: vision blocks and VAE latents) and
MiniMaxH3ImageCanvas (the canvas an image is generated on). The text encoder is LoadTextEncoder (family h3_image, the H3
Qwen3-VL-32B file), the VAE LoadVAE (the H3-Image VAE); sampling, LoRA and VAE decode are the shared nodes."""

from __future__ import annotations

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_core.conditioning import references
from graft_core.families.h3.text import TEXT_TAG, encode_prompt
from graft_core.families.h3_image import config as C
from graft_core.families.h3_image import loaders  # noqa: F401  (registers the model loader)
from graft_core.families.h3_image.adapter import TAGS_KEY
from graft_core.families.h3_image.family import ARCH, TITLE
from graft_core.families.h3_image.inspect import NotH3Image, inspect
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
    id="LoadMiniMaxH3ImageModel",
    was=["LoadMiniMaxH3Image"],
    version="1.1",
    title="Load MiniMax H3-Image model",
    category="loaders/diffusion-model",
    keywords=["UNETLoader", "minimax", "h3-image", "h3 image", "diffusion model loader", "load unet", "load diffusion model", "unet"],
    description="Load a MiniMax H3-Image transformer from a single file: bf16, w4a8 / int8 / fp8 and the other quantised formats "
                "stay as stored, GGUF stays GGUF. The model is step-distilled: it samples its own 6-step grid (one output head per "
                "step) without guidance, so steps 6 and no negative prompt. Use with Load text encoder (the MiniMax H3 Qwen3-VL-32B "
                "file) and Load VAE (the H3-Image VAE).",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ARCH)),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the file; quantised and GGUF files stay as stored). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_minimax_h3_image(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect(path)
    except (NotH3Image, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    nbytes = _nbytes(path, info, weight_dtype)
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=ARCH,
                     nbytes=nbytes, sampling=C.sampling_block(info.sigmas), compute_dtype="bf16", weight_dtype=weight_dtype,
                     storage=info.storage, memory_mode=memory_mode)
    desc = g.with_residency(desc, residency)
    cfg = info.config
    ctx.log.info("transformer %s: %s, %d blocks, width %d, %d output heads (%d-step grid), %s timestep modulation, file storage %s%s, "
                 "about %.2f GB", name, TITLE, cfg.layers, cfg.hidden, cfg.out_heads, len(info.sigmas) - 1,
                 "pruned (table)" if cfg.pruned else "full", info.storage, f" ({info.quant})" if info.quant else "", nbytes / 1e9)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="TextEncodeMiniMaxH3Image",
    references=g.refs.words_only("TextEncodeMiniMaxH3ImageEdit"),
    version="1.0",
    title="Text encode (MiniMax H3-Image)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "prompt", "minimax", "h3-image", "qwen3-vl"],
    description="Encode a prompt for MiniMax H3-Image with its Qwen3-VL-32B encoder (the H3 one): the text as written, no chat "
                "template, read at layer 50. H3-Image is guidance-distilled: there is no negative prompt.",
    inputs=[
        In("clip", "Clip<h3_image>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
    ],
    outputs=[Out("conditioning", "Conditioning<h3_image>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
@schedulable("text")
def text_encode_minimax_h3_image(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    return {"conditioning": encode_prompt(ctx, clip, text, "h3_image")}


@g.node(
    id="TextEncodeMiniMaxH3ImageEdit",
    references=g.refs.slots(picture=["image_1", "image_2", "image_3", "image_4"], words={"picture": "Picture {n}"}),
    version="1.2",
    title="Text encode with pictures (MiniMax H3-Image edit)",
    category="conditioning/text-encode",
    keywords=["TextEncodeQwenImageEditPlus", "edit", "image edit", "reference", "picture", "minimax", "h3-image", "qwen3-vl"],
    description="Encode an edit for MiniMax H3-Image: up to four pictures and a prompt that refers to them as Picture 1, Picture 2 "
                "... Picture 4. Every picture is read twice: by the Qwen3-VL encoder (a vision block after its label 'Picture i:', "
                "short edge 1024) and by the VAE as a reference latent that keeps the picture's own size (short edge 1024-2048, "
                "sides a multiple of 32). The output size is the canvas's, not the pictures'.",
    inputs=[
        In("clip", "Clip<h3_image>", label="Text encoder"),
        In("vae", "Vae<h3_image>", label="VAE", requires=["encoder"]),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("image_1", "Image", was=["picture_1"]),
        In("image_2", "Image", optional=True, was=["picture_2"]),
        In("image_3", "Image", optional=True, was=["picture_3"]),
        In("image_4", "Image", optional=True),
    ],
    outputs=[Out("conditioning", "Conditioning<h3_image>")],
    device="gpu",
    models=["clip", "vae"],
    chain=True,
    cache="disk",
)
@schedulable("text", literal=True)
def text_encode_minimax_h3_image_edit(ctx: g.Context, *, clip: g.ModelHandle, vae: g.ModelHandle, text: str, image_1: g.ImageValue,
                                      image_2: g.ImageValue | None = None, image_3: g.ImageValue | None = None,
                                      image_4: g.ImageValue | None = None) -> dict:
    from graft_core.components.vae.registry import vae_for
    from graft_core.families.h3_image.text import encode_edit, sized

    if not text.strip():
        raise g.UserError("the prompt is empty: say what to do with the pictures (refer to them as Picture 1, Picture 2 ...)")
    pictures = [p.tensor[0] for p in (image_1, image_2, image_3, image_4) if p is not None]
    refs, vision = sized(pictures)
    emb, tags = encode_edit(ctx, clip, text, vision)
    entry = ctx.models.materialize(vae)
    latents = []
    with ctx.models.use(entry):
        for pic in refs:
            pixels = torch.from_numpy(np.asarray(pic, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
            h, w = pixels.shape[-2] // C.SPATIAL * C.SPATIAL, pixels.shape[-1] // C.SPATIAL * C.SPATIAL
            latents.append(vae_for(vae.descriptor).encode(entry.module, pixels[..., :h, :w], check=ctx.check_cancelled).float().cpu())
    cond = g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=emb[None], extras={"tokens": int(emb.shape[0]), "text_tag": TEXT_TAG,
                                                                                            TAGS_KEY: tags})])
    for i, lat in enumerate(latents):
        cond = references.add(cond, lat, desc=f"Picture {i + 1}")
    ctx.log.info("MiniMax H3-Image edit: %d pictures (references %s), %d tokens (%d in vision blocks)", len(latents),
                 ", ".join(f"{p.size[0]}x{p.size[1]}" for p in refs), emb.shape[0], int((tags == 0).sum()))
    return {"conditioning": cond}


@g.node(
    id="MiniMaxH3ImageCanvas",
    version="1.0",
    title="Canvas (MiniMax H3-Image)",
    category="latent",
    keywords=["EmptyLatentImage", "empty latent", "canvas", "size", "minimax", "h3-image"],
    description="The empty latent MiniMax H3-Image generates on. An image smaller than min_megapixels is generated on a larger "
                "canvas of the same aspect (the release renders at 4 MP and more) and resized back: scale the decoded image to "
                "width x height (the outputs) with Scale image. Canvas sides are multiples of 32.",
    inputs=[
        In("width", "Int", default=2048, min=32, max=4096, step=32),
        In("height", "Int", default=2048, min=32, max=4096, step=32),
        In("min_megapixels", "Float", default=round(C.MIN_AREA / 1e6, 2), min=0.001, max=16.77, step=0.01, advanced=True,
           description="Smallest area generated at; 0.001 generates at the requested size."),
        In("batch", "Int", default=1, min=1, max=16),
    ],
    outputs=[Out("latent", "Latent<h3_image>"), Out("width", "Int"), Out("height", "Int")],
    device="cpu",
)
def minimax_h3_image_canvas(ctx: g.Context, *, width: int, height: int, min_megapixels: float, batch: int) -> dict:
    area = int(min(C.MAX_AREA, max(1024, min_megapixels * 1e6)))
    ch, cw = C.canvas_size(int(height), int(width), area)
    samples = torch.zeros(int(batch), C.LATENT_CHANNELS, ch // C.SPATIAL, cw // C.SPATIAL)
    if (ch, cw) != (height, width):
        ctx.log.info("MiniMax H3-Image canvas %dx%d for a %dx%d image (resize the decoded image back)", cw, ch, width, height)
    return {"latent": g.LatentValue(samples=samples, arch=ARCH), "width": int(width), "height": int(height)}
