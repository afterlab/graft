"""MOSS-Image nodes: LoadMossModel (the DiT from a single file) and TextEncodeMoss (Qwen3.5-9B through LoadTextEncoder,
family `moss`). The VAE is the core LoadVAE (the FLUX.2 VAE, family `moss`; its small-decoder file encodes and decodes),
latents are EmptyLatent (arch `moss`), and sampling, LoRA (speed and edit LoRAs), Reference latent (edit) and VAE
encode / decode are the shared nodes (docs/families/moss.md)."""

from __future__ import annotations

import math

import graft as g
from graft import In, Out

from graft_core.families.moss import loaders
from graft_core.families.moss import text as moss_text
from graft_core.families.moss.family import ARCH, UNCOND_SKIP, sampling_block
from graft_core.families.moss.inspect import NotMoss, inspect_file
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.loading.state_dict import WeightsFormatError, read_header
from graft_core.text.schedule import schedulable

WEIGHT_DTYPES = list(loaders.STORAGE)
MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
_ITEMSIZE = {"F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BF16": 2, "F16": 2, "F32": 4}
_VARIANTS = {"sft": "SFT", "base": "Base", "kromoss": "Kromoss", "unknown": "(variant not in the name)"}


def _nbytes(path, prefix: str, weight_dtype: str) -> int:
    header, _ = read_header(path)
    total = 0
    for key, info in header.items():
        if not key.startswith(prefix):
            continue
        size = _ITEMSIZE.get(str(info.dtype), 2)
        if weight_dtype == "fp8_e4m3fn" and len(info.shape) == 2 and size == 2:
            size = 1
        total += math.prod(info.shape) * size
    return total


@g.node(
    id="LoadMossModel",
    version="1.0",
    title="Load MOSS-Image model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "LoadMoss", "moss", "moss-image", "moss image", "kromoss", "openmoss", "diffusion model loader",
        "load diffusion model", "load unet", "unet",
    ],
    description="Load a MOSS-Image diffusion model (Base, SFT or a fine-tune such as Kromoss; bf16, fp8 or int8 / ConvRot "
                "safetensors), kept in its storage format. Pair it with Load text encoder (family moss, Qwen3.5-9B) and Load VAE "
                "(family moss, the FLUX.2 VAE). Defaults: Euler, 50 steps, CFG 3, sigma shift 5, the negative side skipping block "
                "22; a DMD speed LoRA samples in 8 steps at CFG 1.",
    type_params={"A": g.arch(ARCH, from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ARCH)),
        In("uncond_skip_layer", "Int", default=UNCOND_SKIP[0], min=-1, max=63, advanced=True,
           description="The block (0-based) the unconditional (negative) side of CFG skips, as the release does (22); -1 turns "
                       "skipping off (plain CFG)."),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of plain linear weights (auto: as the file; int8 / ConvRot files stay quantised). Compute is "
                       "bf16 on a GPU, float32 on a CPU-only worker."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_moss_model(ctx: g.Context, *, file: g.ModelFileRef, uncond_skip_layer: int, weight_dtype: str, memory_mode: str,
                    residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {WEIGHT_DTYPES} and memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect_file(path)
    except (NotMoss, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    skip = int(uncond_skip_layer)
    if skip >= info.config.layers:
        raise g.UserError(f"uncond_skip_layer {skip} is past the model's {info.config.layers} blocks (0..{info.config.layers - 1}, -1 = off)")
    uncond = (skip,) if skip >= 0 else ()
    nbytes = _nbytes(path, info.prefix, weight_dtype)
    desc = component(loaders.LOADER, "diffusion model", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype,
                     arch=ARCH, nbytes=nbytes, compute_dtype="auto", weight_dtype=weight_dtype, memory_mode=memory_mode,
                     storage=info.storage, variant=info.variant, sampling=sampling_block(uncond))
    desc = g.with_residency(desc, residency)
    cfg = info.config
    ctx.log.info("MOSS-Image %s %s: %d blocks x %d, text refiner %d blocks on %d-wide states, %s layout, file storage %s, held as %s, "
                 "about %.2f GB, negative side skips %s", _VARIANTS[info.variant], name, cfg.layers, cfg.dim, cfg.text_blocks,
                 cfg.text_dim, info.layout, info.storage, weight_dtype, nbytes / 1e9, f"block {skip}" if uncond else "nothing")
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="TextEncodeMoss",
    references=g.refs.after("ReferenceLatent", latent="latent", words={"picture": "image {n}"}, pairs=True,
                            size=g.refs.sized("ImageScale", set={"mode": "megapixels", "megapixels": 1.0, "divisible_by": 16, "round": "down"})),
    version="1.0",
    title="Text encode (MOSS-Image)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "moss prompt", "moss-image", "kromoss", "qwen3.5 prompt", "layout prompt", "negative prompt"],
    description="Encode a prompt for MOSS-Image with its Qwen3.5-9B text encoder (Load text encoder, family moss): the chat "
                f"template with thinking on, the final hidden states, up to {moss_text.MAX_TOKENS} tokens, no padding. Natural "
                "language, tag lists and the model's JSON layout prompts (boxes in pixels from the image centre) are passed "
                "through unchanged; English works best, Chinese works. A negative prompt is a second encode.",
    inputs=[
        In("clip", f"Clip<{ARCH}>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
    ],
    outputs=[Out("conditioning", f"Conditioning<{ARCH}>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
@schedulable("text")
def text_encode_moss(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    from graft_core.text.api import encode_with

    out = encode_with(ctx, clip, moss_text.RECIPE, [text])
    seq = out.embeds[0]
    ctx.log.info("MOSS-Image prompt: %d tokens, %d wide", seq.shape[0], seq.shape[-1])
    if seq.shape[0] >= moss_text.MAX_TOKENS:
        ctx.log.warning("the prompt fills all %d tokens and was cut off", moss_text.MAX_TOKENS)
    return {"conditioning": g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=seq[None].float().cpu())])}
