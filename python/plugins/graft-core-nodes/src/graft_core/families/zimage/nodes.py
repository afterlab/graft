"""Z-Image nodes: LoadZImageModel (the DiT from a single file) and TextEncodeZImage (Qwen3-4B through LoadTextEncoder).
Sampling, latents, LoRA (LoadLoRA) and the VAE (LoadVAE with family zimage, the FLUX.1 autoencoder) are the shared nodes."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.families.alpha_cfg import first_major, with_alpha_cfg
from graft_core.families.zimage import loaders  # noqa: F401  (registers the model loader)
from graft_core.families.zimage.checkpoint import NotZImage, inspect
from graft_core.families.zimage.config import MAX_TOKENS, VARIANTS
from graft_core.families.zimage.family import ARCH, sampling_block
from graft_core.families.zimage.loaders import LOADER, STORAGE
from graft_core.families.zimage.text import RECIPE
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.text.schedule import schedulable

MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
_WIDE = ("bfloat16", "float16", "float32")

_INPUTS = [
    In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ARCH)),
    In("variant", "String", default="auto", choices=["auto", *VARIANTS], const_only=True,
       description="Turbo and Base files have the same shapes; auto takes the variant from the file name."),
    In("weight_dtype", "String", default="auto", choices=list(STORAGE), advanced=True,
       description="Storage of plain linear weights (auto: as the file; quantised and GGUF files stay as they are). Compute is bf16."),
    In("cfg_normalization", "Float", default=0.0, min=0.0, max=10.0, step=0.05, advanced=True,
       description="Base: cap the guided prediction's norm at this times the conditional one's (0 = off; the reference "
                   "pipeline's cfg_normalization)."),
    In("cfg_truncation", "Float", default=1.0, min=0.0, max=1.0, step=0.01, advanced=True,
       description="Base: stop CFG (one pass per step) once the denoising progress 1 - sigma exceeds this (1 = never)."),
    In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
       description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
    g.residency_input(),
]


def _load(ctx: g.Context, file: g.ModelFileRef, variant: str, weight_dtype: str, cfg_normalization: float, cfg_truncation: float, memory_mode: str,
          residency: str) -> dict:
    if variant not in ("auto", *VARIANTS):
        raise g.UserError(f"variant must be auto, {' or '.join(VARIANTS)}, got {variant!r}")
    if weight_dtype not in STORAGE or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {list(STORAGE)} and memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    try:
        info = inspect(path)
    except (NotZImage, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{file.name or path.name}: {err}") from err
    if info.omni:
        raise g.Unsupported(f"{file.name or path.name}: Z-Image Omni / Edit files (SigLIP image embedder) are not supported")
    chosen = info.variant if variant == "auto" else variant
    nbytes = path.stat().st_size
    if weight_dtype == "fp8_e4m3fn" and info.storage in _WIDE:
        nbytes = int(nbytes * (0.5 if info.storage != "float32" else 0.25))
    elif weight_dtype == "bf16" and info.storage == "float32":
        nbytes //= 2
    desc = component(LOADER, "Z-Image DiT", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=ARCH,
                     nbytes=nbytes, variant=chosen, compute_dtype="bf16", weight_dtype=weight_dtype, memory_mode=memory_mode,
                     storage=info.storage, sampling=sampling_block(chosen, cfg_normalization=cfg_normalization,
                                                                    cfg_truncation=cfg_truncation))
    desc = g.with_residency(desc, residency)
    ctx.log.info("Z-Image %s %s: %s layout, %d layers x %d, file storage %s, held as %s, about %.2f GB, sigma shift %.1f%s",
                 VARIANTS[chosen]["title"], "(from the file name)" if variant == "auto" else "(set by the node)", info.layout,
                 info.config.layers, info.config.dim, info.storage, weight_dtype, nbytes / 1e9, VARIANTS[chosen]["shift"],
                 f", CFG normalization {cfg_normalization:g}" if cfg_normalization > 0 else "")
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return desc


@g.node(
    id="LoadZImageModel",
    version="1.0",
    category="loaders/diffusion-model",
    **first_major("Load Z-Image model"),
    type_params={"A": g.arch(ARCH, from_model_file="file")},
    inputs=_INPUTS,
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_zimage_model_1(ctx: g.Context, *, file: g.ModelFileRef, variant: str, weight_dtype: str, cfg_normalization: float,
                        cfg_truncation: float, memory_mode: str, residency: str = "auto") -> dict:
    return {"model": handle(with_alpha_cfg(_load(ctx, file, variant, weight_dtype, cfg_normalization, cfg_truncation, memory_mode, residency)))}


@g.node(
    id="LoadZImageModel",
    version="2.0",
    title="Load Z-Image model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "LoadZImage", "z-image", "zimage", "z image turbo", "z image base", "lumina2", "diffusion model loader",
        "load diffusion model", "load unet", "unet",
    ],
    description="Load a Z-Image Turbo or Base diffusion model from a single file (bf16, fp8, int8 / ConvRot, nvfp4 safetensors or "
                "GGUF), kept in its storage format. variant auto reads the file name (base -> Base, else Turbo): Turbo samples "
                "in about 9 steps with CFG 1 (one pass), Base in 28-50 steps with CFG 4-6. Use LoadTextEncoder (family zimage, Qwen3-4B) "
                "and LoadVAE (family zimage, the FLUX.1 autoencoder) with it.",
    type_params={"A": g.arch(ARCH, from_model_file="file")},
    inputs=_INPUTS,
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_zimage_model(ctx: g.Context, *, file: g.ModelFileRef, variant: str, weight_dtype: str, cfg_normalization: float,
                      cfg_truncation: float, memory_mode: str, residency: str = "auto") -> dict:
    return {"model": handle(_load(ctx, file, variant, weight_dtype, cfg_normalization, cfg_truncation, memory_mode, residency))}


@g.node(
    id="TextEncodeZImage",
    version="1.0",
    title="Text encode (Z-Image)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "z-image prompt", "zimage", "qwen3 prompt", "positive prompt", "negative prompt"],
    description="Encode a prompt for Z-Image with the Qwen3-4B text encoder (LoadTextEncoder, family zimage): the chat template "
                f"with thinking on, the second-to-last layer, up to {MAX_TOKENS} tokens. Chinese and English prompts both work; "
                "text to render goes in quotes. A negative prompt (Base with CFG) is a second encode.",
    inputs=[
        In("clip", "Clip<zimage>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
    ],
    outputs=[Out("conditioning", "Conditioning<zimage>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
@schedulable("text")
def text_encode_zimage(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    from graft_core.text.api import encode_with

    out = encode_with(ctx, clip, RECIPE, [text])
    seq = out.embeds[0]
    ctx.log.info("encoded %d tokens%s", seq.shape[0], " (cut off at the limit)" if seq.shape[0] >= MAX_TOKENS else "")
    if seq.shape[0] >= MAX_TOKENS:
        ctx.log.warning("the prompt fills all %d tokens and was cut off", MAX_TOKENS)
    return {"conditioning": g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=seq[None].float().cpu())])}
