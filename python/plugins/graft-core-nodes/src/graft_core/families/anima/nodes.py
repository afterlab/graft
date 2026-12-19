"""Anima nodes: LoadAnimaModel (the DiT with its LLM adapter), TextEncodeAnima (Qwen3 states + T5 ids) and AnimaVAE (the
shared Qwen-Image VAE handed to Anima's latents). The text encoder is LoadTextEncoder with family `anima`; sampling,
latents, VAE encode / decode and LoRA are the shared nodes (docs/families/anima.md)."""

from __future__ import annotations

import math

import graft as g
from graft import In, Out

from graft_core.families.anima import loaders
from graft_core.families.anima import text as anima_text
from graft_core.families.anima.family import ARCH
from graft_core.families.anima.inspect import NotAnima, inspect_file
from graft_core.family.descriptor import component, derive, file_identity, handle
from graft_core.loading.state_dict import WeightsFormatError, read_header
from graft_core.text.schedule import schedulable

WEIGHT_DTYPES = list(loaders.STORAGE)
MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
_ITEMSIZE = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1}


def _nbytes(path, prefix: str, weight_dtype: str) -> int:
    header, _ = read_header(path)
    total = 0
    for key, info in header.items():
        if not key.startswith(prefix):
            continue
        size = _ITEMSIZE.get({"F8_E4M3": "fp8_e4m3fn", "F8_E5M2": "fp8_e5m2", "BF16": "bf16", "F16": "fp16", "F32": "fp32"}.get(info.dtype, ""), 2)
        if weight_dtype != "auto" and len(info.shape) == 2:
            size = _ITEMSIZE[weight_dtype]
        total += math.prod(info.shape) * size
    return total


@g.node(
    id="LoadAnimaModel",
    version="1.0",
    title="Load Anima model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "LoadAnima", "anima", "cosmos predict2", "anime model", "diffusion model loader", "load diffusion model",
        "load unet", "unet",
    ],
    description="Load an Anima diffusion model (base, aesthetic, turbo or a Civitai merge; bf16 or fp8 safetensors): the "
                "Cosmos-Predict2 2B DiT with its LLM adapter. Pair it with Load text encoder (family anima, Qwen3 0.6B) and the "
                "Qwen-Image VAE through Qwen-Image VAE for Anima. Turbo files sample at CFG 1 with 8-12 steps.",
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ARCH)),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the linear weights (auto: as the file). Compute is bf16 on a GPU, float32 on a CPU-only worker."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", f"Model<{ARCH}>")],
    device="cpu",
    cache="memory",
)
def load_anima_model(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {WEIGHT_DTYPES} and memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect_file(path)
    except (NotAnima, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    nbytes = _nbytes(path, info.prefix, weight_dtype)
    desc = component(loaders.LOADER, "diffusion model", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype,
                     arch=ARCH, nbytes=nbytes, compute_dtype="auto", weight_dtype=weight_dtype, memory_mode=memory_mode,
                     storage=info.storage)
    desc = g.with_residency(desc, residency)
    cfg = info.config
    ctx.log.info("Anima %s: %d blocks x %d, LLM adapter %d blocks, keys %s, file storage %s, held as %s, about %.2f GB%s", name,
                 cfg.layers, cfg.dim, cfg.adapter.layers, info.prefix.rstrip(".") or "(bare)", info.storage, weight_dtype, nbytes / 1e9,
                 f", {len(info.ignored)} training-state tensors ignored" if info.ignored else "")
    if "turbo" in name.lower():
        ctx.log.info("%s looks like a turbo model: sample it at CFG 1 with 8-12 steps", name)
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="TextEncodeAnima",
    version="1.0",
    title="Text encode (Anima)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "anima prompt", "danbooru tags", "positive prompt", "negative prompt", "qwen3"],
    description="Encode a prompt for Anima: Qwen3 0.6B hidden states plus the T5 token ids the model's LLM adapter reads. "
                "Danbooru tags and natural language both work; (tag:1.5) weights scale the tag's tokens (use larger weights than "
                "for SDXL) and \\( \\) write literal parentheses. A negative prompt is a second encode.",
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
def text_encode_anima(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    enc = anima_text.encode(ctx, clip, text)
    ctx.log.info("encoded %d Qwen3 tokens and %d T5 ids%s", enc.qwen_tokens, enc.t5_ids.shape[1], " (weighted)" if enc.weighted else "")
    if enc.qwen_tokens >= anima_text.MAX_TOKENS:
        ctx.log.warning("the prompt fills all %d tokens and was cut off", anima_text.MAX_TOKENS)
    extras = {"t5_ids": enc.t5_ids}
    if enc.t5_weights is not None:
        extras["t5_weights"] = enc.t5_weights
    return {"conditioning": g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=enc.qwen, extras=extras)])}


@g.node(
    id="AnimaVAE",
    version="1.0",
    title="Qwen-Image VAE for Anima",
    category="loaders/vae",
    keywords=["qwen image vae", "wan vae", "anima vae", "vae for anima"],
    description="Use the Qwen-Image VAE (the Wan 2.1 VAE file, from Load VAE) with Anima: the same weights, typed for Anima "
                "latents so VAE encode / decode connect to Anima's sampler.",
    type_params={"A": g.arch()},
    inputs=[In("vae", "Vae<A>", label="VAE")],
    outputs=[Out("vae", f"Vae<{ARCH}>", label="VAE", caps_from="vae")],
    device="cpu",
)
def anima_vae(ctx: g.Context, *, vae: g.ModelHandle) -> dict:
    d = vae.descriptor
    if d.get("vae") != "wan21" or d.get("image_channels", 3) != 3 or d.get("latent_channels") != 16:
        raise g.UserError(f"{d.get('name', 'this VAE')} is not the Qwen-Image / Wan 2.1 VAE (16 channels, RGB) that Anima uses")
    return {"vae": derive(vae, arch=ARCH)}
