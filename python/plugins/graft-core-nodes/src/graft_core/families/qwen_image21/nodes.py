"""Qwen-Image 2.1 nodes: LoadQwenImage21 (the transformer) and TextEncodeQwenImage21. The text encoder is
LoadTextEncoder (family qwen_image21, a Qwen3-VL-8B file), the VAE is LoadVAE (the Qwen-Image 2.1 RGBA VAE); sampling,
latents, LoRA and VAE encode / decode are the shared nodes."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.families.qwen_image21 import config as C
from graft_core.families.qwen_image21 import loaders  # noqa: F401  (registers the model loader)
from graft_core.families.qwen_image21.family import ARCH, TITLE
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
    id="LoadQwenImage21",
    version="1.0",
    title="Load Qwen-Image 2.1 model",
    category="loaders/diffusion-model",
    keywords=["UNETLoader", "qwen image 2.1", "qwen-image-2.1", "turbo", "diffusion model loader", "load unet"],
    description="Load a Qwen-Image 2.1 transformer (base or Turbo) from a single file: bf16, fp8, int8 / ConvRot int8 and the "
                "other quantised formats stay as stored, GGUF stays GGUF. variant picks the schedule (base: 40 steps with the "
                "release's shift; Turbo: its 8 saved sigmas); auto reads it from the file name. Use with Load text encoder "
                "(a Qwen3-VL-8B file) and Load VAE (the Qwen-Image 2.1 VAE).",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ARCH)),
        In("variant", "String", default="auto", choices=["auto", *C.VARIANTS],
           description="auto: turbo when the file name says so, else base. Pick turbo for a base file with the Turbo LoRA."),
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
        raise g.UserError(f"variant must be auto, base or turbo, weight_dtype one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}")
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
                     storage=info.storage, memory_mode=memory_mode, kv_cache=bool(kv_cache))
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: %s %s (%s), %d blocks, width %d, file storage %s%s, about %.2f GB, KV cache %s", name, TITLE, chosen,
                 "set by the node" if variant != "auto" else "from the file name", info.config.layers, info.config.inner, info.storage,
                 f" ({info.quant})" if info.quant else "", nbytes / 1e9, "on" if kv_cache else "off")
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="TextEncodeQwenImage21",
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
    context = encode(ctx, clip, text)
    ctx.log.info("encoded %d tokens", context.shape[1])
    return {"conditioning": g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=context)])}
