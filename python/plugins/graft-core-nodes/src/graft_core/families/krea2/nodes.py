"""Krea 2 nodes: LoadKrea2 (the transformer) and TextEncodeKrea2. The text encoder is LoadTextEncoder (family krea2, a
Qwen3-VL-4B file), the VAE is LoadVAE (the Qwen-Image VAE, family krea2); sampling, latents, LoRA and VAE encode /
decode are the shared nodes."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.families.krea2 import config as C
from graft_core.families.krea2 import loaders  # noqa: F401  (registers the model loader)
from graft_core.families.krea2.family import ARCH, TITLE
from graft_core.families.krea2.inspect import NotKrea2, inspect, variant_of
from graft_core.families.krea2.text import encode
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.loading.state_dict import WeightsFormatError

MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1}


def _nbytes(path, info, weight_dtype: str) -> int:
    size = path.stat().st_size
    if weight_dtype == "auto" or info.gguf or info.quant:
        return size
    return int(size * _BYTES[weight_dtype] / _BYTES.get(info.storage, 2))


@g.node(
    id="LoadKrea2",
    version="1.0",
    title="Load Krea 2 model",
    category="loaders/diffusion-model",
    keywords=["UNETLoader", "krea 2", "krea2", "krea-2", "turbo", "raw", "diffusion model loader", "load unet"],
    description="Load a Krea 2 transformer (Turbo or Raw) from a single file: bf16, scaled fp8, int8 / ConvRot int8 and the other "
                "quantised formats stay as stored. variant picks the schedule (Raw: the resolution-aware shift, 52 steps with "
                "guidance 3.5 in the templates; Turbo: a fixed shift, 8 steps without guidance); auto reads it from the file name. "
                "Use with Load text encoder (a Qwen3-VL-4B file) and Load VAE (the Qwen-Image VAE, family krea2).",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ARCH)),
        In("variant", "String", default="auto", choices=["auto", *C.VARIANTS],
           description="auto: turbo when the file name says so, else raw. Pick turbo for a Raw file with the Turbo LoRA."),
        In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
           description="Storage of the plain linear weights (auto: as the file; quantised files stay as stored). Compute is bf16."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_krea2(ctx: g.Context, *, file: g.ModelFileRef, variant: str, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if variant not in ("auto", *C.VARIANTS) or weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"variant must be auto, turbo or raw, weight_dtype one of {WEIGHT_DTYPES}, memory_mode one of {MEMORY_MODES}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect(path)
    except (NotKrea2, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    chosen = variant_of(name, variant)
    nbytes = _nbytes(path, info, weight_dtype)
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=ARCH,
                     nbytes=nbytes, variant=chosen, sampling=C.sampling_block(chosen), compute_dtype="bf16", weight_dtype=weight_dtype,
                     storage=info.storage, memory_mode=memory_mode)
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: %s %s (%s), %d blocks, width %d, %s layout, file storage %s%s, about %.2f GB", name, TITLE, chosen,
                 "set by the node" if variant != "auto" else "from the file name", info.config.layers, info.config.inner, info.layout,
                 info.storage, f" ({info.quant})" if info.quant else "", nbytes / 1e9)
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="TextEncodeKrea2",
    version="1.0",
    title="Text encode (Krea 2)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "prompt", "positive prompt", "negative prompt", "krea 2", "krea2", "qwen3-vl"],
    description="Encode a prompt for Krea 2 with its Qwen3-VL-4B text encoder (the release's template, 12 tapped layers, "
                "up to 507 prompt tokens). Plain text: weight markup is removed. Turbo samples without guidance; a negative "
                "prompt is read when guidance is above 0 (Raw).",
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
def text_encode_krea2(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    context = encode(ctx, clip, text)
    ctx.log.info("encoded %d tokens", context.shape[1])
    return {"conditioning": g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=context)])}
