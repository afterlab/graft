"""Qwen-Image nodes: LoadQwenImage (the transformer) and TextEncodeQwenImage. The text encoder is LoadTextEncoder
(family qwen_image, a Qwen2.5-VL-7B file), the VAE is LoadVAE (the Qwen-Image VAE); sampling, latents, LoRA and VAE
encode / decode are the shared nodes."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.families.qwen_image import config as C
from graft_core.families.qwen_image import loaders  # noqa: F401  (registers the model loader)
from graft_core.families.qwen_image import text as _text  # noqa: F401  (registers the recipe)
from graft_core.families.qwen_image.family import ARCH, TITLE
from graft_core.families.qwen_image.inspect import NotQwenImage, inspect
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.text.schedule import schedulable

MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
VARIANTS = ["auto", "base", "2512"]
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1}


def _nbytes(path, info, weight_dtype: str) -> int:
    size = path.stat().st_size
    if weight_dtype == "auto" or info.gguf or info.quant:
        return size
    return int(size * _BYTES[weight_dtype] / _BYTES.get(info.storage, 2))


@g.node(
    id="LoadQwenImage",
    version="1.0",
    title="Load Qwen-Image model",
    category="loaders/diffusion-model",
    keywords=["UNETLoader", "qwen image", "qwen-image", "qwen image 2512", "20b", "diffusion model loader", "load unet", "gguf"],
    description="Load a Qwen-Image or Qwen-Image 2512 transformer (20B) from a single file: bf16, fp8 and mixed fp8 stay as stored, "
                "GGUF stays GGUF. Samples with true CFG (4 by default) and the release's resolution shift. Use with Load text "
                "encoder (a Qwen2.5-VL-7B file) and Load VAE (the Qwen-Image VAE). A Q4 GGUF with CFG does not fit 24 GB whole: "
                "set a VRAM budget to keep part of it on the card and stream the rest.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ARCH)),
        In("variant", "String", default="auto", choices=VARIANTS,
           description="Only names the model in logs and the model list (both sample the same way); auto reads 2512 from the file name."),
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
    chosen = C.variant_of(name, variant)
    nbytes = _nbytes(path, info, weight_dtype)
    extra = {"budget_gb": float(budget_gb)} if budget_gb and budget_gb > 0 else {}
    desc = component(loaders.LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=ARCH,
                     nbytes=nbytes, variant=chosen, sampling=C.sampling_block(), compute_dtype="bf16", weight_dtype=weight_dtype,
                     storage=info.storage, memory_mode=memory_mode, **extra)
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: %s (%s), %d blocks, width %d, file storage %s%s, about %.2f GB%s", name,
                 C.VARIANTS[f"{ARCH}.{chosen}"], "set by the node" if variant != "auto" else "from the file name", info.config.num_layers,
                 info.config.inner, info.storage, f" ({info.quant})" if info.quant else "", nbytes / 1e9,
                 f", VRAM budget {budget_gb:g} GB" if extra else "")
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="TextEncodeQwenImage",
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
