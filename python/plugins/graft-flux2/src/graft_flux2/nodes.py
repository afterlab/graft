"""FLUX.2 nodes: LoadFlux2Model, TextEncodeFlux2, EmptyFlux2Latent, LoadFlux2TextEncoder (dev's Mistral), Flux2Guidance. The klein
text encoder is the core LoadTextEncoder (family `flux2`), the VAE the core LoadVAE (the FLUX.2 VAE), sampling, LoRA, references and the VAE nodes are the shared
ones. Imports every declaration module so one `modules` entry in pyproject collects them all."""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit.descriptors import component, file_identity, handle
from graft_core.toolkit.sampling import with_inputs
from graft_core.toolkit.weights import estimate_bytes, storage_dtype, WeightsFormatError, is_gguf
from graft_core.toolkit.text import encode_with, load_text_encoder, schedulable

from graft_flux2 import downloads as _downloads  # noqa: F401  (the files Graft offers to download)
from graft_flux2 import family, rules  # noqa: F401  (arch ids, family spec, header rules)
from graft_flux2.loaders import LOADER
from graft_flux2.network import TEXT_ENCODER, UnsupportedTransformer, inspect_transformer
from graft_flux2.text import DEV_RECIPE, MAX_LENGTH, RECIPE, dev_recipe, klein_recipe

from graft_flux2.flux3 import nodes as _flux3_nodes  # noqa: F401,E402  (the FLUX 3 family and nodes)

MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
WEIGHT_DTYPES = ["auto", "bf16", "fp8_e4m3fn"]
KLEIN = ("klein4b", "klein9b")


@g.node(
    id="LoadFlux2Model",
    version="1.0",
    title="Load FLUX.2 model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "flux2", "flux.2 klein", "klein 4b", "klein 9b", "diffusion model loader", "load diffusion model", "load unet",
        "unet",
    ],
description="Load a FLUX.2 transformer (klein 4B / 9B, distilled or base, or dev) from a single file: bf16 / fp8 safetensors or GGUF, "
                "kept in the file's format. The size is read from the file. Distilled klein samples in 4 steps at CFG 1, the base "
                "files in about 50 steps at CFG 4 with a negative prompt; dev takes the Mistral text encoder (Load FLUX.2 text "
                "encoder), a guidance value (FLUX.2 guidance) and about 50 steps.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", "flux2")),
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
def load_flux2_model(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    if weight_dtype not in WEIGHT_DTYPES or memory_mode not in MEMORY_MODES:
        raise g.UserError(f"weight_dtype must be one of {WEIGHT_DTYPES} and memory_mode one of {MEMORY_MODES}, "
                          f"got {weight_dtype!r} / {memory_mode!r}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    try:
        info = inspect_transformer(path)
    except (UnsupportedTransformer, WeightsFormatError, ValueError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    if info.variant not in KLEIN and info.variant != "dev":
        ctx.log.warning("%s: a FLUX.2 transformer of an unknown size (%s); loaded with sizes from the file as arch flux2", name, info.variant)
    if is_gguf(path) and weight_dtype != "auto":
        ctx.log.info("%s is GGUF: weight_dtype %s does not apply, its blocks stay quantised", name, weight_dtype)
    nbytes = estimate_bytes(path, storage_dtype(weight_dtype))
    desc = component(LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch=info.arch,
                     nbytes=nbytes, sampling=family.sampling_block(info.guidance), compute_dtype="bf16", weight_dtype=weight_dtype,
                     memory_mode=memory_mode, storage=info.storage, variant=info.variant)
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: FLUX.2 %s (%d double / %d single blocks, width %d, text %d from %s), file storage %s, held as %s, "
                 "about %.2f GB, memory mode %s", name, info.variant, info.config["num_layers"], info.config["num_single_layers"],
                 info.config["num_attention_heads"] * info.config["attention_head_dim"], info.text_width, TEXT_ENCODER.get(info.variant, "?"),
                 info.storage, weight_dtype, nbytes / 1e9, memory_mode)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=info.arch,
                   residency=residency)
    return {"model": handle(desc)}


@g.node(
    id="TextEncodeFlux2",
    references=g.refs.after("graft.core/ReferenceLatent", latent="latent", words={"picture": "image {n}"},
                            size=g.refs.sized("graft.core/ImageScale", set={"mode": "megapixels", "megapixels": 1.0, "divisible_by": 16, "round": "down"})),
    version="1.0",
    title="Text encode (FLUX.2)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "flux2 prompt", "klein prompt", "qwen3 prompt", "prompt", "negative prompt"],
    description="Encode a prompt for FLUX.2. klein: its Qwen3 text encoder (Load FLUX.2 klein text encoder), the chat template "
                "with thinking off, padded to max_length tokens, the hidden states of layers 9, 18 and 27 (Qwen3-4B serves klein 4B, "
                "Qwen3-8B klein 9B). dev: the Mistral-Small-3 encoder (Load FLUX.2 text encoder), its system + user format, layers "
                "10, 20 and 30. A negative prompt (base models) is a second encode.",
    inputs=[
        In("clip", "Clip<flux2>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("max_length", "Int", default=MAX_LENGTH, min=16, max=2048, step=16, advanced=True,
           description="Tokens per prompt, padding included (512 as the release); longer prompts are cut off."),
    ],
    outputs=[Out("conditioning", "Conditioning<flux2>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
@schedulable("text")
def text_encode_flux2(ctx: g.Context, *, clip: g.ModelHandle, text: str, max_length: int = MAX_LENGTH) -> dict:
    n = int(max_length)
    if clip.descriptor.get("encoder") == "mistral":
        recipe = DEV_RECIPE if n == MAX_LENGTH else dev_recipe(n)
    else:
        recipe = RECIPE if n == MAX_LENGTH else klein_recipe(n)
    out = encode_with(ctx, clip, recipe, [text])
    embeds = out.embeds if isinstance(out.embeds, torch.Tensor) else torch.stack(list(out.embeds))
    real = int(out.mask.sum()) if out.mask is not None else embeds.shape[1]
    ctx.log.info("FLUX.2 prompt: %d of %d tokens, conditioning %s", real, embeds.shape[1], tuple(embeds.shape))
    if out.mask is not None and real >= embeds.shape[1]:
        ctx.log.warning("the prompt fills all %d tokens and was cut off", embeds.shape[1])
    entry = g.CondEntry(cross_attn=embeds.float().cpu(), extras={"max_length": int(max_length)})
    return {"conditioning": g.ConditioningValue(arch="flux2", entries=[entry])}


@g.node(
    id="LoadFlux2TextEncoder",
    version="1.1",
    title="Load FLUX.2 text encoder",
    category="loaders/text-encoders",
    keywords=["CLIPLoader", "flux2 dev text encoder", "mistral 3 small", "mistral_3_small_flux2"],
    description="Load the Mistral-Small-3 24B text encoder of FLUX.2 dev (bf16, fp8 or nvfp4 comfy_quant safetensors, or GGUF). Only "
                "the 30 blocks the conditioning reads are built; the vision tower and lm_head are never loaded. The 4-bit file is about "
                "12 GB and runs resident in its own phase before the transformer loads. klein uses Load FLUX.2 klein text encoder.",
    inputs=[
        In("file", "ModelFile<text_encoder>", widget=g.w.model("text_encoder", "mistral3_24b")),
        In("weight_dtype", "String", default="auto", choices=["auto", "bf16", "fp16", "fp8_e4m3fn"], advanced=True,
           description="Storage of the linear weights (auto: as the file; nvfp4 and GGUF stay as stored). Compute is bf16.", was=["storage"]),
        In("device", "String", default="auto", choices=["auto", "gpu", "stream", "cpu"], advanced=True,
           description="auto follows the worker's memory mode; stream runs it block by block from RAM; cpu is very slow."),
        g.residency_input(),
    ],
    outputs=[Out("clip", "Clip<flux2>", label="Text encoder")],
    device="cpu",
    cache="memory",
)
def load_flux2_text_encoder(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, device: str, residency: str = "auto") -> dict:
    layers = max(DEV_RECIPE.taps.layers)
    return {"clip": load_text_encoder(ctx, file, arch="flux2", layers=layers, weight_dtype=weight_dtype, device=device, residency=residency,
                                      expect=("mistral",))}


@g.node(
    id="LoadFlux2KleinTextEncoder",
    version="1.1",
    title="Load FLUX.2 klein text encoder",
    category="loaders/text-encoders",
    keywords=["CLIPLoader", "flux2 klein text encoder", "qwen3 4b", "qwen3 8b", "qwen_3_4b", "qwen_3_8b", "load clip"],
    description="Load the Qwen3 text encoder of FLUX.2 klein: Qwen3-4B for klein 4B, Qwen3-8B for klein 9B (bf16, fp8 or fp8 mixed "
                "safetensors, or GGUF). Only the 27 layers the conditioning reads are built; lm_head is never loaded. device auto runs "
                "the encoder on the CPU when it does not fit the free accelerator memory; stream offloads it layer by layer.",
    inputs=[
        In("file", "ModelFile<text_encoder>", widget=g.w.model("text_encoder", ("qwen3_4b", "qwen3_8b"))),
        In("weight_dtype", "String", default="auto", choices=["auto", "bf16", "fp8_e4m3fn"], advanced=True,
           description="Storage of the linear weights (auto: as the file). Compute is bf16.", was=["storage"]),
        In("device", "String", default="auto", choices=["auto", "gpu", "stream", "cpu"], advanced=True,
           description="auto: the accelerator when it fits the free memory, else the CPU; stream: offloaded layer by layer; cpu: never on the card."),
        g.residency_input(),
    ],
    outputs=[Out("clip", "Clip<flux2>", label="Text encoder")],
    device="cpu",
    cache="memory",
)
def load_flux2_klein_text_encoder(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, device: str, residency: str = "auto") -> dict:
    return {"clip": load_text_encoder(ctx, file, arch="flux2", weight_dtype=weight_dtype, device=device, vision="off", residency=residency)}


@g.node(
    id="Flux2Guidance",
    version="1.0",
    title="FLUX.2 guidance",
    category="conditioning/guidance",
    keywords=["guidance scale", "distilled guidance", "flux2 dev guidance"],
    description="Set the distilled guidance value of every entry of a FLUX.2 conditioning (dev embeds it in the transformer; the "
                "default is 4; klein ignores it). Leave the sampler's CFG at 1.",
    inputs=[
        In("conditioning", "Conditioning<flux2>"),
        In("guidance", "Float", default=4.0, min=0.0, max=100.0, step=0.1),
    ],
    outputs=[Out("conditioning", "Conditioning<flux2>")],
    device="cpu",
)
def flux2_guidance(ctx: g.Context, *, conditioning: g.ConditioningValue, guidance: float) -> dict:
    entries = [with_inputs(e, "FLUX.2 guidance", {"guidance": float(guidance)}) for e in conditioning.entries]
    return {"conditioning": g.ConditioningValue(arch=conditioning.arch, entries=entries)}


@g.node(
    id="EmptyFlux2Latent",
    version="1.0",
    title="Empty latent (FLUX.2)",
    category="latent/empty",
    keywords=["EmptyFlux2LatentImage", "empty latent image", "flux2 latent", "klein latent"],
    description="A zero FLUX.2 latent for text to image: 128 channels at 1/16 of the image size (sides multiples of 16).",
    inputs=[
        In("width", "Int", default=1024, min=64, max=8192, step=16),
        In("height", "Int", default=1024, min=64, max=8192, step=16),
        In("batch", "Int", default=1, min=1, max=64),
    ],
    outputs=[Out("latent", "Latent<flux2>")],
    device="cpu",
    comfy=g.comfy("EmptyFlux2LatentImage", inputs={"batch_size": "batch"}, outputs=["latent"], widgets=["width", "height", "batch"]),
)
def empty_flux2_latent(ctx: g.Context, *, width: int, height: int, batch: int) -> dict:
    if width % 16 or height % 16:
        raise g.UserError(f"FLUX.2 latents need sides that are multiples of 16, got {width}x{height}")
    shape = (int(batch), family.LATENT.channels, height // 16, width // 16)
    return {"latent": g.LatentValue(samples=torch.zeros(shape), arch="flux2")}
