"""Krea 2 nodes: LoadKrea2Model (the transformer), TextEncodeKrea2, and for reference editing TextEncodeKrea2Edit (the
instruction grounded on the pictures) and Krea2EditReference (a picture fitted to the output, encoded and attached).
The text encoder is LoadTextEncoder (family krea2, a Qwen3-VL-4B file), the VAE is LoadVAE (the Qwen-Image VAE, family
krea2); sampling, latents, LoRA and VAE encode / decode are the shared nodes."""

from __future__ import annotations

import graft as g
from graft import In, Out

from graft_core.families.alpha_cfg import first_major, with_alpha_cfg
from graft_core.families.krea2 import config as C
from graft_core.families.krea2 import edit
from graft_core.families.krea2 import loaders  # noqa: F401  (registers the model loader)
from graft_core.families.krea2.family import ARCH, TITLE
from graft_core.families.krea2.inspect import NotKrea2, inspect, variant_of
from graft_core.families.krea2.text import encode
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


_INPUTS = [
    In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", ARCH)),
    In("variant", "String", default="auto", choices=["auto", *C.VARIANTS],
       description="auto: turbo when the file name says so, else raw. Pick turbo for a Raw file with the Turbo LoRA."),
    In("weight_dtype", "String", default="auto", choices=WEIGHT_DTYPES, advanced=True,
       description="Storage of the plain linear weights (auto: as the file; quantised files stay as stored). Compute is bf16."),
    In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
       description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
    g.residency_input(),
]


def _load(ctx: g.Context, file: g.ModelFileRef, variant: str, weight_dtype: str, memory_mode: str, residency: str) -> dict:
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
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(loaders.LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=ARCH,
                   residency=residency)
    return desc


@g.node(
    id="LoadKrea2Model",
    was=["LoadKrea2"],
    version="1.1",
    category="loaders/diffusion-model",
    **first_major("Load Krea 2 model"),
    type_params={"A": g.arch(from_model_file="file")},
    inputs=_INPUTS,
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_krea2_1(ctx: g.Context, *, file: g.ModelFileRef, variant: str, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    return {"model": handle(with_alpha_cfg(_load(ctx, file, variant, weight_dtype, memory_mode, residency)))}


@g.node(
    id="LoadKrea2Model",
    version="2.0",
    title="Load Krea 2 model",
    category="loaders/diffusion-model",
    keywords=[
        "UNETLoader", "krea 2", "krea2", "krea-2", "turbo", "raw", "diffusion model loader", "load unet", "load diffusion model",
        "unet",
    ],
    description="Load a Krea 2 transformer (Turbo or Raw) from a single file: bf16, scaled fp8, int8 / ConvRot int8 and the other "
                "quantised formats stay as stored. variant picks the schedule (Raw: the resolution-aware shift, 52 steps with "
                "CFG 4.5 in the templates; Turbo: a fixed shift, 8 steps at CFG 1, one pass each); auto reads it from the file name. "
                "Use with Load text encoder (a Qwen3-VL-4B file) and Load VAE (the Qwen-Image VAE, family krea2).",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=_INPUTS,
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
)
def load_krea2(ctx: g.Context, *, file: g.ModelFileRef, variant: str, weight_dtype: str, memory_mode: str, residency: str = "auto") -> dict:
    return {"model": handle(_load(ctx, file, variant, weight_dtype, memory_mode, residency))}


@g.node(
    id="TextEncodeKrea2",
    references=g.refs.words_only("TextEncodeKrea2Edit"),
    version="1.0",
    title="Text encode (Krea 2)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncode", "prompt", "positive prompt", "negative prompt", "krea 2", "krea2", "qwen3-vl"],
    description="Encode a prompt for Krea 2 with its Qwen3-VL-4B text encoder (the release's template, 12 tapped layers, "
                "up to 507 prompt tokens). Plain text: weight markup is removed. Turbo samples at CFG 1, without a negative "
                "prompt; Raw reads one at a CFG above 1.",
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
def text_encode_krea2(ctx: g.Context, *, clip: g.ModelHandle, text: str) -> dict:
    context = encode(ctx, clip, text)
    ctx.log.info("encoded %d tokens", context.shape[1])
    return {"conditioning": g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=context)])}


@g.node(
    id="TextEncodeKrea2Edit",
    references=g.refs.after("Krea2EditReference", picture="image", vae="vae", target="target", words={"picture": "image {n}"}, most={"picture": 2},
                            also=["image", "image_2"], pairs=True),
    version="1.1",
    title="Text encode (Krea 2 edit)",
    category="conditioning/text-encode",
    keywords=["Krea2EditGroundedEncode", "krea 2 edit", "krea2 edit", "identity edit", "reference edit", "grounded prompt", "qwen3-vl"],
    description="Encode an edit instruction for Krea 2 reference editing with Qwen3-VL-4B looking at the reference "
                "pictures (one or two: the scene, then the subject), as the Krea 2 edit LoRAs were trained. Use with Krea 2 "
                "edit reference (same pictures, same order) and an edit LoRA. With CFG above 1 (Raw) wire a second one "
                "with an empty instruction and the same pictures as the negative. The text encoder needs its vision tower "
                "(Load text encoder, vision auto).",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[
        In("clip", "Clip<A>", label="Text encoder"),
        In("text", "String", default="", multiline=True, widget=g.w.prompt()),
        In("image", "Image", description="The picture to edit (two-picture edits: the scene)."),
        In("image_2", "Image", optional=True, description="A second reference (two-picture edits: the subject).", was=["image_b"]),
        In("grounding_px", "Int", default=edit.GROUNDING_PX, min=0, max=2048, step=16, advanced=True,
           description="Longest side the encoder sees (0: as is). Lower follows the instruction more, higher keeps more "
                       "likeness; the LoRAs were trained at 384 to 768."),
    ],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
)
@schedulable("text")
def text_encode_krea2_edit(ctx: g.Context, *, clip: g.ModelHandle, text: str, image: g.ImageValue, image_2: g.ImageValue | None = None,
                           grounding_px: int = edit.GROUNDING_PX) -> dict:
    pictures = [edit.grounding_picture(v.tensor[:1], int(grounding_px)) for v in (image, image_2) if v is not None]
    context = edit.encode(ctx, clip, text, pictures)
    ctx.log.info("encoded %d tokens with %d picture(s) (%s)", context.shape[1], len(pictures), ", ".join("x".join(map(str, p.size)) for p in pictures))
    return {"conditioning": g.ConditioningValue(arch=ARCH, entries=[g.CondEntry(cross_attn=context)])}


@g.node(
    id="Krea2EditReference",
    version="1.0",
    title="Krea 2 edit reference",
    category="conditioning/guidance",
    keywords=["Krea2EditModelPatch", "ReferenceLatent", "krea 2 edit", "krea2 edit", "identity edit", "edit reference", "source image"],
    description="Fit a picture to the output size (the edit LoRAs' trained protocol), encode it with the VAE and attach it "
                "as a reference to the positive prompt of a Krea 2 edit. Chain two for two-picture edits (scene first, then "
                "subject). The negative needs none: it shares the positive's references.",
    type_params={"A": g.arch(bound=ARCH)},
    inputs=[
        In("conditioning", "Conditioning<A>"),
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("image", "Image"),
        In("target", "Latent<A>", description="The latent the sampler starts from (Empty latent): the output size."),
        In("fit", "String", default="fit", choices=list(edit.FITS),
           description="fit: keep the picture's aspect inside the output (trained); crop: centre-crop to the output's aspect."),
        In("position", "String", default="aligned", choices=list(edit.POSITIONS),
           description="aligned: on the output's layout (trained); beside: next to the canvas, so the layout is free (a person "
                       "into a scene: scene aligned, person beside); bag of features: experimental."),
        In("boost", "Float", default=1.0, min=0.0, max=10.0, step=0.05,
           description="Pull toward the reference's look (above 1) or loosen it (below 1); 1 is off."),
    ],
    outputs=[Out("conditioning", "Conditioning<A>")],
    device="gpu",
    models=["vae"],
    chain=True,
)
def krea2_edit_reference(ctx: g.Context, *, conditioning: g.ConditioningValue, vae: g.ModelHandle, image: g.ImageValue,
                         target: g.LatentValue, fit: str = "fit", position: str = "aligned", boost: float = 1.0) -> dict:
    import torch

    from graft_core.components.vae.registry import vae_for
    from graft_core.conditioning import references

    if fit not in edit.FITS or position not in edit.POSITIONS:
        raise g.UserError(f"fit must be one of {list(edit.FITS)} and position one of {list(edit.POSITIONS)}")
    if not vae.descriptor.get("can_encode", True):
        raise g.UserError("vae.no_encoder: this VAE file has no usable encoder")
    if target.samples.ndim != 4:
        raise g.UserError(f"the target is an image latent [B, C, h, w], got {tuple(target.samples.shape)}")
    count = len(references.of(conditioning.entries[0])) if conditioning.entries else 0
    if count >= edit.MAX_REFERENCES:
        raise g.UserError(f"Krea 2 edits take at most {edit.MAX_REFERENCES} references (the LoRAs are trained with one or two)")
    height, width = target.samples.shape[-2] * C.SPATIAL, target.samples.shape[-1] * C.SPATIAL
    pixels = image.tensor[:1, ..., :3].permute(0, 3, 1, 2).float()
    fitted = edit.fit_pixels(pixels, height, width, fit)
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry):
        latent = vae_for(vae.descriptor).encode(entry.module, fitted.contiguous(), tile=None, overlap=0, check=ctx.check_cancelled)
    latent = latent.float().cpu() if isinstance(latent, torch.Tensor) else latent
    out = edit.with_options(references.add(conditioning, latent), position, boost)
    ctx.log.info("reference %d: %dx%d picture fitted (%s) to %dx%d of the %dx%d output, %s, boost %.2f", count + 1, pixels.shape[-1],
                 pixels.shape[-2], fit, fitted.shape[-1], fitted.shape[-2], width, height, position, boost)
    return {"conditioning": out}
