"""FLUX nodes: LoadFluxModel, LoadFluxTextEncoders, TextEncodeFlux, FluxGuidance (node-catalog.md section 2,
4.5, 4.6)."""

from __future__ import annotations

import torch

import graft as g
from graft import In, Out

from graft_core.flux import kontext, loaders  # noqa: F401  (registers the model loaders and the Kontext nodes)
from graft_core.flux.descriptors import (
    ENCODER_LOADER,
    TRANSFORMER_LOADER,
    component,
    estimate_bytes,
    file_identity,
    flow_sampling,
    handle,
    pair_identity,
    storage_dtype,
)
from graft_core.flux.encode import encode, resolve_length
from graft_core.flux.transformer import UnsupportedTransformer, inspect_transformer
from graft_core.loading.state_dict import WeightsFormatError, is_gguf, read_header
from graft_core.family.registry import families
from graft_core.sampling.settings import with_inputs
from graft_core.text.kinds import encoder_kind, refuse
from graft_core.text.schedule import schedulable

MEMORY_MODES = ["auto", "gpu", "model_offload", "sequential_offload"]
_T5_PROBES = ("encoder.block.0.layer.0.SelfAttention.q.weight", "enc.blk.0.attn_q.weight")
_CLIP_PROBE = "text_model.encoder.layers.0.self_attn.q_proj.weight"
# The built-in families load in their order (SDXL, FLUX.1, then the others); FLUX.1 declares its architectures there.
families()


@g.node(
    id="LoadFluxModel",
    was=["LoadDiffusionModel"],
    version="1.1",
    title="Load FLUX.1 model",
    category="loaders/diffusion-model",
    keywords=["UNETLoader", "unet loader", "load unet", "flux transformer", "diffusion model loader", "load diffusion model", "unet"],
    description="Load a FLUX.1 dev, schnell, Krea dev or Kontext dev transformer from a single file (bf16 / fp8 safetensors or GGUF). "
                "weight_dtype re-stores plain weights, quantize nf4 stores the block linears as 4-bit NF4, "
                "memory_mode overrides the worker's mode for this model.",
    type_params={"A": g.arch(from_model_file="file")},
    inputs=[
        In("file", "ModelFile<diffusion_model>", widget=g.w.model("diffusion_model", "flux1")),
        In("weight_dtype", "String", default="auto", choices=list(("auto", "bf16", "fp8_e4m3fn", "fp8_e5m2")), advanced=True,
           description="Storage of the linear weights (auto: as the file; GGUF files stay quantised). Compute is bf16."),
        In("quantize", "String", default="none", choices=["none", "nf4"], advanced=True,
           description="nf4: bitsandbytes 4-bit weights for the double and single blocks (about 6.5 GB resident; needs CUDA)."),
        In("memory_mode", "String", default="auto", choices=MEMORY_MODES, advanced=True,
           description="auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>")],
    device="cpu",
    cache="memory",
    comfy=g.comfy("UNETLoader", inputs={"unet_name": "file"}, outputs=["model"], widgets=["file", "weight_dtype"]),
)
def load_flux_model(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, quantize: str, memory_mode: str,
                    residency: str = "auto") -> dict:
    path = ctx.resolve_model(file)
    try:
        info = inspect_transformer(path)
    except (UnsupportedTransformer, WeightsFormatError, ValueError) as err:
        raise g.Unsupported(f"{file.name or path.name}: {err}") from err
    if weight_dtype not in ("auto", "bf16", "fp8_e4m3fn", "fp8_e5m2"):
        raise g.UserError(f"weight_dtype must be auto, bf16, fp8_e4m3fn or fp8_e5m2, got {weight_dtype!r}")
    if quantize not in ("none", "nf4"):
        raise g.UserError(f"quantize must be none or nf4, got {quantize!r}")
    if memory_mode not in MEMORY_MODES:
        raise g.UserError(f"memory_mode must be one of {MEMORY_MODES}, got {memory_mode!r}")
    if quantize == "nf4" and not torch.cuda.is_available():
        raise g.Unsupported("quantize nf4 needs a CUDA device (bitsandbytes quantises on the accelerator)")
    if is_gguf(path) and weight_dtype != "auto":
        ctx.log.info("%s is GGUF: weight_dtype %s does not apply, its blocks stay quantised", file.name or path.name, weight_dtype)
    nbytes = estimate_bytes(path, storage_dtype(weight_dtype), nf4=quantize == "nf4")
    tag = weight_dtype + ("+nf4" if quantize == "nf4" else "")
    desc = component(TRANSFORMER_LOADER, "transformer", ref=file, path=path, identity=file_identity(file, path), dtype=tag, arch=info.arch,
                     nbytes=nbytes, sampling=flow_sampling(info.variant), compute_dtype="bf16", weight_dtype=weight_dtype,
                     memory_mode=memory_mode, storage=info.storage, options={"quantize": quantize})
    desc = g.with_residency(desc, residency)
    ctx.log.info("transformer %s: FLUX.1 %s, file storage %s, held as %s%s, about %.2f GB, memory mode %s", file.name or path.name,
                 info.lineage or info.variant, info.storage, weight_dtype, " + NF4 blocks" if quantize == "nf4" else "", nbytes / 1e9, memory_mode)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(TRANSFORMER_LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=info.arch,
                   residency=residency)
    return {"model": handle(desc)}


def _has_key(path, *names: str, suffix: bool = False) -> bool:
    tensors, _ = read_header(path)
    return any(k == n or (suffix and k.endswith(n)) for k in tensors for n in names)


@g.node(
    id="LoadFluxTextEncoders",
    version="1.0",
    title="Load FLUX.1 text encoders",
    category="loaders/text-encoders",
    keywords=["DualCLIPLoader", "CLIPLoader", "t5 loader", "clip l", "dual clip loader"],
    description="Load CLIP-L and T5-XXL (fp16, fp8 or GGUF, kept in the file's format) as the FLUX text encoders. "
                "t5_dtype re-stores plain weights; device auto runs the encoders on the CPU when they do not fit the card's free memory.",
    inputs=[
        In("clip_l", "ModelFile<text_encoder>", label="CLIP-L", widget=g.w.model("text_encoder", "clip_l")),
        In("t5", "ModelFile<text_encoder>", label="T5", widget=g.w.model("text_encoder", "t5xxl")),
        In("t5_dtype", "String", label="T5 dtype", default="auto", choices=["auto", "fp16", "fp8_e4m3fn"], advanced=True,
           description="Storage of the T5 linear weights (auto: as the file; GGUF stays quantised). Compute is bf16."),
        In("device", "String", default="auto", choices=["auto", "gpu", "cpu"], advanced=True,
           description="cpu keeps both encoders off the card; auto picks cpu when their weights exceed half of it or the memory free now."),
        g.residency_input(),
    ],
    outputs=[Out("clip", "Clip<flux1>", label="Text encoder")],
    device="cpu",
    cache="memory",
    comfy=g.comfy("DualCLIPLoader", inputs={"clip_name1": "clip_l", "clip_name2": "t5"}, outputs=["clip"], widgets=["clip_l", "t5"]),
)
def load_flux_text_encoders(ctx: g.Context, *, clip_l: g.ModelFileRef, t5: g.ModelFileRef, t5_dtype: str, device: str,
                            residency: str = "auto") -> dict:
    if t5_dtype not in ("auto", "fp16", "fp8_e4m3fn") or device not in ("auto", "gpu", "cpu"):
        raise g.UserError(f"t5_dtype must be auto, fp16 or fp8_e4m3fn and device auto, gpu or cpu, got {t5_dtype!r} / {device!r}")
    clip_path, t5_path = ctx.resolve_model(clip_l), ctx.resolve_model(t5)
    try:
        # CLIP-G and umT5 have the same tensor names with other widths and another vocabulary.
        clip_kind, t5_kind = encoder_kind(clip_path), encoder_kind(t5_path)
        if not _has_key(clip_path, _CLIP_PROBE, suffix=True) or (clip_kind and clip_kind.id == "clip_g"):
            raise refuse(clip_l.name or clip_path.name, clip_path, "FLUX.1 needs a CLIP-L text encoder here", clip_kind)
        if not _has_key(t5_path, *_T5_PROBES, suffix=True) or (t5_kind and t5_kind.id.startswith(("umt5", "byt5"))):
            raise refuse(t5.name or t5_path.name, t5_path, "FLUX.1 needs a T5-XXL text encoder here", t5_kind)
    except (WeightsFormatError, ValueError) as err:
        raise g.Unsupported(f"{err}") from err
    ident = pair_identity(file_identity(clip_l, clip_path), file_identity(t5, t5_path))
    nbytes = estimate_bytes(clip_path, None) + estimate_bytes(t5_path, storage_dtype(t5_dtype))
    desc = component(ENCODER_LOADER, "text encoders", ref=t5, path=t5_path, identity=ident, dtype=t5_dtype, arch="flux1", nbytes=nbytes,
                     device=device, options={"clip_path": str(clip_path), "t5_dtype": t5_dtype, "last_layer": -1})
    desc["name"] = "FLUX text encoders"
    desc = g.with_residency(desc, residency)
    ctx.log.info("text encoders: CLIP-L %s + T5-XXL %s, T5 held as %s, about %.2f GB, device %s", clip_l.name or clip_path.name,
                 t5.name or t5_path.name, t5_dtype, nbytes / 1e9, device)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(ENCODER_LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch="flux1",
                   residency=residency)
    return {"clip": handle(desc)}


@g.node(
    id="TextEncodeFlux",
    version="1.0",
    title="Text encode (FLUX.1)",
    category="conditioning/text-encode",
    keywords=["CLIPTextEncodeFlux", "flux prompt", "t5 prompt"],
    description="Encode a prompt for FLUX: CLIP-L pooled output plus the T5-XXL sequence padded to max_length tokens "
                "(512 for dev, 256 for schnell; auto picks it from the sampler's model). guidance is the distilled "
                "guidance value for dev and is ignored by schnell.",
    inputs=[
        In("clip", "Clip<flux1>", label="Text encoder"),
        In("clip_text", "String", label="CLIP-L text", default="", multiline=True, widget=g.w.prompt(), description="Prompt for CLIP-L (pooled)."),
        In("t5_text", "String", label="T5 text", default="", multiline=True, widget=g.w.prompt(), description="Prompt for T5; empty uses the CLIP-L text."),
        In("guidance", "Float", default=3.5, min=0.0, max=100.0, step=0.1,
           description="Distilled guidance (FLUX dev 3.5, Krea dev 4.5, Kontext dev 2.5)."),
        In("max_length", "String", default="auto", choices=["auto", "256", "512"], advanced=True,
           arch_defaults={"flux1": 512, "flux1.schnell": 256},
           description="T5 sequence length. Padding takes part in T5's attention, so this changes the encoding."),
    ],
    outputs=[Out("conditioning", "Conditioning<flux1>")],
    device="gpu",
    models=["clip"],
    chain=True,
    cache="disk",
    comfy=g.comfy("CLIPTextEncodeFlux", inputs={}, outputs=["conditioning"], widgets=["clip_text", "t5_text", "guidance"]),
)
@schedulable("clip_text", "t5_text")
def text_encode_flux(ctx: g.Context, *, clip: g.ModelHandle, clip_text: str, t5_text: str, guidance: float, max_length: str) -> dict:
    length, how = resolve_length(max_length)
    enc = encode(ctx, clip, clip_text, t5_text or clip_text, length)
    if enc.cached:
        ctx.log.info("T5 length %d (%s): encoding reused from the cache", length, how)
    else:
        ctx.log.info("T5 length %d (%s): %d real tokens, encoders on %s", length, how, enc.tokens, enc.device)
        if enc.tokens >= length:
            ctx.log.warning("the T5 prompt fills all %d tokens and was cut off", length)
    entry = g.CondEntry(cross_attn=enc.t5, pooled=enc.pooled, extras={"guidance": float(guidance), "max_length": length})
    return {"conditioning": g.ConditioningValue(arch="flux1", entries=[entry])}


@g.node(
    id="FluxGuidance",
    version="1.0",
    title="FLUX.1 guidance",
    category="conditioning/guidance",
    keywords=["FluxGuidance", "guidance scale", "distilled guidance"],
    description="Set the distilled guidance value of every entry of a FLUX conditioning (FLUX dev; schnell ignores it).",
    inputs=[
        In("conditioning", "Conditioning<flux1>"),
        In("guidance", "Float", default=3.5, min=0.0, max=100.0, step=0.1),
    ],
    outputs=[Out("conditioning", "Conditioning<flux1>")],
    device="cpu",
    comfy=g.comfy("FluxGuidance", inputs={}, outputs=["conditioning"], widgets=["guidance"]),
)
def flux_guidance(ctx: g.Context, *, conditioning: g.ConditioningValue, guidance: float) -> dict:
    entries = [with_inputs(e, "FLUX.1 guidance", {"guidance": float(guidance)}) for e in conditioning.entries]
    return {"conditioning": g.ConditioningValue(arch=conditioning.arch, entries=entries)}
