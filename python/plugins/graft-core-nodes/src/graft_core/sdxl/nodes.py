"""Loader nodes: LoadCheckpoint, LoadVAE, ClipSetLastLayer (node-catalog.md section 2)."""

from __future__ import annotations

import math
from typing import Any

import graft as g
from graft import In, Out

from graft_core.families.sd15 import checkpoint as sd15_ckpt
from graft_core.families.sd15 import config as sd15_scale
from graft_core.families.sd15 import load as sd15_load
from graft_core.loading import sdxl as ckpt_module
from graft_core.loading.state_dict import WeightsFormatError, read_header
from graft_core.components.vae import registry as vae_registry
from graft_core.family.registry import families, find_family
from graft_core.loading.vae import vae_layout
from graft_core.sdxl import descriptors as d
from graft_core.sdxl.loaders import VAE_PREFIXES, SdxlTextEncoders

_ITEMSIZE = {"fp16": 2, "bf16": 2, "fp32": 4}
# LoadVAE's family choices: SD 1.x / SDXL (their autoencoders look alike) and every other family whose latents a shared VAE
# file decodes (FamilySpec.vae; the file's own arch names only the family it was released with).
VAE_FAMILIES = ["auto", "sdxl", "sd15", *sorted({f.arch for f in families() if f.vae and f.arch not in ("sdxl", "sd15", "flux1")})]

def _nbytes(shapes: dict[str, tuple[int, ...]], prefix: str, dtype: str) -> int:
    return sum(math.prod(s) for k, s in shapes.items() if k.startswith(prefix)) * _ITEMSIZE[dtype]


class OneRead:
    """Reads a checkpoint once for the first component the manager asks for and hands the others out of that
    read; a component taken already (rebuilt after an eviction) comes from its registered loader instead."""

    def __init__(self, path, dtype: str, vae_dtype: str, prediction: str):
        self.args = dict(unet_dtype=d.torch_dtype(dtype), text_dtype=d.torch_dtype(dtype), vae_dtype=d.torch_dtype(vae_dtype), prediction=prediction)
        self.path, self.parts = path, None

    def take(self, name: str, fallback):
        if self.parts is None:
            c = ckpt_module.load_sdxl_checkpoint(self.path, device="cpu", **self.args)
            self.parts = {"unet": c.unet, "clip": SdxlTextEncoders(c.clip_l, c.clip_g), "vae": c.vae}
        return self.parts.pop(name) if name in self.parts else fallback()


@g.node(
    id="LoadCheckpoint",
    version="1.0",
    title="Load checkpoint (SD 1.x, SDXL)",
    category="loaders/checkpoint",
    keywords=[
        "CheckpointLoaderSimple", "CheckpointLoader", "load model", "checkpoint loader", "sdxl checkpoint", "checkpoint",
        "load diffusion model",
    ],
    description="Load an SDXL or SD 1.x single-file checkpoint as UNet, text encoder(s) and VAE; the family comes from the "
                "file. The prediction type (eps, v, or v with zero-terminal SNR) is detected from the file's markers (SD 1.x: "
                "or its sidecar YAML) unless set.",
    type_params={"A": g.arch(from_model_file="ckpt")},
    inputs=[
        In("ckpt", "ModelFile<checkpoint>", label="Checkpoint", widget=g.w.model("checkpoint")),
        In("prediction", "String", default="auto", choices=["auto", "eps", "v", "v_ztsnr"], advanced=True,
           description="auto reads the v_pred / ztsnr markers of the file."),
        In("dtype", "String", default="auto", choices=["auto", "fp16", "bf16"], advanced=True,
           description="UNet and text encoders (auto: fp16). The VAE runs in bf16 (fp32 without bf16 support)."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>"), Out("clip", "Clip<A>", label="Text encoder"), Out("vae", "Vae<A>", label="VAE", caps_from="ckpt")],
    device="cpu",
    cache="memory",
    comfy=g.comfy("CheckpointLoaderSimple", inputs={"ckpt_name": "ckpt"}, outputs=["model", "clip", "vae"], widgets=["ckpt"]),
)
def load_checkpoint(ctx: g.Context, *, ckpt: g.ModelFileRef, prediction: str, dtype: str, residency: str = "auto") -> dict:
    path = ctx.resolve_model(ckpt)
    try:
        shapes = _shapes(path)
        if sd15_ckpt.claims(shapes):
            return sd15_load.load_checkpoint(ctx, ref=ckpt, path=path, shapes=shapes, prediction=prediction, dtype=dtype, residency=residency)
        ckpt_module.check_sdxl(shapes)
        detected = ckpt_module.detect_prediction(shapes)
    except (ckpt_module.UnsupportedCheckpoint, WeightsFormatError, ValueError) as err:
        raise g.Unsupported(f"{ckpt.name or path.name}: {err}") from err
    pred = detected if prediction == "auto" else ckpt_module.Prediction.parse(prediction)
    weights, vae_dt = d.checkpoint_dtype(dtype), d.vae_dtype("auto")
    ident = d.file_identity(ckpt, path)
    ctx.log.info("checkpoint %s: SDXL, prediction %s%s (%s)", ckpt.name or path.name, pred.kind,
                 " + zero-terminal SNR" if pred.ztsnr else "", "detected" if prediction == "auto" else "set by the node")
    base = dict(ref=ckpt, path=path, identity=ident, arch="sdxl")
    unet = d.component(d.UNET_LOADER, "UNet", dtype=weights, nbytes=_nbytes(shapes, ckpt_module.UNET_PREFIX, weights),
                       sampling=d.sampling_block(pred), **base)
    clip = d.component(d.CLIP_LOADER, "text encoders", dtype=weights,
                       nbytes=_nbytes(shapes, ckpt_module.CLIP_L_PREFIX, weights) + _nbytes(shapes, ckpt_module.CLIP_G_PREFIX, weights),
                       **base, options={"last_layer": d.DEFAULT_LAST_LAYER})
    layout = vae_layout({k[len(ckpt_module.VAE_PREFIX):]: s for k, s in shapes.items() if k.startswith(ckpt_module.VAE_PREFIX)})
    vae = d.component(d.VAE_LOADER, "VAE", dtype=vae_dt, nbytes=_nbytes(shapes, ckpt_module.VAE_PREFIX, vae_dt), standalone=False, **base,
                      options={"can_encode": layout.encoder, "latent_channels": layout.latent_channels})
    one = OneRead(path, weights, vae_dt, prediction)
    handles = {}
    for name, desc in (("unet", unet), ("clip", clip), ("vae", vae)):
        desc = g.with_residency(desc, residency)
        loader = g.lookup_loader(desc["loader"])
        ctx.models.get(desc["key"], load=lambda n=name, ds=desc, ld=loader: one.take(n, lambda: ld(ds)), bytes_hint=desc["bytes"],
                       label=desc["name"], arch="sdxl", residency=residency)
        handles[name] = d.handle(desc)
    return {"model": handles["unet"], "clip": handles["clip"], "vae": handles["vae"]}


def _shapes(path) -> dict[str, tuple[int, ...]]:
    tensors, _ = read_header(path)
    return {k: v.shape for k, v in tensors.items()}


def _served(spec: Any, family: str, entry: Any, found: dict, what: str) -> Any:
    """The VAE of `spec` (its `vae`, then each of its `vaes`, in its own layout) that a file detected as `entry` serves: the same
    weights, or the family's own latent space on them (Ideogram 4.6 on the FLUX.2 VAE, SANA-Video 2.5 on the LTX-2.5 and H3 audio
    VAEs). None fits: a refusal naming what the family takes."""
    offered = []
    for i, vid in enumerate((spec.vae, *spec.vaes)):
        served = vae_registry.vae_for({"vae": vid})
        want = spec.layout(family).channels if i == 0 or served.layout is None else served.layout(family).channels
        if entry.id in (served.id, served.reads) and want == found.get("latent_channels"):
            return served
        offered.append(f"the {served.reads or vid} VAE with {want} latent channels")
    raise g.UserError(f"{what}; {spec.title} takes {' or '.join(offered)}")


@g.node(
    id="LoadVAE",
    version="1.1",
    title="Load VAE",
    category="loaders/vae",
    keywords=["VAELoader", "vae loader", "autoencoder"],
    description="Load a KL autoencoder: SD-family (4 channels, including decoder-only files of both kinds) or the "
                "FLUX autoencoder (16 channels). A file without a usable encoder decodes but cannot encode. SD 1.x and "
                "SDXL autoencoders look alike: auto reads the file's registry architecture (SDXL for a 4-channel file); "
                "choose sd15 for an SD 1.x VAE so its latent scale (0.18215) is used.",
    type_params={"A": g.arch(from_input_or_model_file=("family", "vae"))},
    inputs=[
        In("vae", "ModelFile<vae>", label="VAE", widget=g.w.model("vae")),
        In("family", "String", default="auto", choices=VAE_FAMILIES, arch_choices="vae", const_only=True,
           description="Which model family the VAE serves; auto uses the architecture the registry detected for the file "
                       "(a shared autoencoder, e.g. the FLUX.1 one for Z-Image, needs the family set)."),
        In("dtype", "String", default="auto", choices=["auto", "bf16", "fp32"], advanced=True,
           description="auto: bf16 where supported, else fp32 (fp16 overflows in the SD VAE)."),
        g.residency_input(),
    ],
    outputs=[Out("vae", "Vae<A>", label="VAE", caps_from="vae")],
    device="cpu",
    comfy=g.comfy("VAELoader", inputs={"vae_name": "vae"}, outputs=["vae"], widgets=["vae"]),
)
def load_vae_file(ctx: g.Context, *, vae: g.ModelFileRef, dtype: str, family: str = "auto", residency: str = "auto") -> dict:
    path = ctx.resolve_model(vae)
    try:
        tensors, _ = read_header(path)
    except (WeightsFormatError, ValueError, OSError) as err:
        raise g.ModelLoadError(f"{vae.name or path.name}: {err}") from err
    prefix = next((p for p in VAE_PREFIXES if any(k.startswith(p) for k in tensors)), "")
    shapes = {k[len(prefix):]: t.shape for k, t in tensors.items() if k.startswith(prefix)}
    try:
        entry, found = vae_registry.detect(shapes)
    except ValueError as err:
        raise g.Unsupported(f"{vae.name or path.name}: {err}") from err
    found = dict(found)
    arch, label = found.pop("arch"), found.pop("label", entry.id)
    if family == "auto" and arch == "sdxl" and vae.arch == "sd15":
        arch = "sd15"  # the registry tells an SD 1.x file from an SDXL one by its name; the shapes are the same
    elif family != "auto" and arch != "flux1" and found.get("latent_channels") == 4:
        arch = family  # SD 1.x and SDXL autoencoders are the same network with a different latent scale
    elif family not in ("auto", arch) and (spec := find_family(family)) is not None and spec.vae:
        entry = _served(spec, family, entry, found, f"{vae.name or path.name} is a {found.get('latent_channels')}-channel {label} VAE")
        arch = family  # a shared autoencoder serving another family (same weights and latent scale)
    if arch == "sd15":
        found["scaling_factor"] = sd15_scale.SCALING_FACTOR
    if entry.id != vae_registry.DEFAULT:
        found["vae"] = entry.id
    dt = d.vae_dtype(dtype)
    desc = d.component(entry.load, "VAE", ref=vae, path=path, identity=d.file_identity(vae, path), dtype=dt, arch=arch,
                       nbytes=sum(math.prod(s) for s in shapes.values()) * _ITEMSIZE[dt], standalone=True, options=found)
    if arch == "sd15":
        desc["key"] += ":sd15"  # the same file under another family is another module (its latent scale differs)
    desc = g.with_residency(desc, residency)
    ctx.log.info("VAE %s: %d latent channels, %s", vae.name or path.name, desc.get("latent_channels", 0), label)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(entry.load)(desc), bytes_hint=desc["bytes"], label=desc["name"], arch=arch,
                   residency=residency)
    return {"vae": d.handle(desc)}


@g.node(
    id="ClipSetLastLayer",
    version="1.0",
    title="Set CLIP last layer",
    category="loaders/text-encoders",
    keywords=["CLIPSetLastLayer", "clip skip", "last layer"],
    description="Which text-encoder layer feeds the conditioning (the clip skip setting): -1 is the last layer, "
                "-2 the penultimate (the SDXL default; SD 1.5 defaults to -1, clip skip 2 is -2). Changes the descriptor only; "
                "the weights stay shared.",
    type_params={"A": g.arch()},
    inputs=[In("clip", "Clip<A>", label="Text encoder"), In("last_layer", "Int", default=-2, min=-24, max=-1, widget=g.w.slider())],
    outputs=[Out("clip", "Clip<A>", label="Text encoder")],
    device="cpu",
    models=["clip"],
    comfy=g.comfy("CLIPSetLastLayer", inputs={"stop_at_clip_layer": "last_layer"}, outputs=["clip"], widgets=["last_layer"]),
)
def clip_set_last_layer(ctx: g.Context, *, clip: g.ModelHandle, last_layer: int) -> dict:
    if not -24 <= last_layer <= -1:
        raise g.UserError(f"last_layer must be between -24 and -1, got {last_layer}")
    return {"clip": d.derive(clip, last_layer=int(last_layer))}
