"""Loader nodes: LoadCheckpoint, LoadVAE, ClipSetLastLayer (node-catalog.md section 2)."""

from __future__ import annotations

import math

import graft as g
from graft import In, Out

from graft_core.loading import sdxl as ckpt_module
from graft_core.loading.state_dict import WeightsFormatError, read_header
from graft_core.components.vae import registry as vae_registry
from graft_core.loading.vae import vae_layout
from graft_core.sdxl import descriptors as d
from graft_core.sdxl.loaders import VAE_PREFIXES, SdxlTextEncoders

_ITEMSIZE = {"fp16": 2, "bf16": 2, "fp32": 4}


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
    title="Load checkpoint",
    category="loaders/checkpoint",
    keywords=["CheckpointLoaderSimple", "CheckpointLoader", "load model", "checkpoint loader", "sdxl checkpoint"],
    description="Load an SDXL single-file checkpoint as UNet, both text encoders and VAE. The prediction type "
                "(eps, v, or v with zero-terminal SNR) is detected from the file's markers unless set.",
    type_params={"A": g.arch(from_model_file="ckpt")},
    inputs=[
        In("ckpt", "ModelFile<checkpoint>", label="Checkpoint", widget=g.w.model("checkpoint")),
        In("prediction", "String", default="auto", choices=["auto", "eps", "v", "v_ztsnr"], advanced=True,
           description="auto reads the v_pred / ztsnr markers of the file."),
        In("dtype", "String", default="auto", choices=["auto", "fp16", "bf16"], advanced=True,
           description="UNet and text encoders (auto: fp16). The VAE runs in bf16 (fp32 without bf16 support)."),
        g.residency_input(),
    ],
    outputs=[Out("model", "Model<A>"), Out("clip", "Clip<A>", label="CLIP"), Out("vae", "Vae<A>", label="VAE", caps_from="ckpt")],
    device="cpu",
    cache="memory",
    comfy=g.comfy("CheckpointLoaderSimple", inputs={"ckpt_name": "ckpt"}, outputs=["model", "clip", "vae"], widgets=["ckpt"]),
)
def load_checkpoint(ctx: g.Context, *, ckpt: g.ModelFileRef, prediction: str, dtype: str, residency: str = "auto") -> dict:
    path = ctx.resolve_model(ckpt)
    try:
        shapes, detected = _inspect(path)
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
    clip = d.component(d.CLIP_LOADER, "text encoders", dtype=weights, last_layer=d.DEFAULT_LAST_LAYER,
                       nbytes=_nbytes(shapes, ckpt_module.CLIP_L_PREFIX, weights) + _nbytes(shapes, ckpt_module.CLIP_G_PREFIX, weights), **base)
    layout = vae_layout({k[len(ckpt_module.VAE_PREFIX):]: s for k, s in shapes.items() if k.startswith(ckpt_module.VAE_PREFIX)})
    vae = d.component(d.VAE_LOADER, "VAE", dtype=vae_dt, nbytes=_nbytes(shapes, ckpt_module.VAE_PREFIX, vae_dt), standalone=False,
                      can_encode=layout.encoder, latent_channels=layout.latent_channels, **base)
    one = OneRead(path, weights, vae_dt, prediction)
    handles = {}
    for name, desc in (("unet", unet), ("clip", clip), ("vae", vae)):
        desc = g.with_residency(desc, residency)
        loader = g.loaders.lookup(desc["loader"])
        ctx.models.get(desc["key"], load=lambda n=name, ds=desc, ld=loader: one.take(n, lambda: ld(ds)), bytes_hint=desc["bytes"],
                       label=desc["name"], arch="sdxl", residency=residency)
        handles[name] = d.handle(desc)
    return {"model": handles["unet"], "clip": handles["clip"], "vae": handles["vae"]}


def _inspect(path):
    tensors, _ = read_header(path)
    shapes = {k: v.shape for k, v in tensors.items()}
    ckpt_module.check_sdxl(shapes)
    return shapes, ckpt_module.detect_prediction(shapes)


@g.node(
    id="LoadVAE",
    version="1.0",
    title="Load VAE",
    category="loaders/vae",
    keywords=["VAELoader", "vae loader", "autoencoder"],
    description="Load a KL autoencoder: SD-family (4 channels, including decoder-only files of both kinds) or the "
                "FLUX autoencoder (16 channels). A file without a usable encoder decodes but cannot encode.",
    type_params={"A": g.arch(from_model_file="vae")},
    inputs=[
        In("vae", "ModelFile<vae>", label="VAE", widget=g.w.model("vae")),
        In("dtype", "String", default="auto", choices=["auto", "bf16", "fp32"], advanced=True,
           description="auto: bf16 where supported, else fp32 (fp16 overflows in the SD VAE)."),
        g.residency_input(),
    ],
    outputs=[Out("vae", "Vae<A>", label="VAE", caps_from="vae")],
    device="cpu",
    comfy=g.comfy("VAELoader", inputs={"vae_name": "vae"}, outputs=["vae"], widgets=["vae"]),
)
def load_vae_file(ctx: g.Context, *, vae: g.ModelFileRef, dtype: str, residency: str = "auto") -> dict:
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
    if entry.id != vae_registry.DEFAULT:
        found["vae"] = entry.id
    dt = d.vae_dtype(dtype)
    desc = d.component(entry.load, "VAE", ref=vae, path=path, identity=d.file_identity(vae, path), dtype=dt, arch=arch,
                       nbytes=sum(math.prod(s) for s in shapes.values()) * _ITEMSIZE[dt], standalone=True, **found)
    desc = g.with_residency(desc, residency)
    ctx.log.info("VAE %s: %d latent channels, %s", vae.name or path.name, desc.get("latent_channels", 0), label)
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(entry.load)(desc), bytes_hint=desc["bytes"], label=desc["name"], arch=arch,
                   residency=residency)
    return {"vae": d.handle(desc)}


@g.node(
    id="ClipSetLastLayer",
    version="1.0",
    title="Set CLIP last layer",
    category="loaders/text-encoders",
    keywords=["CLIPSetLastLayer", "clip skip", "last layer"],
    description="Which text-encoder layer feeds the conditioning (the clip skip setting): -1 is the last layer, "
                "-2 the penultimate (the SDXL default). Changes the descriptor only; the weights stay shared.",
    type_params={"A": g.arch(bound="sdxl")},
    inputs=[In("clip", "Clip<A>", label="CLIP"), In("last_layer", "Int", default=-2, min=-24, max=-1, widget=g.w.slider())],
    outputs=[Out("clip", "Clip<A>", label="CLIP")],
    device="cpu",
    models=["clip"],
    comfy=g.comfy("CLIPSetLastLayer", inputs={"stop_at_clip_layer": "last_layer"}, outputs=["clip"], widgets=["last_layer"]),
)
def clip_set_last_layer(ctx: g.Context, *, clip: g.ModelHandle, last_layer: int) -> dict:
    if not -24 <= last_layer <= -1:
        raise g.UserError(f"last_layer must be between -24 and -1, got {last_layer}")
    return {"clip": d.derive(clip, last_layer=int(last_layer))}
