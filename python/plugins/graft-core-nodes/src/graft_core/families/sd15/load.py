"""LoadCheckpoint for an SD 1.x file: three component descriptors (UNet, CLIP-L, VAE) registered with the model manager."""

from __future__ import annotations

import math

import graft as g

from graft_core.families.sd15 import checkpoint as ckpt
from graft_core.families.sd15 import descriptors as d
from graft_core.families.sd15.config import SCALING_FACTOR
from graft_core.loading.sdxl import Prediction
from graft_core.loading.vae import vae_layout
from graft_core.sdxl.descriptors import VAE_LOADER, sampling_block

_ITEMSIZE = {"fp16": 2, "bf16": 2, "fp32": 4}


def _nbytes(shapes: dict[str, tuple[int, ...]], prefix: str, dtype: str) -> int:
    return sum(math.prod(s) for k, s in shapes.items() if k.startswith(prefix)) * _ITEMSIZE[dtype]


def load_checkpoint(ctx: g.Context, *, ref: g.ModelFileRef, path, shapes: dict[str, tuple[int, ...]], prediction: str, dtype: str,
                    residency: str) -> dict:
    ckpt.check_sd15(shapes)
    detected = ckpt.detect_prediction(shapes, path)
    pred = detected if prediction == "auto" else Prediction.parse(prediction)
    weights, vae_dt = d.checkpoint_dtype(dtype), d.vae_dtype("auto")
    ident = d.file_identity(ref, path)
    ctx.log.info("checkpoint %s: SD 1.x, prediction %s%s (%s)", ref.name or path.name, pred.kind, " + zero-terminal SNR" if pred.ztsnr else "",
                 "detected" if prediction == "auto" else "set by the node")
    base = dict(ref=ref, path=path, identity=ident, arch="sd15")
    unet = d.component(d.UNET_LOADER, "UNet", dtype=weights, nbytes=_nbytes(shapes, ckpt.UNET_PREFIX, weights), sampling=sampling_block(pred),
                       **base)
    clip = d.component(d.CLIP_LOADER, "text encoder", dtype=weights, nbytes=_nbytes(shapes, ckpt.CLIP_PREFIX, weights), **base,
                       options={"last_layer": d.DEFAULT_LAST_LAYER})
    layout = vae_layout({k[len(ckpt.VAE_PREFIX):]: s for k, s in shapes.items() if k.startswith(ckpt.VAE_PREFIX)})
    vae = d.component(VAE_LOADER, "VAE", dtype=vae_dt, nbytes=_nbytes(shapes, ckpt.VAE_PREFIX, vae_dt), standalone=False, **base,
                      options={"can_encode": layout.encoder, "latent_channels": layout.latent_channels, "scaling_factor": SCALING_FACTOR})
    handles = {}
    for name, desc in (("unet", unet), ("clip", clip), ("vae", vae)):
        desc = g.with_residency(desc, residency)
        loader = g.loaders.lookup(desc["loader"])
        ctx.models.get(desc["key"], load=lambda ds=desc, ld=loader: ld(ds), bytes_hint=desc["bytes"], label=desc["name"], arch="sd15",
                       residency=residency)
        handles[name] = d.handle(desc)
    return {"model": handles["unet"], "clip": handles["clip"], "vae": handles["vae"]}
