"""Real models as node inputs for the gate tools, loaded with the N1 / N2 loaders and registered with the
in-process host's model manager. The descriptors name dev-only loaders registered here (the loader nodes
of later packages register their own); they rebuild the network from the file if the manager drops it.
"""

from __future__ import annotations

import gc
from pathlib import Path

import leaxer as lx
import torch
from PIL import Image

from leaxer_core.flux.ae import load_flux_ae
from leaxer_core.flux.t5 import load_t5
from leaxer_core.flux.text import T5_LENGTHS, clip_pooled, load_clip_l, t5_hidden
from leaxer_core.flux.transformer import load_transformer
from leaxer_core.loading.sdxl import load_sdxl_checkpoint
from leaxer_core.loading.vae import decode
from leaxer_core.sampling.models import size_ids
from leaxer_core.tools.node_harness import NodeHost
from leaxer_core.tools.parity.images import to_pil
from leaxer_core.conditioning.sdxl_text import encode_sdxl

SDXL_LOADER = "leaxer_core.gate.sdxl_unet"
FLUX_LOADER = "leaxer_core.gate.flux_transformer"


@lx.model_loader(SDXL_LOADER)
def _sdxl_unet(descriptor: dict) -> torch.nn.Module:
    return load_sdxl_checkpoint(descriptor["path"], device="cpu").unet


@lx.model_loader(FLUX_LOADER)
def _flux_transformer(descriptor: dict) -> torch.nn.Module:
    return load_transformer(descriptor["path"], device="cpu")[0]


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


class SdxlModels:
    """One SDXL checkpoint: the UNet as a manager entry, CLIP-L / CLIP-G and the VAE on the GPU."""

    def __init__(self, host: NodeHost, path: Path, label: str):
        ckpt = load_sdxl_checkpoint(path, device="cpu")
        self.host, self.label, self.prediction = host, label, ckpt.prediction
        self.clip_l, self.clip_g, self.vae = (m.to("cuda") for m in (ckpt.clip_l, ckpt.clip_g, ckpt.vae))
        unet = ckpt.unet
        descriptor = {"loader": SDXL_LOADER, "key": f"gate:sdxl:{label}", "arch": "sdxl", "name": label, "path": str(path),
                      "sampling": {"kind": "discrete", "prediction": ckpt.prediction.kind, "ztsnr": ckpt.prediction.ztsnr}}
        self.handle = host.model(descriptor, load=lambda: unet, label=f"{label} UNet")

    def cond(self, *prompts: str, width: int, height: int, strengths: tuple[float, ...] = ()) -> lx.ConditioningValue:
        """One entry per prompt (several = ConditioningCombine), with SDXL size ids."""
        entries = []
        for i, text in enumerate(prompts):
            enc = encode_sdxl(self.clip_l, self.clip_g, text)
            extras = {"time_ids": size_ids(height, width)}
            if i < len(strengths):
                extras["strength"] = strengths[i]
            entries.append(lx.CondEntry(cross_attn=enc.context, pooled=enc.pooled, extras=extras))
        return lx.ConditioningValue(arch="sdxl", entries=entries)

    def empty(self, width: int, height: int) -> lx.LatentValue:
        return lx.LatentValue(samples=torch.zeros(1, 4, height // 8, width // 8), arch="sdxl")

    def decode(self, latent: torch.Tensor) -> Image.Image:
        return to_pil(decode(self.vae, latent.float())[0])

    def close(self) -> None:
        self.host.models.unload(self.handle.key)
        del self.clip_l, self.clip_g, self.vae
        free()


class FluxPrompts:
    """FLUX conditioning for a fixed set of prompts: CLIP-L pooled + T5 fp16 (bf16 compute) at the
    variant's length; the encoders are freed after encoding."""

    def __init__(self, clip_l: Path, t5: Path, prompts: list[str], lengths: tuple[int, ...] = (256, 512)):
        clip = load_clip_l(clip_l, device="cuda")
        pooled = {p: clip_pooled(clip, p) for p in prompts}
        del clip
        free()
        model, _ = load_t5(t5, device="cuda")
        self.texts = {(p, n): (t5_hidden(model, p, n)[0], pooled[p]) for p in prompts for n in lengths}
        del model
        free()

    def cond(self, prompt: str, variant: str, *, guidance: float = 3.5) -> lx.ConditioningValue:
        hidden, pooled = self.texts[(prompt, T5_LENGTHS[variant])]
        return lx.ConditioningValue(arch="flux1", entries=[lx.CondEntry(cross_attn=hidden, pooled=pooled, extras={"guidance": guidance})])


class FluxModels:
    """One FLUX.1 transformer as a manager entry (dev or schnell from the file), plus the AE on the GPU."""

    def __init__(self, host: NodeHost, path: Path, ae: Path, label: str):
        transformer, info, _ = load_transformer(path, device="cpu")
        self.host, self.variant = host, info.variant
        self.vae, _ = load_flux_ae(ae, device="cuda")
        dev = info.variant == "dev"
        descriptor = {"loader": FLUX_LOADER, "key": f"gate:flux:{label}", "arch": f"flux1.{info.variant}", "name": label,
                      "path": str(path), "compute_dtype": "bf16",
                      "sampling": {"kind": "flow", "guidance": dev, "shift": {"mode": "dynamic" if dev else "none"}}}
        self.handle = host.model(descriptor, load=lambda: transformer, label=f"{label} transformer")

    def empty(self, width: int, height: int) -> lx.LatentValue:
        return lx.LatentValue(samples=torch.zeros(1, 16, height // 8, width // 8), arch="flux1")

    def decode(self, latent: torch.Tensor) -> Image.Image:
        return to_pil(decode(self.vae, latent.float())[0])

    def close(self) -> None:
        self.host.models.unload(self.handle.key)
        del self.vae
        free()
