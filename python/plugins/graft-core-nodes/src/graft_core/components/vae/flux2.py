"""The FLUX.2 VAE family: `AutoencoderKLFlux2` (32 latent channels, 2x2 patchified to 128, BatchNorm latent statistics)
and its smaller-decoder variant (decoder widths 96-384) that MOSS-Image uses.

Model-space latents are what the DiT sees: the encoder's mean `[B, 32, H/8, W/8]`, 2x2-patchified to
`[B, 128, H/16, W/16]` and normalised with the file's `bn.running_mean` / `bn.running_var`
(`(z - mean) / sqrt(var + eps)`); decode undoes both. Two key layouts load: the original LDM names (the encoder's quant
conv under `encoder.`, the decoder's under `decoder.`) and the diffusers names (`encoder.down_blocks...`, top-level
`quant_conv`). Spatial tiling goes through diffusers' tiled VAE (`loading.vae.tiling`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.components.vae.registry import register_vae
from graft_core.family.descriptor import torch_dtype
from graft_core.loading.meta import assign_weights, empty_module
from graft_core.loading.state_dict import open_state_dict, select_prefix
from graft_core.loading.vae import checked, tiling

VAE_ID = "flux2"
LOADER = "graft_core.flux2_vae"
PREFIXES = ("vae.", "first_stage_model.", "")
LATENT = 32  # channels of the autoencoder itself; the DiT's are 4x that (2x2 patches)
PATCH = 2
EPS = 1e-4  # BatchNorm eps of the reference config

_LDM_UP = re.compile(r"^decoder\.up\.(\d+)\.block\.0\.conv2\.weight$")
_LDM_DOWN = re.compile(r"^encoder\.down\.(\d+)\.block\.0\.conv2\.weight$")
_DIF_UP = re.compile(r"^decoder\.up_blocks\.(\d+)\.resnets\.0\.conv2\.weight$")
_DIF_DOWN = re.compile(r"^encoder\.down_blocks\.(\d+)\.resnets\.0\.conv2\.weight$")
_LDM_ENC_BLOCK = re.compile(r"^encoder\.down\.0\.block\.(\d+)\.conv1\.weight$")
_DIF_ENC_BLOCK = re.compile(r"^encoder\.down_blocks\.0\.resnets\.(\d+)\.conv1\.weight$")


def _widths(shapes: Mapping[str, tuple[int, ...]], pattern: re.Pattern) -> list[int]:
    found: dict[int, int] = {}
    for key, shape in shapes.items():
        m = pattern.match(key)
        if m:
            found[int(m.group(1))] = int(shape[0])
    if not found or sorted(found) != list(range(len(found))):
        return []
    return [found[i] for i in range(len(found))]


def _count(shapes: Mapping[str, tuple[int, ...]], pattern: re.Pattern) -> int:
    return max((int(m.group(1)) + 1 for k in shapes if (m := pattern.match(k))), default=0)


def layout_of(shapes: Mapping[str, tuple[int, ...]]) -> dict[str, Any] | None:
    """Architecture facts from tensor shapes, or None when this is not a FLUX.2 VAE. Raises ValueError for a near miss."""
    bn = shapes.get("bn.running_mean")
    if bn is None or tuple(bn) != (LATENT * PATCH * PATCH,):
        return None
    if "decoder.conv_in.weight" not in shapes:
        raise ValueError("a FLUX.2 VAE file (bn statistics) without decoder.conv_in")
    if int(shapes["decoder.conv_in.weight"][1]) != LATENT:
        return None
    ldm = any(k.startswith("decoder.up.") for k in shapes)
    dec_up = _widths(shapes, _LDM_UP if ldm else _DIF_UP)
    if not dec_up:
        raise ValueError("FLUX.2 VAE decoder up blocks are missing or not contiguous")
    if not ldm:
        dec_up = dec_up[::-1]  # diffusers lists the up blocks from the lowest resolution
    enc = _widths(shapes, _LDM_DOWN if ldm else _DIF_DOWN)
    quant = "encoder.quant_conv.weight" in shapes if ldm else "quant_conv.weight" in shapes
    has_encoder = bool(enc) and quant
    return {
        "ldm": ldm,
        "decoder_channels": dec_up,
        "encoder_channels": enc or dec_up,
        "layers_per_block": _count(shapes, _LDM_ENC_BLOCK if ldm else _DIF_ENC_BLOCK) or 2,
        "has_encoder": has_encoder,
        "post_quant": ("decoder.post_quant_conv.weight" if ldm else "post_quant_conv.weight") in shapes,
    }


def detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    found = layout_of(shapes)
    if found is None:
        return None
    small = max(found["decoder_channels"]) < max(found["encoder_channels"])
    return {"arch": "flux2", "latent_channels": LATENT * PATCH * PATCH, "can_encode": found["has_encoder"],
            "label": "FLUX.2 VAE (small decoder)" if small else "FLUX.2 VAE", "decoder_channels": found["decoder_channels"]}


def config_for(found: Mapping[str, Any]) -> dict[str, Any]:
    n = len(found["encoder_channels"])
    return {
        "in_channels": 3, "out_channels": 3, "down_block_types": ["DownEncoderBlock2D"] * n, "up_block_types": ["UpDecoderBlock2D"] * n,
        "block_out_channels": list(found["encoder_channels"]), "decoder_block_out_channels": list(found["decoder_channels"]),
        "layers_per_block": found["layers_per_block"], "act_fn": "silu", "latent_channels": LATENT, "norm_num_groups": 32,
        "sample_size": 1024, "use_quant_conv": True, "use_post_quant_conv": found["post_quant"], "mid_block_add_attention": True,
        "batch_norm_eps": EPS, "batch_norm_momentum": 0.1, "patch_size": [PATCH, PATCH],
    }


def build(state: Mapping[str, torch.Tensor], *, device: str | torch.device, dtype: torch.dtype):
    """`AutoencoderKLFlux2` from LDM- or diffusers-named tensors (prefix already stripped); the BatchNorm statistics stay
    float32. A file with no usable encoder keeps only the decoder (`vae.encoder` and `vae.quant_conv` are None)."""
    from diffusers import AutoencoderKLFlux2

    shapes = {k: tuple(v.shape) for k, v in state.items()}
    found = layout_of(shapes)
    if found is None:
        raise ValueError("not a FLUX.2 VAE")
    state = dict(state)
    if found["ldm"]:
        from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint

        for old, new in (("encoder.quant_conv.", "quant_conv."), ("decoder.post_quant_conv.", "post_quant_conv.")):
            for k in [k for k in state if k.startswith(old)]:
                state[new + k[len(old):]] = state.pop(k)
        bn = {k: state.pop(k) for k in [k for k in state if k.startswith("bn.")]}
        state = {**convert_ldm_vae_checkpoint(state, config_for(found)), **bn}
    config = config_for(found)
    side = ("encoder.", "quant_conv.")
    if not found["has_encoder"]:
        state = {k: v for k, v in state.items() if not k.startswith(side)}
    vae = empty_module(lambda: AutoencoderKLFlux2.from_config(config))
    bn_stats = {k: state[k] for k in ("bn.running_mean", "bn.running_var") if k in state}
    state.setdefault("bn.num_batches_tracked", torch.zeros((), dtype=torch.long))
    assign_weights(vae, state, device=device, dtype=dtype, allow_missing=() if found["has_encoder"] else side)
    vae.bn.running_mean = bn_stats["bn.running_mean"].to(device=device, dtype=torch.float32)
    vae.bn.running_var = bn_stats["bn.running_var"].to(device=device, dtype=torch.float32)
    vae.eval().requires_grad_(False)
    if not found["has_encoder"]:
        vae.encoder = vae.quant_conv = None
    return vae


@g.model_loader(LOADER)
def load_flux2_vae(descriptor: dict[str, Any]) -> nn.Module:
    state = select_prefix(open_state_dict(descriptor["path"], prefixes=None if descriptor.get("standalone") else ["vae."]), PREFIXES)
    return build(state, device="cpu", dtype=torch_dtype(descriptor["dtype"]))


def patchify(z: torch.Tensor) -> torch.Tensor:
    """`[B, C, H, W]` -> `[B, 4C, H/2, W/2]` (the FLUX.2 pipeline's channel order)."""
    b, c, h, w = z.shape
    return z.view(b, c, h // PATCH, PATCH, w // PATCH, PATCH).permute(0, 1, 3, 5, 2, 4).reshape(b, c * PATCH * PATCH, h // PATCH, w // PATCH)


def unpatchify(z: torch.Tensor) -> torch.Tensor:
    b, c, h, w = z.shape
    return z.reshape(b, c // (PATCH * PATCH), PATCH, PATCH, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // (PATCH * PATCH), h * PATCH, w * PATCH)


def _stats(vae, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(like.device, torch.float32)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1).to(like.device, torch.float32) + vae.config.batch_norm_eps)
    return mean, std


@torch.inference_mode()
def encode(vae, images: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check=None, stats=None) -> torch.Tensor:
    """Images `[B, 3, H, W]` in 0..1 (sides multiples of 16) -> model-space latents `[B, 128, H/16, W/16]`, float32 on CPU.
    `stats(vae, like)`: the (mean, std) the patchified latent is normalised with (default: the file's batch-norm ones)."""
    stats = stats or _stats
    if vae.encoder is None:
        raise g.UserError("vae.no_encoder: this VAE file has no usable encoder (a decoder-only VAE decodes only)")
    device, param = g.module_device(vae), next(vae.encoder.parameters())
    out = []
    with tiling(vae, tile, overlap), checked(vae.encoder, check):
        for item in images.split(1):
            x = item.to(device=device, dtype=param.dtype) * 2.0 - 1.0
            z = patchify(vae.encode(x).latent_dist.mean.float())
            mean, std = stats(vae, z)
            out.append(((z - mean) / std).cpu())
    return torch.cat(out)


@torch.inference_mode()
def decode(vae, samples: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check=None, stats=None) -> torch.Tensor:
    """Model-space latents `[B, 128, h, w]` -> images `[B, 3, 16h, 16w]` in 0..1, float32 on CPU (`stats` as in `encode`)."""
    stats = stats or _stats
    device, param = g.module_device(vae), next(vae.decoder.parameters())
    out = []
    with tiling(vae, tile, overlap), checked(vae.decoder, check):
        for item in samples.split(1):
            item = item.to(device, torch.float32)
            mean, std = stats(vae, item)
            z = unpatchify(item * std + mean).to(param.dtype)
            out.append(vae.decode(z).sample.float().cpu())
    return ((torch.cat(out) + 1.0) / 2.0).clamp(0.0, 1.0)


register_vae(VAE_ID, detect=detect, load=LOADER, encode=encode, decode=decode, one_at_a_time=True)
