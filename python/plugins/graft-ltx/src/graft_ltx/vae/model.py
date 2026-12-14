"""The LTX-2.5 video VAE as a registry entry: detection, loading, encode and decode (with spatial and temporal tiling).

One module serves both files: the convolutional VAE (`decoder: "conv"`) and the DiffVAE (`decoder: "diffusion"`: same
encoder, the diffusion decoder). Latents are model-space: `(z - mean) / std` per channel, shape `[B, 128, F', H/32, W/32]`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.components.vae.registry import register_vae

from graft_ltx.common import assign, read_state
from graft_ltx.vae import conv, diffusion, tiling
from graft_ltx.vae.layout import ARCH, VIDEO

log = logging.getLogger("graft.ltx.vae")
LOADER = "graft_ltx.video_vae"
VAE_ID = "ltx2.video"
STATS = ("per_channel_statistics.mean-of-means", "per_channel_statistics.std-of-means")
# One temporal tile holds frames x height x width positions; the widest activation is 128 channels in bf16 (256 bytes per
# position) and a few are alive at once, so a tile takes about a fifth of the free VRAM (24M positions without a GPU).
VRAM_SHARE = 0.2
CPU_POSITIONS = 24_000_000
OVERLAP_FRAMES = 16
DIFFUSION_TILE = (80, 768, 768)  # frames, height, width in pixels
DIFFUSION_STRIDE = (56, 704, 704)


class LtxVideoVAE(nn.Module):
    def __init__(self, encoder: nn.Module | None, decoder: nn.Module, kind: str):
        super().__init__()
        self.encoder, self.decoder, self.kind = encoder, decoder, kind
        self.register_buffer("latents_mean", torch.zeros(128), persistent=False)
        self.register_buffer("latents_std", torch.ones(128), persistent=False)
        self.seed = 0  # the diffusion decoder's noise


def _shapes_ok(shapes: dict[str, tuple[int, ...]]) -> str | None:
    if "decoder.det_stages.0.0.attn.qkv.weight" in shapes and "decoder.diff_blocks.0.attn.qkv.weight" in shapes:
        return "diffusion"
    if "decoder.up_blocks.0.res_blocks.0.conv1.conv.weight" in shapes and "decoder.conv_in.conv.weight" in shapes:
        return "conv"
    return None


def detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    kind = _shapes_ok(shapes)
    if kind is None or not all(k in shapes for k in STATS):
        return None
    latent = shapes["decoder.conv_in.weight" if kind == "diffusion" else "decoder.conv_in.conv.weight"][1]
    encoder = "encoder.conv_in.conv.weight" in shapes and "encoder.conv_out.conv.weight" in shapes
    label = "LTX-2.5 video VAE (diffusion decoder)" if kind == "diffusion" else "LTX-2.5 video VAE"
    return {"arch": ARCH, "latent_channels": int(latent), "can_encode": encoder, "decoder": kind, "label": label}


def build(shapes: dict[str, tuple[int, ...]], meta_config: dict[str, Any]) -> LtxVideoVAE:
    kind = _shapes_ok(shapes)
    if kind is None:
        raise g.ModelLoadError("not an LTX-2.5 video VAE")
    encoder = None
    if "encoder.conv_in.conv.weight" in shapes:
        base, latent = shapes["encoder.conv_in.conv.weight"][0], shapes["encoder.conv_out.conv.weight"][0] - 1
        encoder = conv.Encoder(conv.block_list(meta_config, "encoder"), base=base, latent=latent)
    if kind == "diffusion":
        decoder = diffusion.DiffusionDecoder(diffusion.config_from(meta_config, shapes))
    else:
        width, latent = shapes["decoder.conv_in.conv.weight"][0], shapes["decoder.conv_in.conv.weight"][1]
        decoder = conv.Decoder(conv.block_list(meta_config, "decoder"), width, latent=latent)
    return LtxVideoVAE(encoder, decoder, kind)


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]) -> LtxVideoVAE:
    from graft_core.family.descriptor import torch_dtype

    state, meta = read_state(descriptor["path"])
    stats = {k: state.pop(k) for k in STATS if k in state}
    shapes = {k: tuple(v.shape) for k, v in state.items()}
    with torch.device("meta"):
        module = build(shapes, meta["config"])
    module = assign(module, state, torch_dtype(descriptor.get("dtype", "bf16")), name=descriptor.get("name", "VAE"), what="LTX-2.5 video VAE",
                    skip=("latents_mean", "latents_std"))
    n = len(stats[STATS[0]])
    module.latents_mean = stats[STATS[0]].float().reshape(n)
    module.latents_std = stats[STATS[1]].float().reshape(n)
    return module.eval().requires_grad_(False)


def _check_sizes(frames: int, h: int, w: int) -> None:
    if h % 32 or w % 32:
        raise g.UserError(f"LTX-2.5 video sides must be multiples of 32, got {w}x{h}")
    if (frames - 1) % 8:
        raise g.UserError(f"LTX-2.5 video needs 8n+1 frames (1, 9, 17, ...), got {frames}")


def _frame_tile(h: int, w: int) -> int:
    """Pixel frames per temporal tile for a frame of h x w pixels."""
    positions = torch.cuda.mem_get_info()[0] * VRAM_SHARE / 256 if torch.cuda.is_available() else CPU_POSITIONS
    return max(int(positions // max(h * w, 1)) // 8 * 8, 32)


def _stats(module: LtxVideoVAE, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (module.latents_mean.to(like.device).view(1, -1, 1, 1, 1), module.latents_std.to(like.device).view(1, -1, 1, 1, 1))


@torch.no_grad()
def encode(module: LtxVideoVAE, pixels: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check: Callable | None = None,
           **_: Any) -> torch.Tensor:
    """Pixels `[B, 3, F, H, W]` (or the frames of one clip `[F, 3, H, W]`) in 0..1 -> normalised latents `[B, 128, (F-1)/8+1, H/32, W/32]`."""
    if module.encoder is None:
        raise g.UserError("this LTX-2.5 VAE file has no encoder")
    p = next(module.encoder.parameters())
    x = pixels.to(p.device, p.dtype)
    if x.ndim == 4:  # an image batch is one clip: 1 frame, or 8n+1 frames (the generic VAE encode node passes frames this way)
        x = x.transpose(0, 1).unsqueeze(0)
    _check_sizes(x.shape[2], x.shape[3], x.shape[4])
    x = x * 2.0 - 1.0
    ov = overlap if overlap and overlap > 0 else 64
    fn = lambda t: module.encoder(t, causal=True)  # noqa: E731
    spatial = (lambda t: tiling.spatial(fn, t, tile=tile, overlap=ov, encode=True, check=check)) if tile else fn
    frames = _frame_tile(x.shape[3], x.shape[4])
    z = tiling.temporal_encode(spatial, x, tile=frames, overlap=OVERLAP_FRAMES, check=check) if x.shape[2] > frames + 1 else spatial(x)
    mean, std = _stats(module, z)
    return ((z.float() - mean) / std).contiguous()


@torch.no_grad()
def decode(module: LtxVideoVAE, samples: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check: Callable | None = None,
           **_: Any) -> torch.Tensor:
    """Normalised latents `[B, 128, F', h, w]` -> pixels `[B, 3, (F'-1)*8+1, 32h, 32w]` in 0..1."""
    p = next(module.decoder.parameters())
    z = samples.to(p.device, torch.float32)
    if z.ndim == 4:
        z = z.unsqueeze(2)
    mean, std = _stats(module, z)
    z = (z * std + mean).to(p.dtype)
    ov = overlap if overlap and overlap > 0 else 64
    if module.kind == "diffusion":
        tile_f, tile_h, tile_w = DIFFUSION_TILE
        if tile:
            tile_h = tile_w = int(tile)
        stride = (DIFFUSION_STRIDE[0], max(tile_h - ov, 32), max(tile_w - ov, 32))
        small = z.shape[2] * 8 <= tile_f and z.shape[3] * 32 <= tile_h and z.shape[4] * 32 <= tile_w
        if small:
            out = module.decoder(z, seed=module.seed, check=check)
        else:
            out = module.decoder.tiled(z, tile=(tile_f, tile_h, tile_w), stride=stride, seed=module.seed, check=check)
    else:
        fn = lambda t: module.decoder(t, causal=False)  # noqa: E731
        spatial = (lambda t: tiling.spatial(fn, t, tile=tile, overlap=ov, encode=False, check=check)) if tile else fn
        frames = _frame_tile(z.shape[3] * 32, z.shape[4] * 32)
        out = tiling.temporal_decode(spatial, z, tile=frames, overlap=OVERLAP_FRAMES, check=check) if z.shape[2] * 8 > frames else spatial(z)
    return ((out.float() + 1.0) * 0.5).clamp_(0.0, 1.0)


register_vae(VAE_ID, detect=detect, load=LOADER, encode=encode, decode=decode, layout=lambda arch: VIDEO)
