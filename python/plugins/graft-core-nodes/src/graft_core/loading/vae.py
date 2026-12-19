"""KL autoencoders from single files (SD family and the FLUX AE): layout inference, both kinds of
"decoder-only" files, decode.

Two architectures share the LDM key layout: SD-family VAEs (4 latent channels) have 1x1 `quant_conv` /
`post_quant_conv` layers around the latent; the FLUX AE (16 channels) has neither. The latent width is
read from `decoder.conv_in`, and whether the architecture uses quant convs from `post_quant_conv`.

Community "decoder-only" VAEs come in two kinds: files that still carry an encoder next to a
fine-tuned decoder, and files with no `encoder.*` keys at all. In an architecture with quant convs the
encoder is usable only when both `encoder.*` and `quant_conv.*` are present (the quant conv mixes the
encoder's moments; without it encoding would run through random weights); without quant convs the
encoder keys suffice. Otherwise the encoder side stays on the meta device and `VaeLayout.encoder` is
false, which is what the registry's `encoder` capability and the compile-time `vae.no_encoder` check
rely on. Decoding needs only `decoder.*` (and `post_quant_conv` where the architecture has one).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from graft import module_device

from graft_core.configs import load_config
from graft_core.loading.meta import assign_weights, empty_module

if TYPE_CHECKING:
    from diffusers import AutoencoderKL

_UP_CONV = re.compile(r"^decoder\.up\.(\d+)\.block\.(\d+)\.conv2\.weight$")
_ENCODER_SIDE = ("encoder.", "quant_conv.")


class VaeLayoutError(ValueError):
    """The keys do not describe an SD-family KL autoencoder."""


@dataclass(frozen=True)
class VaeLayout:
    latent_channels: int
    block_out_channels: tuple[int, ...]
    layers_per_block: int
    has_encoder_keys: bool
    has_quant_conv: bool
    has_post_quant_conv: bool = True

    @property
    def encoder(self) -> bool:
        """Capability `encoder`: the file can encode images (encoder, plus the quant conv where the
        architecture has quant convs)."""
        return self.has_encoder_keys and (self.has_quant_conv or not self.has_post_quant_conv)

    @property
    def kind(self) -> str:
        if self.encoder:
            return "full"
        if self.has_encoder_keys:
            return "decoder-only (encoder keys without quant_conv)"
        return "decoder-only (no encoder keys)"


def vae_layout(shapes: Mapping[str, tuple[int, ...]]) -> VaeLayout:
    """Infer the architecture from LDM-named keys (`decoder.up.N.block.M.conv2.weight` etc.)."""
    if "decoder.conv_in.weight" not in shapes or "decoder.conv_out.weight" not in shapes:
        raise VaeLayoutError("no decoder.conv_in / decoder.conv_out: not a KL autoencoder in LDM layout")
    widths: dict[int, int] = {}
    blocks: dict[int, int] = {}
    for key, shape in shapes.items():
        m = _UP_CONV.match(key)
        if m:
            level, block = int(m.group(1)), int(m.group(2))
            widths[level] = shape[0]
            blocks[level] = max(blocks.get(level, 0), block + 1)
    if not widths or sorted(widths) != list(range(len(widths))):
        raise VaeLayoutError("decoder up blocks are missing or not contiguous")
    return VaeLayout(
        latent_channels=int(shapes["decoder.conv_in.weight"][1]),
        block_out_channels=tuple(widths[i] for i in range(len(widths))),
        # The decoder has one more resnet per level than the encoder's layers_per_block.
        layers_per_block=max(blocks.values()) - 1,
        has_encoder_keys=any(k.startswith("encoder.") for k in shapes),
        has_quant_conv="quant_conv.weight" in shapes,
        has_post_quant_conv="post_quant_conv.weight" in shapes,
    )


def default_base(layout: VaeLayout) -> tuple[str, ...]:
    """Vendored base config for a layout: the FLUX AE (no quant convs) or the SDXL VAE."""
    return ("flux-ae",) if not layout.has_post_quant_conv else ("sdxl", "vae")


def vae_config(layout: VaeLayout, base: tuple[str, ...] | None = None) -> dict:
    """The vendored config (FLUX AE or SDXL VAE by layout unless `base` names one) with the inferred
    shape parameters filled in."""
    config = load_config(*(base or default_base(layout)))
    n = len(layout.block_out_channels)
    config.update(
        latent_channels=layout.latent_channels,
        block_out_channels=list(layout.block_out_channels),
        layers_per_block=layout.layers_per_block,
        down_block_types=["DownEncoderBlock2D"] * n,
        up_block_types=["UpDecoderBlock2D"] * n,
        use_quant_conv=layout.has_post_quant_conv,
        use_post_quant_conv=layout.has_post_quant_conv,
    )
    return config


def load_vae(
    state: Mapping[str, torch.Tensor],
    *,
    device: str | torch.device,
    dtype: torch.dtype,
    base: tuple[str, ...] | None = None,
):
    """Build an `AutoencoderKL` from LDM-named tensors (prefix already stripped).

    Returns `(vae, layout)`; when `layout.encoder` is false the encoder side is left on meta.
    """
    from diffusers import AutoencoderKL
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint

    layout = vae_layout({k: tuple(v.shape) for k, v in state.items()})
    config = vae_config(layout, base)
    usable = dict(state) if layout.encoder else {k: v for k, v in state.items() if not k.startswith(_ENCODER_SIDE)}
    converted = convert_ldm_vae_checkpoint(usable, config)
    vae = empty_module(lambda: AutoencoderKL.from_config(config))
    assign_weights(
        vae,
        converted,
        device=device,
        dtype=dtype,
        allow_missing=() if layout.encoder else _ENCODER_SIDE,
    )
    vae.eval().requires_grad_(False)
    return vae, layout


@contextmanager
def tiling(vae, tile: int | None, overlap: int = 0) -> Iterator[None]:
    """Run encode / decode of `vae` in overlapping square tiles of `tile` pixels (diffusers' tiled VAE, whose
    tile size, latent tile size and overlap factor are attributes in the pinned release); no-op for `None`.
    The previous settings are restored on exit, so a shared module is never left tiled."""
    if not tile:
        yield
        return
    ratio = 2 ** (len(vae.config.block_out_channels) - 1)
    tile = max(ratio * 8, tile // ratio * ratio)
    saved = (vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size, vae.tile_overlap_factor)
    vae.use_tiling = True
    vae.tile_sample_min_size, vae.tile_latent_min_size = tile, tile // ratio
    vae.tile_overlap_factor = min(max(overlap, 0), tile // 2) / tile
    try:
        yield
    finally:
        vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size, vae.tile_overlap_factor = saved


@contextmanager
def checked(module, check: Callable[[], None] | None) -> Iterator[None]:
    """Calls `check` (a node's `ctx.check_cancelled`) before every forward of `module`: once per batch item and,
    with tiling on, once per tile, so a cancel stops a decode or encode between tiles, not after the image."""
    if check is None:
        yield
        return
    handle = module.register_forward_pre_hook(lambda _module, _args: check())
    try:
        yield
    finally:
        handle.remove()


def _device_dtype(vae) -> tuple[torch.device, torch.dtype]:
    return module_device(vae), next(vae.decoder.parameters()).dtype


@torch.inference_mode()
def decode(vae: AutoencoderKL, samples: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check: Callable[[], None] | None = None) -> torch.Tensor:
    """Model-space latents `(z - shift) * scale` -> images in [0, 1], `[B, 3, H, W]` float32 on CPU.

    Items are decoded one at a time (memory is the same for any batch size); `tile` / `overlap` (pixels)
    switch on diffusers' tiled decoding; `check` runs before each item and tile (`checked`).
    """
    scale = vae.config.scaling_factor
    shift = getattr(vae.config, "shift_factor", None) or 0.0
    device, dtype = _device_dtype(vae)
    images = []
    with tiling(vae, tile, overlap), checked(vae.decoder, check):
        for item in samples.split(1):
            z = item.to(device=device, dtype=dtype) / scale + shift
            images.append(vae.decode(z).sample.float().cpu())
    return ((torch.cat(images) + 1.0) / 2.0).clamp(0.0, 1.0)


@torch.inference_mode()
def encode(vae: AutoencoderKL, images: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check: Callable[[], None] | None = None) -> torch.Tensor:
    """Images `[B, 3, H, W]` in [0, 1] (sides multiples of the VAE's downscale) -> model-space latents
    `(z - shift) * scale`, float32 on CPU. The latent is the mean of the encoder's distribution, so encoding
    is deterministic. `check` runs before each item and tile (`checked`)."""
    scale = vae.config.scaling_factor
    shift = getattr(vae.config, "shift_factor", None) or 0.0
    device, dtype = _device_dtype(vae)
    latents = []
    with tiling(vae, tile, overlap), checked(vae.encoder, check):
        for item in images.split(1):
            x = (item.to(device=device, dtype=dtype) * 2.0 - 1.0)
            latents.append(((vae.encode(x).latent_dist.mean.float() - shift) * scale).cpu())
    return torch.cat(latents)
