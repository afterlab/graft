"""The FLUX.2 VAE in Ideogram 4.6's latent space: the same files and network as `flux2` (its loader), the latent
2x2-patchified the same way (`[B, 128, H/16, W/16]`, channel c * 4 + 2 * row + column), normalised with the statistics
Ideogram 4.6 was trained with instead of the file's batch-norm ones (ideogram-oss/ideogram4.6 `latent_norm.py`, held per
(row, column, channel) in `families/ideogram46/config.py`). Load VAE gives a FLUX.2 VAE file this latent space when its
family is set to ideogram46; it never claims a file by itself."""

from __future__ import annotations

import torch

from graft_core.components.vae import flux2
from graft_core.components.vae.registry import register_vae

VAE_ID = "ideogram46"


def statistics() -> tuple[torch.Tensor, torch.Tensor]:
    """(shift, scale) `[128]` in the FLUX.2 packing's channel order."""
    from graft_core.families.ideogram46.config import AE_CHANNELS, LATENT_SCALE, LATENT_SHIFT, PATCH

    def order(values: tuple[float, ...]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32).view(PATCH, PATCH, AE_CHANNELS).permute(2, 0, 1).reshape(-1)

    return order(LATENT_SHIFT), order(LATENT_SCALE)


def _stats(vae, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shift, scale = statistics()
    return shift.view(1, -1, 1, 1).to(like.device), scale.view(1, -1, 1, 1).to(like.device)


def encode(vae, images: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check=None) -> torch.Tensor:
    return flux2.encode(vae, images, tile=tile, overlap=overlap, check=check, stats=_stats)


def decode(vae, samples: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check=None) -> torch.Tensor:
    return flux2.decode(vae, samples, tile=tile, overlap=overlap, check=check, stats=_stats)


register_vae(VAE_ID, detect=lambda shapes: None, load=flux2.LOADER, encode=encode, decode=decode, reads=flux2.VAE_ID, one_at_a_time=True)
