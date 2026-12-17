"""SCAIL-2's colour-coded masks (zai-org/SCAIL-2 `wan/utils/scail_utils.py` `extract_and_compress_mask_to_latent`,
Apache-2.0): a mask picture is read as 7 binary colour channels (white, red, green, blue, yellow, magenta, cyan: a
channel counts as on above 225 of 255), averaged down to the latent grid (3 halvings, rounding up) and folded 4 pixel
frames per latent frame (the first frame 4 times): `[28, T, h, w]`.

Meaning (SCAIL-2's README): black = the background there must not show, white = the background there shows, a colour =
a character (the same colour in the reference mask and the driving mask ties a character to a motion)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

ON = 225.0 / 255.0
BLUE = (0.0, 0.0, 1.0)


def latent(frames: torch.Tensor, temporal: int = 4) -> torch.Tensor:
    """`[F, H, W, 3]` in 0..1 (F = 4n+1) -> `[28, T, h, w]` in 0..1."""
    x = frames[..., :3].float().permute(0, 3, 1, 2)  # [F, 3, H, W]
    r, gr, b = ((x[:, i:i + 1] > ON).float() for i in range(3))
    nr, ng, nb = 1 - r, 1 - gr, 1 - b
    seven = torch.cat([r * gr * b, r * ng * nb, nr * gr * nb, nr * ng * b, r * gr * nb, r * ng * b, nr * gr * b], dim=1)
    h, w = x.shape[-2:]
    for _ in range(3):
        h, w = (h + 1) // 2, (w + 1) // 2
    seven = F.interpolate(seven, size=(h, w), mode="area")
    n = x.shape[0]
    t = (n - 1) // temporal + 1
    padded = torch.cat([seven[:1].repeat(temporal, 1, 1, 1), seven[1:]], dim=0)[: t * temporal]
    return padded.reshape(t, temporal * 7, h, w).permute(1, 0, 2, 3).contiguous()


def from_mask(mask: torch.Tensor, colour: tuple[float, float, float] = BLUE, *, shows: bool = True) -> torch.Tensor:
    """A colour-coded picture `[..., H, W, 3]` from a Graft mask `[..., H, W]`: the person in `colour`, the rest white
    when the background there `shows` in the result, else black. SCAIL-2 animates with the reference's background
    (reference white, driving black) and replaces in the driving clip's (reference black, driving white)."""
    m = (mask.float() > 0.5).unsqueeze(-1)
    return torch.where(m, torch.tensor(colour), torch.full((3,), float(shows)))


def cut_out(picture: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The reference picture `[H, W, 3]` black where its colour-coded mask is black: SCAIL-2's replacement references show
    the character alone, and a background left in the picture takes the place of the driving clip's."""
    return picture * (mask.amax(dim=-1, keepdim=True) > 0.5).to(picture)


def from_pose(frames: torch.Tensor, colour: tuple[float, float, float] = BLUE, threshold: float = 0.1) -> torch.Tensor:
    """A driving mask `[F, H, W, 3]` from pose frames: the drawn pose in `colour`, the rest black (as SCAIL-2's
    pose-driven examples)."""
    m = (frames[..., :3].float().amax(dim=-1, keepdim=True) > threshold)
    return torch.where(m, torch.tensor(colour), torch.zeros(3))
