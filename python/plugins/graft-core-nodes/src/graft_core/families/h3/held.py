"""One Ref2VA transformer call on a given latent, with held rows: the prompt, reference pictures, an optional held frame at the time of
the latent's first frame, and clean sound.

For packs that refine a latent they made (TaoMate-RefVSR in graft.restore, reached through `graft_core.packs.h3`). The call packs
`[text | picture references | held frame | sound | video]`: the pictures as Ref2VA's references (`ref2va.positions`, their latents at
t = KEYFRAME_T with the fixed keyframe noise), the held frame as one more such frame whose rotary time is the latent's first frame (no
picture number), the sound as clean audio rows (t = 1) and the video rows at 1 - sigma. It returns Graft's velocity (x0 = x - sigma v).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from graft_core.families.h3 import config as C
from graft_core.families.h3 import ref2va as R
from graft_core.families.h3.adapter import audio_rows, frame_grid, keyframe_noise, patchify, unpatchify
from graft_core.families.minimax_dit.network import AUDIO_TAG, IMAGE_TAG


@dataclass
class Held:
    """What a call holds besides the video: the prompt's rows and tags, the reference pictures' latents and an optional held frame."""

    text: torch.Tensor  # [1, L, 5120]
    tags: torch.Tensor  # [L] modality tags (0 video for vision blocks, 1 text)
    pictures: list[torch.Tensor]  # reference latents [1, 24, 1, h, w] (keyframe recipe)
    hd: torch.Tensor | None = None  # a held frame's latent [1, 24, 1, h, w] at the latent's size (an HD opening frame)


def _noised(latent: torch.Tensor, index: int) -> torch.Tensor:
    lat = latent[:1].float().cpu()
    lat = lat.unsqueeze(2) if lat.ndim == 4 else lat
    return C.KEYFRAME_T * lat + (1.0 - C.KEYFRAME_T) * keyframe_noise(lat, index)


def pack(cond: Held, frames: int, h: int, w: int, n_audio: int, sigma: float, hd: bool) -> dict[str, torch.Tensor]:
    """Condition rows, positions, row timesteps and tags of one call on a [1, 24, frames, h, w] latent with n_audio audio
    latents per channel (`hd`: the HD frame takes part)."""
    text_len = cond.text.shape[1]
    blocks = [R.Block("image", 1, int(p.shape[-2]), int(p.shape[-1])) for p in cond.pictures]
    pos, n_vis, _ = R.positions(text_len, blocks, frames, h, w, n_audio)
    rows = [patchify(_noised(p, i)) for i, p in enumerate(cond.pictures)]
    n_target = frames * (h // C.PATCH) * (w // C.PATCH)
    if hd and cond.hd is not None:
        if tuple(cond.hd.shape[-2:]) != (h, w):
            raise ValueError(f"the HD frame's latent is {tuple(cond.hd.shape[-2:])}, the clip's {(h, w)}")
        rows.append(patchify(_noised(cond.hd, len(cond.pictures))))
        grid_hw, _ = frame_grid(h, w)
        p = torch.empty(grid_hw.shape[0], 3, dtype=torch.float64)
        p[:, 0] = pos[-n_target, 0]  # the time of the clip's first latent frame
        p[:, 1:] = grid_hw
        cut = text_len + n_vis
        pos = torch.cat([pos[:cut], p, pos[cut:]])
    cond_rows = torch.cat(rows, dim=1) if rows else None
    n_cond = 0 if cond_rows is None else cond_rows.shape[1]
    n_audio_rows = C.STEREO * n_audio
    uniq, index = R.row_timesteps(text_len, n_cond, 0, n_audio_rows, n_target, 1.0 - float(sigma), 1.0)
    tags = torch.cat([cond.tags.long().reshape(-1), torch.full((n_cond,), IMAGE_TAG, dtype=torch.long),
                      torch.full((n_audio_rows,), AUDIO_TAG, dtype=torch.long), torch.full((n_target,), IMAGE_TAG, dtype=torch.long)])
    return {"cond": cond_rows, "positions": pos, "timesteps": uniq, "index": index, "tags": tags, "n_cond": n_cond}


def velocity(module: torch.nn.Module, device: torch.device, cond: Held, x: torch.Tensor, audio: torch.Tensor, sigma: float,
             hd: bool) -> torch.Tensor:
    """Graft's flow velocity (x0 = x - sigma v) of the video latent x [1, 24, T, h, w] with the clean sound latent audio [1, 64, A]."""
    b, _, frames, h, w = x.shape
    p = pack(cond, frames, h, w, int(audio.shape[-1]), sigma, hd)
    dtype = getattr(module, "compute_dtype", torch.bfloat16)
    target = patchify(x.float())
    rows = target if p["cond"] is None else torch.cat([p["cond"].to(target), target], dim=1)
    sound = audio_rows(audio.float())
    text = cond.text.to(device, dtype)
    v, _ = module(rows.to(device), text, p["timesteps"].to(device), p["index"].to(device), p["tags"].to(device), p["positions"].to(device),
                  out_rows=target.shape[1], audio=sound.to(device), condition_rows=p["n_cond"])
    return -unpatchify(v.float(), frames, h, w).cpu()
