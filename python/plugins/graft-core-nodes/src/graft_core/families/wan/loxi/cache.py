"""The key/value caches of Loxi-Edit's streaming loop (eval_loxi_edit.py and model_loxiedit.py, Apache-2.0).

One cache per denoising step, each with every block's keys and values of `CACHE_FRAMES` latent frames of tokens. Slots, in
frames: 0 the reference picture, 1.. the denoised history, then the newest chunk's noisy latent and its driving latent. The first
chunk (start 0) writes its reference and its two noisy frames (its driving frames are not kept); a later chunk at start s <= 5
writes its noisy and driving frames at s + 1 and s + 2 (over the previous chunk's driving frame) and attends to the first s + 3; from
s = 6 on the frames after the first history frame move one slot to the front, the chunk is written at 6 and 7 and all 8 are attended
to. After steps 1 and 3 the cache of the step before takes this step's frames from 2 on (`copy_back`): the high-noise steps share
their history, as do the low-noise ones.
"""

from __future__ import annotations

import torch

from graft_core.families.wan.loxi.network import CACHE_FRAMES

COPY_AFTER = (1, 3)  # steps whose cache is copied into the step before's


class StepCache:
    """Keys and values `[layers, 1, CACHE_FRAMES * frame_len, heads, head_dim]` of one denoising step."""

    def __init__(self, layers: int, frame_len: int, heads: int, head_dim: int, *, device: torch.device, dtype: torch.dtype):
        shape = (layers, 1, CACHE_FRAMES * frame_len, heads, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.frame_len = frame_len
        self.start = 0

    def layers(self, start: int) -> list[LayerCache]:
        """One view per block for a call at chunk position `start` (the release's `min(start_idx, 6)`)."""
        self.start = min(int(start), CACHE_FRAMES - 2)
        return [LayerCache(self, i) for i in range(self.k.shape[0])]

    @staticmethod
    def nbytes(layers: int, frame_len: int, heads: int, head_dim: int, dtype: torch.dtype) -> int:
        return 2 * layers * CACHE_FRAMES * frame_len * heads * head_dim * dtype.itemsize


class LayerCache:
    def __init__(self, cache: StepCache, layer: int):
        self.cache, self.layer = cache, layer

    def update(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write this call's keys and values `[1, N, heads, head_dim]` (unrotated) and give the keys and values to attend to."""
        c, n = self.cache, self.cache.frame_len
        ck, cv = c.k[self.layer], c.v[self.layer]
        s = c.start
        if s == 0:
            ck[:, : 3 * n].copy_(k[:, : 3 * n])
            cv[:, : 3 * n].copy_(v[:, : 3 * n])
            return k, v
        if s <= 5:
            ck[:, n * (1 + s): n * (3 + s)].copy_(k)
            cv[:, n * (1 + s): n * (3 + s)].copy_(v)
        else:
            ck[:, 2 * n: 6 * n].copy_(ck[:, 3 * n: 7 * n].clone())
            cv[:, 2 * n: 6 * n].copy_(cv[:, 3 * n: 7 * n].clone())
            ck[:, 6 * n:].copy_(k)
            cv[:, 6 * n:].copy_(v)
        end = min(3 + s, CACHE_FRAMES) * n
        return ck[:, :end], cv[:, :end]


def copy_back(caches: list[StepCache], step: int) -> None:
    """After `step` 1 or 3: the cache of the step before takes this step's frames from 2 on."""
    if step in COPY_AFTER:
        start = 2 * caches[step].frame_len
        caches[step - 1].k[:, :, start:].copy_(caches[step].k[:, :, start:])
        caches[step - 1].v[:, :, start:].copy_(caches[step].v[:, :, start:])
