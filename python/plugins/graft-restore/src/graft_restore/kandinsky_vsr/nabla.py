"""NABLA sparse attention of the Kandinsky 6 SR transformer: the tokens come in blocks of 64 (8 x 8 of one latent frame); a
query block attends to the key blocks that hold the top 80 % (the threshold) of its block-averaged attention, joined with
a sliding-tile prior (every block within 11 x 7 x 7 blocks of it). The mask is made per head from that call's queries and
keys, as in the release.

On a CUDA card the block mask runs through PyTorch's compiled flex attention, compiled once for every token count, with
64 x 64 kernel tiles (the mask's block size). Elsewhere, and where flex attention does not compile, the same mask runs
as a dense boolean mask over a few query blocks at a time through SDPA: the same result up to rounding, slower.

After diffusers' transformer_kandinsky6_sr.py (nabla_block_mask, sliding_tile_mask; Apache-2.0); see SOURCE.md.
"""

from __future__ import annotations

import logging
import math
import threading

import torch
import torch.nn.functional as F
from graft import is_out_of_memory

log = logging.getLogger("graft.restore.kandinsky_vsr")
BLOCK = 64
DENSE_ELEMENTS = 1 << 26  # score elements of one dense fallback call
_lock = threading.Lock()
_flex = {"fn": None, "failed": False}


def triton_card(device: torch.device) -> bool:
    """A real card that Triton can compile for (flex attention): not a CPU, nor the tests' stand-in card, which reports capability (0, 0)
    and would compile the kernel for the processor, slowly and with a lot of memory."""
    return device.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(device) >= (7, 0)


def sliding_tile_mask(frames: int, height: int, width: int, window: tuple[int, int, int], device=None) -> torch.Tensor:
    """[N, N] bool over the (t, h, w) grid of token blocks in their flattened order: True within window (odd t, h, w extents)."""
    wt, wh, ww = window
    pos = torch.arange(max(frames, height, width), device=device)
    dist = (pos[:, None] - pos[None, :]).abs()
    near_t = (dist[:frames, :frames] <= wt // 2).flatten()
    near_h = (dist[:height, :height] <= wh // 2).flatten()
    near_w = (dist[:width, :width] <= ww // 2).flatten()
    near_hw = (near_h[:, None] & near_w[None, :]).reshape(height, height, width, width).transpose(1, 2).flatten()
    near = (near_t[:, None] & near_hw[None, :]).reshape(frames, frames, height * width, height * width)
    return near.transpose(1, 2).reshape(frames * height * width, frames * height * width)


def block_mask(q: torch.Tensor, k: torch.Tensor, sta: torch.Tensor, threshold: float) -> torch.Tensor:
    """[B, H, S, D] queries and keys -> [B, H, S/64, S/64] bool: the key blocks each query block attends to."""
    b, h, s, d = q.shape
    n = s // BLOCK
    qa = q.reshape(b, h, n, BLOCK, d).mean(-2)
    ka = k.reshape(b, h, n, BLOCK, d).mean(-2).transpose(-2, -1)
    attn = torch.softmax((qa @ ka) / math.sqrt(d), dim=-1)
    vals, inds = attn.sort(-1)
    mask = (vals.cumsum_(-1) >= 1 - threshold).int().gather(-1, inds.argsort(-1))
    return torch.logical_or(mask, sta)


def dense(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """[B, H, S, D] attention under the [B, H, S/64, S/64] block mask, a few query blocks at a time (exact)."""
    b, h, s, d = q.shape
    step = max(1, DENSE_ELEMENTS // max(1, b * h * BLOCK * s))
    out = torch.empty_like(q)
    for i in range(0, s // BLOCK, step):
        rows = mask[:, :, i:i + step]
        m = rows.repeat_interleave(BLOCK, dim=-2).repeat_interleave(BLOCK, dim=-1)
        out[:, :, i * BLOCK:(i + rows.shape[2]) * BLOCK] = F.scaled_dot_product_attention(q[:, :, i * BLOCK:(i + rows.shape[2]) * BLOCK], k, v, attn_mask=m)
    return out


def _compiled():
    with _lock:
        if _flex["fn"] is None and not _flex["failed"]:
            from torch.nn.attention.flex_attention import flex_attention

            # One graph for every token count (dynamic): each tile size and window length would compile again otherwise.
            _flex["fn"] = torch.compile(flex_attention, dynamic=True)
        return _flex["fn"]


def _flex_call(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    from torch.nn.attention.flex_attention import BlockMask

    nb = mask.sum(-1).to(torch.int32)
    idx = mask.to(torch.int8).argsort(dim=-1, descending=True, stable=True).to(torch.int32)
    bm = BlockMask.from_kv_blocks(torch.zeros_like(nb), idx, nb, idx, BLOCK_SIZE=BLOCK, mask_mod=None)
    return _compiled()(q, k, v, block_mask=bm, kernel_options={"BLOCK_M": BLOCK, "BLOCK_N": BLOCK})


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sta: torch.Tensor, threshold: float) -> torch.Tensor:
    """[B, H, S, D] -> [B, H, S, D] NABLA attention (S a multiple of 64, in the block order of sliding_tile_mask)."""
    mask = block_mask(q, k, sta, threshold)
    if triton_card(q.device) and not _flex["failed"]:
        try:
            if _compiled() is not None:
                return _flex_call(q, k, v, mask)
        except Exception as err:
            if is_out_of_memory(err):
                raise
            _flex["failed"] = True
            log.warning("flex attention is not available here (%s); Kandinsky VSR uses dense masked attention (slower)", err)
    return dense(q, k, v, mask)
