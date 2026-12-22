"""Flash's 2-D neighbourhood attention: every token attends to a window x window square of tokens around it, the square
shifted inwards at the borders so that it always holds window x window keys (NATTEN's `na2d` rule, dilation 1, which the
release runs).

On a CUDA card the square is a block mask for PyTorch's compiled flex attention, the tokens reordered into 8 x 16 tiles so
that a block of 128 queries needs few key blocks. Elsewhere, and where flex attention does not compile, the release's own
fallback runs: 16 x 16 query blocks against the union of their squares with a boolean mask through Graft's attention call.
Both give the same result up to rounding.
"""

from __future__ import annotations

import logging
import threading

import torch
from graft import is_out_of_memory

from graft_core.toolkit.attention import attention

log = logging.getLogger("graft.restore.kandinsky_sr")
_BLOCK = 16
_TILE = (8, 16)
_lock = threading.Lock()
_flex = {"fn": None, "failed": False}


def triton_card(device: torch.device) -> bool:
    """A real card that Triton can compile for (flex attention): not a CPU, nor the tests' stand-in card, which reports capability (0, 0)
    and would compile the kernel for the processor, slowly and with a lot of memory."""
    return device.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(device) >= (7, 0)


def starts(n: int, window: int, device=None) -> torch.Tensor:
    """For each of `n` positions the first one of its window (clamped so the window stays inside)."""
    return (torch.arange(n, device=device) - window // 2).clamp(0, n - window)


def blocked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int) -> torch.Tensor:
    """`[B, h, w, heads, d]` in and out; exact, memory bounded by 16 x 16 query blocks (the release's `neighborhood_sdpa`)."""
    b, h, w, heads, d = q.shape
    out = torch.empty_like(q)

    def span(i: int, n: int):
        end = min(i + _BLOCK, n)
        first = starts(n, window, q.device)[i:end]
        left = max(0, min(i - window // 2, n - window))
        right = max(window, min(end + window // 2, n))
        delta = torch.arange(left, right, device=q.device)[None, :] - first[:, None]
        return slice(i, end), slice(left, right), (delta >= 0) & (delta < window)

    def flat(t: torch.Tensor) -> torch.Tensor:
        return t.flatten(1, 2).transpose(1, 2)

    for i in range(0, h, _BLOCK):
        rows, key_rows, row_mask = span(i, h)
        for j in range(0, w, _BLOCK):
            cols, key_cols, col_mask = span(j, w)
            mask = (row_mask[:, None, :, None] & col_mask[None, :, None, :]).reshape(row_mask.size(0) * col_mask.size(0), -1)
            y = attention(flat(q[:, rows, cols]), flat(k[:, key_rows, key_cols]), flat(v[:, key_rows, key_cols]), mask=mask, exact=True)
            out[:, rows, cols] = y.transpose(1, 2).reshape(b, row_mask.size(0), col_mask.size(0), heads, d)
    return out


def tile_order(h: int, w: int, device=None) -> torch.Tensor:
    """Token indices (row-major) in the order of 8 x 16 tiles, row by row inside a tile."""
    i = torch.arange(h, device=device)[:, None].expand(h, w)
    j = torch.arange(w, device=device)[None, :].expand(h, w)
    th, tw = _TILE
    tiles_w = -(-w // tw)
    key = ((i // th) * tiles_w + j // tw) * (th * tw) + (i % th) * tw + j % tw
    return key.flatten().argsort()


class Plan:
    """The block mask of one token grid, made once and used by every block of a forward."""

    def __init__(self, h: int, w: int, window: int, device: torch.device, group: int):
        from torch.nn.attention.flex_attention import create_block_mask

        self.h, self.w, self.window, self.group = h, w, window, group
        self.order = tile_order(h, w, device)
        rows, cols = self.order // w, self.order % w
        first_r, first_c = starts(h, window, device)[rows], starts(w, window, device)[cols]

        def mask_mod(b, head, q_idx, kv_idx):
            dr = rows[kv_idx] - first_r[q_idx]
            dc = cols[kv_idx] - first_c[q_idx]
            return (dr >= 0) & (dr < window) & (dc >= 0) & (dc < window)

        n = h * w
        self.mask = create_block_mask(mask_mod, None, None, n, n, device=device, _compile=True)

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        b, h, w, heads, d = q.shape
        fn = _flex["fn"]

        def tokens(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(b, h * w, heads, d)[:, self.order].transpose(1, 2)

        q, k, v = tokens(q), tokens(k), tokens(v)
        out = torch.empty(b, h * w, heads, d, dtype=q.dtype, device=q.device)
        for i in range(0, heads, self.group):
            part = slice(i, i + self.group)
            out[:, self.order, part] = fn(q[:, part], k[:, part], v[:, part], block_mask=self.mask).transpose(1, 2)
        return out.reshape(b, h, w, heads, d)


def _compiled():
    with _lock:
        if _flex["fn"] is None and not _flex["failed"]:
            from torch.nn.attention.flex_attention import flex_attention

            # One graph for every picture size (dynamic), called with a fixed number of heads (`Plan.group`): Flash's blocks have
            # nine head counts and each new static shape would compile again, up to the recompile limit, after which PyTorch
            # runs flex attention eagerly with the whole score matrix in memory.
            _flex["fn"] = torch.compile(flex_attention, dynamic=True)
        return _flex["fn"]


def plan(h: int, w: int, window: int, device: torch.device, group: int = 1) -> Plan | None:
    """A flex-attention plan for a CUDA grid that takes `group` heads per call (a divisor of every block's heads), or None where
    the blocked fallback runs."""
    if not triton_card(device) or _flex["failed"]:
        return None
    try:
        _compiled()
        return Plan(h, w, window, device, group)
    except Exception as err:  # no Triton, an unsupported card: the exact fallback
        _flex["failed"] = True
        log.warning("flex attention is not available here (%s); Kandinsky ImageSR Flash uses blocked attention", err)
        return None


def neighborhood(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, how: Plan | None = None) -> torch.Tensor:
    """`[B, h, w, heads, d]` -> the same; `how` from `plan` for the same grid (None: blocked)."""
    if how is not None:
        try:
            return how(q, k, v)
        except Exception as err:
            if is_out_of_memory(err):
                raise
            _flex["failed"] = True
            log.warning("flex attention failed (%s); Kandinsky ImageSR Flash uses blocked attention", err)
    return blocked(q, k, v, window)
