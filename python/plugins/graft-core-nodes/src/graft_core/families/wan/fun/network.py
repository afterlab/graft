"""The Wan Fun networks (aigc-apps/VideoX-Fun `videox_fun/models/wan_transformer3d.py` and `wan_camera_adapter.py`,
Apache-2.0): the Wan DiT of `families/wan/network.py` with the Fun inputs.

Input channels, in order: the noisy latent (C = 16 on the Wan 2.1 VAE: A14B; 48 on the Wan 2.2 VAE: 5B), the control
latent (Fun Control: C channels; none for Control-Camera), the 4-channel frame mask and the masked-video latent (the
start picture, gray frames after it; zeros without one): A14B Control 16+16+4+16 = 52, 5B Control 48+48+4+48 = 148,
A14B Control-Camera 16+4+16 = 36, 5B Control-Camera 48+4+48 = 100.

`ref_conv` (Fun Control): the reference picture's latent through a 2x2 conv, prepended to the video tokens as one more
token frame (RoPE frame 0, the clip on frames 1..; a zero latent when no picture is given, as upstream).
`control_adapter` (Control-Camera): Plücker rays `[B, 24, T, H, W]` (6 per pixel x the 4 pixel frames folded into
each latent frame) pixel-unshuffled by 8 (5B: 16), a 2x2 conv and one residual block, added to the patch embedding.

The network reads its conditioning from the entries' extras (`KEY`, set by Wan Fun control), so the shared Wan
adapter calls it unchanged: `concat_channels` is 0 and the 5B networks take the model time per token as TI2V does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.families.wan import config as C
from graft_core.families.wan.network import BLOCKS, POST, PRE, WanConfig, WanModel, _dtype_for, _lin, _lin32, sinusoidal, unpatchify
from graft_core.patches import PatchContext, point, run_blocks

KEY = "wan_fun"  # entry extras: {"control", "mask", "masked", "ref", "camera"} (tensors or None, batch 1; camera = trajectory rows)
MASK = 4  # frame-mask channels
CAMERA = 24  # Plücker channels per pixel (6) x pixel frames per latent frame (4)


@dataclass(frozen=True)
class FunConfig(WanConfig):
    ref_dim: int | None = None  # ref_conv input channels (Fun Control)
    camera_dim: int | None = None  # control_adapter input channels per pixel (Control-Camera: 24)
    camera_down: int = 8  # its pixel-unshuffle factor (A14B 8, 5B 16)
    camera_blocks: int = 1

    @property
    def control_channels(self) -> int:
        return self.in_dim - 2 * self.out_dim - MASK

    @property
    def model_type(self) -> str:
        return "ti2v" if self.out_dim == 48 else "fun"

    @property
    def concat_channels(self) -> int:
        return 0  # the network concatenates its own conditioning (forward)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(F.relu(self.conv1(x))) + x


class CameraAdapter(nn.Module):
    """VideoX-Fun's SimpleAdapter: per frame, pixel unshuffle, a strided conv to the token grid, residual blocks."""

    def __init__(self, in_dim: int, out_dim: int, patch: tuple[int, int], down: int, blocks: int):
        super().__init__()
        self.down = down
        self.conv = nn.Conv2d(in_dim * down * down, out_dim, kernel_size=patch, stride=patch)
        self.residual_blocks = nn.Sequential(*[ResidualBlock(out_dim) for _ in range(blocks)])

    def forward(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        b, c, f, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)
        x = F.pixel_unshuffle(x, self.down)
        wd = self.conv.weight.dtype if self.conv.weight.dtype in (torch.float16, torch.bfloat16, torch.float32) else dtype
        out = self.residual_blocks(self.conv(x.to(wd)))
        return out.reshape(b, f, *out.shape[1:]).permute(0, 2, 1, 3, 4)


def _batched(entries: list[Any], nb: int, given: dict | None) -> dict[str, torch.Tensor | None]:
    """The entries' Fun conditioning stacked to the call's rows (`nb` = rows per entry x entries); an entry without it
    takes the first entry's (both CFG sides carry the same pictures upstream)."""
    if given is not None:
        return dict(given)
    per = [(e.extras or {}).get(KEY) for e in entries]
    first = next((p for p in per if p is not None), None)
    if first is None:
        return {}
    b = nb // max(1, len(entries))
    out: dict[str, torch.Tensor | None] = {}
    for name in ("control", "mask", "masked", "ref", "camera"):
        rows = []
        for p in per:
            v = (p if p is not None else first).get(name)
            if v is None:
                rows = None
                break
            v = torch.as_tensor(v)
            rows.append(v.expand(b, *v.shape[1:]) if v.shape[0] == 1 else v)
        out[name] = None if rows is None else torch.cat(rows)
    return out


def _fit(v: torch.Tensor | None, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """`v` on the call's device in float32 at `shape` (zeros when absent; replicate-padded where the adapter padded an
    odd latent side)."""
    if v is None:
        return torch.zeros(shape, device=device)
    v = v.to(device, torch.float32)
    if v.shape[0] != shape[0]:
        v = v.expand(shape[0], *v.shape[1:])
    pad_h, pad_w = shape[-2] - v.shape[-2], shape[-1] - v.shape[-1]
    if pad_h or pad_w:
        v = F.pad(v, (0, pad_w, 0, pad_h) + (0, 0) * (v.ndim - 4), mode="replicate")
    return v


class FunWanModel(WanModel):
    """`forward(x, t, context, clip=None)` as WanModel, `x` the noisy latent only; the Fun conditioning comes from the
    patch context's entries (or `fun=` directly: `control` `[B, Cc, T, h, w]`, `mask` `[B, 4, T, h, w]`, `masked`
    `[B, C, T, h, w]`, `ref` `[B, C, h, w]`, `camera` the trajectory rows `[B, F, 18]`, `camera.py`)."""

    reads = (KEY,)

    def __init__(self, cfg: FunConfig = FunConfig()):
        super().__init__(cfg)
        k = tuple(cfg.patch[1:])
        if cfg.ref_dim:
            self.ref_conv = nn.Conv2d(cfg.ref_dim, cfg.dim, kernel_size=k, stride=k)
        if cfg.camera_dim:
            self.control_adapter = CameraAdapter(cfg.camera_dim, cfg.dim, k, cfg.camera_down, cfg.camera_blocks)

    def camera_features(self, rows: torch.Tensor, frames: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """The camera adapter's output `[1, dim, T, h / 2, w / 2]` for a trajectory (rows `[F, 18]`), one latent frame at a
        time (the adapter works per frame; the Plücker rays are at pixel size: the latent side x the unshuffle factor)."""
        from graft_core.families.wan.fun.camera import latent_frame

        down = self.config.camera_down
        out = [self.control_adapter(latent_frame(rows, k, w * down, h * down, device)[None, :, None], dtype).float() for k in range(frames)]
        return torch.cat(out, dim=2)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, clip: torch.Tensor | None = None, *,
                patch_ctx: PatchContext | None = None, fun: dict | None = None, **_unused: Any) -> torch.Tensor:
        cfg, dt = self.config, self.compute_dtype
        nb, c, frames, h, w = x.shape
        dev = x.device
        cond = _batched(patch_ctx.entries if patch_ctx is not None else [], nb, fun)
        parts = [x.float()]
        if cfg.control_channels:
            parts.append(_fit(cond.get("control"), (nb, cfg.control_channels, frames, h, w), dev))
        parts.append(_fit(cond.get("mask"), (nb, MASK, frames, h, w), dev))
        parts.append(_fit(cond.get("masked"), (nb, cfg.out_dim, frames, h, w), dev))
        y = torch.cat(parts, dim=1)
        pe = self.patch_embedding
        tokens = pe(y.to(_dtype_for(pe, dt))).float()  # [B, dim, f, gh, gw]
        if hasattr(self, "control_adapter") and cond.get("camera") is not None:
            tokens = tokens + self.camera_features(cond["camera"][0], frames, h, w, dev, dt)
        grid = tuple(int(n) for n in tokens.shape[2:])
        seq = math.prod(grid)
        tokens = tokens.flatten(2).transpose(1, 2)  # [B, N, dim]
        ref_len = 0
        if hasattr(self, "ref_conv"):
            ref = _fit(cond.get("ref"), (nb, cfg.ref_dim, h, w), dev)
            rc = self.ref_conv
            wd = rc.weight.dtype if rc.weight.dtype in (torch.float16, torch.bfloat16, torch.float32) else dt
            r = rc(ref.to(wd)).float().flatten(2).transpose(1, 2)  # [B, gh gw, dim]
            ref_len = r.shape[1]
            tokens = torch.cat([r, tokens], dim=1)
        rope_grid = (grid[0] + (1 if ref_len else 0), grid[1], grid[2])
        freqs = self.freqs(rope_grid, tokens.device)

        t = torch.as_tensor(t, device=tokens.device).float()
        per_token = t.ndim == 2
        if per_token and ref_len:  # the reference tokens take the last token's time (upstream pads with it)
            t = torch.cat([t[:, -1:].expand(t.shape[0], ref_len), t], dim=1)
        total = seq + ref_len
        emb = sinusoidal(cfg.freq_dim, t.reshape(-1) if per_token else t.reshape(-1).expand(nb) if t.numel() == 1 else t.reshape(nb))
        e = _lin32(self.time_embedding[2], F.silu(_lin32(self.time_embedding[0], emb, dt)), dt)
        e0 = _lin32(self.time_projection[1], F.silu(e), dt)
        if per_token:
            e, e0 = e.reshape(nb, total, -1), e0.reshape(nb, total, 6, cfg.dim)
        else:
            e0 = e0.unflatten(1, (6, cfg.dim))

        if context.shape[1] < C.TEXT_LEN:
            context = F.pad(context, (0, 0, 0, C.TEXT_LEN - context.shape[1]))
        ctx = _lin(self.text_embedding[2], self.text_embedding[1](_lin(self.text_embedding[0], context, dt)).to(dt), dt).to(dt)

        pctx = patch_ctx or PatchContext()
        pctx.extras.update(e0=e0, context=ctx, context_img_len=0, freqs=freqs, grid=rope_grid, seq_len=total, ref_tokens=ref_len)
        tokens = point(PRE, tokens, pctx)

        def run(block, hidden: torch.Tensor, _i: int) -> torch.Tensor:
            return block(hidden, e0, ctx, 0, freqs, dt)

        tokens = run_blocks(BLOCKS, tokens, pctx, self.blocks, run)
        tokens = point(POST, tokens, pctx)
        if ref_len:
            tokens = tokens[:, ref_len:]
            e = e[:, ref_len:] if per_token else e
        out = self.head(tokens, e, dt)
        return unpatchify(out, grid, cfg.patch, cfg.out_dim)
