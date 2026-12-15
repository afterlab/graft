"""The SCAIL-2 network (zai-org/SCAIL-2 `wan/modules/model_scail2.py`, Apache-2.0) on the Wan DiT of
`families/wan/network.py`.

Three token groups share the blocks: the reference picture (one latent frame) and the noisy clip through
`patch_embedding` (16 latent channels + 4 mask channels: ones for the reference, zeros for the clip), plus
`patch_embedding_mask` of the colour-coded reference mask (28 channels: 7 colours x 4 pixel frames per latent frame;
zeros on the clip's frames); then the pose video's latent at half the size through `patch_embedding_pose` (+ 4 ones),
plus `patch_embedding_mask` of the driving mask. RoPE positions per group (`replace`: replacement mode):

    reference  frame 0,                         rows +120 when replacing
    clip       frames 1.. (0.. when replacing)
    pose       frames as the clip,              columns +120, the full-size grid's cos / sin averaged over 2 x 2

The head reads the clip's tokens. CLIP vision tokens of the reference picture go through `img_emb` as in Wan 2.1 I2V.
The conditioning comes from the entries' extras (`KEY`, set by SCAIL-2 animate), so the shared Wan adapter calls the
network unchanged (`concat_channels` 0; CLIP features from `wan_clip`).

Optional (SCAIL-2 `generate`): `extra`, more reference pictures (one latent frame each, ones in the mask channels, plus
`patch_embedding_mask` of their colour-coded masks) before the reference, at RoPE frames 0..k-1 (rows +120 when
replacing), the reference then at frame k and the clip and pose k frames later; `history`, the clean latent of the
previous segment's last frames, written over the clip's first latent frames with ones in their mask channels (the
sampler keeps those frames on the history through the latent's noise mask).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.families.wan import config as C
from graft_core.families.wan.network import BLOCKS, POST, PRE, WanConfig, WanModel, _dtype_for, _lin, sinusoidal, unpatchify
from graft_core.patches import PatchContext, point, run_blocks

KEY = "wan_scail"  # entry extras: {"ref" [1,16,1,h,w], "ref_mask" [1,28,1,h,w], "pose" [1,16,T,h/2,w/2], "pose_mask" [1,28,T,h/2,w/2], "replace" bool,
#                    optional "extra" [1,16,k,h,w] + "extra_mask" [1,28,k,h,w], "history" [1,16,n,h,w]}
TENSORS = ("ref", "ref_mask", "pose", "pose_mask", "extra", "extra_mask", "history")
MASK = 4  # the 4 frame-mask channels appended to every latent (ones: given, zeros: to generate)
SHIFT = 120  # RoPE offset that moves the reference (replacement) or the pose tokens off the clip's rows / columns
THETA = 10000.0


@dataclass(frozen=True)
class ScailConfig(WanConfig):
    mask_dim: int = 28

    @property
    def concat_channels(self) -> int:
        return 0  # the network appends its own mask channels (forward)


def _angles(head_dim: int, grid: tuple[int, int, int], start: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    """RoPE angles `[f, h, w, head_dim / 2]` (float64) for positions start..start+n along each axis (the Wan split of
    the head dim into time / height / width parts)."""
    f, h, w = grid
    parts = (head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6), 2 * (head_dim // 6))
    out = []
    for size, n, s, view in zip(parts, grid, start, ((f, 1, 1), (1, h, 1), (1, 1, w))):
        inv = 1.0 / torch.pow(THETA, torch.arange(0, size, 2, device=device, dtype=torch.float64) / size)
        a = torch.outer(torch.arange(s, s + n, device=device, dtype=torch.float64), inv)
        out.append(a.view(*view, -1).expand(f, h, w, -1))
    return torch.cat(out, dim=-1)


def rope(head_dim: int, frames: int, rows: int, cols: int, replace: bool, device: torch.device, extra: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin `[N, head_dim / 2]` over [extra references | reference | clip | pose] tokens (the module docstring's
    offsets; `extra` reference frames)."""
    t0 = (0 if replace else 1) + extra
    row0 = SHIFT if replace else 0
    groups = [_angles(head_dim, (extra, rows, cols), (0, row0, 0), device)] if extra else []
    groups += [_angles(head_dim, (1, rows, cols), (extra, row0, 0), device), _angles(head_dim, (frames, rows, cols), (t0, 0, 0), device)]
    pose = _angles(head_dim, (frames, rows, cols), (t0, 0, SHIFT), device)
    cos, sin = [], []
    for a in groups:
        a = a.reshape(-1, a.shape[-1])
        cos.append(a.cos())
        sin.append(a.sin())
    for fn, acc in ((torch.cos, cos), (torch.sin, sin)):  # the pose grid is half size: average the full grid's values 2 x 2
        v = F.avg_pool2d(fn(pose).permute(0, 3, 1, 2), kernel_size=2, stride=2).permute(0, 2, 3, 1)
        acc.append(v.reshape(-1, v.shape[-1]))
    return torch.cat(cos).float(), torch.cat(sin).float()


def _batched(entries: list[Any], nb: int, given: dict | None) -> dict[str, Any]:
    if given is not None:
        return dict(given)
    per = [(e.extras or {}).get(KEY) for e in entries]
    first = next((p for p in per if p is not None), None)
    if first is None:
        return {}
    b = nb // max(1, len(entries))
    out: dict[str, Any] = {"replace": bool(first.get("replace", False))}
    for name in TENSORS:
        if first.get(name) is None:
            continue
        rows = []
        for p in per:
            v = torch.as_tensor((p if p is not None else first)[name])
            rows.append(v.expand(b, *v.shape[1:]) if v.shape[0] == 1 else v)
        out[name] = torch.cat(rows)
    return out


class ScailModel(WanModel):
    """`forward(x, t, context, clip)`: `x` the noisy clip latent `[B, 16, T, h, w]` (h, w multiples of 4), the SCAIL-2
    conditioning from the patch context's entries (or `scail=` directly, batched: `ref` `[B, 16, 1, h, w]`, `ref_mask`
    `[B, 28, 1, h, w]`, `pose` `[B, 16, T, h/2, w/2]`, `pose_mask` `[B, 28, T, h/2, w/2]`, `replace`)."""

    def __init__(self, cfg: ScailConfig = ScailConfig()):
        super().__init__(cfg)
        self.patch_embedding_pose = nn.Conv3d(cfg.in_dim, cfg.dim, kernel_size=cfg.patch, stride=cfg.patch)
        self.patch_embedding_mask = nn.Conv3d(cfg.mask_dim, cfg.dim, kernel_size=cfg.patch, stride=cfg.patch)
        self._scail_rope: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def _scail_freqs(self, frames: int, rows: int, cols: int, replace: bool, device: torch.device, extra: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        key = (frames, rows, cols, replace, extra, str(device))
        hit = self._scail_rope.get(key)
        if hit is None:
            if len(self._scail_rope) > 4:
                self._scail_rope.clear()
            hit = self._scail_rope[key] = rope(self.config.dim // self.config.num_heads, frames, rows, cols, replace, device, extra)
        return hit

    def _embed(self, conv: nn.Conv3d, x: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        return conv(x.to(_dtype_for(conv, dt))).float()

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, clip: torch.Tensor | None = None, *,
                patch_ctx: PatchContext | None = None, scail: dict | None = None, **_unused: Any) -> torch.Tensor:
        cfg, dt = self.config, self.compute_dtype
        nb, _c, frames, h, w = x.shape
        dev = x.device
        cond = _batched(patch_ctx.entries if patch_ctx is not None else [], nb, scail)
        if not cond:
            raise ValueError("SCAIL-2 needs its reference and pose conditioning (SCAIL-2 animate on both prompts)")
        if h % 4 or w % 4:
            raise ValueError(f"SCAIL-2 needs latent sides that are multiples of 4 (pixel sides of 32), got {h}x{w}")
        replace = bool(cond.get("replace", False))

        def ones(v: torch.Tensor) -> torch.Tensor:
            v = v.to(dev, torch.float32)
            return torch.cat([v, torch.ones(v.shape[0], MASK, *v.shape[2:], device=dev)], dim=1)

        clip_in = torch.cat([x.float(), torch.zeros(nb, MASK, frames, h, w, device=dev)], dim=1)
        if cond.get("history") is not None:  # clean history frames, ones in their mask channels (SCAIL-2 apply_clean_history)
            hist = cond["history"].to(dev, torch.float32)
            n = min(int(hist.shape[2]), frames)
            clip_in[:, :_c, :n] = hist[:, :, :n]
            clip_in[:, _c:, :n] = 1.0
        video = torch.cat([ones(cond["ref"]), clip_in], dim=2)  # [B, 20, 1 + T, h, w]
        ref_mask = cond["ref_mask"].to(dev, torch.float32)
        masks = torch.cat([ref_mask, torch.zeros(nb, ref_mask.shape[1], frames, h, w, device=dev)], dim=2)
        tok = self._embed(self.patch_embedding, video, dt) + self._embed(self.patch_embedding_mask, masks, dt)
        pose = self._embed(self.patch_embedding_pose, ones(cond["pose"]), dt) + \
            self._embed(self.patch_embedding_mask, cond["pose_mask"].to(dev, torch.float32), dt)
        rows, cols = int(tok.shape[3]), int(tok.shape[4])
        if tuple(pose.shape[2:]) != (frames, rows // 2, cols // 2):
            raise ValueError(f"the pose latent gives a {tuple(pose.shape[2:])} token grid, the clip needs {(frames, rows // 2, cols // 2)}")
        groups = [tok.flatten(2).transpose(1, 2), pose.flatten(2).transpose(1, 2)]
        extra = 0
        if cond.get("extra") is not None:
            if cond.get("extra_mask") is None:
                raise ValueError("SCAIL-2 extra references need their masks")
            ex = self._embed(self.patch_embedding, ones(cond["extra"]), dt) + \
                self._embed(self.patch_embedding_mask, cond["extra_mask"].to(dev, torch.float32), dt)
            extra = int(ex.shape[2])
            groups.insert(0, ex.flatten(2).transpose(1, 2))
        ref_len, clip_len = (1 + extra) * rows * cols, frames * rows * cols  # ref_len: every token before the clip's
        tokens = torch.cat(groups, dim=1)  # [B, N, dim]
        freqs = self._scail_freqs(frames, rows, cols, replace, tokens.device, extra)

        t = torch.as_tensor(t, device=tokens.device).float()
        emb = sinusoidal(cfg.freq_dim, t.reshape(-1)[:1].expand(nb) if t.numel() == 1 else t.reshape(nb))
        e = _lin(self.time_embedding[2], F.silu(_lin(self.time_embedding[0], emb.to(dt), dt).float()).to(dt), dt).float()
        e0 = _lin(self.time_projection[1], F.silu(e).to(dt), dt).float().unflatten(1, (6, cfg.dim))

        if context.shape[1] < C.TEXT_LEN:
            context = F.pad(context, (0, 0, 0, C.TEXT_LEN - context.shape[1]))
        ctx = _lin(self.text_embedding[2], self.text_embedding[1](_lin(self.text_embedding[0], context, dt)).to(dt), dt)
        img_len = 0
        if clip is not None and hasattr(self, "img_emb"):
            img = self.img_emb(clip, dt).to(ctx.dtype)
            img = img.expand(nb, -1, -1) if img.shape[0] == 1 and nb != 1 else img
            img_len = img.shape[1]
            ctx = torch.cat([img, ctx], dim=1)
        ctx = ctx.to(dt)

        pctx = patch_ctx or PatchContext()
        pctx.extras.update(e0=e0, context=ctx, context_img_len=img_len, freqs=freqs, grid=(frames, rows, cols), seq_len=tokens.shape[1],
                           ref_tokens=ref_len, pose_tokens=tokens.shape[1] - ref_len - clip_len)
        tokens = point(PRE, tokens, pctx)

        def run(block, hidden: torch.Tensor, _i: int) -> torch.Tensor:
            return block(hidden, e0, ctx, img_len, freqs, dt)

        tokens = run_blocks(BLOCKS, tokens, pctx, self.blocks, run)
        tokens = point(POST, tokens, pctx)
        out = self.head(tokens[:, ref_len:ref_len + clip_len], e, dt)
        return unpatchify(out, (frames, rows, cols), cfg.patch, cfg.out_dim)

