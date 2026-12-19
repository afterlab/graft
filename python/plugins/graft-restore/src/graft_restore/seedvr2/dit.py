"""The SeedVR2 NaDiT (3B and 7B), ported from ByteDance-Seed/SeedVR `models/dit_v2` and `models/dit` (Apache-2.0).

One sample per call (the nodes run clips one after another): the video latent is `[T, H, W, C]` channels-last, the text
embedding `[L, D]`. Window attention runs through Graft's attention call (SDPA by default, no flash-attn): windows of the
same size are batched together, the text tokens join every window and the text output is the mean over windows, as the
release does. RMSNorms compute in float32 (the release's apex FusedRMSNorm), rotary embeddings in float32.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_restore.seedvr2.config import NORM_EPS, PATCH, WINDOW, DiTConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, affine: bool, eps: float = NORM_EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(x.dtype)


class MM(nn.Module):
    """A video / text pair of modules (`vid`, `txt`), or one module both share (`all`)."""

    def __init__(self, make, shared: bool, txt: bool = True):
        super().__init__()
        if shared:
            self.all = make()
        else:
            self.vid = make()
            if txt:
                self.txt = make()

    def pick(self, branch: str) -> nn.Module | None:
        if hasattr(self, "all"):
            return self.all
        return getattr(self, branch, None)


class Ada(nn.Module):
    """AdaSingle: per-layer learned shift / scale / gate added to the timestep embedding's chunk."""

    def __init__(self, dim: int, layers: tuple[str, ...]):
        super().__init__()
        for name in layers:
            self.register_parameter(f"{name}_shift", nn.Parameter(torch.zeros(dim)))
            self.register_parameter(f"{name}_scale", nn.Parameter(torch.ones(dim)))
            self.register_parameter(f"{name}_gate", nn.Parameter(torch.zeros(dim)))

    def modulate(self, x: torch.Tensor, layer: str, chunk: torch.Tensor) -> torch.Tensor:
        """`chunk` is `[dim, 3]` (shift, scale, gate) of the embedding for this layer."""
        scale = chunk[:, 1] + getattr(self, f"{layer}_scale")
        shift = chunk[:, 0] + getattr(self, f"{layer}_shift")
        return x * scale.to(x.dtype) + shift.to(x.dtype)

    def gate(self, x: torch.Tensor, layer: str, chunk: torch.Tensor) -> torch.Tensor:
        return x * (chunk[:, 2] + getattr(self, f"{layer}_gate")).to(x.dtype)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int, swiglu: bool, bias: bool):
        super().__init__()
        self.swiglu = swiglu
        self.proj_in = nn.Linear(dim, hidden, bias=bias)
        if swiglu:
            self.proj_in_gate = nn.Linear(dim, hidden, bias=bias)
        self.proj_out = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.swiglu:
            return self.proj_out(F.silu(self.proj_in_gate(x)) * self.proj_in(x))
        return self.proj_out(F.gelu(self.proj_in(x), approximate="tanh"))


# ------------------------------------------------------------------------------------------------------------------ windows


def window_slices(t: int, h: int, w: int, shifted: bool, num: tuple[int, int, int] = WINDOW) -> list[tuple[int, int, int, int, int, int]]:
    """The release's `720pwin_by_size_bysize` / `720pswin_by_size_bysize` windows over a `t x h x w` patch grid: the window
    size is a 45 x 80 (720p) grid cut into `num` windows, scaled to this frame's area; at most 30 frames count for the
    temporal window. Shifted windows start half a window early. Returns (t0, t1, h0, h1, w0, w1) spans."""
    nt, nh, nw = num
    scale = math.sqrt((45 * 80) / (h * w))
    wh, ww = math.ceil(round(h * scale) / nh), math.ceil(round(w * scale) / nw)
    wt = math.ceil(min(t, 30) / nt)
    spans = []
    for n, s in ((t, wt), (h, wh), (w, ww)):
        if not shifted:
            spans.append([(i * s, min((i + 1) * s, n)) for i in range(math.ceil(n / s)) if min((i + 1) * s, n) > i * s])
            continue
        sh = 0.5 if s < n else 0
        count = math.ceil((n - sh) / s) + 1 if sh > 0 else 1
        spans.append([(max(int((i - sh) * s), 0), min(int((i - sh + 1) * s), n)) for i in range(count)
                      if min(int((i - sh + 1) * s), n) > max(int((i - sh) * s), 0)])
    return [(a0, a1, b0, b1, c0, c1) for (c0, c1) in spans[2] for (b0, b1) in spans[1] for (a0, a1) in spans[0]]


class WindowPlan:
    """Token indices of every window, grouped by window size, for one `t x h x w` grid."""

    def __init__(self, t: int, h: int, w: int, shifted: bool, device: torch.device):
        grid = torch.arange(t * h * w, device=device).view(t, h, w)
        groups: dict[tuple[int, int, int], list[torch.Tensor]] = {}
        for t0, t1, h0, h1, w0, w1 in window_slices(t, h, w, shifted):
            groups.setdefault((t1 - t0, h1 - h0, w1 - w0), []).append(grid[t0:t1, h0:h1, w0:w1].reshape(-1))
        self.groups = [(size, torch.stack(idx)) for size, idx in groups.items()]
        self.count = sum(idx.shape[0] for _, idx in self.groups)


# --------------------------------------------------------------------------------------------------------------------- rope


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x = x.unflatten(-1, (-1, 2))
    return torch.stack((-x[..., 1], x[..., 0]), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate the first `angles.shape[-1]` features of `x` (`[..., S, H, D]`, angles `[S, R]`, interleaved pairs) in float32."""
    r = angles.shape[-1]
    a = angles[:, None, :]
    head, tail = x[..., :r].float(), x[..., r:]
    out = head * a.cos() + _rotate_half(head) * a.sin()
    return torch.cat([out.to(x.dtype), tail], dim=-1)


@lru_cache(maxsize=8)
def _freqs(axis_dim: int, pixel: bool) -> torch.Tensor:
    if pixel:  # rotary-embedding-torch 0.5.3 freqs_for="pixel", max_freq=256
        return torch.linspace(1.0, 256 / 2, axis_dim // 2) * math.pi
    return 1.0 / (10000 ** (torch.arange(0, axis_dim, 2)[: axis_dim // 2].float() / axis_dim))


def _axis_angles(pos: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    return (pos[:, None].float() * freqs[None]).repeat_interleave(2, dim=-1)


def rope_video(size: tuple[int, int, int], cfg: DiTConfig, txt_len: int, device: torch.device) -> torch.Tensor:
    """Angles `[t*h*w, 3 * axis]` of one window's video tokens: positions (txt_len + t, h, w) with language frequencies (3B),
    or linspace(-1, 1) along each axis of the window with pixel frequencies (7B)."""
    pixel = not cfg.mm_rope
    freqs = _freqs(cfg.rope_axis_dim, pixel).to(device)
    axes = []
    for i, n in enumerate(size):
        if pixel:
            pos = torch.linspace(-1, 1, steps=n, device=device)
        else:
            pos = torch.arange(n, device=device) + (txt_len if i == 0 else 0)
        axes.append(_axis_angles(pos, freqs))
    t, h, w = size
    a = torch.cat([axes[0][:, None, None].expand(t, h, w, -1), axes[1][None, :, None].expand(t, h, w, -1),
                   axes[2][None, None, :].expand(t, h, w, -1)], dim=-1)
    return a.reshape(t * h * w, -1)


def rope_text(length: int, cfg: DiTConfig, device: torch.device) -> torch.Tensor:
    """Angles `[L, 3 * axis]` of the text tokens (position j on all three axes; 3B only)."""
    a = _axis_angles(torch.arange(length, device=device), _freqs(cfg.rope_axis_dim, False).to(device))
    return a.repeat(1, 3)


# ---------------------------------------------------------------------------------------------------------------- attention


class Attention(nn.Module):
    def __init__(self, cfg: DiTConfig, mm: bool):
        super().__init__()
        inner = cfg.heads * cfg.head_dim
        self.cfg = cfg
        self.heads, self.head_dim = cfg.heads, cfg.head_dim
        self.proj_qkv = MM(lambda: nn.Linear(cfg.dim, 3 * inner, bias=False), shared=not mm)
        self.proj_out = MM(lambda: nn.Linear(inner, cfg.dim, bias=True), shared=not mm)
        self.norm_q = MM(lambda: RMSNorm(cfg.head_dim, True), shared=not mm)
        self.norm_k = MM(lambda: RMSNorm(cfg.head_dim, True), shared=not mm)

    def _qkv(self, x: torch.Tensor, branch: str):
        q, k, v = self.proj_qkv.pick(branch)(x).unflatten(-1, (3, self.heads, self.head_dim)).unbind(-3)
        return self.norm_q.pick(branch)(q), self.norm_k.pick(branch)(k), v

    def forward(self, vid: torch.Tensor, txt: torch.Tensor, plan: WindowPlan, rope: dict) -> tuple[torch.Tensor, torch.Tensor]:
        from graft_core.toolkit.attention import attention

        vq, vk, vv = self._qkv(vid, "vid")
        tq, tk, tv = self._qkv(txt, "txt")
        if self.cfg.mm_rope:
            tq, tk = apply_rope(tq, rope["txt"]), apply_rope(tk, rope["txt"])
        lt = txt.shape[0]
        out_v = torch.empty_like(vq)
        out_t = torch.zeros(tq.shape, dtype=torch.float32, device=tq.device)
        for size, idx in plan.groups:
            n, wl = idx.shape
            angles = rope[size]
            q = torch.cat([apply_rope(vq[idx], angles), tq.expand(n, lt, -1, -1)], dim=1)
            k = torch.cat([apply_rope(vk[idx], angles), tk.expand(n, lt, -1, -1)], dim=1)
            v = torch.cat([vv[idx], tv.expand(n, lt, -1, -1)], dim=1)
            o = attention(q, k, v, layout="bshd")
            out_v[idx] = o[:, :wl]
            out_t += o[:, wl:].float().sum(0)
            del q, k, v, o
        out_t = (out_t / plan.count).to(tq.dtype)
        return self.proj_out.pick("vid")(out_v.flatten(-2)), self.proj_out.pick("txt")(out_t.flatten(-2))


class Block(nn.Module):
    def __init__(self, cfg: DiTConfig, index: int):
        super().__init__()
        mm = cfg.mm[index]
        self.shifted = index % 2 == 1
        self.vid_only = cfg.last_vid_only and index == cfg.num_layers - 1
        self.attn_norm = RMSNorm(cfg.dim, False)
        self.mlp_norm = RMSNorm(cfg.dim, False)
        self.attn = Attention(cfg, mm)
        txt = not (self.vid_only and mm)
        self.mlp = MM(lambda: MLP(cfg.dim, cfg.mlp_hidden, cfg.swiglu, cfg.mlp_bias), shared=not mm, txt=txt)
        self.ada = MM(lambda: Ada(cfg.dim, ("attn", "mlp")), shared=not mm, txt=txt)

    def forward(self, vid: torch.Tensor, txt: torch.Tensor, emb: torch.Tensor, plan: WindowPlan, rope: dict):
        attn_c, mlp_c = emb[:, 0], emb[:, 1]
        ada_v, ada_t = self.ada.pick("vid"), self.ada.pick("txt")
        va = ada_v.modulate(self.attn_norm(vid), "attn", attn_c)
        ta = self.attn_norm(txt)
        if not self.vid_only:
            ta = ada_t.modulate(ta, "attn", attn_c)
        va, ta = self.attn(va, ta, plan, rope)
        va = ada_v.gate(va, "attn", attn_c) + vid
        if not self.vid_only:
            ta = ada_t.gate(ta, "attn", attn_c)
        ta = ta + txt
        vm = self.mlp.pick("vid")(ada_v.modulate(self.mlp_norm(va), "mlp", mlp_c))
        vid = ada_v.gate(vm, "mlp", mlp_c) + va
        if self.vid_only:  # the release skips the text branch of the last 3B block (its text output is not used)
            return vid, ta
        tm = self.mlp.pick("txt")(ada_t.modulate(self.mlp_norm(ta), "mlp", mlp_c))
        return vid, ada_t.gate(tm, "mlp", mlp_c) + ta


class TimeEmbedding(nn.Module):
    def __init__(self, hidden: int, out: int):
        super().__init__()
        self.proj_in = nn.Linear(256, hidden)
        self.proj_hid = nn.Linear(hidden, hidden)
        self.proj_out = nn.Linear(hidden, out)

    def forward(self, t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        half = 128  # diffusers get_timestep_embedding(dim 256, flip_sin_to_cos=False, downscale_freq_shift=0): sin first
        freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        arg = t.float()[:, None] * freqs[None]
        emb = torch.cat([torch.sin(arg), torch.cos(arg)], dim=-1).to(dtype)
        return self.proj_out(F.silu(self.proj_hid(F.silu(self.proj_in(emb)))))


class _Proj(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.proj = nn.Linear(cin, cout)


class OutAda(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.out_shift = nn.Parameter(torch.zeros(dim))
        self.out_scale = nn.Parameter(torch.ones(dim))


class NaDiT(nn.Module):
    def __init__(self, cfg: DiTConfig, compute_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = compute_dtype
        t, h, w = PATCH
        self.vid_in = _Proj(cfg.in_channels * t * h * w, cfg.dim)
        self.txt_in = nn.Linear(cfg.txt_in_dim, cfg.dim)
        self.emb_in = TimeEmbedding(cfg.emb_hidden, 6 * cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.num_layers))
        if cfg.out_norm:
            self.vid_out_norm = RMSNorm(cfg.dim, True)
            self.vid_out_ada = OutAda(cfg.dim)
        self.vid_out = _Proj(cfg.dim, cfg.out_channels * t * h * w)

    def forward(self, vid: torch.Tensor, txt: torch.Tensor, timestep: float) -> torch.Tensor:
        """`vid` `[T, H, W, C_in]` (noise, condition latent and mask, channels-last), `txt` `[L, txt_in_dim]`; returns the
        prediction `[T, H, W, C_out]`."""
        from graft_core.toolkit.sampling import run_blocks

        cfg, dtype = self.cfg, self.compute_dtype
        T, H, W, C = vid.shape
        if H % 2 or W % 2:
            raise ValueError(f"latent {H}x{W} is not a multiple of the 2x2 patch")
        h2, w2 = H // 2, W // 2
        x = vid.to(dtype).reshape(T, h2, 2, w2, 2, C).permute(0, 1, 3, 2, 4, 5).reshape(T * h2 * w2, 4 * C)
        x = self.vid_in.proj(x)
        tx = self.txt_in(txt.to(dtype))
        emb = self.emb_in(torch.tensor([timestep], device=x.device), x.dtype)[0]
        emb = emb.view(cfg.dim, 2, 3)  # "(d l g)": per layer (attn, mlp) the shift / scale / gate chunk
        device = x.device
        plans = {s: WindowPlan(T, h2, w2, s, device) for s in (False, True)}
        ropes = {}
        for s, plan in plans.items():
            r: dict = {size: rope_video(size, cfg, txt.shape[0], device) for size, _ in plan.groups}
            if cfg.mm_rope:
                r["txt"] = rope_text(txt.shape[0], cfg, device)
            ropes[s] = r

        def call(block: Block, hidden, _i):
            return block(hidden[0], hidden[1], emb, plans[block.shifted], ropes[block.shifted])

        x, _ = run_blocks("seedvr2", (x, tx), None, self.blocks, call)
        if cfg.out_norm:
            # the release's output modulation reads the blocks' cached "attn" chunk of the embedding (same cache key)
            c = emb[:, 0]
            x = self.vid_out_norm(x)
            x = x * (c[:, 1] + self.vid_out_ada.out_scale).to(x.dtype) + (c[:, 0] + self.vid_out_ada.out_shift).to(x.dtype)
        x = self.vid_out.proj(x)
        co = cfg.out_channels
        return x.reshape(T, h2, w2, 2, 2, co).permute(0, 1, 3, 2, 4, 5).reshape(T, H, W, co)
