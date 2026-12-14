"""The MOSS-Image DiT in the single-file key layout of the Comfy-Org release (`layers.N.proj.qkv` fused, `proj.o`,
`proj.ffn_up_gate`, `proj.ffn_down`), so weights and LoRA names need no conversion.

One stream: the 128-channel latent cells (the FLUX.2 VAE's 2x2-packed latent, one token per cell) followed by the text
tokens, through 42 blocks of width 3072 (24 heads of 128, q/k RMSNorm, SwiGLU-like "situ" MLP of 8192) that all take one
shared AdaLN modulation of the time embedding. The Qwen3.5 states first go through a 2-block text refiner
(`text_embedder`, RoPE on the text positions). RoPE "bands": four axes (r, f, h, w) of head_dim / 8 frequencies each;
image cells sit at (0, text length, centred row, centred column), text token i at (0, i, 0, 0). Every item of a batch is
evaluated alone at its own text length, as the reference does (no padding reaches any attention).

Reference images (edit LoRAs; the base models never saw them, contract `ref-prefix-only-t0`): clean reference latents are
extra tokens modulated with the time embedding of t = 0, reference k at RoPE (k + 1, 0, centred row, centred column);
reference queries attend only to reference keys, text and target queries attend to every key. Reference features therefore
depend only on the references, so their per-block K/V are computed once (`reference_kv`) and reused at every step and
for both CFG sides.

Maths from OpenMOSS `pipeline_moss_image.py` (`MOSSImageTransformer`, Apache-2.0, SOURCE.md); every attention goes
through `components.attention.attention` and the block loop through `patches.run_blocks("moss", ...)` (seam SM17), so a
run with no backend or patch is the plain computation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from graft_core.components.attention import attention
from graft_core.patches import PatchContext, point, run_blocks

BLOCKS = "moss"  # run_blocks hook name: moss.block.<i>.post
PRE_BLOCKS = "moss.pre_blocks"
POINTS = (PRE_BLOCKS, "moss.block.<i>.post")
EPS = 1e-6


@dataclass(frozen=True)
class MossConfig:
    dim: int = 3072
    ffn: int = 8192
    heads: int = 24
    layers: int = 42
    text_dim: int = 4096  # Qwen3.5-9B hidden size
    text_blocks: int = 2
    freq_dim: int = 256
    latent_channels: int = 128
    rope_base: float = 10000.0

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + EPS)
        return y.to(x.dtype) * self.weight


def situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """MOSS's bounded gated activation: (4 tanh(g / 4) sigmoid(g)) * (25 tanh(h / 25))."""
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """`x` [B, L, H, D] by `rope` [1, L, D] = (sin of D / 2 phases, cos of them); rotate-half pairs (i, i + D / 2)."""
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def bands(head_dim: int, base: float, device: torch.device | str = "cpu") -> torch.Tensor:
    """The RoPE frequencies, built on the CPU in float32 as in training (the file's `rope.bands` holds the same)."""
    n = head_dim // 8
    return (1.0 / (base ** (torch.arange(n, dtype=torch.float32) / n))).to(device)


def rope_of(coords: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """[L, 4] float32 (r, f, h, w) coordinates -> [1, L, head_dim] (sin block, cos block)."""
    phase = coords.unsqueeze(-1) * freqs
    return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


def grid_coords(height: int, width: int, r: float, f: float, device) -> torch.Tensor:
    """[h * w, 4] coordinates of one latent grid in row-major order, rows and columns centred."""
    h, w = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    out = torch.stack((torch.full_like(h, 0), torch.full_like(h, 0), h, w), -1).flatten(0, 1).float()
    out[:, 0] = r
    out[:, 1] = f
    out[:, 2] -= (height - 1) / 2
    out[:, 3] -= (width - 1) / 2
    return out


def text_coords(length: int, device) -> torch.Tensor:
    out = torch.zeros(length, 4, device=device, dtype=torch.float32)
    out[:, 1] = torch.arange(length, device=device)
    return out


def _attend(q, k, v, rope, heads: int, kv=None, capture=None) -> torch.Tensor:
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    q = rotate(q.reshape(shape), rope)
    k = rotate(k.reshape(shape), rope)
    v = v.reshape(shape)
    if capture is not None:
        capture.append((k.contiguous(), v.contiguous()))
    if kv is not None:
        k = torch.cat((k, kv[0].to(k.dtype)), 1)
        v = torch.cat((v, kv[1].to(v.dtype)), 1)
    return attention(q.to(v.dtype), k.to(v.dtype), v, layout="bshd").flatten(2)


class TextBlock(nn.Module):
    def __init__(self, cfg: MossConfig):
        super().__init__()
        d, hd = cfg.dim, cfg.head_dim
        self.heads = cfg.heads
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.q_norm, self.k_norm = RMSNorm(hd), RMSNorm(hd)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ffn_gate, self.ffn_up = nn.Linear(d, cfg.ffn), nn.Linear(d, cfg.ffn)
        self.ffn_down = nn.Linear(cfg.ffn, d)

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj(_attend(q, k, v, rope, self.heads))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class TextEmbedder(nn.Module):
    def __init__(self, cfg: MossConfig):
        super().__init__()
        self.proj = nn.Linear(cfg.text_dim, cfg.dim)
        self.blocks = nn.ModuleList(TextBlock(cfg) for _ in range(cfg.text_blocks))

    def forward(self, x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, rope)
        return x


class Block(nn.Module):
    """One main block. `mod` [1, 6, D] = shift, scale, gate of attention, then of the MLP. `kv`: reference K/V appended
    to this block's keys; `capture`: a list this block appends its own (post-RoPE) K/V to (the reference pass)."""

    def __init__(self, cfg: MossConfig):
        super().__init__()
        d, hd = cfg.dim, cfg.head_dim
        self.heads = cfg.heads
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.q_norm, self.k_norm = RMSNorm(hd), RMSNorm(hd)
        self.proj = nn.ModuleDict({"qkv": nn.Linear(d, 3 * d, bias=False), "o": nn.Linear(d, d, bias=False),
                                   "ffn_up_gate": nn.Linear(d, 2 * cfg.ffn, bias=False), "ffn_down": nn.Linear(cfg.ffn, d, bias=False)})

    def forward(self, x: torch.Tensor, rope: torch.Tensor, mod: torch.Tensor, kv=None, capture=None) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.unbind(1)
        y = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
        q, k, v = self.proj["qkv"](y).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        x = x + self.proj["o"](_attend(q, k, v, rope, self.heads, kv, capture)) * gate_a[:, None]
        y = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y).chunk(2, -1)
        return x + self.proj["ffn_down"](situ(hidden, gate)) * gate_f[:, None]


class MossDiT(nn.Module):
    def __init__(self, cfg: MossConfig):
        super().__init__()
        if cfg.dim % cfg.heads or cfg.head_dim % 8 or cfg.freq_dim % 2:
            raise ValueError("MOSS needs width divisible by heads, head width divisible by 8 and an even time width")
        self.cfg = cfg
        d = cfg.dim
        self.video_embedder = nn.Linear(cfg.latent_channels, d)
        self.text_embedder = TextEmbedder(cfg)
        self.time_embedding = nn.Sequential(nn.Linear(cfg.freq_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.shared_block_modulation = nn.Linear(d, 6 * d)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.final_norm_video = RMSNorm(d)
        self.final_linear_video = nn.Linear(d, cfg.latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(d, 2 * d)
        self._freqs: dict[torch.device, torch.Tensor] = {}

    @property
    def dtype(self) -> torch.dtype:
        """The compute dtype the loader chose (norms are held in it; block linears may be quantised)."""
        return self.final_norm_video.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.final_norm_video.weight.device

    def freqs(self, device) -> torch.Tensor:
        device = torch.device(device)
        if device not in self._freqs:
            self._freqs[device] = bands(self.cfg.head_dim, self.cfg.rope_base, device)
        return self._freqs[device]

    def modulation(self, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Model times `[B]` (0..1000, 1000 = noise) -> block modulation [B, 6, D] and output-head modulation [B, 2, D]. The
        sinusoid is computed in float64 and fed in float32, as in training."""
        dtype = self.dtype
        half = self.cfg.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, device=times.device, dtype=torch.float64) / half)
        phase = times.double()[:, None] * freq
        emb = torch.cat((phase.cos(), phase.sin()), -1).float()
        time = self.time_embedding(emb.to(dtype)).float()
        mod = self.shared_block_modulation(time.to(dtype)).view(times.shape[0], 6, -1)
        head = self.video_head_modulation(time.to(dtype)).view(times.shape[0], 2, -1)
        return mod, head

    def reference_kv(self, refs: list[torch.Tensor], skip: frozenset[int] = frozenset()) -> list:
        """Per main block, the (K, V) of the reference tokens ([1, R, H, D] each; None for a skipped block): every reference
        `[C, h, w]` (clean, model space) at t = 0, attending only to the references (module docstring)."""
        dev, dtype = self.device, self.dtype
        tokens = torch.cat([r.flatten(1).transpose(0, 1) for r in refs]).to(dev, dtype)[None]
        coords = torch.cat([grid_coords(r.shape[-2], r.shape[-1], k + 1, 0.0, dev) for k, r in enumerate(refs)])
        rope = rope_of(coords, self.freqs(dev)).to(dtype)
        mod, _head = self.modulation(torch.zeros(1, device=dev))
        x = self.video_embedder(tokens.contiguous())
        out: list = []
        for i, layer in enumerate(self.layers):
            if i in skip:
                out.append(None)
                continue
            slot: list = []
            x = layer(x, rope, mod, capture=slot)
            out.append(slot[0])
        return out

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, contexts: list[torch.Tensor], *, skip: frozenset[int] = frozenset(),
                ref_kv: list | None = None, patch_ctx: PatchContext | None = None) -> torch.Tensor:
        """`x` [B, 128, h, w] noisy latents, `timestep` [B] model times (0..1000), `contexts` one [L_i, text_dim] Qwen3.5
        state sequence per item, `ref_kv` per item a `reference_kv` result or None. Returns the velocity [B, 128, h, w]."""
        batch, _c, height, width = x.shape
        if len(contexts) != batch:
            raise ValueError(f"{batch} latents but {len(contexts)} text contexts")
        dev, dtype = x.device, self.dtype
        times = torch.as_tensor(timestep, device=dev, dtype=torch.float32).reshape(-1).expand(batch)
        mod, head = self.modulation(times)
        freqs = self.freqs(dev)
        image_coords = None
        ctx = patch_ctx or PatchContext()
        outs = []
        for i in range(batch):
            context = contexts[i].to(dev, dtype)
            if context.ndim == 3:
                context = context[0]
            if context.shape[0] == 0:
                raise ValueError("MOSS needs at least one text token per item")
            n_text = context.shape[0]
            image_coords = grid_coords(height, width, 0.0, float(n_text), dev)
            rope = rope_of(torch.cat((image_coords, text_coords(n_text, dev))), freqs).to(dtype)
            video = self.video_embedder(x[i:i + 1].flatten(2).transpose(1, 2).to(dtype).contiguous())
            text = self.text_embedder(context[None], rope[:, height * width:])
            h = torch.cat((video, text), 1)
            kv = ref_kv[i] if ref_kv is not None else None
            m = mod[i:i + 1]
            ctx.extras.update(grid=(height, width), img_tokens=height * width, txt_tokens=n_text, item=i)
            h = point(PRE_BLOCKS, h, ctx)

            def call(block, hid, j, m=m, rope=rope, kv=kv):
                if j in skip:
                    return hid
                return block(hid, rope, m, kv=None if kv is None else kv[j])

            h = run_blocks(BLOCKS, h, ctx, self.layers, call)
            h = self.final_norm_video(h[:, : height * width])
            h = h * (1 + head[i:i + 1, 1, None]) + head[i:i + 1, 0, None]
            h = self.final_linear_video(h)
            outs.append(h.transpose(1, 2).reshape(1, -1, height, width))
        return torch.cat(outs)
