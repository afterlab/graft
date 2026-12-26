"""The MiniMax DiT shared by MiniMax H3 (video with sound) and H3-Image: one stack of blocks over one packed sequence.

Ported from diffusers `transformer_minimax_h3_image.py` / `transformer_minimax_h3.py` (Apache-2.0, Copyright The MiniMax and
HuggingFace Teams; families/h3/configs/minimax_h3/SOURCE.md), with the published single files' own module names (the names
their LoRAs use): `video_patch_proj`, `condition_proj`, `token_refiner.blocks.N`, `blocks.N.attn.qkv_proj` (fused
`[q; k; v]`), `blocks.N.mlp.fc1` (fused `[gate; value]`), `blocks.N.adaln_proj.linear`, `final_layer.{norm,adaln_proj,video_out}`.

- The sequence is `[text | image rows]`: the text (Qwen3-VL states, `condition_proj` then a 2-block refiner without
  modulation or RoPE) first, then the patchified latent rows (references first, the generated rows last). Attention is
  full self-attention over the whole sequence (no mask, no cross-attention).
- Every row carries a modality tag (0 image / video, 1 text, 2 audio) and the index of its timestep in the call's list of
  distinct timesteps (`t = 1 - sigma`, 1 = clean): the block modulation of a row is table row `timestep_index * 3 + tag`
  (`adaln.py`, full or pruned layout); the final norm is modulated per timestep only.
- RoPE over `(t, h, w)` positions: 16 frequencies per axis from `rope.inv_freq`, the three blocks concatenated twice, so 96
  of the 128 head channels rotate (rotate-half), the rest pass.
- H3 (video with sound) adds the audio path: `audio_patch_proj` (32 latent channels of one stereo channel at one audio
  latent -> a row) and `final_layer.audio_out` (row -> 32); the audio rows sit between the conditioning and the generated
  video rows ([text | conditioning video rows | audio rows | generated video rows]), tag 2.
- `final_layer.video_out` holds every output head of a step-distilled checkpoint (H3-Image: 6 PDD heads, H3: 1), `patch_dim`
  rows each. Two layouts: `split` (head k = rows k) and `residual` (head 0 = rows 0, head k = rows 0 + rows k), told apart by
  the row norms when the file is loaded (`head_layout`).
- The patch projection, the time embedder and the output heads run in float32 (the release keeps them float32); the rest
  in the compute dtype. The block loop goes through `graft_core.patches.run_blocks`, attention through
  `graft_core.components.attention`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core import patches
from graft_core.components.attention import attention
from graft_core.families.minimax_dit import adaln
from graft_core.seamless import wrap

PATCH_NAME = "minimax_dit"
IMAGE_TAG, TEXT_TAG, AUDIO_TAG = 0, 1, 2
SKIPPED = (".comfy_attention.config",)  # attention hints some single files carry, not weights


@dataclass(frozen=True)
class NetConfig:
    layers: int = 50
    hidden: int = 5376
    heads: int = 56
    head_dim: int = 128
    mlp_hidden: int = 14336
    refiner_layers: int = 2
    patch_dim: int = 96  # 24 latent channels x the (1, 2, 2) patch
    text_dim: int = 5120
    out_heads: int = 1  # rows of final_layer.video_out / patch_dim (H3-Image: 6 PDD heads)
    rope_freq_dim: int = 16
    pruned: bool = True  # adaln_t_table instead of time_embedder
    time_width: int = 8  # what the AdaLN projections read: 8 table columns (pruned) or the 2688-wide temb (full)
    table_points: int = adaln.TABLE_POINTS
    time_hidden: int = 5376
    freq_dim: int = adaln.FREQ_DIM
    eps: float = 1e-5
    audio_dim: int = 0  # H3: 32 (audio_patch_proj / final_layer.audio_out); 0: no audio path (H3-Image)


def config_from(shapes: dict[str, tuple[int, ...]]) -> NetConfig:
    """Sizes from a header's logical shapes (quantised linears already at their [out, in])."""

    def count(prefix: str) -> int:
        found = {int(k[len(prefix):].split(".")[0]) for k in shapes if k.startswith(prefix) and k[len(prefix):].split(".")[0].isdigit()}
        if not found:
            raise ValueError(f"no {prefix}* tensors")
        return max(found) + 1

    hidden, patch_dim = shapes["video_patch_proj.weight"]
    head_dim = shapes["blocks.0.attn.q_norm.weight"][0]
    qkv = shapes["blocks.0.attn.qkv_proj.weight"][0]
    pruned = adaln.TABLE_KEY in shapes
    if pruned:
        points, width = shapes[adaln.TABLE_KEY]
        time_hidden = hidden
    else:
        points = adaln.TABLE_POINTS
        time_hidden = shapes["time_embedder.proj_in.weight"][0]
        width = shapes["time_embedder.proj_out.weight"][0]
    out_rows = shapes["final_layer.video_out.weight"][0]
    if out_rows % patch_dim:
        raise ValueError(f"final_layer.video_out has {out_rows} rows, not a whole number of {patch_dim}-wide heads")
    freq = shapes.get("rope.inv_freq", (16,))[0]
    return NetConfig(layers=count("blocks."), hidden=hidden, heads=qkv // (3 * head_dim), head_dim=head_dim,
                     mlp_hidden=shapes["blocks.0.mlp.fc1.weight"][0] // 2, refiner_layers=count("token_refiner.blocks."),
                     patch_dim=patch_dim, text_dim=shapes["condition_proj.weight"][1], out_heads=out_rows // patch_dim,
                     rope_freq_dim=freq, pruned=pruned, time_width=width, table_points=points, time_hidden=time_hidden,
                     freq_dim=shapes.get("time_embedder.proj_in.weight", (0, adaln.FREQ_DIM))[1],
                     audio_dim=shapes.get("audio_patch_proj.weight", (0, 0))[1])


# A block takes about 160 KB per row beside its weights (measured; half as much again with a LoRA beside its layers): 21 GB for 5 s at
# 2560x1440, 134,000 rows. A sequence longer than LONG_ROWS goes through the wide layers PIECE_ROWS rows at a time (95 KB per row); the attention
# itself sees every row. The length alone decides, never the free memory, so a result does not depend on the card: in pieces it differs by rounding.
LONG_ROWS = 102400
PIECE_ROWS = 16384
_ANY_LENGTH: ContextVar[bool] = ContextVar("minimax_dit_pieces", default=False)


@contextmanager
def in_pieces(on: bool = True) -> Iterator[None]:
    """Sequences of any length go through the wide layers in pieces (relay hires: 77,000 rows with a LoRA beside the layers)."""
    token = _ANY_LENGTH.set(on)
    try:
        yield
    finally:
        _ANY_LENGTH.reset(token)


def pieces(rows: int) -> list[tuple[int, int]]:
    return [(0, rows)] if rows <= (PIECE_ROWS if _ANY_LENGTH.get() else LONG_ROWS) else [(a, min(a + PIECE_ROWS, rows)) for a in range(0, rows, PIECE_ROWS)]


def by_rows(fn: Callable[..., tuple[torch.Tensor, ...]], rows: int) -> tuple[torch.Tensor, ...]:
    """`fn(a, b)`, tensors [B, b - a, ...] of the rows a to b, for all rows: in one call, or piece by piece into tensors of the full length."""
    spans = pieces(rows)
    if len(spans) == 1:
        return fn(0, rows)
    out: list[torch.Tensor] = []
    for a, b in spans:
        got = fn(a, b)
        if not out:
            out = [t.new_empty((t.shape[0], rows, *t.shape[2:])) for t in got]
        for whole, t in zip(out, got):
            whole[:, a:b] = t
        del got
    return tuple(out)


def rms_norm(norm: nn.RMSNorm, x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, norm.normalized_shape, norm.weight.to(x.dtype), norm.eps)


class Rope(nn.Module):
    """3-axis RoPE: one inv_freq shared by (t, h, w) (diffusers MiniMaxH3ImageRotaryPosEmbed)."""

    def __init__(self, freq_dim: int = 16, theta: float = 10000.0):
        super().__init__()
        inv = 1.0 / theta ** (torch.arange(0, 2 * freq_dim, 2, dtype=torch.float32) / (2 * freq_dim))
        self.register_buffer("inv_freq", inv)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """positions [S, 3] -> cos, sin [S, 6 * freq_dim] (float32)."""
        freqs = positions.to(torch.float32).unsqueeze(-1) * self.inv_freq.to(device=positions.device, dtype=torch.float32).view(1, 1, -1)
        freqs = torch.cat(freqs.unbind(dim=1), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the leading cos.shape[-1] channels of every head of x [B, S, H, D] (rotate-half), the rest pass."""
    n = cos.shape[-1]
    rot, rest = x[..., :n], x[..., n:]
    c, s = cos.to(x.dtype)[None, :, None, :], sin.to(x.dtype)[None, :, None, :]
    x1, x2 = rot.chunk(2, dim=-1)
    return torch.cat((rot * c + torch.cat((-x2, x1), dim=-1) * s, rest), dim=-1)


@dataclass(frozen=True)
class Seamless:
    """A picture that tiles: where it lies in the packed sequence, and the distance of two of its rows on the rotary clock."""

    grids: wrap.Grids
    step: float


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int, eps: float):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        inner = heads * head_dim
        self.qkv_proj = nn.Linear(hidden, 3 * inner, bias=False)  # [q; k; v]
        self.q_norm = nn.RMSNorm(head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=eps)
        self.out_proj = nn.Linear(inner, hidden, bias=False)

    def _qkv(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None) -> tuple[torch.Tensor, ...]:
        q, k, v = (t.unflatten(-1, (-1, self.head_dim)) for t in self.qkv_proj(x).chunk(3, dim=-1))
        q, k = rms_norm(self.q_norm, q), rms_norm(self.k_norm, k)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        return q, k, v

    def forward(self, x: torch.Tensor, rope: tuple[Any, ...] | None) -> torch.Tensor:
        """`rope`: (cos, sin), None, or what `wrap.attend` takes for a picture that tiles."""
        rows = x.shape[1]
        if rope is not None and len(rope) == 3:
            out = wrap.attend(*self._qkv(x, None), *rope, apply_rope).flatten(2, 3)
            return by_rows(lambda a, b: (self.out_proj(out[:, a:b]),), rows)[0]
        q, k, v = by_rows(lambda a, b: self._qkv(x[:, a:b], None if rope is None else tuple(r[a:b] for r in rope)), rows)
        out = attention(q, k, v, layout="bshd").flatten(2, 3).type_as(q)
        del q, k, v
        return by_rows(lambda a, b: (self.out_proj(out[:, a:b]),), rows)[0]


class SwiGLU(nn.Module):
    """fc2(silu(gate) * value) with fc1 = [gate; value] (the release's order)."""

    def __init__(self, hidden: int, inner: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, 2 * inner, bias=False)
        self.fc2 = nn.Linear(inner, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def run(a: int, b: int) -> tuple[torch.Tensor]:
            gate, value = self.fc1(x[:, a:b]).chunk(2, dim=-1)
            return (self.fc2(F.silu(gate) * value),)

        return by_rows(run, x.shape[1])[0]


class RefinerBlock(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.attn = Attention(cfg.hidden, cfg.heads, cfg.head_dim, cfg.eps)
        self.norm2 = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.mlp = SwiGLU(cfg.hidden, cfg.mlp_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(rms_norm(self.norm1, x), None)
        return x + self.mlp(rms_norm(self.norm2, x))


class TokenRefiner(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.blocks = nn.ModuleList([RefinerBlock(cfg) for _ in range(cfg.refiner_layers)])
        self.final_norm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return rms_norm(self.final_norm, x)


class Block(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.hidden = cfg.hidden
        self.norm1 = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.attn = Attention(cfg.hidden, cfg.heads, cfg.head_dim, cfg.eps)
        self.norm2 = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.mlp = SwiGLU(cfg.hidden, cfg.mlp_hidden)
        self.adaln_proj = adaln.AdaLNProjection(cfg.time_width, adaln.BLOCK_PARAMS * cfg.hidden * adaln.MODALITIES)

    def forward(self, x: torch.Tensor, features: torch.Tensor, rows: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        params = adaln.block_params(self.adaln_proj, features, self.hidden)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (p.to(device=x.device, dtype=x.dtype) for p in params)

        def per_row(p: torch.Tensor) -> torch.Tensor:  # as wide as the sequence: made where it is used, not held through the block
            return p.index_select(0, rows)

        x = x + per_row(gate_msa) * self.attn(rms_norm(self.norm1, x) * (1.0 + per_row(scale_msa)) + per_row(shift_msa), rope)
        return x + per_row(gate_mlp) * self.mlp(rms_norm(self.norm2, x) * (1.0 + per_row(scale_mlp)) + per_row(shift_mlp))


class FinalLayer(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.norm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.adaln_proj = adaln.AdaLNProjection(cfg.time_width, 2 * cfg.hidden)
        self.video_out = nn.Linear(cfg.hidden, cfg.patch_dim * cfg.out_heads)
        self.audio_out = nn.Linear(cfg.hidden, cfg.audio_dim) if cfg.audio_dim else None


class MiniMaxDiT(nn.Module):
    def __init__(self, cfg: NetConfig = NetConfig()):
        super().__init__()
        self.cfg = cfg
        self.head_layout = "split"  # set by the loader from the file (module docstring)
        self.compute_dtype = torch.bfloat16
        self.video_patch_proj = nn.Linear(cfg.patch_dim, cfg.hidden)
        self.audio_patch_proj = nn.Linear(cfg.audio_dim, cfg.hidden) if cfg.audio_dim else None
        self.condition_proj = nn.Linear(cfg.text_dim, cfg.hidden)
        if cfg.pruned:
            self.register_buffer(adaln.TABLE_KEY, torch.zeros(cfg.table_points, cfg.time_width, dtype=torch.float32))
            self.time_embedder = None
        else:
            self.time_embedder = adaln.TimeEmbedder(cfg.freq_dim, cfg.time_hidden, cfg.time_width)
        self.rope = Rope(cfg.rope_freq_dim)
        self.token_refiner = TokenRefiner(cfg)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.final_layer = FinalLayer(cfg)

    def time_features(self, timesteps: torch.Tensor) -> torch.Tensor:
        """What every AdaLN projection reads for the distinct timesteps (t = 1 - sigma): float32 [T, time_width]."""
        if self.cfg.pruned:
            return adaln.table_rows(getattr(self, adaln.TABLE_KEY), timesteps)
        emb = self.time_embedder  # float32 throughout (a loader may have wrapped the linears to cast to the compute dtype)

        def lin(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, layer.weight.to(torch.float32), None if layer.bias is None else layer.bias.to(torch.float32))

        x = adaln.sinusoid(timesteps, emb.proj_in.in_features).to(emb.proj_in.weight.device)
        return F.silu(lin(emb.proj_out, F.silu(lin(emb.proj_in, x))))

    def head(self, x: torch.Tensor, index: int) -> torch.Tensor:
        """Output head `index` of the step on x [B, N, hidden] (float32 in, float32 out)."""
        out = self.final_layer.video_out
        n = self.cfg.patch_dim
        index = max(0, min(int(index), self.cfg.out_heads - 1))
        w, b = out.weight.to(torch.float32), None if out.bias is None else out.bias.to(torch.float32)
        if self.head_layout == "residual" and index > 0:
            w = w[:n] + w[index * n:(index + 1) * n]
            b = None if b is None else b[:n] + b[index * n:(index + 1) * n]
        else:
            w = w[index * n:(index + 1) * n]
            b = None if b is None else b[index * n:(index + 1) * n]
        return F.linear(x.to(device=w.device, dtype=torch.float32), w, b)

    def forward(self, rows: torch.Tensor, text: torch.Tensor, timesteps: torch.Tensor, timestep_index: torch.Tensor, tags: torch.Tensor,
                positions: torch.Tensor, *, out_rows: int, head: int = 0, patch_ctx: patches.PatchContext | None = None,
                audio: torch.Tensor | None = None, condition_rows: int = 0, seamless: Seamless | None = None) -> Any:
        """`rows` [B, N, patch_dim] latent rows (references / conditioning first, generated last), `text` [B, L, text_dim];
        the packed sequence is [text | rows] (S = L + N), or with `audio` [B, A, audio_dim] (H3) [text | the first
        `condition_rows` rows | audio | the other rows] (S = L + N + A). `timesteps` [T] the distinct t = 1 - sigma
        values, `timestep_index` and `tags` [S] per row, `positions` [S, 3], all in that packed order. Returns the
        data-ward velocity of the last `out_rows` rows, float32 [B, out_rows, patch_dim] (x0 = x + sigma * v); with
        `audio` the pair (that, the audio rows' velocity float32 [B, A, audio_dim]). `seamless`: the picture tiles."""
        length = text.shape[1]
        dev = rows.device
        dtype = self.compute_dtype

        def fp32(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x.to(layer.weight.device, torch.float32), layer.weight.to(torch.float32),
                            None if layer.bias is None else layer.bias.to(torch.float32)).to(dtype)

        image = fp32(self.video_patch_proj, rows)
        txt = self.token_refiner(self.condition_proj(text.to(dev, dtype)))
        n_audio = 0
        if audio is None:
            x = torch.cat([txt.to(dtype), image], dim=1)
        else:
            if self.audio_patch_proj is None:
                raise ValueError("this MiniMax DiT has no audio path (no audio_patch_proj)")
            sound = fp32(self.audio_patch_proj, audio.to(dev))
            n_audio = int(sound.shape[1])
            x = torch.cat([txt.to(dtype), image[:, :condition_rows], sound.to(image.device), image[:, condition_rows:]], dim=1)
        rope = self.rope(positions.to(dev))
        features = self.time_features(timesteps.to(dev))
        index = adaln.row_index(timestep_index.to(dev), tags.to(dev))
        pctx = patch_ctx or patches.PatchContext()
        pctx.extras.update(text_tokens=length, image_rows=int(rows.shape[1]), audio_rows=n_audio)
        x = patches.point(f"{PATCH_NAME}.pre_blocks", x, pctx)

        def rope_of(i: int) -> tuple[Any, ...]:
            if seamless is None:
                return rope
            return rope, seamless.grids.rest(dev), [(rows_, self.rope(positions.to(dev) + F.pad(move * seamless.step, (1, 0))))
                                                    for rows_, move in seamless.grids.blocks(i, dev)]

        x = patches.run_blocks(PATCH_NAME, x, pctx, self.blocks, lambda block, h, i: block(h, features, index, rope_of(i)))
        shift, scale = adaln.final_params(self.final_layer.adaln_proj, features)
        steps = timestep_index.to(dev)

        def final(h: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
            h = rms_norm(self.final_layer.norm, h)
            return h * (1.0 + scale.to(h.dtype).index_select(0, at)) + shift.to(h.dtype).index_select(0, at)

        video = self.head(final(x[:, -out_rows:], steps[-out_rows:]), head)
        if audio is None:
            return video
        start = length + condition_rows
        out = self.final_layer.audio_out
        sound = final(x[:, start:start + n_audio], steps[start:start + n_audio])
        sound = F.linear(sound.to(device=out.weight.device, dtype=torch.float32), out.weight.to(torch.float32),
                         None if out.bias is None else out.bias.to(torch.float32))
        return video, sound


def head_layout(weight: torch.Tensor, patch_dim: int) -> str:
    """`residual` when the heads after the first are small offsets of it (every later head's norm under a fifth of
    head 0's), else `split`."""
    heads = weight.shape[0] // patch_dim
    if heads < 2:
        return "split"
    w = weight.detach().to(torch.float32)
    norms = [float(w[k * patch_dim:(k + 1) * patch_dim].norm()) for k in range(heads)]
    return "residual" if max(norms[1:]) < 0.2 * norms[0] else "split"


def fp32_linears(module: MiniMaxDiT) -> list[str]:
    """Linears that run in float32: the patch projections, the output heads, the full layout's time embedder and, in the
    pruned layout, every 8-input AdaLN projection."""
    names = ["video_patch_proj", "final_layer.video_out"]
    if module.audio_patch_proj is not None:
        names += ["audio_patch_proj", "final_layer.audio_out"]
    if module.time_embedder is not None:
        names += ["time_embedder.proj_in", "time_embedder.proj_out"]
    names += [n for n, m in module.named_modules() if n.endswith("adaln_proj.linear") and m.in_features <= 64]
    return names


def place_fp32(module: MiniMaxDiT, state: dict[str, Any], device: Any = "cpu") -> None:
    """After the quantised loader (which casts every non-linear tensor to the compute dtype and wraps linears stored in
    another dtype to cast per call): the float32 linears become plain float32 `nn.Linear`s again (so LoRA merges into them)
    and the timestep table and inv_freq float32 buffers, from `state`."""
    from graft_core.loading.gguf import dequantize

    def fp32(key: str) -> torch.Tensor:
        return dequantize(state[key], torch.float32).to(device=device, dtype=torch.float32)

    for name in fp32_linears(module):
        old = module.get_submodule(name)
        bias = f"{name}.bias" in state
        new = nn.Linear(old.in_features, old.out_features, bias=bias, device=device, dtype=torch.float32)
        with torch.no_grad():
            new.weight.copy_(fp32(f"{name}.weight").reshape(new.weight.shape))
            if bias:
                new.bias.copy_(fp32(f"{name}.bias").reshape(-1))
        new.requires_grad_(False)
        parent, _, leaf = name.rpartition(".")
        setattr(module.get_submodule(parent) if parent else module, leaf, new)
    for key in (adaln.TABLE_KEY, "rope.inv_freq"):
        if key in state:
            owner, _, leaf = key.rpartition(".")
            (module.get_submodule(owner) if owner else module)._buffers[leaf] = fp32(key)
