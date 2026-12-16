"""HunyuanVideo 1.5 VAE: 32 latent channels, 16x in space, 4x in time (causal: 4n+1 frames -> n+1 latent frames).

The network is diffusers' `AutoencoderKLHunyuanVideo15` (`autoencoder_kl_hunyuanvideo15.py`, Apache-2.0) with the release's own
tensor names (the Comfy-Org single file: `encoder.down.N.block.M`, `mid.attn_1`, `decoder.up.N.upsample`), so files load
without renaming: causal 3-D convolutions (replicate padding in front in time), channel RMS norms, pixel-shuffle down /
up samplers with averaged / repeated shortcuts (the first frame alone in time), a mid block with frame-causal attention.
Sizes come from the file's shapes.

Latents in model space are the posterior mean times the release's scaling factor (1.03682). Pixels are 0..1 outside,
-1..1 inside. Spatial tiles (256 px, 64 px overlap: the release's tiling defaults) blend with linear ramps; long clips
decode in overlapping time tiles (`graft_core.video.tiling.temporal_run`) because the VAE carries no state between chunks.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention

from graft_hunyuan_video.config import ARCH, LATENT_CHANNELS, SPATIAL, TEMPORAL

VAE_ID = "hunyuan_video15"
LOADER = "graft_hunyuan_video.vae"
SCALING = 1.03682
TILE = 256  # pixels
TILE_OVERLAP = 64
TIME_TILE = 16  # latent frames per temporal tile of a long decode (0 = whole clip)
TIME_OVERLAP = 4
PIXEL_BYTES = 2100  # measured per pixel of a tile in bf16, encode and decode alike (5 frames and more)


class CausalConv(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 3):
        super().__init__()
        self.pad = (k // 2, k // 2, k // 2, k // 2, k - 1, 0)
        self.conv = nn.Conv3d(cin, cout, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, self.pad, mode="replicate"))


class RMSNorm(nn.Module):
    """Channel RMS norm (`F.normalize` over channels times sqrt(C) and gamma), normalised in float32."""

    def __init__(self, dim: int):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(dim, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x.float(), dim=1).to(x.dtype) * self.scale * self.gamma.to(x.dtype)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.norm1 = RMSNorm(cin)
        self.conv1 = CausalConv(cin, cout)
        self.norm2 = RMSNorm(cout)
        self.conv2 = CausalConv(cout, cout)
        self.nin_shortcut = nn.Conv3d(cin, cout, 1) if cin != cout else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + (x if self.nin_shortcut is None else self.nin_shortcut(x))


class AttnBlock(nn.Module):
    """Single-head attention over every (frame, row, column) token; a token sees its own and earlier frames."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.q = nn.Conv3d(dim, dim, 1)
        self.k = nn.Conv3d(dim, dim, 1)
        self.v = nn.Conv3d(dim, dim, 1)
        self.proj_out = nn.Conv3d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.shape
        n = self.norm(x)
        q, k, v = (m(n).reshape(b, 1, c, t * h * w).transpose(-1, -2) for m in (self.q, self.k, self.v))
        mask = None
        if t > 1:
            frame = torch.arange(t, device=x.device).repeat_interleave(h * w)
            mask = (frame[:, None] >= frame[None, :])[None, None]
        out = attention(q, k, v, mask=mask)
        out = out.transpose(-1, -2).reshape(b, c, t, h, w)
        return x + self.proj_out(out)


def _unshuffle(x: torch.Tensor, r1: int) -> torch.Tensor:
    """[B, C, r1 f, 2h, 2w] -> [B, r1 * 4 * C, f, h, w] (diffusers `_dcae_downsample_rearrange`)."""
    b, c, pf, ph, pw = x.shape
    x = x.view(b, c, pf // r1, r1, ph // 2, 2, pw // 2, 2).permute(0, 3, 5, 7, 1, 2, 4, 6)
    return x.reshape(b, r1 * 4 * c, pf // r1, ph // 2, pw // 2)


def _shuffle(x: torch.Tensor, r1: int) -> torch.Tensor:
    """[B, r1 * 4 * C, f, h, w] -> [B, C, r1 f, 2h, 2w] (diffusers `_dcae_upsample_rearrange`)."""
    b, pc, f, h, w = x.shape
    c = pc // (r1 * 4)
    x = x.view(b, r1, 2, 2, c, f, h, w).permute(0, 4, 5, 1, 6, 2, 7, 3)
    return x.reshape(b, c, f * r1, h * 2, w * 2)


class Downsample(nn.Module):
    def __init__(self, cin: int, cout: int, temporal: bool):
        super().__init__()
        factor = 8 if temporal else 4
        self.temporal = temporal
        self.group = factor * cin // cout
        self.conv = CausalConv(cin, cout // factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        if not self.temporal:
            h = _unshuffle(h, 1)
            s = _unshuffle(x, 1)
            return h + s.view(s.shape[0], h.shape[1], self.group, *s.shape[2:]).mean(2)
        hf = _unshuffle(h[:, :, :1], 1)
        h = torch.cat([torch.cat([hf, hf], dim=1), _unshuffle(h[:, :, 1:], 2)], dim=2)
        xf, xn = _unshuffle(x[:, :, :1], 1), _unshuffle(x[:, :, 1:], 2)
        xf = xf.view(xf.shape[0], h.shape[1], self.group // 2, *xf.shape[2:]).mean(2)
        xn = xn.view(xn.shape[0], h.shape[1], self.group, *xn.shape[2:]).mean(2)
        return h + torch.cat([xf, xn], dim=2)


class Upsample(nn.Module):
    def __init__(self, cin: int, cout: int, temporal: bool):
        super().__init__()
        factor = 8 if temporal else 4
        self.temporal = temporal
        self.repeats = factor * cout // cin
        self.conv = CausalConv(cin, cout * factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        if not self.temporal:
            return _shuffle(h, 1) + _shuffle(x.repeat_interleave(self.repeats, dim=1), 1)
        hf = _shuffle(h[:, :, :1], 1)
        h = torch.cat([hf[:, : hf.shape[1] // 2], _shuffle(h[:, :, 1:], 2)], dim=2)
        xf = _shuffle(x[:, :, :1], 1).repeat_interleave(self.repeats // 2, dim=1)
        xn = _shuffle(x[:, :, 1:], 2).repeat_interleave(self.repeats, dim=1)
        return h + torch.cat([xf, xn], dim=2)


class Level(nn.Module):
    def __init__(self, cin: int, cout: int, layers: int, resample: tuple[str, int, bool] | None):
        super().__init__()
        self.block = nn.ModuleList([ResBlock(cin if i == 0 else cout, cout) for i in range(layers)])
        if resample is not None:
            kind, out, temporal = resample
            setattr(self, kind, (Downsample if kind == "downsample" else Upsample)(cout, out, temporal))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.block:
            x = b(x)
        for kind in ("downsample", "upsample"):
            m = getattr(self, kind, None)
            if m is not None:
                x = m(x)
        return x


class Mid(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.block_1 = ResBlock(dim, dim)
        self.attn_1 = AttnBlock(dim)
        self.block_2 = ResBlock(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block_2(self.attn_1(self.block_1(x)))


class Encoder(nn.Module):
    def __init__(self, widths: list[int], layers: int, temporal: list[bool], resample: list[bool], latent2: int):
        super().__init__()
        self.conv_in = CausalConv(3, widths[0])
        self.down = nn.ModuleList()
        cin = widths[0]
        for i, w in enumerate(widths):
            nxt = widths[i + 1] if resample[i] else None
            self.down.append(Level(cin, w, layers, ("downsample", nxt, temporal[i]) if resample[i] else None))
            cin = nxt if resample[i] else w
        self.mid = Mid(widths[-1])
        self.norm_out = RMSNorm(widths[-1])
        self.conv_out = CausalConv(widths[-1], latent2)
        self.group = widths[-1] // latent2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for level in self.down:
            x = level(x)
        x = self.mid(x)
        b, _, t, h, w = x.shape
        short = x.view(b, -1, self.group, t, h, w).mean(2)
        return self.conv_out(F.silu(self.norm_out(x))) + short


class Decoder(nn.Module):
    def __init__(self, widths: list[int], layers: int, temporal: list[bool], resample: list[bool], latent: int):
        super().__init__()
        self.conv_in = CausalConv(latent, widths[0])
        self.repeat = widths[0] // latent
        self.mid = Mid(widths[0])
        self.up = nn.ModuleList()
        cin = widths[0]
        for i, w in enumerate(widths):
            nxt = widths[i + 1] if resample[i] else None
            self.up.append(Level(cin, w, layers, ("upsample", nxt, temporal[i]) if resample[i] else None))
            cin = nxt if resample[i] else w
        self.norm_out = RMSNorm(widths[-1])
        self.conv_out = CausalConv(widths[-1], 3)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(z) + z.repeat_interleave(self.repeat, dim=1)
        x = self.mid(x)
        for level in self.up:
            x = level(x)
        return self.conv_out(F.silu(self.norm_out(x)))


class HunyuanVideo15VAE(nn.Module):
    spatial = SPATIAL

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = dict(cfg)
        self.encoder = Encoder(cfg["enc_widths"], cfg["enc_layers"], cfg["enc_temporal"], cfg["enc_resample"], 2 * cfg["latent"])
        self.decoder = Decoder(cfg["dec_widths"], cfg["dec_layers"], cfg["dec_temporal"], cfg["dec_resample"], cfg["latent"])


# --- file side -------------------------------------------------------------------------------------------------------------


def _levels(shapes: dict[str, tuple[int, ...]], side: str, resample: str) -> tuple[list[int], int, list[bool], list[bool]]:
    rx = re.compile(rf"{side}\.(?:down|up)\.(\d+)\.block\.(\d+)\.conv1\.conv\.weight$")
    blocks: dict[int, set[int]] = {}
    for k in shapes:
        m = rx.match(k)
        if m:
            blocks.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
    if not blocks:
        raise ValueError(f"no {side} levels")
    n = max(blocks) + 1
    part = "down" if side == "encoder" else "up"
    widths = [shapes[f"{side}.{part}.{i}.block.0.conv2.conv.weight"][0] for i in range(n)]
    temporal, has = [], []
    for i in range(n):
        key = f"{side}.{part}.{i}.{resample}.conv.conv.weight"
        if key not in shapes:
            temporal.append(False)
            has.append(False)
            continue
        out, cin = shapes[key][:2]
        nxt = widths[i + 1] if i + 1 < n else cin
        factor = nxt // out if resample == "downsample" else out // nxt
        if factor not in (4, 8):
            raise ValueError(f"{key}: a {factor}x resampler is not a HunyuanVideo 1.5 layout")
        temporal.append(factor == 8)
        has.append(True)
    return widths, len(blocks[0]), temporal, has


def config_from_shapes(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    ew, el, et, er = _levels(shapes, "encoder", "downsample")
    dw, dl, dt, dr = _levels(shapes, "decoder", "upsample")
    latent = shapes["decoder.conv_in.conv.weight"][1]
    if shapes["encoder.conv_out.conv.weight"][0] != 2 * latent:
        raise ValueError("encoder output is not twice the latent channels")
    return {"latent": latent, "enc_widths": ew, "enc_layers": el, "enc_temporal": et, "enc_resample": er, "dec_widths": dw,
            "dec_layers": dl, "dec_temporal": dt, "dec_resample": dr}


def is_hv15(shapes: dict[str, tuple[int, ...]]) -> bool:
    gamma = shapes.get("decoder.mid.attn_1.norm.gamma")
    conv_in = shapes.get("decoder.conv_in.conv.weight")
    return gamma is not None and len(gamma) == 4 and conv_in is not None and len(conv_in) == 5 and "decoder.up.0.block.0.norm1.gamma" in shapes


def detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    if not is_hv15(shapes):
        return None
    cfg = config_from_shapes(shapes)
    if cfg["latent"] != LATENT_CHANNELS:
        raise ValueError(f"a HunyuanVideo-style VAE with {cfg['latent']} latent channels (HunyuanVideo 1.5 has {LATENT_CHANNELS})")
    can = "encoder.conv_in.conv.weight" in shapes
    return {"arch": ARCH, "latent_channels": cfg["latent"], "can_encode": can, "spatial": SPATIAL,
            "label": "HunyuanVideo 1.5 VAE" + ("" if can else " (decoder only)")}


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]) -> HunyuanVideo15VAE:
    from graft_core.family.descriptor import torch_dtype
    from graft_core.loading.meta import assign_weights, empty_module
    from graft_core.loading.state_dict import open_state_dict, select_prefix
    from graft_core.sdxl.loaders import VAE_PREFIXES

    state = dict(select_prefix(open_state_dict(descriptor["path"]), VAE_PREFIXES))
    shapes = {k: tuple(v.shape) for k, v in state.items()}
    cfg = config_from_shapes(shapes)
    module = empty_module(lambda: HunyuanVideo15VAE(cfg))
    if "encoder.conv_in.conv.weight" not in state:
        module.encoder = None
    want = set(module.state_dict())
    missing, unexpected = sorted(want - set(state)), sorted(set(state) - want)
    if missing or unexpected:
        raise g.ModelLoadError(f"{descriptor.get('name', 'VAE')}: not the HunyuanVideo 1.5 VAE layout (missing {missing[:3]}, unexpected {unexpected[:3]})")
    label = str(descriptor.get("dtype") or "bf16")
    dtype = torch_dtype(label) if label in ("bf16", "fp16", "fp32") else torch.bfloat16
    assign_weights(module, state, device="cpu", dtype=dtype)
    return module.eval().requires_grad_(False)


# --- encode / decode -------------------------------------------------------------------------------------------------------


def _dtype(module: HunyuanVideo15VAE) -> tuple[torch.device, torch.dtype]:
    return g.module_device(module), next(module.decoder.parameters()).dtype


def _geometry(tile: int | None, overlap: int, side: int) -> tuple[int, int] | None:
    """Tile and overlap in latent cells; None: untiled."""
    if tile is None:
        if side <= TILE // SPATIAL:
            return None
        tile, overlap = TILE, TILE_OVERLAP
    t = max(2, int(tile) // SPATIAL)
    return t, min(t // 2, max(0, int(overlap) // SPATIAL))


def _spatial(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, cells: tuple[int, int], *, scale_in: int, scale_out: int,
             geometry: tuple[int, int] | None, check: Callable | None) -> torch.Tensor:
    """Run `fn` on overlapping spatial tiles of `x` laid out in latent cells (`cells` = h, w) and blend the outputs."""
    from graft_core.video.tiling import Canvas, tile_weight, tiles

    if geometry is None:
        return fn(x).float().cpu()
    tile, overlap = geometry
    h, w = cells
    plan = tiles(h, w, min(tile, h), min(tile, w), overlap)
    if len(plan) == 1:
        return fn(x).float().cpu()
    canvas = None
    for t in plan:
        if check is not None:
            check()
        y = fn(x[..., t.y0 * scale_in:t.y1 * scale_in, t.x0 * scale_in:t.x1 * scale_in])
        if canvas is None:
            canvas = Canvas(torch.empty(y.shape[0] * y.shape[1], y.shape[2], h * scale_out, w * scale_out), blend=True)
            shape = y.shape
        weight = tile_weight(t, scale_out)
        canvas.add_weight(t.y0 * scale_out, t.x0 * scale_out, weight)
        canvas.put(y.float().reshape(-1, *y.shape[2:]), 0, t.y0 * scale_out, t.x0 * scale_out, weight)
    out = canvas.finish()
    return out.reshape(shape[0], shape[1], *out.shape[1:])


def _tile_bytes(latents: int, h: int, w: int, itemsize: int = 2, tile: int | None = None) -> int:
    """What one spatial tile of `latents` latent frames needs on the card, its size in latent cells."""
    side = max(TILE, int(tile or 0)) // SPATIAL
    frames = max(5, TEMPORAL * (latents - 1) + 1)
    return int(frames * min(h, side) * min(w, side) * SPATIAL**2 * PIXEL_BYTES * itemsize / 2)


def workspace(shape: tuple[int, ...], module: Any = None) -> int:
    """Bytes a decode of a latent needs beside the weights, one tile of one time chunk, with the slack `device_budget` takes off.
    Idle models make room for it."""
    from graft_core.video import tiling

    itemsize = 2 if module is None else _dtype(module)[1].itemsize
    need = _tile_bytes(min(int(shape[2]) if len(shape) == 5 else 1, TIME_TILE), shape[-2], shape[-1], itemsize)
    return int(need / tiling.SHARE["auto"]) + tiling.RESERVE


def _encode_chunk(latents: int, h: int, w: int, itemsize: int, tile: int | None, budget: int | None) -> int:
    """Latent frames per time chunk of an encode: the whole clip when it fits `budget` bytes, else the longest chunk that does."""
    if budget is None:
        return latents
    return next((n for n in (latents, TIME_TILE, TIME_TILE // 2) if n <= latents and _tile_bytes(n, h, w, itemsize, tile) <= budget),
                min(latents, TIME_TILE // 2))


@torch.inference_mode()
def encode(module: HunyuanVideo15VAE, pixels: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check: Callable | None = None,
           temporal_chunk: int = 0, **_: Any) -> torch.Tensor:
    """Pixels 0..1 `[B, 3, F, H, W]` (or `[B, 3, H, W]`, one frame) -> model-space latents `[B, 32, (F - 1) / 4 + 1, H / 16, W / 16]`."""
    from graft_core.video.tiling import device_budget, spans

    if module.encoder is None:
        raise g.UserError("this HunyuanVideo 1.5 VAE file has no encoder (decoder only)")
    dev, dt = _dtype(module)
    x = pixels if pixels.ndim == 5 else pixels.unsqueeze(2)
    frames, ph, pw = x.shape[2:]
    if (frames - 1) % TEMPORAL or ph % SPATIAL or pw % SPATIAL:
        raise g.UserError(f"HunyuanVideo 1.5 encodes 4n+1 frames with sides that are multiples of 16, got {frames} frames of {pw}x{ph}")
    h, w = ph // SPATIAL, pw // SPATIAL
    latents = (frames - 1) // TEMPORAL + 1
    geometry = _geometry(tile, overlap, max(h, w)) if (tile is not None or frames > 1) else None

    def run(clip: torch.Tensor) -> torch.Tensor:
        def one(t: torch.Tensor) -> torch.Tensor:
            return module.encoder((t.to(dev, dt) * 2.0 - 1.0))[:, :LATENT_CHANNELS]

        return _spatial(one, clip, (h, w), scale_in=SPATIAL, scale_out=1, geometry=geometry, check=check)

    outs = []
    for xi in x.split(1):
        chunk = int(temporal_chunk or 0) or _encode_chunk(latents, h, w, dt.itemsize, tile, device_budget(dev))
        if latents <= chunk:
            outs.append(run(xi))
            continue

        def span(a: int, b: int, xi=xi) -> torch.Tensor:
            return run(xi[:, :, TEMPORAL * a: TEMPORAL * (b - 1) + 1])

        parts, done = [], 0
        for a, b in spans(latents, chunk, min(TIME_OVERLAP, chunk // 2)):
            if check is not None:
                check()
            # a chunk starts over with one frame in its first latent, not four: what the chunk before has too is left out
            parts.append(span(a, b)[:, :, done - a:])
            done = b
        outs.append(torch.cat(parts, dim=2))
    return torch.cat(outs) * SCALING


@torch.inference_mode()
def decode(module: HunyuanVideo15VAE, samples: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check: Callable | None = None,
           temporal_chunk: int = 0, **_: Any) -> torch.Tensor:
    """Model-space latents `[B, 32, T, h, w]` -> pixels 0..1 `[B, 3, 4 (T - 1) + 1, 16 h, 16 w]`."""
    from graft_core.video.tiling import temporal_run

    dev, dt = _dtype(module)
    z = samples if samples.ndim == 5 else samples.unsqueeze(2)
    if z.shape[1] != LATENT_CHANNELS:
        raise g.UserError(f"the HunyuanVideo 1.5 VAE decodes {LATENT_CHANNELS}-channel latents, got {z.shape[1]}")
    t, h, w = z.shape[2:]
    geometry = _geometry(tile, overlap, max(h, w))

    def run(part: torch.Tensor) -> torch.Tensor:
        def one(c: torch.Tensor) -> torch.Tensor:
            return module.decoder(c.to(dev, dt) / SCALING)

        return _spatial(one, part, (h, w), scale_in=1, scale_out=SPATIAL, geometry=geometry, check=check)

    chunk = int(temporal_chunk or 0) or TIME_TILE
    outs = []
    for zi in z.split(1):
        if t <= chunk:
            y = run(zi)
        else:
            y = temporal_run(lambda a, b, zi=zi: run(zi[:, :, a:b]), t, tile=chunk, overlap=min(TIME_OVERLAP, chunk // 2),
                             span_frames=lambda a, b: (TEMPORAL * a, TEMPORAL * (b - 1) + 1), check=check)
        outs.append(((y + 1.0) / 2.0).clamp_(0.0, 1.0))
    return torch.cat(outs)


def layout(arch: str) -> Any:
    from graft_hunyuan_video.family import LATENT

    return LATENT


def _register() -> None:
    from graft_core.components.vae.registry import register_vae

    register_vae(VAE_ID, detect=detect, load=LOADER, encode=encode, decode=decode, layout=layout, workspace=workspace)


_register()
__all__ = ["SCALING", "VAE_ID", "HunyuanVideo15VAE", "decode", "detect", "encode"]
