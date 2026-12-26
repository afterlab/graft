"""Depth Anything 3 network, written for the published weight layout: one picture (depth maps) or many views of one scene
(depth per view and the cameras, in one frame of reference).

Backbone: a DINOv2 ViT with the Depth Anything 3 changes (a learnt camera token that replaces the class token at the
start of the alternating stage, per-head query/key LayerNorm, 2D rotary position embedding, and for the multi-view
variants the local and the global features concatenated). Head: a DPT (the mono and metric variants, with a sky
output) or a dual DPT (depth and confidence, and its ray branch). With one picture the global (cross-view) blocks see
the same tokens as the local ones and differ from them only through their rotary positions, as in the official code.
With several views (`DepthAnything3.views`) the global blocks attend across all of them; from three views on, the
reference view (the one the world frame is taken from) is chosen by the release's rules and put first while the alternating
blocks run. The cameras come from the camera decoder (the release's default) or from the ray branch (da3_cameras.py).

The module and parameter names are the checkpoint's after the leading `model.` (`backbone.pretrained.blocks.0.attn.qkv`,
`head.scratch.refinenet1.out_conv`, ...), so a state dict loads without renaming. Written for this plugin from the
published layout; no weights are bundled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.toolkit.attention import attention

PATCH = 14
POS_GRID = 37  # the stored position table is 37 x 37 patches (518 px)
HEAD_DIM = 64
ROPE_BASE = 100.0
UV_RATIO = 0.1

# Layers whose features feed the head, by (dual head, block count).
OUT_LAYERS = {(True, 12): (5, 7, 9, 11), (True, 24): (11, 15, 19, 23), (False, 24): (4, 11, 17, 23)}
# Keys of a checkpoint the single-image network leaves unread: the camera encoder/decoder and the ray branch. The multi-view
# network (`views=True`) reads all but the camera encoder (cameras given as input are not offered).
UNUSED_PREFIXES = ("cam_enc.", "cam_dec.")
UNUSED_PARTS = ("_aux",)
VIEWS_UNUSED_PREFIXES = ("cam_enc.",)
# The release stores the shared LayerNorm of the ray branch's four output stacks once, under the first one.
SHARED_AUX_NORM = "head.scratch.output_conv2_aux.0.2."
# Reference-view rules of the release (model/reference_view_selector.py); used from REF_MIN_VIEWS views on.
REF_STRATEGIES = ("saddle_balanced", "first", "middle", "saddle_sim_range")
REF_MIN_VIEWS = 3
POS_OFFSET = 0.1  # the DINOv2 position-table interpolation offset


@dataclass(frozen=True)
class Config:
    dim: int
    depth: int
    dual: bool  # dual DPT head (depth + confidence) and alternating local/global blocks; else DPT with a sky head
    alt_start: int  # first block with camera token, query/key norm and rotary positions; -1 = plain ViT
    out_layers: tuple[int, ...]
    features: int
    out_channels: tuple[int, ...]

    @property
    def heads(self) -> int:
        return self.dim // HEAD_DIM

    @property
    def head_in(self) -> int:
        return self.dim * 2 if self.dual else self.dim


def infer_config(shapes: dict[str, tuple[int, ...]]) -> Config:
    """The configuration of a checkpoint (keys without the leading `model.`) from its tensor shapes."""
    try:
        dim = shapes["backbone.pretrained.cls_token"][-1]
        depth = 1 + max(int(k.split(".")[3]) for k in shapes if k.startswith("backbone.pretrained.blocks."))
        features = shapes["head.scratch.layer1_rn.weight"][0]
        out_channels = tuple(shapes[f"head.projects.{i}.weight"][0] for i in range(4))
    except (KeyError, ValueError) as exc:
        raise ValueError("not a Depth Anything 3 checkpoint (backbone or head tensors are missing)") from exc
    dual = "head.scratch.output_conv1_aux.0.0.weight" in shapes
    qk = [i for i in range(depth) if f"backbone.pretrained.blocks.{i}.attn.q_norm.weight" in shapes]
    alt_start = qk[0] if dual and qk else -1
    if dual != (alt_start >= 0) or dim % HEAD_DIM:
        raise ValueError("unsupported Depth Anything 3 layout")
    layers = OUT_LAYERS.get((dual, depth))
    if layers is None:
        raise ValueError(f"unsupported Depth Anything 3 size: {depth} blocks, {'dual' if dual else 'single'} head")
    return Config(dim, depth, dual, alt_start, layers, features, out_channels)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        if qk_norm:
            # The release's default LayerNorm (eps 1e-5), as dinov2/layers/attention.py builds it.
            self.q_norm = nn.LayerNorm(dim // heads)
            self.k_norm = nn.LayerNorm(dim // heads)
        else:
            self.q_norm = self.k_norm = None

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if pos is not None:
            q, k = rope(q, pos), rope(k, pos)
        return self.proj(attention(q, k, v).transpose(1, 2).reshape(b, n, c))


def rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """2D rotary embedding: the first half of the channels turns with the row, the second half with the column.
    `x` is `[B, heads, N, d]`, `pos` is `[N, 2]` (row, column; the class token sits at 0)."""
    half = x.shape[-1] // 2
    inv = 1.0 / ROPE_BASE ** (torch.arange(0, half, 2, device=x.device, dtype=torch.float32) / half)
    parts = []
    for part, p in zip(x.split(half, dim=-1), pos.unbind(-1)):
        ang = p.float()[:, None] * inv[None]
        ang = torch.cat((ang, ang), dim=-1)
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
        a, b = part[..., : half // 2], part[..., half // 2:]
        parts.append(part * cos + torch.cat((-b, a), dim=-1) * sin)
    return torch.cat(parts, dim=-1)


class LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, qk_norm: bool) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, qk_norm)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor, pos: torch.Tensor | None) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), pos))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, PATCH, PATCH)


class Backbone(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg.dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, POS_GRID * POS_GRID + 1, cfg.dim))
        if cfg.dual:
            self.camera_token = nn.Parameter(torch.zeros(1, 2, cfg.dim))
        self.blocks = nn.ModuleList(Block(cfg.dim, cfg.heads, cfg.dual and i >= cfg.alt_start) for i in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.dim)  # eps 1e-5, as the release's vision_transformer.py builds it

    def embed(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        gh, gw = x.shape[-2] // PATCH, x.shape[-1] // PATCH
        t = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        pe = self.pos_embed
        if (gh, gw) != (POS_GRID, POS_GRID) or x.shape[-2] != x.shape[-1]:
            # As the release interpolates the table: bicubic by the scale factor (cells + 0.1) / 37 in float32, which samples a
            # little differently from interpolating to the size.
            patch_pe = pe[:, 1:].float().reshape(1, POS_GRID, POS_GRID, -1).permute(0, 3, 1, 2)
            patch_pe = F.interpolate(patch_pe, mode="bicubic", antialias=False,
                                     scale_factor=((gh + POS_OFFSET) / POS_GRID, (gw + POS_OFFSET) / POS_GRID))
            patch_pe = patch_pe.permute(0, 2, 3, 1).flatten(1, 2).to(pe.dtype)
        else:
            patch_pe = pe[:, 1:]
        t = torch.cat((self.cls_token.expand(t.shape[0], -1, -1), t), dim=1)
        return t + torch.cat((pe[:, :1], patch_pe), dim=1), gh, gw

    def features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Normalised patch tokens `[B, gh*gw, C]` of every output layer (C doubles with the dual head)."""
        cfg = self.cfg
        x, gh, gw = self.embed(x)
        pos_local = pos_global = None
        if cfg.dual:
            yy, xx = torch.meshgrid(torch.arange(gh, device=x.device), torch.arange(gw, device=x.device), indexing="ij")
            grid = torch.stack((yy, xx), dim=-1).reshape(-1, 2) + 1
            zero = torch.zeros(1, 2, dtype=grid.dtype, device=x.device)
            pos_local, pos_global = torch.cat((zero, grid)), torch.cat((zero, torch.ones_like(grid)))
        outs, local = [], x
        for i, blk in enumerate(self.blocks):
            alt = cfg.dual and i >= cfg.alt_start
            if alt and i == cfg.alt_start:
                x = torch.cat((self.camera_token[:, :1].expand(x.shape[0], -1, -1), x[:, 1:]), dim=1)
            glob = alt and i % 2 == 1
            x = blk(x, (pos_global if glob else pos_local) if alt else None)
            if not glob:
                local = x
            if i in cfg.out_layers:
                outs.append(torch.cat((local, self.norm(x)), dim=-1) if cfg.dual else self.norm(x))
        return [o[:, 1:] for o in outs]

    def views(self, x: torch.Tensor, strategy: str = "saddle_balanced") -> tuple[list[torch.Tensor], torch.Tensor]:
        """Several views of one scene `[B, S, 3, H, W]` -> the patch tokens `[B, S, gh*gw, 2C]` of every output layer (the
        local half as it is, the global half normalised) and the camera tokens `[B, S, 2C]` of the last one, as the release's
        _get_intermediate_layers_not_chunked and get_intermediate_layers give them: the global blocks attend across all views,
        the first view (after the reference is put first) gets the reference camera token, the others the source one."""
        cfg = self.cfg
        if not cfg.dual:
            raise ValueError("this Depth Anything 3 variant sees one picture at a time (no multi-view blocks)")
        if strategy not in REF_STRATEGIES:
            raise ValueError(f"reference view rule must be one of {list(REF_STRATEGIES)}, got {strategy!r}")
        b, s = x.shape[:2]
        t, gh, gw = self.embed(x.flatten(0, 1))
        n, c = t.shape[1], t.shape[2]
        t = t.reshape(b, s, n, c)
        yy, xx = torch.meshgrid(torch.arange(gh, device=x.device), torch.arange(gw, device=x.device), indexing="ij")
        grid = torch.stack((yy, xx), dim=-1).reshape(-1, 2) + 1
        zero = torch.zeros(1, 2, dtype=grid.dtype, device=x.device)
        pos_local, pos_global = torch.cat((zero, grid)), torch.cat((zero, torch.ones_like(grid))).repeat(s, 1)
        order, outs, local = None, [], t
        for i, blk in enumerate(self.blocks):
            alt = i >= cfg.alt_start
            if i == cfg.alt_start - 1 and s >= REF_MIN_VIEWS:
                order = reference_order(t, strategy)
                t, local = take_views(t, order), take_views(local, order)
            if i == cfg.alt_start:
                cam = torch.cat((self.camera_token[:, :1].expand(b, 1, -1), self.camera_token[:, 1:].expand(b, s - 1, -1)), dim=1)
                t = torch.cat((cam[:, :, None].to(t.dtype), t[:, :, 1:]), dim=2)
            if alt and i % 2 == 1:
                t = blk(t.reshape(b, s * n, c), pos_global).reshape(b, s, n, c)
            else:
                t = blk(t.reshape(b * s, n, c), pos_local if alt else None).reshape(b, s, n, c)
                local = t
            if i in cfg.out_layers:
                o = torch.cat((local, t), dim=-1)
                outs.append(o if order is None else take_views(o, torch.argsort(order, dim=1)))
        cam_token = outs[-1][:, :, 0]
        return [torch.cat((o[..., :c], self.norm(o[..., c:])), dim=-1)[:, :, 1:] for o in outs], cam_token


def reference_order(x: torch.Tensor, strategy: str) -> torch.Tensor:
    """The view order `[B, S]` that puts the reference view first and keeps the others in order (the release's
    select_reference_view and reorder_by_reference), from the class tokens `x[:, :, 0]` before the alternating blocks."""
    b, s = x.shape[:2]
    if strategy == "first":
        ref = torch.zeros(b, dtype=torch.long, device=x.device)
    elif strategy == "middle":
        ref = torch.full((b,), s // 2, dtype=torch.long, device=x.device)
    else:
        cls = x[:, :, 0]
        unit = cls / cls.norm(dim=-1, keepdim=True)
        sim = unit @ unit.transpose(1, 2) - torch.eye(s, device=x.device)[None]
        if strategy == "saddle_sim_range":
            ref = (sim.max(dim=-1).values - sim.min(dim=-1).values).argmax(dim=1)
        else:  # saddle_balanced: closest to the middle of every measure at once
            def spread(m: torch.Tensor) -> torch.Tensor:
                lo, hi = m.min(dim=1, keepdim=True).values, m.max(dim=1, keepdim=True).values
                return (m - lo) / (hi - lo + 1e-8)

            score = ((spread(sim.sum(dim=-1) / (s - 1)) - 0.5).abs() + (spread(cls.norm(dim=-1)) - 0.5).abs()
                     + (spread(unit.var(dim=-1)) - 0.5).abs())
            ref = score.argmin(dim=1)
    pos = torch.arange(s, device=x.device)[None].expand(b, -1)
    order = torch.where((pos > 0) & (pos <= ref[:, None]), pos - 1, pos)
    order[:, 0] = ref
    return order


def take_views(x: torch.Tensor, order: torch.Tensor) -> torch.Tensor:
    return x[torch.arange(x.shape[0], device=x.device)[:, None], order]


class Pretrained(nn.Module):
    """Holds the `pretrained` level of the checkpoint's key names."""

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.pretrained = Backbone(cfg)


def uv_embedding(width: int, height: int, aspect: float, channels: int, like: torch.Tensor) -> torch.Tensor:
    """The fixed sine/cosine embedding of a normalised image-plane grid (aspect = image width / height), `[C, h, w]`, x0.1."""
    diag = math.sqrt(aspect * aspect + 1.0)
    sx, sy = aspect / diag, 1.0 / diag
    xs = torch.linspace(-sx * (width - 1) / width, sx * (width - 1) / width, width, device=like.device, dtype=torch.float32)
    ys = torch.linspace(-sy * (height - 1) / height, sy * (height - 1) / height, height, device=like.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    def sincos(p: torch.Tensor, dim: int) -> torch.Tensor:
        omega = 1.0 / 100.0 ** (torch.arange(dim // 2, device=like.device, dtype=torch.float32) / (dim / 2.0))
        o = p.reshape(-1, 1) * omega[None]
        return torch.cat((o.sin(), o.cos()), dim=1)

    emb = torch.cat((sincos(gx, channels // 2), sincos(gy, channels // 2)), dim=-1)
    return (emb.reshape(height, width, channels) * UV_RATIO).permute(2, 0, 1)


def add_uv(x: torch.Tensor, aspect: float) -> torch.Tensor:
    return x + uv_embedding(x.shape[-1], x.shape[-2], aspect, x.shape[1], x)[None].to(x.dtype)


class ResUnit(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(F.relu(self.conv1(F.relu(x)))) + x


class Fusion(nn.Module):
    def __init__(self, c: int, skip: bool = True) -> None:
        super().__init__()
        if skip:
            self.resConfUnit1 = ResUnit(c)
        self.resConfUnit2 = ResUnit(c)
        self.out_conv = nn.Conv2d(c, c, 1)
        self.skip = skip

    def forward(self, x: torch.Tensor, lateral: torch.Tensor | None = None, size: tuple[int, int] | None = None) -> torch.Tensor:
        if self.skip and lateral is not None:
            x = x + self.resConfUnit1(lateral)
        x = self.resConfUnit2(x)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=True) if size else F.interpolate(
            x, scale_factor=2.0, mode="bilinear", align_corners=True)
        return self.out_conv(x)


class Permute(nn.Module):
    def __init__(self, *dims: int) -> None:
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(*self.dims)


AUX_LEVELS = 4
RAY_CHANNELS = 32


class Scratch(nn.Module):
    def __init__(self, cfg: Config, rays: bool = False) -> None:
        super().__init__()
        f = cfg.features
        for i, c in enumerate(cfg.out_channels, 1):
            setattr(self, f"layer{i}_rn", nn.Conv2d(c, f, 3, padding=1, bias=False))
        self.refinenet1, self.refinenet2, self.refinenet3 = Fusion(f), Fusion(f), Fusion(f)
        self.refinenet4 = Fusion(f, skip=False)
        self.output_conv1 = nn.Conv2d(f, f // 2, 3, padding=1)
        self.output_conv2 = self.final(f // 2, 2 if cfg.dual else 1)
        if not cfg.dual:
            self.sky_output_conv2 = self.final(f // 2, 1)
        if rays:
            # The ray branch of the dual DPT (dualdpt.py): its own fusion chain; of its per-level heads only the last one is used,
            # as in the release (all four are built so the checkpoint's names load).
            self.refinenet1_aux, self.refinenet2_aux, self.refinenet3_aux = Fusion(f), Fusion(f), Fusion(f)
            self.refinenet4_aux = Fusion(f, skip=False)
            self.output_conv1_aux = nn.ModuleList(nn.Sequential(
                nn.Conv2d(f, f // 2, 3, padding=1), nn.Conv2d(f // 2, f, 3, padding=1), nn.Conv2d(f, f // 2, 3, padding=1),
                nn.Conv2d(f // 2, f, 3, padding=1), nn.Conv2d(f, f // 2, 3, padding=1)) for _ in range(AUX_LEVELS))
            self.output_conv2_aux = nn.ModuleList(nn.Sequential(
                nn.Conv2d(f // 2, RAY_CHANNELS, 3, padding=1), Permute(0, 2, 3, 1), nn.LayerNorm(RAY_CHANNELS), Permute(0, 3, 1, 2),
                nn.ReLU(), nn.Conv2d(RAY_CHANNELS, 7, 1)) for _ in range(AUX_LEVELS))

    @staticmethod
    def final(c: int, out: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(c, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, out, 1))


class Head(nn.Module):
    def __init__(self, cfg: Config, rays: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.dual:
            self.norm = nn.LayerNorm(cfg.head_in)
        oc = cfg.out_channels
        self.projects = nn.ModuleList(nn.Conv2d(cfg.head_in, c, 1) for c in oc)
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(oc[0], oc[0], 4, stride=4), nn.ConvTranspose2d(oc[1], oc[1], 2, stride=2),
            nn.Identity(), nn.Conv2d(oc[3], oc[3], 3, stride=2, padding=1)])
        self.scratch = Scratch(cfg, rays)
        self.rays = rays

    def forward(self, feats: list[torch.Tensor], height: int, width: int) -> dict[str, torch.Tensor]:
        cfg, s = self.cfg, self.scratch
        gh, gw = height // PATCH, width // PATCH
        levels = []
        for i, f in enumerate(feats):
            if cfg.dual:
                f = self.norm(f)
            x = self.projects[i](f.transpose(1, 2).reshape(f.shape[0], -1, gh, gw))
            if cfg.dual:
                x = add_uv(x, width / height)
            levels.append(self.resize_layers[i](x))
        l1, l2, l3, l4 = (getattr(s, f"layer{i}_rn")(x) for i, x in enumerate(levels, 1))
        x = s.refinenet4(l4, size=l3.shape[-2:])
        x = s.refinenet3(x, l3, size=l2.shape[-2:])
        x = s.refinenet2(x, l2, size=l1.shape[-2:])
        x = s.output_conv1(s.refinenet1(x, l1))
        x = F.interpolate(x, size=(gh * PATCH, gw * PATCH), mode="bilinear", align_corners=True)
        if cfg.dual:
            x = add_uv(x, width / height)
        logits = s.output_conv2(x)
        out = {"depth": logits[:, 0].exp()}
        if cfg.dual:
            out["confidence"] = logits[:, 1].exp() + 1.0
        else:
            out["sky"] = F.relu(s.sky_output_conv2(x))[:, 0]
        if self.rays:
            a = s.refinenet4_aux(l4, size=l3.shape[-2:])
            a = s.refinenet3_aux(a, l3, size=l2.shape[-2:])
            a = s.refinenet2_aux(a, l2, size=l1.shape[-2:])
            a = add_uv(s.output_conv1_aux[-1](s.refinenet1_aux(a, l1)), width / height)
            r = s.output_conv2_aux[-1](a).permute(0, 2, 3, 1)
            out["ray"], out["ray_confidence"] = r[..., :6], r[..., 6].exp() + 1.0
        return out


class CameraDec(nn.Module):
    """The camera decoder (cam_dec.py): the last layer's camera token -> translation, x y z w quaternion and two fields of view."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU())
        self.fc_t = nn.Linear(dim, 3)
        self.fc_qvec = nn.Linear(dim, 4)
        self.fc_fov = nn.Sequential(nn.Linear(dim, 2), nn.ReLU())

    def forward(self, token: torch.Tensor) -> torch.Tensor:
        b, s = token.shape[:2]
        f = self.backbone(token.reshape(b * s, -1)).float()
        return torch.cat((self.fc_t(f), self.fc_qvec(f), self.fc_fov(f)), dim=-1).reshape(b, s, 9)


HEAD_CHUNK = 8  # views per head run, as the release's DualDPT chunks them


class DepthAnything3(nn.Module):
    def __init__(self, cfg: Config, views: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        if views and not cfg.dual:
            raise ValueError("only the multi-view variants (dual head) solve cameras")
        self.backbone = Pretrained(cfg)
        self.head = Head(cfg, rays=views)
        if views:
            self.cam_dec = CameraDec(cfg.head_in)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """`x`: `[B, 3, H, W]` ImageNet-normalised, H and W multiples of 14 -> depth (and confidence or sky) `[B, H, W]`."""
        return self.head(self.backbone.pretrained.features(x), x.shape[-2], x.shape[-1])

    def views(self, x: torch.Tensor, *, reference: str = "saddle_balanced", pose: str = "camera", autocast: torch.dtype | None = None,
              check=None) -> dict[str, torch.Tensor]:
        """Views of one scene `[B, S, 3, H, W]` (ImageNet-normalised, H and W multiples of 14) -> per view `depth` and `confidence`
        `[B, S, H, W]`, `extrinsics` world to camera `[B, S, 3, 4]` and `intrinsics` `[B, S, 3, 3]` in pixels of the input,
        in the reference view's frame. `pose` "camera" reads the camera decoder (the release's default), "rays" solves the
        cameras from the ray branch. `autocast`: the backbone's reduced precision on CUDA (the release uses bfloat16); the heads run
        in float32, as there."""
        from graft_control.preprocess import da3_cameras

        if not hasattr(self, "cam_dec"):
            raise ValueError("this network was built for single pictures (views=False)")
        if pose not in ("camera", "rays"):
            raise ValueError(f"pose must be 'camera' or 'rays', got {pose!r}")
        b, s, _, h, w = x.shape
        with torch.autocast(device_type=x.device.type, dtype=autocast or torch.bfloat16, enabled=autocast is not None):
            feats, token = self.backbone.pretrained.views(x, reference)
        feats, token = [f.float().flatten(0, 1) for f in feats], token.float()
        outs = []
        for i in range(0, b * s, HEAD_CHUNK):
            if check is not None:
                check()
            outs.append(self.head([f[i:i + HEAD_CHUNK] for f in feats], h, w))
        out = {k: torch.cat([o[k] for o in outs]).reshape(b, s, *outs[0][k].shape[1:]) for k in outs[0]}
        if pose == "camera":
            out["extrinsics"], out["intrinsics"] = da3_cameras.pose_encoding_to_cameras(self.cam_dec(token), h, w)
        else:
            out["extrinsics"], out["intrinsics"] = da3_cameras.rays_to_cameras(out["ray"], out["ray_confidence"], h, w)
        return out


def strip_prefix(keys):
    """Checkpoint keys (any mapping or iterable keyed by name) without the leading `model.`."""
    return {(k[6:] if k.startswith("model.") else k): k for k in keys}


def is_unused(key: str, views: bool = False) -> bool:
    """Tensors the network does not build: for single pictures the camera encoder/decoder and the ray branch, for views the camera
    encoder (cameras given as input are not offered)."""
    if views:
        return key.startswith(VIEWS_UNUSED_PREFIXES)
    return key.startswith(UNUSED_PREFIXES) or any(p in key for p in UNUSED_PARTS)


def fill_shared(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The ray branch's shared LayerNorm under each of its four names (the release's file keeps it once)."""
    out = dict(state)
    for key in [k for k in state if k.startswith(SHARED_AUX_NORM)]:
        for level in range(1, AUX_LEVELS):
            out.setdefault(key.replace(".output_conv2_aux.0.", f".output_conv2_aux.{level}."), state[key])
    return out
