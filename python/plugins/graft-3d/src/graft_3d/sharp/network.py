"""Apple Sharp's network: a DINOv2-L/16 ViT in a sliding pyramid encoder (Depth Pro's SPN), a two-layer monodepth decoder and a
Gaussian decoder whose deltas move two layers of base Gaussians laid on the predicted depth.

Adapted from apple/ml-sharp (Apple sample code licence, Copyright (C) 2025 Apple Inc.; see SOURCE.md): `models/predictor.py`,
`initializer.py`, `composer.py`, `gaussian_decoder.py`, `heads.py`, `monodepth.py`, `blocks.py`, `encoders/spn_encoder.py`,
`decoders/multires_conv_decoder.py` and the unprojection of `utils/gaussians.py`. The ViT is timm's VisionTransformer as ml-sharp
builds it (Apache-2.0), written out here. Module names follow the release, so its checkpoint loads as it is. Left out: training
paths, gradient checkpointing, the depth alignment network (used only with a ground-truth depth, which inference does not have) and
the two ViT classification heads (never used).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

INTERNAL = 1536  # the release's internal resolution (predict.py)
DELTA_XY, DELTA_Z, DELTA_COLOR = 0.001, 0.001, 0.1  # params.DeltaFactor (opacity, scale and quaternion factors are 1)
MAX_SCALE = 10.0  # params.PredictorParams.max_scale (min_scale 0)


@dataclass
class SharpConfig:
    """The release's sizes (PredictorParams with the dinov2l16_384 preset); the tests use small ones."""

    embed_dim: int = 1024
    depth: int = 24
    num_heads: int = 16
    patch_size: int = 16
    vit_size: int = 384  # the ViT's input side; the network's input is 4 times it
    hooks: tuple[int, int, int, int] = (5, 11, 17, 23)
    encoder_dims: tuple[int, int, int, int] = (256, 512, 1024, 1024)
    mono_dim: int = 256
    gauss_dim: int = 128
    gauss_out: int = 32
    norm_groups: int = 8
    layers: int = 2

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "SharpConfig":
        return cls(**{**d, "hooks": tuple(d["hooks"]), "encoder_dims": tuple(d["encoder_dims"])})

    @property
    def resolution(self) -> int:
        return 4 * self.vit_size


# timm's VisionTransformer as ml-sharp configures it: class token, learned positions, LayerScale, LayerNorm eps 1e-6.
class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), 1e-5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, dim: int, patch: int):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class ViT(nn.Module):
    def __init__(self, cfg: SharpConfig, hooks: tuple[int, ...] = ()):
        super().__init__()
        self.grid = cfg.vit_size // cfg.patch_size
        self.hooks = hooks
        self.patch_embed = PatchEmbed(cfg.embed_dim, cfg.patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid**2 + 1, cfg.embed_dim))
        self.blocks = nn.ModuleList(Block(cfg.embed_dim, cfg.num_heads) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.embed_dim, eps=1e-6)

    def grid_of(self, tokens: torch.Tensor) -> torch.Tensor:
        """Tokens without the class token as a [B, C, grid, grid] map (TimmViT.reshape_feature)."""
        b, _, c = tokens.shape
        return tokens[:, 1:].reshape(b, self.grid, self.grid, c).permute(0, 3, 1, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        hooked = {}
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in self.hooks:
                hooked[i] = x
        return self.grid_of(self.norm(x)), hooked


def project_upsample(dim_in: int, dim_out: int, layers: int, dim_mid: int | None = None) -> nn.Sequential:
    """A 1x1 projection, then `layers` 2x transposed convolutions (spn_encoder._create_project_upsample_block)."""
    dim_mid = dim_out if dim_mid is None else dim_mid
    blocks: list[nn.Module] = [nn.Conv2d(dim_in, dim_mid, 1, bias=False)]
    blocks += [nn.ConvTranspose2d(dim_mid if i == 0 else dim_out, dim_out, 2, 2, bias=False) for i in range(layers)]
    return nn.Sequential(*blocks)


def split(image: torch.Tensor, overlap: float, patch: int) -> torch.Tensor:
    """Overlapping square patches of a square picture, row by row, stacked on the batch."""
    stride = int(patch * (1 - overlap))
    steps = int(math.ceil((image.shape[-1] - patch) / stride)) + 1
    return torch.cat([image[..., j * stride:j * stride + patch, i * stride:i * stride + patch] for j in range(steps) for i in range(steps)])


def merge(patches: torch.Tensor, batch: int, padding: int) -> torch.Tensor:
    """The patches of `split` back into one map, each cut by `padding` where it meets another."""
    steps = int(math.sqrt(patches.shape[0] // batch))
    rows = []
    for j in range(steps):
        row = []
        for i in range(steps):
            p = patches[batch * (j * steps + i):batch * (j * steps + i + 1)]
            if padding:
                p = p[..., padding if j else 0:p.shape[-2] - (padding if j < steps - 1 else 0),
                      padding if i else 0:p.shape[-1] - (padding if i < steps - 1 else 0)]
            row.append(p)
        rows.append(torch.cat(row, dim=-1))
    return torch.cat(rows, dim=-2)


class SlidingPyramidNetwork(nn.Module):
    """Depth Pro's encoder: 5x5 patches of the full picture, 3x3 of the half and the quarter itself through one ViT, the quarter
    through a second ViT, merged into five maps from 1/2 to 1/32 of the input."""

    def __init__(self, cfg: SharpConfig):
        super().__init__()
        dims = (cfg.mono_dim, *cfg.encoder_dims)
        self.dims_encoder = list(dims)
        self.vit_size = cfg.vit_size
        self.patch_encoder = ViT(cfg, cfg.hooks)
        self.image_encoder = ViT(cfg)
        self.hooks = cfg.hooks
        e = cfg.embed_dim
        self.upsample_latent0 = project_upsample(e, dims[0], 3, dims[1])
        self.upsample_latent1 = project_upsample(e, dims[1], 2)
        self.upsample0 = project_upsample(e, dims[2], 1)
        self.upsample1 = project_upsample(e, dims[3], 1)
        self.upsample2 = project_upsample(e, dims[4], 1)
        self.upsample_lowres = nn.ConvTranspose2d(e, dims[4], 2, 2)
        self.fuse_lowres = nn.Conv2d(2 * dims[4], dims[4], 1)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        b = x.shape[0]
        x1 = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
        x2 = F.interpolate(x, scale_factor=0.25, mode="bilinear", align_corners=False)
        p0 = split(x, 0.25, self.vit_size)
        p1 = split(x1, 0.5, self.vit_size)
        enc, hooked = self.patch_encoder(torch.cat([p0, p1, x2]))
        n0 = p0.shape[0]
        latent0 = merge(self.patch_encoder.grid_of(hooked[self.hooks[0]])[:n0], b, 3)
        latent1 = merge(self.patch_encoder.grid_of(hooked[self.hooks[1]])[:n0], b, 3)
        e0, e1, e2 = torch.split(enc, [n0, p1.shape[0], x2.shape[0]])
        f0, f1 = merge(e0, b, 3), merge(e1, b, 6)
        lowres, _ = self.image_encoder(x2)
        f2 = self.upsample2(e2)
        lowres = self.fuse_lowres(torch.cat([f2, self.upsample_lowres(lowres)], dim=1))
        return [self.upsample_latent0(latent0), self.upsample_latent1(latent1), self.upsample0(f0), self.upsample1(f1), lowres]


class Residual(nn.Module):
    """blocks.ResidualBlock: x (or its 1x1 shortcut) + residual(x)."""

    def __init__(self, residual: nn.Module, shortcut: nn.Module | None = None):
        super().__init__()
        self.residual = residual
        self.shortcut = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x if self.shortcut is None else self.shortcut(x)) + self.residual(x)


def norm_residual(dim: int, hidden: int, groups: int) -> Residual:
    """blocks.residual_block_2d with group norm: (GroupNorm, ReLU, 3x3 conv) twice."""
    return Residual(nn.Sequential(nn.GroupNorm(groups, dim), nn.ReLU(), nn.Conv2d(dim, hidden, 3, padding=1),
                                  nn.GroupNorm(groups, hidden), nn.ReLU(), nn.Conv2d(hidden, dim, 3, padding=1)))


def plain_residual(dim: int) -> Residual:
    return Residual(nn.Sequential(nn.ReLU(), nn.Conv2d(dim, dim, 3, padding=1), nn.ReLU(), nn.Conv2d(dim, dim, 3, padding=1)))


class Fusion(nn.Module):
    """blocks.FeatureFusionBlock2d: (x0 + resnet1(x1)), resnet2, an optional 2x transposed convolution, a 1x1 output."""

    def __init__(self, dim: int, dim_out: int | None = None, upsample: bool = False):
        super().__init__()
        self.resnet1 = plain_residual(dim)
        self.resnet2 = plain_residual(dim)
        self.deconv = nn.ConvTranspose2d(dim, dim, 2, 2, bias=False) if upsample else nn.Sequential()
        self.out_conv = nn.Conv2d(dim, dim if dim_out is None else dim_out, 1)

    def forward(self, x0: torch.Tensor, x1: torch.Tensor | None = None) -> torch.Tensor:
        x = x0 if x1 is None else x0 + self.resnet1(x1)
        return self.out_conv(self.deconv(self.resnet2(x)))


class MultiresConvDecoder(nn.Module):
    """Fuses the encoder maps from the coarsest to the finest, each brought to its width by a convolution."""

    def __init__(self, dims_encoder: list[int], dim: int):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(dims_encoder[0], dim, 1, bias=False) if dims_encoder[0] != dim else nn.Identity()]
                                   + [nn.Conv2d(d, dim, 3, padding=1, bias=False) for d in dims_encoder[1:]])
        self.fusions = nn.ModuleList(Fusion(dim, upsample=i != 0) for i in range(len(dims_encoder)))

    def forward(self, maps: list[torch.Tensor]) -> torch.Tensor:
        x = self.fusions[-1](self.convs[-1](maps[-1]))
        for i in range(len(maps) - 2, -1, -1):
            x = self.fusions[i](x, self.convs[i](maps[i]))
        return x


class MonodepthPredictor(nn.Module):
    def __init__(self, cfg: SharpConfig):
        super().__init__()
        self.encoder = SlidingPyramidNetwork(cfg)
        self.decoder = MultiresConvDecoder(self.encoder.dims_encoder, cfg.mono_dim)
        d = cfg.mono_dim
        self.head = nn.Sequential(nn.Conv2d(d, d // 2, 3, padding=1), nn.ConvTranspose2d(d // 2, d // 2, 2, 2),
                                  nn.Conv2d(d // 2, 32, 3, padding=1), nn.ReLU(True), nn.Conv2d(32, cfg.layers, 1), nn.ReLU())


class Monodepth(nn.Module):
    """monodepth.MonodepthWithEncodingAdaptor: the disparity of both layers and the encoder maps."""

    def __init__(self, cfg: SharpConfig):
        super().__init__()
        self.monodepth_predictor = MonodepthPredictor(cfg)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        p = self.monodepth_predictor
        maps = p.encoder(image * 2 - 1)
        return p.head(p.decoder(maps)), maps


class SkipConv(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.conv = nn.Conv2d(dim_in, dim_out, 2, 2)


class GaussianDecoder(nn.Module):
    """gaussian_decoder.GaussianDensePredictionTransformer at stride 2: the monodepth maps decoded again and fused with the picture
    and its disparity, then a texture and a geometry head."""

    def __init__(self, cfg: SharpConfig, dims_encoder: list[int]):
        super().__init__()
        d = cfg.gauss_dim
        self.decoder = MultiresConvDecoder(dims_encoder, d)
        self.image_encoder = SkipConv(3 + cfg.layers, d)
        self.fusion = Fusion(d)
        self.upsample = nn.Identity()
        self.texture_head = self._head(cfg)
        self.geometry_head = self._head(cfg)

    @staticmethod
    def _head(cfg: SharpConfig) -> nn.Sequential:
        d = cfg.gauss_dim
        return nn.Sequential(norm_residual(d, d // 2, cfg.norm_groups), norm_residual(d, d // 2, cfg.norm_groups), nn.ReLU(),
                             nn.Conv2d(d, cfg.gauss_out, 1), nn.ReLU())

    def forward(self, features_in: torch.Tensor, maps: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.fusion(self.upsample(self.decoder(maps)), self.image_encoder.conv(features_in))
        return self.texture_head(x), self.geometry_head(x)


class PredictionHead(nn.Module):
    def __init__(self, cfg: SharpConfig):
        super().__init__()
        self.layers = cfg.layers
        self.geometry_prediction_head = nn.Conv2d(cfg.gauss_out, 3 * cfg.layers, 1)
        self.texture_prediction_head = nn.Conv2d(cfg.gauss_out, 11 * cfg.layers, 1)

    def forward(self, texture: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        g = self.geometry_prediction_head(geometry).unflatten(1, (3, self.layers))
        t = self.texture_prediction_head(texture).unflatten(1, (11, self.layers))
        return torch.cat([g, t], dim=1)  # [B, 14, layers, H, W]: xyz, scales, quaternion, colour, opacity


def inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.log(x / (1.0 - x))


def inverse_softplus(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.clamp_min(eps)
    s = torch.sigmoid(-x)
    return x + torch.log(1.0 - s / (1.0 - s))


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp_min(0.04045) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(0.0031308) ** (1 / 2.4) - 0.055)


@dataclass
class NdcGaussians:
    """Gaussians as the network gives them, [B, N, ...]: centres (x and y in NDC times depth, depth), standard deviations, unnormalised
    quaternions (w, x, y, z), linear RGB colours and opacities."""

    means: torch.Tensor
    scales: torch.Tensor
    quats: torch.Tensor
    colors: torch.Tensor
    opacities: torch.Tensor


class Sharp(nn.Module):
    def __init__(self, cfg: SharpConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or SharpConfig()
        self.monodepth_model = Monodepth(cfg)
        self.feature_model = GaussianDecoder(cfg, self.monodepth_model.monodepth_predictor.encoder.dims_encoder)
        self.prediction_head = PredictionHead(cfg)

    def forward(self, image: torch.Tensor, disparity_factor: torch.Tensor) -> NdcGaussians:
        """`image` [B, 3, R, R] in 0..1 at the network's resolution; `disparity_factor` [B] = focal length / width of the photo."""
        disparity, maps = self.monodepth_model(image)
        depth = disparity_factor[:, None, None, None] / disparity.clamp(min=1e-4, max=1e4)
        base, features_in, global_scale = initialize(image, depth, self.cfg.layers)
        delta = self.prediction_head(*self.feature_model(features_in, maps))
        return compose(delta, base, global_scale)


# initializer.MultiLayerInitializer with the release's settings: stride 2, both layers on the surface (min pooling of the
# disparity), colours of the picture on every layer, depth normalised to a minimum of 1.
def initialize(image: torch.Tensor, depth: torch.Tensor, layers: int) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    b, _, h, w = depth.shape
    factor = 1.0 / (depth.flatten(1).min(dim=-1).values + 1e-6)
    depth = (depth * factor[:, None, None, None]).clamp(max=1e2)
    disparity = torch.cat([F.max_pool2d(1.0 / depth[:, :1], 2, 2), F.max_pool2d(1.0 / depth[:, 1:], 2, 2)], dim=1)[:, None]
    xx = 2 * torch.arange(1.0, w, 2, device=depth.device) / w - 1.0
    yy = 2 * torch.arange(1.0, h, 2, device=depth.device) / h - 1.0
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    colors = F.avg_pool2d(image, 2, 2)[:, :, None].repeat(1, 1, layers, 1, 1)
    base = {"x": gx.expand(b, 1, layers, *gx.shape), "y": gy.expand(b, 1, layers, *gy.shape), "inverse_z": disparity,
            "scales": (1.0 / disparity) * (4.0 / w), "colors": colors, "opacity": torch.tensor(min(1.0 / layers, 0.5), device=depth.device)}
    features_in = 2.0 * torch.cat([image, 1.0 / depth], dim=1) - 1.0
    return base, features_in, 1.0 / factor


def compose(delta: torch.Tensor, base: dict[str, torch.Tensor], global_scale: torch.Tensor) -> NdcGaussians:
    """composer.GaussianComposer: base values moved by the deltas through the release's activations."""
    x = base["x"] + DELTA_XY * delta[:, 0:1]
    y = base["y"] + DELTA_XY * delta[:, 1:2]
    z = 1.0 / (F.softplus(inverse_softplus(base["inverse_z"]) + DELTA_Z * delta[:, 2:3]) + 1e-3)
    means = torch.cat([z * x, z * y, z], dim=1)
    # The base scale follows the predicted depth; the scale activation is 1 with slope 1 at a zero delta.
    a, c = MAX_SCALE / (MAX_SCALE - 1), math.log((1.0 / MAX_SCALE) / (1 - 1.0 / MAX_SCALE))
    scales = base["scales"] * base["inverse_z"] * z * (MAX_SCALE * torch.sigmoid(a * delta[:, 3:6] + c))
    quats = torch.tensor([1.0, 0.0, 0.0, 0.0], device=delta.device)[None, :, None, None, None] + delta[:, 6:10]
    colors = srgb_to_linear(torch.sigmoid(inverse_sigmoid(base["colors"].clamp(0.01, 0.99)) + DELTA_COLOR * delta[:, 10:13]))
    opacity = base["opacity"]
    opacities = torch.sigmoid(torch.log(opacity / (1 - opacity)) + delta[:, 13])

    def flat(t: torch.Tensor) -> torch.Tensor:  # [B, C, L, H, W] -> [B, L*H*W, C]
        return t.permute(0, 2, 3, 4, 1).flatten(1, 3)

    g = global_scale[:, None, None]
    return NdcGaussians(flat(means) * g, flat(scales) * g, flat(quats), flat(colors), opacities.flatten(1, 3))


def unprojection(f_px: float, width: int, height: int, resolution: int) -> torch.Tensor:
    """The 4 x 4 matrix from the network's NDC space to metres in the photo's camera (OpenCV axes): the inverse of the NDC matrix times
    the intrinsics scaled to the internal resolution, principal point at the photo's centre (predict.py, gaussians.get_unprojection_matrix)."""
    k = torch.tensor([[f_px, 0, width / 2, 0], [0, f_px, height / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.float32)
    k[0] *= resolution / width
    k[1] *= resolution / height
    ndc = torch.tensor([[2.0 / resolution, 0, -1, 0], [0, 2.0 / resolution, -1, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.float32)
    return torch.linalg.inv(ndc @ k)


def rotations(quats: torch.Tensor) -> torch.Tensor:
    """Rotation matrices of (normalised) quaternions w, x, y, z."""
    w, x, y, z = torch.nn.functional.normalize(quats, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1).reshape(quats.shape[:-1] + (3, 3))


def quaternions(r: torch.Tensor) -> torch.Tensor:
    """Unit quaternions (w, x, y, z, w >= 0) of rotation matrices, from the largest of the four diagonal combinations."""
    m = r.reshape(-1, 3, 3)
    d0, d1, d2 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    sq = torch.stack([1 + d0 + d1 + d2, 1 + d0 - d1 - d2, 1 - d0 + d1 - d2, 1 - d0 - d1 + d2], dim=-1).clamp_min(0).sqrt()
    a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    e, f, h = m[:, 1, 0] + m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 2, 1] + m[:, 1, 2]
    cand = torch.stack([torch.stack([sq[:, 0] ** 2, a, b, c], -1), torch.stack([a, sq[:, 1] ** 2, e, f], -1),
                        torch.stack([b, e, sq[:, 2] ** 2, h], -1), torch.stack([c, f, h, sq[:, 3] ** 2], -1)], dim=1)
    cand = cand / (2 * sq.clamp_min(0.1))[..., None]
    q = cand[torch.arange(m.shape[0]), sq.argmax(-1)]
    q = torch.nn.functional.normalize(q * torch.where(q[:, :1] < 0, -1.0, 1.0), dim=-1)
    return q.reshape(r.shape[:-2] + (4,))


def to_metres(g: NdcGaussians, transform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The first batch item's Gaussians through the unprojection (gaussians.apply_transform): centres, and the covariances re-diagonalised
    in float64 into unit quaternions and standard deviations."""
    lin, off = transform[:3, :3].double(), transform[:3, 3].double()
    means = (g.means[0].double() @ lin.T + off).float()
    r = rotations(g.quats[0].double())
    m = r * g.scales[0].double()[:, None, :]
    cov = lin @ (m @ m.transpose(-1, -2)) @ lin.T
    values, vectors = torch.linalg.eigh(cov)
    vectors[torch.linalg.det(vectors) < 0, :, -1] *= -1  # a reflection is a rotation with its last axis turned round
    return means, quaternions(vectors).float(), values.clamp_min(0).sqrt().float()


@torch.no_grad()
def predict(net: Sharp, image: torch.Tensor, f_px: float) -> tuple[torch.Tensor, ...]:
    """One photo `[H, W, 3]` (0..1, sRGB) with its focal length in pixels -> centres in metres, unit quaternions, standard deviations,
    linear colours and opacities of its Gaussians, as predict.py: the photo stretched to the internal square with align_corners
    bilinear resampling, the disparity factor focal / width, the unprojection through the photo's own camera."""
    weight = next(net.parameters())
    device, dtype = weight.device, weight.dtype
    h, w = image.shape[:2]
    res = net.cfg.resolution
    x = F.interpolate(image.permute(2, 0, 1)[None].to(device, torch.float32), size=(res, res), mode="bilinear", align_corners=True)
    g = net(x.to(dtype), torch.tensor([f_px / w], device=device, dtype=dtype))
    g = NdcGaussians(*(t.float().cpu() for t in (g.means, g.scales, g.quats, g.colors, g.opacities)))
    means, quats, scales = to_metres(g, unprojection(f_px, w, h, res))
    return means, quats, scales, g.colors[0], g.opacities[0]
