"""One paint run: reference latent and DINOv2 tokens of the image prompt, geometry latents of the views, the denoising loop,
and the decoded albedo and metallic-roughness views."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import graft as g
import numpy as np
import torch
import torch.nn as nn

from graft_3d.hunyuan3d.paint.config import VAE_SCALE, Conventions
from graft_3d.hunyuan3d.paint.sampler import sample
from graft_3d.hunyuan3d.paint.unet import PaintNet, PaintState
from graft_3d.hunyuan3d.paint.views import PaintViews, voxel_indices

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def reference_image(image: torch.Tensor, alpha: torch.Tensor | None, size: int, border_ratio: float = 0.1) -> torch.Tensor:
    """[size, size, 3] 0..1: the object (alpha > 0.5) cropped, centred on white with a border, resized."""
    from PIL import Image

    rgb = image.clamp(0, 1).float().cpu().numpy()
    h, w = rgb.shape[:2]
    a = np.ones((h, w), np.float32) if alpha is None else alpha.clamp(0, 1).float().cpu().numpy()
    ys, xs = np.nonzero(a > 0.5)
    if xs.size == 0:
        raise g.UserError("the mask leaves nothing of the object (no pixel above 0.5); check mask_is or remove the background first")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb, a = rgb[y0:y1, x0:x1], a[y0:y1, x0:x1]
    comp = rgb * a[..., None] + (1 - a[..., None])
    oh, ow = comp.shape[:2]
    inner = max(1, round(size * (1 - border_ratio)))
    s = inner / max(oh, ow)
    nh, nw = max(1, round(oh * s)), max(1, round(ow * s))
    obj = Image.fromarray((comp * 255 + 0.5).astype(np.uint8), "RGB").resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(obj, ((size - nw) // 2, (size - nh) // 2))
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255)


@torch.no_grad()
def dino_features(model: nn.Module, image: torch.Tensor, conv: Conventions) -> torch.Tensor:
    """[1, T, C] DINOv2 last hidden states (after the final norm) of a [H, W, 3] 0..1 image; T = 1 with dino_tokens = cls."""
    p = next(model.parameters())
    x = image.permute(2, 0, 1)[None].float()
    x = torch.nn.functional.interpolate(x, size=(conv.dino_size, conv.dino_size), mode="bicubic", align_corners=False, antialias=True)
    x = (x.clamp(0, 1) - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
    out = model(pixel_values=x.to(p.device, p.dtype)).last_hidden_state.float()
    return out[:, :1] if conv.dino_tokens == "cls" else out


@torch.no_grad()
def encode(vae: nn.Module, images: torch.Tensor, chunk: int = 4) -> torch.Tensor:
    """[N, 4, h, w] scaled latents (posterior mean) of [N, H, W, 3] 0..1 images."""
    p = next(vae.parameters())
    out = []
    for i in range(0, images.shape[0], chunk):
        x = images[i:i + chunk].permute(0, 3, 1, 2).to(p.device, p.dtype) * 2.0 - 1.0
        out.append(vae.encode(x).latent_dist.mode().float() * VAE_SCALE)
    return torch.cat(out)


@torch.no_grad()
def decode(vae: nn.Module, latents: torch.Tensor, chunk: int = 4) -> torch.Tensor:
    """[N, H, W, 3] 0..1 images of scaled latents."""
    p = next(vae.parameters())
    out = []
    for i in range(0, latents.shape[0], chunk):
        x = vae.decode((latents[i:i + chunk] / VAE_SCALE).to(p.device, p.dtype)).sample.float()
        out.append(((x + 1.0) * 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu())
    return torch.cat(out)


def gltf_metallic_roughness(images: torch.Tensor) -> torch.Tensor:
    """The model's metallic-roughness views (red metallic, green roughness, blue empty) in glTF packing (green roughness, blue
    metallic; red, the occlusion of packed textures, at 1)."""
    return torch.stack([torch.ones_like(images[..., 0]), images[..., 1], images[..., 0]], dim=-1)


def geometry(vae: nn.Module, views: PaintViews, conv: Conventions) -> torch.Tensor:
    """[N, 8, h, w] the normal and position latents in the convention's order."""
    normal, position = encode(vae, views.normal), encode(vae, views.position)
    return torch.cat([normal, position] if conv.cond_order == "normal_position" else [position, normal], dim=1)


def voxels(views: PaintViews, side: int, conv: Conventions, levels: int = 4) -> dict[int, torch.Tensor]:
    return {(side >> k) ** 2: voxel_indices(views.points, views.mask, side >> k, conv.rope_cells) for k in range(levels) if side >> k > 0}


class Conditions:
    """The positive and negative inputs of one paint run (reference features, projected DINOv2 tokens)."""

    def __init__(self, net: PaintNet, ref_latent: torch.Tensor, dino: torch.Tensor, conv: Conventions) -> None:
        self.conv = conv
        self.ref_pos = net.reference(ref_latent, conv)
        self.dino_pos = net.project_dino(dino)
        if conv.negative == "zero":
            self.ref_neg = net.reference(torch.zeros_like(ref_latent), conv)
            self.dino_neg = net.project_dino(torch.zeros_like(dino))
        else:
            self.ref_neg, self.dino_neg = None, None

    def state(self, positive: bool, views: int, materials: int, vox: dict[int, torch.Tensor]) -> PaintState:
        if positive:
            return PaintState(views=views, materials=materials, ref=self.ref_pos, dino=self.dino_pos, voxels=vox, conv=self.conv)
        if self.conv.negative == "zero":
            return PaintState(views=views, materials=materials, ref=self.ref_neg, dino=self.dino_neg, voxels=vox, conv=self.conv)
        return PaintState(views=views, materials=materials, ref=None, dino=None, voxels=vox, use_ref=False, conv=self.conv)


def model_fn(net: PaintNet, geo: torch.Tensor, conds: Conditions, vox: dict[int, torch.Tensor], materials: int = 2) -> Callable:
    views = geo.shape[0]
    geo_rows = geo.unsqueeze(0).expand(materials, -1, -1, -1, -1).reshape(materials * views, *geo.shape[1:])

    def call(x: torch.Tensor, t: int, positive: bool) -> torch.Tensor:
        p = next(net.parameters())
        inp = torch.cat([x.to(p.device), geo_rows.to(p.device)], dim=1)
        ts = torch.full((inp.shape[0],), float(t), device=p.device)
        return net(inp, ts, conds.state(positive, views, materials, vox))

    return call


def paint(net: PaintNet, geo: torch.Tensor, views: PaintViews, ref_latent: torch.Tensor, dino: torch.Tensor, noise: torch.Tensor,
          scheduler: dict[str, Any], conv: Conventions, *, steps: int, guidance: float,
          on_step: Callable[[int, torch.Tensor], None] | None = None) -> torch.Tensor:
    """[2, N, 4, h, w] latents of the albedo and metallic-roughness views from the views' geometry latents `geo`."""
    side = geo.shape[-1]
    vox = {k: v.to(next(net.parameters()).device) for k, v in voxels(views, side, conv).items()}
    conds = Conditions(net, ref_latent, dino, conv)
    x = sample(model_fn(net, geo, conds, vox), noise, scheduler, steps=steps, guidance=guidance, on_step=on_step)
    return x.view(2, views.count, *x.shape[1:])
