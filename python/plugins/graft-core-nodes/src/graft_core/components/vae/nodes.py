"""Wan-family VAE declarations and the alpha nodes.

Header rules: the original-layout Wan 2.1 / Qwen-Image VAE, the RGBA Qwen-Image-Layered VAE, the Qwen-Image 2.1 VAE and
the Wan 2.2 VAE (48 channels, 2x2-folded RGB: 12 channels at the network's ends) are `vae` files (full files can encode, decoder-only ones cannot); the built-in rules do not know them.

VAEEncodeAlpha / VAEDecodeAlpha carry transparency through an RGBA VAE as an Image plus a Mask (the alpha convention:
straight RGB, alpha 1 = opaque). The plain VAE nodes take and give RGB: an RGB image encodes as opaque and the decoded
alpha is dropped.
"""

from __future__ import annotations

import graft as g
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.components.vae import wan
from graft_core.latent.size import crop_input, crop_to as crop_back

_FULL = ["encoder"]
for _arch, _title, _z, _img, _kt in (("qwen_image", "Wan 2.1 / Qwen-Image VAE", 16, 3, 3),
                                      ("qwen_image.layered", "Qwen-Image-Layered RGBA VAE", 16, 4, 3),
                                      ("qwen_image21", "Qwen-Image 2.1 RGBA VAE", 64, 4, 1),
                                      ("wan22", "Wan 2.2 VAE", 48, 12, 3)):
    _decoder = [{"name": "decoder.conv1.weight", "shape": [None, _z, _kt, 3, 3]},
                {"name": "decoder.head.2.weight", "shape": [_img, None, _kt, 3, 3]},
                {"name": "conv2.weight", "shape": [_z, _z, 1, 1, 1]}]
    g.model_rule("vae", arch=_arch, capabilities=_FULL, description=_title,
                 tensors=[*_decoder, {"name": "encoder.conv1.weight", "shape": [None, _img, _kt, 3, 3]},
                          {"name": "conv1.weight", "shape": [_z * 2, _z * 2, 1, 1, 1]}])
    g.model_rule("vae", arch=_arch, description=f"{_title} (decoder only)", tensors=_decoder)


def _rgba_vae(vae: g.ModelHandle) -> None:
    if vae.descriptor.get("vae") not in ("wan21", "qwen21") or vae.descriptor.get("image_channels") != 4:
        raise g.UserError("this VAE has no alpha channel: use VAE encode / VAE decode (RGBA VAEs: Qwen-Image-Layered, Qwen-Image 2.1)")


@g.node(
    id="VAEEncodeAlpha",
    version="1.0",
    title="VAE encode with alpha",
    category="latent/vae",
    keywords=["encode rgba", "transparent image to latent", "alpha", "layered"],
    description="Encode an image and its alpha with an RGBA VAE (Qwen-Image-Layered, Qwen-Image 2.1). Alpha is a mask with "
                "1 = opaque; without one the image is opaque. Sides are cropped to the VAE's multiple.",
    type_params={"A": g.arch()},
    inputs=[
        In("vae", "Vae<A>", label="VAE", requires=["encoder"]),
        In("image", "Image"),
        In("alpha", "Mask", optional=True, description="1 = opaque, 0 = transparent (resized to the image if it differs)."),
    ],
    outputs=[Out("latent", "Latent<A>")],
    device="gpu",
    models=["vae"],
)
def vae_encode_alpha(ctx: g.Context, *, vae: g.ModelHandle, image: g.ImageValue, alpha: g.MaskValue | None = None) -> dict:
    _rgba_vae(vae)
    rgb = image.tensor[..., :3].permute(0, 3, 1, 2).float()
    b, _, h, w = rgb.shape
    if alpha is None:
        a = torch.ones(b, 1, h, w)
    else:
        a = alpha.tensor.float().reshape(-1, 1, *alpha.tensor.shape[-2:])
        if tuple(a.shape[-2:]) != (h, w):
            a = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
        if a.shape[0] not in (1, b):
            raise g.UserError(f"the alpha mask has {a.shape[0]} items, the image {b}")
        a = a.expand(b, 1, h, w)
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry):
        samples = wan.encode(entry.module, torch.cat([rgb, a.clamp(0, 1)], dim=1).contiguous(), check=ctx.check_cancelled,
                             memory_mode=ctx.memory_mode)
    return {"latent": g.LatentValue(samples=samples, arch=vae.arch)}


@g.node(
    id="VAEDecodeAlpha",
    version="1.1",
    title="VAE decode with alpha",
    category="latent/vae",
    keywords=["decode rgba", "latent to transparent image", "alpha", "layered"],
    description="Decode a latent with an RGBA VAE (Qwen-Image-Layered, Qwen-Image 2.1) into an image and its alpha "
                "(a mask with 1 = opaque).",
    type_params={"A": g.arch()},
    inputs=[In("vae", "Vae<A>", label="VAE"), In("latent", "Latent<A>"), crop_input()],
    outputs=[Out("image", "Image"), Out("alpha", "Mask")],
    device="gpu",
    models=["vae"],
)
def vae_decode_alpha(ctx: g.Context, *, vae: g.ModelHandle, latent: g.LatentValue, crop_to: str = "") -> dict:
    _rgba_vae(vae)
    if latent.samples.dim() != 4:
        raise g.UserError("VAE decode with alpha takes image latents [B, C, h, w]")
    entry = ctx.models.materialize(vae)
    with ctx.models.use(entry, workspace=wan.workspace(tuple(latent.samples.shape), entry.module)):  # else a model at rest leaves it tiles
        rgba = wan.decode_all(entry.module, latent.samples, check=ctx.check_cancelled, memory_mode=ctx.memory_mode)
    rgba = crop_back(ctx, rgba, crop_to, vae.arch)
    return {"image": g.ImageValue(tensor=rgba[:, :3].permute(0, 2, 3, 1).contiguous()), "alpha": g.MaskValue(rgba[:, 3].contiguous())}
