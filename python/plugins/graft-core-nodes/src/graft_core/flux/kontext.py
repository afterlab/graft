"""FLUX.1 Kontext dev: in-context image editing.

The reference image is VAE-encoded like any FLUX latent, packed into tokens and appended to the image tokens
of the transformer's joint sequence with ids `(1, row, col)` (the first id column of the target tokens is 0).
Only the target tokens are read back from the output. The preferred resolutions are the ones Kontext was
trained on (diffusers `PREFERRED_KONTEXT_RESOLUTIONS`, Apache-2.0); a reference is scaled to the one nearest
in aspect ratio, as the pipeline does, before it is encoded.
"""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_core.flux.sampling import image_ids, pack
from graft_core.image.scale import resize_image
from graft_core.image.tensors import rgb_of

REFERENCE_KEY = "reference_latents"

PREFERRED_RESOLUTIONS = [
    (672, 1568), (688, 1504), (720, 1456), (752, 1392), (800, 1328), (832, 1248), (880, 1184), (944, 1104),
    (1024, 1024), (1104, 944), (1184, 880), (1248, 832), (1328, 800), (1392, 752), (1456, 720), (1504, 688), (1568, 672),
]


def preferred_size(width: int, height: int) -> tuple[int, int]:
    """`(width, height)` of the preferred resolution closest in aspect ratio to the image."""
    ratio = width / height
    best = min(PREFERRED_RESOLUTIONS, key=lambda wh: abs(ratio - wh[0] / wh[1]))
    return best


def reference_tokens(refs: torch.Tensor, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed tokens `[batch, n, 64]` and ids `[n, 3]` (first column 1) of a reference latent `[b, 16, h, w]`."""
    if refs.shape[0] != batch:
        refs = refs.expand(batch, *refs.shape[1:]) if refs.shape[0] == 1 else refs[:1].expand(batch, *refs.shape[1:])
    ids = image_ids(refs.shape[-2], refs.shape[-1])
    ids[:, 0] = 1
    return pack(refs), ids


def with_reference(x_in: torch.Tensor, refs: torch.Tensor | None):
    """Image tokens, ids and the target token count for a call: the target tokens, then the reference's."""
    nb, _, h, w = x_in.shape
    tokens, ids = pack(x_in), image_ids(h, w)
    count = tokens.shape[1]
    if refs is not None:
        r_tokens, r_ids = reference_tokens(refs.to(tokens.device, tokens.dtype), nb)
        tokens, ids = torch.cat([tokens, r_tokens], dim=1), torch.cat([ids, r_ids.to(ids.device)], dim=0)
    return tokens, ids, count


@g.node(
    id="FluxKontextImageScale",
    version="1.0",
    title="Scale image for FLUX.1 Kontext",
    category="image/transform",
    keywords=["FluxKontextImageScale", "kontext resolution", "kontext preferred size"],
    description="Scale an image to the Kontext training resolution closest to its aspect ratio (Lanczos), so the "
                "reference encodes at a size the model knows.",
    inputs=[In("image", "Image")],
    outputs=[Out("image", "Image")],
    device="cpu",
    comfy=g.comfy("FluxKontextImageScale", inputs={}, outputs=["image"], widgets=[]),
)
def flux_kontext_image_scale(ctx: g.Context, *, image) -> dict:
    src = rgb_of(image)
    w, h = preferred_size(src.shape[2], src.shape[1])
    return {"image": g.ImageValue(resize_image(src, w, h, "lanczos"))}


@g.node(
    id="FluxKontextReference",
    references=g.refs.slots(picture=["latent"], latent="latent", words={"picture": "image {n}"}, most={"picture": 1},
                            size=g.refs.sized("FluxKontextImageScale")),
    version="1.0",
    title="FLUX.1 Kontext reference",
    category="conditioning/guidance",
    keywords=["ReferenceLatent", "kontext reference", "edit reference", "FluxKontextMultiReferenceLatentMethod"],
    description="Attach the VAE-encoded image a FLUX.1 Kontext dev edit starts from. Its tokens join the sequence "
                "the transformer attends to; the output keeps the target's size. Use guidance 2.5. "
                "Other edit models take Reference latent.",
    inputs=[
        In("conditioning", "Conditioning<flux1>"),
        In("latent", "Latent<flux1>", description="The encoded reference image (VAE Encode)."),
    ],
    outputs=[Out("conditioning", "Conditioning<flux1>")],
    device="cpu",
    comfy=g.comfy("ReferenceLatent", inputs={}, outputs=["conditioning"], widgets=[]),
)
def flux_kontext_reference(ctx: g.Context, *, conditioning: g.ConditioningValue, latent: g.LatentValue) -> dict:
    samples = latent.samples
    if samples.ndim != 4 or samples.shape[1] != 16 or samples.shape[-1] % 2 or samples.shape[-2] % 2:
        raise g.UserError(f"the reference latent must be [B, 16, H, W] with even sides, got {tuple(samples.shape)}")
    entries = [g.CondEntry(cross_attn=e.cross_attn, pooled=e.pooled, extras={**e.extras, REFERENCE_KEY: samples}) for e in conditioning.entries]
    return {"conditioning": g.ConditioningValue(arch=conditioning.arch, entries=entries)}
