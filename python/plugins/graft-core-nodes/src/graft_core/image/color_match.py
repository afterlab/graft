"""ColorMatch: move an image's colour statistics onto a reference's (mean and standard deviation, in RGB or Lab;
Monge-Kantorovich linear transport; per-channel histogram matching). Written from the published formulas."""

from __future__ import annotations

import graft as g
import torch
from graft import In, Out

from graft_core.image.tensors import broadcast_batch, compute_device, rgb_of

METHODS = ("mean_std", "reinhard_lab", "mkl", "histogram")
_EPS = 1e-6

# sRGB (D65) <-> CIE XYZ
_RGB2XYZ = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])


def srgb_to_lab(x: torch.Tensor) -> torch.Tensor:
    """`[..., 3]` sRGB in 0..1 to CIE L*a*b*."""
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(0.0) ** 2.4)
    xyz = (lin @ _RGB2XYZ.to(x).T) / _WHITE.to(x)
    f = torch.where(xyz > 216 / 24389, xyz.clamp_min(0.0) ** (1 / 3), (24389 / 27 * xyz + 16) / 116)
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], dim=-1)


def lab_to_srgb(lab: torch.Tensor) -> torch.Tensor:
    fy = (lab[..., 0] + 16) / 116
    f = torch.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], dim=-1)
    xyz = torch.where(f**3 > 216 / 24389, f**3, (116 * f - 16) / (24389 / 27)) * _WHITE.to(lab)
    lin = xyz @ torch.linalg.inv(_RGB2XYZ.to(lab)).T
    lin = lin.clamp(0.0, 1.0)
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def mean_std_match(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """`[N, C]` pixels: each channel gets the reference's mean and (population) standard deviation."""
    ms, ss = src.mean(0), src.std(0, unbiased=False)
    mr, sr = ref.mean(0), ref.std(0, unbiased=False)
    return (src - ms) * (sr / ss.clamp_min(_EPS)) + mr


def _sqrtm(m: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    vals, vecs = torch.linalg.eigh(m)
    vals = vals.clamp_min(0.0).sqrt()
    return (vecs * (1.0 / vals if inverse else vals)) @ vecs.T


def mkl_match(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Monge-Kantorovich linear map between the two Gaussian fits (Pitie and Kokaram, 2007):
    T = Cs^-1/2 (Cs^1/2 Cr Cs^1/2)^1/2 Cs^-1/2, out = (x - mean_s) T + mean_r. Both covariances get the variance of 8-bit
    rounding, so a grey source has an inverse. The product under the root holds squared variances: no floor may go there, it
    would lift the small ones (the colour of most photos) far above their value."""
    ms, mr = src.mean(0), ref.mean(0)
    floor = _EPS * torch.eye(src.shape[1], dtype=torch.float64, device=src.device)
    cs = torch.cov((src - ms).T.double(), correction=0) + floor
    cr = torch.cov((ref - mr).T.double(), correction=0) + floor
    cs_h, cs_ih = _sqrtm(cs), _sqrtm(cs, inverse=True)
    t = cs_ih @ _sqrtm(cs_h @ cr @ cs_h) @ cs_ih
    return ((src - ms).double() @ t).float() + mr


def histogram_match(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Per channel, the k-th smallest source value takes the value at the same quantile of the reference."""
    out = torch.empty_like(src)
    n = src.shape[0]
    for c in range(src.shape[1]):
        order = torch.argsort(src[:, c])
        rsorted = torch.sort(ref[:, c]).values
        q = torch.linspace(0.0, 1.0, n, device=src.device) * (rsorted.numel() - 1)
        lo = q.floor().long().clamp(max=rsorted.numel() - 1)
        hi = (lo + 1).clamp(max=rsorted.numel() - 1)
        vals = rsorted[lo] + (rsorted[hi] - rsorted[lo]) * (q - lo)
        out[order, c] = vals
    return out


def match_frame(src: torch.Tensor, ref: torch.Tensor, method: str) -> torch.Tensor:
    """`src` `[H, W, 3]` and `ref` `[H2, W2, 3]` in 0..1 -> `[H, W, 3]` clamped to 0..1."""
    h, w = src.shape[:2]
    s, r = src.reshape(-1, 3), ref.reshape(-1, 3)
    if method == "mean_std":
        out = mean_std_match(s, r)
    elif method == "reinhard_lab":
        out = lab_to_srgb(mean_std_match(srgb_to_lab(s), srgb_to_lab(r)))
    elif method == "mkl":
        out = mkl_match(s, r)
    elif method == "histogram":
        out = histogram_match(s, r)
    else:
        raise g.UserError(f"unknown colour match method {method!r}; choose one of {list(METHODS)}")
    return out.reshape(h, w, 3).clamp(0.0, 1.0)


@g.node(
    id="ColorMatch",
    version="1.0",
    title="Color match",
    category="image/adjust",
    keywords=["color transfer", "match colors", "ColorMatch", "reinhard", "histogram match", "mkl", "grade match"],
    description="Give the image the colour statistics of a reference: `mean_std` (per RGB channel mean and deviation), "
                "`reinhard_lab` (the same in Lab, Reinhard 2001), `mkl` (Monge-Kantorovich linear transport of the "
                "colour covariance, Pitie and Kokaram 2007) or `histogram` (per channel quantile matching). A batch of "
                "frames is matched frame by frame; one reference serves every frame, or the reference batch pairs with "
                "the frames. `strength` mixes with the original.",
    inputs=[
        In("image", "Image"),
        In("reference", "Image"),
        In("method", "String", default="mean_std", choices=list(METHODS)),
        In("strength", "Float", default=1.0, min=0.0, max=1.0, step=0.01, widget=g.w.slider(), description="Share of the result, 0 to 1 (0 = the original)."),
    ],
    outputs=[Out("image", "Image")],
    device="any",
)
def color_match(ctx: g.Context, *, image, reference, method, strength) -> dict:
    device = compute_device(ctx)
    src, ref = broadcast_batch(rgb_of(image).to(device), rgb_of(reference, "reference").to(device), "ColorMatch")
    if strength <= 0.0:
        return {"image": g.ImageValue(src.cpu())}
    frames = []
    for i in range(src.shape[0]):
        ctx.check_cancelled()
        matched = match_frame(src[i], ref[i], method)
        frames.append(src[i] + (matched - src[i]) * strength)
    return {"image": g.ImageValue(torch.stack(frames).clamp(0.0, 1.0).cpu())}
