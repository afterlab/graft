"""A pure-PyTorch Gaussian splat rasteriser (forward and backward through autograd; no compiled extension), CPU or CUDA.

Adapted from gsplat's reference implementation (nerfstudio-project/gsplat, gsplat/cuda/_torch_impl.py, Apache-2.0; see SOURCE.md):
the projection of each Gaussian through a pinhole camera (EWA: the 3D covariance through the Jacobian of the projection, with the
camera-space position clamped to 1.3 x the field of view, plus a 0.3 px low-pass), the 3-sigma footprint, spherical harmonics up to
degree 3 evaluated per Gaussian from the camera's direction, and front-to-back alpha compositing per pixel with gsplat's rules
(alpha capped at 0.999, contributions under 1/255 skipped, a pixel done once its transmittance would fall to 1e-4). One rule is
Graft's: a pixel takes a Gaussian only inside its 3-sigma box (gsplat lets every pixel of a tile the box touches take it), so the
picture does not depend on the tiling.

Compositing works on (pixel, Gaussian) pairs, a band of picture rows at a time so memory stays bounded for millions of Gaussians:
the pairs made front to back and sorted by pixel, each pixel's transmittance a running product (see `composite`). The Rust viewer
(crates/graft-ui/src/media/splat/raster.rs) draws by the same rules with 16 x 16 px tiles; a test holds the two equal on a small
scene.

Cameras are world-to-camera matrices in OpenCV's convention (x right, y down, z forward) with intrinsics `fx, fy, cx, cy`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from graft_3d.splat.value import Splat

EPS2D = 0.3
ALPHA_MIN = 1.0 / 255.0
ALPHA_MAX = 0.999
T_MIN = 1e-4
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658, 1.445305721320277,
         -0.5900435899266435)
# Viewer field of view (radians, across the shorter side) and the margin the bounding sphere is framed with.
FRAME_MARGIN = 1.05


@dataclass
class Camera:
    """A pinhole camera: `viewmat` [4, 4] world to camera (OpenCV axes), focal lengths and principal point in pixels."""

    viewmat: torch.Tensor
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    near: float = 0.01

    @property
    def position(self) -> torch.Tensor:
        r, t = self.viewmat[:3, :3], self.viewmat[:3, 3]
        return -r.T @ t


def up_rotation(up: tuple[float, float, float] | torch.Tensor) -> torch.Tensor:
    """The rotation that turns `up` to +y (a scene's own frame to the viewer's y-up one): the shortest turn, or a half turn about x
    when `up` is -y."""
    u = torch.as_tensor(up, dtype=torch.float64)
    u = u / u.norm()
    y = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    c = float(u @ y)
    if c > 1 - 1e-9:
        return torch.eye(3)
    if c < -1 + 1e-9:
        return torch.diag(torch.tensor([1.0, -1.0, -1.0]))
    v = torch.linalg.cross(u, y)
    k = torch.tensor([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=torch.float64)
    return (torch.eye(3, dtype=torch.float64) + k + k @ k / (1 + c)).float()


def orbit_camera(splat: Splat, *, yaw: float, pitch: float, fov: float, width: int, height: int, zoom: float = 1.0,
                 pan: tuple[float, float] = (0.0, 0.0), up: tuple[float, float, float] | None = None) -> Camera:
    """The viewer's orbit camera: around the splat's framed centre (Splat.frame), `yaw` and `pitch` in radians about the up axis
    (yaw 0, pitch 0 looks along the scene's forward axis, as the photo of a Sharp splat was taken), `fov` radians across the
    shorter side, `zoom` 1 framing the whole radius, `pan` in radii along the view's right and up."""
    centre, radius = splat.frame()
    c = up_rotation(up if up is not None else splat.up)
    sy, cy, sp, cp = math.sin(yaw), math.cos(yaw), math.sin(pitch), math.cos(pitch)
    back = torch.tensor([cp * sy, sp, cp * cy])
    right = torch.nn.functional.normalize(torch.linalg.cross(torch.tensor([0.0, 1.0, 0.0]), back), dim=0)
    upv = torch.linalg.cross(back, right)
    target = c @ centre + (right * pan[0] + upv * pan[1]) * radius
    distance = radius / math.sin(fov / 2) * FRAME_MARGIN / zoom
    eye = target + back * distance
    rcc = torch.stack([right, -upv, -back])
    viewmat = torch.eye(4)
    viewmat[:3, :3] = rcc @ c
    viewmat[:3, 3] = -(rcc @ eye)
    focal = min(width, height) / 2 / math.tan(fov / 2)
    return Camera(viewmat, focal, focal, width / 2, height / 2, int(width), int(height), near=radius * 1e-3)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1).reshape(q.shape[:-1] + (3, 3))


def covariances(quats: torch.Tensor, log_scales: torch.Tensor) -> torch.Tensor:
    m = quat_to_rotmat(quats) * torch.exp(log_scales)[..., None, :]
    return m @ m.transpose(-1, -2)


def sh_colors(sh0: torch.Tensor, shN: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """RGB per Gaussian from its spherical harmonics seen along `dirs` (from the camera to the Gaussian), plus 0.5, at least 0."""
    out = SH_C0 * sh0
    k = shN.shape[1]
    if k:
        d = torch.nn.functional.normalize(dirs, dim=-1)
        x, y, z = d[:, :1], d[:, 1:2], d[:, 2:3]
        out = out - SH_C1 * y * shN[:, 0] + SH_C1 * z * shN[:, 1] - SH_C1 * x * shN[:, 2]
        if k > 3:
            xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
            out = (out + SH_C2[0] * xy * shN[:, 3] + SH_C2[1] * yz * shN[:, 4] + SH_C2[2] * (2 * zz - xx - yy) * shN[:, 5]
                   + SH_C2[3] * xz * shN[:, 6] + SH_C2[4] * (xx - yy) * shN[:, 7])
            if k > 8:
                out = (out + SH_C3[0] * y * (3 * xx - yy) * shN[:, 8] + SH_C3[1] * xy * z * shN[:, 9]
                       + SH_C3[2] * y * (4 * zz - xx - yy) * shN[:, 10] + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * shN[:, 11]
                       + SH_C3[4] * x * (4 * zz - xx - yy) * shN[:, 12] + SH_C3[5] * z * (xx - yy) * shN[:, 13]
                       + SH_C3[6] * x * (xx - 3 * yy) * shN[:, 14])
    return (out + 0.5).clamp_min(0.0)


@dataclass
class Projected:
    means2d: torch.Tensor  # [N, 2] px
    conics: torch.Tensor  # [N, 3] inverse 2D covariance a, b, c
    depths: torch.Tensor  # [N]
    radii: torch.Tensor  # [N] int, 0 = not drawn
    opacities: torch.Tensor  # [N] after the sigmoid (and the antialiasing compensation)
    colors: torch.Tensor  # [N, 3]


def project(means: torch.Tensor, quats: torch.Tensor, scales: torch.Tensor, opacities: torch.Tensor, sh0: torch.Tensor, shN: torch.Tensor,
            cam: Camera, antialiased: bool = False) -> Projected:
    """gsplat's fully fused projection (_torch_impl._fully_fused_projection with _persp_proj) for one camera."""
    vm = cam.viewmat.to(means)
    r, t = vm[:3, :3], vm[:3, 3]
    mc = means @ r.T + t
    cov = r @ covariances(quats, scales) @ r.T
    tx, ty, tz = mc.unbind(-1)
    tz_safe = torch.where(tz.abs() < 1e-12, torch.full_like(tz, 1e-12), tz)
    tan_x, tan_y = 0.5 * cam.width / cam.fx, 0.5 * cam.height / cam.fy
    lim_xp, lim_xn = (cam.width - cam.cx) / cam.fx + 0.3 * tan_x, cam.cx / cam.fx + 0.3 * tan_x
    lim_yp, lim_yn = (cam.height - cam.cy) / cam.fy + 0.3 * tan_y, cam.cy / cam.fy + 0.3 * tan_y
    cx_ = tz_safe * torch.clamp(tx / tz_safe, min=-lim_xn, max=lim_xp)
    cy_ = tz_safe * torch.clamp(ty / tz_safe, min=-lim_yn, max=lim_yp)
    zero = torch.zeros_like(tz)
    j = torch.stack([cam.fx / tz_safe, zero, -cam.fx * cx_ / tz_safe ** 2, zero, cam.fy / tz_safe, -cam.fy * cy_ / tz_safe ** 2],
                    dim=-1).reshape(-1, 2, 3)
    cov2 = j @ cov @ j.transpose(-1, -2)
    means2d = torch.stack([cam.fx * tx / tz_safe + cam.cx, cam.fy * ty / tz_safe + cam.cy], dim=-1)
    a, b, c = cov2[:, 0, 0], 0.5 * (cov2[:, 0, 1] + cov2[:, 1, 0]), cov2[:, 1, 1]
    det_orig = a * c - b * b
    a, c = a + EPS2D, c + EPS2D
    det = (a * c - b * b).clamp_min(1e-10)
    conics = torch.stack([c / det, -b / det, a / det], dim=-1)
    half = (a + c) / 2
    v1 = half + torch.sqrt((half * half - det).clamp_min(0.01))
    radius = torch.ceil(3.0 * torch.sqrt(v1))
    valid = (det > 1e-10) & (tz > cam.near) & torch.isfinite(means2d).all(-1) & torch.isfinite(radius)
    inside = ((means2d[:, 0] + radius > 0) & (means2d[:, 0] - radius < cam.width) & (means2d[:, 1] + radius > 0)
              & (means2d[:, 1] - radius < cam.height))
    radii = torch.where(valid & inside, radius, torch.zeros_like(radius)).detach().to(torch.int64)
    opac = torch.sigmoid(opacities)
    if antialiased:
        opac = opac * torch.sqrt((det_orig / det).clamp_min(0.0))
    colors = sh_colors(sh0, shN, means - cam.position.to(means))
    return Projected(means2d, conics, tz, radii, opac, colors)


def _extents(p: Projected) -> tuple[torch.Tensor, torch.Tensor]:
    """Half the width and height of the box of pixels a Gaussian can reach: its 3-sigma square, cut to the axis-aligned box of the
    ellipse outside which its alpha is below 1/255 (those pairs are skipped anyway, so the pictures are the same; a faint or long
    Gaussian makes far fewer pairs). 0 for a Gaussian that is culled or too faint to show anywhere."""
    r = p.radii.to(p.means2d.dtype)
    con = p.conics.detach()
    det = (con[:, 0] * con[:, 2] - con[:, 1] ** 2).clamp_min(1e-30)
    level = torch.log(p.opacities.detach().clamp_min(1e-30) / ALPHA_MIN).clamp_min(0.0)  # alpha >= 1/255 inside sigma <= level
    rx = torch.sqrt(2.0 * level * con[:, 2] / det) * (1 + 1e-4) + 1e-3
    ry = torch.sqrt(2.0 * level * con[:, 0] / det) * (1 + 1e-4) + 1e-3
    shows = (p.radii > 0) & (level > 0)
    zero = torch.zeros_like(r)
    return torch.where(shows, torch.minimum(r, rx), zero), torch.where(shows, torch.minimum(r, ry), zero)


def front_to_back(p: Projected) -> torch.Tensor:
    """The Gaussians front to back (depth, then index)."""
    return torch.sort(p.depths.detach(), stable=True).indices


def _pairs(p: Projected, order: torch.Tensor, rows: tuple[int, int], width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Every (pixel, Gaussian) pair of the picture rows `rows` whose pixel lies inside the Gaussian's box (`_extents`), one Gaussian
    after another in the order `order`: the pixels, counted from the first row's first, and the Gaussians (both int32)."""
    m = p.means2d.detach()[order]
    rx, ry = (e[order] for e in _extents(p))
    x0 = torch.ceil(m[:, 0] - rx - 0.5).clamp(0, width).to(torch.int32)
    x1 = (torch.floor(m[:, 0] + rx - 0.5) + 1).clamp(0, width).to(torch.int32)
    y0 = torch.ceil(m[:, 1] - ry - 0.5).clamp(rows[0], rows[1]).to(torch.int32)
    y1 = (torch.floor(m[:, 1] + ry - 0.5) + 1).clamp(rows[0], rows[1]).to(torch.int32)
    w, h = (x1 - x0).clamp_min(0), (y1 - y0).clamp_min(0)
    counts = torch.where((rx > 0) & (ry > 0), w * h, torch.zeros_like(w))
    here = counts.nonzero().flatten()
    counts, w = counts[here], w[here]
    corner = (y0[here] - rows[0]) * width + x0[here]
    box = torch.repeat_interleave(torch.arange(len(here), device=m.device, dtype=torch.int32), counts)
    start = (torch.cumsum(counts, 0) - counts).to(torch.int32)
    local = torch.arange(len(box), device=m.device, dtype=torch.int32) - start.index_select(0, box)
    across = w.index_select(0, box)
    pixel = corner.index_select(0, box) + local // across * width + local % across
    return pixel, order[here].to(torch.int32).index_select(0, box)


@dataclass
class BandPairs:
    """The (pixel, Gaussian) pairs of a band of rows, sorted by pixel, then front to back: the Gaussians, and how many each pixel has
    (4 bytes a pair to keep)."""

    rows: tuple[int, int]
    gauss: torch.Tensor  # [M] int32
    per_pixel: torch.Tensor  # [n] the band's pixels

    def pixels(self) -> torch.Tensor:
        return torch.repeat_interleave(torch.arange(len(self.per_pixel), device=self.gauss.device, dtype=torch.int32), self.per_pixel)

    def only(self, mask: torch.Tensor) -> BandPairs:
        return BandPairs(self.rows, self.gauss[mask], torch.bincount(self.pixels()[mask], minlength=len(self.per_pixel)))


def _alpha(p: Projected, pixel: torch.Tensor, gauss: torch.Tensor, top: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Every pair's sigma (half the squared Mahalanobis distance) and alpha."""
    # index_select, not indexing: its gradient is an index_add, which sums in the same order on every run, where an indexed
    # read's (an index_put that accumulates) sums in the order the CPU's threads give.
    d = p.means2d.index_select(0, gauss) - (torch.stack([pixel % width, pixel // width + top], -1).to(p.means2d.dtype) + 0.5)
    con = p.conics.index_select(0, gauss)
    sigma = 0.5 * (con[:, 0] * d[:, 0] ** 2 + con[:, 2] * d[:, 1] ** 2) + con[:, 1] * d[:, 0] * d[:, 1]
    return sigma, (p.opacities.index_select(0, gauss) * torch.exp(-sigma)).clamp_max(ALPHA_MAX)


def band_pairs(p: Projected, order: torch.Tensor, rows: tuple[int, int], width: int) -> tuple[BandPairs, torch.Tensor]:
    """The pairs of the rows `rows` that show (alpha of at least 1/255), and their alphas, without gradients. The pairs are made front
    to back, so a stable sort by pixel is all the sorting they need, and only the ones that show are sorted."""
    with torch.no_grad():
        pixel, gauss = _pairs(p, order, rows, width)
        sigma, alpha = _alpha(p, pixel, gauss, rows[0], width)
        shows = (sigma >= 0) & (alpha >= ALPHA_MIN)
        del sigma
        pixel, gauss, alpha = pixel[shows], gauss[shows], alpha[shows]
        pixel, by_pixel = torch.sort(pixel, stable=True)
        per_pixel = torch.bincount(pixel, minlength=(rows[1] - rows[0]) * width)
        return BandPairs(rows, gauss.index_select(0, by_pixel), per_pixel), alpha.index_select(0, by_pixel)


def bands(p: Projected, height: int, max_pairs: int) -> list[tuple[int, int]]:
    """Row bands `(top, bottom)` sized so a band holds about `max_pairs` (pixel, Gaussian) pairs, from the pairs a row holds on
    average."""
    rx, ry = (e.to(torch.float64) for e in _extents(p))
    per_row = float(((2 * rx + 1) * (2 * ry + 1))[rx > 0].sum()) / max(height, 1)
    band = max(1, min(height, int(max_pairs / max(per_row, 1.0))))
    return [(top, min(height, top + band)) for top in range(0, height, band)]


def composite_pairs(p: Projected, pairs: BandPairs, width: int, *, alpha: torch.Tensor | None = None, depth: bool = False
                    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """`composite_band` from the band's pairs (with their alphas when they are at hand), and which of the pairs counted (the picture
    and its gradients are the same from those alone)."""
    dev, dtype = p.means2d.device, p.means2d.dtype
    count, gauss, pixel = len(pairs.per_pixel), pairs.gauss, pairs.pixels()
    rgb = torch.zeros(count, 3, device=dev, dtype=dtype)
    logt = torch.zeros(count, device=dev, dtype=torch.float64)
    dsum = torch.zeros(count, device=dev, dtype=dtype) if depth else None
    if len(gauss) == 0:
        return rgb, logt, dsum, torch.zeros(0, dtype=torch.bool, device=dev)
    if alpha is None:
        _, alpha = _alpha(p, pixel, gauss, pairs.rows[0], width)
    logs = torch.log1p(-alpha.to(torch.float64))
    before = torch.cumsum(logs, 0) - logs
    first = (torch.cumsum(pairs.per_pixel, 0) - pairs.per_pixel).clamp_max(len(gauss) - 1)
    before = before - before.index_select(0, first).index_select(0, pixel)
    counted = (before + logs) > math.log(T_MIN)
    weight = torch.where(counted, torch.exp(before).to(dtype) * alpha, torch.zeros_like(alpha))
    rgb = rgb.index_add(0, pixel, weight[:, None] * p.colors.index_select(0, gauss))
    logt = logt.index_add(0, pixel, torch.where(counted, logs, torch.zeros_like(logs)))
    if depth:
        dsum = dsum.index_add(0, pixel, weight * p.depths.index_select(0, gauss))
    return rgb, logt, dsum, counted


def composite_band(p: Projected, order: torch.Tensor, rows: tuple[int, int], width: int, *, depth: bool = False
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The rows `rows` of the picture: the composited colour `[n, 3]` (without the background), the log of the transmittance left
    `[n]` (float64) and, with `depth`, the composited camera depth `[n]`, n = the band's pixels."""
    pairs, alpha = band_pairs(p, order, rows, width)
    return composite_pairs(p, pairs, width, alpha=None if torch.is_grad_enabled() else alpha, depth=depth)[:3]


def composite(p: Projected, width: int, height: int, background: torch.Tensor, *, max_pairs: int = 8_000_000,
              check: Callable[[], None] | None = None, depth: bool = False):
    """Front-to-back alpha compositing of the projected Gaussians: RGB [H, W, 3] over `background` and alpha [H, W] (and, with
    `depth`, the composited camera depth [H, W], to be divided by alpha for the expected depth).

    The picture is done in bands of rows sized so a band holds about `max_pairs` (pixel, Gaussian) pairs. In a band the pairs are
    sorted by pixel and depth, and each pixel's transmittance before a Gaussian is the product of (1 - alpha) of the ones in front
    of it (a sum of logarithms in float64 per pixel); a Gaussian counts while the transmittance after it stays above 1e-4, which
    is gsplat's sequential rule."""
    dev, dtype = p.means2d.device, p.means2d.dtype
    order = front_to_back(p)
    parts = []
    for rows in bands(p, height, max_pairs):
        if check is not None:
            check()
        parts.append(composite_band(p, order, rows, width, depth=depth))
    rgb = torch.cat([a for a, _, _ in parts])
    trans = torch.exp(torch.cat([b for _, b, _ in parts])).to(dtype)
    rgb = rgb + trans[:, None] * background.to(device=dev, dtype=dtype)
    out = rgb.reshape(height, width, 3), (1 - trans).reshape(height, width)
    if depth:
        return (*out, torch.cat([d for _, _, d in parts]).reshape(height, width))
    return out


def expected_depth(splat: Splat, cam: Camera, *, device: torch.device | str = "cpu", check: Callable[[], None] | None = None
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """The expected camera depth [H, W] (composited depth over coverage, gsplat's "ED") and the coverage alpha [H, W], on CPU."""
    dev = torch.device(device)
    with torch.no_grad():
        p = project(splat.means.to(dev), splat.quats.to(dev), splat.scales.to(dev), splat.opacities.to(dev), splat.sh0.to(dev),
                    splat.shN.to(dev), cam, splat.antialiased)
        _, alpha, dsum = composite(p, cam.width, cam.height, torch.zeros(3), check=check, depth=True)
    return (dsum / alpha.clamp_min(1e-10)).cpu(), alpha.clamp(0, 1).cpu()


def render(splat: Splat, cam: Camera, background: tuple[float, float, float] = (0.0, 0.0, 0.0), *, device: torch.device | str = "cpu",
           check: Callable[[], None] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """One picture of `splat` from `cam`: RGB [H, W, 3] 0..1 and the coverage alpha [H, W], on CPU, back from any device."""
    dev = torch.device(device)
    with torch.no_grad():
        p = project(splat.means.to(dev), splat.quats.to(dev), splat.scales.to(dev), splat.opacities.to(dev), splat.sh0.to(dev),
                    splat.shN.to(dev), cam, splat.antialiased)
        rgb, alpha = composite(p, cam.width, cam.height, torch.tensor(background), check=check)
    return rgb.clamp(0, 1).cpu(), alpha.clamp(0, 1).cpu()
