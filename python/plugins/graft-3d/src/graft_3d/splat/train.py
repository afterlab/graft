"""Training 3D Gaussian splats from frames with known cameras: MCMC 3DGS with antialiasing, a silhouette loss, opacity, scale and
spherical-harmonics regularisation, pose refinement, and the floaters pruned at the end; and the same run as a fine-tune of a splat.

The recipe is tazmannner/ComfyUI-H3-Splat's scripts/train_gsplat_v2.py (MIT; behaviour, see SOURCE.md) with gsplat's MCMC strategy
(graft_3d.splat.mcmc) and Graft's pure-PyTorch rasteriser in place of gsplat's CUDA one: the seed points cleaned of statistical
outliers, Gaussians started at half their neighbours' distance with opacity 0.5, Adam per parameter at H3-Splat's rates (the centres'
rate falling to 1% over the run), a frame drawn at random each step over a random background, 0.8 L1 + 0.2 (1 - SSIM) plus the
silhouette L1 against the matte, the spherical-harmonic degree raised one band per 1,000 steps, and every 12th frame (from frame 1)
held out for the PSNR inside the matte. At the end the splat is turned upright: centred on its median, y down along the first
video's camera up, the first camera in front (-z), so the 3D pack's viewers and renders see it standing.

Memory: the frames are written once as bytes to a file in the job's folder and read one at a time; a picture is composited in bands
of rows and the bands are differentiated one after another (the picture is composited once without gradients for the loss, then each
band again with them, from the pairs sorted for the first pass), so the run holds the Gaussians' projection, one band at a time and
the sorted pairs, of which it keeps a set number at 4 bytes each.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from graft_3d.splat import cameras as C
from graft_3d.splat.mcmc import MCMC
from graft_3d.splat.rasterize import SH_C0, BandPairs, Camera, band_pairs, bands, composite_band, composite_pairs, front_to_back, project
from graft_3d.splat.value import Splat
from graft_core.toolkit.cameras import Cameras

HELD_EVERY = 12  # every 12th frame from frame 1 is held out (H3-Splat)
EVAL_GREY = 0.59
MAX_PAIRS = 6_000_000  # (pixel, Gaussian) pairs per band while training
KEPT_BANDS = 50  # bands' worth of sorted pairs a step keeps at most for its gradients (4 bytes each); the rest are sorted again


@dataclass
class Settings:
    steps: int = 30000
    sh_degree: int = 1
    cap_max: int = 450000
    alpha_weight: float = 0.15
    opacity_reg: float = 0.01
    scale_reg: float = 0.01
    sh_reg: float = 0.002
    aniso_weight: float = 0.005
    pose_refine: bool = True
    pose_lr: float = 1e-4
    pose_start: int = 500
    antialiased: bool = True
    all_frames: bool = False
    seed: int = 0
    noise_lr: float = 5e5
    lr_mult: float = 1.0  # the centres' rate when starting from a splat (H3-Splat INIT_LR_MULT)
    refine_start: int = 500
    min_opacity: float = 0.005
    prune_opacity: float = 0.01
    prune_scale: float = 0.15  # of the scene scale
    max_pairs: int = MAX_PAIRS
    log_every: int = 100


@dataclass
class Result:
    splat: Splat
    cameras: Cameras
    held_psnr: float | None
    train_psnr: float
    held: list[int] = field(default_factory=list)
    trained: list[int] = field(default_factory=list)
    pruned: int = 0


class FrameStore:
    """Frames `[N, H, W, 3]` and mattes `[N, H, W]` as bytes in two files, read back one frame at a time."""

    def __init__(self, folder: Path, frames: torch.Tensor, mattes: torch.Tensor):
        folder.mkdir(parents=True, exist_ok=True)
        n, h, w = frames.shape[:3]
        self.shape = (n, h, w)
        self.rgb = np.lib.format.open_memmap(folder / "frames.npy", mode="w+", dtype=np.uint8, shape=(n, h, w, 3))
        self.alpha = np.lib.format.open_memmap(folder / "mattes.npy", mode="w+", dtype=np.uint8, shape=(n, h, w))
        for i in range(0, n, 16):
            self.rgb[i:i + 16] = (frames[i:i + 16, ..., :3].clamp(0, 1) * 255).round().to(torch.uint8).numpy()
            self.alpha[i:i + 16] = (mattes[i:i + 16].clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        self.rgb.flush()
        self.alpha.flush()

    def __len__(self) -> int:
        return self.shape[0]

    def get(self, i: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = torch.from_numpy(np.ascontiguousarray(self.rgb[i])).to(device).float().div_(255.0)
        alpha = torch.from_numpy(np.ascontiguousarray(self.alpha[i])).to(device).float().div_(255.0)
        return rgb, alpha


def knn_dist(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    """The mean distance of every point to its `k` nearest others, in chunks that keep the distance matrix near 64 M entries."""
    chunk = max(1, (64 << 20) // max(1, len(x)))
    return torch.cat([torch.cdist(x[i:i + chunk], x).topk(min(k + 1, len(x)), largest=False).values[:, 1:].mean(1)
                      for i in range(0, len(x), chunk)])


def sor_filter(pts: torch.Tensor, rgb: torch.Tensor, k: int = 8, mad_mult: float = 2.5) -> tuple[torch.Tensor, torch.Tensor]:
    """H3-Splat's statistical outlier removal: points far from their neighbours, then points far out from the robust centre."""
    if len(pts) <= k + 1:
        return pts, rgb
    d = knn_dist(pts, k=k)
    med = d.median()
    keep = d <= med + mad_mult * 1.4826 * (d - med).abs().median().clamp_min(1e-6)
    centre = pts[keep].median(dim=0).values
    rad = (pts - centre).norm(dim=1)
    r_med = rad[keep].median()
    keep &= rad <= r_med + 4.0 * 1.4826 * (rad[keep] - r_med).abs().median().clamp_min(1e-6)
    return pts[keep], rgb[keep]


_SSIM = {}


def ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """SSIM of two `[1, 3, H, W]` pictures with an 11 px Gaussian window of sigma 1.5 (as H3-Splat computes it)."""
    key = (a.device, a.dtype)
    if key not in _SSIM:
        g1 = torch.exp(-((torch.arange(11, device=a.device, dtype=a.dtype) - 5.0) ** 2) / (2 * 1.5 ** 2))
        g1 = g1 / g1.sum()
        _SSIM[key] = (g1[:, None] * g1[None, :]).expand(3, 1, 11, 11).contiguous()
    w = _SSIM[key]

    def f(x):
        return F.conv2d(x, w, padding=5, groups=3)

    ma, mb = f(a), f(b)
    sa, sb, sab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    return (((2 * ma * mb + 1e-4) * (2 * sab + 9e-4)) / ((ma ** 2 + mb ** 2 + 1e-4) * (sa + sb + 9e-4))).mean()


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(-10 * torch.log10(((a - b) ** 2).mean().clamp_min(1e-12)))


def picture(parts: list[tuple[torch.Tensor, torch.Tensor]], w: int, h: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The colour `[H, W, 3]` and alpha `[H, W]` of a picture from its bands' colours and log transmittances."""
    rgb = torch.cat([rgb for rgb, _ in parts])
    return rgb.reshape(h, w, 3), (1 - torch.exp(torch.cat([logt for _, logt in parts]))).to(rgb.dtype).reshape(h, w)


def draw(params: dict[str, torch.Tensor], cam: Camera, sh_degree: int, antialiased: bool, image_loss: Callable | None = None,
         max_pairs: int = MAX_PAIRS) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The colour (without background) `[H, W, 3]` and alpha `[H, W]` of the Gaussians from `cam`. With `image_loss(rgb, alpha)`
    the loss is also differentiated into the parameters (and a pose that requires grad), band by band when there are several."""
    k = {0: 0, 1: 3, 2: 8, 3: 15}[sh_degree]
    shn = params["shN"][:, :k]
    w, h = cam.width, cam.height

    if image_loss is None:
        with torch.no_grad():
            p = project(params["means"], params["quats"], params["scales"], params["opacities"], params["sh0"], shn, cam, antialiased)
            order = front_to_back(p)
            parts = [composite_band(p, order, rows, w)[:2] for rows in bands(p, h, max_pairs)]
        return *picture(parts, w, h), None
    p = project(params["means"], params["quats"], params["scales"], params["opacities"], params["sh0"], shn, cam, antialiased)
    # The pairs are sorted once: those the picture counts are kept for the gradients, as far as the room for them goes.
    kept: list[tuple[tuple[int, int], BandPairs | None] | None] = []
    parts, room = [], KEPT_BANDS * max_pairs
    with torch.no_grad():
        order = front_to_back(p)
        for rows in bands(p, h, max_pairs):
            pairs, a = band_pairs(p, order, rows, w)
            rgb, logt, _, counted = composite_pairs(p, pairs, w, alpha=a)
            parts.append((rgb, logt))
            room -= int(counted.sum())
            kept.append((rows, pairs.only(counted) if room >= 0 else None))
            del pairs, a, counted  # before the next band's are made
        rgb, alpha = picture(parts, w, h)
    rgb_d, alpha_d = rgb.clone().requires_grad_(True), alpha.clone().requires_grad_(True)
    loss = image_loss(rgb_d, alpha_d)
    g_rgb, g_alpha = torch.autograd.grad(loss, [rgb_d, alpha_d])
    g_rgb, g_alpha = g_rgb.reshape(-1, 3), g_alpha.reshape(-1)
    # The bands' gradients are gathered on the projection, which is differentiated once: going back through it for every band would
    # cost bands x Gaussians, and both grow with the splat.
    learned = ("means2d", "conics", "opacities", "colors")
    held = replace(p, **{k: getattr(p, k).detach().requires_grad_(True) for k in learned})
    for i, (rows, pairs) in enumerate(kept):
        kept[i] = None  # a band's pairs go once it is done, so the bands sorted again have their room
        if pairs is None:
            pairs, _ = band_pairs(p, order, rows, w)
        band_rgb, band_logt, _, _ = composite_pairs(held, pairs, w)
        s = slice(rows[0] * w, rows[1] * w)
        if band_rgb.requires_grad:  # else no Gaussian reaches these rows
            torch.autograd.backward([band_rgb, (1 - torch.exp(band_logt)).to(band_rgb.dtype)], [g_rgb[s], g_alpha[s]])
    reached = [k for k in learned if getattr(held, k).grad is not None and getattr(p, k).requires_grad]
    if reached:
        torch.autograd.backward([getattr(p, k) for k in reached], [getattr(held, k).grad for k in reached])
    return rgb, alpha, loss.detach()


def sh_basis(d: torch.Tensor, degree: int) -> torch.Tensor:
    """The higher spherical-harmonic basis `[M, K]` of unit directions, with the signs and order the rasteriser uses."""
    from graft_3d.splat.rasterize import SH_C1, SH_C2, SH_C3

    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    cols = [-SH_C1 * y, SH_C1 * z, -SH_C1 * x]
    if degree > 1:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        cols += [SH_C2[0] * xy, SH_C2[1] * yz, SH_C2[2] * (2 * zz - xx - yy), SH_C2[3] * xz, SH_C2[4] * (xx - yy)]
    if degree > 2:
        cols += [SH_C3[0] * y * (3 * xx - yy), SH_C3[1] * xy * z, SH_C3[2] * y * (4 * zz - xx - yy), SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
                 SH_C3[4] * x * (4 * zz - xx - yy), SH_C3[5] * z * (xx - yy), SH_C3[6] * x * (xx - 3 * yy)]
    return torch.stack(cols, dim=1)


def sh_rotation(r: torch.Tensor, degree: int) -> torch.Tensor:
    """The `[K, K]` matrix M with shN' = M @ shN for a scene turned by `r` (each band on its own, fitted on directions)."""
    if degree == 0:
        return torch.zeros(0, 0)
    g = torch.Generator().manual_seed(0)
    d = F.normalize(torch.randn(256, 3, generator=g, dtype=torch.float64), dim=1)
    y_new, y_old = sh_basis(d, degree), sh_basis(d @ r.double(), degree)  # old basis at R^T d
    m = torch.zeros(y_new.shape[1], y_new.shape[1], dtype=torch.float64)
    for lo, hi in ((0, 3), (3, 8), (8, 15))[:degree]:
        m[lo:hi, lo:hi] = torch.linalg.lstsq(y_new[:, lo:hi], y_old[:, lo:hi]).solution
    return m.float()


def mat_to_quat(r: torch.Tensor) -> torch.Tensor:
    """w x y z of a rotation matrix (the largest of the four squares first, so every turn is exact)."""
    r = r.double()
    t = torch.stack([1 + r[0, 0] + r[1, 1] + r[2, 2], 1 + r[0, 0] - r[1, 1] - r[2, 2], 1 - r[0, 0] + r[1, 1] - r[2, 2],
                     1 - r[0, 0] - r[1, 1] + r[2, 2]])
    i = int(t.argmax())
    s = torch.sqrt(t[i]) * 2
    if i == 0:
        q = [s / 4, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    elif i == 1:
        q = [(r[2, 1] - r[1, 2]) / s, s / 4, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
    elif i == 2:
        q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, s / 4, (r[1, 2] + r[2, 1]) / s]
    else:
        q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, s / 4]
    q = torch.stack(q)
    return (q / q.norm()).float()


def quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], dim=-1)


def turned(splat_params: dict[str, torch.Tensor], r: torch.Tensor, centre: torch.Tensor, degree: int) -> dict[str, torch.Tensor]:
    """The Gaussians in the frame x' = r (x - centre): centres, rotations and spherical harmonics turned."""
    q = mat_to_quat(r).to(splat_params["quats"])
    out = dict(splat_params)
    out["means"] = (splat_params["means"] - centre) @ r.T
    out["quats"] = quat_multiply(q.expand_as(splat_params["quats"]), F.normalize(splat_params["quats"], dim=-1))
    if splat_params["shN"].shape[1]:
        m = sh_rotation(r.cpu(), degree).to(splat_params["shN"])
        out["shN"] = torch.einsum("ij,njc->nic", m, splat_params["shN"])
    return out


def camera_between(trained: dict[int, torch.Tensor], groups: list[int], f: int, fallback: torch.Tensor) -> torch.Tensor:
    """Frame `f`'s camera between the trained frames of its video nearest to it (the nearest one outside them; `fallback` when its
    video has none)."""
    start = 0
    for n in groups:
        if start <= f < start + n:
            break
        start += n
    keys = sorted(k for k in trained if start <= k < start + n)
    if not keys:
        return fallback
    before, after = [k for k in keys if k <= f], [k for k in keys if k >= f]
    if not before or not after:
        return trained[(before or after)[-1 if before else 0]]
    a, b = before[-1], after[0]
    return trained[a] if a == b else C.between(trained[a], trained[b], (f - a) / (b - a))


def held_frames(cams: Cameras) -> list[int]:
    solved = cams.solved.nonzero().flatten().tolist()
    last = solved[-1] if solved else cams.count - 1
    return [f for f in range(cams.count) if f % HELD_EVERY == 1 and f < last]


def initial_params(points: torch.Tensor, colors: torch.Tensor, degree: int, device: torch.device) -> dict[str, torch.Tensor]:
    """MCMC's start (H3-Splat): opacity 0.5, isotropic scales at half the mean distance to the three nearest points, random rotations."""
    pts, rgb = points.to(device), colors.to(device)
    dist = (knn_dist(pts) * 0.5).clamp_min(1e-6)
    n, k = len(pts), {0: 0, 1: 3, 2: 8, 3: 15}[degree]
    return {"means": pts.clone(), "scales": torch.log(dist)[:, None].repeat(1, 3),
            "quats": F.normalize(torch.rand(n, 4, device=device), dim=-1), "opacities": torch.logit(torch.full((n,), 0.5, device=device)),
            "sh0": (rgb - 0.5) / SH_C0, "shN": torch.zeros(n, k, 3, device=device)}


def splat_params(splat: Splat, degree: int, device: torch.device) -> dict[str, torch.Tensor]:
    """A splat's Gaussians as training parameters, its higher bands cut or padded to `degree`."""
    if splat.axes != "opencv":
        splat = splat.with_axes("opencv")
    k = {0: 0, 1: 3, 2: 8, 3: 15}[degree]
    shn = torch.zeros(splat.count, k, 3)
    have = min(k, splat.shN.shape[1])
    shn[:, :have] = splat.shN[:, :have]
    return {"means": splat.means.clone(), "scales": splat.scales.clone(), "quats": splat.quats.clone(),
            "opacities": splat.opacities.clone(), "sh0": splat.sh0.clone(), "shN": shn}


def train(store: FrameStore, cams: Cameras, s: Settings, *, device: torch.device, init: Splat | None = None,
          check: Callable[[], None] = lambda: None, progress: Callable[[int, int], None] = lambda i, n: None,
          log: Callable[[str], None] = lambda m: None) -> Result:
    """Train (or, with `init`, fine-tune) a splat on the frames of `store` seen by `cams`."""
    if len(store) != cams.count:
        raise ValueError(f"there are {len(store)} frames for {cams.count} cameras")
    if s.sh_degree not in (0, 1, 2, 3):
        raise ValueError(f"SH degree must be 0 to 3, got {s.sh_degree}")
    held = held_frames(cams) if init is None else [f for f in range(cams.count) if f % HELD_EVERY == 1]
    use = (torch.ones(cams.count, dtype=torch.bool) if s.all_frames or init is not None else cams.solved.clone())
    use[held] = False
    trained = use.nonzero().flatten().tolist()
    if not trained:
        raise ValueError("no frame is left to train on")
    dev = device
    # The worker runs nodes in inference mode; training needs gradients (and tensors made outside inference mode).
    with torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        cams = Cameras(cams.viewmats.clone(), cams.intrinsics.clone(), cams.width, cams.height, groups=cams.groups, solved=cams.solved.clone(),
                       depth=None if cams.depth is None else cams.depth.clone(),
                       confidence=None if cams.confidence is None else cams.confidence.clone(),
                       points=None if cams.points is None else cams.points.clone(), colors=None if cams.colors is None else cams.colors.clone(),
                       name=cams.name)
        if init is not None:
            init = Splat(init.means.clone(), init.scales.clone(), init.quats.clone(), init.opacities.clone(), init.sh0.clone(), init.shN.clone(),
                         axes=init.axes, up=init.up, antialiased=init.antialiased, name=init.name)
        torch.manual_seed(s.seed)
        np_state = np.random.get_state()
        np.random.seed(s.seed)
        try:
            return _train(store, cams, s, dev, init, held, trained, check, progress, log)
        finally:
            np.random.set_state(np_state)


def _train(store, cams, s, dev, init, held, trained, check, progress, log) -> Result:
    centres = cams.centres().to(dev)
    if init is None:
        if cams.points is None:
            raise ValueError("the cameras carry no seed points (Solve cameras gives them)")
        pts, rgb = sor_filter(cams.points.to(dev), cams.colors.to(dev))
        log(f"seed points: {len(cams.points)} -> {len(pts)} after outlier removal")
        centre = pts.median(dim=0).values
        params0 = initial_params(pts, rgb, s.sh_degree, dev)
    else:
        params0 = {k: v.to(dev) for k, v in splat_params(init, s.sh_degree, dev).items()}
        centre = params0["means"].median(dim=0).values
    scene_scale = float((centres - centre).norm(dim=1).max()) * 1.1
    params = {k: torch.nn.Parameter(v.contiguous()) for k, v in params0.items()}
    rates = {"means": 1.6e-4 * scene_scale * (s.lr_mult if init is not None else 1.0), "scales": 5e-3, "quats": 1e-3,
             "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20.0}
    opt = {k: torch.optim.Adam([{"params": params[k], "lr": rates[k], "name": k}], eps=1e-15) for k in params}
    sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / s.steps))
    mcmc = MCMC(cap_max=s.cap_max, noise_lr=s.noise_lr, refine_start_iter=s.refine_start, refine_stop_iter=int(s.steps * 0.8),
                min_opacity=s.min_opacity)
    base = cams.viewmats[trained].to(dev)
    pose_d = torch.zeros(len(trained), 6, device=dev, requires_grad=True)
    pose_opt = torch.optim.Adam([pose_d], lr=s.pose_lr, weight_decay=1e-5) if s.pose_refine else None
    pose_sched = (torch.optim.lr_scheduler.ExponentialLR(pose_opt, gamma=0.1 ** (1.0 / max(1, s.steps - s.pose_start)))
                  if pose_opt is not None else None)

    def pose(i: int, refined: bool) -> torch.Tensor:
        if not refined:
            return base[i]
        d = torch.eye(4, device=dev)
        d = torch.cat([torch.cat([C.rodrigues(pose_d[i, 3:]), pose_d[i, :3, None]], 1), d[3:]], 0)
        return d @ base[i]

    log(f"training {len(trained)} frames ({len(held)} held out) at {cams.width} x {cams.height}, {len(params0['means'])} Gaussians "
        f"to start, cap {s.cap_max}, SH {s.sh_degree}, scene scale {scene_scale:.3f}")
    psnrs: list[float] = []
    for step in range(s.steps):
        check()
        i = int(torch.randint(len(trained), (1,)))
        im, mk = store.get(trained[i], dev)
        bg = torch.rand(3, device=dev)
        gt = im * mk[..., None] + bg * (1.0 - mk[..., None])
        sh = s.sh_degree if init is not None else min(s.sh_degree, step // 1000)
        refined = pose_opt is not None and step >= s.pose_start
        cam = C.camera(cams, trained[i], viewmat=pose(i, refined))

        def image_loss(rgb, alpha):
            pred = rgb + bg * (1.0 - alpha[..., None])
            loss = 0.8 * (pred - gt).abs().mean() + 0.2 * (1.0 - ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
            if s.alpha_weight > 0:
                loss = loss + s.alpha_weight * (alpha - mk).abs().mean()
            return loss

        rgb, alpha, _ = draw(params, cam, sh, s.antialiased, image_loss, s.max_pairs)
        reg = s.opacity_reg * torch.sigmoid(params["opacities"]).mean()
        scales = torch.exp(params["scales"])
        reg = reg + s.scale_reg * scales.mean()
        if s.aniso_weight > 0:
            reg = reg + s.aniso_weight * F.relu(scales.max(dim=-1).values / scales.min(dim=-1).values.clamp_min(1e-6) - 8.0).mean()
        if s.sh_degree > 0 and s.sh_reg > 0 and params["shN"].numel():
            reg = reg + s.sh_reg * (params["shN"] ** 2).mean()
        reg.backward()
        for o in opt.values():
            o.step()
            o.zero_grad(set_to_none=True)
        if refined:
            pose_opt.step()
            pose_opt.zero_grad(set_to_none=True)
            pose_sched.step()
        elif pose_d.grad is not None:
            pose_d.grad = None
        sched.step()
        mcmc.step(params, opt, step, lr=opt["means"].param_groups[0]["lr"])
        with torch.no_grad():
            psnrs.append(psnr(rgb + bg * (1.0 - alpha[..., None]), gt))
        if step % s.log_every == 0 or step == s.steps - 1:
            progress(step + 1, s.steps)
            if step % (s.log_every * 20) == 0 or step == s.steps - 1:
                log(f"step {step}: PSNR {np.mean(psnrs[-300:]):.2f} dB, {len(params['means'])} Gaussians")

    with torch.no_grad():
        p = {k: v.detach() for k, v in params.items()}
        opac, sc = torch.sigmoid(p["opacities"]), torch.exp(p["scales"])
        keep = (opac >= s.prune_opacity) & (sc.max(dim=-1).values <= s.prune_scale * scene_scale)
        keep &= (p["means"] - centre).norm(dim=-1) <= 2.5 * scene_scale
        pruned = int((~keep).sum())
        p = {k: v[keep] for k, v in p.items()}
        if len(p["means"]) == 0:
            raise ValueError("every Gaussian was pruned; the training did not converge")
        refined_mats = {f: pose(i, pose_opt is not None).detach().cpu() for i, f in enumerate(trained)}
        views = torch.stack([refined_mats[f] if f in refined_mats else camera_between(refined_mats, cams.groups, f, cams.viewmats[f])
                             for f in range(cams.count)])
        out_cams = Cameras(views, cams.intrinsics, cams.width, cams.height, groups=cams.groups, solved=cams.solved, depth=cams.depth,
                           confidence=cams.confidence, points=cams.points, colors=cams.colors, name=cams.name)
        # Held-out PSNR inside the matte, over grey (H3-Splat).
        scores = []
        for f in held:
            check()
            im, mk = store.get(f, dev)
            sel = mk > 0.5
            if not bool(sel.any()):
                continue
            rgb, alpha, _ = draw(p, C.camera(out_cams, f, viewmat=views[f].to(dev)), s.sh_degree, s.antialiased, max_pairs=s.max_pairs)
            pred = (rgb + EVAL_GREY * (1 - alpha[..., None])).clamp(0, 1)
            scores.append(psnr((pred * 255).round()[sel] / 255, (im * 255).round()[sel] / 255))
        held_psnr = float(np.mean(scores)) if scores else None
        # Upright: centred on the median, y down along the first video's camera up, the first camera in front.
        centre_up = p["means"].median(dim=0).values.cpu()
        frame = C.subject_frame(out_cams, centre_up)
        r = torch.stack([frame.right, -frame.up, -frame.front]).float()
        up_p = turned({k: v.cpu() for k, v in p.items()}, r, centre_up, s.sh_degree)
        to_world = torch.eye(4)
        to_world[:3, :3], to_world[:3, 3] = r.T, centre_up
        up_cams = Cameras(out_cams.viewmats @ to_world, cams.intrinsics, cams.width, cams.height, groups=cams.groups, solved=cams.solved,
                          depth=cams.depth, confidence=cams.confidence,
                          points=None if cams.points is None else (cams.points - centre_up) @ r.T, colors=cams.colors, name=cams.name)
        splat = Splat(up_p["means"], up_p["scales"], up_p["quats"], up_p["opacities"], up_p["sh0"], up_p["shN"], axes="opencv",
                      up=(0.0, -1.0, 0.0), antialiased=s.antialiased, name="trained splat")
    return Result(splat, up_cams, held_psnr, float(np.mean(psnrs[-300:])), held, trained, pruned)
