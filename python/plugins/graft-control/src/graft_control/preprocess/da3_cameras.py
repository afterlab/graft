"""Depth Anything 3 cameras: the camera decoder's pose encoding, and cameras from the ray branch.

Adapted from ByteDance-Seed/Depth-Anything-3 (Apache-2.0, see networks_SOURCE.md): `model/utils/transform.py`
(pose_encoding_to_extri_intri, quat_to_mat: translation, an x y z w quaternion that need not be of unit length, and the two fields of
view), `utils/geometry.py` (affine_inverse, the unprojection of a normalised pixel grid) and `utils/ray_utils.py` (camray_to_caminfo:
per view, a weighted RANSAC homography from the identity camera's grid to the predicted ray directions, split by a QL decomposition
into the rotation and the intrinsics; the camera centre is the confidence-weighted mean of the predicted ray origins). The random
samples of the RANSAC come from torch's generator, drawn in the release's order, so a seeded run draws the same ones.

All cameras are OpenCV's (x right, y down, z forward); extrinsics are world to camera `[..., 3, 4]`, intrinsics in pixels of the
network's input.
"""

from __future__ import annotations

import torch

RANSAC_ITERS = 100
RANSAC_SAMPLE_RATIO = 0.3
RANSAC_POINTS = 8
RANSAC_THRESHOLD = 0.2
RANSAC_MAX_INLIERS = 8000
Z_THRESHOLD = 1e-4


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """x y z w quaternions (scalar last, any length) -> rotation matrices."""
    i, j, k, r = torch.unbind(q, -1)
    two_s = 2.0 / (q * q).sum(-1)
    o = torch.stack((1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
                     two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
                     two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j)), -1)
    return o.reshape(q.shape[:-1] + (3, 3))


def affine_inverse(a: torch.Tensor) -> torch.Tensor:
    """The inverse of rigid transforms `[..., 3, 4]` or `[..., 4, 4]` (a 3 x 4 stays 3 x 4)."""
    r, t, p = a[..., :3, :3], a[..., :3, 3:], a[..., 3:, :]
    return torch.cat([torch.cat([r.mT, -r.mT @ t], dim=-1), p], dim=-2)


def pose_encoding_to_cameras(pose: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The camera decoder's `[B, S, 9]` (translation, quaternion, fov y, fov x) -> world-to-camera `[B, S, 3, 4]` and intrinsics
    `[B, S, 3, 3]` (principal point at the centre). The encoding is camera to world; it is inverted as the release does."""
    c2w = torch.cat([quat_to_mat(pose[..., 3:7]), pose[..., :3, None]], dim=-1)
    fy = (height / 2.0) / torch.clamp(torch.tan(pose[..., 7] / 2.0), 1e-6)
    fx = (width / 2.0) / torch.clamp(torch.tan(pose[..., 8] / 2.0), 1e-6)
    k = torch.zeros(pose.shape[:2] + (3, 3), device=pose.device)
    k[..., 0, 0], k[..., 1, 1], k[..., 0, 2], k[..., 1, 2], k[..., 2, 2] = fx, fy, width / 2, height / 2, 1.0
    return affine_inverse(c2w), k


def _homography(src: torch.Tensor, dst: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Weighted least-squares homographies `[B, 3, 3]` from point sets `[B, K, 2]` (the DLT system solved by SVD)."""
    w = w.sqrt().unsqueeze(-1)
    x, y, u, v = src[..., 0:1], src[..., 1:2], dst[..., 0:1], dst[..., 1:2]
    z = torch.zeros_like(x)
    a1 = torch.cat([-x * w, -y * w, -w, z, z, z, x * u * w, y * u * w, u * w], dim=-1)
    a2 = torch.cat([z, z, z, -x * w, -y * w, -w, x * v * w, y * v * w, v * w], dim=-1)
    _, _, vh = torch.linalg.svd(torch.cat([a1, a2], dim=-2))
    h = vh[..., -1, :].reshape(*src.shape[:-2], 3, 3)
    return h / h[..., 2:3, 2:3]


def _ransac_homographies(src: torch.Tensor, dst: torch.Tensor, weight: torch.Tensor, n_sample: int, samples: torch.Tensor) -> torch.Tensor:
    """The release's ransac_find_homography_weighted_fast_batch: `samples [iters, points]` index the `n_sample` most confident
    points of each view; the hypothesis with the largest inlier weight is refitted on its inliers."""
    b, n, _ = src.shape
    dev = src.device
    cand = torch.argsort(weight, descending=True, dim=1)[:, :n_sample]
    idx = cand[:, samples]
    bi = torch.arange(b, device=dev).view(b, 1, 1).expand_as(idx)
    hyp = _homography(src[bi, idx].flatten(0, 1), dst[bi, idx].flatten(0, 1), weight[bi, idx].flatten(0, 1)).unflatten(0, idx.shape[:2])
    homo = torch.cat([src, torch.ones(b, n, 1, dtype=src.dtype, device=dev)], dim=2)
    proj = torch.bmm(homo.unsqueeze(1).expand(b, len(samples), n, 3).reshape(-1, n, 3), hyp.reshape(-1, 3, 3).transpose(1, 2))
    xy = (proj[..., :2] / proj[..., 2:3]).reshape(b, len(samples), n, 2)
    inlier = ((xy - dst.unsqueeze(1)) ** 2).sum(dim=3).sqrt() < RANSAC_THRESHOLD
    best = (inlier * weight.unsqueeze(1)).sum(dim=2).argmax(dim=1)
    out = []
    for v in range(b):
        mask = inlier[v, best[v]]
        s, d, w = src[v][mask], dst[v][mask], weight[v][mask]
        order = torch.argsort(w, descending=True)
        if len(order) > RANSAC_MAX_INLIERS:
            order = order[: max(int(len(order) * 0.95), RANSAC_MAX_INLIERS)]
            order = order[torch.randperm(len(order), device=dev)[:RANSAC_MAX_INLIERS]]
        out.append(_homography(s[order][None], d[order][None], w[order][None])[0])
    return torch.stack(out)


def _ql(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p = torch.tensor([[0, 0, 1], [0, 1, 0], [1, 0, 0]], device=a.device).float()
    q_t, r_t = torch.linalg.qr(a @ p)
    q, l = q_t @ p, p @ r_t @ p
    d = torch.sign(torch.diag(l))
    return q * d[None], l * d[:, None]


def rays_to_cameras(ray: torch.Tensor, conf: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ray branch's maps `ray [B, S, h, w, 6]` (direction, origin) and `conf [B, S, h, w]` -> world-to-camera `[B, S, 3, 4]`
    and intrinsics `[B, S, 3, 3]` in pixels of a `width` x `height` input (the release's get_extrinsic_from_camray and
    _process_ray_pose_estimation)."""
    b, s, ny, nx, _ = ray.shape
    dev = ray.device
    # The identity camera of a 2 x 2 image plane, unprojected at depth 1 on the patch grid.
    gy, gx = torch.meshgrid(torch.linspace(-(1 - 1 / ny) + 1, (1 - 1 / ny) + 1, ny, dtype=torch.float32, device=dev),
                            torch.linspace(-(1 - 1 / nx) + 1, (1 - 1 / nx) + 1, nx, dtype=torch.float32, device=dev), indexing="ij")
    k_id = torch.eye(3, dtype=ray.dtype, device=dev)
    k_id[0, 2] = k_id[1, 2] = 1.0
    pix = torch.stack((gx, gy, torch.ones_like(gx)), dim=-1)
    plane = torch.einsum("ij,hwj->hwi", torch.inverse(k_id), pix).reshape(1, ny * nx, 3).expand(b * s, -1, -1)
    rays = ray.reshape(b * s, ny * nx, 6)
    weight = conf.reshape(b * s, ny * nx).clone()
    n = ny * nx
    n_sample = max(RANSAC_POINTS, int(n * RANSAC_SAMPLE_RATIO))
    samples = torch.stack([torch.randperm(n_sample, device=dev)[:RANSAC_POINTS] for _ in range(RANSAC_ITERS)], dim=0)
    origin, target = plane.clone(), rays[:, :, :3].clone()
    z_ok = (target[:, :, 2].abs() > Z_THRESHOLD) & (origin[:, :, 2].abs() > Z_THRESHOLD)
    for p in (origin, target):
        p[:, :, 0][z_ok] /= p[:, :, 2][z_ok]
        p[:, :, 1][z_ok] /= p[:, :, 2][z_ok]
    weight[~z_ok] = 0
    hs = []
    for i in range(0, b * s, 2):  # the release fits two views at a time
        h = _ransac_homographies(origin[i:i + 2, :, :2], target[i:i + 2, :, :2], weight[i:i + 2], n_sample, samples)
        flip = torch.linalg.det(h) < 0
        h[flip] = -h[flip]
        hs.append(h)
    rot, focal, pp = [], [], []
    for h in torch.cat(hs):
        r, l = _ql(h)
        l = l / l[2][2]
        rot.append(r)
        focal.append(torch.stack((l[0][0], l[1][1])))
        pp.append(torch.stack((l[2][0], l[2][1])))
    rot, focal, pp = torch.stack(rot), 1.0 / torch.stack(focal), torch.stack(pp) + 1.0
    centre = torch.sum(rays[:, :, 3:] * weight.unsqueeze(-1), dim=1) / torch.sum(weight, dim=-1, keepdim=True)
    c2w = torch.cat([rot, centre[..., None]], dim=-1).reshape(b, s, 3, 4)
    k = torch.eye(3, device=dev)[None, None].repeat(b, s, 1, 1)
    focal, pp = focal.reshape(b, s, 2), pp.reshape(b, s, 2)
    k[..., 0, 0], k[..., 1, 1] = focal[..., 0] / 2 * width, focal[..., 1] / 2 * height
    k[..., 0, 2], k[..., 1, 2] = pp[..., 0] * width * 0.5, pp[..., 1] * height * 0.5
    return affine_inverse(c2w), k
