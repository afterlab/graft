"""Solve cameras: the pinhole cameras and depth of every frame of one or more videos of one scene, in one frame of reference, with
Depth Anything 3 (the multi-view checkpoints: DA3-LARGE-1.1, DA3-LARGE, DA3-BASE, DA3-SMALL).

The videos are joined in order at the first one's size, as ComfyUI-H3-Splat joins its takes (MIT, behaviour only). At most
`max_frames` of them are solved, every n-th frame of each video from its first; the others get cameras placed between the solved
ones of their video (rotation by slerp, centre on the line). Each solved frame is padded to a square with neutral grey 150 (the
H3-Splat rule) and resized to `resolution` the way the release does (area when shrinking, cubic when growing); the views go through
the network together, so their cameras share one frame of reference: the reference view's camera (the release's rule chooses it).
All frames share one camera (the median focal lengths, the principal point at the centre), as H3-Splat writes one PINHOLE camera.

The seed points for Train splat are the solved depth unprojected where the matte (eroded by 2 px on the network's grid) says
foreground and the confidence is in the top 45% (H3-Splat's CONF 55), at most `max_points` of them, picked with a fixed seed.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_control.preprocess import common as c
from graft_control.preprocess import da3
from graft_core.toolkit.cameras import CAMERAS, Cameras
from graft_core.toolkit.weights import read_state_dict

TAG = "depth_anything_3_views"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_GREY = 150  # ComfyUI-H3-Splat's neutral grey for the square padding of portrait or landscape frames
TAKES = 6  # videos one node takes, as H3TrainGaussianSplat
POSES = ["camera", "rays"]
ERODE = 5  # px on the network's grid: the matte's 2 px erosion before unprojecting (H3-Splat)
SEED_POINTS = 0  # the generator seed of the point pick
RANSAC_SEED = 0
CAMERAS_TY = f"Opaque<{CAMERAS}>"


def build(path: Path) -> torch.nn.Module:
    if path.suffix.lower() != ".safetensors":
        raise g.UserError(f"{path.name}: the Depth Anything 3 model must be a model.safetensors file")
    raw = read_state_dict(path)
    names = da3.strip_prefix(raw)
    try:
        cfg = da3.infer_config({k: tuple(raw[v].shape) for k, v in names.items()})
    except ValueError as exc:
        raise g.UserError(f"{path.name}: {exc}") from exc
    if not cfg.dual or "cam_dec.fc_t.weight" not in names:
        raise g.UserError(f"{path.name} sees one picture at a time (a mono or metric variant); solving cameras needs a multi-view "
                          "checkpoint such as DA3-LARGE-1.1, DA3-BASE or DA3-SMALL")
    with torch.device("meta"):
        net = da3.DepthAnything3(cfg, views=True)
    state = da3.fill_shared({k: raw[v] for k, v in names.items() if not da3.is_unused(k, views=True)})
    missing, unexpected = set(net.state_dict()) - set(state), set(state) - set(net.state_dict())
    if missing or unexpected:
        raise g.UserError(f"{path.name} does not match the Depth Anything 3 layout "
                          f"({len(missing)} tensors missing, {len(unexpected)} unexpected)")
    net.load_state_dict(state, assign=True)
    return net.float().eval().requires_grad_(False)


def join_takes(takes: list[tuple[np.ndarray, np.ndarray | None]]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Frames `[N, H, W, 3]` uint8 and mattes `[N, H, W]` float of every take at the first one's size, and the frames per take."""
    h, w = takes[0][0].shape[1:3]
    frames, mattes, groups = [], [], []
    for i, (f, m) in enumerate(takes, 1):
        if m is not None and len(m) != len(f):
            raise g.UserError(f"matte {i} has {len(m)} frames, its video {len(f)}")
        if f.shape[1:3] != (h, w):
            f = np.stack([c.resize(x, h, w) for x in f])
        if m is None:
            m = np.ones(f.shape[:3], dtype=np.float32)
        elif m.shape[1:3] != (h, w):
            m = np.stack([cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR) for x in m])
        frames.append(f)
        mattes.append(m.astype(np.float32))
        groups.append(len(f))
    return np.concatenate(frames), np.concatenate(mattes), groups


def solved_frames(groups: list[int], max_frames: int) -> list[int]:
    """Every n-th frame of each video from its first, n the smallest stride that keeps the count within `max_frames`."""
    step = max(1, math.ceil(sum(groups) / max_frames))
    while True:
        keys, start = [], 0
        for n in groups:
            keys += list(range(start, start + n, step))
            start += n
        if len(keys) <= max_frames or step >= max(groups):
            return keys
        step += 1


def square(frame: np.ndarray, size: int) -> np.ndarray:
    """A frame centred on a square of neutral grey, resized to `size` as the release resizes (area down, cubic up)."""
    h, w = frame.shape[:2]
    side = max(h, w)
    sq = np.full((side, side, 3), PAD_GREY, dtype=np.uint8)
    sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = frame
    if side == size:
        return sq
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_CUBIC if size > side else cv2.INTER_AREA)


def rotation_slerp(ra: np.ndarray, rb: np.ndarray, t: float) -> np.ndarray:
    rel = rb @ ra.T
    angle = math.acos(max(-1.0, min(1.0, (np.trace(rel) - 1) / 2)))
    if angle < 1e-9:
        return ra.copy()
    axis = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]) / (2 * math.sin(angle))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    turn = np.eye(3) + math.sin(angle * t) * k + (1 - math.cos(angle * t)) * k @ k
    return turn @ ra


def between(va: np.ndarray, vb: np.ndarray, t: float) -> np.ndarray:
    """A world-to-camera matrix `t` of the way from `va` to `vb`: rotation by slerp, centre on the line (H3-Splat's slerp_pose)."""
    ca, cb = -va[:3, :3].T @ va[:3, 3], -vb[:3, :3].T @ vb[:3, 3]
    r = rotation_slerp(va[:3, :3], vb[:3, :3], t)
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = r, -r @ (ca * (1 - t) + cb * t)
    return out


def fill_cameras(solved: dict[int, np.ndarray], groups: list[int]) -> np.ndarray:
    """World-to-camera `[N, 4, 4]` of every frame: the solved ones as they are, the others between the solved ones of their video
    (before the first or after the last one: the nearest)."""
    out, start = [], 0
    for n in groups:
        keys = sorted(k for k in solved if start <= k < start + n)
        for f in range(start, start + n):
            before = [k for k in keys if k <= f]
            after = [k for k in keys if k >= f]
            if not before or not after:
                out.append(solved[(before or after)[-1 if before else 0]])
            elif before[-1] == after[0]:
                out.append(solved[f])
            else:
                a, b = before[-1], after[0]
                out.append(between(solved[a], solved[b], (f - a) / (b - a)))
        start += n
    return np.stack(out)


def erode(mask: np.ndarray, k: int) -> np.ndarray:
    return cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


@g.node(
    id="SolveCamerasDA3",
    version="1.0",
    title="Solve cameras (Depth Anything 3)",
    category="3d/splat",
    keywords=["camera solve", "structure from motion", "sfm", "camera poses", "multi-view depth", "Depth Anything 3", "DA3", "colmap",
              "gaussian splat training", "orbit video"],
    description="The cameras and depth of every frame of one or more videos of one scene (an orbit around an object, takes at other "
                "heights), in one frame of reference, with the multi-view Depth Anything 3 checkpoints (DA3-LARGE-1.1 recommended). "
                "Gives the cameras Train splat needs, the frames and mattes joined in order, a seed point cloud from the depth "
                "inside the mattes, and a depth picture per frame. Frames that are not solved get cameras between the solved ones. "
                "For DA3-LARGE-1.1 the model card names Apache-2.0 and the authors' GitHub table CC BY-NC 4.0: commercial use is "
                "not settled.",
    inputs=[
        In("frames", "Image", description="The first video's frames (for a splat: the eye-level orbit)."),
        In("matte", "Mask", optional=True, description="Foreground of the first video (BiRefNet); none = the whole frame."),
        *[x for i in range(2, TAKES + 1) for x in (
            In(f"frames_{i}", "Image", optional=True, description=f"Video {i}'s frames (resized to the first video's size)."),
            In(f"matte_{i}", "Mask", optional=True, description=f"Foreground of video {i}."))],
        c.model_input("model", "A multi-view Depth Anything 3 checkpoint (model.safetensors of DA3-LARGE-1.1, DA3-BASE or DA3-SMALL).",
                      "depth_anything_3"),
        In("max_frames", "Int", default=170, min=2, max=1000,
           description="Frames solved at most (every n-th of each video); all views go through the network at once."),
        In("resolution", "Int", default=504, min=56, max=1022, step=14,
           description="Side of the square the network sees (the release's 504)."),
        In("pose", "String", default="rays", choices=POSES, advanced=True,
           description="rays solves the cameras from the ray maps (steadier all round a subject); camera reads the camera head (the "
                       "release's default, faster, but it can take the back of a subject for its front)."),
        In("reference", "String", default="saddle_balanced", choices=list(da3.REF_STRATEGIES), advanced=True,
           description="How the view the world frame is taken from is chosen (from three views on), by the release's rules."),
        In("confidence", "Float", default=55.0, min=0.0, max=99.0, step=1.0, advanced=True,
           description="Seed points: only depth above this percentile of the confidence."),
        In("max_points", "Int", default=150000, min=1000, max=5000000, advanced=True, description="Seed points at most."),
        c.device_input(),
        g.residency_input(),
    ],
    outputs=[Out("cameras", CAMERAS_TY), Out("frames", "Image", description="Every video's frames, joined in order."),
             Out("mattes", "Mask", description="Their mattes, joined in order (1 where none was given)."),
             Out("depth", "Image", description="The solved frames' depth (near = white)."), Out("info", "String")],
    device="gpu", models=["model"],
)
def solve_cameras_da3(ctx: g.Context, *, frames, matte=None, model, max_frames: int = 170, resolution: int = 504, pose: str = "rays",
                      reference: str = "saddle_balanced", confidence: float = 55.0, max_points: int = 150000, device: str = "auto",
                      residency: str = "auto", **more) -> dict:
    if pose not in POSES or reference not in da3.REF_STRATEGIES:
        raise g.UserError(f"pose must be one of {POSES} and reference one of {list(da3.REF_STRATEGIES)}")
    if resolution % da3.PATCH:
        raise g.UserError(f"resolution must be a multiple of {da3.PATCH}, got {resolution}")
    takes = [(c.frames_u8(frames), None if matte is None else matte.tensor.detach().cpu().float().numpy())]
    for i in range(2, TAKES + 1):
        f, m = more.get(f"frames_{i}"), more.get(f"matte_{i}")
        if f is None:
            if m is not None:
                raise g.UserError(f"matte_{i} is connected but frames_{i} is not")
            continue
        takes.append((c.frames_u8(f), None if m is None else m.tensor.detach().cpu().float().numpy()))
    all_frames, all_mattes, groups = join_takes(takes)
    n, h, w = all_frames.shape[:3]
    keys = solved_frames(groups, int(max_frames))
    if len(keys) < 2:
        raise g.UserError("solving cameras needs at least two frames")
    dev = c.torch_device(ctx, device)
    x = np.stack([(square(all_frames[k], resolution).astype(np.float32) / 255.0 - MEAN) / STD for k in keys])
    entry = c.manager_entry(ctx, model, TAG, build, residency=residency)
    ctx.progress(0, 1, "solving cameras")
    with ctx.models.use(entry, device=dev), torch.inference_mode():
        t = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))[None].to(dev)
        half = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else None
        # The ray pose's RANSAC draws its samples from torch's generator, as the release does: a fixed seed makes a run repeatable.
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(RANSAC_SEED)
            out = entry.module.views(t, reference=reference, pose=pose, autocast=half, check=ctx.check_cancelled)
        out = {k: v[0].float().cpu() for k, v in out.items() if k in ("depth", "confidence", "extrinsics", "intrinsics")}
    ctx.progress(1, 1, "solving cameras")
    side, r = max(h, w), resolution
    scale = side / r
    fx, fy = float(out["intrinsics"][:, 0, 0].median()) * scale, float(out["intrinsics"][:, 1, 1].median()) * scale
    k_frame = np.array([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]], dtype=np.float64)
    solved = {}
    for i, k in enumerate(keys):
        v = np.eye(4)
        v[:3] = out["extrinsics"][i].double().numpy()
        solved[k] = v
    viewmats = fill_cameras(solved, groups)
    # The frame's part of the network's square, and the depth on it.
    y0, y1 = round((side - h) / 2 / scale), round(((side - h) / 2 + h) / scale)
    x0, x1 = round((side - w) / 2 / scale), round(((side - w) / 2 + w) / scale)
    dh, dw = y1 - y0, x1 - x0
    depth = np.zeros((n, dh, dw), np.float32)
    conf = np.zeros((n, dh, dw), np.float32)
    for i, k in enumerate(keys):
        depth[k] = out["depth"][i, y0:y1, x0:x1].numpy()
        conf[k] = out["confidence"][i, y0:y1, x0:x1].numpy()
    points, colors = seed_points(all_frames, all_mattes, keys, depth, conf, viewmats, k_frame, (w, h), confidence, int(max_points))
    cams = Cameras(torch.from_numpy(viewmats), torch.from_numpy(np.repeat(k_frame[None], n, 0)), w, h, groups=groups,
                   solved=torch.tensor([f in solved for f in range(n)]), depth=torch.from_numpy(depth), confidence=torch.from_numpy(conf),
                   points=torch.from_numpy(points), colors=torch.from_numpy(colors))
    preview = np.stack([depth_picture(depth[k]) for k in keys])
    centres = cams.centres()
    spread = (centres - centres.mean(0)).norm(dim=1)
    info = (f"{len(keys)} of {n} frames solved ({len(groups)} video{'s' if len(groups) > 1 else ''}), {pose} pose, focal {fx:.0f} x {fy:.0f} px "
            f"for {w} x {h}, {len(points)} seed points, camera spread {float(spread.min()):.3f}-{float(spread.max()):.3f}")
    ctx.log.info("%s", info)
    return {"cameras": cams, "frames": g.ImageValue(torch.from_numpy(all_frames).float().div_(255.0)),
            "mattes": g.MaskValue(torch.from_numpy(all_mattes).clamp_(0, 1)), "depth": c.map_value(preview), "info": info}


def seed_points(frames: np.ndarray, mattes: np.ndarray, keys: list[int], depth: np.ndarray, conf: np.ndarray, viewmats: np.ndarray,
                k_frame: np.ndarray, size: tuple[int, int], percentile: float, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """World points `[N, 3]` and colours `[N, 3]` of the solved depth inside the eroded mattes above the confidence percentile."""
    w, h = size
    dh, dw = depth.shape[1:]
    sx, sy = dw / w, dh / h
    kd = k_frame.copy()
    kd[0] *= sx
    kd[1] *= sy
    kinv = np.linalg.inv(kd)
    yy, xx = np.meshgrid(np.arange(dh) + 0.5, np.arange(dw) + 0.5, indexing="ij")
    pix = np.stack([xx, yy, np.ones_like(xx)], -1).reshape(-1, 3) @ kinv.T
    cut = np.percentile(np.stack([conf[k] for k in keys]), percentile)
    pts, cols = [], []
    for k in keys:
        fg = erode(cv2.resize(mattes[k], (dw, dh), interpolation=cv2.INTER_NEAREST) > 0.5, ERODE)
        keep = (fg & (conf[k] >= cut) & (depth[k] > 0)).reshape(-1)
        cam = pix[keep] * depth[k].reshape(-1)[keep, None]
        c2w = np.linalg.inv(viewmats[k])
        pts.append(cam @ c2w[:3, :3].T + c2w[:3, 3])
        cols.append(cv2.resize(frames[k], (dw, dh), interpolation=cv2.INTER_AREA).reshape(-1, 3)[keep] / 255.0)
    p, col = np.concatenate(pts).astype(np.float32), np.concatenate(cols).astype(np.float32)
    if len(p) == 0:
        raise g.UserError("no depth is inside the mattes with enough confidence; check the mattes or lower confidence")
    if len(p) > limit:
        pick = np.random.default_rng(SEED_POINTS).choice(len(p), limit, replace=False)
        p, col = p[pick], col[pick]
    return p, col


def depth_picture(d: np.ndarray) -> np.ndarray:
    v = 1.0 / np.maximum(d, 1e-6)
    lo, hi = np.percentile(v, (1, 99))
    return np.clip((v - lo) / (hi - lo), 0, 1).astype(np.float32) if hi - lo > 1e-12 else np.zeros_like(v)
