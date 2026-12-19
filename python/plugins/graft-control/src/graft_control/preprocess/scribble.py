"""Scribble maps: thick hand-drawn looking lines from HED, PiDiNet or a difference-of-Gaussians filter.

hed and pidinet thin the soft edge by non-maximum suppression at `threshold` as the reference scribble preprocessors do,
thin what survives to its one-pixel centre line (the four-direction suppression keeps plateaus several pixels wide) and widen
that skeleton to strokes about three pixels wide (a round brush of STROKE pixels, closing the small gaps
the suppression leaves). The reference's own widening (a sigma-3 blur binarised at 4/255) paints strokes about 12 pixels
wide at any map size, which reads as a marker rather than a pen at 1024 and up. xdog needs no
weights: an extended difference of Gaussians (Winnemoeller et al. 2012) on the luminance. `thin` reduces strokes to
one pixel.
"""

from __future__ import annotations

import cv2
import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_control.preprocess import common as c
from graft_control.preprocess import pidinet, softedge

MODES = ["hed", "pidinet", "xdog"]
NMS_SIGMA = 3.0
STROKE = 3  # stroke width in pixels of the map
XDOG_SIGMA, XDOG_K, XDOG_P, XDOG_PHI = 1.0, 1.6, 20.0, 40.0


def nms(edge: np.ndarray, threshold: float, sigma: float = NMS_SIGMA) -> np.ndarray:
    """Non-maximum suppression along four directions on a blurred 0..255 edge map -> uint8 0/255 skeleton."""
    x = cv2.GaussianBlur(edge.astype(np.float32), (0, 0), sigma)
    kernels = [np.array(k, dtype=np.uint8) for k in (
        [[0, 0, 0], [1, 1, 1], [0, 0, 0]], [[0, 1, 0], [0, 1, 0], [0, 1, 0]],
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 0, 1], [0, 1, 0], [1, 0, 0]])]
    y = np.zeros_like(x)
    for k in kernels:
        np.putmask(y, cv2.dilate(x, kernel=k) == x, x)
    return np.where(y > threshold, 255, 0).astype(np.uint8)


def thicken(mask255: np.ndarray, width: int = STROKE) -> np.ndarray:
    """The one-pixel skeleton (uint8 0/255) widened to strokes `width` pixels wide: a one-pixel closing joins the
    suppression's single-pixel gaps, then a round brush of that width paints over the skeleton."""
    closed = cv2.morphologyEx(mask255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if width <= 1:
        return closed
    return cv2.dilate(closed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width)))


def thin_strokes(mask: np.ndarray, max_iter: int = 64) -> np.ndarray:
    """Zhang-Suen thinning of a 0/255 mask to one-pixel lines."""
    img = np.pad(mask > 0, 1).astype(np.uint8)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p = [img[0:-2, 1:-1], img[0:-2, 2:], img[1:-1, 2:], img[2:, 2:], img[2:, 1:-1], img[2:, 0:-2], img[1:-1, 0:-2], img[0:-2, 0:-2]]
            centre = img[1:-1, 1:-1]
            neighbours = sum(p)
            seq = p + [p[0]]
            transitions = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                cond = (p[0] * p[2] * p[4] == 0) & (p[2] * p[4] * p[6] == 0)
            else:
                cond = (p[0] * p[2] * p[6] == 0) & (p[0] * p[4] * p[6] == 0)
            kill = (centre == 1) & (neighbours >= 2) & (neighbours <= 6) & (transitions == 1) & cond
            if kill.any():
                img[1:-1, 1:-1][kill] = 0
                changed = True
        if not changed:
            break
    return (img[1:-1, 1:-1] * 255).astype(np.uint8)


def xdog_lines(frame: np.ndarray, threshold: float) -> np.ndarray:
    """`[h, w, 3]` uint8 -> `[h, w]` float 0..1, white lines on black. A higher threshold keeps only stronger lines."""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape
    s = XDOG_SIGMA * max(0.5, min(h, w) / 512.0)
    d = (1.0 + XDOG_P) * cv2.GaussianBlur(gray, (0, 0), s) - XDOG_P * cv2.GaussianBlur(gray, (0, 0), s * XDOG_K)
    eps = -(0.005 + 0.25 * threshold)  # flat areas (D = 0) stay white; only strongly negative D becomes a line
    u = np.where(d >= eps, 1.0, 1.0 + np.tanh(XDOG_PHI * (d - eps)))
    return np.clip(1.0 - u, 0.0, 1.0).astype(np.float32)


def scribble_from_edge(edge01: np.ndarray, threshold: float, thin: bool) -> np.ndarray:
    # the four-direction suppression keeps plateaus several pixels wide along straight edges: thin them to the centre line
    # first, so the stroke width is set by the brush alone
    band = nms(edge01 * 255.0, threshold * 255.0)
    band = np.where(cv2.GaussianBlur(band, (0, 0), 1.0) > 64, 255, 0).astype(np.uint8)  # smooth ragged sides: fewer spurs
    skeleton = thin_strokes(band)
    strokes = skeleton if thin else thicken(skeleton)
    return strokes.astype(np.float32) / 255.0


def scribble_frames(frames: np.ndarray, resolution: int, edge_fn, threshold: float, thin: bool, ctx: g.Context) -> np.ndarray:
    return c.per_frame(frames, resolution, lambda f: scribble_from_edge(edge_fn(f), threshold, thin), ctx=ctx, activity="scribble")


@g.node(
    id="Scribble",
    version="1.0",
    title="Scribble",
    category="control/preprocessors",
    keywords=["ScribblePreprocessor", "scribble", "hed scribble", "pidinet scribble", "xdog", "sketch"],
    description="Scribble map for ControlNets: white strokes on black. hed and pidinet use soft-edge weights (HED or "
                "PiDiNet) and the reference non-maximum suppression; xdog needs no weights. Thin keeps one-pixel lines.",
    inputs=[
        c.image_input(),
        In("mode", "String", default="hed", choices=MODES, description="Where the strokes come from."),
        In("model", "ModelFile<annotator>", optional=True, widget=g.w.model("annotator", ("hed", "pidinet")),
           description="HED or PiDiNet weights for the mode (not used by xdog)."),
        In("threshold", "Float", default=0.5, min=0.0, max=1.0, step=0.01,
           description="Edge strength a stroke must reach (xdog: how strong a line must be)."),
        In("thin", "Bool", default=False, description="Reduce strokes to one-pixel lines."),
        c.resolution_input(),
        c.device_input(),
        g.residency_input(),
    ],
    outputs=[Out("map", "Image")],
    device="gpu", models=["model"],
)
def scribble(ctx: g.Context, *, image, mode: str = "hed", model=None, threshold: float = 0.5, thin: bool = False,
             resolution: int = 1024, device: str = "auto", residency: str = "auto") -> dict:
    resolution = c.check_resolution(resolution)
    if mode not in MODES:
        raise g.UserError(f"mode must be one of {MODES}, got {mode!r}")
    frames = c.frames_u8(image)
    if mode == "xdog":
        edge_fn = lambda f: xdog_lines(f, float(threshold))  # noqa: E731
        maps = c.per_frame(frames, resolution, lambda f: _finish(edge_fn(f), bool(thin)), ctx=ctx, activity="scribble")
        return {"map": c.map_value(maps)}
    if model is None:
        raise g.UserError(f"mode {mode} needs {'HED' if mode == 'hed' else 'PiDiNet'} annotator weights in model")
    dev = c.torch_device(ctx, device)
    build = softedge.build if mode == "hed" else pidinet.build
    entry = c.manager_entry(ctx, model, softedge.TAG if mode == "hed" else pidinet.TAG, build, residency=residency)
    with ctx.models.use(entry, device=dev), torch.inference_mode():
        if mode == "hed":
            edge_fn = lambda f: softedge.hed_edge(entry.module, f, dev, False)  # noqa: E731
        else:
            edge_fn = lambda f: pidinet.pidinet_edge(entry.module, f, dev)  # noqa: E731
        maps = scribble_frames(frames, resolution, edge_fn, float(threshold), bool(thin), ctx)
    return {"map": c.map_value(maps)}


def _finish(lines01: np.ndarray, thin: bool) -> np.ndarray:
    if not thin:
        return lines01
    return thin_strokes((lines01 > 0.5).astype(np.uint8) * 255).astype(np.float32) / 255.0
