"""Renders of a trained splat for its next stage, as tazmannner/ComfyUI-H3-Splat's nodes make them (MIT; behaviour, see SOURCE.md):
camera rings along the cameras' own takes plus a close orbit of the head (H3RenderSplatOrbit), depth-clay or colour camera-guide
orbits high, overhead and low with their first frames as stills (H3SplatCameraGuides), and the reference views of the first video:
front, right, back and left, a face crop, a six-angle head grid and a four-view body sheet (H3SplatReferenceViews).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from PIL import Image, ImageDraw

from graft_3d.splat import cameras as C
from graft_3d.splat.rasterize import Camera, expected_depth, render
from graft_3d.splat.value import Splat
from graft_core.toolkit.cameras import Cameras

GREY = 0.59  # H3-Splat's background for renders
PAD = (150, 150, 150)  # and for the reference pictures
SOLID = 0.4  # opacity of the Gaussians the subject's centre and height are measured on
START_AZ, OVER_LO = -50.0, 65.0
GUIDE_HEIGHT, STILL_HEIGHT = 480, 1152


def grid32(width: int, height: int, target: int, least: int) -> tuple[int, int]:
    """A size `target` px high with the frames' aspect, the width on a 32 px grid (at least `least`)."""
    return max(least, int(round(width / height * target / 32)) * 32), target


def solid_centre(splat: Splat) -> torch.Tensor:
    solid = splat.means[torch.sigmoid(splat.opacities) > SOLID]
    return (solid if len(solid) else splat.means).median(dim=0).values


def shot(splat: Splat, viewmat: torch.Tensor, cams: Cameras, width: int, height: int, device, check=None) -> np.ndarray:
    """A colour picture `[H, W, 3]` uint8 over H3-Splat's grey, with the frames' focal lengths scaled to the size."""
    k = cams.scaled(width, height)[0]
    cam = Camera(viewmat.float(), float(k[0, 0]), float(k[1, 1]), width / 2, height / 2, width, height)
    img, _ = render(splat, cam, (GREY, GREY, GREY), device=device, check=check)
    return (img.numpy() * 255).round().astype(np.uint8)


def clay(splat: Splat, viewmat: torch.Tensor, cams: Cameras, width: int, height: int, device, check=None) -> np.ndarray:
    """H3-Splat's depth clay: expected depth, near light and far dark (2-98% of the covered depth), over grey."""
    k = cams.scaled(width, height)[0]
    cam = Camera(viewmat.float(), float(k[0, 0]), float(k[1, 1]), width / 2, height / 2, width, height)
    d, a = expected_depth(splat, cam, device=device, check=check)
    sel = a > 0.3
    if bool(sel.any()):
        lo, hi = torch.quantile(d[sel], 0.02), torch.quantile(d[sel], 0.98)
        shade = 0.28 + 0.62 * (1.0 - (d - lo) / (hi - lo).clamp_min(1e-4)).clamp(0, 1)
    else:
        shade = torch.full_like(d, GREY)
    img = shade * a + GREY * (1.0 - a)
    return (img[..., None].repeat(1, 1, 3).clamp(0, 1) * 255).round().to(torch.uint8).numpy()


def rings(splat: Splat, cams: Cameras, *, length: int, width: int, height: int, head_ring: bool, device,
          check: Callable[[], None] = lambda: None, progress: Callable[[int, int], None] = lambda i, n: None
          ) -> tuple[list[np.ndarray], Cameras]:
    """One ring per video of `cams` along its cameras (`length` frames), and with `head_ring` a close orbit of the upper body that
    waves from -15 to +25 degrees (H3RenderSplatOrbit). Returns the rings' frames and their cameras (one group per ring)."""
    mats, start = [], 0
    for n in cams.groups:
        mats.append(C.resample(cams.viewmats[start:start + n], length))
        start += n
    if head_ring:
        mats.append(head_orbit(splat, cams, length))
    out, total, done = [], sum(len(m) for m in mats), 0
    for ring in mats:
        frames = []
        for v in ring:
            check()
            frames.append(shot(splat, v, cams, width, height, device, check))
            done += 1
            progress(done, total)
        out.append(np.stack(frames))
    k = cams.scaled(width, height)[0]
    k[0, 2], k[1, 2] = width / 2, height / 2
    all_mats = torch.cat(mats)
    return out, Cameras(all_mats, k.expand(len(all_mats), 3, 3), width, height, groups=[len(m) for m in mats], name="rings")


def head_orbit(splat: Splat, cams: Cameras, length: int) -> torch.Tensor:
    """H3-Splat's ring 5: the top 48% of the subject's height filling 58% of the frame, 360 degrees at an elevation of 5 + 20 sin."""
    centre = solid_centre(splat)
    frame = C.subject_frame(cams, centre)
    solid = splat.means[torch.sigmoid(splat.opacities) > SOLID].double()
    if len(solid) == 0:
        solid = splat.means.double()
    up = frame.up
    hgt = (solid - frame.centre) @ up
    lo, hi = np.percentile(hgt.numpy(), [1.0, 99.5])
    upper = 0.48 * (hi - lo)
    band = solid[hgt > hi - upper]
    flat = band - torch.outer((band - frame.centre) @ up, up)
    target = flat.median(dim=0).values + up * (hi - 0.5 * upper)
    distance = (upper / 0.58) * float(cams.intrinsics[0, 1, 1] / cams.height)
    mats = []
    for i in range(length):
        az = math.radians(-360.0 * i / length)
        el = math.radians(5.0 + 20.0 * math.sin(2.0 * math.pi * i / length))
        hz = math.cos(az) * frame.front + math.sin(az) * frame.right
        pos = target + distance * (math.cos(el) * hz + math.sin(el) * up)
        z = (target - pos) / (target - pos).norm()
        x = torch.linalg.cross(z, up)
        x = x / x.norm()
        y = torch.linalg.cross(z, x)
        m = torch.eye(4, dtype=torch.float64)
        m[:3, :3] = torch.stack([x, y, z])
        m[:3, 3] = -m[:3, :3] @ pos
        mats.append(m.float())
    return torch.stack(mats)


def guide_cameras(splat: Splat, cams: Cameras, length: int, high: float, overhead_peak: float, low: float) -> dict[str, torch.Tensor]:
    """H3SplatCameraGuides' three orbits: high (at `high` degrees, 0.96 of the distance), overhead (rising from 65 degrees to
    `overhead_peak` and back, 0.85) and low (`low` dipping 6 more degrees, 1.04), the high and low ones starting at -50 degrees."""
    frame = C.subject_frame(cams, solid_centre(splat))
    d = frame.distance
    return {
        "high": torch.stack([C.look_at(frame, START_AZ - 360.0 * i / length, high, 0.96 * d) for i in range(length)]),
        "overhead": torch.stack([C.look_at(frame, -360.0 * i / length, OVER_LO + (overhead_peak - OVER_LO) * math.sin(math.pi * i / length), 0.85 * d)
                                 for i in range(length)]),
        "low": torch.stack([C.look_at(frame, START_AZ - 360.0 * i / length, low - 6.0 * math.sin(math.pi * i / length), 1.04 * d)
                            for i in range(length)]),
    }


def guides(splat: Splat, cams: Cameras, *, length: int, mode: str, high: float, overhead_peak: float, low: float, device,
           check: Callable[[], None] = lambda: None, progress: Callable[[int, int], None] = lambda i, n: None
           ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], Cameras]:
    """Per orbit (high, overhead, low): the guide frames (depth clay or colour, 480 px high) and the first frame as a colour still
    (1152 px high); and the orbits' cameras at the guide size."""
    paths = guide_cameras(splat, cams, length, high, overhead_peak, low)
    gw, gh = grid32(cams.width, cams.height, GUIDE_HEIGHT, 256)
    fw, fh = grid32(cams.width, cams.height, STILL_HEIGHT, 512)
    out, done = {}, 0
    for name, mats in paths.items():
        still = shot(splat, mats[0], cams, fw, fh, device, check)
        frames = []
        for v in mats:
            check()
            frames.append(clay(splat, v, cams, gw, gh, device, check) if mode == "depth_clay" else shot(splat, v, cams, gw, gh, device, check))
            done += 1
            progress(done, 3 * length)
        out[name] = (np.stack(frames), still)
    k = cams.scaled(gw, gh)[0]
    k[0, 2], k[1, 2] = gw / 2, gh / 2
    mats = torch.cat(list(paths.values()))
    return out, Cameras(mats, k.expand(len(mats), 3, 3), gw, gh, groups=[length] * 3, name="guides")


def _paste(canvas_size: tuple[int, int], im: np.ndarray, at: tuple[int, int]) -> Image.Image:
    c = Image.new("RGB", canvas_size, PAD)
    c.paste(Image.fromarray(im), at)
    return c


def reference_views(cams: Cameras, frames: np.ndarray, mattes: np.ndarray, picture: np.ndarray, head_size: float,
                    centre: torch.Tensor) -> dict[str, np.ndarray]:
    """H3SplatReferenceViews: the first video's frames nearest the front (0), right (270), back (180) and left (90) azimuths, the
    face of `picture` cut at the front frame's head (`head_size` of the matte's height), a 3 x 2 grid of head crops at 0, 315, 270,
    180, 90 and 45 degrees, and a sheet of the picture and the right, back and left frames. `mattes` are uint8 0..255."""
    ring = cams.groups[0]
    frame = C.subject_frame(cams, centre)
    az = C.azimuths(frame, cams.centres()[:ring]).numpy()

    def near(t: float) -> int:
        return int(np.argmin(np.abs((az - t + 180) % 360 - 180)))

    pick = {k: near(a) for k, a in (("front", 0), ("q1", 315), ("right", 270), ("back", 180), ("left", 90), ("q2", 45))}

    def crop_head(im: np.ndarray, mk: np.ndarray, size: int) -> Image.Image:
        ys, xs = np.nonzero(mk > 127)
        if len(ys) == 0:
            s = min(im.shape[:2]) // 2
            x0, y0 = (im.shape[1] - s) // 2, 0
        else:
            top, ph = int(ys.min()), int(ys.max() - ys.min())
            s = max(1, int(head_size * ph))
            band = ys < top + s
            x0, y0 = int(np.median(xs[band])) - s // 2, max(0, int(top - 0.04 * ph))
        return _paste((s, s), im, (-x0, -y0)).resize((size, size), Image.LANCZOS)

    h, w = frames.shape[1:3]
    m0 = mattes[pick["front"]]
    ys0, xs0 = np.nonzero(m0 > 127)
    if len(ys0):
        sx, sy = picture.shape[1] / w, picture.shape[0] / h
        span = ys0.max() - ys0.min()
        s0 = max(1, int(head_size * span * sy))
        cx0 = int(np.median(xs0[ys0 < ys0.min() + head_size * span]) * sx)
        y0 = max(0, int((ys0.min() - 0.04 * span) * sy))
        face = _paste((s0, s0), picture, (-(cx0 - s0 // 2), -y0)).resize((768, 768), Image.LANCZOS)
    else:
        face = Image.fromarray(picture).resize((768, 768), Image.LANCZOS)
    grid = Image.new("RGB", (1260, 840), PAD)
    for n, k in enumerate(("front", "q1", "right", "back", "left", "q2")):
        grid.paste(crop_head(frames[pick[k]], mattes[pick[k]], 420), ((n % 3) * 420, (n // 3) * 420))
    sheet = Image.new("RGB", (1536, 576), PAD)
    for n, im in enumerate((picture, frames[pick["right"]], frames[pick["back"]], frames[pick["left"]])):
        sheet.paste(Image.fromarray(im).resize((384, 576), Image.LANCZOS), (n * 384, 0))
    return {"front": picture, "right": frames[pick["right"]], "back": frames[pick["back"]], "left": frames[pick["left"]],
            "face_front": np.array(face), "face_grid": np.array(grid), "body_sheet": np.array(sheet)}


def views_grid(splat: Splat, cams: Cameras, device, check: Callable[[], None] = lambda: None) -> np.ndarray:
    """H3-Splat's check sheet: six azimuths by five elevations (0, 35, 65, 85, -20) at a third of the frames' size, labelled."""
    frame = C.subject_frame(cams, splat.means.median(dim=0).values)
    w, h = max(16, cams.width // 3), max(16, cams.height // 3)
    rows = []
    for el in (0, 35, 65, 85, -20):
        tiles = []
        for az in (0, 60, 120, 180, 240, 300):
            check()
            t = Image.fromarray(shot(splat, C.look_at(frame, az, el), cams, w, h, device, check))
            d = ImageDraw.Draw(t)
            d.rectangle((0, 0, 95, 16), fill="black")
            d.text((3, 2), f"az{az} el{el}", fill="yellow")
            tiles.append(np.array(t))
        rows.append(np.concatenate(tiles, 1))
    return np.concatenate(rows, 0)
