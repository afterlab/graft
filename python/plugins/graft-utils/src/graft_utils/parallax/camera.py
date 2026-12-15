"""2.5D camera: the still and what it hides, as depth-ordered layers, splatted to where a moved camera sees them.

Only the still has pixels, so everything a move uncovers has to be invented. `Scene` does that once per still, before the
first frame: for each depth step of the map (subject against sky, wheel against subject) it takes everything nearer than the
step out of the picture and fills the gap from the rest (`fill.fill`), which gives a background without the subject in it; the
margin outside the frame is filled the same way. Every frame then shows the same invented pixels, moved with their own depth:
no copy or outline of the subject stays behind, and nothing flickers."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from graft_utils.parallax.fill import fill, grow, smooth_fill

MOVES = ["dolly in", "dolly out", "truck left", "truck right", "pedestal up", "pedestal down", "orbit left", "orbit right",
         "push and sweep", "custom"]


def ease(t: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "smooth":
        return t * t * (3.0 - 2.0 * t)
    if kind == "ease in":
        return t * t
    if kind == "ease out":
        return 1.0 - (1.0 - t) * (1.0 - t)
    return t


def path(move: str, frames: int, *, amount: float, loop: str, easing: str, pivot: float, custom: tuple[float, ...]) -> torch.Tensor:
    """Per frame [tx, ty, tz, yaw, pitch] of the camera: translation in units of the nearest distance, angles in radians.
    Orbits swing around the point at depth pivot."""
    n = max(frames, 1)
    t = torch.linspace(0.0, 1.0, n, dtype=torch.float64) if n > 1 else torch.zeros(1, dtype=torch.float64)
    if loop == "ping-pong":
        t = 1.0 - (2.0 * t - 1.0).abs()
    elif loop == "loop":
        t = 0.5 - 0.5 * torch.cos(2.0 * math.pi * t)  # back to the start on the last frame
    e = ease(t, easing) if loop == "none" else t
    z = torch.zeros_like(e)
    a = float(amount)
    if move == "dolly in":
        p = torch.stack([z, z, e * a, z, z], 1)
    elif move == "dolly out":
        p = torch.stack([z, z, -e * a, z, z], 1)
    elif move == "truck left":
        p = torch.stack([-e * a, z, z, z, z], 1)
    elif move == "truck right":
        p = torch.stack([e * a, z, z, z, z], 1)
    elif move == "pedestal up":
        p = torch.stack([z, -e * a, z, z, z], 1)
    elif move == "pedestal down":
        p = torch.stack([z, e * a, z, z, z], 1)
    elif move in ("orbit left", "orbit right"):
        s = -1.0 if move == "orbit left" else 1.0
        ang = s * e * a  # amount is radians for orbits
        p = torch.stack([pivot * torch.sin(ang), z, pivot * (1.0 - torch.cos(ang)), -ang, z], 1)
    elif move == "push and sweep":
        p = torch.stack([e * a, z, e * a * 0.8, z, z], 1)
    elif move == "custom":
        tx, ty, tz, yaw = custom
        p = torch.stack([e * tx, e * ty, e * tz, e * yaw, z], 1)
    else:
        raise ValueError(f"unknown camera move {move}")
    return p.float()


def depth_of(m: torch.Tensor, far: float) -> torch.Tensor:
    """Map value 0..1 (near = 1) to scene depth, nearest = 1, farthest = far: linear in inverse depth like the maps themselves."""
    far = max(float(far), 1.05)
    return 1.0 / (1.0 / far + m.clamp(0.0, 1.0) * (1.0 - 1.0 / far))


def _to_view(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, pose: tuple[float, ...]) -> tuple[torch.Tensor, ...]:
    """Still-camera points (x, y, z) into the moved camera's frame: translate by -t, then undo pitch (about x) and yaw (about y)."""
    tx, ty, tz, yaw, pitch = pose
    cy_, sy_, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    x, y, z = x - tx, y - ty, z - tz
    y, z = y * cp + z * sp, -y * sp + z * cp
    return x * cy_ - z * sy_, y, x * sy_ + z * cy_


def _fill_line(color: torch.Tensor, depth: torch.Tensor, valid: torch.Tensor) -> None:
    """Fill holes along each row in place from the nearer covered pixel on the far side: of the covered neighbours to the left
    and right, the one with the larger depth (the background) is stretched across the gap, never the foreground."""
    h, w = valid.shape
    idx = torch.arange(w).expand(h, w)
    left = torch.where(valid, idx, -1).cummax(dim=1).values
    right = torch.flip(torch.cummin(torch.flip(torch.where(valid, idx, w), [1]), dim=1).values, [1])
    has_l, has_r = left >= 0, right < w
    li, ri = left.clamp(0, w - 1), right.clamp(0, w - 1)
    dl = torch.where(has_l, depth.gather(1, li), torch.full_like(depth, -1.0))
    dr = torch.where(has_r, depth.gather(1, ri), torch.full_like(depth, -1.0))
    src = torch.where(dl >= dr, li, ri)
    hole = ~valid & (has_l | has_r)
    pick = src[hole]
    rows = torch.nonzero(hole, as_tuple=True)[0]
    color[hole] = color[rows, pick]
    depth[hole] = depth[rows, pick]
    valid |= hole


EDGE_STEP = 0.08  # near-map difference inside one window that counts as a depth edge
LAYERS = 4  # depth steps that get a background of their own
SURFACES = 4  # surfaces behind one another in one output pixel
OWN = 0.1  # the share of a still pixel an output pixel must get to show it
STRETCH = 6  # the most output pixels one still pixel is drawn across
MARGIN = 0.35  # the most that is invented outside the frame, as a share of its side


def snap_edges(near_map: torch.Tensor) -> torch.Tensor:
    """Snap the soft ramp a depth model draws across an object edge to the nearer of the two sides, so edge pixels travel with
    their foreground or their background instead of being smeared as streaks across the gap between them."""
    h, w = near_map.shape
    k = max(3, int(round(0.008 * min(h, w))) | 1)
    # an opening first: the thin overshoot ridge that upsampling leaves along an edge would otherwise become the edge's depth
    r = max(3, k // 2 | 1)
    m = F.max_pool2d(-F.max_pool2d(-near_map[None, None], r, 1, r // 2), r, 1, r // 2)
    out = near_map
    for _ in range(3):  # a ramp wider than the window closes in from both ends
        hi = F.max_pool2d(m, k, 1, k // 2)[0, 0]
        lo = -F.max_pool2d(-m, k, 1, k // 2)[0, 0]
        # the colour edge sits on the background side of the depth model's soft ramp: give the foreground the upper two thirds
        out = torch.where(hi - lo > EDGE_STEP, torch.where(out - lo < (hi - lo) * 0.35, lo, hi), out)
        m = out[None, None]
    return out


def flatten(near: torch.Tensor, steps: list[float]) -> torch.Tensor:
    """Smooth the map inside each depth layer, never across the steps between them: ripples in a background would bend its
    straight lines, and an edge too small for a layer of its own is stretched a little instead of torn open."""
    r = max(1, round(0.01 * min(near.shape)))
    out = torch.zeros_like(near)
    bounds = [1e9, *steps, -1e9]
    for hi, lo in zip(bounds, bounds[1:]):
        at = (near > lo) & (near <= hi)
        if not bool(at.any()):
            continue
        num, den = (near * at)[None, None], at.float()[None, None]
        for _ in range(2):
            num, den = (F.avg_pool2d(t, 2 * r + 1, 1, r, count_include_pad=False) for t in (num, den))
        out = torch.where(at, num[0, 0] / den[0, 0].clamp(min=1e-9), out)
    return out


def widen(near: torch.Tensor, radius: int) -> torch.Tensor:
    """The nearer side of every depth edge widened by radius pixels: the blended pixels of an outline belong to the object."""
    if radius <= 0:
        return near
    hi = F.max_pool2d(near[None, None], 2 * radius + 1, 1, radius)[0, 0]
    return torch.where(hi - near > EDGE_STEP, hi, near)


def depth_steps(near: torch.Tensor) -> list[float]:
    """Near-map values that separate the two sides of the picture's depth edges, nearest first: the fewest (at most LAYERS)
    that split the edges which matter, each weighted by its length and its height."""
    pairs = []
    for a, b in ((near[:, 1:], near[:, :-1]), (near[1:], near[:-1])):
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        at = hi - lo > EDGE_STEP
        pairs.append(torch.stack([lo[at], hi[at]], 1))
    edges = torch.cat(pairs)
    if not len(edges):
        return []
    bins = 64
    code = (edges * bins).long().clamp(0, bins - 1)
    count = torch.bincount(code[:, 0] * bins + code[:, 1], minlength=bins * bins).reshape(bins, bins).float()
    lo, hi = torch.meshgrid(torch.arange(bins) / bins, torch.arange(bins) / bins, indexing="ij")
    steps: list[float] = []
    total = float((count * (hi - lo)).sum())
    while len(steps) < LAYERS:
        # a value deep inside an edge's interval separates its two sides more safely than one near its end
        scores = [float((count * torch.minimum(t - lo, hi - t).clamp(min=0.0)).sum()) for t in (torch.arange(1, bins) / bins)]
        best = max(range(len(scores)), key=scores.__getitem__)
        t = (best + 1) / bins
        split = torch.minimum(t - lo, hi - t) > EDGE_STEP / 4
        if float((count * (hi - lo) * split).sum()) < 0.01 * total:
            break
        steps.append(t)
        count = torch.where(split, torch.zeros_like(count), count)
    return sorted(steps, reverse=True)


class Scene:
    """A still [H, W, 3] with its near map [H, W] (near = 1), ready to be seen from poses [N, 5] (`path`).

    The depth steps cut the scene into slices, nearest first. Every slice holds the still's own pixels plus invented ones where
    something nearer hides it or where it runs out of the frame, continued from that slice alone: the coat goes on behind the
    wheel, the sky behind both. `render(pose)` splats all of them with one depth order and puts the surfaces over one another by
    coverage, so outlines stay soft and the still from its own position is the still."""

    def __init__(self, frame: torch.Tensor, near_map: torch.Tensor, poses: torch.Tensor, *, far: float, fov: float, size: tuple[int, int],
                 zoom: float = 1.0):
        self.frame = frame[..., :3].float()
        self.h, self.w = frame.shape[:2]
        self.size, self.far, self.zoom = size, max(float(far), 1.05), max(float(zoom), 1e-3)
        half = math.tan(math.radians(fov) / 2.0)  # tangent at the horizontal half-width, square pixels
        self.sx, self.sy = half, half * self.h / self.w  # the output keeps the still's aspect
        self.edge = max(1, round(0.0012 * min(self.h, self.w)))
        near = snap_edges(near_map.float().clamp(0.0, 1.0))
        self.steps = depth_steps(near)
        near = widen(flatten(near, self.steps), 3 * self.edge)
        self.pad = self._margin(poses)  # left, top, right, bottom
        left, top, right, bottom = self.pad
        image = F.pad(self.frame.permute(2, 0, 1), (left, right, top, bottom))
        near = F.pad(near, (left, right, top, bottom))
        inside = F.pad(torch.ones(self.h, self.w, dtype=torch.bool), (left, right, top, bottom))
        colour, alpha = image.clone(), torch.ones_like(near)
        parts = []
        behind = None  # the picture with everything nearer than the step taken out
        bounds = [float("inf"), *self.steps, -1.0]
        for k in range(len(bounds) - 2, -1, -1):  # farthest slice first
            over, under = bounds[k], bounds[k + 1]
            known = inside & (near <= over)
            hidden = ~known
            if bool(hidden.any()) and bool(known.any()):
                picture, depth, here = self._continued(image, near, known, hidden, under, seed=k)
                parts.append(self._points(picture, depth, torch.ones_like(near), here))
                behind = torch.where(here, picture, image if behind is None else behind)
                behind = torch.where(known, image, behind)
                self._unmix(colour, alpha, image, behind, inside & ~known, near)
        self.points = [torch.cat(p) for p in zip(self._points(colour, near, alpha, inside), *parts)]

    def _continued(self, image, near, known, hidden, under: float, seed: int):
        """One slice (the known pixels nearer than `under`) continued over the hidden pixels: its picture, its depth, and where
        it goes on at all. The pixels right beside the hidden part still carry some of what hides it, a colour fringe and the foot
        of the depth ramp, so nothing is continued from them."""
        def clear(mask, radius):
            kept = mask & ~grow(hidden, radius)
            return kept if bool(kept.any()) else mask

        own = known & (near > under)
        ground = clear(known, round(0.012 * min(self.h, self.w)))
        here = hidden
        if under >= 0.0:
            here = hidden & (smooth_fill(own[None].float(), ground)[0] > 0.5)
        if not bool(own.any()) or not bool(here.any()):
            return image, near, torch.zeros_like(hidden)
        depth = smooth_fill(near[None], clear(own, round(0.012 * min(self.h, self.w))))[0]
        return fill(image, clear(own, 2 * self.edge), seed, want=here), depth, here

    def _unmix(self, colour, alpha, image, behind, nearer, near) -> None:
        """The blended pixels along an outline, in place: how much of each is the object, and the object's own colour there. Put
        over `behind` they give the still's pixels again; over anything else they leave no fringe of the old background."""
        band = nearer & grow(~nearer, 6 * self.edge)
        core = nearer & ~band
        if not bool(band.any()) or not bool(core.any()):
            return
        own = smooth_fill(image, core)
        span = own - behind
        size = span.square().sum(0)
        share = ((image - behind) * span).sum(0) / size.clamp(min=1e-6)
        share = torch.where(size > 0.01, share, torch.ones(()))  # an object of its background's colour has no visible fringe
        # only the outermost pixels are blended: further in, a likeness to the background is the object's own pattern
        r = 5 * self.edge
        drop = near + F.max_pool2d(-near[None, None], 2 * r + 1, 1, r)[0, 0]  # a step that runs across one surface is no outline
        band &= grow(~nearer, r) & (drop > EDGE_STEP) & (share < 0.95)
        share = share.clamp(0.0, 1.0)
        pure = torch.where(share > 0.3, behind + (image - behind) / share.clamp(min=0.3), own).clamp(0.0, 1.0)
        colour[:, band] = pure[:, band]
        alpha[band] = share[band]

    def _points(self, image, near, alpha, here) -> tuple[torch.Tensor, ...]:
        """The pixels of one slice as (x, y in -1..1 of the frame, depth, how the depth changes to the next pixel along the row and
        down the column, colour, opacity)."""
        left, top, _, _ = self.pad
        z = depth_of(near, self.far)
        slopes = []
        for dim in (1, 0):
            other = torch.roll(near, -1, dim)
            joined = here & torch.roll(here, -1, dim) & ((other - near).abs() < EDGE_STEP)  # else a depth edge, where the surface ends
            joined.narrow(dim, near.shape[dim] - 1, 1).fill_(False)
            slopes.append(torch.where(joined, depth_of(other, self.far) - z, torch.zeros(())))
        y, x = torch.nonzero(here, as_tuple=True)
        return ((x - left + 0.5) / self.w * 2 - 1, (y - top + 0.5) / self.h * 2 - 1, z[y, x], slopes[0][y, x], slopes[1][y, x],
                image[:, y, x].T, alpha[y, x])

    def _margin(self, poses: torch.Tensor) -> tuple[int, int, int, int]:
        """How far outside the frame the poses see, at the depths behind the middle of the scene."""
        lim = [0.0, 0.0, 0.0, 0.0]
        edge = torch.linspace(-1.0, 1.0, 9)
        xo = torch.cat([edge, edge, torch.full((9,), -1.0), torch.ones(9)])
        yo = torch.cat([torch.full((9,), -1.0), torch.ones(9), edge, edge])
        for tx, ty, tz, yaw, pitch in poses.tolist():
            cy_, sy_, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
            for z1 in (0.5 * self.far, self.far):
                x, y, z = xo * self.sx / self.zoom * z1, yo * self.sy / self.zoom * z1, torch.full_like(xo, z1)
                x, z = x * cy_ + z * sy_, -x * sy_ + z * cy_
                y, z = y * cp - z * sp, y * sp + z * cp
                x, y, z = x + tx, y + ty, (z + tz).clamp(min=1e-3)
                xs, ys = x / z / self.sx, y / z / self.sy
                for i, over in enumerate((-xs.min(), -ys.min(), xs.max(), ys.max())):
                    lim[i] = max(lim[i], float(over) - 1.0)
        out = []
        for over, side in zip(lim, (self.w, self.h, self.w, self.h)):
            out.append(0 if over <= 1e-4 else min(math.ceil(over / 2 * side) + 2, round(MARGIN * side)))
        return tuple(out)

    def _project(self, xn, yn, z, pose) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out_w, out_h = self.size
        x1, y1, z1 = _to_view(xn * self.sx * z, yn * self.sy * z, z, pose)
        zc = z1.clamp(min=1e-6)
        return ((x1 / zc / self.sx * self.zoom) + 1.0) * 0.5 * out_w - 0.5, ((y1 / zc / self.sy * self.zoom) + 1.0) * 0.5 * out_h - 0.5, z1

    def render(self, pose) -> torch.Tensor:
        """One output frame [out_h, out_w, 3] from the camera pose [tx, ty, tz, yaw, pitch]."""
        out_w, out_h = self.size
        p = tuple(float(v) for v in pose)
        if self.zoom == 1.0 and not any(p) and (out_w, out_h) == (self.w, self.h):
            return self.frame.clamp(0.0, 1.0)
        color = torch.zeros(out_h, out_w, 3)
        cover = torch.zeros(out_h, out_w)
        depth = torch.zeros(out_h, out_w)
        for c, a, z in self._surfaces(p):
            share = (1.0 - cover) * a
            color += share[..., None] * c
            depth = torch.where(share > 0.25, z, depth)
            cover += share
        valid = cover > 0.5
        color = color / cover.clamp(min=1e-6)[..., None]
        if not bool(valid.all()):  # beyond the margin: stretch what is there
            self._stretch(color, depth, valid)
        return color.clamp(0.0, 1.0)

    def _surfaces(self, pose):
        """The surfaces (colour, coverage, depth) a pose sees, front first: per pixel the nearest one, then what is behind it."""
        out_w, out_h = self.size
        xn, yn, z, zx, zy, col, alpha = self.points
        px, py, pz = self._project(xn, yn, z, pose)
        keep = (pz > 1e-3) & (px > -1.0) & (px < out_w) & (py > -1.0) & (py < out_h)
        if not bool(keep.any()):
            return
        px, py, pz, col, alpha = px[keep], py[keep], pz[keep], col[keep], alpha[keep]
        # what a still pixel covers in the output: the steps to its neighbours along the row and down the column
        ax, ay, az = self._project(xn[keep] + 2.0 / self.w, yn[keep], (z + zx)[keep], pose)
        bx, by, bz = self._project(xn[keep], yn[keep] + 2.0 / self.h, (z + zy)[keep], pose)
        steps = torch.stack([ax - px, ay - py, az - pz, bx - px, by - py, bz - pz], 1)
        steps[:, 0:2] = steps[:, 0:2].clamp(-STRETCH, STRETCH)
        steps[:, 3:5] = steps[:, 3:5].clamp(-STRETCH, STRETCH)
        size = (steps[:, 0] * steps[:, 4] - steps[:, 1] * steps[:, 3]).abs().clamp(min=1e-3)
        # where the picture is magnified or a slope turns towards the camera, several smaller splats, so no cracks open
        reps = (torch.maximum(steps[:, 0:2].abs().amax(1), steps[:, 3:5].abs().amax(1)) - 0.2).ceil().clamp(1, STRETCH).long()
        groups = []
        for n in reps.unique().tolist():
            at = reps == n
            s, o = steps[at], (torch.arange(n) + 0.5) / n - 0.5
            for oy in o.tolist():
                for ox in o.tolist():
                    groups.append((px[at] + ox * s[:, 0] + oy * s[:, 3], py[at] + ox * s[:, 1] + oy * s[:, 4],
                                   pz[at] + ox * s[:, 2] + oy * s[:, 5], size[at] / (n * n), col[at], alpha[at]))
        px, py, pz, size, col, alpha = (torch.cat(g) for g in zip(*groups))
        open_ = torch.ones(out_h, out_w, dtype=torch.bool)
        for _ in range(SURFACES):
            c, w, a, z0, rest = self._front(px, py, pz, size, col, alpha)
            cov, c, z0 = self._close(w, c, z0)
            yield c, cov * a, z0
            open_ &= cov * a < 0.995
            rest &= grow(open_, 2).reshape(-1)[py.round().long().clamp(0, out_h - 1) * out_w + px.round().long().clamp(0, out_w - 1)]
            if not bool(rest.any()):
                return
            px, py, pz, size, col, alpha = px[rest], py[rest], pz[rest], size[rest], col[rest], alpha[rest]

    def _front(self, px, py, pz, size, col, alpha):
        out_w, out_h = self.size
        n_out = out_w * out_h
        x0, y0 = px.floor(), py.floor()
        fx, fy = px - x0, py - y0
        x0, y0 = x0.long(), y0.long()
        zbuf = torch.full((n_out + 1,), float("inf"))
        parts = []
        for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            xi, yi = x0 + dx, y0 + dy
            inside = (xi >= 0) & (xi < out_w) & (yi >= 0) & (yi < out_h)
            i = torch.where(inside, yi * out_w + xi, n_out)  # n_out = a dump slot
            # a far corner of a neighbour's footprint does not own the pixel
            zbuf.scatter_reduce_(0, torch.where(wt > OWN, i, n_out), pz, reduce="amin")
            parts.append((i, wt * inside))
        zbuf[n_out] = float("inf")
        wsum, asum, csum = torch.zeros(n_out + 1), torch.zeros(n_out + 1), torch.zeros(n_out + 1, 3)
        behind = torch.ones(len(px), dtype=torch.bool)
        for i, wt in parts:
            front = pz <= zbuf[i] * 1.04
            behind &= ~front | (wt <= OWN)
            w = wt * size * front  # a pixel seen larger covers more: the coverage of an unbroken surface is 1 at any size
            wsum.index_add_(0, i, w)
            asum.index_add_(0, i, w * alpha)
            csum.index_add_(0, i, col * w[:, None])
        w = wsum[:n_out]
        d = w.clamp(min=1e-9)
        z = torch.where(torch.isfinite(zbuf[:n_out]), zbuf[:n_out], torch.zeros(()))
        w = torch.where(z > 0, w, torch.zeros(()))
        return (csum[:n_out] / d[:, None]).reshape(out_h, out_w, 3), w.reshape(out_h, out_w), (asum[:n_out] / d).reshape(out_h, out_w), \
            z.reshape(out_h, out_w), behind

    def _close(self, w, c, z) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Coverage 0..1 of a splatted surface, with the cracks closed that a surface turning towards the camera opens."""
        cov = (w * 1.5).clamp(max=1.0)
        solid = (cov > 0.5)[None, None].float()
        closed = -F.max_pool2d(-F.max_pool2d(solid, 5, 1, 2), 5, 1, 2)[0, 0] > 0.5
        crack = closed & (cov < 0.999)
        if bool(crack.any()):
            has = (cov > 0.5)[None, None]
            zz = z[None, None]
            zmax = F.max_pool2d(torch.where(has, zz, torch.zeros(())), 5, 1, 2)[0, 0]
            zmin = -F.max_pool2d(torch.where(has, -zz, torch.full((), -1e9)), 5, 1, 2)[0, 0]
            crack &= (zmin < 1e8) & (zmax < zmin * 1.08)  # one surface, not two sides of a gap
            weight = F.avg_pool2d(w[None, None], 5, 1, 2)[0, 0].clamp(min=1e-9)
            near_c = (F.avg_pool2d((c * w[..., None]).permute(2, 0, 1)[None], 5, 1, 2)[0] / weight).permute(1, 2, 0)
            own = cov[..., None]
            c = torch.where(crack[..., None], c * own + near_c * (1 - own), c)
            z = torch.where(crack & (z <= 0), zmin, z)
            cov = torch.where(crack, torch.ones(()), cov)
        return cov, c, z

    def _stretch(self, color, depth, valid) -> None:
        _fill_line(color, depth, valid)
        if not bool(valid.all()):
            ct, dt, vt = color.transpose(0, 1).contiguous(), depth.t().contiguous(), valid.t().contiguous()
            _fill_line(ct, dt, vt)
            color.copy_(ct.transpose(0, 1))
        if not bool(valid.any()):
            color[:] = self.frame.reshape(-1, 3).mean(0)

