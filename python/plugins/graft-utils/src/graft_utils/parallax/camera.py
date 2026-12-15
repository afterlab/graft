"""2.5D camera: the still as a few continuous sheets behind one another, seen from where a moved camera stands.

Only the still has pixels, so everything a move uncovers has to be invented, and everything that moves by a different amount than
its neighbour has to stretch or tear. `Scene` decides both once per still, before the first frame:

- Sheets. The depth map is cut only where one thing hides another (`depth_steps`), never at every step of the map. Each sheet is
  one picture with soft outlines and one smooth depth: inside it nothing can tear, steps are spread until they stretch the
  picture by at most STRETCH. Where the photo joins a nearer sheet to a farther one (a handle to its wheel, a floor that runs
  through the cut) both get the same depth there, so they move as one.
- Behind. Every sheet goes on behind the nearer ones, and the farthest goes on everywhere, made from its own pixels only
  (`fill.fill`): no copy or outline of the subject stays behind, and nothing flickers.

`support` says how much of a move the still can carry before too much of the frame would be invented."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from graft_utils.parallax.fill import blur, fill, grow, smooth_fill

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


EDGE_STEP = 0.12  # near-map difference inside one window that counts as a depth edge
LAYERS = 2  # depth steps that get a background of their own
LAYER_SHARE = 0.25  # the share of the depth edges a further step must explain to be worth a sheet
JOINED = 0.45  # a step smaller than this share of the depth around it is a joint between two parts, not an outline
GROUND = 0.2  # depth that changes less than this around a step is a floor or a wall that runs through it
BARELY = 0.03  # a thin thing has to be this much nearer than a step to be cut off from what is behind it
STRETCH = 0.25  # the most a sheet is stretched or squeezed where its depth changes
MARGIN = 0.35  # the most that is drawn outside the frame, as a share of its side
BUSY = (0.008, 0.04)  # how much fine contrast makes a background calm or busy
OPEN = (0.14, 0.06)  # the widest invented strip a move may show in a calm and a busy picture, as a share of the frame's shorter side
OPEN_NEAR = (0.045, 0.025)  # the same for what is invented of a near object that the frame cuts off, measured from the frame's edge
OPEN_THIN = (0.06, 0.02)  # the same for something thin there, a rail or a leaf
BEND = 0.065  # the most by which the parts of one sheet may shift against each other, as a share of the frame's width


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
        if steps and float((count * (hi - lo) * split).sum()) < LAYER_SHARE * total:
            break
        steps.append(t)
        count = torch.where(split, torch.zeros_like(count), count)
    return sorted(steps, reverse=True)


def _pool(x: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The largest and smallest value of x [H, W] within r pixels."""
    def most(v):
        return F.max_pool2d(F.max_pool2d(v[None, None], (1, 2 * r + 1), 1, (0, r)), (2 * r + 1, 1), 1, (r, 0))[0, 0]

    return most(x), -most(-x)


def _rim(mask: torch.Tensor) -> torch.Tensor:
    """The pixels of a mask that touch its outside."""
    return mask & grow(~mask, 1)


def outlines(image: torch.Tensor, near: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The rim pixels of mask (nearer than some depth step), split into real outlines, behind which something is hidden, and joints,
    where an object or the ground goes on across the step: the depth changes little there, or little for its surroundings, and
    the colour goes on too, or it is open ground (else it is an outline that the depth map has smeared)."""
    side = min(near.shape)
    hi, lo = _pool(near, max(2, round(0.004 * side)))
    wide_hi, wide_lo = _pool(near, max(3, round(0.025 * side)))
    rim = _rim(mask)
    step = hi - lo
    sharp = rim & (step > EDGE_STEP) & (step > JOINED * (wide_hi - wide_lo))
    soft = rim & ~sharp
    if not bool(soft.any()):
        return sharp, soft
    r = max(2, round(0.01 * side))
    front, back = (blur(image * m, r) / blur(m[None].float(), r).clamp(min=1e-3) for m in (mask, ~mask))
    alike = (front - back).abs().amax(0) < 0.12
    joint = soft & (alike | (wide_hi - wide_lo < GROUND))
    return rim & ~joint, joint


def level(near: torch.Tensor, at: torch.Tensor, slope: float) -> torch.Tensor:
    """The lowest surface over the values of near at the pixels `at` that nowhere changes by more than slope per pixel along a
    row or a column: the nearest things keep their depth, what is beside them comes up to it gently."""
    out = torch.where(at, near, torch.full_like(near, -1e3))
    for dim in (1, 0):
        n = out.shape[dim]
        ramp = torch.arange(n, dtype=out.dtype) * slope
        ramp = ramp if dim == 1 else ramp[:, None]
        fwd = torch.cummax(out + ramp, dim).values - ramp
        back = torch.flip(torch.cummax(torch.flip(out - ramp, [dim]), dim).values, [dim]) + ramp
        out = torch.maximum(fwd, back)
    return out


def label(mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    """The connected pieces of a bool mask, numbered from 1 (0 outside), and how many there are."""
    h, w = mask.shape
    at = torch.nonzero(mask.reshape(-1))[:, 0]
    out = torch.zeros(h * w, dtype=torch.long)
    if not len(at):
        return out.reshape(h, w), 0
    index = torch.full((h + 1, w + 2), -1, dtype=torch.long)
    index[:h, 1 : w + 1][mask] = torch.arange(len(at))
    y, x = at // w, at % w + 1
    links = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        other = index[y + dy, x + dx]
        links.append(torch.stack([torch.nonzero(other >= 0)[:, 0], other[other >= 0]]))
    a, b = torch.cat(links, 1)
    root = torch.arange(len(at))
    while True:  # every piece takes the lowest number in it
        low = torch.minimum(root[a], root[b])
        new = root.scatter_reduce(0, root[a], low, "amin").scatter_reduce(0, root[b], low, "amin")
        while not torch.equal(new, new[new]):
            new = new[new]
        if torch.equal(new, root):
            break
        root = new
    names, number = torch.unique(root, return_inverse=True)
    out[at] = number + 1
    return out.reshape(h, w), len(names)


def strands(thin: torch.Tensor, body: torch.Tensor, near: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The pieces of a mask of thin things (`label`), and for each number how near it is and at how many places it touches the body
    (number 0 is what is outside: infinitely far)."""
    pieces, n = label(thin)
    at = pieces.reshape(-1)
    size = torch.bincount(at, minlength=n + 1).clamp(min=1)
    depth = torch.zeros(n + 1).index_add_(0, at, near.reshape(-1)) / size
    depth[0] = -math.inf
    spots, m = label(thin & grow(body, 2))
    owner = torch.zeros(m + 1, dtype=torch.long)
    owner[spots.reshape(-1)] = at
    return pieces, depth, torch.bincount(owner[1:], minlength=n + 1)


def follow(image: torch.Tensor, mask: torch.Tensor, side: int) -> torch.Tensor:
    """mask with its outline moved to the picture's own edges nearby (a guided filter, He et al. 2010): what a depth map smears over
    an outline goes back to the background, what it leaves out of the object comes back to it."""
    share = mask.float()[None]
    for r in (max(2, round(0.016 * side)), max(2, round(0.008 * side))):
        mean, mid = blur(image, r), blur(share, r)
        pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        var = blur(torch.stack([image[i] * image[j] for i, j in pairs]), r) - torch.stack([mean[i] * mean[j] for i, j in pairs])
        cov = blur(image * share, r) - mean * mid
        a, b, c, d, e, f = var.double()
        a, d, f = a + 4e-4, d + 4e-4, f + 4e-4
        ca, cb, cc = d * f - e * e, c * e - b * f, b * e - c * d
        det = (a * ca + b * cb + c * cc).clamp(min=1e-18)
        cd, ce, cf = a * f - c * c, b * c - a * e, a * d - b * b
        x, y, z = cov.double()
        gain = torch.stack([ca * x + cb * y + cc * z, cb * x + cd * y + ce * z, cc * x + ce * y + cf * z]).div(det).float()
        share = (blur(gain, r) * image).sum(0, keepdim=True) + blur(mid - (gain * mean).sum(0, keepdim=True), r)
        share = share.clamp(0, 1)
    band = grow(_rim(mask) | _rim(~mask), max(3, round(0.03 * side)))
    return torch.where(band, share[0] > 0.5, mask)


class Scene:
    """A still [H, W, 3] with its near map [H, W] (near = 1), ready to be seen from poses [N, 5] (`path`). With plan, the sheets hold
    no picture but what of it is invented: 1 in the first channel, and in the others where that is part of a near object
    beyond the sides of the frame, or above and below it."""

    def __init__(self, frame: torch.Tensor, near_map: torch.Tensor, poses: torch.Tensor, *, far: float, fov: float, size: tuple[int, int],
                 zoom: float = 1.0, plan: bool = False):
        self.frame = frame[..., :3].float()
        self.h, self.w = frame.shape[:2]
        self.size, self.far, self.zoom = size, max(float(far), 1.05), max(float(zoom), 1e-3)
        half = math.tan(math.radians(fov) / 2.0)  # tangent at the horizontal half-width, square pixels
        self.sx, self.sy = half, half * self.h / self.w  # the output keeps the still's aspect
        side = min(self.h, self.w)
        self.edge = max(1, round(0.0012 * side))
        self.clear = max(2, round(0.012 * side))  # beside an outline the still's pixels carry some of the object: none are used
        self.pad = self._margin(poses)  # left, top, right, bottom
        slope = STRETCH / max(self._spread(poses), 1e-3)
        image = self.frame.permute(2, 0, 1)
        near = snap_edges(near_map.float().clamp(0.0, 1.0))
        self.steps = depth_steps(near)
        whole = torch.ones_like(near, dtype=torch.bool)
        fronts = [self._front(image, near, step, side) for step in self.steps] + [whole]  # everything nearer than each step
        depths = self._depths(image, near, fronts, slope, side)
        self.range = 0.0  # the widest range of depth inside one sheet
        self.busy = 0.0  # the fine contrast of what lies beside and behind the objects
        if plan:
            nearer = torch.zeros_like(whole)
            for front in fronts:
                part = near[front & ~nearer]
                if len(part) > 0.02 * near.numel():
                    self.range = max(self.range, float(torch.quantile(part, 0.98) - torch.quantile(part, 0.02)))
                nearer = front
            beside = ~fronts[0] & grow(fronts[0], round(0.1 * side)) if len(fronts) > 1 else whole
            for front in fronts[1:-1]:
                beside = beside | (~front & grow(front, round(0.1 * side)))
            fine = (image - blur(image, 3)).abs().mean(0)
            self.busy = float(fine[beside].mean()) if bool(beside.any()) else 0.0
        sheets = []
        behind = image
        for k in range(len(fronts) - 1, -1, -1):  # farthest first: each is put over what the ones before it show
            nearer = fronts[k - 1] if k else ~whole
            own = fronts[k] & ~nearer
            base = k == len(fronts) - 1
            if not bool(own.any()):
                continue
            edge, joint = outlines(image, near, nearer)
            # across a joint both sheets hold the still's own pixels for a bit, and one fades into the other
            shared = nearer & grow(joint, 2 * self.clear) & (near < (self.steps[k - 1] if k else 0.0) + 0.08)
            hidden = nearer & ~shared
            gone = hidden | grow(edge, (1 if plan else 2) * self.clear)
            source = (own | shared) & ~gone
            source = source if bool(source.any()) else own
            here = torch.ones_like(near) if base else torch.where(
                gone, ((blur(smooth_fill(own[None].float(), ~gone), self.edge)[0] - 0.4) / 0.2).clamp(0, 1), own.float())
            if plan:
                picture = torch.stack([gone.float(), torch.zeros_like(near), torch.zeros_like(near)])
                alpha = fronts[k].float() * here
            else:
                left, top, right, bottom = self.pad
                pad = (left, right, top, bottom)
                # the outermost pixels of a picture are often off (a fringe, a vignette): the margin starts inside them
                rim, (h, w) = 5 * self.edge, gone.shape
                frame_in = torch.zeros_like(gone)
                frame_in[rim * (top > 0) : h - rim * (bottom > 0), rim * (left > 0) : w - rim * (right > 0)] = True
                hole = F.pad(gone | ~frame_in, pad, value=True)
                wide = F.pad(image[None], pad, mode="replicate")[0]
                if bool(hole.any()):
                    seen = F.pad((here if base else here * fronts[k])[None, None], pad, mode="replicate")[0, 0] > 0
                    wide = torch.where(hole, fill(wide, F.pad(source & frame_in, pad), seed=k, want=hole & seen), wide)
                picture = self._keep(image, wide[:, top : top + self.h, left : left + self.w], nearer, gone & ~hidden)
                wide[:, top : top + self.h, left : left + self.w] = picture
                alpha = torch.ones_like(near)
                if base:
                    behind = picture
                else:
                    picture, alpha = self._matte(picture, behind, fronts[k], near)
                    alpha = alpha * here
                    behind = torch.where(gone, picture * alpha + behind * (1 - alpha), image)
            sheet = self._beyond(torch.cat([picture, alpha[None]]))
            if not plan:  # what lies outside the frame comes from the fill
                outside = F.pad(torch.zeros_like(whole), pad, value=True)
                sheet[:3] = torch.where(outside, wide, sheet[:3])
            if plan:
                left, top, right, bottom = self.pad
                out = F.pad(torch.zeros_like(near), (left, right, top, bottom), value=1.0)
                sheet[0] = torch.maximum(sheet[0], out)
                sheet[1] = out * (not base)
                sheet[2] = sheet[1]
                sheet[1][:, left : left + self.w] = 0  # beyond the sides
                sheet[2][top : top + self.h] = 0  # above and below
            sheets.append((sheet, self._beyond(depths[k][None])))
        self.sheets = sheets[::-1]  # nearest first: colour and opacity [4, H, W], near map [1, H, W]

    def _beyond(self, x: torch.Tensor) -> torch.Tensor:
        """x [C, H, W] with the margin outside the frame: what the frame cuts off goes on straight."""
        left, top, right, bottom = self.pad
        return F.pad(x[None], (left, right, top, bottom), mode="replicate")[0]

    def _keep(self, image, picture, nearer, ring) -> torch.Tensor:
        """The filled picture with the still's own pixels back in the ring around the nearer things, except where they carry some of
        the colour of those things: the blur of their outline, a hair."""
        core = nearer & ~grow(~nearer, 2 * self.clear)
        core = core if bool(core.any()) else nearer
        if not bool(ring.any()) or not bool(core.any()):
            return picture
        span = smooth_fill(image, core) - picture
        share = ((image - picture) * span).sum(0) / span.square().sum(0).clamp(min=0.01)
        near = grow(nearer, 3 * self.edge)
        spoilt = ((blur(share[None].abs() * ring, self.edge)[0] - 0.04) / 0.08).clamp(0, 1).maximum(near.float())
        spoilt = blur(grow(spoilt > 0.5, 2 * self.edge)[None].float(), 2 * self.edge)[0]
        return torch.where(ring, picture * spoilt + image * (1 - spoilt), picture)

    def _front(self, image, near, step: float, side: int) -> torch.Tensor:
        """The pixels nearer than a depth step, along the picture's own edges and without specks."""
        r = max(2, round(0.006 * side))
        nearer = near > step
        mask = follow(image, nearer, side)
        for _ in range(2):  # drop loose specks, then fill the pinholes; a thin string that hangs on something larger stays
            core = blur(mask[None].float(), 4 * self.edge)[0] > 0.6
            for _ in range(round(0.08 * side)):
                core = grow(core, 1) & mask
            mask = ~core
        # a stem before a curtain of its colour has no edge to follow: what joins two near things comes from the depth map as it is
        pieces, depth, ends = strands(nearer & ~mask & ~grow(~grow(~nearer, r), r), mask, near)
        mask = mask | ((depth > step + BARELY / 2) & (ends > 1))[pieces]
        # a thin thing that barely passes the step and goes on below it (a stalk, a rope) would be cut across: it stays whole, with
        # what is behind; what hangs between two near things (a string) goes with them
        thick = grow(~grow(~mask, r), r) & mask
        pieces, depth, ends = strands(mask & ~thick, thick, near)
        raised = near - _pool(_pool(near, 2 * r)[1], 2 * r)[0] > 0.04
        on = torch.bincount(pieces[grow(raised & ~mask, 2 * r)], minlength=len(depth)) > 0
        on[0] = False
        return mask & ~(on & (depth < step + BARELY) & (ends < 2))[pieces]

    def _depths(self, image, near, fronts, slope: float, side: int) -> list[torch.Tensor]:
        """One smooth near map per sheet, nearest first. Where two sheets are joined the farther one takes the depth of the nearer."""
        out = []
        for k, front in enumerate(fronts):
            nearer = fronts[k - 1] if k else torch.zeros_like(front)
            own = front & ~nearer
            edge, joint = outlines(image, near, nearer)
            at = own & ~grow(edge, self.clear)
            at = at if bool(at.any()) else own
            if not bool(at.any()):
                out.append(out[-1] if out else near)
                continue
            if k < len(fronts) - 1:
                values = torch.where(joint, out[-1], near) if out else near
                z = blur(level(values, at | joint, slope)[None], round(0.006 * side))[0]
            else:  # wide and gentle, so that straight lines stay straight, and from well beside the outlines
                free = own & ~grow(edge, 4 * self.clear)
                free = free if bool(free.any()) else at
                r = round(0.06 * side)
                z = blur(near[None] * free, r) / blur(free[None].float(), r).clamp(min=1e-6)
                z = smooth_fill(z, (free & at).float())[0]
                z = blur(level(z, torch.ones_like(own), slope / 2)[None], round(0.03 * side))[0]
                if bool(joint.any()):
                    off = out[-1] - z
                    z = z + level(off, joint, slope / 2).clamp(min=0) - level(-off, joint, slope / 2).clamp(min=0)
                    z = blur(z[None], round(0.006 * side))[0]
            out.append(z.clamp(0.0, 1.0))
        return out

    def _matte(self, image, behind, mask, near) -> tuple[torch.Tensor, torch.Tensor]:
        """The colour and the opacity of the object in mask. The blended pixels along its outline are taken apart into the object's
        own colour and what lies behind, so put over `behind` they give the still again and over anything else leave no fringe."""
        e = self.edge
        edge, joint = outlines(image, near, mask)
        band = grow(edge, 7 * e)
        core = mask & ~grow(edge, 8 * e)
        soft = blur(mask[None].float(), e)[0]
        clear = 8 * e
        flat = torch.where(grow(joint, 2 * clear), blur(mask[None].float(), clear)[0], mask.float())
        if not bool(band.any()) or not bool(core.any()):
            return image, flat
        own = smooth_fill(image, core)
        span = own - behind
        size = span.square().sum(0)
        share = (((image - behind) * span).sum(0) / size.clamp(min=1e-6)).clamp(0.0, 1.0)
        sure = (size / 0.03).clamp(0, 1)  # an object of its background's colour has no visible fringe
        away = (blur(edge[None].float(), 3 * e)[0] * 2 * 3 * e).clamp(0, 1)
        guess = soft + (share - soft) * sure * away
        deep = blur(mask[None].float(), 3 * e)[0]  # well inside it is the object, well outside it is not
        alpha = torch.where(band, guess.clamp(0, 1).maximum((deep - 0.75) * 4).minimum(deep * 4), flat)
        pure = torch.where(alpha > 0.3, behind + (image - behind) / alpha.clamp(min=0.3), own).clamp(0.0, 1.0)
        # past the outline the colour right beside it goes on: that from deep inside can be another one, and shows as a thin line
        solid = torch.where(band, alpha > 0.6, mask)
        own = smooth_fill(torch.where(band, pure, image), solid) if bool(solid.any()) else own
        pure = torch.where(alpha > 0.3, pure, own)
        return torch.where(band, pure, torch.where(mask | grow(joint, 3 * clear), image, own)), alpha

    def _rays(self, pose, x: torch.Tensor, y: torch.Tensor):
        """For output points x, y (-1..1): origin and direction of their rays in the still's camera."""
        tx, ty, tz, yaw, pitch = pose
        cy_, sy_, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        dx, dy, dz = x * self.sx / self.zoom, y * self.sy / self.zoom, torch.ones_like(x)
        dx, dz = dx * cy_ + dz * sy_, -dx * sy_ + dz * cy_
        dy, dz = dy * cp - dz * sp, dy * sp + dz * cp
        return (tx, ty, tz), (dx, dy, dz)

    def _seen(self, rays, near) -> tuple[torch.Tensor, torch.Tensor]:
        """Where in the still (-1..1) the rays meet a surface of that nearness."""
        (tx, ty, tz), (dx, dy, dz) = rays
        z = depth_of(near, self.far)
        s = (z - tz) / dz.clamp(min=1e-3)
        return (tx + s * dx) / z / self.sx, (ty + s * dy) / z / self.sy

    def _spread(self, poses: torch.Tensor) -> float:
        """The most pixels by which the nearest and the farthest depth shift against each other."""
        y, x = torch.meshgrid(torch.linspace(-1, 1, 5), torch.linspace(-1, 1, 5), indexing="ij")
        most = 0.0
        for pose in poses.tolist():
            rays = self._rays(pose, x, y)
            (ax, ay), (bx, by) = (self._seen(rays, torch.full_like(x, v)) for v in (1.0, 0.0))
            most = max(most, float((ax - bx).abs().max()) * self.w / 2, float((ay - by).abs().max()) * self.h / 2)
        return most

    def _margin(self, poses: torch.Tensor) -> tuple[int, int, int, int]:
        """How far outside the frame the poses see, at any depth."""
        edge = torch.linspace(-1.0, 1.0, 9)
        x = torch.cat([edge, edge, torch.full((9,), -1.0), torch.ones(9)])
        y = torch.cat([torch.full((9,), -1.0), torch.ones(9), edge, edge])
        lim = [0.0] * 4
        for pose in poses.tolist():
            rays = self._rays(pose, x, y)
            for v in (0.0, 0.5, 1.0):
                xs, ys = self._seen(rays, torch.full_like(x, v))
                for i, over in enumerate((-xs.min(), -ys.min(), xs.max(), ys.max())):
                    lim[i] = max(lim[i], float(over) - 1.0)
        return tuple(0 if over <= 1e-4 else min(math.ceil(over / 2 * side) + 2, round(MARGIN * side))
                     for over, side in zip(lim, (self.w, self.h, self.w, self.h)))

    def render(self, pose, always: bool = False) -> torch.Tensor:
        """One output frame [out_h, out_w, 3] from the camera pose [tx, ty, tz, yaw, pitch]."""
        out_w, out_h = self.size
        p = tuple(float(v) for v in pose)
        if not always and self.zoom == 1.0 and not any(p) and (out_w, out_h) == (self.w, self.h):
            return self.frame.clamp(0.0, 1.0)
        y, x = torch.meshgrid((torch.arange(out_h) + 0.5) / out_h * 2 - 1, (torch.arange(out_w) + 0.5) / out_w * 2 - 1, indexing="ij")
        rays = self._rays(p, x, y)
        left, top, right, bottom = self.pad
        full_w, full_h = self.w + left + right, self.h + top + bottom
        out, cover = torch.zeros(3, out_h, out_w), torch.zeros(out_h, out_w)
        for sheet, near in self.sheets:
            n = torch.full_like(x, float(near.mean()))
            for _ in range(12):  # the surface is flat enough (STRETCH) that looking up its depth where the ray met it settles fast
                u, v = self._seen(rays, n)
                across, down = ((u + 1) / 2 * self.w + left) / full_w, ((v + 1) / 2 * self.h + top) / full_h
                grid = torch.stack([across * 2 - 1, down * 2 - 1], -1)[None]
                n = F.grid_sample(near[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
            seen = F.grid_sample(sheet[None], grid, mode="bicubic", padding_mode="border", align_corners=False)[0].clamp(0.0, 1.0)
            part = (1 - cover) * seen[3]
            out += part * seen[:3]
            cover += part
        return (out / cover.clamp(min=1e-6)).clamp(0.0, 1.0).permute(1, 2, 0)


PLAN_SIDE = 256  # longest side of the copy on which a move is tried out


def _holds(x: torch.Tensor, height: int, width: int) -> bool:
    """Whether x [H, W] (0..1) holds a full patch of that size."""
    height, width = min(height, x.shape[0]), min(width, x.shape[1])
    return bool(F.avg_pool2d((x > 0.5).float()[None, None], (height, width), 1).amax() > 0.97)


def support(frame: torch.Tensor, near_map: torch.Tensor, poses_at, *, far: float, fov: float, zoom: float = 1.0) -> float:
    """The share 0..1 of a move that the still can carry: `poses_at(share)` gives the camera path at that share, and the largest one
    is returned whose farthest frame shows no invented strip wider than OPEN, OPEN_NEAR and OPEN_THIN allow."""
    h, w = frame.shape[:2]
    scale = min(1.0, PLAN_SIDE / max(h, w))
    size = (max(round(h * scale), 16), max(round(w * scale), 16))
    small = F.interpolate(frame[..., :3].float().permute(2, 0, 1)[None], size=size, mode="area")[0].permute(1, 2, 0)
    near = F.interpolate(near_map.float()[None, None], size=size, mode="area")[0, 0]
    side = min(size)

    def fits(share: float) -> bool:
        poses = poses_at(share)
        pose = poses[int(poses.abs().sum(1).argmax())]
        scene = Scene(small, near, poses, far=far, fov=fov, size=(size[1], size[0]), zoom=zoom, plan=True)
        if scene._spread(pose[None]) / size[1] * scene.range > BEND:
            return False
        calm = min(max((BUSY[1] - scene.busy) / (BUSY[1] - BUSY[0]), 0.0), 1.0)
        gap, cut, thin = (round((b + (a - b) * calm) * side) + 1 for a, b in (OPEN, OPEN_NEAR, OPEN_THIN))
        seen = scene.render(pose, always=True)
        if _holds(seen[..., 0], gap, gap):
            return False
        for across, along in ((cut, 0.08), (thin, 0.015)):  # a long cut, a short one
            along = max(round(along * side), 1)
            if _holds(seen[..., 1], along, across) or _holds(seen[..., 2], across, along):
                return False
        return True

    if fits(1.0):
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(6):
        mid = (low + high) / 2
        low, high = (mid, high) if fits(mid) else (low, mid)
    return low
