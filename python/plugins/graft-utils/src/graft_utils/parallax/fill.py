"""Fill what a still does not show: the pixels a nearer object hides and the margin outside the frame.

`fill(image, known)` invents the unknown pixels from the known ones only, so an object masked out of the picture never shows up in
its own background. Three parts, each for what it does well:

- `_bands`: a membrane that spreads much farther sideways than up and down, since skies, seas and floors lie in horizontal bands;
- `_lines`: thin lines that run into the hole at an angle (a rope, a branch) go straight on for a while;
- a coarse-to-fine patch search (PatchMatch: each unknown patch takes the known patch that fits best) that gives only the fine
  texture. Its colours are not used, so a patch from elsewhere cannot leave an outline.

`smooth_fill` is the plain smooth version, used for depth."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

RADIUS = 3  # patches of 7 x 7 pixels on the small copy
SIDE = 224  # longest side of the finest small copy
ROW_COST, FAR_COST = 0.8, 0.08  # what a match from another height and from far away costs
BAND = 12  # how much farther colours spread sideways than up and down
LINE_SIDE = 400  # longest side of the copy on which lines are carried on
LINE_REACH = 0.15  # how far into the hole they go, as a share of the shorter side
LINE_CONTRAST = 0.01  # the least gradient per pixel of that copy that makes a line


def smooth_fill(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x [C, H, W] where weight [H, W] is 0 replaced by a smooth interpolation of the rest that meets it without a step
    (pull-push, relaxed at every size)."""
    w = weight[None, None].float()
    c = x[None].float() * w
    levels = []
    while True:
        levels.append((c / w.clamp(min=1e-6), w))
        if max(c.shape[-2:]) == 1:
            break
        c = F.avg_pool2d(c, 2, ceil_mode=True, count_include_pad=False)
        w = F.avg_pool2d(w, 2, ceil_mode=True, count_include_pad=False)
        gain = w.clamp(min=0.25) / w.clamp(min=1e-6) * (w > 0) * 4.0  # a cell with any known pixel counts fully
        gain = torch.minimum(gain, 1.0 / w.clamp(min=1e-6))
        c, w = c * gain, w * gain
    out = levels[-1][0]
    for c, w in reversed(levels[:-1]):
        up = F.interpolate(out, size=c.shape[-2:], mode="bilinear", align_corners=False)
        out = c * w + up * (1.0 - w)
        for _ in range(12):
            near = F.avg_pool2d(F.pad(out, (1, 1, 1, 1), mode="replicate"), 3, 1)
            out = c * w + near * (1.0 - w)
    return out[0]


def grow(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """A bool mask [H, W] widened by radius pixels."""
    if radius <= 0:
        return mask
    k = 2 * radius + 1
    return F.max_pool2d(F.max_pool2d(mask[None, None].float(), (1, k), 1, (0, radius)), (k, 1), 1, (radius, 0))[0, 0] > 0.5


def blur(x: torch.Tensor, r: int) -> torch.Tensor:
    """x [C, H, W] blurred with a soft window of about r pixels."""
    if r < 1:
        return x
    k = 2 * r + 1
    for _ in range(2):
        x = F.avg_pool2d(x[None], (1, k), 1, (0, r), count_include_pad=False)
        x = F.avg_pool2d(x, (k, 1), 1, (r, 0), count_include_pad=False)[0]
    return x


def _plain(img: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """Every known pixel as the average of its stretch of the row: a thin upright thing at the border is no band, spread sideways it
    would leave a smear. Beside the margin, which can be wide, only what touches the border goes on, not a lamp or a tree near it."""
    h, w = known.shape
    r = max(1, w // 25)
    both = F.avg_pool2d(torch.cat([img * known, known[None].float()])[None], (1, 2 * r + 1), 1, (0, r))[0]
    out = both[:-1] / both[-1:].clamp(min=1e-6)
    column = torch.arange(w)
    some = known.any(1)
    first = torch.where(known, column, w).amin(1)
    last = torch.where(known, column, -1).amax(1)
    # only rows that are known from the border on: where an object covers it, the first known pixel is any pixel
    for end, inward, open_ in ((first, 1, (first > 0) & (first <= first.min() + 2)), (last, -1, (last < w - 1) & (last >= last.max() - 2))):
        rows = torch.nonzero(some & open_)[:, 0]
        if not len(rows):
            continue
        at = (end[rows, None] + inward * torch.arange(max(3, round(0.006 * w)))).clamp(0, w - 1)
        strip = img[:, rows[:, None], at].masked_fill(~known[rows[:, None], at], math.nan).nanmedian(-1).values
        near = (column - end[rows, None]).abs() <= r
        out[:, rows] = torch.where(near, strip[..., None], out[:, rows])
    return out


def _bands(img: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """The known pixels spread over the rest, BAND times farther sideways than up and down."""
    h, w = known.shape
    narrow = max(w // BAND, 1)
    k = F.interpolate(known[None, None].float(), size=(h, narrow), mode="area")
    c = F.interpolate(_plain(img, known)[None] * known.float(), size=(h, narrow), mode="area") / k.clamp(min=1e-6)
    wide = F.interpolate(smooth_fill(c[0], (k[0, 0] > 0.05).float())[None], size=(h, w), mode="bicubic", align_corners=False)[0]
    # the step that is left at the border fades out over a short way
    unknown = ~known
    ring = known & grow(unknown, 1)
    if bool(ring.any()):
        beside = blur(wide * unknown, 2) / blur(unknown[None].float(), 2).clamp(min=1e-6)
        r = max(2, round(0.03 * min(h, w)))
        mended = wide + smooth_fill((img - beside) * ring, ring) * (2 * blur(known[None].float(), r)).clamp(max=1)
        # between the colours that are near there: a mend for one spot must not make the next one glow
        even = blur(img * known, 2) / blur(known[None].float(), 2).clamp(min=1e-6)
        ends = torch.where(known, torch.cat([even, -even]), -9.0)[None]
        ends = F.max_pool2d(F.max_pool2d(ends, (1, 2 * r + 1), 1, (0, r)), (2 * r + 1, 1), 1, (r, 0))[0]
        high, low = ends[:3], -ends[3:]
        wide = torch.where(high > low, mended.maximum(torch.minimum(low, wide)).minimum(torch.maximum(high, wide)), mended)
    return torch.where(known, img, wide)


def _lines(img: torch.Tensor, known: torch.Tensor, want: torch.Tensor, reach: int) -> torch.Tensor:
    """What to add to the hole so that lines that run into it go straight on: for every pixel up to reach pixels from the border,
    the direction in which it looks back at a line pointing at it, and that line's contrast with its surroundings."""
    h, w = known.shape
    k = known[None].float()
    s = blur(img * k, 1) / blur(k, 1).clamp(min=1e-6) * k
    solid = ~grow(~known, 2)
    solid[:1], solid[-1:], solid[:, :1], solid[:, -1:] = False, False, False, False
    gx, gy = torch.zeros_like(s), torch.zeros_like(s)
    gx[:, :, 1:-1], gy[:, 1:-1] = (s[:, :, 2:] - s[:, :, :-2]) / 2, (s[:, 2:] - s[:, :-2]) / 2
    gx, gy = gx * solid, gy * solid
    a, b, c = blur(torch.stack([(gx * gx).sum(0), (gx * gy).sum(0), (gy * gy).sum(0)]), 3) / blur(solid[None].float(), 3).clamp(min=0.05)
    gap = ((a - c).square() + 4 * b.square()).sqrt()
    # one direction, well above the grain
    clear = ((gap / (a + c + 1e-9) - 0.75) / 0.2).clamp(0, 1) * ((a + c).sqrt() / LINE_CONTRAST - 1).clamp(0, 1)
    along = 0.5 * torch.atan2(2 * b, a - c) + math.pi / 2
    clear = clear * ((along.sin().abs() - 0.35) / 0.25).clamp(0, 1)  # level lines go on with their band
    r = max(3, round(0.011 * min(h, w)))
    contrast = (img - blur(img * k, r) / blur(k, r).clamp(min=1e-6)) * k
    out = torch.zeros_like(img)
    y, x = torch.nonzero(want & ~known & grow(known, reach), as_tuple=True)
    if not len(y):
        return out
    here = torch.stack([y, x]).float()
    deep = ~grow(~known, 7)
    best, turn = torch.zeros(len(y)), torch.zeros(len(y))
    far, inside = torch.zeros(len(y)), torch.arange(3.0, 16.0, 3.0)
    for i in range(96):
        t = 2 * math.pi * i / 96
        step = torch.tensor([[math.sin(t)], [math.cos(t)]])
        dist = torch.zeros(len(y))
        for n in range(1, reach + 1):
            qy, qx = (here + n * step).round().long()
            hit = (qy >= 0) & (qy < h) & (qx >= 0) & (qx < w) & (dist == 0)
            dist[hit & known[qy.clamp(0, h - 1), qx.clamp(0, w - 1)]] = n
        # a line that only runs along the border is none that goes on behind it
        ey, ex = (here + (dist + inside[-1]) * step).round().long()
        dist[~deep[ey.clamp(0, h - 1), ex.clamp(0, w - 1)]] = 0
        at = torch.nonzero(dist > 0)[:, 0]
        if not len(at):
            continue
        fit, lean = torch.zeros(len(at)), torch.zeros(len(at))
        for more in inside.tolist():
            qy, qx = (here[:, at] + (dist[at] + more) * step).round().long()
            ok = (qy >= 0) & (qy < h) & (qx >= 0) & (qx < w)
            qy, qx = qy.clamp(0, h - 1), qx.clamp(0, w - 1)
            off = torch.remainder(along[qy, qx] - t + math.pi / 2, math.pi) - math.pi / 2
            part = ok * clear[qy, qx] * (1 - (off / math.radians(6)).square()).clamp(min=0)
            fit, lean = fit + part, lean + part * off
        lean = lean / fit.clamp(min=1e-6)
        fit = (fit / len(inside) * 2.5 - 0.6).clamp(0, 1) * (1 - (dist[at] / (reach + 1)).square())  # a line, not a corner or a letter
        better = fit > best[at]
        i = at[better]
        best[i], turn[i], far[i] = fit[better], t + lean[better], dist[at][better]
    at = torch.nonzero(best > 0)[:, 0]
    if len(at):  # seen along the line itself, so its sides stay straight
        step = torch.stack([torch.sin(turn[at]), torch.cos(turn[at])])
        value = torch.zeros(3, len(at))
        for more in inside.tolist():
            q = here[:, at] + (far[at] + more) * step
            grid = torch.stack([(q[1] + 0.5) / w * 2 - 1, (q[0] + 0.5) / h * 2 - 1], -1)[None, None]
            value += F.grid_sample(contrast[None], grid, mode="bilinear", align_corners=False)[0, :, 0] / len(inside)
        out[:, y[at], x[at]] = value * best[at]
    return out


def structure(img: torch.Tensor, known: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """What lies behind, without its fine texture: horizontal bands, and lines that go on straight."""
    h, w = known.shape
    base = _bands(img, known)
    scale = min(1.0, LINE_SIDE / max(h, w))
    sh, sw = max(round(h * scale), 1), max(round(w * scale), 1)
    if min(sh, sw) < 48:
        return base
    k = F.interpolate(known[None, None].float(), size=(sh, sw), mode="area")
    small = (F.interpolate(img[None] * known.float(), size=(sh, sw), mode="area") / k.clamp(min=1e-6))[0]
    some = F.interpolate(want[None, None].float(), size=(sh, sw), mode="area")[0, 0] > 0
    extra = _lines(small, k[0, 0] > 0.99, some, round(LINE_REACH * min(sh, sw)))
    out = base + F.interpolate(extra[None], size=(h, w), mode="bicubic", align_corners=False)[0]
    return torch.where(known, img, out)


class _Level:
    """One size of the patch search: the known picture, its patches, and where matches may come from."""

    def __init__(self, img: torch.Tensor, known: torch.Tensor, want: torch.Tensor, base: torch.Tensor, h: int, w: int):
        size = 2 * RADIUS + 1
        k = F.interpolate(known[None, None].float(), size=(h, w), mode="area")
        self.img = (F.interpolate(img[None] * known.float(), size=(h, w), mode="area") / k.clamp(min=1e-6))[0]
        self.known = k[0, 0] > 0.99
        self.rest = torch.where(self.known, self.img, F.interpolate(base[None], size=(h, w), mode="area")[0])
        self.h, self.w = h, w
        inside = torch.zeros(h, w, dtype=torch.bool)
        inside[RADIUS : h - RADIUS, RADIUS : w - RADIUS] = True
        self.source = inside & ~grow(~self.known, RADIUS)
        need = ~self.known & grow(F.interpolate(want[None, None].float(), size=(h, w), mode="area")[0, 0] > 0, RADIUS)
        self.target = torch.nonzero(grow(need, RADIUS))  # [N, 2] patch centres that touch a pixel to be invented
        self.patches = self.unfold(torch.where(self.known, self.img, torch.zeros(())))
        self.size = size

    def unfold(self, img: torch.Tensor) -> torch.Tensor:
        pad = F.pad(img[None], (RADIUS,) * 4, mode="replicate")
        return F.unfold(pad, 2 * RADIUS + 1)[0].T  # [H * W, 3 * 49]

    def random_sources(self, n: int, gen: torch.Generator) -> torch.Tensor:
        src = torch.nonzero(self.source)
        return src[torch.randint(len(src), (n,), generator=gen)]

    def cost(self, mine: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        ok = (q[:, 0] >= 0) & (q[:, 0] < self.h) & (q[:, 1] >= 0) & (q[:, 1] < self.w)
        i = q[:, 0].clamp(0, self.h - 1) * self.w + q[:, 1].clamp(0, self.w - 1)
        ok &= self.source.reshape(-1)[i]
        away = (q - self.target).float()
        d = (mine - self.patches[i]).square().mean(1) + (ROW_COST * away[:, 0] / self.h).square() + (FAR_COST * away[:, 1] / self.w).square()
        return torch.where(ok, d, torch.full_like(d, float("inf")))

    def search(self, cur: torch.Tensor, match: torch.Tensor, gen: torch.Generator, rounds: int) -> tuple[torch.Tensor, torch.Tensor]:
        mine = self.unfold(cur)[self.target[:, 0] * self.w + self.target[:, 1]]
        best = self.cost(mine, match)
        field = torch.full((self.h, self.w, 2), -(10**6), dtype=torch.long)
        ty, tx = self.target[:, 0], self.target[:, 1]
        for _ in range(rounds):
            for step in (8, 4, 2, 1):
                for dy, dx in ((0, step), (0, -step), (step, 0), (-step, 0)):  # a neighbour's match, moved along
                    field[ty, tx] = match
                    q = field[(ty + dy).clamp(0, self.h - 1), (tx + dx).clamp(0, self.w - 1)] - torch.tensor([dy, dx])
                    match, best = self.better(mine, match, best, q)
            reach = max(self.h, self.w) // 2
            while reach >= 1:
                q = match + torch.randint(-reach, reach + 1, match.shape, generator=gen)
                match, best = self.better(mine, match, best, q)
                reach //= 3
        return match, best

    def better(self, mine, match, best, q):
        c = self.cost(mine, q)
        take = c < best
        return torch.where(take[:, None], q, match), torch.where(take, c, best)

    def vote(self, match: torch.Tensor, cost: torch.Tensor) -> torch.Tensor:
        """Every matched patch votes for the pixels it covers, good matches louder."""
        n = self.h * self.w
        sigma = torch.quantile(cost[torch.isfinite(cost)][:200000], 0.75).clamp(min=1e-6)
        w = torch.exp(-cost / (2 * sigma)).clamp(min=1e-6)
        at = self.target[:, 0] * self.w + self.target[:, 1]
        stack = torch.zeros(n, self.patches.shape[1])
        stack[at] = self.patches[match[:, 0] * self.w + match[:, 1]] * w[:, None]
        weight = torch.zeros(n, self.size * self.size)
        weight[at] = w[:, None]
        out = (self.h + 2 * RADIUS, self.w + 2 * RADIUS)
        num = F.fold(stack.T[None], out, self.size)[0, :, RADIUS:-RADIUS, RADIUS:-RADIUS]
        den = F.fold(weight.T[None], out, self.size)[0, :, RADIUS:-RADIUS, RADIUS:-RADIUS]
        return torch.where(self.known | (den[0] <= 0), self.rest, num / den.clamp(min=1e-9))


def fill(img: torch.Tensor, known: torch.Tensor, seed: int = 0, want: torch.Tensor | None = None) -> torch.Tensor:
    """img [3, H, W] with the pixels outside known [H, W] invented from the pixels inside it (only those in `want` with care)."""
    img = img.float()
    want = ~known if want is None else want & ~known
    if bool(known.all()):
        return img
    if not bool(known.any()):
        return torch.full_like(img, 0.5)
    base = structure(img, known, want)
    gen = torch.Generator().manual_seed(seed)
    h, w = known.shape
    top = min(1.0, SIDE / max(h, w))
    sizes = []
    for f in (0.25, 0.5, 1.0):
        sh, sw = max(round(h * top * f), 1), max(round(w * top * f), 1)
        if min(sh, sw) >= 4 * RADIUS + 2:
            sizes.append((sh, sw))
    level = match = cost = None
    for sh, sw in sizes:
        new = _Level(img, known, want, base, sh, sw)
        if not bool(new.source.any()) or not len(new.target):
            continue
        if level is None:
            cur = new.rest
            match = new.random_sources(len(new.target), gen)
        else:  # the coarser level's offsets, scaled up
            offset = torch.zeros(level.h, level.w, 2)
            offset[level.target[:, 0], level.target[:, 1]] = (match - level.target).float()
            ratio = torch.tensor([sh / level.h, sw / level.w])
            at = torch.minimum((new.target / ratio).long(), torch.tensor([level.h - 1, level.w - 1]))
            match = new.target + (offset[at[:, 0], at[:, 1]] * ratio).round().long()
            lost = ~torch.isfinite(new.cost(new.patches[new.target[:, 0] * new.w + new.target[:, 1]], match))
            match[lost] = new.random_sources(int(lost.sum()), gen)
            cur = new.vote(match, torch.zeros(len(match)))
        level = new
        for _ in range(4):
            match, cost = level.search(cur, match, gen, 1)
            cur = level.vote(match, cost)
    if level is None:
        return base
    return _copy(img, known, base, level, match, cost)


def _copy(img, known, base, level: _Level, match, cost) -> torch.Tensor:
    """Full-resolution pixels through the matches: each pixel averages what its own and the next patches copy there."""
    h, w = known.shape
    fy, fx = h / level.h, w / level.w
    offset = torch.zeros(level.h, level.w, 2)
    trust = torch.zeros(level.h, level.w)
    at = level.target
    offset[at[:, 0], at[:, 1]] = (match - at).float() * torch.tensor([fy, fx])
    trust[at[:, 0], at[:, 1]] = torch.exp(-cost / (2 * cost.median().clamp(min=1e-6))).clamp(min=1e-4)
    near = torch.zeros(level.h, level.w, dtype=torch.bool)
    near[at[:, 0], at[:, 1]] = True
    need = torch.nonzero(F.interpolate(near[None, None].float(), size=(h, w), mode="nearest")[0, 0] > 0.5)
    y, x = need[:, 0], need[:, 1]
    cy, cx = (y + 0.5) / fy - 0.5, (x + 0.5) / fx - 0.5
    y0, x0 = cy.floor().long(), cx.floor().long()
    flat, total, count = img.reshape(3, -1), torch.zeros(3, len(need)), torch.zeros(len(need))
    for dy, dx, share in ((0, 0, (1 - (cy - y0)) * (1 - (cx - x0))), (0, 1, (1 - (cy - y0)) * (cx - x0)),
                          (1, 0, (cy - y0) * (1 - (cx - x0))), (1, 1, (cy - y0) * (cx - x0))):
        ly, lx = (y0 + dy).clamp(0, level.h - 1), (x0 + dx).clamp(0, level.w - 1)
        qy = (y + offset[ly, lx, 0]).round().long().clamp(0, h - 1)
        qx = (x + offset[ly, lx, 1]).round().long().clamp(0, w - 1)
        weight = (share.float() + 1e-3) * trust[ly, lx] * known[qy, qx]
        total += flat[:, qy * w + qx] * weight
        count += weight
    copied = base.clone()
    got = count > 1e-9
    copied[:, y[got], x[got]] = total[:, got] / count[got]
    # only its fine texture, and less of it where nothing fitted: the colours are those of the structure
    r = max(2, round(0.008 * min(h, w)))
    detail = copied - blur(copied, r)
    usual = (img - blur(img * known, r) / blur(known[None].float(), r).clamp(min=1e-6)).abs()[:, known]
    most = 3.0 * usual.median()  # texture, not things: a letter or a lamp copied from elsewhere stays out
    detail = most * torch.tanh(detail / most.clamp(min=1e-6))
    detail = detail * torch.exp(-(blur(copied, r) - base).square().sum(0) / 0.01)  # and only from something of the same colour
    return torch.where(known, img, (base + detail).clamp(0.0, 1.0))
