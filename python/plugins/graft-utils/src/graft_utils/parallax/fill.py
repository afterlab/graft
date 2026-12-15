"""Fill what a still does not show: the pixels a nearer object hides and the margin outside the frame.

`fill(image, known)` invents the unknown pixels from the known ones only, so an object masked out of the picture never shows
up in its own background: a coarse-to-fine patch search (PatchMatch: each unknown patch takes the known patch that fits its
surroundings best, the patches vote for the pixels) on a small copy, whose matches then copy full-resolution pixels; a smooth
membrane takes out the remaining step at the border. `smooth_fill` is the plain smooth version, used for depth."""

from __future__ import annotations

import torch
import torch.nn.functional as F

RADIUS = 3  # patches of 7 x 7 pixels on the small copy
SIDE = 224  # longest side of the finest small copy
ROW_COST, FAR_COST = 0.25, 0.08  # what a match from another height and from far away costs: skies, seas and floors lie in horizontal bands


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
        for _ in range(8):
            near = F.avg_pool2d(F.pad(out, (1, 1, 1, 1), mode="replicate"), 3, 1)
            out = c * w + near * (1.0 - w)
    return out[0]


def grow(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """A bool mask [H, W] widened by radius pixels."""
    if radius <= 0:
        return mask
    return F.max_pool2d(mask[None, None].float(), 2 * radius + 1, 1, radius)[0, 0] > 0.5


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
    base = smooth_fill(img, known)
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
    # the copied pixels next to the border against the real ones there: spread that difference smoothly over the filled area
    ring = torch.zeros(h, w, dtype=torch.bool)
    ring[y[got], x[got]] = True
    ring &= known
    if bool(ring.any()):
        step = smooth_fill(torch.cat([img - copied, (img - copied).abs().amax(0, keepdim=True)]), ring)
        # pixels that do not fit the border at all come from something else: the plain membrane there instead
        fits = (1.5 - step[3] / 0.12).clamp(0.0, 1.0)
        copied = base + (copied + step[:3] - base) * fits
    return torch.where(known, img, copied.clamp(0.0, 1.0))
