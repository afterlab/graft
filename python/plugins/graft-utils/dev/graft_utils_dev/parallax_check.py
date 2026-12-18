"""CPU check of the Parallax node on two made-up photos with the soft-edged depth maps a depth model would give.

A red figure in front of a blue-green sky over a darker sea, for orbits, trucks, dollies, ping-pong and loop:

- there is one figure: no red outside the place the moved camera sees it in (a ghost copy, a torn piece, an outline left behind);
- the figure is whole: no background inside it;
- what the move uncovers looks like the sky and the sea beside it, not like a smear of something else;
- a clip that returns to its start ends on the still, and neighbouring frames differ by little (nothing pops or flickers).

The figure at a ship's wheel, whose handles and spokes the depth map puts much farther away than its rim, with a rope behind them:

- the wheel and the figure are one piece in every frame, as in the photo: no handle comes off, no scrap floats;
- the rope is whole and straight wherever the photo shows it;
- the horizon stays level where it is made up;
- a move far beyond what the picture supports is made smaller, and the run info and the log say so; a small one is left alone.

Two thin things in front of the same sky:

- a stalk on the open ground, whose depth fades from just above to just below the step at which the picture is cut, stays one line;
- a stem that joins a pot and a crown belongs to them also where the curtain behind it has its colour.

    python -m graft_utils_dev.parallax_check [folder for the frames]
"""

from __future__ import annotations

import math
import sys
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from graft_utils.parallax import camera, nodes

W, H = 320, 256
FAR, FOV, FOCUS = 4.0, 50.0, 2.0
NEAR_FIGURE, NEAR_SKY = 0.7, 0.05
HORIZON = 0.6
ROPE = ((0.06, 0.0), (0.46, 0.62))  # from, to (x, y in 0..1 of the frame)
CLIPS = [("orbit left", 0.3, "none"), ("orbit right", 0.3, "none"), ("truck right", 0.25, "none"), ("truck left", 0.25, "none"),
         ("dolly in", 0.25, "none"), ("dolly out", 0.25, "none"), ("orbit left", 0.3, "ping-pong"), ("truck right", 0.25, "loop")]


class _Ctx:
    def __init__(self):
        self.log = self
        self.said: list[str] = []

    def warning(self, text: str, *args) -> None:
        self.said.append(text % args)

    def check_cancelled(self) -> None:
        pass

    def progress(self, *_args) -> None:
        pass


def _blur(x: torch.Tensor, r: int) -> torch.Tensor:
    for _ in range(2):
        x = F.avg_pool2d(x[None, None], 2 * r + 1, 1, r, count_include_pad=False)[0, 0]
    return x


def _figure(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Head and shoulders, down to the lower edge (x, y in 0..1 of the frame)."""
    head = ((x - 0.5) / 0.07) ** 2 + ((y - 0.32) / 0.11) ** 2 < 1
    body = ((x - 0.5).abs() < 0.16 * ((y - 0.40) / 0.12).clamp(0, 1)) & (y > 0.40)
    return head | body


def scene() -> tuple[torch.Tensor, torch.Tensor]:
    """(picture [H, W, 3], near map [H, W])."""
    g = torch.Generator().manual_seed(3)
    y, x = torch.meshgrid((torch.arange(H) + 0.5) / H, (torch.arange(W) + 0.5) / W, indexing="ij")
    cloud = F.interpolate(torch.rand(1, 1, 9, 11, generator=g), size=(H, W), mode="bicubic", align_corners=False)[0, 0] - 0.5
    grain = torch.randn(H, W, generator=g) * 0.012
    sky = torch.stack([0.25 + 0.10 * cloud, 0.50 + 0.15 * cloud, 0.58 + 0.15 * cloud], -1)
    waves = 0.04 * torch.sin(y * 220 + 3 * torch.sin(x * 9))
    sea = torch.stack([0.08 + waves, 0.22 + waves, 0.32 + waves], -1)
    back = torch.where((y < HORIZON)[..., None], sky, sea)
    cloth = 0.06 * torch.sin(x * 160) * torch.sin(y * 140)
    red = torch.stack([0.78 + cloth, 0.16 + cloth, 0.12 + cloth], -1)
    cover = _blur(_figure(x, y).float(), 1)[..., None]
    picture = (red * cover + back * (1 - cover) + grain[..., None]).clamp(0, 1)
    near = NEAR_SKY + 0.05 * (y - 0.5).clamp(min=0) + (NEAR_FIGURE - NEAR_SKY) * _blur(_figure(x, y).float(), 2)
    return picture, near


def _wheel(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(rim, handles and spokes) of a ship's wheel in front of the figure's lower half."""
    dx, dy = (x - 0.5) * W / H, y - 1.0
    far = (dx * dx + dy * dy).sqrt()
    turn = torch.atan2(dx, -dy)
    rim = (far - 0.34).abs() < 0.035
    bars = torch.zeros_like(rim)
    for angle in (-75, -45, -15, 15, 45, 75):
        off = turn - math.radians(angle)
        bars |= ((far * torch.sin(off)).abs() < 0.013) & (torch.cos(off) > 0) & (far > 0.1) & (far < 0.50)
    return rim, bars & ~rim


def _rope(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pixels from the middle of the rope; far away beyond its ends."""
    (ax, ay), (bx, by) = ROPE
    ux, uy = (bx - ax) * W, (by - ay) * H
    long = math.hypot(ux, uy)
    px, py = (x - ax) * W, (y - ay) * H
    along = (px * ux + py * uy) / long
    return torch.where((along >= 0) & (along <= long), (px * uy - py * ux).abs() / long, torch.full_like(x, 1e3))


def ship() -> tuple[torch.Tensor, torch.Tensor]:
    """(picture, near map) of the figure at the wheel."""
    picture, near = scene()
    y, x = torch.meshgrid((torch.arange(H) + 0.5) / H, (torch.arange(W) + 0.5) / W, indexing="ij")
    figure = _figure(x, y)
    rope = ((1.8 - _rope(x, y)).clamp(0, 1) * ~figure)[..., None]
    picture = picture * (1 - rope) + 0.03 * rope
    rim, bars = _wheel(x, y)
    yellow = torch.tensor([0.80, 0.66, 0.10])
    for part, depth in ((bars, 0.68), (rim, 0.98)):
        cover = _blur(part.float(), 1)[..., None] if part is rim else part.float()[..., None]
        picture = picture * (1 - cover) + yellow * cover
        share = _blur(part.float(), 1)
        near = near * (1 - share) + depth * share
    return picture.clamp(0, 1), near


def _pieces(mask: torch.Tensor) -> list[int]:
    """The sizes of the connected parts of a mask, largest first, without the smaller ones that the frame cuts off."""
    label = torch.where(mask, torch.arange(1, mask.numel() + 1).reshape(mask.shape), 0).float()
    while True:
        wider = F.max_pool2d(label[None, None], 3, 1, 1)[0, 0] * mask
        if torch.equal(wider, label):
            break
        label = wider
    names, sizes = torch.unique(label[mask], return_counts=True)
    cut = torch.cat([label[0], label[-1], label[:, 0], label[:, -1]]).unique()
    largest = int(sizes.argmax())
    return sorted((int(n) for i, n in enumerate(sizes) if i == largest or names[i] not in cut), reverse=True)


def check_ship(move: str, amount: float, loop: str, out: Path | None = None) -> list[str]:
    picture, near = ship()
    frames = 13
    ctx = _Ctx()
    clip, info = _run(ctx, picture, near, move, amount, loop, frames)
    name = f"ship, {move} {amount}{'' if loop == 'none' else ' ' + loop}"
    _save(out, name, clip)
    found = []
    z = float(camera.depth_of(torch.tensor(NEAR_SKY), FAR))
    (_, _), (_, rope_end) = ROPE
    for i in range(frames):
        f, pose = clip[i], info["camera"][i]
        yellow = torch.minimum(f[..., 0], f[..., 1]) - f[..., 2]
        red = f[..., 0] - f[..., 1:].amax(-1)
        thing = (yellow > 0.2) | (red > 0.2)
        parts = _pieces(thing)
        if len(parts) > 1 and sum(parts[1:]) > 6:
            found.append(f"{name}, frame {i}: the wheel and the figure are in {len(parts)} pieces ({parts[:4]} pixels)")
        x, y = _seen_at(pose, z)
        there = ~_grow(_figure(x, y) | _wheel(x, y)[0] | _wheel(x, y)[1], 8) & (x > 0.02) & (x < 0.98) & (y > 0.02)  # the photo shows it
        clear = there & ~_grow(thing, 5)
        line = (_rope(x, y) < 0.7) & clear & (y < HORIZON - 0.04) & (y < rope_end)
        dark = _grow(f.amax(-1) < 0.28, 2)
        lost = int((line & ~dark).sum())
        if lost > 0.05 * int(line.sum()):
            found.append(f"{name}, frame {i}: the rope is broken or bent ({lost} of {int(line.sum())} pixels)")
        beside = ~_grow(thing, 5) & (_rope(x, y) > 8)
        for low, high, sky in ((-0.06, -0.03, True), (0.03, 0.06, False)):
            row = beside & (y > HORIZON + low) & (y < HORIZON + high)
            wrong = int((row & ((f[..., 1] > 0.36) != sky)).sum())
            if wrong > 0.06 * int(row.sum()) + 3:
                found.append(f"{name}, frame {i}: the horizon is not level ({wrong} of {int(row.sum())} pixels)")
    if info["limited"] != bool(ctx.said):
        found.append(f"{name}: the log and the run info disagree about the limit")
    return found


def check_limits() -> list[str]:
    picture, near = ship()
    found = []
    for amount, limited in ((1.2, True), (0.02, False)):
        ctx = _Ctx()
        _, info = _run(ctx, picture, near, "orbit left", amount, "none", 2)
        if info["limited"] is not limited or bool(ctx.said) is not limited or (info["used"]["amount"] < amount) is not limited:
            found.append(f"orbit left {amount}: limited is {info['limited']}, used {info['used']}, log {ctx.said}")
    return found


def _front(picture: torch.Tensor, near: torch.Tensor) -> tuple[torch.Tensor, float]:
    """What the renderer takes for nearer than the first depth step, and that step."""
    poses = camera.path("truck left", 2, amount=0.05, loop="none", easing="linear", pivot=FOCUS, custom=(0.0, 0.0, 0.0, 0.0))
    made = camera.Scene(picture, near, poses, far=FAR, fov=FOV, size=(W, H))
    return made._front(picture.permute(2, 0, 1), camera.snap_edges(near), made.steps[0], min(W, H)), made.steps[0]


def check_stalk(out: Path | None = None) -> list[str]:
    picture, near = scene()
    y, x = torch.meshgrid((torch.arange(H) + 0.5) / H, (torch.arange(W) + 0.5) / W, indexing="ij")
    ground = (y > HORIZON) & (near < 0.2)
    _, step = _front(picture, near)
    slope = (step + 0.04 - NEAR_SKY) / (0.86 - HORIZON)
    near = torch.where(ground, NEAR_SKY + slope * (y - HORIZON), near)
    picture = torch.where(ground[..., None], torch.tensor([0.62, 0.64, 0.66]), picture)
    high = ((0.86 - y) / 0.5).clamp(0, 1)  # from the ground to the tip
    stalk = ((x - 0.84 - 0.03 * high).abs() * W < 1.3) & (y <= 0.87) & (y > 0.36)
    picture = torch.where(stalk[..., None], torch.tensor([0.03, 0.02, 0.02]), picture)
    near = torch.where(_grow(stalk, 1), step + 0.02 - 0.06 * high, near)
    found = []
    front, step = _front(picture, near)
    over = stalk & (y < HORIZON + (step - 0.04 - NEAR_SKY) / slope)  # where the ground beside it lies behind the step
    cut = int((over & front).sum())
    if 0.1 < cut / int(over.sum()) < 0.9:
        found.append(f"stalk: cut in two by the depth step ({cut} of {int(over.sum())} pixels are in front)")
    clip, _ = _run(_Ctx(), picture, near, "orbit right", 0.3, "none", 7)
    _save(out, "stalk, orbit right 0.3", clip)
    for i, f in enumerate(clip):
        dark = (f.amax(-1) < 0.2) & (x > 0.7)
        parts = _pieces(dark)
        rows = int(dark.any(1).sum())
        if sum(parts[1:]) > 3 or rows < 0.95 * int(stalk.any(1).sum()):
            found.append(f"stalk, frame {i}: in {len(parts)} piece(s) ({parts[:4]} pixels) over {rows} rows")
    return found


def check_stem() -> list[str]:
    picture, near = scene()
    y, x = torch.meshgrid((torch.arange(H) + 0.5) / H, (torch.arange(W) + 0.5) / W, indexing="ij")
    brown = torch.tensor([0.36, 0.26, 0.18])
    curtain = (x > 0.72) & (x < 0.96)
    stem = ((x - 0.84).abs() * W < 1.6) & (y > 0.4) & (y < 0.8)
    crown = ((x - 0.84) / 0.07) ** 2 + ((y - 0.32) / 0.1) ** 2 < 1
    pot = ((x - 0.84).abs() < 0.06) & (y > 0.78)
    for part, colour in ((curtain | stem, brown), (crown, torch.tensor([0.10, 0.45, 0.12])), (pot, torch.tensor([0.9, 0.9, 0.9]))):
        picture = torch.where(part[..., None], colour, picture)
    near = torch.where(stem | crown | pot, torch.tensor(NEAR_FIGURE), near)
    lost = int((stem & ~_front(picture, near)[0]).sum())
    return [f"stem: {lost} of {int(stem.sum())} pixels are left on the curtain"] if lost > 0.1 * int(stem.sum()) else []


def _run(ctx: _Ctx, picture: torch.Tensor, near: torch.Tensor, move: str, amount: float, loop: str,
         frames: int) -> tuple[torch.Tensor, dict]:
    return nodes.parallax(ctx, picture[None], near[None, ..., None].expand(1, H, W, 3), move=move, amount=amount, frames=frames, fps=24.0,
                          easing="smooth", loop=loop, depth_range=FAR, focus=FOCUS, fov=FOV, move_x=0.0, move_y=0.0, move_z=0.0,
                          turn=0.0, zoom=1.0)


def _save(out: Path | None, name: str, clip: torch.Tensor) -> None:
    if out is None:
        return
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    n = len(clip)
    strip = torch.cat([clip[i] for i in (0, n // 4, n // 2, n - 1)], 1)
    Image.fromarray((strip * 255).round().byte().numpy()).save(out / f"{name.replace(',', '').replace(' ', '-')}.png")


def _seen_at(pose: list[float], z: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Where in the still (0..1) each output pixel looks when everything lies at depth z."""
    tx, ty, tz, yaw, _ = pose
    sx = math.tan(math.radians(FOV) / 2)
    sy = sx * H / W
    v, u = torch.meshgrid(((torch.arange(H) + 0.5) / H * 2 - 1) * sy, ((torch.arange(W) + 0.5) / W * 2 - 1) * sx, indexing="ij")
    dx, dz = u * math.cos(yaw) + math.sin(yaw), -u * math.sin(yaw) + math.cos(yaw)
    s = (z - tz) / dz
    return ((tx + s * dx) / z / sx + 1) / 2, ((ty + s * v) / z / sy + 1) / 2


def _grow(mask: torch.Tensor, r: int) -> torch.Tensor:
    return F.max_pool2d(mask[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0.5


def check(move: str, amount: float, loop: str, out: Path | None = None) -> list[str]:
    picture, near = scene()
    frames = 25
    clip, info = _run(_Ctx(), picture, near, move, amount, loop, frames)
    name = f"{move} {amount}{'' if loop == 'none' else ' ' + loop}"
    _save(out, name, clip)
    found = []
    z = float(camera.depth_of(torch.tensor(NEAR_FIGURE), FAR))
    for i in range(frames):
        f, pose = clip[i], info["camera"][i]
        if not bool(torch.isfinite(f).all()):
            found.append(f"{name}, frame {i}: not finite")
            continue
        red = f[..., 0] - f[..., 1:].amax(-1)  # about 0.6 on the figure, below 0 on the background
        x, y = _seen_at(pose, z)
        figure = _figure(x, y)
        stray = int(((red > 0.12) & ~_grow(figure, 8)).sum())  # its soft outline may reach a few pixels out
        if stray > 8:
            found.append(f"{name}, frame {i}: {stray} pixels of the figure outside its place")
        inner = ~_grow(~figure, 6) & (x > 0.02) & (x < 0.98) & (y > 0.02) & (y < 0.98)
        holes = int(((red < 0.3) & inner).sum())
        if holes > 8:
            found.append(f"{name}, frame {i}: {holes} pixels of background inside the figure")
        # the background everywhere else, against the range of the still's own sky and sea
        open_ = ~_grow(figure, 5)
        for part, want in ((y < HORIZON - 0.12, (0.25, 0.50, 0.58)), (y > HORIZON + 0.12, (0.08, 0.22, 0.32))):
            off = (f - torch.tensor(want)).abs().amax(-1) > 0.2
            wrong = int((off & part & open_).sum())
            if wrong > 0.005 * int((part & open_).sum()):
                found.append(f"{name}, frame {i}: {wrong} background pixels look like something else")
    steps = (clip[1:] - clip[:-1]).abs().mean((1, 2, 3))
    if float(steps.max()) > 0.05:
        found.append(f"{name}: frame {int(steps.argmax()) + 1} jumps from the one before ({float(steps.max()):.3f})")
    still = torch.equal(clip[0], picture) and (loop == "none" or float((clip[-1] - picture).abs().max()) < 1e-3)
    if not still:
        found.append(f"{name}: the clip does not start{'' if loop == 'none' else ' and end'} on the still")
    return found


def main(argv: list[str]) -> int:
    bad = []
    out = Path(argv[0]) if argv else None
    runs = [(f"{kind.__name__} {' '.join(map(str, clip))}", partial(kind, *clip, out=out)) for kind in (check, check_ship) for clip in CLIPS]
    runs += [("check_stalk", partial(check_stalk, out=out)), ("check_stem", check_stem), ("check_limits", check_limits)]
    for name, run in runs:
        found = run()
        bad += found
        print(f"{'FAIL' if found else 'ok  '} {name}", flush=True)
        for line in found[:6]:
            print("      ", line)
    print("ok" if not bad else f"{len(bad)} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
