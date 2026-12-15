"""CPU check of the Parallax node on a made-up photo: a red figure with soft edges in front of a blue-green sky over a darker sea,
with the soft-edged depth map a depth model would give. For orbits, trucks, ping-pong and loop:

- there is one figure: no red outside the place the moved camera sees it in (a ghost copy, a torn piece, an outline left behind);
- the figure is whole: no background inside it;
- what the move uncovers looks like the sky and the sea beside it, not like a smear of something else;
- a clip that returns to its start ends on the still, and neighbouring frames differ by little (nothing pops or flickers).

    python -m graft_utils_dev.parallax_check [folder for the frames]
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from graft_utils.parallax import camera, nodes

W, H = 320, 256
FAR, FOV, FOCUS = 4.0, 50.0, 2.0
NEAR_FIGURE, NEAR_SKY = 0.7, 0.05
HORIZON = 0.6
CLIPS = [("orbit left", 0.3, "none"), ("orbit right", 0.3, "none"), ("truck right", 0.25, "none"), ("truck left", 0.25, "none"),
         ("orbit left", 0.3, "ping-pong"), ("truck right", 0.25, "loop")]


class _Ctx:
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
    clip, info = nodes.parallax(_Ctx(), picture[None], near[None, ..., None].expand(1, H, W, 3), move=move, amount=amount, frames=frames, fps=24.0,
                                easing="smooth", loop=loop, depth_range=FAR, focus=FOCUS, fov=FOV, move_x=0.0, move_y=0.0, move_z=0.0,
                                turn=0.0, zoom=1.0)
    name = f"{move} {amount}{'' if loop == 'none' else ' ' + loop}"
    if out is not None:
        from PIL import Image

        out.mkdir(parents=True, exist_ok=True)
        strip = torch.cat([clip[i] for i in (0, frames // 4, frames // 2, frames - 1)], 1)
        Image.fromarray((strip * 255).round().byte().numpy()).save(out / f"{name.replace(' ', '-')}.png")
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
    for clip in CLIPS:
        found = check(*clip, out=Path(argv[0]) if argv else None)
        bad += found
        print(f"{'FAIL' if found else 'ok  '} {clip[0]} {clip[1]} {clip[2]}")
        for line in found[:6]:
            print("      ", line)
    print("ok" if not bad else f"{len(bad)} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
