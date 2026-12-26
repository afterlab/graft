"""Writes the splat fixture both renderers are held to: crates/graft-ui/src/media/splat/fixtures/ (scene.ply, scene.json and one
PNG per camera, drawn by the Python rasteriser). Run it again only when the rasteriser's rules change, and say so in the commit.

    python python/plugins/graft-3d/dev/graft_3d_dev/splat_fixture.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

from graft_3d.splat import Splat
from graft_3d.splat import rasterize as R
from graft_3d.splat.ply import write_ply

ROOT = Path(__file__).resolve().parents[5]
OUT = ROOT / "crates" / "graft-ui" / "src" / "media" / "splat" / "fixtures"
# yaw, pitch, zoom, pan (radians and radii, the viewer's orbit), picture size, background.
CAMERAS = [
    (0.0, 0.0, 1.0, (0.0, 0.0), (64, 48), (0.0, 0.0, 0.0)),
    (2.0, 0.5, 1.6, (0.0, 0.0), (80, 64), (0.129, 0.129, 0.141)),
    (-1.0, -0.4, 1.2, (0.2, -0.1), (72, 72), (1.0, 1.0, 1.0)),
]


def scene() -> Splat:
    g = torch.Generator().manual_seed(14)
    n = 120
    d = torch.randn(n, 3, generator=g)
    means = d / d.norm(dim=1, keepdim=True) * torch.rand(n, 1, generator=g).pow(1 / 3)
    scales = -2.6 + 0.5 * torch.randn(n, 3, generator=g)
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=1)
    opacities = -1.0 + 4.0 * torch.rand(n, generator=g)
    sh0 = 3.0 * torch.rand(n, 3, generator=g) - 1.5
    shN = 0.3 * torch.randn(n, 15, 3, generator=g)
    return Splat(means, scales, quats, opacities, sh0, shN, name="scene")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = scene()
    write_ply(s, OUT / "scene.ply")
    cams = []
    for i, (yaw, pitch, zoom, pan, (w, h), bg) in enumerate(CAMERAS):
        cam = R.orbit_camera(s, yaw=yaw, pitch=pitch, fov=0.70, width=w, height=h, zoom=zoom, pan=pan)
        img, _ = R.render(s, cam, bg)
        Image.fromarray((img.numpy() * 255 + 0.5).astype("uint8")).save(OUT / f"scene-{i}.png")
        cams.append({"orbit": {"yaw": yaw, "pitch": pitch, "zoom": zoom, "pan": list(pan)}, "viewmat": cam.viewmat.tolist(),
                     "fx": cam.fx, "fy": cam.fy, "cx": cam.cx, "cy": cam.cy, "width": w, "height": h, "near": cam.near,
                     "background": list(bg), "png": f"scene-{i}.png"})
    (OUT / "scene.json").write_text(json.dumps({"scene": "scene.ply", "cameras": cams}, indent=1) + "\n")


if __name__ == "__main__":
    main()
